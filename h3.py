"""MiniMax H3 block reuse, sparse attention and independent seed batches."""
import logging
from copy import copy
from types import SimpleNamespace

import torch
import comfy.sample
from comfy.nested_tensor import NestedTensor
from comfy.patcher_extension import WrappersMP
from comfy_api.latest import io


def _reuse_session(executor, guider, sigmas, extra_args, *args, **kwargs):
    """Keep one residual alive between the two middle Euler evaluations."""
    sampler = getattr(executor.class_obj, "sampler_function", None)
    if (len(sigmas) != 5 or getattr(sampler, "__name__", None) != "sample_euler"
            or type(guider).__name__ != "Guider_Basic" or len(guider.conds.get("positive", [])) != 1):
        logging.info("[Finback] H3 reuse needs four Euler steps with one BasicGuider prompt.")
        return executor(guider, sigmas, extra_args, *args, **kwargs)
    options = extra_args["model_options"]["transformer_options"]
    state = SimpleNamespace(step=0, residual=None)
    options["finback_h3_reuse"] = state
    try:
        return executor(guider, sigmas, extra_args, *args, **kwargs)
    finally:
        state.residual = None
        options.pop("finback_h3_reuse", None)


def reuse_video_blocks(patched, span):
    """Keep both ends of the 50-block H3 backbone on the third evaluation."""
    from comfy.model_prefetch import pause_malloc_graph

    backbone = patched.get_model_object("diffusion_model")
    if type(backbone).__name__ != "MiniMaxH3Model" or len(backbone.blocks) != 50:
        raise ValueError("h3_reuse requires the 50-block MiniMax H3 video model.")
    original = patched.get_model_object("diffusion_model._run_blocks")
    start = (len(backbone.blocks) - span) // 2
    end = start + span

    def run(h, t_emb, segments, layout, options):
        state = options.get("finback_h3_reuse")
        replacements = options.get("patches_replace", {})
        if state is None or replacements.get("dit") or options.get("finback_h3_group") is not None:
            return original(h, t_emb, segments, layout, options)
        state.step += 1
        if state.step not in (2, 3) or any(kind not in ("text", "audio", "video") for _, _, kind in layout.segments):
            return original(h, t_emb, segments, layout, options)

        def capture(args, functions):
            # The stream is updated in place. Allocate the snapshot outside the
            # per-block malloc graph because it outlives this model evaluation.
            with pause_malloc_graph():
                state.residual = args["img"].clone()
            return functions["original_block"](args)

        def finish(args, functions):
            result = functions["original_block"](args)
            state.residual.neg_().add_(result["img"])
            return result

        def resume(args, functions):
            args["img"].add_(state.residual)
            state.residual = None
            logging.info("[Finback] H3 step 3 reused %d blocks, including prefetch skip.", span)
            return functions["original_block"](args)

        if state.step == 2:
            hooks = {("double_block", start): capture, ("double_block", end - 1): finish}
            opts = dict(options, patches_replace=dict(replacements, dit=hooks))
            return original(h, t_emb, segments, layout, opts)
        if state.residual is None or state.residual.shape != h.shape:
            return original(h, t_emb, segments, layout, options)
        # Use a private module registry so the underlying model and its other
        # clones retain every block. H3 builds its prefetch queue from blocks.
        reduced = copy(backbone)
        reduced._modules = backbone._modules.copy()
        reduced.blocks = torch.nn.ModuleList([block for i, block in enumerate(backbone.blocks)
                                             if i < start or i >= end])
        hooks = {("double_block", start): resume}
        opts = dict(options, patches_replace=dict(replacements, dit=hooks))
        return type(backbone)._run_blocks(reduced, h, t_emb, segments, layout, opts)

    patched.add_wrapper_with_key(WrappersMP.SAMPLER_SAMPLE, "finback_h3_reuse", _reuse_session)
    patched.add_object_patch("diffusion_model._run_blocks", run)


def sparse_video(model):
    """Apply ComfyUI's chunked H3 attention path to the single-clip model."""
    if type(model.get_model_object("diffusion_model")).__name__ != "MiniMaxH3Model":
        raise ValueError("h3_sol requires MiniMax H3 video.")
    options = model.model_options["transformer_options"]
    if options.get("patches_replace", {}).get("dit"):
        raise ValueError("h3_sol requires the original H3 transformer blocks.")
    from comfy_extras.nodes_sparse_attention import apply_block_sparse_attention
    from comfy_kitchen import sol_attn_is_available

    if not sol_attn_is_available(model.load_device):
        raise ValueError("Sol-Attn is unavailable on this device. Select native attention.")
    return apply_block_sparse_attention(
        model, tau=1.3, topk_ratio=0.0, vsa=False, start_percent=0.2, end_percent=1.0,
        min_tokens=0, dense_blocks=set(), sink_conditioning="exact_kv_and_rows",
        extra_tokens=256, verbose=True,
    )


def join_seeds(rows):
    if rows[0].is_nested:
        streams = zip(*(row.unbind() for row in rows))
        return NestedTensor([torch.cat(stream) for stream in streams])
    return torch.cat(rows)


class ConsecutiveNoise:
    def __init__(self, seed):
        self.seed = seed

    def generate_noise(self, latent):
        samples = latent["samples"]
        single = NestedTensor([s[:1] for s in samples.unbind()]) if samples.is_nested else samples[:1]
        return join_seeds([comfy.sample.prepare_noise(single, (self.seed + i) % (1 << 64))
                           for i in range(samples.shape[0])])


def each_seed(executor, x, timestep, context, transformer_options, **kwargs):
    video, audio = x if isinstance(x, (tuple, list)) else (x, None)
    count = video.shape[0]
    if count == 1:
        return executor(x, timestep, context, transformer_options, **kwargs)
    payload = kwargs.get("minimax_payload") or {}
    if (payload.get("refs") or payload.get("keyframes") or kwargs.get("denoise_mask") is not None
            or kwargs.get("audio_denoise_mask") is not None or context.shape[0] not in (1, count)
            or not torch.equal(timestep, timestep[:1].expand_as(timestep))):
        raise ValueError("Use H3 with a single text prompt, no references and a shared schedule.")
    # This object lives for one denoiser call only. Later seeds reuse their own
    # completed block output, then go through their own prediction heads.
    group = SimpleNamespace(video=video, audio=audio, texts=context, payload=payload, results=None)
    outputs = []
    for index in range(count):
        opts = dict(transformer_options, finback_h3_group=group, finback_h3_index=index)
        text = context[index:index+1] if context.shape[0] == count else context
        sample = video[index:index+1]
        if audio is not None:
            sample = [sample, audio[index:index+1]]
        outputs.append(executor(sample, timestep[:1], text, opts, **kwargs))
    if audio is not None:
        return [torch.cat(stream) for stream in zip(*outputs)]
    return torch.cat(outputs)


def share_blocks(patched, expected_model):
    backbone = patched.get_model_object("diffusion_model")
    if type(backbone).__name__ != expected_model or not hasattr(backbone, "_run_blocks"):
        raise ValueError(f"This node requires {expected_model} with the ComfyUI block prefetch API.")
    original = patched.get_model_object("diffusion_model._run_blocks")

    def run(h, t_emb, segments, layout, options):
        group = options.get("finback_h3_group")
        if group is None:
            return original(h, t_emb, segments, layout, options)
        index = options["finback_h3_index"]
        if index:
            return group.results[index]
        replacements = options.get("patches_replace", {})
        if replacements.get("dit"):
            raise ValueError("H3 batch requires the original transformer blocks.")
        rows = [h]
        for i in range(1, group.video.shape[0]):
            text = group.texts[i:i+1] if group.texts.shape[0] > 1 else group.texts
            audio = group.audio[i:i+1] if group.audio is not None else None
            rows.append(backbone._embed_and_pack(group.video[i:i+1], audio, text, layout, group.payload, options))

        def block(args, functions):
            # Keep attention and activation scales independent for each seed.
            for i, row in enumerate(rows):
                rows[i] = functions["original_block"](dict(args, img=row))["img"]
            return {"img": rows[0]}

        blocks = {("double_block", i): block for i in range(len(backbone.blocks))}
        original(h, t_emb, segments, layout, dict(options, patches_replace=dict(replacements, dit=blocks)))
        group.results = rows
        return rows[0]

    patched.add_object_patch("diffusion_model._run_blocks", run)
    patched.add_wrapper_with_key(WrappersMP.DIFFUSION_MODEL, "finback_h3_batch", each_seed)


class FinbackH3ImageBatch(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="FinbackH3ImageBatch", category="Finback", display_name="Finback · H3 Image 多种子",
            description="同一提示词连续种子逐层共用权重。接纯文生图的空潜空间和 BasicGuider。输出顺序从起始种子逐一加 1。",
            inputs=[io.Model.Input("model"), io.Latent.Input("latent"),
                    io.Int.Input("count", default=2, min=1, max=8),
                    io.Int.Input("noise_seed", default=0, min=0, max=0xffffffffffffffff, control_after_generate=True)],
            outputs=[io.Model.Output(), io.Noise.Output(), io.Latent.Output()],
        )

    @classmethod
    def execute(cls, model, latent, count, noise_seed):
        samples = latent["samples"]
        if (set(latent) != {"samples"} or samples.is_nested or samples.shape[:3] != (1, 24, 1)
                or samples.ndim != 5 or samples.shape[-2] % 2 or samples.shape[-1] % 2):
            raise ValueError("Use a single H3 Image empty latent with width and height multiples of 32.")
        patched = model.clone()
        if count > 1:
            share_blocks(patched, "MiniMaxH3ImageModel")
        return io.NodeOutput(patched, ConsecutiveNoise(noise_seed), {"samples": torch.cat([samples] * count)})


class FinbackH3VideoPair(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="FinbackH3VideoPair", category="Finback", display_name="Finback · H3 视频双种子",
            description="纯文生视频，连接 H3 空音视频潜空间与 BasicGuider。前后两段分别使用起始种子和起始种子加一。",
            inputs=[io.Model.Input("model"), io.Latent.Input("latent"),
                    io.Int.Input("noise_seed", default=0, min=0, max=0xffffffffffffffff, control_after_generate=True)],
            outputs=[io.Model.Output(), io.Noise.Output(), io.Latent.Output()],
        )

    @classmethod
    def execute(cls, model, latent, noise_seed):
        samples = latent["samples"]
        if set(latent) != {"samples"} or not samples.is_nested or len(samples.unbind()) != 2:
            raise ValueError("Connect EmptyMiniMaxH3LatentAV to the H3 video pair node.")
        video, audio = samples.unbind()
        if (video.ndim != 5 or video.shape[:2] != (1, 24) or video.shape[-2] % 2 or video.shape[-1] % 2
                or audio.ndim != 4 or audio.shape[:3] != (1, 32, 2)):
            raise ValueError("Use a single empty H3 AV latent with width and height multiples of 32.")
        patched = model.clone()
        share_blocks(patched, "MiniMaxH3Model")
        return io.NodeOutput(patched, ConsecutiveNoise(noise_seed), {"samples": join_seeds([samples, samples])})

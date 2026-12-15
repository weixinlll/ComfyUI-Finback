"""Reuse identical Euler evaluations when a preview is selected for a full render."""
from dataclasses import dataclass
import logging

import torch
from comfy.k_diffusion.sampling import sample_euler, to_d
from comfy.samplers import KSAMPLER
from comfy_api.latest import io

from .moss import FinbackMossSigmas
from .qwen import FinbackQwenSigmas


EulerPreview = io.Custom("FINBACK_EULER_PREVIEW")


@dataclass
class Preview:
    image: dict
    state: torch.Tensor
    remaining: torch.Tensor
    model: object
    conditioning: list
    latent: dict
    seed: int


def schedules(model):
    kind = model.model.model_config.unet_config.get("image_model")
    if kind == "moss_image":
        full = FinbackMossSigmas.execute(model, 4, 0.82)[0]
        # Stop after prediction three. Save its update to the real fourth sigma.
        return full[[0, 1, 2, 4]], full
    if kind == "qwen_image21":
        return tuple(FinbackQwenSigmas.execute(n, edit=False)[0] for n in (7, 8))
    raise ValueError("请选择 MOSS Image SFT 四步蒸馏版或 Qwen Image 2.1 Turbo。")


def render(model, conditioning, latent, seed, sigmas, sampler):
    from comfy_extras.nodes_custom_sampler import BasicGuider, RandomNoise, SamplerCustomAdvanced

    guider = BasicGuider.execute(model, conditioning)[0]
    noise = RandomNoise.execute(seed)[0]
    return SamplerCustomAdvanced.execute(noise, guider, KSAMPLER(sampler), sigmas, latent)[0]


class FinbackEulerPreview(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="FinbackEulerPreview", category="Finback", display_name="Finback · 选片预览",
            description="MOSS Image SFT 三步或 Qwen Image 2.1 Turbo 七步，纯文生图、Euler、CFG 1。固定种子后接选片定稿。",
            inputs=[io.Model.Input("model"), io.Conditioning.Input("conditioning"),
                    io.Latent.Input("latent_image"),
                    io.Int.Input("seed", default=0, min=0, max=0xffffffffffffffff, control_after_generate=True)],
            outputs=[EulerPreview.Output()],
        )

    @classmethod
    def execute(cls, model, conditioning, latent_image, seed):
        samples = latent_image["samples"]
        if (samples.ndim != 4 or samples.shape[0] != 1 or torch.count_nonzero(samples)
                or "noise_mask" in latent_image or len(conditioning) != 1
                or any(k in conditioning[0][1] for k in ("reference_latents", "image_slots", "control", "hooks"))):
            raise ValueError("请使用单张空潜空间和一条纯文本正向条件。")
        quick, full = schedules(model)
        shared = int(torch.nonzero(quick != full[:len(quick)])[0, 0])
        state = None

        def preview(model, x, sigmas, extra_args, callback, disable):
            def fork(step):
                nonlocal state
                if step["i"] == shared - 1:
                    # The last shared prediction belongs to both grids. Only dt differs.
                    velocity = to_d(step["x"], step["sigma"], step["denoised"])
                    dt = full[shared].to(x.device) - step["sigma"]
                    state = (step["x"] + velocity * dt).detach().cpu()
                if callback is not None:
                    callback(step)

            return sample_euler(model, x, sigmas, extra_args=extra_args, callback=fork, disable=disable)

        image = render(model, conditioning, latent_image, seed, quick, preview)
        if state is None:
            raise RuntimeError("Euler 预览未到达共享采样点。")
        return io.NodeOutput(Preview(image, state, full[shared:], model, conditioning, latent_image, seed))


class FinbackEulerFinish(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="FinbackEulerFinish", category="Finback", display_name="Finback · 选片定稿",
            description="先选 preview。保留上游节点和种子，切到 final 再运行。预览缓存命中时 MOSS 补一步，Qwen 补四步。",
            inputs=[EulerPreview.Input("preview"), io.Combo.Input("mode", options=["preview", "final"])],
            outputs=[io.Latent.Output()],
        )

    @classmethod
    def execute(cls, preview, mode):
        if mode == "preview":
            return io.NodeOutput(preview.image)

        def resume(model, x, sigmas, extra_args, callback, disable):
            # Bypass re-noising and the latent-format round trip at the split.
            start = preview.state.to(x.device)
            logging.info("[Finback] Continuing Euler seed %d with %d evaluations", preview.seed, len(sigmas)-1)
            return sample_euler(model, start, sigmas, extra_args=extra_args, callback=callback, disable=disable)

        image = render(preview.model, preview.conditioning, preview.latent, preview.seed, preview.remaining, resume)
        return io.NodeOutput(image)

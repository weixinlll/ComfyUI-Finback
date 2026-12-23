"""Internal nodes for a single, request-local graph rewrite."""
import logging

import torch
import comfy.model_management as mm
from comfy_api.latest import io

from .compatibility import nvidia_device


def encoder_info(clip, *, single_edit=False):
    try:
        from comfy.text_encoders.qwen_image21 import QwenImage21TEModel
        encoder = clip.cond_stage_model
        device = clip.patcher.load_device
        if not isinstance(encoder, QwenImage21TEModel) or device.type != "cuda":
            return None
        layers = encoder.qwen3vl_8b.transformer.model.layers
        if len(layers) != 36:
            return None
        projection = layers[0].mlp.down_proj
        precision = getattr(projection, "quant_format", None) or str(projection.weight.dtype)
        free = int(mm.get_free_memory(device) // (1024 * 1024))
        if single_edit and torch.version.hip:
            props = torch.cuda.get_device_properties(device)
            arch = getattr(props, "gcnArchName", "").split(":")[0]
            if (arch == "gfx1100" and props.total_memory >= 40 * 2**30 and free > 0
                    and precision in ("torch.bfloat16", "torch.float16")):
                logging.info("[Finback] Qwen 2.1 · %s · %s · %d MiB free", precision, arch, free)
                return precision
            return None
        if not nvidia_device(device):
            return None
        major, minor = torch.cuda.get_device_capability(device)
        logging.info("[Finback] Qwen 2.1 · %s · SM%d%d · %d MiB free", precision, major, minor, free)
        if major >= 8 and free > 0 and precision in ("int8_tensorwise", "torch.bfloat16", "torch.float16"):
            return precision
    except (ImportError, AttributeError, IndexError, RuntimeError, TypeError):
        logging.info("[Finback] Unrecognized encoder or device")
    return None


class FinbackAutoText(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="FinbackAutoText", category="Finback/internal", is_dev_only=True,
            inputs=[io.Clip.Input("clip"), io.String.Input("prompt", multiline=True),
                    io.String.Input("negative_prompt", optional=True, default="", multiline=True)],
            outputs=[io.Conditioning.Output()],
        )

    @classmethod
    def execute(cls, clip, prompt, negative_prompt=""):
        precision = encoder_info(clip)
        if precision:
            tokens = clip.tokenize(prompt, images=[], keep_vision=True, prevent_empty_text=True)
            positive = clip.encode_from_tokens_scheduled(tokens)
            status = f"Qwen 2.1 · {precision} · 已省去未使用的负向编码"
        else:
            from comfy_extras.nodes_qwen import TextEncodeQwenImage21
            positive = TextEncodeQwenImage21.execute(clip, prompt, negative_prompt, resolution=32)[0]
            status = "设备或编码器未匹配，已执行原生双向编码"
        logging.info("[Finback] %s", status)
        return io.NodeOutput(positive, ui={"finback_auto": [status]})


class PositiveEncoder:
    """Keep the host's reference preparation and suppress only the unused second pass."""

    def __init__(self, clip):
        self.clip = clip
        self.encoded = False
        self.skipped = False
        self.unused = object()

    def tokenize(self, prompt, **options):
        if self.encoded and prompt == "":
            return self.unused
        return self.clip.tokenize(prompt, **options)

    def encode_from_tokens_scheduled(self, tokens, **options):
        if tokens is self.unused:
            self.skipped = True
            return []
        result = self.clip.encode_from_tokens_scheduled(tokens, **options)
        self.encoded = True
        return result


class FinbackAutoEdit(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="FinbackAutoEdit", category="Finback/internal", is_dev_only=True,
            inputs=[io.Clip.Input("clip"), io.String.Input("prompt", multiline=True),
                    io.Image.Input("image"), io.Vae.Input("vae"),
                    io.Int.Input("resolution", default=1024, min=0, max=4096, step=32),
                    io.Image.Input("image_2", optional=True),
                    io.String.Input("negative_prompt", optional=True, default="", multiline=True)],
            outputs=[io.Conditioning.Output(), io.Latent.Output()],
        )

    @classmethod
    def execute(cls, clip, prompt, image, vae, resolution, negative_prompt="", image_2=None):
        from comfy_extras.nodes_qwen import TextEncodeQwenImage21

        precision = encoder_info(clip, single_edit=image_2 is None and not negative_prompt)
        encoder = PositiveEncoder(clip) if precision else clip
        inputs = dict(vae=vae, resolution=resolution, images={"image_1": image})
        if image_2 is not None:
            inputs["images"]["image_2"] = image_2
        try:
            result = TextEncodeQwenImage21.execute(encoder, prompt, "" if precision else negative_prompt, **inputs)
        except (AttributeError, TypeError):
            if encoder is clip:
                raise
            precision = None
            result = TextEncodeQwenImage21.execute(clip, prompt, negative_prompt, **inputs)
        mode = "双参考编辑" if image_2 is not None else "单图编辑"
        skipped = bool(precision and encoder.skipped)
        status = f"Qwen {mode} · {precision} · 仅编码正向" if skipped else f"{mode} · 原生编码"
        logging.info("[Finback] %s", status)
        return io.NodeOutput(result[0], result[2], ui={"finback_auto": [status],
                                                      "finback_skipped_negative": [skipped]})


def native_cfg_one(model, cfg):
    if cfg != 1.0:
        return False
    import comfy.model_base
    base = getattr(model, "model", None)
    if type(base) is not getattr(comfy.model_base, "QwenImage21", None) or getattr(model, "hook_patches", None):
        return False
    options = model.model_options
    if options.get("disable_cfg1_optimization", False):
        return False
    if any(key.startswith("sampler_") or key in ("wrappers", "callbacks") for key in options):
        return False
    transformer = options.get("transformer_options", {})
    if any(transformer.get(key) for key in ("patches", "patches_replace", "wrappers", "callbacks")):
        return False
    return len(getattr(base.diffusion_model, "transformer_blocks", ())) == 32


class FinbackEditGuider(io.ComfyNode):
    """Only used when the original CFG guider exclusively owns both conditions."""

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="FinbackEditGuider", category="Finback/internal", is_dev_only=True,
            inputs=[io.Model.Input("model"), io.Clip.Input("clip"), io.Vae.Input("vae"),
                    io.Image.Input("image"), io.Int.Input("resolution", min=0, max=4096, step=32),
                    io.String.Input("prompt", multiline=True), io.String.Input("negative_prompt", multiline=True),
                    io.Float.Input("cfg", default=1.0), io.Image.Input("image_2", optional=True)],
            outputs=[io.Guider.Output(), io.Latent.Output()],
        )

    @classmethod
    def execute(cls, model, clip, vae, image, resolution, prompt, negative_prompt, cfg, image_2=None):
        from comfy_extras.nodes_custom_sampler import BasicGuider, CFGGuider
        from comfy_extras.nodes_qwen import TextEncodeQwenImage21

        single_edit = image_2 is None and not negative_prompt
        if native_cfg_one(model, cfg) and encoder_info(clip, single_edit=single_edit):
            result = FinbackAutoEdit.execute(clip, prompt, image, vae, resolution, negative_prompt, image_2)
            guider = BasicGuider.execute(model, result[0])[0]
            latent = result[1]
            skipped = result.ui["finback_skipped_negative"][0]
            status = "Qwen 编辑 · CFG 1 · 单向引导 · " + ("仅编码正向" if skipped else "原生编码")
        else:
            images = {"image_1": image}
            if image_2 is not None:
                images["image_2"] = image_2
            result = TextEncodeQwenImage21.execute(clip, prompt, negative_prompt, vae=vae,
                                                  resolution=resolution, images=images)
            guider = CFGGuider.execute(model, result[0], result[1], cfg)[0]
            latent = result[2]
            skipped = False
            status = "Qwen 编辑 · 保留原生双向引导"
        logging.info("[Finback] %s", status)
        return io.NodeOutput(guider, latent, ui={"finback_auto": [status],
                                                "finback_skipped_negative": [skipped]})


class FinbackAutoMoss(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="FinbackAutoMoss", category="Finback/internal", is_dev_only=True,
            inputs=[
                io.Model.Input("model"), io.Conditioning.Input("positive"),
                io.Conditioning.Input("negative"), io.Latent.Input("latent_image"),
                io.Int.Input("seed", default=0, min=0, max=0xffffffffffffffff, control_after_generate=True),
                io.Int.Input("steps", default=25, min=1, max=10000),
                io.Float.Input("cfg", default=2.5),
                io.String.Input("sampler_name", default="er_sde"),
                io.String.Input("scheduler", default="simple"),
                io.Float.Input("denoise", default=1.0),
                io.Boolean.Input("defect_filter", default=False, optional=True),
                io.Boolean.Input("exact_projection", default=False, optional=True),
            ],
            outputs=[io.Latent.Output()],
        )

    @classmethod
    def execute(cls, model, positive, negative, latent_image, seed, steps, cfg,
                sampler_name, scheduler, denoise, defect_filter=False, exact_projection=False):
        from nodes import common_ksampler

        sampling = model.get_model_object("model_sampling")
        net = model.model.diffusion_model
        device = model.load_device
        cuda_device = nvidia_device(device) and torch.cuda.is_available()
        try:
            supported_sm = cuda_device and torch.cuda.get_device_capability(device)[0] >= 8
        except (RuntimeError, ValueError, IndexError):
            supported_sm = False
        compatible_format = True
        if defect_filter:
            try:
                compatible_format = all(
                    getattr(layer.proj["ffn_down"], "quant_format", None) == "int8_tensorwise"
                    for layer in net.layers
                )
            except (AttributeError, KeyError, TypeError):
                compatible_format = False
        small_projection = exact_projection and latent_image["samples"].shape == (1, 128, 32, 32)
        checks = {
            "defect_format": compatible_format,
            "model": model.model.model_config.unet_config.get("image_model") == "moss_image",
            "shift": getattr(sampling, "shift", None) == 5,
            "schedule": steps == 25 and cfg == 2.5 and sampler_name == "er_sde" and scheduler == "simple" and denoise == 1.0,
            "latent": (small_projection or latent_image["samples"].shape == (1, 128, 64, 64)) and "noise_mask" not in latent_image,
            "layers": len(getattr(net, "layers", ())) == 42,
            "patches": not model.patches,
            "device": cuda_device,
            "sm": supported_sm,
            # early36 adds branches, not resident weights; the original graph just ran on this model.
            "memory": True,
            "wrapper": "sampler_calc_cond_batch_function" not in model.model_options,
        }
        compatible = all(checks.values())
        if not compatible:
            logging.info("[Finback] MOSS auto fallback checks %s", checks)
        tracker = None
        status = "MOSS 原路径 · 自动条件不匹配"
        if compatible:
            try:
                from comfy.patcher_extension import WrappersMP
                from . import projection
                if projection.compatible(model):
                    model = model.clone()
                    tracker = projection.Projections(sampling)
                    if small_projection and hasattr(WrappersMP, "PREPARE_SAMPLING"):
                        from .schedule import first_placement
                        from functools import partial
                        prepare = partial(first_placement, planner=projection.initial_units)
                        model.add_wrapper_with_key(WrappersMP.PREPARE_SAMPLING, "finback_placement", prepare)
                    model.add_wrapper_with_key(WrappersMP.DIFFUSION_MODEL, "finback_projection", tracker)
                    status = "MOSS SFT 25 · 检查投影复用"
            except (AttributeError, ImportError, KeyError, OSError, TypeError, ValueError) as exc:
                logging.info("[Finback] MOSS projection unavailable: %s", type(exc).__name__)
                tracker = None
        if compatible and not exact_projection:
            from .moss_guidance import predictor
            if tracker is None:
                model = model.clone()
            model.set_model_sampler_calc_cond_batch_function(predictor("early36", tracker))
            status = "MOSS SFT 25 · early36 · 36 路"
        logging.info("[Finback] %s", status)
        try:
            result = common_ksampler(model, seed, steps, cfg, sampler_name, scheduler,
                                     positive, negative, latent_image, denoise=denoise)
        finally:
            if tracker is not None:
                tracker.clear()
        if tracker is not None:
            method = "SFT 25" if exact_projection else "SFT 25 · early36 · 36 路"
            possible = 48 if exact_projection else 34
            status = f"MOSS {method} · 投影复用 {tracker.hits}/{possible} 路"
            logging.info("[Finback] %s", status)
        return io.NodeOutput(result[0], ui={"finback_auto": [status]})


class FinbackEmptyQwen(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="FinbackEmptyQwen", category="Finback/internal", is_dev_only=True,
            inputs=[io.Int.Input("resolution", default=1024, min=32, max=4096, step=32)],
            outputs=[io.Latent.Output()],
        )

    @classmethod
    def execute(cls, resolution):
        side = resolution // 16
        samples = torch.zeros((1, 64, side, side), device=mm.intermediate_device())
        return io.NodeOutput({"samples": samples})


class FinbackAutoVideo(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="FinbackAutoVideo", category="Finback/internal", is_dev_only=True,
            inputs=[io.Image.Input("images"), io.Float.Input("fps", default=24., min=1., max=120.),
                    io.Audio.Input("audio", optional=True)],
            outputs=[io.Video.Output()],
        )

    @classmethod
    def execute(cls, images, fps, audio=None):
        from comfy_extras.nodes_video import CreateVideo
        from .video import encode

        compatible = (
            images.ndim == 4 and images.shape[-1] == 3
            and images.shape[0] >= 32 and images.dtype == torch.float32
            and images.device.type == "cpu" and torch.get_num_threads() > 1
            and all(v >= 2 and v % 2 == 0 for v in images.shape[1:3])
            and fps == int(fps)
        )
        reason = "帧格式或负载不匹配"
        if audio is not None:
            wave = audio.get("waveform")
            compatible = (compatible and fps == 24 and audio.get("sample_rate") == 32000
                          and isinstance(wave, torch.Tensor) and wave.ndim == 3
                          and wave.shape[:2] == (1, 2) and wave.shape[-1] > 0
                          and wave.dtype == torch.float32)
        if compatible:
            try:
                video = encode(images, fps, "h264", audio)
            except (ImportError, OSError, RuntimeError, ValueError, AttributeError) as error:
                reason = type(error).__name__
            else:
                status = ("带声" if audio is not None else "静音") + " MP4 · H.264 快速封装"
                logging.info("[Finback] %s", status)
                return io.NodeOutput(video, ui={"finback_auto": [status]})
        status = f"原生视频 · {reason}"
        logging.info("[Finback] %s", status)
        return io.NodeOutput(CreateVideo.execute(images, fps, audio=audio)[0], ui={"finback_auto": [status]})

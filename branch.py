"""Reuse identical Euler evaluations when a preview is selected for a full render."""
from dataclasses import dataclass
from collections import deque
import logging

import torch
from torch.nn import functional as F
from comfy.k_diffusion.sampling import sample_euler, to_d
from comfy.samplers import KSAMPLER
from comfy_api.latest import io

from .moss import FinbackMossSigmas
from .qwen import FinbackQwenSigmas
from .thumbnail import load_decoder, thumbnail, weight_path


EulerPreview = io.Custom("FINBACK_EULER_PREVIEW")
Selection = io.Custom("FINBACK_SELECTION")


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


def validate(conditioning, latent_image):
    samples = latent_image["samples"]
    if (samples.ndim != 4 or samples.shape[0] != 1 or torch.count_nonzero(samples)
            or "noise_mask" in latent_image or len(conditioning) != 1
            or any(k in conditioning[0][1] for k in ("reference_latents", "image_slots", "control", "hooks"))):
        raise ValueError("请使用单张空潜空间和一条纯文本正向条件。")


def fork_preview(model, conditioning, latent_image, seed, quick, full, shared, make_view=None, *, bands=None, start=None):
    state = None
    view = None

    def preview(model, x, sigmas, extra_args, callback, disable):
        estimates = deque(maxlen=4)
        if start is not None:
            x = start.to(x.device)

        def fork(step):
            nonlocal state, view
            if bands is not None:
                estimates.append(step["denoised"])
            if step["i"] == shared - 1:
                velocity = to_d(step["x"], step["sigma"], step["denoised"])
                dt = full[shared].to(x.device) - step["sigma"]
                state = (step["x"] + velocity * dt).detach().cpu()
                if make_view is not None:
                    view = make_view(step["denoised"])
            if callback is not None:
                callback(step)

        image = sample_euler(model, x, sigmas, extra_args=extra_args, callback=fork, disable=disable)
        if bands is not None:
            image = correct_bands(image, estimates, bands)
        return image

    image = render(model, conditioning, latent_image, seed, quick, preview)
    if state is None:
        raise RuntimeError("Euler 预览未到达共享采样点。")
    result = Preview(image if make_view is None else {}, state, full[shared:], model, conditioning, latent_image, seed)
    return result, view


# Calibrated together on Qwen Image 2.1 Turbo, 1024 square, Euler, CFG 1.
# Each triple weights high, middle and low spatial frequencies, latest change first.
QWEN_BANDS = {
    4: ((1., .978453, .938, .55, 0.),
        ((.34125, .47860, .49554), (-.01219, .06337, .07780), (-.05714, -.01223, -.01648))),
    5: ((1., .978453, .946, .86, .443, 0.),
        ((.15866, .25642, .34507), (.12592, .22457, .15555), (-.03290, .05425, .02308))),
}


def correct_bands(image, estimates, weights):
    for i, (high, middle, low) in enumerate(weights, 1):
        change = estimates[-i] - estimates[-i-1]
        coarse = F.avg_pool2d(change, 7, stride=1, padding=3, count_include_pad=False)
        medium = F.avg_pool2d(change, 3, stride=1, padding=1, count_include_pad=False)
        image = image + high * (change - medium)
        image = image + middle * (medium - coarse)
        image = image + low * coarse
    return image


class FinbackQwenBandPreview(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="FinbackQwenBandPreview", category="Finback", display_name="Finback · Qwen 分频预览",
            description="Qwen Image 2.1 Turbo 纯文生图，按 1024×1024 校准。四步或五步预览，细节可能偏移。选中后复用前两步。",
            inputs=[io.Model.Input("model"), io.Conditioning.Input("conditioning"),
                    io.Latent.Input("latent_image"),
                    io.Int.Input("seed", default=0, min=0, max=0xffffffffffffffff, control_after_generate=True),
                    io.Int.Input("steps", default=5, min=4, max=5)],
            outputs=[EulerPreview.Output()],
        )

    @classmethod
    def execute(cls, model, conditioning, latent_image, seed, steps):
        validate(conditioning, latent_image)
        if model.model.model_config.unet_config.get("image_model") != "qwen_image21":
            raise ValueError("分频预览需要 Qwen Image 2.1 Turbo。")
        grid, weights = QWEN_BANDS[steps]
        full = FinbackQwenSigmas.execute(8, edit=False)[0]
        quick = full.new_tensor(grid)
        result, _ = fork_preview(model, conditioning, latent_image, seed, quick, full, 2, bands=weights)
        return io.NodeOutput(result)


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
        validate(conditioning, latent_image)
        quick, full = schedules(model)
        shared = int(torch.nonzero(quick != full[:len(quick)])[0, 0])
        result, _ = fork_preview(model, conditioning, latent_image, seed, quick, full, shared)
        return io.NodeOutput(result)


class FinbackEulerFinish(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="FinbackEulerFinish", category="Finback", display_name="Finback · 选片定稿",
            description="先选 preview。保留上游节点和种子，切到 final 再运行。缓存命中时 MOSS 补一步，Qwen 七步预览补四步，分频预览补六步。",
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


class FinbackCandidates(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="FinbackCandidates", category="Finback", display_name="Finback · 快速构图候选",
            description="逐张跑前几步，按起始种子连续递增。需要本地预览权重。连接构图定稿，固定种子以便复用。",
            inputs=[io.Model.Input("model"), io.Conditioning.Input("conditioning"),
                    io.Latent.Input("latent_image"),
                    io.Int.Input("seed", default=0, min=0, max=0xffffffffffffffff, control_after_generate=True),
                    io.Int.Input("count", default=8, min=1, max=16),
                    io.Int.Input("steps", default=2, min=1, max=7)],
            outputs=[Selection.Output()],
        )

    @classmethod
    def execute(cls, model, conditioning, latent_image, seed, count, steps):
        validate(conditioning, latent_image)
        _, full = schedules(model)
        family = "moss" if len(full) == 5 else "qwen"
        if not 1 <= steps < len(full)-1 or seed + count > 2**64:
            raise ValueError("预览步数应小于定稿步数，最后一个种子应在 64 位范围内。")
        decoder = load_decoder(family, weight_path(family))

        def make_view(clean):
            return thumbnail(decoder, clean)

        quick = torch.cat([full[:steps], full[-1:]])
        entries, views = [], []
        for index in range(count):
            entry, view = fork_preview(model, conditioning, latent_image, seed + index,
                                       quick, full, steps, make_view)
            entries.append(entry)
            views.append(view)
        return io.NodeOutput((entries, torch.cat(views)))


class FinbackChoose(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="FinbackChoose", category="Finback", display_name="Finback · 构图定稿",
            description="0 输出所有候选预览。只改编号再运行，1 为第一张。缓存命中时只续算选中的图。",
            inputs=[Selection.Input("candidates"), io.Vae.Input("vae"), io.Int.Input("index", default=0, min=0, max=16)],
            outputs=[io.Image.Output()],
        )

    @classmethod
    def execute(cls, candidates, vae, index):
        entries, views = candidates
        if index == 0:
            return io.NodeOutput(views)
        if not 1 <= index <= len(entries):
            raise ValueError(f"请在 1 到 {len(entries)} 之间选择编号。")
        image = FinbackEulerFinish.execute(entries[index-1], "final")[0]
        samples = image["samples"]
        if samples.is_nested:
            samples = samples.unbind()[0]
        return io.NodeOutput(vae.decode(samples).flatten(0, -4))

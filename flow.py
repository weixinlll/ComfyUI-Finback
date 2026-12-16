"""Calibrated flow-Euler updates for text-to-image inference at CFG 1."""
from collections import deque

import torch
from torch.nn.functional import avg_pool2d
from comfy.k_diffusion.sampling import sample_euler
from comfy.samplers import KSAMPLER
from comfy_api.latest import io

from .branch import QWEN_BANDS, correct_bands
from .qwen import ORIGINAL

# Each row predicts the difference from one Euler update to the composition
# of the skipped teacher updates. The three triplets use raw, 3x3 and 7x7
# means of prediction change, clean prediction, and remaining residual.
MOSS = (1., .9375, 5/6, .625, 0.)
PROFILES = {
    ("moss_image", "detail"): (MOSS[:3]+(0.,), (
        None, None,
        (-.0270045, .0130668, .0208094, .0817374, .0080881, .0019834, .0812036, .0205158, .0115956),
    )),
    ("moss_image", "fast"): (MOSS[:2]+(0.,), (
        None,
        (.0534855, -.007867, -.0382354, .0698219, .0437227, .0405885, .129561, .0322589, .0084873),
    )),
    ("qwen_image21", "detail"): (tuple(ORIGINAL[i] for i in (0,1,3,5,7,8)), (
        None,
        (.0170544, -.0104508, -.0107275, -.0098697, -.0127891, .0028399, .0013693, .0146551, .0066113),
        (.0174259, -.0118108, .0110822, -.0016578, -.0016792, .0122022, -.0005961, .0133391, -.0000348),
        (.1523225, .0322051, .0537325, .0269805, .0258987, .0180285, .0223053, .0437359, .0170576),
        None,
    )),
    ("qwen_image21", "fast"): (tuple(ORIGINAL[i] for i in (0,1,4,7,8)), (
        None,
        (.0106113, -.0256299, -.0030734, -.0156058, -.018671, .0087101, .0032697, .0263901, .0103131),
        (.0414072, -.0025319, -.0144387, .0341836, .0325793, .0372013, .0269045, .0679468, .0238256),
        None,
    )),
}


def compensate(clean, previous, latent, weights):
    result = clean.clone()
    for index, source in enumerate((clean-previous, clean, latent-clean)):
        direct, near, far = weights[index*3:index*3+3]
        result.add_(source, alpha=direct)
        result.add_(avg_pool2d(source, 3, stride=1, padding=1, count_include_pad=False), alpha=near)
        result.add_(avg_pool2d(source, 7, stride=1, padding=3, count_include_pad=False), alpha=far)
    return result


def validate_grid(x, sigmas, grid):
    if x.ndim != 4 or x.size(-2) < 7 or x.size(-1) < 7:
        raise ValueError("Finback 跨步采样适用于二维图像潜变量。")
    if len(sigmas) != len(grid) or not torch.allclose(sigmas, sigmas.new_tensor(grid)):
        raise ValueError("请将跨步采样器的 SAMPLER 和 SIGMAS 同时连接到同一个采样节点。")


def band_euler(model, x, sigmas, extra_args, callback, disable, grid, weights):
    validate_grid(x, sigmas, grid)
    estimates = deque(maxlen=4)
    last_step = None

    def track(step):
        nonlocal last_step
        estimates.append(step["denoised"])
        if step["i"] == len(grid) - 2:
            last_step = step
        elif callback is not None:
            callback(step)

    image = sample_euler(model, x, sigmas, extra_args, track, disable)
    result = correct_bands(image, estimates, weights)
    if callback is not None:
        callback({**last_step, "denoised": result})
    return result


def calibrated(model, x, sigmas, extra_args, callback, disable, grid, weights):
    validate_grid(x, sigmas, grid)
    previous = None
    steps = iter(weights)

    def forward(latent, noise, **kwargs):
        nonlocal previous
        clean = model(latent, noise, **kwargs)
        row = next(steps)
        prediction = compensate(clean, previous, latent, row) if row else clean
        previous = clean
        return prediction

    return sample_euler(forward, x, sigmas, extra_args, callback, disable)


class FinbackCalibratedFlow(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="FinbackCalibratedFlow",
            display_name="Finback · 跨步采样（实验）",
            category="Finback",
            description="文生图，CFG 1。MOSS Image SFT 四步 LoRA 用 3 / 2 步，Qwen Image 2.1 Turbo 用 5 / 4 步。"
                        "band5 / band4 仅用于 Qwen 1024 方图分频校正。两路输出同时接入 SamplerCustomAdvanced。"
                        "少步可能改变细节、文字和物体数量。",
            inputs=[io.Model.Input("model"), io.Combo.Input("mode", options=["detail", "fast", "band5", "band4"])],
            outputs=[io.Sampler.Output(), io.Sigmas.Output()],
        )

    @classmethod
    def execute(cls, model, mode):
        family = model.model.model_config.unet_config.get("image_model")
        if mode in ("band4", "band5"):
            if family != "qwen_image21":
                raise ValueError("分频跨步仅适用于 Qwen Image 2.1 Turbo 文生图。")
            grid, weights = QWEN_BANDS[int(mode[-1])]
            method = band_euler
        elif (family, mode) in PROFILES:
            grid, weights = PROFILES[family, mode]
            method = calibrated
        else:
            raise ValueError("请选择 MOSS Image SFT 四步 LoRA 或 Qwen Image 2.1 Turbo。")
        if family == "moss_image" and getattr(model.get_model_object("model_sampling"), "shift", None) != 5:
            raise ValueError("MOSS 跨步采样需要原始 shift 5。")
        sampler = KSAMPLER(method, extra_options={"grid": grid, "weights": weights})
        return io.NodeOutput(sampler, torch.tensor(grid, dtype=torch.float32))

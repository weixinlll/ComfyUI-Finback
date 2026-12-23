"""Use audited one-image schedules only on matching, ordinary KSampler graphs."""
import logging

import comfy.samplers
from comfy_api.latest import io

from .moss_guidance import FinbackMossSFTSampler
from .compatibility import moss_sft_25


def compatible_route(graph, node_id, model, profile):
    if profile == "original" or not isinstance(graph, dict):
        return "original"
    sampling = dict(graph.get(node_id, {}).get("inputs", {}))
    sampling.pop("profile", None)
    if not sampling or sampling.get("denoise", 1) != 1:
        return "original"
    family = getattr(model.model.model_config, "unet_config", {}).get("image_model")
    if family == "moss_image" and moss_sft_25(graph, sampling):
        if ("sampler_calc_cond_batch_function" not in model.model_options
                and getattr(model.get_model_object("model_sampling"), "shift", None) == 5):
            return "early36" if profile == "balanced" else "mix32"
    return "original"


class FinbackSingleSampler(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="FinbackSingleSampler", category="Finback", display_name="Finback · 单图采样",
            description="沿用 KSampler 的原始参数。匹配 MOSS SFT 25 步时可选加速，"
                        "其他配置走原版。近似计算可能损失细节，可在同一节点选择 original。",
            inputs=[
                io.Model.Input("model"),
                io.Int.Input("seed", default=0, min=0, max=0xffffffffffffffff, control_after_generate=True),
                io.Int.Input("steps", default=25, min=1, max=10000),
                io.Float.Input("cfg", default=2.5, min=0, max=100, step=0.1, round=0.01),
                io.Combo.Input("sampler_name", options=comfy.samplers.KSampler.SAMPLERS, default="er_sde"),
                io.Combo.Input("scheduler", options=comfy.samplers.KSampler.SCHEDULERS, default="simple"),
                io.Conditioning.Input("positive"), io.Conditioning.Input("negative"),
                io.Latent.Input("latent_image"),
                io.Float.Input("denoise", default=1.0, min=0, max=1, step=0.01),
                io.Combo.Input("profile", options=["original", "balanced", "fast"], default="original"),
            ],
            hidden=[io.Hidden.prompt, io.Hidden.unique_id],
            outputs=[io.Latent.Output(), io.String.Output(display_name="实际路径")],
        )

    @classmethod
    def execute(cls, model, seed, steps, cfg, sampler_name, scheduler, positive, negative,
                latent_image, denoise, profile):
        from nodes import common_ksampler

        route = compatible_route(cls.hidden.prompt, cls.hidden.unique_id, model, profile)
        logging.info("[Finback] Single image %s -> %s", profile, route)
        if route in ("early36", "mix32"):
            result = FinbackMossSFTSampler.execute(model, positive, negative, latent_image, seed, route)
        else:
            result = common_ksampler(model, seed, steps, cfg, sampler_name, scheduler,
                                     positive, negative, latent_image, denoise=denoise)
        return io.NodeOutput(result[0], route)

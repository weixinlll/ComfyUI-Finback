"""Euler grids for MOSS Image SFT with the four-step distillation adapter."""
import logging

import comfy.samplers
from comfy_api.latest import io


class FinbackMossFusion(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="FinbackMossFusion",
            display_name="Finback · MOSS 投影融合（实验）",
            category="Finback",
            description="MOSS Image SFT INT8 ConvRot 单张文生图。需 CUDA 和 --disable-comfy-compiler。",
            inputs=[io.Model.Input("model")],
            outputs=[io.Model.Output()],
        )

    @classmethod
    def execute(cls, model):
        if model.model.model_config.unet_config.get("image_model") != "moss_image":
            raise ValueError("请选择 MOSS Image SFT。")
        patched = model.clone()
        try:
            from .moss_fused import install
            install(patched)
        except (ImportError, AttributeError, RuntimeError, OSError, TypeError) as exc:
            logging.warning("[Finback] MOSS fusion unavailable. Using native blocks: %s", exc)
            return io.NodeOutput(model)
        return io.NodeOutput(patched)


class FinbackMossSigmas(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="FinbackMossSigmas",
            display_name="Finback · MOSS 四步蒸馏调度",
            category="Finback",
            description="MOSS Image SFT 四步 LoRA、Euler、CFG 1。三步时保留前两个采样位置，调整最后一次预测的噪声水平。",
            inputs=[
                io.Model.Input("model"),
                io.Int.Input("steps", default=4, min=3, max=4),
                io.Float.Input("last_sigma", default=0.82, min=0.625, max=0.92, step=0.005),
            ],
            outputs=[io.Sigmas.Output()],
        )

    @classmethod
    def execute(cls, model, steps, last_sigma):
        sampling = model.get_model_object("model_sampling")
        if (model.model.model_config.unet_config.get("image_model") != "moss_image"
                or getattr(sampling, "shift", None) != 5):
            raise ValueError("请选择 MOSS Image SFT 四步蒸馏模型，使用原始 shift 5。")
        sigmas = comfy.samplers.calculate_sigmas(sampling, "simple", 4)
        if steps == 3:
            sigmas = sigmas[[0, 1, 3, 4]]
            sigmas[2] = last_sigma
        return io.NodeOutput(sigmas)

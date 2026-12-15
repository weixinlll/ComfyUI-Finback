"""Z-Image Turbo Euler subgrids selected on a 9-step simple trajectory."""
from itertools import count

import comfy.samplers
from comfy.patcher_extension import WrappersMP
from comfy.supported_models import ZImage
from comfy_api.latest import io

from .attention import AttentionRouter

GRIDS = {
    4: (0, 1, 2, 5, 9),
    5: (0, 1, 2, 4, 7, 9),
    6: (0, 1, 2, 3, 5, 7, 9),
    7: (0, 1, 2, 3, 4, 6, 8, 9),
    8: (0, 1, 2, 3, 4, 5, 6, 8, 9),
    9: tuple(range(10)),
}


def install_late_attention(patched):
    """Keep the layout steps, refiners and boundary layers on PyTorch SDPA."""
    if type(patched.model.model_config) is not ZImage:
        raise ValueError("zimage_late 适用于 Z-Image Turbo。")
    precise = AttentionRouter("pytorch")
    fast = AttentionRouter("comfy_kitchen_int8")

    def sample(executor, guider, sigmas, extra_args, *args, **kwargs):
        # Each sampling request gets a fresh counter. No device-to-host sigma reads.
        options = extra_args["model_options"].copy()
        transformer = options["transformer_options"].copy()
        options["transformer_options"] = transformer
        protect = max(3, (len(sigmas) - 1) // 2)
        transformer["finback_z_counter"] = count(-protect)
        return executor(guider, sigmas, dict(extra_args, model_options=options), *args, **kwargs)

    def predict(executor, x, timestep, model_options, seed):
        transformer = model_options["transformer_options"]
        counter = transformer.get("finback_z_counter")
        if counter is None:
            return executor(x, timestep, model_options, seed)
        local = dict(transformer, finback_z_late=next(counter) >= 0)
        return executor(x, timestep, dict(model_options, transformer_options=local), seed)

    def attention(*args, **kwargs):
        opts = kwargs.get("transformer_options") or {}
        block = opts.get("block_index", -1)
        if opts.get("finback_z_late") and 0 < block < opts.get("total_blocks", 0) - 1:
            return fast(*args, **kwargs)
        return precise(*args, **kwargs)

    patched.add_wrapper_with_key(WrappersMP.SAMPLER_SAMPLE, "finback_z", sample)
    patched.add_wrapper_with_key(WrappersMP.PREDICT_NOISE, "finback_z", predict)
    patched.set_model_optimized_attention(attention)


class FinbackZImageSigmas(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="FinbackZImageSigmas",
            display_name="Finback · Z-Image Turbo 步数",
            category="Finback",
            description="针对 Z-Image Turbo、Euler、CFG 1、shift 3 选择采样点。模型接在 shift 节点之后。",
            inputs=[
                io.Model.Input("model"),
                io.Int.Input("steps", default=7, min=4, max=9),
            ],
            outputs=[io.Sigmas.Output()],
        )

    @classmethod
    def execute(cls, model, steps):
        if type(model.model.model_config) is not ZImage:
            raise ValueError("请选择 Z-Image Turbo 模型。")
        sampling = model.get_model_object("model_sampling")
        sigmas = comfy.samplers.calculate_sigmas(sampling, "simple", 9)
        return io.NodeOutput(sigmas[list(GRIDS[steps])])

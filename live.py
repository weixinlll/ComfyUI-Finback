"""Build a pre-merged Anima model in host memory without a second weight file."""
import json
import logging
import time

import folder_paths
import torch
import comfy.model_management
import comfy.sd
from comfy_api.latest import io


class _HostWeights:
    def __init__(self):
        self.tensors = {}

    def add(self, name, tensor):
        self.tensors[name.removeprefix("model.diffusion_model.")] = tensor.detach().cpu()

    def layer(self, name, config, tensors):
        for suffix, tensor in tensors.items():
            self.add(f"{name}.{suffix}", tensor)
        self.add(name + ".comfy_quant", torch.tensor(list(json.dumps(config).encode()), dtype=torch.uint8))


@torch.inference_mode()
def load_model(path, recipe, adapters, disable_dynamic=False):
    from .pack import anima, anima_adapters, open_weights

    device = comfy.model_management.get_torch_device()
    if device.type != "cuda" or not torch.version.cuda:
        raise ValueError("Anima 加载时量化需要 NVIDIA CUDA。可使用普通扩散模型加载器。")
    start = time.perf_counter()
    host = _HostWeights()
    with torch.cuda.device(device), open_weights(path) as source:
        metadata = source.metadata() or {}
        if "_quantization_metadata" in metadata:
            raise ValueError("请选择 Anima Turbo 1.2 原始 BF16 权重。")
        merge = anima_adapters(path, adapters) if adapters else None
        anima(source, host, recipe, merge)
        del merge
    size = sum(t.nbytes for t in host.tensors.values())
    model = comfy.sd.load_diffusion_model_state_dict(host.tensors, metadata=metadata, disable_dynamic=disable_dynamic)
    if model is None:
        raise ValueError("ComfyUI could not load the converted Anima model")
    model.cached_patcher_init = (load_model, (path, recipe, adapters))
    logging.info("[Finback] Anima %s with %d adapters, %.1f MiB, %.2fs.",
                 recipe, len(adapters), size / 2**20, time.perf_counter() - start)
    return model


class FinbackAnimaLoader(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        options = ["none", *folder_paths.get_filename_list("loras")]
        inputs = [
            io.Combo.Input("unet_name", options=folder_paths.get_filename_list("diffusion_models")),
            io.Combo.Input("recipe", options=["rot8", "keepkv", "middle", "mlp", "source"], default="rot8"),
        ]
        for index in (1, 2, 3):
            inputs.append(io.Combo.Input(f"lora_{index}", options=options, default="none"))
            inputs.append(io.Float.Input(f"strength_{index}", default=1., min=-10., max=10., step=.05))
        return io.Schema(node_id="FinbackAnimaLoader", category="Finback",
                         display_name="Finback · Anima 1.2 合并与量化",
                         description="source 使用原生加载器和模型 LoRA。其余模式在 NVIDIA CUDA 上载入原始 BF16，"
                                     "按顺序合并主干线性层的 LoRA 或 LoHa，再转为 INT8。"
                                     "结果保留在内存中。修改强度后重新转换。同一份 LoRA 只添加一次。",
                         inputs=inputs, outputs=[io.Model.Output()])

    @classmethod
    def execute(cls, unet_name, recipe, **values):
        adapters = []
        for index in (1, 2, 3):
            name = values[f"lora_{index}"]
            strength = values[f"strength_{index}"]
            if name != "none" and strength != 0:
                adapters.append((name, strength))
        if recipe == "source":
            from nodes import LoraLoaderModelOnly, UNETLoader
            model, = UNETLoader().load_unet(unet_name, "default")
            for name, strength in adapters:
                model, = LoraLoaderModelOnly().load_lora_model_only(model, name, strength)
            return io.NodeOutput(model)
        path = folder_paths.get_full_path_or_raise("diffusion_models", unet_name)
        paths = tuple((folder_paths.get_full_path_or_raise("loras", name), strength)
                      for name, strength in adapters)
        return io.NodeOutput(load_model(path, recipe, paths))

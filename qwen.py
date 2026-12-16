"""Euler schedules for Qwen Image 2.1 Turbo, CFG 1."""
import logging
import weakref

import torch
from comfy_api.latest import io

ORIGINAL = (1.0, 0.978453, 0.95418, 0.926626, 0.89508, 0.845148, 0.704534, 0.414568, 0.0)
GRIDS = {
    5: (1.0, 0.978453, 0.946, 0.822, 0.443, 0.0),
    6: tuple(ORIGINAL[i] for i in (0, 1, 2, 4, 6, 7, 8)),
    7: tuple(ORIGINAL[i] for i in (0, 1, 2, 3, 5, 6, 7, 8)),
    8: ORIGINAL,
    9: (*ORIGINAL[:-1], 0.15, 0.0),
}
EDIT_GRIDS = {
    5: (1.0, 0.978453, 0.89508, 0.414568, 0.15, 0.0),
    6: (*GRIDS[5][:-1], 0.15, 0.0),
    7: (*GRIDS[6][:-1], 0.15, 0.0),
    8: (*GRIDS[7][:-1], 0.15, 0.0),
    9: GRIDS[9],
}


class FinbackQwenSigmas(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="FinbackQwenSigmas",
            display_name="Finback · Qwen Image 2.1 Turbo 步数",
            category="Finback",
            description="适用于 Qwen Image 2.1 Turbo、Euler、CFG 1。文生图原序列为 8 步，编辑原序列为 9 步。",
            inputs=[
                io.Int.Input("steps", default=7, min=5, max=9),
                io.Boolean.Input("edit", optional=True, default=False,
                                 tooltip="编辑时保留末段 0.15，优先在前半段合并去噪步骤。"),
            ],
            outputs=[io.Sigmas.Output()],
        )

    @classmethod
    def execute(cls, steps, edit=False):
        grid = EDIT_GRIDS if edit else GRIDS
        return io.NodeOutput(torch.tensor(grid[steps], dtype=torch.float32))


_PLACEMENT = {"cpu": ("cpu", "default"), "cpu_int8": ("cpu", "int8"), "gpu_int4": ("gpu", "int4"), "gpu": ("gpu", "default")}


def _reuse_prefix(patcher, mode):
    """Keep one exact Comfy prefix key per unmodified model and attention override."""
    import comfy.model_management as mm
    from comfy.ldm.wan.model_animate2 import PoseBranchCache
    from comfy.patcher_extension import WrappersMP

    path = "diffusion_model.select_prefix_cache"
    model = patcher.get_model_object("diffusion_model")
    native = patcher.get_model_object(path)
    location, dtype = _PLACEMENT[mode]
    settings = {"device": location, "dtype": dtype}
    options = patcher.model_options["transformer_options"]
    options["qwen_image21_cache"] = settings
    attention = options.get("optimized_attention_override")
    revision = patcher.patches_uuid
    # A locally installed image-only forward delegates all prefix rows to the
    # original block. A downstream change to any such forward invalidates reuse.
    image_forwards = dict(patcher.object_patches)
    storage = patcher.load_device if location == "gpu" else torch.device("cpu")
    store = PoseBranchCache(store_device=storage, dtype=dtype)
    first = True
    disabled = False

    def select(key, cache_bytes, device, options):
        nonlocal first, disabled
        current = model.current_patcher
        if first:
            # Clones downstream may add LoRAs or change the attention override.
            active = current.model_options["transformer_options"]
            disabled = any((options != settings, current.patches_uuid != revision,
                            current.patches, current.hook_patches, current.weight_wrapper_patches,
                            active.get("optimized_attention_override") is not attention,
                            current.object_patches.get(path) is not select,
                            len(current.object_patches) != len(image_forwards) + 1,
                            any(current.object_patches.get(k) is not f for k, f in image_forwards.items())))
        if disabled:
            first = False
            return native(key, cache_bytes, device, options)
        hit = store.select(key, create=False) and store.filled(len(model.transformer_blocks))
        if hit:
            if first:
                logging.info("[Finback] Prefix hit (%s).", mode)
            first = False
            return store, True

        store.free()
        size = cache_bytes // {"default": 1, "int8": 2, "int4": 4}[dtype]
        # A second distinct condition within one sampler call needs the native multi-slot cache.
        if location == "gpu":
            room = current.get_free_memory(device) > 2 * size
        else:
            room = mm.ensure_pin_budget(size, evict_active=False)
        if not first or not room:
            disabled = True
            first = False
            return native(key, cache_bytes, device, options)
        first = False
        store.select(key)
        logging.info("[Finback] Prefix miss (%s, %d MiB).", mode, size >> 20)
        return store, False

    def sample(executor, *args, **kwargs):
        nonlocal first
        first = True
        try:
            return executor(*args, **kwargs)
        except Exception:
            store.free()
            raise

    weakref.finalize(select, store.free)
    patcher.add_object_patch(path, select)
    patcher.add_wrapper_with_key(WrappersMP.SAMPLER_SAMPLE, "finback_qwen_prefix", sample)


class FinbackQwenReuse(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="FinbackQwenReuse",
            display_name="Finback · Qwen 2.1 编辑复用",
            category="Finback",
            description="用于原版 Qwen Image 2.1 Turbo、CFG 1。文生图固定提示词或编辑时固定参考图和指令，连续换种子时复用前缀。",
            inputs=[
                io.Model.Input("model"),
                io.Combo.Input("mode", options=["auto", *_PLACEMENT, "cpu_fused"], default="auto",
                               tooltip="cpu 或 gpu 保留原精度前缀。cpu_fused 同时尝试 1024 方图的 INT8 门控融合，需要关闭 Comfy 内存编译器。cpu_int8 和 gpu_int4 可减小缓存，低位模式可能改变图像。"),
            ],
            outputs=[io.Model.Output()],
        )

    @classmethod
    def execute(cls, model, mode):
        if mode == "auto":
            return io.NodeOutput(model)
        diffusion = model.get_model_object("diffusion_model")
        if (type(diffusion).__name__ != "QwenImage21Transformer2DModel"
                or not hasattr(diffusion, "select_prefix_cache") or model.load_device.type != "cuda"
                or model.patches or model.hook_patches or model.object_patches or model.weight_wrapper_patches):
            logging.info("[Finback] Prefix reuse requires an unpatched CUDA Qwen Image 2.1 model.")
            return io.NodeOutput(model)
        patched = model.clone()
        if mode == "cpu_fused":
            mode = "cpu"
            try:
                from .qwen_fused import install
                install(patched)
            except (ImportError, AttributeError, RuntimeError, OSError, TypeError) as exc:
                logging.warning("[Finback] Qwen fusion unavailable. Using CPU prefix only: %s", exc)
                patched = model.clone()
        _reuse_prefix(patched, mode)
        return io.NodeOutput(patched)

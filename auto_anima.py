"""Optional FP16 projection regions for ten-step BF16 Anima Turbo."""
import logging

import torch
from comfy_api.latest import io

from .compatibility import nvidia_device


def compatible(model, latent, schedule):
    device = model.load_device
    if not nvidia_device(device):
        return False
    import comfy_kitchen as ck
    from comfy import ops, model_base
    from comfy.ldm.anima.model import Anima
    from comfy.ldm.cosmos.predict2 import Attention, Block, GPT2FeedForward
    from comfy.patcher_extension import WrappersMP
    from comfy import model_management as mm

    if schedule != (10, 1.0, "euler", "simple", 1.0):
        return False
    if latent["samples"].shape != (1, 4, 152, 104) or "noise_mask" in latent:
        return False
    if type(model.model) is not model_base.Anima or model.model.get_dtype_inference() != torch.bfloat16:
        return False
    if model.patches or model.hook_patches or model.object_patches or model.get_all_wrappers(WrappersMP.DIFFUSION_MODEL):
        return False
    if any(k in model.model_options for k in ("model_function_wrapper", "sampler_calc_cond_batch_function",
                                               "disable_cfg1_optimization")):
        return False
    if torch.cuda.get_device_capability(device) != (12, 0):
        return False
    if mm.get_total_memory(device) < 7.5 * 2**30 or mm.get_free_memory(device) < 1024 * 2**20:
        return False
    cuda = ck.list_backends().get("cuda", {})
    if not cuda.get("available") or cuda.get("disabled") or "fp16_linear" not in cuda.get("capabilities", ()):
        return False
    if not hasattr(ops, "CastBiasWeightContext") or torch.backends.cuda.matmul.allow_fp16_accumulation:
        return False
    net = model.model.diffusion_model
    if type(net) is not Anima or len(net.blocks) != 28 or "_forward" in vars(net):
        return False
    if any("forward" in vars(m) or m._forward_hooks or m._forward_pre_hooks for m in net.modules()):
        return False
    for block in net.blocks:
        if type(block) is not Block or type(block.mlp) is not GPT2FeedForward:
            return False
        if type(block.self_attn) is not Attention or type(block.cross_attn) is not Attention:
            return False
        layers = (block.self_attn.q_proj, block.self_attn.k_proj, block.self_attn.v_proj,
                  block.self_attn.output_proj, block.cross_attn.q_proj, block.cross_attn.output_proj,
                  block.mlp.layer1, block.mlp.layer2)
        if any(layer.weight.dtype != torch.bfloat16 or layer.bias is not None
               or getattr(layer, "quant_format", None) for layer in layers):
            return False
        if block.mlp.layer1.weight.shape != (8192, 2048) or block.mlp.layer2.weight.shape != (2048, 8192):
            return False
    return True


class View:
    """Delegate to the original model without writing any shared module attributes."""

    def __init__(self, source):
        self.source = source

    def __getattr__(self, name):
        return getattr(self.source, name)


class AttentionView(View):
    def __init__(self, source, project):
        super().__init__(source)
        self.project = project
        self.shared = None

    def q_proj(self, x):
        half = x.half()
        if self.source.is_selfattn:
            self.shared = x, half
        return self.project(self.source.q_proj, half).to(x.dtype)

    def kv(self, layer, x):
        if not self.source.is_selfattn:
            return layer(x)
        half = self.shared[1] if self.shared and self.shared[0] is x else x.half()
        return self.project(layer, half).to(x.dtype)

    def k_proj(self, x):
        return self.kv(self.source.k_proj, x)

    def v_proj(self, x):
        self_input = self.kv(self.source.v_proj, x)
        self.shared = None
        return self_input

    def output_proj(self, x):
        return self.project(self.source.output_proj, x.half()).to(x.dtype)

    def compute_qkv(self, *args, **kwargs):
        return type(self.source).compute_qkv(self, *args, **kwargs)

    def compute_attention(self, *args, **kwargs):
        return type(self.source).compute_attention(self, *args, **kwargs)

    def __call__(self, *args, **kwargs):
        try:
            return type(self.source).forward(self, *args, **kwargs)
        finally:
            self.shared = None


class BlockView(View):
    def __init__(self, block, project):
        super().__init__(block)
        self.project = project
        self.self_attn = AttentionView(block.self_attn, project)
        self.cross_attn = AttentionView(block.cross_attn, project)

    def mlp(self, x):
        layers = self.source.mlp
        hidden = self.project(layers.layer1, x.half())
        return self.project(layers.layer2, layers.activation(hidden)).to(x.dtype)

    def __call__(self, *args, **kwargs):
        return type(self.source).forward(self, *args, **kwargs)


class HalfRegions:
    def __init__(self):
        from comfy.ops import CastBiasWeightContext
        from comfy_kitchen import fp16_linear
        self.cast = CastBiasWeightContext
        self.linear = fp16_linear
        self.steps = 0
        self.count = 0
        self.disabled = False

    def project(self, layer, x):
        with self.cast(layer, x, offloadable=True) as (weight, bias):
            result = self.linear(x, weight, bias)
        self.count += 1
        return result

    def __call__(self, executor, x, *args, **kwargs):
        self.steps += 1
        options = kwargs.get("transformer_options", {})
        if (self.disabled or executor.idx + 1 != len(executor.wrappers)
                or x.dtype != torch.bfloat16 or x.shape != (1, 16, 1, 152, 104)
                or options.get("patches") or options.get("patches_replace")
                or options.get("cond_or_uncond") != [0] or self.steps > 10):
            if not self.disabled:
                logging.info("[Finback] Anima fallback, step=%s shape=%s dtype=%s", self.steps, x.shape, x.dtype)
            self.disabled = True
            return executor(x, *args, **kwargs)
        if self.steps <= 3:
            return executor(x, *args, **kwargs)
        net = executor.class_obj
        view = View(net)
        view.blocks = [BlockView(block, self.project) for block in net.blocks]
        try:
            result = type(net)._forward(view, x, *args, **kwargs)
            if torch.isfinite(result).all().item():
                return result
            del result
            logging.warning("[Finback] Anima nonfinite prediction, retrying this step in BF16")
        except (AttributeError, TypeError, NotImplementedError) as exc:
            logging.warning("[Finback] Anima backend mismatch: %s", type(exc).__name__)
        self.disabled = True
        return executor(x, *args, **kwargs)


class FinbackAutoAnima(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="FinbackAutoAnima", category="Finback/internal", is_dev_only=True,
            inputs=[
                io.Model.Input("model"), io.Conditioning.Input("positive"),
                io.Conditioning.Input("negative"), io.Latent.Input("latent_image"),
                io.Int.Input("seed", default=0, min=0, max=0xffffffffffffffff, control_after_generate=True),
                io.Int.Input("steps", default=10, min=1, max=10000), io.Float.Input("cfg", default=1.0),
                io.String.Input("sampler_name", default="euler"), io.String.Input("scheduler", default="simple"),
                io.Float.Input("denoise", default=1.0),
            ], outputs=[io.Latent.Output()],
        )

    @classmethod
    def execute(cls, model, positive, negative, latent_image, seed, steps, cfg,
                sampler_name, scheduler, denoise):
        from nodes import common_ksampler

        tracker = None
        try:
            from comfy.patcher_extension import WrappersMP
            if compatible(model, latent_image, (steps, cfg, sampler_name, scheduler, denoise)):
                tracker = HalfRegions()
                model = model.clone()
                model.add_wrapper_with_key(WrappersMP.DIFFUSION_MODEL, "finback_anima", tracker)
        except (ImportError, OSError, KeyError, TypeError, ValueError, AttributeError, RuntimeError) as exc:
            logging.info("[Finback] Anima unavailable: %s", type(exc).__name__)
            tracker = None
        result = common_ksampler(model, seed, steps, cfg, sampler_name, scheduler,
                                 positive, negative, latent_image, denoise=denoise)
        status = "Anima 原路径"
        if tracker and tracker.count:
            status = f"Anima 近似投影 {tracker.count}/1568"
            if tracker.disabled:
                status += " · 已回退"
        logging.info("[Finback] %s", status)
        return io.NodeOutput(result[0], ui={"finback_auto": [status]})

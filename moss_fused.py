"""Optional projection fusion for batch-one MOSS Image SFT text-to-image."""
import logging

import torch
import comfy_kitchen as ck
from comfy import model_prefetch, ops
from comfy.ldm.moss_image.model import AttentionTensorContainer, modulate, optimized_attention

from .ordered import OrderedProjection


def block_forward(block, backend, first):
    original = block.forward
    proj = block.proj
    down = proj["ffn_down"]
    disabled = False

    def forward(x, mod, pe, transformer_options=None, ref=None, ref_kv=None, kv_out=None, mask=None):
        nonlocal disabled, first
        options = {} if transformer_options is None else transformer_options
        if (disabled or ref is not None or ref_kv is not None or kv_out is not None
                or torch.is_grad_enabled() or not x.is_cuda or x.dtype != torch.bfloat16
                or x.shape[0] != 1 or x.device != backend.lookup.device
                or getattr(down, "_full_precision_mm", False) or getattr(down, "comfy_force_forward", False)):
            return original(x, mod, pe, options, ref, ref_kv, kv_out, mask)

        try:
            q, k, v = proj["qkv"](modulate(x, block.norm1, mod, 0, None)).chunk(3, dim=-1)
            heads = block.num_heads
            shape = (*q.shape[:2], heads, -1)
            with ops.CastBiasWeightContext(block.q_norm, q, offloadable=True) as (qw, _):
                with ops.CastBiasWeightContext(block.k_norm, k, offloadable=True) as (kw, _):
                    ck.rms_rope_split_half_(q.view(shape), k.view(shape), pe, qw, kw, epsilon=block.q_norm.eps)
            out = optimized_attention(AttentionTensorContainer(q), AttentionTensorContainer(k),
                                      AttentionTensorContainer(v), heads, mask=mask, transformer_options=options,
                                      preferred_attention=block.comfy_attention)
            del q, k, v
            hidden = ops.linear_input_act(proj["o"], out, None, residual=x, residual_scale=mod[2])
            del out
            y = proj["ffn_up_gate"](modulate(hidden, block.norm2, mod, 3, None))
            # Request the current LoRA-adjusted, requantized weight on every call.
            with ops.CastBiasWeightContext(down, y, offloadable=True, compute_dtype=y.dtype,
                                           want_requant=True) as (weight, bias):
                params = getattr(weight, "_params", None)
                if (bias is not None or not getattr(params, "convrot", False)
                        or params.convrot_groupsize != 256 or getattr(down, "pre_quant_scale", None) is not None):
                    raise ValueError("Expected INT8 ConvRot without bias or pre-scaling")
                result = backend.situ(y, weight._qdata, params.scale, hidden, mod[5])
            if first:
                logging.info("[Finback] MOSS fused SiTU and in-place QK active.")
                first = False
            return result
        except (AttributeError, ValueError, NotImplementedError, TypeError) as exc:
            disabled = True
            logging.warning("[Finback] Using native MOSS block after projection mismatch: %s", exc)
            return original(x, mod, pe, options, ref, ref_kv, kv_out, mask)

    return forward


def install(patcher):
    device = patcher.load_device
    model = patcher.get_model_object("diffusion_model")
    if device.type != "cuda" or model_prefetch.malloc_graph_enabled(device):
        logging.info("[Finback] MOSS fusion needs CUDA with --disable-comfy-compiler.")
        return
    if not hasattr(ck, "rms_rope_split_half_"):
        raise AttributeError("comfy-kitchen in-place RoPE unavailable")
    paths = []
    for i, block in enumerate(model.layers):
        path = f"diffusion_model.layers.{i}.forward"
        down = block.proj["ffn_down"]
        params = getattr(down.weight, "_params", None)
        if (not block.fused_qkv or path in patcher.object_patches or not getattr(params, "convrot", False)
                or params.convrot_groupsize != 256 or down.weight.shape[1] != 8192):
            logging.info("[Finback] Using native MOSS blocks for this projection layout.")
            return
        paths.append(path)
    with torch.cuda.device(device):
        backend = OrderedProjection(situ_gate=True)
    for i, path in enumerate(paths):
        patcher.add_object_patch(path, block_forward(model.layers[i], backend, i == 0))
    logging.info("[Finback] MOSS fusion available in %d blocks.", len(paths))

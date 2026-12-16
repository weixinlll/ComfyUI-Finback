"""Optional image-only projections for Qwen Image 2.1 INT8 ConvRot."""
from copy import copy
import logging

import torch
from comfy import model_prefetch, ops
from comfy.ldm.qwen_image21.model import _modulated_norm

from .ordered import OrderedProjection


def compatible(layer):
    weight = getattr(layer, "weight", None)
    params = getattr(weight, "_params", None)
    return (
        getattr(params, "convrot", False) and params.convrot_groupsize == 256
        and weight._qdata.dtype == torch.int8 and params.scale.numel() == weight.shape[0]
        and layer.bias is None and getattr(layer, "pre_quant_scale", None) is None
        and not getattr(layer, "_full_precision_mm", False)
        and not getattr(layer, "comfy_force_cast_weights", False)
        and not layer.weight_function and not layer.bias_function
    )


def shared_input(backend, x, layers):
    rows = x.flatten(0, 1).contiguous()
    codes, scales = backend.quantize(rows)
    results = []
    for layer in layers:
        with ops.CastBiasWeightContext(layer, x, offloadable=True, compute_dtype=x.dtype,
                                       want_requant=True) as (weight, bias):
            if bias is not None:
                raise ValueError("Expected a bias-free Qwen projection")
            results.append(backend.project(x, weight._qdata, weight._params.scale, codes, scales))
    return results


def image_forward(block, backend, model):
    original = type(block).forward.__get__(block)
    attn, mlp = block.attn, block.img_mlp
    qkv = (attn.to_q, attn.to_k, attn.to_v)
    pair = (mlp.gate_layer, mlp.proj)
    layers = (*qkv, *pair, mlp.out)
    failed = False
    log_first_call = block is model.transformer_blocks[0]

    def forward(x, mod, pe, attn_fn, prefix_len, transformer_options):
        nonlocal failed, log_first_call
        current = model.current_patcher
        if (failed or prefix_len or x.shape != (1, 4096, 4096) or x.dtype != torch.bfloat16
                or not x.is_cuda or torch.is_grad_enabled() or current.patches or current.hook_patches
                or current.weight_wrapper_patches or not all(map(compatible, layers))):
            return original(x, mod, pe, attn_fn, prefix_len, transformer_options)
        scale1, gate1, scale2, gate2, zero = mod
        try:
            y = _modulated_norm(block.img_norm1, x, scale1, 0, zero)
            projections = dict(zip(("q", "k", "v"), shared_input(backend, y, qkv)))
            # The native attention still performs RMSNorm, RoPE and prefix K/V lookup.
            proxy = copy(attn)
            proxy.__dict__.update(to_q=lambda _: projections.pop("q"), to_k=lambda _: projections.pop("k"),
                                  to_v=lambda _: projections.pop("v"))

            def add_skip(z):
                return ops.linear_input_act(attn.to_out[0], z, None, residual=x, residual_scale=gate1[1])

            proxy.__dict__["to_out"] = [add_skip]
            hidden = proxy(y, pe, attn_fn, 0, transformer_options)
            del projections, proxy, y
            y = _modulated_norm(block.img_norm2, hidden, scale2, 0, zero)
            gate, up = shared_input(backend, y, pair)
            del y
            with ops.CastBiasWeightContext(mlp.out, up, offloadable=True, compute_dtype=up.dtype,
                                           want_requant=True) as (weight, bias):
                result = backend(up, weight._qdata, weight._params.scale, residual=hidden,
                                 gate=gate2[1], activation_gate=gate)
            if log_first_call:
                logging.info("[Finback] Qwen fused INT8 image forward active.")
                log_first_call = False
            return result
        except (ValueError, AttributeError, NotImplementedError) as exc:
            failed = True
            logging.warning("[Finback] Using native Qwen block after projection mismatch: %s", exc)
        return original(x, mod, pe, attn_fn, prefix_len, transformer_options)

    return forward


def install(patcher):
    device = patcher.load_device
    if model_prefetch.malloc_graph_enabled(device):
        logging.info("[Finback] Qwen fusion requires --disable-comfy-compiler. Using CPU prefix only.")
        return
    model = patcher.get_model_object("diffusion_model")
    targets = []
    for index, block in enumerate(model.transformer_blocks):
        attn, mlp = block.attn, block.img_mlp
        if mlp.fused or not all(map(compatible, (attn.to_q, attn.to_k, attn.to_v,
                                                 mlp.gate_layer, mlp.proj, mlp.out))):
            continue
        targets.append((index, block))
    if not targets:
        logging.info("[Finback] No matching Qwen INT8 ConvRot layers. Using CPU prefix only.")
        return
    with torch.cuda.device(device):
        backend = OrderedProjection(silu_gate=True)
    for index, block in targets:
        path = f"diffusion_model.transformer_blocks.{index}.forward"
        patcher.add_object_patch(path, image_forward(block, backend, model))
    logging.info("[Finback] Qwen fused INT8 projections available in %d blocks.", len(targets))

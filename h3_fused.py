"""Optional H3 video input fusion. Imported only when h3_fused is selected."""
import logging

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _prepare(x, scale, y, maxima, stride, width: tl.constexpr, swiglu: tl.constexpr,
             tile: tl.constexpr):
    prog = tl.program_id(0)
    groups = tl.cdiv(width, tile)
    row = prog // groups
    col = (prog % groups) * tile + tl.arange(0, tile)
    valid = col < width
    offset = row * stride + col
    a = tl.load(x + offset, valid, 0.).to(tl.float32)
    if swiglu:
        b = tl.load(x + offset + width, valid, 0.).to(tl.float32)
        # Round at the same boundaries as silu(gate).mul_(up) in ComfyUI.
        gate = libdevice.div_rn(a, 1.0 + libdevice.exp(-a)).to(tl.bfloat16)
        a = (gate.to(tl.float32) * b).to(tl.bfloat16).to(tl.float32)
    factor = tl.load(scale + col, valid, 0.).to(tl.float32)
    out = (a * factor).to(tl.bfloat16)
    tl.store(y + row * width + col, out, valid)
    tl.store(maxima + prog, tl.max(tl.abs(out.to(tl.float32)), axis=0))


def prepare(x, factor, swiglu=False):
    width = factor.numel()
    tile = 2048
    count = x.shape[0] * triton.cdiv(width, tile)
    out = x.new_empty((x.shape[0], width))
    maxima = x.new_empty(count)
    with torch.cuda.device(x.device):
        _prepare[(count,)](x, factor, out, maxima, x.stride(0), width, swiglu, tile,
                           num_warps=4, enable_reflect_ftz=False)
    # Keep the BF16 division from TensorCoreNVFP4Layout.quantize.
    return out, maxima.amax() / (448.0 * 6.0)


def _eligible(linear):
    scale = getattr(linear, "pre_quant_scale", None)
    return (getattr(linear, "quant_format", None) == "nvfp4"
            and getattr(linear, "layout_type", None) == "TensorCoreNVFP4Layout"
            and scale is not None and scale.is_contiguous()
            and scale.numel() == linear.in_features and scale.shape[-1] == linear.in_features
            and getattr(linear, "input_scale", None) is None
            and not linear._full_precision_mm and not linear.weight_function and not linear.bias_function
            and not getattr(linear, "comfy_force_cast_weights", False)
            and not getattr(linear, "comfy_force_forward", False))


def install(patched):
    from comfy import model_management, ops

    network = patched.get_model_object("diffusion_model")
    if type(network).__name__ != "MiniMaxH3Model":
        raise ValueError("h3_fused requires a MiniMax H3 video model.")
    if not model_management.supports_nvfp4_compute(model_management.get_torch_device()):
        raise ValueError("h3_fused requires NVIDIA NVFP4 compute. Choose sage for ordinary H3 video.")

    def projection(linear, x, fallback, swiglu=False):
        if (model_management.in_training or x.requires_grad or not x.is_cuda or x.dtype != torch.bfloat16
                or isinstance(x, ops.QuantizedTensor) or x.ndim != 2 or not x.is_contiguous()
                or not 0 < x.numel() < 2**31 or x.shape[1] != linear.in_features * (2 if swiglu else 1)
                or not _eligible(linear)):
            if swiglu:
                return ops.linear_input_act(linear, x, "swiglu")
            return fallback(x)
        ops.run_every_op()
        factor = model_management.cast_to_device(linear.pre_quant_scale, x.device, x.dtype)
        smooth, scale = prepare(x, factor, swiglu)
        quantized = ops.QuantizedTensor.from_float(smooth, linear.layout_type, scale=scale)
        del smooth
        return linear.forward_comfy_cast_weights(quantized, compute_dtype=x.dtype, want_requant=True)

    count = 0
    names = ("attn.qkv_proj", "attn.out_proj", "mlp.fc1", "mlp.fc2")
    for index, layer in enumerate(network.blocks):
        root = f"diffusion_model.blocks.{index}."
        if any(key.startswith(root) for key in patched.object_patches):
            continue
        if not all(_eligible(layer.get_submodule(name)) for name in names):
            continue
        for name in names[:-1]:
            linear = layer.get_submodule(name)
            path = root + name + ".forward"
            original = patched.get_model_object(path)

            def forward(input, op=linear, fallback=original):
                return projection(op, input, fallback)

            patched.add_object_patch(path, forward)

        def mlp(x, module=layer.mlp):
            return projection(module.fc2, module.fc1(x), None, swiglu=True)

        patched.add_object_patch(root + "mlp.forward", mlp)
        count += 1
    if not count:
        raise ValueError("h3_fused needs H3 NVFP4 blocks with pre_quant_scale. Choose sage for this model.")
    logging.info("[Finback] H3 fusion selected for %d NVFP4 blocks (BF16 inference).", count)

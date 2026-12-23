"""Checked Qwen prefix rematerialization inside the target's weight window."""
from contextlib import contextmanager, ExitStack
from contextvars import ContextVar
import logging

import torch

from .schedule import UnsupportedPair, _paired_allocations, notify_paired


def valid_weight(weight):
    params = getattr(weight, "_params", None)
    data = getattr(weight, "_qdata", None)
    return (getattr(params, "convrot", False) and params.convrot_groupsize == 256
            and params.scale.numel() == 4096 and data is not None and data.dtype == torch.int8
            and data.shape == (4096, 4096) and data.is_contiguous())


def project(module, codes, scales, dtype):
    """Reuse the exact integer operands of the native ConvRot kernel."""
    from comfy import ops
    from comfy_kitchen.backends import cuda as ck

    with ops.CastBiasWeightContext(module, input=None, dtype=module.weight.dtype,
                                   device=codes.device, bias_dtype=dtype, offloadable=True,
                                   compute_dtype=dtype, want_requant=True) as (weight, bias):
        if bias is not None or not valid_weight(weight):
            raise UnsupportedPair("projection format")
        matrix = weight._qdata
        ws = weight._params.scale.contiguous()
        out = torch.empty(codes.shape, device=codes.device, dtype=dtype)
        empty = ck._empty_cuda_tensor(codes.device, dtype)
        wrap = ck._wrap_for_dlpack
        args = (ck.DTYPE_TO_CODE[dtype], torch.cuda.current_stream(codes.device).cuda_stream)
        ok = ck._C.cutlass_int8_dequant(wrap(codes), wrap(matrix), wrap(scales),
                                       wrap(ws), wrap(empty), wrap(out), *args)
        if not ok:
            accum = torch.empty_like(codes, dtype=torch.int32)
            ck._C.cublas_gemm_int8(wrap(codes), wrap(matrix), wrap(accum),
                                   wrap(ck.get_cublas_workspace()), args[-1])
            ck._C.dequantize_int8_linear(wrap(accum), wrap(scales), wrap(ws),
                                         wrap(empty), wrap(out), *args)
        return out.unsqueeze(0)


def reconstruct(attn, payload, pe, dtype):
    from comfy import ops, quant_ops

    raw = payload.flatten()
    rows = pe.shape[1]
    if raw.numel() != rows * 4100:
        raise UnsupportedPair("row count")
    codes = raw[:rows*4096].view(rows, 4096)
    scales = raw[rows*4096:].view(torch.float32).view(rows, 1)
    key = project(attn.to_k, codes, scales, dtype).view(1, rows, attn.heads, 128)
    value = project(attn.to_v, codes, scales, dtype).view_as(key)
    norm, _, stream = ops.cast_bias_weight(attn.norm_k, key, offloadable=True)
    try:
        _, key = quant_ops.ck.rms_rope(key.clone(), key, pe, norm, norm, attn.norm_k.eps)
    finally:
        ops.uncast_bias_weight(attn.norm_k, norm, None, stream)
    return torch.stack([key, value], dim=1)


class Capture:
    def put(self, index, tensor):
        self.value = tensor


def prefill(branch, index, block):
    from comfy_kitchen.backends import cuda as ck
    rows = branch.slot.cache_shape[2]
    capture = Capture()

    def encode(module, args):
        x = args[0]
        if args[3] != rows or x.shape != (1, rows, 4096):
            raise UnsupportedPair("prefix shape")
        codes, scales = ck.quantize_int8_rowwise_convrot64(x[0].contiguous(), 256)
        raw = torch.cat([codes.flatten(), scales.view(torch.int8).flatten()])
        branch.cache.put(index, raw.view(1, 1, rows, 4100))

    attn = branch.qwen.block_causal_attention(branch.segments, branch.options, capture, index, rows)
    hook = block.attn.register_forward_pre_hook(encode)
    try:
        branch.prefix = block(branch.prefix, branch.mod, branch.slot.rope, attn, rows, branch.options)
    finally:
        hook.remove()
    return capture.value


class Request:
    """The original condition dictionaries always point to native slots."""

    def __init__(self, patcher, full, stack):
        from comfy.ldm.qwen_image21 import model as qwen
        self.patcher = patcher
        self.full = full
        self.stack = stack
        self.slots = {}
        self.checks = []
        for original in full.slots:
            shape = (1, 1, original.cache_shape[2], 4100)
            self.slots[original] = qwen.PrefixCacheSlot(shape, len(original), torch.int8, "default")
        self.active = True
        self.allocate(qwen.KVCacheModel(list(self.slots.values())))

    def allocate(self, cache):
        from comfy import model_management
        with model_management.cuda_device_context(self.patcher.load_device):
            self.stack.enter_context(self.patcher.writable_model(cache))

    def accepts(self, options):
        sigmas = options.get("transformer_options", {}).get("sample_sigmas")
        return sigmas is not None and len(sigmas) == 9

    def slot_for(self, original):
        if original not in self.slots:
            raise UnsupportedPair("unknown slot")
        return self.slots[original]

    def restore(self, reason):
        logging.info("[Finback] operand fallback: %s", reason)
        self.active = False
        # Close and synchronize the temporary VBAR before allocating the original cache.
        self.stack.close()
        self.slots.clear()
        self.checks.clear()
        self.allocate(self.full)

    def materialize(self, branch, index, block):
        if branch.fresh:
            original = prefill(branch, index, block)
        payload = branch.cache.take(index, branch.device, torch.int8, 1)
        restored = reconstruct(block.attn, payload, branch.slot.rope, branch.dtype)
        if not branch.fresh:
            return restored
        if restored.shape != original.shape or restored.dtype != original.dtype:
            raise UnsupportedPair("projection shape")
        self.checks.append((restored.view(torch.uint8) == original.view(torch.uint8)).all())
        return original

    def verify(self):
        # Only the original K/V were consumed on this first step.
        if len(self.checks) != 64 or not torch.stack(self.checks).all().item():
            self.restore("prefix mismatch")
        else:
            self.checks.clear()
            logging.info("[Finback] operand verified 64/64")


def eligible(patcher, shape, conds):
    from comfy.cli_args import args
    from comfy import model_management

    allocation = getattr(patcher.model, "dynamic_vbars", {}).get(patcher.load_device)
    if (allocation not in _paired_allocations or tuple(shape[-2:]) != (28, 28)
            or shape[0] != 1 or set(conds) != {"positive", "negative"}
            or not args.disable_comfy_compiler or not args.disable_pinned_memory or args.disable_fast_disk
            or args.vram_headroom or args.reserve_vram is not None or model_management.NUM_STREAMS != 2
            or patcher.get_additional_models_with_key("multigpu") or patcher.object_patches
            or patcher.model.get_dtype_inference() != torch.bfloat16):
        return False
    contexts = []
    for group in conds.values():
        if len(group) != 1:
            return False
        fields = group[0]["model_conds"]
        if "ref_latents" not in fields or len(fields["ref_latents"].cond) != 2:
            return False
        if "c_crossattn" not in fields:
            return False
        contexts.append(fields["c_crossattn"])
    # The interleaver rejects these same processed conditions in ready().
    # Leave native scheduling in control before opening a temporary VBAR.
    if contexts[0].can_concat(contexts[1]):
        logging.info("[Finback] operand bypass: compatible contexts")
        notify_paired("native", paired=False)
        return False
    net = patcher.model.diffusion_model
    for block in net.transformer_blocks:
        if block.attn.heads != 32 or block.attn._forward_pre_hooks or block.attn._forward_hooks:
            return False
        for layer in (block.attn.to_k, block.attn.to_v):
            if layer.bias is not None or not valid_weight(layer.weight):
                return False
    return True


def select(patcher, full):
    from comfy import model_management
    from .placement import rematerialization_margin

    if len(full.slots) != 2:
        return False
    rows = 0
    for slot in full.slots:
        n = slot.cache_shape[2]
        if (not 1 <= n <= 1664 or slot.cache_shape != (1, 2, n, 32, 128) or len(slot) != 32
                or slot.cache_dtype != "default"):
            return False
        rows += n
    device = patcher.load_device
    total = torch.cuda.get_device_properties(device).total_memory
    capacity = min(total, patcher.get_free_memory(device)) - model_management.minimum_inference_memory()
    # Conservative local development estimates, including the per-layer launch cost.
    # The two target branches already require both projection matrices at each site.
    margin = rematerialization_margin(
        capacity=capacity, live=patcher.model_size(), cached=rows * 32 * 16384,
        operand=rows * 32 * 4100, workspace=96 * 2**20, absent_producer=0,
        windows=8, rebuild_ms=64 * 0.90, exposed_ms_per_mib=0.070)
    logging.info("[Finback] operand rows=%d capacity=%.1f MiB margin=%.1f ms",
                 rows, capacity / 2**20, margin)
    return margin > 0


def enable(patcher):
    from comfy import model_management, ops, quant_ops
    from comfy_kitchen.backends import cuda as ck

    if ("writable_models" in vars(patcher) or not hasattr(ops, "CastBiasWeightContext")
            or not hasattr(quant_ops.ck, "rms_rope") or not hasattr(ck, "_C")
            or not all(hasattr(ck, name) for name in ("_wrap_for_dlpack", "_empty_cuda_tensor",
                        "DTYPE_TO_CODE", "get_cublas_workspace", "quantize_int8_rowwise_convrot64"))
            or not all(hasattr(ck._C, name) for name in ("cutlass_int8_dequant",
                        "cublas_gemm_int8", "dequantize_int8_linear", "quantize_int8_rowwise_convrot64"))):
        return None
    native = patcher.writable_models
    current = ContextVar("finback_operand", default=None)

    @contextmanager
    def writable(conds, shape, options):
        if not eligible(patcher, shape, conds):
            with native(conds, shape, options):
                yield
            return
        device = patcher.load_device
        full = patcher.model.get_writable_model(conds, shape, options, device)
        if full is None:
            yield
            return
        with ExitStack() as stack:
            if not select(patcher, full):
                with model_management.cuda_device_context(device):
                    stack.enter_context(patcher.writable_model(full))
                yield
                return
            request = Request(patcher, full, stack)
            token = current.set(request)
            try:
                yield
            finally:
                current.reset(token)

    patcher.writable_models = writable
    return current

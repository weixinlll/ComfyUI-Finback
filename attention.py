import logging
import math
import statistics

import torch

from comfy.ldm.modules.attention import get_attention_function


PORTABLE = ("pytorch", "sub_quad", "split")
BACKENDS = ["pytorch", "flash", "comfy_kitchen_int8", "sage", "xformers", "sub_quad", "split"]
MODES = ["quality", "auto", "native", *BACKENDS]
MAX_SHAPES = 12
PROBE_ERRORS = (RuntimeError, ValueError, NotImplementedError, ImportError, AssertionError)


def registered_backends():
    return {name: fn for name in BACKENDS if (fn := get_attention_function(name, None)) is not None}


def _measure(fn, args, kwargs):
    # Include layout conversion, quantization and output reshape in each timing.
    result = fn(*args, **kwargs)
    events = [torch.cuda.Event(enable_timing=True) for _ in range(6)]
    events[0].record()
    for event in events[1:]:
        fn(*args, **kwargs)
        event.record()
    events[-1].synchronize()
    return result, statistics.median(a.elapsed_time(b) for a, b in zip(events, events[1:]))


def _relative_error(result, reference):
    if result.shape != reference.shape or result.dtype != reference.dtype:
        return math.inf
    if not torch.isfinite(result).all().item():
        return math.inf
    # Sample along the token axis to bound the error check's FP32 workspace.
    stride = max(1, math.ceil(reference.numel() / 131072))
    expected = reference[..., ::stride, :].float()
    actual = result[..., ::stride, :].float()
    norm = torch.linalg.vector_norm
    return (norm(actual - expected) / norm(expected).clamp_min(1e-8)).item()


class AttentionRouter:
    """One routing table per patched model, holding names and shapes only."""

    def __init__(self, mode):
        self.mode = mode
        self.native = get_attention_function("optimized")
        self.backends = registered_backends()
        self.choices = {}
        if mode not in ("native", "quality", "auto") and mode not in self.backends:
            logging.warning("[Finback] %s unavailable, using native attention.", mode)

    def _candidates(self, device, dim):
        if self.mode == "sage" and dim > 128:
            return []
        if self.mode not in ("quality", "auto"):
            return [self.mode] if self.mode in self.backends else []
        names = ["pytorch"]
        if torch.version.cuda and torch.cuda.get_device_capability(device)[0] >= 8:
            names.extend(["flash", "xformers"])
            if self.mode == "auto" and dim in (64, 128):
                names.extend(["comfy_kitchen_int8", "sage"])
        return [name for name in names if name in self.backends]

    def _select(self, args, kwargs, dim, protected):
        q, k = args[:2]
        names = self._candidates(q.device, dim)
        if protected:
            return "flash" if "flash" in names else "pytorch"
        if len(names) < 2:
            return names[0] if names else None
        free, _ = torch.cuda.mem_get_info(q.device)
        if free < 256 * 2**20 + 4 * q.nbytes:
            logging.info("[Finback] Low VRAM, skipping calibration for %s.", tuple(q.shape))
            return None

        try:
            reference, elapsed = _measure(self.backends["pytorch"], args, kwargs)
        except PROBE_ERRORS as exc:
            logging.warning("[Finback] SDPA probe failed, using native attention: %s", exc)
            return None
        results = [("pytorch", elapsed, 0.0)]
        timings = [f"pytorch={elapsed:.3f}ms"]
        for name in names[1:]:
            try:
                result, ms = _measure(self.backends[name], args, kwargs)
                error = _relative_error(result, reference)
                del result
            except PROBE_ERRORS as exc:
                logging.warning("[Finback] Probe %s skipped: %s", name, exc)
                continue
            ok = math.isfinite(error) and error <= 0.0125
            timings.append(f"{name}={ms:.3f}ms err={error:.2%}" + ("" if ok else " rejected"))
            if ok:
                results.append((name, ms, error))
        # Compare all backends before breaking timing ties by error.
        cutoff = 1.07 * min(ms for _, ms, _ in results)
        close = [item for item in results if item[1] <= cutoff]
        winner = min(close, key=lambda item: (item[2], item[1]))[0]
        logging.info("[Finback] %s %s Q%s K%s -> %s | %s", q.device, q.dtype,
                     tuple(q.shape), tuple(k.shape), winner, " | ".join(timings))
        return winner

    def __call__(self, q, k, v, heads, mask=None, attn_precision=None, skip_reshape=False,
                 skip_output_reshape=False, **kwargs):
        args = (q, k, v, heads)
        kwargs.update(mask=mask, attn_precision=attn_precision, skip_reshape=skip_reshape,
                      skip_output_reshape=skip_output_reshape)
        if (torch.compiler.is_compiling() or mask is not None
                or kwargs.get("enable_gqa") or kwargs.get("low_precision_attention") is False
                or attn_precision is not None or q.dtype not in (torch.float16, torch.bfloat16, torch.float32)
                or k.dtype != q.dtype or v.dtype != q.dtype or q.ndim != (4 if skip_reshape else 3)
                or k.shape != v.shape or q.shape[-1] != k.shape[-1]):
            return self.native(*args, **kwargs)

        dim = q.shape[-1] if skip_reshape else q.shape[-1] // heads
        if dim % 8 or dim > 256 or (skip_reshape and q.shape[1] != k.shape[1]):
            return self.native(*args, **kwargs)

        options = kwargs.get("transformer_options") or {}
        protected = self.mode == "auto" and options.get("finback_protect", False)
        key = (q.device, q.dtype, heads, q.shape, k.shape, q.stride(), k.stride(), v.stride(),
               skip_reshape, skip_output_reshape, kwargs.get("scale"), protected)
        portable = q.device.type != "cuda" or not torch.version.cuda or q.dtype == torch.float32
        rocm_int8 = (torch.version.hip and q.device.type == "cuda" and q.dtype != torch.float32
                     and self.mode == "comfy_kitchen_int8")
        if portable and self.mode not in PORTABLE and not rocm_int8:
            return self.native(*args, **kwargs)
        if key not in self.choices:
            if len(self.choices) >= MAX_SHAPES:
                return self.native(*args, **kwargs)
            if portable:
                self.choices[key] = self.mode if self.mode in self.backends else None
            else:
                with torch.cuda.device(q.device):
                    if torch.cuda.is_current_stream_capturing():
                        return self.native(*args, **kwargs)
                    self.choices[key] = self._select(args, kwargs, dim, protected)

        name = self.choices[key]
        if name is None:
            return self.native(*args, **kwargs)
        try:
            return self.backends[name](*args, **kwargs)
        except PROBE_ERRORS as exc:
            self.choices[key] = None
            logging.warning("[Finback] %s failed, using native attention: %s", name, exc)
        return self.native(*args, **kwargs)

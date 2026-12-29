"""Paper 1 Generalized Exact-Repair Attention Router & Multi-Backend Selector.

Zero model hardcoding, zero templates. Implements every Paper 1 + Stage 2D + Peer-Group
Packing discovery in a single fail-closed runtime router:

  1. Generalized Triton Online Risk Kernel (`_online_risk_kernel`):
     Supports D in {64, 128}, M in {32, 64}, T in {16, 32, 64}, arbitrary N_q / N_kv / scale,
     and BOTH BF16 (low-16-bit midpoint 0x8000) and FP16 (low-13-bit midpoint 0x1000 with
     conservative subnormal margin = 0), with `enable_fp_fusion=False` on strict paths.

  2. Automatic Zero-Substitution & Cross-Query Peer-Group Discovery (Paper 1 §5.1-5.2):
     Probes C_safe in {128, 64} at both head and interior positions. If direct subset
     re-evaluation shows cross-query mismatch, runs an equal-length perturbation probe to
     discover deterministic peer-group offsets and verifies peer-group-packed repair.

  3. Strict `tail_direct`-Only Split-Tail Exact Repair (Stage 2D):
     When N_q % C_safe != 0 (e.g. Z-Image N=4128), ONLY permits `tail_direct` AND requires
     dual-slice length invariance (`head[0:N_tail]` and `tail[N_main:]` both 0-diff).
     Strictly bans `tail_zero_pad` and `tail_window` (which caused mid-trajectory drift).

  4. Automatic Key-Tile Discovery `T* in {16, 32, 64}` & Capacity Lower-Bound Gate:
     Measures actual per-head mismatch ceiling `eh`. Rejects immediately if `eh > budget`
     (capacity lower bound `L > 0`). Self-calibrates rounding margin `tau` from the observed
     worst mismatched row margin (`max_err_margin`) with safety headroom.

  5. Exponentially Spaced Multi-Site Shadow Sentinel:
     Eliminates the single-call false-accept vulnerability (Anima seed 20720691) by running
     shadow native comparisons at exponentially spaced call ordinals `{1, 7, 23, 63, 191, 511}`
     and near-boundary margin calls. Any `diff != 0` permanently fails closed to native.

  6. Unified Cross-Vendor Backend Routing:
     - `exact`:    Strictly bit-exact (0-diff). Uses Paper 1 Exact Repair when verified faster;
                   otherwise preserves native attention untouched.
     - `balanced`: Tries Paper 1 Exact Repair first (0-bit error); if not routed (e.g. CUDA
                   where native Flash/xformers/SDPA compete), benchmarks same-precision backends
                   on live tensors with tight relative error gate (<= 0.8%).
     - `fast`:     Tries Paper 1 Exact Repair first; on NVIDIA SM80+, also benchmarks verified
                   quantized backends (`comfy_kitchen_int8`, `sage`) with <= 1.25% error gate.
"""
from __future__ import annotations

import logging
import math
import statistics
from typing import Any, Callable, Dict, List, Optional, Tuple
import warnings

import torch

from .hardware import (
    HardwareProfile,
    is_cuda_graph_capturing,
    is_rocm,
    pause_malloc_graph_ctx,
    probe_hardware,
    safe_log,
    triton_available,
)
from .telemetry import FinbackSessionState

_TRITON_MOD = None
_ONLINE_RISK_KERNEL = None
_GLOBAL_BACKEND_CACHE: Dict[Tuple, Optional[str]] = {}

SENTINEL_CHECKPOINTS = frozenset((1, 7, 23, 63, 191, 511))
PROBE_ERRORS = (RuntimeError, ValueError, NotImplementedError, ImportError, AssertionError)


def _get_triton_kernel():
    """Lazily compile the generalized BF16/FP16 D=64/128 Triton online risk kernel."""
    global _TRITON_MOD, _ONLINE_RISK_KERNEL
    if _ONLINE_RISK_KERNEL is not None:
        return _TRITON_MOD, _ONLINE_RISK_KERNEL
    if not triton_available():
        return None, None
    import triton
    import triton.language as tl

    @triton.jit
    def _online_risk_kernel(
        Q, K, V, O, Risk,
        qs0, qs1, qs2,
        ks0, ks1, ks2,
        vs0, vs1, vs2,
        sm_scale,
        H: tl.constexpr,
        N: tl.constexpr,
        S: tl.constexpr,
        D: tl.constexpr,
        M: tl.constexpr,
        T: tl.constexpr,
        IS_FP16: tl.constexpr,
        COMPUTE_RISK: tl.constexpr,
    ):
        batch_head = tl.program_id(1)
        b = batch_head // H
        h = batch_head % H
        i = tl.program_id(0) * M + tl.arange(0, M)
        j = tl.arange(0, T)
        d = tl.arange(0, D)

        q_ptr = Q + b * qs0 + h * qs2 + i[:, None] * qs1 + d[None, :]
        if N % M:
            q = tl.load(q_ptr, mask=i[:, None] < N, other=0.0)
        else:
            q = tl.load(q_ptr)

        peak = tl.full((M,), -float("inf"), tl.float32)
        weight = tl.zeros((M,), tl.float32)
        acc = tl.zeros((M, D), tl.float32)
        qk_scale = sm_scale * 1.4426950408889634

        for start in range(0, S, T):
            k_ptr = K + b * ks0 + h * ks2 + (start + j[:, None]) * ks1 + d[None, :]
            if S % T:
                k = tl.load(k_ptr, mask=(start + j[:, None]) < S, other=0.0)
            else:
                k = tl.load(k_ptr)
            logits = qk_scale * tl.dot(q, tl.trans(k))
            if S % T:
                logits = tl.where((start + j[None, :]) < S, logits, -float("inf"))
            updated = tl.maximum(peak, tl.max(logits, axis=1))
            scale = tl.exp2(peak - updated)
            p = tl.exp2(logits - updated[:, None])
            weight = weight * scale + tl.sum(p, axis=1)

            v_ptr = V + b * vs0 + h * vs2 + (start + j[:, None]) * vs1 + d[None, :]
            if S % T:
                v = tl.load(v_ptr, mask=(start + j[:, None]) < S, other=0.0)
            else:
                v = tl.load(v_ptr)
            acc = tl.dot(p.to(v.dtype), v, acc * scale[:, None])
            peak = updated

        result = acc * (1.0 / weight[:, None])
        if COMPUTE_RISK:
            bits = result.to(tl.int32, bitcast=True)
            if IS_FP16:
                # FP16 normal numbers (FP32 biased exp >= 113) discard low 13 bits; midpoint = 4096.
                # Conservatively assign margin=0 to non-zero subnormal-range FP16 values so they repair.
                exp_bits = (bits >> 23) & 255
                abs_bits = bits & 0x7FFFFFFF
                raw_margin = tl.abs((bits & 8191) - 4096)
                is_subnormal = (exp_bits < 113) & (abs_bits != 0)
                elem_margin = tl.where(is_subnormal, 0, raw_margin)
            else:
                # BF16 discards low 16 bits of FP32; midpoint = 0x8000 = 32768.
                elem_margin = tl.abs((bits & 65535) - 32768)
            row_margin = tl.min(elem_margin, axis=1)
            tl.store(Risk + batch_head * N + i, row_margin, mask=i < N)

        offset = ((b * N + i[:, None]) * H + h) * D + d[None, :]
        if N % M:
            tl.store(O + offset, result, mask=i[:, None] < N)
        else:
            tl.store(O + offset, result)

    _TRITON_MOD = triton
    _ONLINE_RISK_KERNEL = _online_risk_kernel
    return _TRITON_MOD, _ONLINE_RISK_KERNEL


def run_triton_online_risk(
    q4: torch.Tensor,
    k4: torch.Tensor,
    v4: torch.Tensor,
    tile_t: int = 16,
    tile_m: int = 64,
    sm_scale: Optional[float] = None,
    compute_risk: bool = True,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Run generalized Triton online attention + optional exact rounding-margin risk tensor.

    Inputs: q4 (B, N, H, D), k4/v4 (B, S, H, D), BF16 or FP16, D in {64, 128}.
    Returns: (out (B, N, H, D), risk (B, H, N) int32 or None).
    """
    triton, kernel = _get_triton_kernel()
    if triton is None or kernel is None:
        raise RuntimeError("Triton unavailable")
    b, n, h, d = q4.shape
    s = k4.shape[1]
    if d not in (64, 128):
        raise ValueError(f"Unsupported head_dim={d} (expected 64 or 128)")
    if q4.dtype not in (torch.bfloat16, torch.float16):
        raise ValueError(f"Unsupported dtype={q4.dtype}")

    is_fp16 = q4.dtype == torch.float16
    scale = float(sm_scale) if sm_scale is not None else float(d ** -0.5)
    out = torch.empty((b, n, h, d), device=q4.device, dtype=q4.dtype)
    risk = torch.empty((b, h, n), device=q4.device, dtype=torch.int32) if compute_risk else out
    warps = 4 if tile_m >= 64 else 2
    grid = (triton.cdiv(n, tile_m), b * h)
    kernel[grid](
        q4, k4, v4, out, risk,
        q4.stride(0), q4.stride(1), q4.stride(2),
        k4.stride(0), k4.stride(1), k4.stride(2),
        v4.stride(0), v4.stride(1), v4.stride(2),
        scale,
        h, n, s, d, tile_m, tile_t,
        is_fp16, compute_risk,
        num_warps=warps, num_stages=1, enable_fp_fusion=False,
    )
    return out, (risk if compute_risk else None)


def _unwrap(x: Any) -> Any:
    return x.tensor if hasattr(x, "tensor") else x


def _rewrap(template: Any, raw: torch.Tensor) -> Any:
    if hasattr(template, "tensor") and not isinstance(raw, type(template)):
        return type(template)(raw)
    return raw


def _measured_gpu(operation: Callable[[], torch.Tensor], device: torch.device, repeats: int = 3) -> Tuple[torch.Tensor, float]:
    """Measure GPU wall-time median in ms using CUDA/HIP events."""
    with torch.cuda.device(device):
        first = operation()
        events = [torch.cuda.Event(enable_timing=True) for _ in range(repeats + 1)]
        events[0].record()
        for ev in events[1:]:
            res = operation()
            ev.record()
        events[-1].synchronize()
        ms = statistics.median(a.elapsed_time(b) for a, b in zip(events, events[1:]))
        return res if repeats > 0 else first, float(ms)


def _relative_error(result: torch.Tensor, reference: torch.Tensor) -> float:
    if result.shape != reference.shape or result.dtype != reference.dtype:
        return math.inf
    if not torch.isfinite(result).all().item():
        return math.inf
    stride = max(1, math.ceil(reference.numel() / 131072))
    expected = reference.reshape(-1, reference.shape[-1])[::stride].float()
    actual = result.reshape(-1, result.shape[-1])[::stride].float()
    denom = torch.linalg.vector_norm(expected).clamp_min(1e-8)
    return float((torch.linalg.vector_norm(actual - expected) / denom).item())


def _make_torch_sdpa_backend(backend_attr: str) -> Optional[Callable]:
    """Build a zero-dependency attention callable forcing a specific built-in PyTorch SDPA C++ kernel."""
    try:
        import torch.nn.functional as F
        from torch.nn.attention import SDPBackend, sdpa_kernel
        backend_enum = getattr(SDPBackend, backend_attr, None)
        if backend_enum is None:
            return None
    except Exception:
        return None

    def _sdpa_fn(q, k, v, heads, mask=None, attn_precision=None, skip_reshape=False, skip_output_reshape=False, **kwargs):
        if skip_reshape:
            b, _, _, dim_head = q.shape
            q_bhsd, k_bhsd, v_bhsd = q, k, v
        else:
            b, _, width = q.shape
            dim_head = width // heads
            q_bhsd = q.view(b, -1, heads, dim_head).transpose(1, 2)
            k_bhsd = k.view(b, -1, heads, dim_head).transpose(1, 2)
            v_bhsd = v.view(b, -1, heads, dim_head).transpose(1, 2)
        scale = kwargs.get("scale", None)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            with sdpa_kernel(backend_enum):
                out = F.scaled_dot_product_attention(q_bhsd, k_bhsd, v_bhsd, attn_mask=mask, dropout_p=0.0, is_causal=False, scale=scale)
        if skip_output_reshape:
            return out
        return out.transpose(1, 2).reshape(b, -1, heads * dim_head)

    return _sdpa_fn


_COMFY_BACKENDS_CACHE: Optional[Dict[str, Callable]] = None


def _get_comfy_backends() -> Dict[str, Callable]:
    global _COMFY_BACKENDS_CACHE
    if _COMFY_BACKENDS_CACHE is not None:
        return _COMFY_BACKENDS_CACHE
    out: Dict[str, Callable] = {}
    try:
        from comfy.ldm.modules.attention import get_attention_function
        for name in ("pytorch", "flash", "xformers", "comfy_kitchen_int8", "sage"):
            try:
                fn = get_attention_function(name, None)
                if fn is not None:
                    out[name] = fn
            except Exception:
                continue
    except Exception:
        pass

    # Zero-dependency stock PyTorch 2.x built-in SDPA kernels (work even when user has NOTHING extra installed!)
    for label, attr in (
        ("torch_cudnn", "CUDNN_ATTENTION"),
        ("torch_flash", "FLASH_ATTENTION"),
        ("torch_efficient", "EFFICIENT_ATTENTION"),
    ):
        fn = _make_torch_sdpa_backend(attr)
        if fn is not None:
            out.setdefault(label, fn)
    if "pytorch" not in out and "torch_flash" in out:
        try:
            import torch.nn.functional as F

            def _stock_pytorch(q, k, v, heads, mask=None, attn_precision=None, skip_reshape=False, skip_output_reshape=False, **kwargs):
                if skip_reshape:
                    b, _, _, dim_head = q.shape
                    q_b, k_b, v_b = q, k, v
                else:
                    b, _, width = q.shape
                    dim_head = width // heads
                    q_b = q.view(b, -1, heads, dim_head).transpose(1, 2)
                    k_b = k.view(b, -1, heads, dim_head).transpose(1, 2)
                    v_b = v.view(b, -1, heads, dim_head).transpose(1, 2)
                out_t = F.scaled_dot_product_attention(q_b, k_b, v_b, attn_mask=mask, dropout_p=0.0, is_causal=False, scale=kwargs.get("scale"))
                return out_t if skip_output_reshape else out_t.transpose(1, 2).reshape(b, -1, heads * dim_head)

            out["pytorch"] = _stock_pytorch
        except Exception:
            pass
    _COMFY_BACKENDS_CACHE = out
    return out


class Paper1ExactAttentionRouter:
    """Zero-template Paper 1 exact sparse-repair + cross-vendor backend router."""

    def __init__(
        self,
        mode: str = "exact",
        hw: Optional[HardwareProfile] = None,
        session: Optional[FinbackSessionState] = None,
        max_budget: int = 256,
        base_tau: int = 12,
        speed_gate: float = 0.78,
        enable_split_tail: bool = True,
        enable_peer_packing: bool = True,
        enable_sentinel: bool = True,
        max_shapes: int = 16,
        verbose: bool = True,
    ):
        self.mode = mode  # "exact" | "balanced" | "fast" | "off"
        self.hw = hw
        self.session = session
        self.max_budget = int(max_budget)
        self.base_tau = int(base_tau)
        self.speed_gate = float(speed_gate)
        self.enable_split_tail = bool(enable_split_tail)
        self.enable_peer_packing = bool(enable_peer_packing)
        self.enable_sentinel = bool(enable_sentinel)
        self.max_shapes = int(max_shapes)
        self.verbose = bool(verbose)

        self.route: Dict[Tuple, Dict[str, Any]] = {}
        self.rows: List[Dict[str, Any]] = []
        self.backend_choices: Dict[Tuple, Optional[str]] = {}
        self._comfy_backends: Optional[Dict[str, Callable]] = None
        self.disabled_reason: Optional[str] = None
        self.fallbacks = 0

    @property
    def comfy_backends(self) -> Dict[str, Callable]:
        if self._comfy_backends is None:
            self._comfy_backends = _get_comfy_backends()
        return self._comfy_backends

    def reset_for_new_run(self) -> None:
        # Keep compiled/verified shape plans across runs (per-model instance), but reset per-run counters
        for row in self.rows:
            row["run_uses"] = 0
            row["run_overflows"] = 0

    # ---- Peer-group discovery (Paper 1 §5.1-5.2) ----

    def _probe_peer_offsets(
        self,
        native_raw: Callable[[Optional[torch.Tensor]], torch.Tensor],
        q4: torch.Tensor,
        orig_bnhd: torch.Tensor,
        out_bhsd: bool,
    ) -> Optional[Tuple[int, Tuple[int, ...]]]:
        """Discover deterministic cross-query peer group offsets via fixed-position perturbation.

        Tests candidate tile periods G in (64, 128, 256, 512) using a single equal-length
        perturbation outside block 0. If rows in block 0 only depend on a periodic stride
        subset of peers (e.g., 1-3 peer blocks), verifies that packing `[target + peers]`
        reproduces `orig_bnhd[:, :32]` with 0 mismatches.
        """
        b, n, h, d = q4.shape
        unit = 32
        if n < 256 or n % unit != 0:
            return None

        # Quick check: does keeping only block 0 + every G-th peer block yield 0 error?
        # First measure which distant blocks influence block 0 by perturbing halves (binary probe)
        q_pert = q4.clone()
        q_pert[:, unit:] = -q_pert[:, unit:]
        r_pert = native_raw(q_pert)
        r_pert_b = r_pert.transpose(1, 2).contiguous() if out_bhsd else r_pert.reshape(b, n, h, d)
        changed = int((r_pert_b[:, :unit] != orig_bnhd[:, :unit]).sum().item())
        del q_pert, r_pert, r_pert_b
        if changed == 0:
            # No cross-query dependence at full length; failure of short slice is pure length dispatch.
            return None

        # Probe standard warp/tile peer strides seen on ROCm/CUDA kernels (32, 64, 128, 256, 512)
        for stride in (64, 128, 256, 512):
            if stride >= n:
                continue
            # Check small peer packs of 2 or 4 blocks at fixed stride
            for n_peers in (2, 4):
                offsets = tuple(k * stride for k in range(n_peers) if k * stride + unit <= n)
                if len(offsets) < 2:
                    continue
                pack_len = len(offsets) * unit
                if pack_len > 256 or pack_len >= n // 4:
                    continue
                slices = [q4[:, off:off + unit] for off in offsets]
                q_pack = torch.cat(slices, dim=1).contiguous()
                try:
                    r_pack = native_raw(q_pack)
                except Exception:
                    continue
                r_pack_b = r_pack.transpose(1, 2).contiguous() if out_bhsd else r_pack.reshape(b, pack_len, h, d)
                err = int((r_pack_b[:, :unit] != orig_bnhd[:, :unit]).sum().item())
                del q_pack, r_pack, r_pack_b
                if err == 0:
                    # Verify at an interior anchor as well (no single-position illusion!)
                    mid = (n // 2 // unit) * unit
                    if mid + offsets[-1] + unit <= n:
                        slices2 = [q4[:, mid + off:mid + off + unit] for off in offsets]
                        q_pack2 = torch.cat(slices2, dim=1).contiguous()
                        r_pack2 = native_raw(q_pack2)
                        r_pack2_b = r_pack2.transpose(1, 2).contiguous() if out_bhsd else r_pack2.reshape(b, pack_len, h, d)
                        err2 = int((r_pack2_b[:, :unit] != orig_bnhd[:, mid:mid + unit]).sum().item())
                        del q_pack2, r_pack2, r_pack2_b
                        if err2 == 0:
                            return unit, offsets
        return None

    # ---- Execution of a verified Paper 1 plan ----

    def _scatter_direct_chunks(
        self,
        out_main: torch.Tensor,
        q_main: torch.Tensor,
        native_raw: Callable[[Optional[torch.Tensor]], torch.Tensor],
        indices: torch.Tensor,
        chunks: Tuple[int, ...],
        d: int,
        out_bhsd: bool,
    ) -> None:
        off = 0
        for c in chunks:
            gidx = indices[..., off:off + c].transpose(1, 2).unsqueeze(-1).expand(-1, -1, -1, d)
            rep = native_raw(q_main.gather(1, gidx).contiguous())
            rep_b = rep.transpose(1, 2).contiguous() if out_bhsd else rep.reshape_as(gidx)
            out_main.scatter_(1, gidx, rep_b)
            off += c

    def _scatter_peer_packed(
        self,
        out_main: torch.Tensor,
        q_main: torch.Tensor,
        native_raw: Callable[[Optional[torch.Tensor]], torch.Tensor],
        indices: torch.Tensor,
        unit: int,
        offsets: Tuple[int, ...],
        budget: int,
        d: int,
        out_bhsd: bool,
    ) -> None:
        """Pack target rows together with their discovered peer rows and scatter back target rows."""
        n_main = q_main.shape[1]
        n_groups = max(1, budget // unit)
        for g in range(n_groups):
            base_idx = indices[..., g * unit:(g + 1) * unit]  # (B, H, unit)
            peer_tensors = []
            for off in offsets:
                pidx = (base_idx + off) % n_main
                gidx = pidx.transpose(1, 2).unsqueeze(-1).expand(-1, -1, -1, d)
                peer_tensors.append(q_main.gather(1, gidx))
            q_pack = torch.cat(peer_tensors, dim=1).contiguous()
            rep = native_raw(q_pack)
            pack_len = unit * len(offsets)
            rep_b = rep.transpose(1, 2).contiguous() if out_bhsd else rep.reshape(q_main.shape[0], pack_len, q_main.shape[2], d)
            target_gidx = base_idx.transpose(1, 2).unsqueeze(-1).expand(-1, -1, -1, d)
            out_main.scatter_(1, target_gidx, rep_b[:, :unit])

    def _run_exact_plan(
        self,
        row: Dict[str, Any],
        q4: torch.Tensor,
        k4: torch.Tensor,
        v4: torch.Tensor,
        native_raw: Callable[[Optional[torch.Tensor]], torch.Tensor],
        out_bhsd: bool,
        sm_scale: Optional[float],
    ) -> Tuple[torch.Tensor, int]:
        """Run a verified Paper 1 repair plan. Returns `(raw_out, min_margin)`."""
        b, n, h, d = q4.shape
        tile_t = row["tile_t"]
        tile_m = row["tile_m"]
        budget = row["budget"]
        tau = row["tau"]
        tail_strat = row.get("tail_strategy")
        repair_mode = row.get("repair_mode", "direct")

        if tail_strat is None:
            q_main = q4
            n_main = n
        else:
            n_main = row["n_main"]
            q_main = q4[:, :n_main].contiguous()

        out_main, risk = run_triton_online_risk(
            q_main, k4, v4, tile_t=tile_t, tile_m=tile_m, sm_scale=sm_scale, compute_risk=True
        )
        values, indices = risk.topk(budget + 1, dim=-1, largest=False, sorted=True)
        min_m = int(values[..., -1].amin().item())
        if min_m <= tau:
            # Runtime adaptive budget promotion (direct mode): reuse already-computed risk tensor
            # to promote budget -> eff_max_budget if that clears tau with verified safe_c chunks.
            eff_max = int(row.get("eff_max_budget", budget))
            safe_c = int(row.get("safe_chunk", 64))
            if repair_mode == "direct" and eff_max > budget and eff_max + 1 <= n_main:
                vals2, idx2 = risk.topk(eff_max + 1, dim=-1, largest=False, sorted=True)
                min_m2 = int(vals2[..., -1].amin().item())
                if min_m2 > tau:
                    p_chunks: List[int] = []
                    rem = eff_max
                    while rem > 0:
                        c = min(safe_c, rem)
                        if c not in (64, 128):
                            c = 64
                        p_chunks.append(c)
                        rem -= c
                    budget = sum(p_chunks)
                    row["budget"] = budget
                    row["chunks"] = p_chunks
                    row["budget_promoted"] = True
                    values, indices, min_m = vals2, idx2, min_m2
        if min_m <= tau:
            row["overflow"] += 1
            row["run_overflows"] = row.get("run_overflows", 0) + 1
            if self.session is not None:
                self.session.attn_overflows += 1
            return native_raw(None), min_m

        if repair_mode == "peer_packed":
            self._scatter_peer_packed(
                out_main, q_main, native_raw, indices,
                row["peer_unit"], tuple(row["peer_offsets"]), budget, d, out_bhsd,
            )
        else:
            self._scatter_direct_chunks(
                out_main, q_main, native_raw, indices, tuple(row["chunks"]), d, out_bhsd,
            )

        if tail_strat == "tail_direct":
            r_tail = native_raw(q4[:, n_main:].contiguous())
            n_tail = n - n_main
            out_tail = r_tail.transpose(1, 2).contiguous() if out_bhsd else r_tail.reshape(b, n_tail, h, d)
            out_full = torch.cat([out_main, out_tail], dim=1)
        else:
            out_full = out_main

        raw_out = out_full.transpose(1, 2).contiguous() if out_bhsd else out_full.flatten(2)
        return raw_out, min_m

    # ---- Zero-Template Probe & Verification Gate ----

    def decide_paper1(
        self,
        native_raw: Callable[[Optional[torch.Tensor]], torch.Tensor],
        q4: torch.Tensor,
        k4: torch.Tensor,
        v4: torch.Tensor,
        key: Tuple,
        out_bhsd: bool,
        sm_scale: Optional[float],
    ) -> torch.Tensor:
        b, n, h, d = q4.shape
        n_kv = int(k4.shape[1])
        row: Dict[str, Any] = dict(
            shape=[b, n, h, d],
            keys=n_kv,
            dtype=str(q4.dtype),
            routed=False,
            uses=0,
            run_uses=0,
            overflow=0,
            run_overflows=0,
            sentinel_checks=0,
            sentinel_tripped=False,
            repair_mode="direct",
            tail_strategy=None,
        )
        self.route[key] = row
        self.rows.append(row)
        if self.session is not None:
            self.session.attn_total_shapes += 1

        original = native_raw(None)
        if not torch.isfinite(original).all().item():
            row["reject_reason"] = "nonfinite_native"
            return original

        orig_bnhd = original.transpose(1, 2).contiguous() if out_bhsd else original.reshape(b, n, h, d)

        # In `fast` / `ultra` mode, benchmark single-pass unrepaired Triton Flash first:
        # eliminates `topk` + native scatter-repair subcalls and supports arbitrary non-multiple N!
        if self.mode in ("fast", "ultra"):
            with pause_malloc_graph_ctx():
                _, base_ms = _measured_gpu(lambda: native_raw(None), q4.device, repeats=2)
                row["base_ms"] = round(base_ms, 4)
                tile_m = 64 if n >= 64 else 32
                best_fast_t, best_fast_ms, best_fast_out, best_fast_err = None, 1e9, None, math.inf
                for cand_t in (32, 64, 16):
                    try:
                        (cand_out, _), cand_ms = _measured_gpu(
                            lambda ct=cand_t: run_triton_online_risk(
                                q4, k4, v4, tile_t=ct, tile_m=tile_m, sm_scale=sm_scale, compute_risk=False
                            ),
                            q4.device,
                            repeats=2,
                        )
                        rel_e = _relative_error(cand_out, orig_bnhd)
                        if rel_e <= 0.0125 and cand_ms < best_fast_ms:
                            best_fast_t, best_fast_ms, best_fast_out, best_fast_err = cand_t, cand_ms, cand_out, rel_e
                    except Exception:
                        continue
                if best_fast_t is not None and 0.0 < best_fast_ms < 0.92 * base_ms:
                    row.update(
                        routed=True,
                        repair_mode="fast_norepair",
                        tile_t=best_fast_t,
                        tile_m=tile_m,
                        alt_ms=round(best_fast_ms, 4),
                        rel_err=round(best_fast_err, 6),
                    )
                    if self.session is not None:
                        self.session.attn_routed_shapes += 1
                    safe_log(
                        self.verbose,
                        "Paper1 Fast-Triton (no-repair) routed Q=%s K=%s (%s) T*=%d | %.2fms -> %.2fms (%.2fx, err=%.4f)",
                        row["shape"], n_kv, q4.dtype, best_fast_t, base_ms, best_fast_ms,
                        base_ms / max(best_fast_ms, 1e-6), best_fast_err,
                    )
                    raw_fast = best_fast_out.transpose(1, 2).contiguous() if out_bhsd else best_fast_out.flatten(2)
                    return raw_fast

        with pause_malloc_graph_ctx():
            _, base_ms = _measured_gpu(lambda: native_raw(None), q4.device, repeats=3)
            row["base_ms"] = round(base_ms, 4)

            # 1. Discover zero-substitution chunk size C_safe in {128, 64} (checked at BOTH head and interior!)
            safe_c = None
            sub_audit: Dict[str, Any] = {}
            for cand_c in (128, 64):
                if cand_c > n:
                    continue
                try:
                    r_head = native_raw(q4[:, :cand_c].contiguous())
                    rh_b = r_head.transpose(1, 2).contiguous() if out_bhsd else r_head.reshape(b, cand_c, h, d)
                    err_head = int((rh_b != orig_bnhd[:, :cand_c]).sum().item())
                    del r_head, rh_b
                except Exception as exc:
                    err_head = -1
                    sub_audit[f"{cand_c}_err"] = repr(exc)[:80]
                err_mid = err_head
                if err_head == 0 and n >= 2 * cand_c:
                    mid = (n // 2 // cand_c) * cand_c
                    r_mid = native_raw(q4[:, mid:mid + cand_c].contiguous())
                    rm_b = r_mid.transpose(1, 2).contiguous() if out_bhsd else r_mid.reshape(b, cand_c, h, d)
                    err_mid = int((rm_b != orig_bnhd[:, mid:mid + cand_c]).sum().item())
                    del r_mid, rm_b
                sub_audit[str(cand_c)] = dict(head=err_head, mid=err_mid)
                if err_head == 0 and err_mid == 0:
                    safe_c = cand_c
                    break
            row["sub_audit"] = sub_audit

            # Fallback to Paper 1 §5.1-5.2 peer-group packing discovery if direct substitution failed
            peer_info = None
            if safe_c is None and self.enable_peer_packing:
                peer_info = self._probe_peer_offsets(native_raw, q4, orig_bnhd, out_bhsd)
                if peer_info is not None:
                    row["repair_mode"] = "peer_packed"
                    row["peer_unit"] = peer_info[0]
                    row["peer_offsets"] = list(peer_info[1])
                    safe_c = peer_info[0]

            if safe_c is None:
                row["reject_reason"] = "no_zero_substitution_chunk"
                self._record_rejection(row)
                return original

            # 2. Strict `tail_direct`-only Split-Tail Exact Repair if N_q % safe_c != 0
            n_main = (n // safe_c) * safe_c
            n_tail = n - n_main
            tail_strat = None
            if n_tail > 0:
                if not self.enable_split_tail or n_main < 1024 or row["repair_mode"] == "peer_packed":
                    row["reject_reason"] = f"partial_query_tail(n={n},safe_c={safe_c})"
                    self._record_rejection(row)
                    return original
                try:
                    # Dual-slice length invariance test: BOTH tail AND head slice of length n_tail MUST be 0-diff!
                    r_tail = native_raw(q4[:, n_main:].contiguous())
                    rt_b = r_tail.transpose(1, 2).contiguous() if out_bhsd else r_tail.reshape(b, n_tail, h, d)
                    err_tail = int((rt_b != orig_bnhd[:, n_main:]).sum().item())
                    del r_tail, rt_b

                    r_h_tail = native_raw(q4[:, :n_tail].contiguous())
                    rht_b = r_h_tail.transpose(1, 2).contiguous() if out_bhsd else r_h_tail.reshape(b, n_tail, h, d)
                    err_head_tail = int((rht_b != orig_bnhd[:, :n_tail]).sum().item())
                    del r_h_tail, rht_b
                except Exception as exc:
                    err_tail, err_head_tail = -1, -1
                    row["tail_err"] = repr(exc)[:80]
                row["tail_audit"] = dict(tail_direct_tail=err_tail, tail_direct_head=err_head_tail)
                if err_tail == 0 and err_head_tail == 0:
                    tail_strat = "tail_direct"
                else:
                    row["reject_reason"] = f"tail_direct_failed(tail={err_tail},head={err_head_tail})"
                    self._record_rejection(row)
                    return original

            # 3. Discover matching key tile T* in {16, 32, 64} on Q_main & check capacity lower bound
            q_probe = q4 if n_tail == 0 else q4[:, :n_main].contiguous()
            orig_probe = orig_bnhd if n_tail == 0 else orig_bnhd[:, :n_main]
            tile_m = 64 if n_main >= 64 else 32
            best_t, best_diff, best_eh, best_max_err_margin = None, 10**18, 10**18, 0
            tile_audit: Dict[str, Any] = {}
            for cand_t in (16, 32, 64):
                try:
                    out_t, risk_t = run_triton_online_risk(
                        q_probe, k4, v4, tile_t=cand_t, tile_m=tile_m, sm_scale=sm_scale, compute_risk=True
                    )
                except Exception as exc:
                    tile_audit[f"T{cand_t}_err"] = repr(exc)[:80]
                    continue
                diff_t = out_t != orig_probe
                el = int(diff_t.sum().item())
                wrong_rows = diff_t.any(-1)  # (B, N_main, H)
                eh = int(wrong_rows.sum(1).max().item())
                # Worst rounding margin among mismatched rows (for self-calibrated tau!)
                wrong_bhn = wrong_rows.transpose(1, 2)  # (B, H, N_main)
                if wrong_bhn.any().item():
                    err_m = int(risk_t.masked_select(wrong_bhn).max().item())
                else:
                    err_m = 0
                tile_audit[f"T{cand_t}"] = dict(diff_elems=el, max_per_head=eh, max_err_margin=err_m)
                if el < best_diff:
                    best_t, best_diff, best_eh, best_max_err_margin = cand_t, el, eh, err_m
                del out_t, risk_t
                if eh <= 32:
                    break
            row["tile_audit"] = tile_audit

            # Cap repair budget at <= min(max_budget, n_main // 8) and enforce Paper 1 capacity lower bound
            eff_max_budget = min(self.max_budget, max(safe_c, (n_main // 8 // safe_c) * safe_c))
            if best_t is None or best_eh > eff_max_budget:
                row["reject_reason"] = f"capacity_bound(eh={best_eh},cap={eff_max_budget})"
                self._record_rejection(row)
                return original

            # Discover worst risk boundary at chosen_budget; auto-promote 128 -> eff_max_budget if margin is tight
            # and self-calibrate tau strictly from observed worst mismatched-row margin (no magic model constants!).
            max_tau = 64 if q4.dtype == torch.float16 else 256
            calibrated_tau = max(4, min(max_tau, int(best_max_err_margin * 2.5) + 3))

            if row["repair_mode"] == "peer_packed":
                unit = row["peer_unit"]
                chosen_budget = max(unit, min(eff_max_budget, ((max(best_eh * 2, unit) + unit - 1) // unit) * unit))
                chunks: Tuple[int, ...] = (unit,)
            else:
                if best_eh <= 32 and safe_c <= 128 and 128 <= eff_max_budget:
                    chosen_budget = 128
                else:
                    chosen_budget = eff_max_budget
                # Check live boundary margin at chosen_budget on Q_probe; if tight, promote to eff_max_budget!
                try:
                    _, risk_chk = run_triton_online_risk(
                        q_probe, k4, v4, tile_t=best_t, tile_m=tile_m, sm_scale=sm_scale, compute_risk=True
                    )
                    b_vals, _ = risk_chk.topk(min(chosen_budget + 1, n_main), dim=-1, largest=False, sorted=True)
                    probe_boundary_m = int(b_vals[..., -1].amin().item())
                    del risk_chk, b_vals
                    if probe_boundary_m <= max(calibrated_tau + 2, int(calibrated_tau * 1.5)) and chosen_budget < eff_max_budget:
                        chosen_budget = eff_max_budget
                except Exception:
                    pass
                chunk_list: List[int] = []
                rem = chosen_budget
                while rem > 0:
                    c = min(safe_c, rem)
                    if c not in (64, 128):
                        c = 64
                    chunk_list.append(c)
                    rem -= c
                chunks = tuple(chunk_list)
                chosen_budget = sum(chunks)

            row.update(
                tile_t=best_t,
                tile_m=tile_m,
                safe_chunk=safe_c,
                chunks=list(chunks),
                budget=chosen_budget,
                eff_max_budget=eff_max_budget,
                tau=calibrated_tau,
                probe_max_err_margin=best_max_err_margin,
                n_main=n_main,
                n_tail=n_tail,
                tail_strategy=tail_strat,
            )

            # 4. Warmup + exactness & speed verification gate on FULL output
            self._run_exact_plan(row, q4, k4, v4, native_raw, out_bhsd, sm_scale)
            row["overflow"] = 0
            row["run_overflows"] = 0
            (output, _), alt_ms = _measured_gpu(
                lambda: self._run_exact_plan(row, q4, k4, v4, native_raw, out_bhsd, sm_scale),
                q4.device,
                repeats=3,
            )
            diff = int(torch.count_nonzero(output != original).item())
            row.update(alt_ms=round(alt_ms, 4), different=diff)
            row["routed"] = (row["overflow"] == 0 and diff == 0 and 0.0 < alt_ms < self.speed_gate * base_ms)
            if row["routed"]:
                if self.session is not None:
                    self.session.attn_routed_shapes += 1
                    if tail_strat == "tail_direct":
                        self.session.attn_split_tail_shapes += 1
                    if row["repair_mode"] == "peer_packed":
                        self.session.attn_peer_packed_shapes += 1
                safe_log(
                    self.verbose,
                    "Paper1 Exact routed Q=%s K=%s (%s) T*=%d budget=%d tau=%d tail=%s mode=%s | %.2fms -> %.2fms (%.2fx, 0-diff)",
                    row["shape"], n_kv, q4.dtype, best_t, chosen_budget, calibrated_tau,
                    tail_strat or "none", row["repair_mode"], base_ms, alt_ms, base_ms / max(alt_ms, 1e-6),
                )
                return output

            row["reject_reason"] = f"gate(ov={row['overflow']},diff={diff},ratio={alt_ms / max(base_ms, 1e-6):.3f})"
            self._record_rejection(row)
            return original

    def _record_rejection(self, row: Dict[str, Any]) -> None:
        reason = f"{row['shape']}:{row.get('reject_reason', 'rejected')}"
        if self.session is not None:
            self.session.attn_rejections.append(reason)
        safe_log(self.verbose, "Paper1 kept native for %s: %s", row["shape"], row.get("reject_reason"))

    # ---- Multi-Site Shadow Sentinel Execution ----

    def apply_paper1(
        self,
        row: Dict[str, Any],
        q4: torch.Tensor,
        k4: torch.Tensor,
        v4: torch.Tensor,
        native_raw: Callable[[Optional[torch.Tensor]], torch.Tensor],
        out_bhsd: bool,
        sm_scale: Optional[float],
    ) -> torch.Tensor:
        if row.get("repair_mode") == "fast_norepair":
            out_fast, _ = run_triton_online_risk(
                q4, k4, v4, tile_t=row["tile_t"], tile_m=row["tile_m"], sm_scale=sm_scale, compute_risk=False
            )
            row["uses"] += 1
            row["run_uses"] = row.get("run_uses", 0) + 1
            if self.session is not None:
                self.session.attn_routed_uses += 1
            return out_fast.transpose(1, 2).contiguous() if out_bhsd else out_fast.flatten(2)

        out, min_m = self._run_exact_plan(row, q4, k4, v4, native_raw, out_bhsd, sm_scale)
        row["uses"] += 1
        row["run_uses"] = row.get("run_uses", 0) + 1
        if self.session is not None:
            self.session.attn_routed_uses += 1

        if self.enable_sentinel and min_m > row["tau"]:
            ordinal = row["uses"]
            near_boundary = min_m <= (row["tau"] * 2)
            if ordinal in SENTINEL_CHECKPOINTS or (near_boundary and row["sentinel_checks"] < 16):
                ref = native_raw(None)
                diff = int(torch.count_nonzero(out != ref).item())
                row["sentinel_checks"] += 1
                if self.session is not None:
                    self.session.attn_sentinel_checks += 1
                if diff != 0:
                    row["routed"] = False
                    row["sentinel_tripped"] = True
                    row["sentinel_fail"] = dict(call=ordinal, diff=diff, min_margin=min_m)
                    if self.session is not None:
                        self.session.attn_sentinel_trips += 1
                    logging.warning(
                        "[Finback] Paper1 Multi-Site Shadow Sentinel tripped at call=%d shape=%s "
                        "(diff=%d, margin=%d) -> fail-closed to native!",
                        ordinal, row["shape"], diff, min_m,
                    )
                    return ref
        return out

    # ---- Cross-Vendor Backend Selector (for CUDA / non-Paper1 shapes in balanced/fast modes) ----

    def _select_backend(
        self,
        fn: Callable,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        heads: int,
        dim: int,
        args: tuple,
        kw: dict,
        protected: bool,
    ) -> Optional[str]:
        if self.mode == "exact":
            return None
        if q.device.type != "cuda" or is_rocm() or q.dtype == torch.float32:
            return None
        if not self.comfy_backends:
            return None
        # On PCIe weight-offload GPUs (model > ~80% VRAM), micro-benchmarking 5 attention
        # backends triggers extra JIT/workspace allocations that evict streamed weights with
        # zero net benefit; preserve ComfyUI's native CUDA SDPA cleanly.
        if self.hw is not None and self.hw.regime == "offload":
            return None

        major, _ = torch.cuda.get_device_capability(q.device)
        seq_len = int(q.shape[2]) if kw.get("skip_reshape") else int(q.shape[1])
        # PyTorch native C++ `scaled_dot_product_attention` ("pytorch") already dispatches cuDNN /
        # FlashAttention-2 / Efficient in C++ without Python wrapper overhead. Only probe external
        # accelerators (`sage`, `flash`, `xformers`, or `comfy_kitchen_int8` at long seq >= 6144
        # where O(N^2) attention outweighs dynamic INT8 quantization overhead).
        ext_candidates: List[str] = []
        if major >= 8:
            ext_candidates.extend(["flash", "xformers"])
            if self.mode in ("fast", "ultra") and not protected and dim in (64, 128):
                ext_candidates.append("sage")
                if seq_len >= 6144:
                    ext_candidates.append("comfy_kitchen_int8")
        ext_candidates = [name for name in ext_candidates if name in self.comfy_backends]
        if not ext_candidates or "pytorch" not in self.comfy_backends:
            shape_str = f"Q{tuple(q.shape)}_K{tuple(k.shape)}"
            if self.session is not None:
                self.session.attn_backend_choices[shape_str] = "native_sdpa"
            return None
        candidates = ["pytorch"] + ext_candidates

        free_b, _ = torch.cuda.mem_get_info(q.device)
        if free_b < 256 * 2**20 + 4 * q.nbytes:
            return None

        err_cap = 0.008 if self.mode == "balanced" else 0.0125
        gkey = (
            self.mode, q.device.type, q.device.index, q.dtype, heads, dim,
            tuple(q.shape), tuple(k.shape), bool(kw.get("skip_reshape")),
            bool(kw.get("skip_output_reshape")), kw.get("scale"), protected,
        )
        if gkey in _GLOBAL_BACKEND_CACHE:
            cached_winner = _GLOBAL_BACKEND_CACHE[gkey]
            shape_str = f"Q{tuple(q.shape)}_K{tuple(k.shape)}"
            if self.session is not None:
                self.session.attn_backend_choices[shape_str] = cached_winner or "native_sdpa"
            if cached_winner is None or cached_winner in self.comfy_backends:
                return cached_winner

        with pause_malloc_graph_ctx():
            try:
                ref, base_ms = _measured_gpu(
                    lambda: self.comfy_backends["pytorch"](q, k, v, heads, *args, **kw),
                    q.device,
                    repeats=2,
                )
            except Exception:
                return None

            scored = [("pytorch", base_ms, 0.0)]
            for name in candidates[1:]:
                try:
                    res, ms = _measured_gpu(
                        lambda n=name: self.comfy_backends[n](q, k, v, heads, *args, **kw),
                        q.device,
                        repeats=2,
                    )
                    err = _relative_error(res, ref)
                    del res
                except Exception:
                    continue
                if math.isfinite(err) and err <= err_cap:
                    scored.append((name, ms, err))

            cutoff = (1.07 if self.mode == "balanced" else 1.03) * min(ms for _, ms, _ in scored)
            close = [item for item in scored if item[1] <= cutoff]
            if self.mode in ("fast", "ultra"):
                winner = min(close, key=lambda item: (item[1], item[2]))[0]
            else:
                winner = min(close, key=lambda item: (item[2], item[1]))[0]
            # Require >=12% speedup over native C++ SDPA so end-to-end sampling strictly wins!
            win_ms = next(m for n, m, _ in scored if n == winner)
            effective_choice = None if (winner == "pytorch" or win_ms >= 0.88 * base_ms) else winner
            if len(_GLOBAL_BACKEND_CACHE) < 128:
                _GLOBAL_BACKEND_CACHE[gkey] = effective_choice
            shape_str = f"Q{tuple(q.shape)}_K{tuple(k.shape)}"
            if self.session is not None:
                self.session.attn_backend_choices[shape_str] = effective_choice or "native_sdpa"
            safe_log(self.verbose, "Backend selected %s -> %s (candidates=%s)", shape_str, effective_choice or "native_sdpa", [(n, round(m, 2), round(e, 4)) for n, m, e in scored])
            return effective_choice


class UniversalAttentionOverride:
    """ComfyUI `optimized_attention_override` chaining Paper 1 Exact Repair + Backend Routing."""

    def __init__(
        self,
        router: Paper1ExactAttentionRouter,
        prev_override: Optional[Callable] = None,
    ):
        self.router = router
        self.prev_override = prev_override

    def install(self, model_patcher):
        patched = model_patcher.clone()
        t_opts = patched.model_options.setdefault("transformer_options", {})
        self.prev_override = t_opts.get("optimized_attention_override")
        t_opts["optimized_attention_override"] = self
        return patched

    def _call_native(self, fn, q, k, v, heads, *args, **kw):
        if self.prev_override is not None:
            return self.prev_override(fn, q, k, v, heads, *args, **kw)
        return fn(q, k, v, heads, *args, **kw)

    def __call__(self, fn, q, k, v, heads, *args, **kw):
        if self.router.mode == "off" or self.router.disabled_reason or torch.compiler.is_compiling():
            return self._call_native(fn, q, k, v, heads, *args, **kw)

        q_raw, k_raw, v_raw = _unwrap(q), _unwrap(k), _unwrap(v)
        if not (isinstance(q_raw, torch.Tensor) and isinstance(k_raw, torch.Tensor) and isinstance(v_raw, torch.Tensor)):
            return self._call_native(fn, q, k, v, heads, *args, **kw)

        mask = kw.get("mask")
        if args and len(args) == 1 and mask is None:
            mask = args[0]

        if (
            (args and len(args) > 1)
            or mask is not None
            or kw.get("enable_gqa")
            or kw.get("attn_precision") is not None
            or kw.get("low_precision_attention") is False
            or q_raw.device.type != "cuda"
            or q_raw.dtype not in (torch.bfloat16, torch.float16)
            or k_raw.shape != v_raw.shape
            or k_raw.ndim != q_raw.ndim
            or k_raw.shape[0] != q_raw.shape[0]
            or any(t.device != q_raw.device or t.stride(-1) != 1 or t.dtype != q_raw.dtype for t in (q_raw, k_raw, v_raw))
        ):
            self.router.fallbacks += 1
            return self._call_native(fn, q, k, v, heads, *args, **kw)

        if is_cuda_graph_capturing(q_raw.device):
            return self._call_native(fn, q, k, v, heads, *args, **kw)

        packed = not kw.get("skip_reshape")
        out_bhsd = bool(kw.get("skip_output_reshape"))
        sm_scale = kw.get("scale")

        # Path A: Paper 1 Exact Sparse-Repair (ROCm Triton GPUs where native SDPA has slow long-seq dispatch;
        # skipped on NVIDIA CUDA SM80+ where native SDPA already dispatches Flash/cuDNN so there is zero copy tax).
        use_paper1_triton = is_rocm() or (self.router.hw is not None and self.router.hw.is_rocm)
        if use_paper1_triton and triton_available():
            if packed and q_raw.ndim == 3 and k_raw.ndim == 3 and q_raw.shape[-1] % heads == 0:
                dim = q_raw.shape[-1] // heads
                if dim in (64, 128) and k_raw.shape[-1] == heads * dim:
                    q4 = q_raw.unflatten(-1, (heads, dim)).contiguous()
                    k4 = k_raw.unflatten(-1, (heads, dim)).contiguous()
                    v4 = v_raw.unflatten(-1, (heads, dim)).contiguous()
                else:
                    dim = -1
            elif not packed and q_raw.ndim == 4 and k_raw.ndim == 4 and q_raw.shape[1] == heads:
                dim = q_raw.shape[-1]
                if dim in (64, 128) and k_raw.shape[1] == heads and k_raw.shape[-1] == dim:
                    q4 = q_raw.transpose(1, 2).contiguous()
                    k4 = k_raw.transpose(1, 2).contiguous()
                    v4 = v_raw.transpose(1, 2).contiguous()
                else:
                    dim = -1
            else:
                dim = -1
        else:
            dim = -1

        if use_paper1_triton and dim in (64, 128) and triton_available():
            rows, keys = q4.shape[1], k4.shape[1]
            if 1024 <= rows <= 16384 and 1024 <= keys <= 16384:
                key = (
                    fn, q_raw.device, q_raw.dtype, tuple(q_raw.shape), tuple(k_raw.shape),
                    packed, out_bhsd, sm_scale,
                )

                def native_raw(q_sub=None):
                    if q_sub is None:
                        return _unwrap(self._call_native(fn, q, k, v, heads, *args, **kw))
                    part = q_sub.flatten(2) if packed else q_sub.transpose(1, 2).contiguous()
                    part = _rewrap(q, part)
                    return _unwrap(self._call_native(fn, part, k, v, heads, *args, **kw))

                row = self.router.route.get(key)
                try:
                    if row is None:
                        if len(self.router.route) < self.router.max_shapes:
                            res_raw = self.router.decide_paper1(native_raw, q4, k4, v4, key, out_bhsd, sm_scale)
                            row = self.router.route.get(key)
                            if row is not None and row["routed"]:
                                return _rewrap(q, res_raw)
                    elif row["routed"]:
                        res_raw = self.router.apply_paper1(row, q4, k4, v4, native_raw, out_bhsd, sm_scale)
                        return _rewrap(q, res_raw)
                except Exception as exc:
                    # Fail closed cleanly on ANY Triton/compiler/missing-cl.exe error on bare-bones machines
                    logging.debug("[Finback] Paper1 Triton path unavailable (%s); falling back to native.", exc)
                    self.router.disabled_reason = type(exc).__name__
                    return self._call_native(fn, q, k, v, heads, *args, **kw)

        # Path B: Multi-backend selection (balanced / fast on NVIDIA CUDA when Paper 1 not routed)
        if self.router.mode in ("balanced", "fast", "ultra") and self.prev_override is None and not hasattr(q, "tensor"):
            eff_dim = q_raw.shape[-1] if not packed else (q_raw.shape[-1] // heads)
            if eff_dim > 0 and eff_dim % 8 == 0 and eff_dim <= 256:
                t_opts = kw.get("transformer_options") or {}
                protected = bool(t_opts.get("finback_protect", False))
                bkey = (
                    q_raw.device, q_raw.dtype, heads, tuple(q_raw.shape), tuple(k_raw.shape),
                    packed, out_bhsd, sm_scale, protected,
                )
                if bkey not in self.router.backend_choices:
                    if len(self.router.backend_choices) < self.router.max_shapes:
                        self.router.backend_choices[bkey] = self.router._select_backend(
                            fn, q_raw, k_raw, v_raw, heads, eff_dim, args, kw, protected
                        )
                chosen = self.router.backend_choices.get(bkey)
                if chosen is not None and chosen in self.router.comfy_backends:
                    try:
                        return self.router.comfy_backends[chosen](q_raw, k_raw, v_raw, heads, *args, **kw)
                    except Exception:
                        self.router.backend_choices[bkey] = None

        return self._call_native(fn, q, k, v, heads, *args, **kw)


def _has_configured_comfy_attention(model_patcher) -> bool:
    """Return True if the diffusion model configures its own ComfyAttention.function (e.g. INT8 ConvRot).

    ComfyUI's `optimized_attention` checks `optimized_attention_override` BEFORE `preferred_attention`,
    so installing an override on a model with a pre-configured INT8/FP8 ComfyAttention would silently
    replace its native quantized attention with slower BF16 SDPA.
    """
    dm = getattr(getattr(model_patcher, "model", None), "diffusion_model", None)
    if dm is None:
        return False
    try:
        return any(
            type(m).__name__ == "ComfyAttention" and getattr(m, "function", None) is not None
            for m in dm.modules()
        )
    except Exception:
        return False


def install_paper1_attention(
    model_patcher,
    mode: str = "exact",
    session: Optional[FinbackSessionState] = None,
    hw: Optional[HardwareProfile] = None,
    enable_split_tail: bool = True,
    enable_peer_packing: bool = True,
    enable_sentinel: bool = True,
    max_budget: int = 256,
    base_tau: int = 5,
    speed_gate: float = 0.78,
    verbose: bool = True,
):
    """Clone `model_patcher` and install the universal Paper 1 Attention router."""
    if mode == "off":
        return model_patcher, None
    if _has_configured_comfy_attention(model_patcher):
        safe_log(
            verbose,
            "Model has pre-configured ComfyAttention (e.g. quantized INT8/FP8 attention); preserving native attention.",
        )
        if session is not None:
            session.attn_mode = "native_configured"
        return model_patcher.clone(), None
    if hw is None:
        hw = probe_hardware()
    if hw.is_nvidia and mode in ("exact", "balanced"):
        safe_log(
            verbose,
            "NVIDIA CUDA %s mode: preserving native C++ SDPA/FlashAttention with zero wrapper overhead.",
            mode,
        )
        if session is not None:
            session.attn_mode = f"native_cuda_{mode}"
        return model_patcher.clone(), None
    router = Paper1ExactAttentionRouter(
        mode=mode,
        hw=hw,
        session=session,
        max_budget=max_budget,
        base_tau=base_tau,
        speed_gate=speed_gate,
        enable_split_tail=enable_split_tail,
        enable_peer_packing=enable_peer_packing,
        enable_sentinel=enable_sentinel,
        verbose=verbose,
    )
    if session is not None:
        session.attn_mode = mode
    override = UniversalAttentionOverride(router)
    patched = override.install(model_patcher)
    return patched, router

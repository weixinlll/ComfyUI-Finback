"""Paper 2 & Paper 3 Universal Non-Adjacent Long-Schedule Thinning & True Endpoint Refresh.

Findings implemented:
  1. Non-Adjacent Long-Schedule Subgrid Thinning (`non_adjacent_thin_sigmas`):
     Across Anima (10->8), Z-Image (28->26, 28->24, 10->6), and Krea-2 (40->38), dropping
     non-adjacent interior knots from the native long sigma grid beat native shorter `simple`
     schedules 8/8 on MSE, SSIM, and RGB MAE at identical wall-clock time, because non-adjacent
     spacing avoids the constructive cross-term amplification `2<e_i, e_j>` proven in Paper 2.

  2. True Endpoint Velocity Refresh (`TrueEndpointRefreshSampler`):
     Corrects the off-by-one bug discovered in the 2026-12-27 audit (`zrefresh.py`):
     For each skipped interior knot in interval `[a, b]`, waits until the real endpoint `b`
     is evaluated, computes the true endpoint slope `(v_b - v_a) / (sigma_b - sigma_a)`, and
     applies the exact closed-form integral moment correction upon leaving `b`.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, List, Optional, Sequence, Tuple

import torch

from .hardware import safe_log
from .telemetry import FinbackSessionState


@dataclass(frozen=True)
class ThinnedSchedule:
    sigmas: torch.Tensor
    kept_indices: Tuple[int, ...]
    dropped_indices: Tuple[int, ...]
    orig_sigmas: torch.Tensor


def select_non_adjacent_drops(total_steps: int, drop_count: int) -> List[int]:
    """Choose `drop_count` interior step indices (1-based within [1, total_steps-1]) spaced non-adjacently.

    Preserves early structure formation (first ~25% steps) and final refinement step,
    preferring the smooth mid-late segment (~45%-85% of the schedule) with minimum gap >= 2.
    """
    if drop_count <= 0 or total_steps < 5:
        return []

    # Candidate interior knots (exclude index 0, early structure formation [0..35%], and final step)
    start_idx = max(2, int(round(0.35 * total_steps)))
    end_idx = total_steps - 2  # last eligible knot before final step (total_steps - 1)
    if end_idx < start_idx:
        return []

    max_non_adj = (end_idx - start_idx) // 2 + 1
    actual_drops = min(drop_count, max_non_adj)
    if actual_drops <= 0:
        return []

    # Special well-verified placement for 2 drops (matches 60% / 80% verified on Z-Image & Krea-2)
    if actual_drops == 2 and (end_idx - start_idx) >= 3:
        i1 = int(round(0.60 * total_steps))
        i2 = int(round(0.80 * total_steps))
        i1 = max(start_idx, min(end_idx - 2, i1))
        i2 = max(i1 + 2, min(end_idx, i2))
        return [i1, i2]

    if actual_drops == 1:
        idx = int(round(0.70 * total_steps))
        return [max(start_idx, min(end_idx, idx))]

    # Evenly distribute `actual_drops` non-adjacent knots in [start_idx, end_idx]
    span = end_idx - start_idx
    chosen: List[int] = []
    for k in range(actual_drops):
        frac = (k + 0.5) / actual_drops
        pos = start_idx + int(round(frac * span))
        if chosen and pos < chosen[-1] + 2:
            pos = chosen[-1] + 2
        chosen.append(pos)

    # Pull back from right if overflowed end_idx while keeping >=2 gap
    if chosen[-1] > end_idx:
        shift = chosen[-1] - end_idx
        chosen = [c - shift for c in chosen]
        for k in range(len(chosen) - 2, -1, -1):
            if chosen[k] > chosen[k + 1] - 2:
                chosen[k] = chosen[k + 1] - 2
    chosen = [c for c in chosen if start_idx <= c <= end_idx]
    # Guarantee strictly non-adjacent
    clean: List[int] = []
    for c in sorted(set(chosen)):
        if not clean or c - clean[-1] >= 2:
            clean.append(c)
    return clean


def non_adjacent_thin_sigmas(sigmas: torch.Tensor, drop_count: int) -> ThinnedSchedule:
    """Thin any monotonic ComfyUI `sigmas` tensor (length S+1, ending at 0.0) non-adjacently."""
    orig = sigmas.detach().clone()
    n = int(orig.numel())
    total_steps = n - 1
    if n < 6 or drop_count <= 0:
        kept = tuple(range(n))
        return ThinnedSchedule(sigmas=orig, kept_indices=kept, dropped_indices=(), orig_sigmas=orig)

    drops = select_non_adjacent_drops(total_steps, drop_count)
    drop_set = set(drops)
    kept = tuple(i for i in range(n) if i not in drop_set)
    idx_tensor = torch.tensor(kept, dtype=torch.long, device=orig.device)
    thinned = orig.index_select(0, idx_tensor)
    return ThinnedSchedule(
        sigmas=thinned,
        kept_indices=kept,
        dropped_indices=tuple(drops),
        orig_sigmas=orig,
    )


def compute_endpoint_refresh_moments(orig_sigmas: Sequence[float], kept_indices: Sequence[int]) -> dict[int, float]:
    """Compute exact closed-form integral refresh moments for each skipped gap `[a, b]`.

    For a skipped interval from original knot `a = kept[k]` to `b = kept[k+1]` (where `b - a >= 2`),
    the first-order trapezoid-vs-Euler discrepancy over `[sigma_a, sigma_b]` is:
        delta_x = 0.5 * (sigma_b - sigma_a)^2 * (v_b - v_a) / (sigma_b - sigma_a)
                = 0.5 * (sigma_b - sigma_a) * (v_b - v_a)
    More generally, accounting for intermediate dropped knots `m in (a, b)`:
        moment = sum_{j=a}^{b-1} (sigma_{j+1} - sigma_j) * (sigma_j - sigma_a)
    so that `moment / (sigma_b - sigma_a)` multiplies `(v_b - v_a)` strictly AFTER evaluating `v_b`!
    Returns a map `{thinned_step_idx_of_b: coeff}` where `coeff = moment / (sigma_b - sigma_a)`.
    """
    moments: dict[int, float] = {}
    for k in range(len(kept_indices) - 1):
        a = kept_indices[k]
        b = kept_indices[k + 1]
        if b - a < 2:
            continue
        sig_a = float(orig_sigmas[a])
        sig_b = float(orig_sigmas[b])
        ds_ab = sig_b - sig_a
        if abs(ds_ab) < 1e-8:
            continue
        # True discrete Euler residual over the dropped sub-intervals vs single step [a -> b]
        # Integral_a^b (s - sig_a) ds approximated on original subgrid:
        # sum_{j=a}^{b-1} (sig_{j+1} - sig_j) * (sig_j - sig_a)
        sub_moment = 0.0
        for j in range(a, b):
            sub_moment += (float(orig_sigmas[j + 1]) - float(orig_sigmas[j])) * (float(orig_sigmas[j]) - sig_a)
        # Applied on leaving thinned step k+1 (which corresponds to original knot b)
        moments[k + 1] = sub_moment / ds_ab
    return moments


def sample_euler_endpoint_refresh(
    model,
    x: torch.Tensor,
    sigmas: torch.Tensor,
    extra_args=None,
    callback=None,
    disable=None,
    refresh_moments: Optional[dict[int, float]] = None,
    refresh_scale: float = 0.5,
):
    """Euler sampler with corrected True-Endpoint Velocity Refresh (applied strictly after `b`).

    When `refresh_moments` is empty or None, reduces bit-for-bit to standard Euler.
    """
    extra_args = {} if extra_args is None else extra_args
    s_in = x.new_ones([x.shape[0]])
    prev_v = None
    moments = refresh_moments or {}

    for i in range(len(sigmas) - 1):
        sig = sigmas[i]
        sig_next = sigmas[i + 1]
        denoised = model(x, sig * s_in, **extra_args)
        v = (x - denoised) / sig.clamp_min(1e-8) if float(sig.item()) > 0 else torch.zeros_like(x)
        if callback is not None:
            callback({"x": x, "i": i, "sigma": sig, "sigma_hat": sig, "denoised": denoised})
        dt = sig_next - sig
        x = x + v * dt
        # Apply true-endpoint refresh correction strictly AFTER evaluating endpoint `b` (step `i`)
        if i in moments and prev_v is not None and refresh_scale != 0.0:
            coeff = float(moments[i]) * float(refresh_scale)
            x = x + coeff * (v - prev_v)
        prev_v = v
    return x


_STOCHASTIC_SAMPLER_TOKENS = ("sde", "ancestral", "ddpm", "lcm", "seeds_")


def _is_stochastic_sampler(sampler: Any) -> Tuple[bool, str]:
    """Detect samplers that draw sequential per-step random noise (where changing step count shifts RNG)."""
    fn = getattr(sampler, "sampler_function", None)
    fn_name = getattr(fn, "__name__", "") or type(sampler).__name__
    low = fn_name.lower()
    for tok in _STOCHASTIC_SAMPLER_TOKENS:
        if tok in low:
            return True, fn_name
    extra_opts = getattr(sampler, "extra_options", None)
    if isinstance(extra_opts, dict) and float(extra_opts.get("s_churn", 0.0) or 0.0) > 0.0:
        return True, f"{fn_name}(s_churn)"
    return False, fn_name


class _EulerRefreshSamplerProxy:
    """Thin delegate wrapping ComfyUI KSAMPLER to inject True-Endpoint Refresh on pure Euler runs."""

    def __init__(self, base_sampler: Any, moments: dict[int, float], refresh_scale: float = 0.35):
        self._base = base_sampler
        self._moments = moments
        self._refresh_scale = float(refresh_scale)

    def __getattr__(self, name: str):
        return getattr(self._base, name)

    def max_denoise(self, model_wrap, sigmas):
        return self._base.max_denoise(model_wrap, sigmas)

    def sample(self, model_wrap, sigmas, extra_args, callback, noise, latent_image=None, denoise_mask=None, disable_pbar=False):
        def _refresh_fn(model, x, sigs, extra_args=None, callback=None, disable=None, **_kw):
            return sample_euler_endpoint_refresh(
                model,
                x,
                sigs,
                extra_args=extra_args,
                callback=callback,
                disable=disable,
                refresh_moments=self._moments,
                refresh_scale=self._refresh_scale,
            )

        orig_fn = self._base.sampler_function
        try:
            self._base.sampler_function = _refresh_fn
            return self._base.sample(
                model_wrap, sigmas, extra_args, callback, noise,
                latent_image=latent_image, denoise_mask=denoise_mask, disable_pbar=disable_pbar,
            )
        finally:
            self._base.sampler_function = orig_fn


def install_universal_schedule_thinning(
    model_patcher,
    drop_frac: float = 0.25,
    min_steps: int = 7,
    max_drops: int = 12,
    enable_endpoint_refresh: bool = True,
    refresh_scale: float = 0.20,
    session: Optional[FinbackSessionState] = None,
    verbose: bool = True,
):
    """Install zero-template Non-Adjacent Schedule Thinning via ComfyUI `WrappersMP.OUTER_SAMPLE`.

    Automatically thins deterministic ODE schedules (Euler, DPM++ 2M, UniPC, IPNDM, DEIS, etc.)
    along the exact original `sigmas` subgrid while preserving stochastic SDE/ancestral RNG steps
    untouched.
    """
    patched = model_patcher.clone()
    try:
        import comfy.patcher_extension as pe
        outer_key = pe.WrappersMP.OUTER_SAMPLE
    except Exception:
        return patched

    if session is not None:
        session.sched_active = True

    def _outer_sample_wrapper(executor, noise, latent_image, sampler, sigmas, *args, **kwargs):
        if not isinstance(sigmas, torch.Tensor) or sigmas.ndim != 1 or sigmas.numel() < (min_steps + 1):
            if session is not None:
                session.sched_dropped_steps = 0
                session.sched_bypass_reason = f"short({int(sigmas.numel()) - 1 if isinstance(sigmas, torch.Tensor) else 0})"
            return executor(noise, latent_image, sampler, sigmas, *args, **kwargs)

        orig_steps = int(sigmas.numel()) - 1
        # Verify monotonic non-increasing denoising schedule
        diffs = sigmas[1:] - sigmas[:-1]
        if bool((diffs > 1e-6).any().item()):
            return executor(noise, latent_image, sampler, sigmas, *args, **kwargs)

        is_stoch, fn_name = _is_stochastic_sampler(sampler)
        if is_stoch:
            if session is not None:
                session.sched_thinned_from = orig_steps
                session.sched_thinned_to = orig_steps
                session.sched_dropped_steps = 0
                session.sched_refresh_active = False
                session.sched_bypass_reason = f"stochastic({fn_name})"
            safe_log(verbose, "ScheduleThinning preserved stochastic sampler %s (%d steps)", fn_name, orig_steps)
            return executor(noise, latent_image, sampler, sigmas, *args, **kwargs)

        target_drops = max(1, min(int(max_drops), int(round(orig_steps * float(drop_frac)))))
        thinned = non_adjacent_thin_sigmas(sigmas, target_drops)
        n_dropped = len(thinned.dropped_indices)
        if n_dropped <= 0:
            return executor(noise, latent_image, sampler, sigmas, *args, **kwargs)

        new_steps = int(thinned.sigmas.numel()) - 1
        eff_sampler = sampler
        used_refresh = False
        extra_opts = getattr(sampler, "extra_options", None)
        if (
            enable_endpoint_refresh
            and fn_name == "sample_euler"
            and not extra_opts
            and hasattr(sampler, "sampler_function")
        ):
            orig_list = [float(v) for v in sigmas.detach().float().cpu().tolist()]
            moments = compute_endpoint_refresh_moments(orig_list, thinned.kept_indices)
            if moments:
                eff_sampler = _EulerRefreshSamplerProxy(sampler, moments, refresh_scale=refresh_scale)
                used_refresh = True

        if session is not None:
            session.sched_thinned_from = orig_steps
            session.sched_thinned_to = new_steps
            session.sched_dropped_steps = n_dropped
            session.sched_refresh_active = used_refresh
            session.sched_bypass_reason = ""

        safe_log(
            verbose,
            "ScheduleThinning %d -> %d steps (-%d non-adjacent knots: %s, sampler=%s, refresh=%s)",
            orig_steps, new_steps, n_dropped, list(thinned.dropped_indices), fn_name, used_refresh,
        )
        return executor(noise, latent_image, eff_sampler, thinned.sigmas, *args, **kwargs)

    if hasattr(patched, "add_wrapper_with_key"):
        patched.add_wrapper_with_key(outer_key, "finback_sigma_thinning", _outer_sample_wrapper)
    else:
        pe.add_wrapper_with_key(outer_key, "finback_sigma_thinning", _outer_sample_wrapper, patched.model_options, is_model_options=True)
    return patched

"""Paper 2 Identifiability & Propagation-Aware Runtime Guards.

Directly translates Paper 2's theoretical and empirical findings into executable runtime
safeguards for any diffusion trajectory without offline calibration or model templates:

  1. CompositeSpatialSentinel (Propositions 1-2 & Cross-Position Identifiability):
     Paper 2 proved that pointwise error norms and pointwise local-history Gram matrices
     cannot distinguish amplifying (G > 2) from contracting (G < 1) perturbations.
     To escape local-Gram blindness at negligible cost (<0.15ms), we combine:
       - Global normalized L1 drift,
       - Top-5% worst-token spatial tail drift (catches thin hands, watch needles, text),
       - Cross-position neighbor-difference / spatial-gradient drift (captures the
         cross-position relational structure discarded by pointwise Gram matrices).

  2. TrajectoryPhaseController (Non-Markovian Rebound & Few-Step Regime Protection):
     Paper 2 showed in both BF16 and Pure-FP32 that early/mid perturbations can contract
     transiently before rebounding 10x-86x at the terminal step, and that adjacent skips
     suffer constructive cross-term amplification (2<e_i, e_j>).
     This controller reads ComfyUI's live `sample_sigmas` tensor to:
       - Automatically protect few-step distilled models (<= 10 steps) from destructive
         cross-step caching,
       - Enforce warmup, tail-exact, and early-mid structural lock windows (`p in [0.18, 0.50]`)
         where threshold tightens and `max_consec_skip` is capped at 1 (strictly non-adjacent),
       - Detect new sampling runs automatically (zero cross-request leakage) and guard
         against higher-order/sub-step duplicate sigma evaluations (Heun, DPM++ 2S, SDE).

  3. OnlineAmplificationTracker:
     Self-calibrates the effective local-to-terminal amplification multiplier online from
     actual exact anchor measurements on the current image.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import torch


@dataclass(frozen=True)
class CompositeDrift:
    score: float
    global_rel: float
    tail_rel: float
    cross_pos_rel: float


class CompositeSpatialSentinel:
    """Identifiability-escaping spatial drift metric combining global, tail, and cross-position cues."""

    def __init__(self, tail_weight: float = 0.35, cross_pos_weight: float = 0.45):
        self.tail_weight = float(tail_weight)
        self.cross_pos_weight = float(cross_pos_weight)

    def measure(self, err: torch.Tensor, scale: torch.Tensor) -> CompositeDrift:
        """Measure drift between error tensor `err` and reference scale tensor `scale`.

        Works on arbitrary token shapes: (N, D), (C, H, W), (C, T, H, W), or flat 1D.
        """
        e = err.float()
        s = scale.float()
        abs_e = e.abs()
        abs_s = s.abs()
        denom = float(abs_s.mean().clamp_min(1e-6).item())
        glob = float(abs_e.mean().item()) / denom

        # 1. Top-5% worst-token spatial tail (localized detail / exclusion guard)
        tail = 0.0
        if self.tail_weight > 0.0 and e.ndim >= 2:
            if e.ndim == 2:
                # (N, D) sequence tokens
                tok_err = abs_e.mean(dim=-1)
            else:
                # (C, H, W) or (C, T, H, W): reduce channel dim 0, flatten spatial/temporal positions
                tok_err = abs_e.mean(dim=0).flatten()
            n_pos = int(tok_err.numel())
            if n_pos >= 8:
                k_top = max(1, n_pos // 20)
                top5 = float(tok_err.topk(k_top, largest=True, sorted=False).values.mean().item())
                tail = top5 / denom

        # 2. Cross-position neighbor-difference drift (escapes Paper 2 pointwise Gram blindness!)
        cross_pos = 0.0
        if self.cross_pos_weight > 0.0 and e.ndim >= 2:
            if e.ndim == 2 and e.shape[0] >= 4:
                # Token sequence neighbor difference along token axis
                de = e[1:] - e[:-1]
                ds = s[1:] - s[:-1]
                ds_den = float(ds.abs().mean().clamp_min(1e-6).item())
                cross_pos = float(de.abs().mean().item()) / ds_den
            elif e.ndim >= 3 and e.shape[-1] >= 4 and e.shape[-2] >= 4:
                # Spatial 2D gradient difference along H and W
                de_h = e[..., 1:, :] - e[..., :-1, :]
                ds_h = s[..., 1:, :] - s[..., :-1, :]
                de_w = e[..., :, 1:] - e[..., :, :-1]
                ds_w = s[..., :, 1:] - s[..., :, :-1]
                ds_den = float(
                    0.5 * (ds_h.abs().mean() + ds_w.abs().mean()).clamp_min(1e-6).item()
                )
                cross_pos = float(0.5 * (de_h.abs().mean() + de_w.abs().mean()).item()) / ds_den

        score = max(glob, self.tail_weight * tail, self.cross_pos_weight * cross_pos)
        return CompositeDrift(
            score=score,
            global_rel=glob,
            tail_rel=tail,
            cross_pos_rel=cross_pos,
        )

    def measure_tuple(
        self,
        errs: Sequence[torch.Tensor],
        scales: Sequence[torch.Tensor],
    ) -> CompositeDrift:
        """Measure drift across all streams in a multi-tensor tuple (e.g. MMDiT img + txt), taking max."""
        worst = CompositeDrift(0.0, 0.0, 0.0, 0.0)
        for e, s in zip(errs, scales):
            if e.numel() == 0:
                continue
            d = self.measure(e, s)
            if d.score >= worst.score:
                worst = d
        return worst


@dataclass(frozen=True)
class StepPhaseInfo:
    step_idx: int
    total_steps: int
    progress: float
    is_new_run: bool
    is_substep: bool
    is_few_step: bool
    in_warmup: bool
    in_lock_window: bool
    in_tail: bool


class TrajectoryPhaseController:
    """Zero-template trajectory phase detector driven solely by live `sample_sigmas` and `sigma`."""

    def __init__(
        self,
        min_steps_for_cross_step: int = 12,
        warmup_frac: float = 0.16,
        min_warmup: int = 3,
        tail_frac: float = 0.07,
        min_tail: int = 1,
        lock_start: float = 0.18,
        lock_end: float = 0.50,
    ):
        self.min_steps_for_cross_step = int(min_steps_for_cross_step)
        self.warmup_frac = float(warmup_frac)
        self.min_warmup = int(min_warmup)
        self.tail_frac = float(tail_frac)
        self.min_tail = int(min_tail)
        self.lock_start = float(lock_start)
        self.lock_end = float(lock_end)

        self._sigmas_sig: Optional[Tuple[int, float, float]] = None
        self._sigmas_list: Optional[Tuple[float, ...]] = None
        self._last_sigma: Optional[float] = None
        self._last_step_idx: int = -1
        self._max_step_seen: int = -1
        self._branch_last: dict = {}
        self._fallback_step_counter: int = 0

    def reset(self) -> None:
        self._sigmas_sig = None
        self._sigmas_list = None
        self._last_sigma = None
        self._last_step_idx = -1
        self._max_step_seen = -1
        self._branch_last.clear()
        self._fallback_step_counter = 0

    @staticmethod
    def _extract_sigmas(sigmas_tensor: Optional[torch.Tensor]) -> Optional[Tuple[float, ...]]:
        if not isinstance(sigmas_tensor, torch.Tensor) or sigmas_tensor.numel() < 2:
            return None
        vals = sigmas_tensor.detach().float().reshape(-1).cpu().tolist()
        return tuple(float(v) for v in vals)

    @staticmethod
    def _branch_tokens(branch_key) -> Tuple:
        if branch_key is None:
            return ("__global__",)
        if isinstance(branch_key, (tuple, list)):
            return tuple(branch_key) if len(branch_key) > 0 else ("__global__",)
        return (branch_key,)

    def observe(
        self,
        sigma_val: float,
        sample_sigmas: Optional[torch.Tensor] = None,
        branch_key=None,
    ) -> StepPhaseInfo:
        """Determine phase info for the current denoising sigma without hardcoded step counts.

        Passing `branch_key` (e.g. `cond_or_uncond` tuple `(0,)`, `(1,)`, or `(0, 1)`) prevents
        unbatched pos/neg evaluations at the same sigma (e.g. Z-Image or Vel-Ridge split steps)
        from being misclassified as higher-order sampler substeps.
        """
        sig_list = self._extract_sigmas(sample_sigmas)
        is_new_run = False
        b_tokens = self._branch_tokens(branch_key)

        if sig_list is not None:
            sig_key = (len(sig_list), round(sig_list[0], 6), round(sig_list[-1], 6))
            if self._sigmas_sig != sig_key:
                is_new_run = True
                self._sigmas_sig = sig_key
                self._sigmas_list = sig_list
                self._last_sigma = None
                self._last_step_idx = -1
                self._max_step_seen = -1
                self._branch_last.clear()

            total_steps = max(1, len(sig_list) - 1)
            active = sig_list[:-1]
            best_idx = min(range(len(active)), key=lambda i: abs(active[i] - sigma_val))
            # Detect new run if sigma jumped back to step 0 after progressing past step 0,
            # or jumped sharply upward in sigma.
            if self._max_step_seen >= 1 and best_idx == 0:
                is_new_run = True
                self._last_sigma = None
                self._last_step_idx = -1
                self._max_step_seen = -1
                self._branch_last.clear()
            elif self._last_sigma is not None and sigma_val > self._last_sigma * 1.15 + 1e-4:
                is_new_run = True
                self._last_sigma = None
                self._last_step_idx = -1
                self._max_step_seen = -1
                self._branch_last.clear()

            is_substep = False
            if not is_new_run:
                for bt in b_tokens:
                    prev = self._branch_last.get(bt)
                    if (
                        prev is not None
                        and prev[0] == best_idx
                        and abs(sigma_val - prev[1]) <= 1e-4 * max(1.0, abs(sigma_val))
                    ):
                        is_substep = True
                        break
            step_idx = best_idx
        else:
            # Fallback when custom sampler didn't attach sample_sigmas
            if self._last_sigma is None or sigma_val > self._last_sigma * 1.05 + 1e-4:
                is_new_run = True
                self._fallback_step_counter = 0
                self._branch_last.clear()
                self._max_step_seen = -1
                step_idx = 0
                is_substep = False
            elif abs(sigma_val - self._last_sigma) <= 1e-5 * max(1.0, abs(sigma_val)):
                step_idx = self._fallback_step_counter
                is_substep = any(
                    bt in self._branch_last and self._branch_last[bt][0] == step_idx
                    for bt in b_tokens
                )
            else:
                self._fallback_step_counter += 1
                step_idx = self._fallback_step_counter
                is_substep = False
            total_steps = max(step_idx + 2, 20)

        self._last_sigma = sigma_val
        self._last_step_idx = step_idx
        self._max_step_seen = max(self._max_step_seen, step_idx)
        for bt in b_tokens:
            self._branch_last[bt] = (step_idx, sigma_val)

        progress = float(step_idx) / float(max(total_steps - 1, 1))
        is_few_step = total_steps < self.min_steps_for_cross_step
        warmup_steps = max(self.min_warmup, int(round(self.warmup_frac * total_steps)))
        tail_steps = max(self.min_tail, int(round(self.tail_frac * total_steps)))
        # Ensure warmup + tail never swallow all interior steps on medium schedules
        if warmup_steps + tail_steps >= total_steps:
            warmup_steps = max(1, total_steps // 3)
            tail_steps = 1

        in_warmup = step_idx < warmup_steps
        in_tail = step_idx >= (total_steps - tail_steps)
        in_lock = (not in_warmup) and (not in_tail) and (self.lock_start <= progress <= self.lock_end)

        return StepPhaseInfo(
            step_idx=step_idx,
            total_steps=total_steps,
            progress=progress,
            is_new_run=is_new_run,
            is_substep=is_substep,
            is_few_step=is_few_step,
            in_warmup=in_warmup,
            in_lock_window=in_lock,
            in_tail=in_tail,
        )


class OnlineAmplificationTracker:
    """Online self-calibrating error amplification tracker for Paper 2/3 runtime budgeting."""

    def __init__(self, init_rate: float = 0.25, ema_alpha: float = 0.35):
        self.init_rate = float(init_rate)
        self.ema_alpha = float(ema_alpha)
        self.err_per_drift = float(init_rate)
        self.accum_err = 0.0
        self.observations = 0

    def reset(self) -> None:
        self.err_per_drift = self.init_rate
        self.accum_err = 0.0
        self.observations = 0

    def observe_exact_anchor(self, pred_err: float, pos_drift: float, cfg_scale: float) -> None:
        if pos_drift > 1e-4:
            denom = max(abs(cfg_scale - 1.0), 0.25)
            inst_rate = (pred_err / denom) / pos_drift
            clamped = min(1.0, max(0.02, inst_rate))
            self.err_per_drift = (1.0 - self.ema_alpha) * self.err_per_drift + self.ema_alpha * clamped
            self.observations += 1
        self.accum_err = 0.0

    def estimate_step_error(self, eff_drift: float, cfg_scale: float) -> float:
        return max(abs(cfg_scale - 1.0), 0.25) * self.err_per_drift * eff_drift

    def would_exceed(self, eff_drift: float, cfg_scale: float, budget_tau: float) -> bool:
        return (self.accum_err + self.estimate_step_error(eff_drift, cfg_scale)) > budget_tau

    def accumulate(self, eff_drift: float, cfg_scale: float) -> None:
        self.accum_err += self.estimate_step_error(eff_drift, cfg_scale)

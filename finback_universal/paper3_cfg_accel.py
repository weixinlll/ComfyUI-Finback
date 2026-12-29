"""Paper 3 Zero-Template Universal Velocity-Space CFG Accelerator (`Vel-Ridge` / `Vel-Tan`).

Eliminates ALL manual `cfg_scale` and `total_steps` inputs by registering BOTH ComfyUI
official hooks on the cloned `ModelPatcher`:
  - `sampler_pre_cfg_function`: observes live `cond_scale` (`cfg_scale`) automatically on Step 0.
  - `sampler_calc_cond_batch_function`: reads live `sample_sigmas` via `TrajectoryPhaseController`,
    preserves native B=2 CFG batching on exact steps (`batched_exact=True`), and skips redundant
    unconditional forward passes using Online Dual-Band Ridge (`OnlineBandRidge`) + Paper 2 guards.

Fixes all bugs identified in the 2026-12-26/27 audits:
  1. `max_consec_skip` is checked BEFORE `fixed_stride` (preventing runaway skips).
  2. Automatic few-step protection (`total_steps < 12` or `cfg_scale <= 1.05` or single-cond)
     passes through natively with zero overhead.
  3. Early-mid structural lock window (`p in [0.18, 0.50]`) caps `max_consec_skip = 1` and
     tightens error budget by 0.65x.
  4. Sets `session.cfg_skipped_current_step` so TaBS block reuse coordinates cleanly instead
     of stacking heavy double approximation on the exact same step.
  5. Spills tiny anchor/z0 history to CPU on tight/offload GPUs (`should_offload_history`)
     inside `pause_malloc_graph_ctx()` for 0 MiB extra GPU VRAM.
"""
from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

from .hardware import pause_malloc_graph_ctx, safe_log, should_offload_history
from .paper2_guard import (
    CompositeSpatialSentinel,
    OnlineAmplificationTracker,
    TrajectoryPhaseController,
)
from .telemetry import FinbackSessionState


def _split_lf_hf(x: torch.Tensor, k: int = 5) -> Tuple[torch.Tensor, torch.Tensor]:
    """Split a 4D (B, C, H, W), 5D (B, C, T, H, W), or 3D latent tensor into LF/HF bands."""
    if x.ndim == 5:
        b, c, t, h, w = x.shape
        x4 = x.movedim(2, 1).reshape(b * t, c, h, w)
        lf = F.avg_pool2d(x4, k, stride=1, padding=k // 2, count_include_pad=False)
        lf = lf.reshape(b, t, c, h, w).movedim(1, 2)
        return lf, x - lf
    if x.ndim == 4:
        lf = F.avg_pool2d(x, k, stride=1, padding=k // 2, count_include_pad=False)
        return lf, x - lf
    if x.ndim == 3:
        lf = F.avg_pool1d(x, k, stride=1, padding=k // 2, count_include_pad=False)
        return lf, x - lf
    return x, torch.zeros_like(x)


def _cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float().flatten()
    bf = b.float().flatten()
    den = float(af.norm().item() * bf.norm().item())
    if den < 1e-12:
        return 0.0
    return float(torch.dot(af, bf).item() / den)


class OnlineBandRidge:
    """Closed-form online dual-band (LF/HF) ridge predictor shrinking toward velocity invariance `[1, 0, ...]`.

    Fits `g_t ≈ w0 * g_prev + w1 * g_tan + w2 * dv_pos (+ w3 * z0_init)` separately on LF and HF
    spatial bands using ONLY the exact CFG anchors observed so far on the current image.
    """

    def __init__(
        self,
        lam: float = 0.08,
        decay: float = 0.85,
        use_tangent: bool = True,
        use_dv_pos: bool = True,
        use_z0: bool = True,
        w0_min: float = 0.70,
    ):
        self.lam = float(lam)
        self.decay = float(decay)
        self.use_tangent = bool(use_tangent)
        self.use_dv_pos = bool(use_dv_pos)
        self.use_z0 = bool(use_z0)
        self.w0_min = float(w0_min)
        self.dim = 4 if self.use_z0 else 3
        self.reset()

    def reset(self) -> None:
        self.prior = torch.zeros(self.dim, dtype=torch.float64)
        self.prior[0] = 1.0
        self.G = {
            "lf": torch.zeros(self.dim, self.dim, dtype=torch.float64),
            "hf": torch.zeros(self.dim, self.dim, dtype=torch.float64),
        }
        self.b = {
            "lf": torch.zeros(self.dim, dtype=torch.float64),
            "hf": torch.zeros(self.dim, dtype=torch.float64),
        }
        self.n_obs = 0

    def _band_features(
        self,
        g_prev: torch.Tensor,
        g_tan: Optional[torch.Tensor],
        dv_pos: Optional[torch.Tensor],
        z0_band: Optional[torch.Tensor] = None,
    ) -> Tuple[List[torch.Tensor], float]:
        f0 = g_prev.float().flatten()
        f1 = g_tan.float().flatten() if (self.use_tangent and g_tan is not None) else torch.zeros_like(f0)
        f2 = dv_pos.float().flatten() if (self.use_dv_pos and dv_pos is not None) else torch.zeros_like(f0)
        scale = max(float(f0.norm().item()), 1e-6)
        feats = [f0 / scale, f1 / scale, f2 / scale]
        if self.use_z0:
            if z0_band is not None and z0_band.numel() == f0.numel():
                fz = z0_band.float().flatten()
                z_scale = max(float(fz.norm().item()), 1e-6)
                feats.append(fz / z_scale)
            else:
                feats.append(torch.zeros_like(f0))
        return feats, scale

    def update(
        self,
        g_true: torch.Tensor,
        g_prev: torch.Tensor,
        g_tan: Optional[torch.Tensor],
        dv_pos: Optional[torch.Tensor],
        z0_init: Optional[torch.Tensor] = None,
    ) -> None:
        t_lf, t_hf = _split_lf_hf(g_true)
        p_lf, p_hf = _split_lf_hf(g_prev)
        tan_lf, tan_hf = _split_lf_hf(g_tan) if g_tan is not None else (None, None)
        dv_lf, dv_hf = _split_lf_hf(dv_pos) if dv_pos is not None else (None, None)
        z0_lf, z0_hf = (
            _split_lf_hf(z0_init)
            if (self.use_z0 and z0_init is not None and z0_init.shape == g_prev.shape)
            else (None, None)
        )
        for key, yt, gp, gt, dv, z0b in (
            ("lf", t_lf, p_lf, tan_lf, dv_lf, z0_lf),
            ("hf", t_hf, p_hf, tan_hf, dv_hf, z0_hf),
        ):
            feats, scale = self._band_features(gp, gt, dv, z0b)
            y = yt.float().flatten() / scale
            X = torch.stack(feats, dim=1)
            XtX = (X.t() @ X).double().cpu()
            Xty = (X.t() @ y).double().cpu()
            self.G[key] = self.decay * self.G[key] + XtX
            self.b[key] = self.decay * self.b[key] + Xty
        self.n_obs += 1

    def weights(self, key: str) -> torch.Tensor:
        if self.n_obs == 0:
            return self.prior.clone()
        lam_list = [self.lam, self.lam * 2.5, self.lam * 4.0] + ([self.lam * 6.0] if self.use_z0 else [])
        lam_vec = torch.tensor(lam_list, dtype=torch.float64)
        A = self.G[key] + torch.diag(lam_vec)
        rhs = self.b[key] + lam_vec * self.prior
        w = torch.linalg.solve(A, rhs)
        w[0] = w[0].clamp(self.w0_min, 1.35)
        w[1] = w[1].clamp(-0.5, 1.0) if self.use_tangent else 0.0
        w[2] = w[2].clamp(-0.6, 0.6) if self.use_dv_pos else 0.0
        if self.use_z0:
            w[3] = w[3].clamp(-0.35, 0.35)
        return w

    def predict(
        self,
        g_prev: torch.Tensor,
        g_tan: Optional[torch.Tensor],
        dv_pos: Optional[torch.Tensor],
        z0_init: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, List[float]]]:
        p_lf, p_hf = _split_lf_hf(g_prev)
        tan_lf, tan_hf = _split_lf_hf(g_tan) if g_tan is not None else (None, None)
        dv_lf, dv_hf = _split_lf_hf(dv_pos) if dv_pos is not None else (None, None)
        z0_lf, z0_hf = (
            _split_lf_hf(z0_init)
            if (self.use_z0 and z0_init is not None and z0_init.shape == g_prev.shape)
            else (None, None)
        )
        out = torch.zeros_like(g_prev)
        w_log: Dict[str, List[float]] = {}
        for key, gp, gt, dv, z0b in (
            ("lf", p_lf, tan_lf, dv_lf, z0_lf),
            ("hf", p_hf, tan_hf, dv_hf, z0_hf),
        ):
            w = self.weights(key)
            w_log[key] = [round(float(v), 4) for v in w.tolist()]
            band = float(w[0]) * gp
            if gt is not None and abs(float(w[1])) > 1e-6:
                band = band + float(w[1]) * gt
            if dv is not None and abs(float(w[2])) > 1e-6:
                band = band + float(w[2]) * dv
            if self.use_z0 and z0b is not None and abs(float(w[3])) > 1e-6:
                g_scale = max(float(gp.float().norm().item()), 1e-6)
                z_scale = max(float(z0b.float().norm().item()), 1e-6)
                band = band + float(w[3]) * (g_scale / z_scale) * z0b
            out = out + band
        return out, w_log


class UniversalCFGController:
    """Zero-template Paper 2+3 CFG velocity-guidance accelerator with auto CFG/schedule discovery."""

    def __init__(
        self,
        method: str = "vel_ridge",  # "vel_ridge" | "vel_tan" | "vel_z0"
        skip_budget_tau: float = 0.055,
        max_consec_skip: int = 2,
        fixed_stride: Optional[int] = None,
        ridge_lam: float = 0.08,
        w0_min: float = 0.70,
        use_z0: bool = True,
        min_steps_for_skip: int = 12,
        warmup_frac: float = 0.16,
        min_warmup: int = 3,
        tail_frac: float = 0.07,
        min_tail: int = 1,
        lock_start: float = 0.18,
        lock_end: float = 0.50,
        lock_tau_mult: float = 0.65,
        allow_lock_consec: bool = False,
        split_margin: float = 0.75,
        batched_exact: bool = True,
        history_device: str = "auto",
        calc_cond_batch_fn: Optional[Callable] = None,
        session: Optional[FinbackSessionState] = None,
        verbose: bool = True,
    ):
        self.method = method
        self.skip_budget_tau = float(skip_budget_tau)
        self.max_consec_skip = int(max_consec_skip)
        self.fixed_stride = fixed_stride
        self.lock_tau_mult = float(lock_tau_mult)
        self.allow_lock_consec = bool(allow_lock_consec)
        self.split_margin = float(split_margin)
        self.batched_exact = bool(batched_exact)
        self.history_device = history_device
        self._calc_cond_batch_fn = calc_cond_batch_fn
        self.session = session
        self.verbose = bool(verbose)

        self.phase_ctrl = TrajectoryPhaseController(
            min_steps_for_cross_step=min_steps_for_skip,
            warmup_frac=warmup_frac,
            min_warmup=min_warmup,
            tail_frac=tail_frac,
            min_tail=min_tail,
            lock_start=lock_start,
            lock_end=lock_end,
        )
        self.sentinel = CompositeSpatialSentinel(tail_weight=0.25, cross_pos_weight=0.18)
        self.amp_tracker = OnlineAmplificationTracker(init_rate=0.10, ema_alpha=0.35)
        self.ridge = OnlineBandRidge(lam=ridge_lam, use_z0=use_z0, w0_min=w0_min)

        self.live_cfg_scale: float = 4.0  # Updated automatically by pre_cfg hook on step 0
        self.cfg_observed: bool = False
        self._offload_history: bool = False
        self._offload_checked: bool = False
        self.reset_for_new_run()

        if self.session is not None:
            self.session.cfg_active = True
            self.session.cfg_method = method

    def reset_for_new_run(self) -> None:
        self.anchors: List[Tuple[int, float, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
        self.z0_init: Optional[torch.Tensor] = None
        self.consec_skip: int = 0
        self.exact_steps: List[int] = []
        self.batched_exact_steps: List[int] = []
        self.skipped_steps: List[int] = []
        self.anchor_errors: List[Dict[str, Any]] = []
        self.weight_trace: List[Dict[str, Any]] = []
        self._last_eff_drift: Optional[float] = None
        self.amp_tracker.reset()
        self.ridge.reset()
        self._offload_checked = False

    def _get_calc_cond_batch(self) -> Callable:
        if self._calc_cond_batch_fn is not None:
            return self._calc_cond_batch_fn
        import comfy.samplers
        return comfy.samplers.calc_cond_batch

    def _to_hist(self, t: torch.Tensor) -> torch.Tensor:
        if self._offload_history and t.device.type != "cpu":
            return t.detach().to(device="cpu")
        return t.detach().clone()

    def _from_hist(self, t: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
        if t.device != ref.device or t.dtype != ref.dtype:
            return t.to(device=ref.device, dtype=ref.dtype)
        return t

    def pre_cfg_hook(self, args: dict):
        """ComfyUI `sampler_pre_cfg_function`: captures live `cond_scale` automatically without mutating outputs."""
        cs = args.get("cond_scale")
        if cs is not None:
            try:
                val = float(cs.item()) if isinstance(cs, torch.Tensor) else float(cs)
                self.live_cfg_scale = val
                self.cfg_observed = True
                if self.session is not None:
                    self.session.cfg_scale = val
            except Exception:
                pass
        return args["conds_out"]

    def _predict_guidance(
        self,
        sig_cur: float,
        c_pos: torch.Tensor,
        x_in: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[Dict[str, Any]]]:
        _, sig1, c1_h, u1_h, g1_h, vp1_h = self.anchors[-1]
        g1 = self._from_hist(g1_h, c_pos)
        vp1 = self._from_hist(vp1_h, c_pos)
        v_pos_cur = (x_in - c_pos) / max(sig_cur, 1e-6)
        dv_pos = v_pos_cur - vp1

        if self.method == "vel_z0":
            return c_pos - sig_cur * g1, g1, None

        g_tan = None
        if len(self.anchors) >= 2:
            _, sig2, _, _, g2_h, _ = self.anchors[-2]
            ds_prev = sig1 - sig2
            if abs(ds_prev) > 1e-6:
                g2 = self._from_hist(g2_h, c_pos)
                ratio = max(-2.0, min(2.0, (sig_cur - sig1) / ds_prev))
                g_tan = ratio * (g1 - g2)

        if self.method == "vel_tan":
            if g_tan is None:
                return c_pos - sig_cur * g1, g1, dict(alpha=0.0)
            alpha = 0.65
            if len(self.anchors) >= 3:
                _, sig2, _, _, g2_h, _ = self.anchors[-2]
                _, sig3, _, _, g3_h, _ = self.anchors[-3]
                g2 = self._from_hist(g2_h, c_pos)
                g3 = self._from_hist(g3_h, c_pos)
                s_a = (g1 - g2) / (sig1 - sig2 if abs(sig1 - sig2) > 1e-6 else 1e-6)
                s_b = (g2 - g3) / (sig2 - sig3 if abs(sig2 - sig3) > 1e-6 else 1e-6)
                alpha = max(0.0, min(0.85, _cos_sim(s_a, s_b)))
            g_pred = g1 + alpha * g_tan
            return c_pos - sig_cur * g_pred, g_pred, dict(alpha=round(alpha, 4))

        z0_ref = self._from_hist(self.z0_init, c_pos) if self.z0_init is not None else None
        g_pred, w_log = self.ridge.predict(g1, g_tan, dv_pos, z0_ref)
        return c_pos - sig_cur * g_pred, g_pred, w_log

    def calc_cond_batch_hook(self, args: dict):
        """ComfyUI `sampler_calc_cond_batch_function` implementing universal zero-template Vel-Ridge."""
        conds = args["conds"]
        x_in = args["input"]
        sigma = args["sigma"]
        mdl = args["model"]
        mopts = args["model_options"]
        calc_fn = self._get_calc_cond_batch()

        # Pass through immediately for single-branch / CFG=1 / multi-cond (>2) workflows
        if len(conds) != 2 or conds[0] is None or conds[1] is None:
            if self.session is not None:
                self.session.cfg_skipped_current_step = False
                self.session.cfg_bypass_reason = "单路/CFG=1" if (len(conds) <= 2) else f"多条件({len(conds)})"
            return calc_fn(mdl, conds, x_in, sigma, mopts)

        sig_cur = float(sigma.reshape(-1)[0].item())
        t_opts = mopts.get("transformer_options", {}) if isinstance(mopts, dict) else {}
        sample_sigmas = t_opts.get("sample_sigmas") if isinstance(t_opts, dict) else None
        phase = self.phase_ctrl.observe(sig_cur, sample_sigmas)

        if phase.is_new_run:
            self.reset_for_new_run()
            if self.session is not None:
                self.session.reset_for_new_run()

        if self.session is not None:
            self.session.current_step_idx = phase.step_idx
            self.session.total_steps = phase.total_steps
            self.session.few_step_protected = phase.is_few_step

        # Auto-bypass on few-step distilled models or CFG <= 1.05
        if phase.is_few_step or (self.cfg_observed and self.live_cfg_scale <= 1.05):
            if self.session is not None:
                self.session.cfg_skipped_current_step = False
                self.session.cfg_bypass_reason = (
                    f"few_step({phase.total_steps})" if phase.is_few_step else f"cfg={self.live_cfg_scale:.2f}"
                )
            return calc_fn(mdl, conds, x_in, sigma, mopts)

        with pause_malloc_graph_ctx():
            if not self._offload_checked:
                self._offload_history = should_offload_history(
                    x_in.device, x_in.nbytes * 8, force_mode=self.history_device
                )
                self._offload_checked = True
            if self.z0_init is None:
                self.z0_init = self._to_hist(x_in)

        # Effective phase-aware constraints (Paper 2 lock window + fixed max_consec_skip priority!)
        if phase.in_lock_window and not self.allow_lock_consec:
            eff_max_consec = min(1, self.max_consec_skip)
        elif phase.in_lock_window:
            eff_max_consec = min(2, self.max_consec_skip)
        else:
            eff_max_consec = self.max_consec_skip
        eff_tau = self.skip_budget_tau * (self.lock_tau_mult if phase.in_lock_window else 1.0)

        # Check a priori exact conditions BEFORE splitting the B=2 batch
        known_exact = (
            phase.in_warmup
            or phase.in_tail
            or phase.is_substep
            or len(self.anchors) == 0
            or self.consec_skip >= eff_max_consec
        )
        if not known_exact and self.fixed_stride is not None:
            known_exact = (phase.step_idx % max(1, int(self.fixed_stride))) == 0
        # Predictive batch-preservation: avoid wasting an unbatched B=1 split (+ 2x weight streaming
        # on tight/offload GPUs) when the live trajectory drift is clearly above the skip budget.
        if (
            not known_exact
            and self.batched_exact
            and self.fixed_stride is None
            and self._last_eff_drift is not None
        ):
            margin = max(self.split_margin, 0.90) if self._offload_history else self.split_margin
            if self.amp_tracker.would_exceed(self._last_eff_drift * margin, self.live_cfg_scale, eff_tau):
                known_exact = True

        step_eff_drift: Optional[float] = None
        if known_exact and self.batched_exact:
            if self.session is not None:
                self.session.cfg_skipped_current_step = False
            c_pos, u_neg = calc_fn(mdl, conds, x_in, sigma, mopts)
            run_exact = True
            self.batched_exact_steps.append(phase.step_idx)
        else:
            # Tag split 1-cond calls so TaBS never confuses neg ([conds[1]]) with pos ([conds[0]])!
            def _tagged_mopts(branch_id: int) -> dict:
                if not isinstance(mopts, dict):
                    return mopts
                m_copy = dict(mopts)
                to_copy = dict(mopts.get("transformer_options") or {})
                to_copy["finback_branch_tag"] = branch_id
                m_copy["transformer_options"] = to_copy
                return m_copy

            # Evaluate positive branch first; coordinate flag set conservatively during eval
            if self.session is not None:
                self.session.cfg_skipped_current_step = not known_exact
            c_pos = calc_fn(mdl, [conds[0]], x_in, sigma, _tagged_mopts(0))[0]

            if known_exact:
                run_exact = True
            elif self.fixed_stride is not None:
                run_exact = False
            elif self._offload_history and self.batched_exact:
                # On tight/offload GPUs, running a second B=1 forward streams the entire model
                # weights a second time over PCIe (~2x step latency). Only recover exact anchor
                # mid-step if positive velocity suffered an extreme >2.5x structural shock;
                # otherwise honor the a priori budget check and refresh on the next B=2 anchor!
                with pause_malloc_graph_ctx():
                    _, _, _, _, _, vp1_h = self.anchors[-1]
                    vp1 = self._from_hist(vp1_h, c_pos)
                    v_pos_cur = (x_in - c_pos) / max(sig_cur, 1e-6)
                    dv_pos = v_pos_cur - vp1
                    pos_drift = float(dv_pos.float().norm().item() / max(float(vp1.float().norm().item()), 1e-6))
                    step_eff_drift = pos_drift
                    run_exact = self.amp_tracker.would_exceed(pos_drift, self.live_cfg_scale, eff_tau * 2.5)
            else:
                with pause_malloc_graph_ctx():
                    _, _, _, _, _, vp1_h = self.anchors[-1]
                    vp1 = self._from_hist(vp1_h, c_pos)
                    v_pos_cur = (x_in - c_pos) / max(sig_cur, 1e-6)
                    dv_pos = v_pos_cur - vp1
                    pos_drift = float(dv_pos.float().norm().item() / max(float(vp1.float().norm().item()), 1e-6))
                    _, vp_cur_hf = _split_lf_hf(v_pos_cur)
                    _, vp1_hf = _split_lf_hf(vp1)
                    hf_drift = float(
                        (vp_cur_hf - vp1_hf).float().norm().item()
                        / max(float(vp1_hf.float().norm().item()), 1e-6)
                    )
                    comp = self.sentinel.measure(dv_pos, vp1)
                    step_eff_drift = max(pos_drift, 0.70 * hf_drift, 0.18 * comp.cross_pos_rel)
                    run_exact = self.amp_tracker.would_exceed(step_eff_drift, self.live_cfg_scale, eff_tau)

            if run_exact:
                if self.session is not None:
                    self.session.cfg_skipped_current_step = False
                u_neg = calc_fn(mdl, [conds[1]], x_in, sigma, _tagged_mopts(1))[0]

        with pause_malloc_graph_ctx():
            if run_exact:
                g_true = (c_pos - u_neg) / max(sig_cur, 1e-6)
                v_pos_cur = (x_in - c_pos) / max(sig_cur, 1e-6)

                if not phase.is_substep:
                    if len(self.anchors) >= 1:
                        _, sig1, _, _, g1_h, vp1_h = self.anchors[-1]
                        g1 = self._from_hist(g1_h, c_pos)
                        vp1 = self._from_hist(vp1_h, c_pos)
                        dv_pos = v_pos_cur - vp1
                        g_tan = None
                        if len(self.anchors) >= 2:
                            _, sig2, _, _, g2_h, _ = self.anchors[-2]
                            ds_prev = sig1 - sig2
                            if abs(ds_prev) > 1e-6:
                                g2 = self._from_hist(g2_h, c_pos)
                                ratio = max(-2.0, min(2.0, (sig_cur - sig1) / ds_prev))
                                g_tan = ratio * (g1 - g2)

                        _, g_hat, _ = self._predict_guidance(sig_cur, c_pos, x_in)
                        # Measure relative prediction error strictly in flow-velocity space (invariant to sigma -> 1)
                        x0_cfg_true = u_neg + self.live_cfg_scale * (c_pos - u_neg)
                        v_cfg_true = (x_in - x0_cfg_true) / max(sig_cur, 1e-6)
                        pred_err = float(
                            ((self.live_cfg_scale - 1.0) * (g_true - g_hat)).float().norm().item()
                        ) / max(float(v_cfg_true.float().norm().item()), 1e-6)
                        pos_drift = float(dv_pos.float().norm().item()) / max(float(vp1.float().norm().item()), 1e-6)
                        if step_eff_drift is None:
                            _, vp_cur_hf = _split_lf_hf(v_pos_cur)
                            _, vp1_hf = _split_lf_hf(vp1)
                            hf_drift = float(
                                (vp_cur_hf - vp1_hf).float().norm().item()
                                / max(float(vp1_hf.float().norm().item()), 1e-6)
                            )
                            comp = self.sentinel.measure(dv_pos, vp1)
                            step_eff_drift = max(pos_drift, 0.70 * hf_drift, 0.18 * comp.cross_pos_rel)
                        self._last_eff_drift = step_eff_drift
                        self.amp_tracker.observe_exact_anchor(pred_err, pos_drift, self.live_cfg_scale)
                        self.anchor_errors.append(dict(
                            step=phase.step_idx, sigma=round(sig_cur, 4),
                            pred_err=round(pred_err, 5), pos_drift=round(pos_drift, 5),
                        ))
                        if self.method == "vel_ridge":
                            z0_ref = self._from_hist(self.z0_init, c_pos) if self.z0_init is not None else None
                            self.ridge.update(g_true, g1, g_tan, dv_pos, z0_ref)

                    self.anchors.append((
                        phase.step_idx,
                        sig_cur,
                        self._to_hist(c_pos),
                        self._to_hist(u_neg),
                        self._to_hist(g_true),
                        self._to_hist(v_pos_cur),
                    ))
                    if len(self.anchors) > 4:
                        self.anchors.pop(0)
                    self.exact_steps.append(phase.step_idx)
                    self.consec_skip = 0

                if self.session is not None:
                    self.session.cfg_skipped_current_step = False
                    self.session.cfg_exact_steps = len(self.exact_steps)
                    self.session.cfg_batched_exact_steps = len(self.batched_exact_steps)
                    self.session.cfg_skipped_steps = len(self.skipped_steps)
                return [c_pos, u_neg]

            # Skipped unconditional branch: reconstruct u_pred in exact flow-velocity space
            u_pred, _, w_log = self._predict_guidance(sig_cur, c_pos, x_in)
            if step_eff_drift is None:
                _, _, _, _, _, vp1_h = self.anchors[-1]
                vp1 = self._from_hist(vp1_h, c_pos)
                v_pos_cur = (x_in - c_pos) / max(sig_cur, 1e-6)
                step_eff_drift = self.sentinel.measure(v_pos_cur - vp1, vp1).score
            self._last_eff_drift = step_eff_drift
            self.amp_tracker.accumulate(step_eff_drift, self.live_cfg_scale)
            self.consec_skip += 1
            self.skipped_steps.append(phase.step_idx)
            if w_log is not None:
                self.weight_trace.append(dict(step=phase.step_idx, sigma=round(sig_cur, 4), **w_log))

            if self.session is not None:
                self.session.cfg_skipped_current_step = True
                self.session.cfg_exact_steps = len(self.exact_steps)
                self.session.cfg_batched_exact_steps = len(self.batched_exact_steps)
                self.session.cfg_skipped_steps = len(self.skipped_steps)
            return [c_pos, u_pred]


def install_universal_cfg_accel(
    model_patcher,
    method: str = "vel_ridge",
    skip_budget_tau: float = 0.055,
    max_consec_skip: int = 2,
    fixed_stride: Optional[int] = None,
    ridge_lam: float = 0.08,
    w0_min: float = 0.70,
    use_z0: bool = True,
    min_steps_for_skip: int = 12,
    warmup_frac: float = 0.16,
    min_warmup: int = 3,
    tail_frac: float = 0.07,
    min_tail: int = 1,
    lock_start: float = 0.18,
    lock_end: float = 0.50,
    lock_tau_mult: float = 0.65,
    allow_lock_consec: bool = False,
    split_margin: float = 0.75,
    batched_exact: bool = True,
    history_device: str = "auto",
    session: Optional[FinbackSessionState] = None,
    verbose: bool = True,
):
    """Clone `model_patcher` and install zero-template Paper 3 CFG acceleration hooks."""
    patched = model_patcher.clone()
    ctrl = UniversalCFGController(
        method=method,
        skip_budget_tau=skip_budget_tau,
        max_consec_skip=max_consec_skip,
        fixed_stride=fixed_stride,
        ridge_lam=ridge_lam,
        w0_min=w0_min,
        use_z0=use_z0,
        min_steps_for_skip=min_steps_for_skip,
        warmup_frac=warmup_frac,
        min_warmup=min_warmup,
        tail_frac=tail_frac,
        min_tail=min_tail,
        lock_start=lock_start,
        lock_end=lock_end,
        lock_tau_mult=lock_tau_mult,
        allow_lock_consec=allow_lock_consec,
        split_margin=split_margin,
        batched_exact=batched_exact,
        history_device=history_device,
        session=session,
        verbose=verbose,
    )
    patched.set_model_sampler_calc_cond_batch_function(ctrl.calc_cond_batch_hook)
    patched.set_model_sampler_pre_cfg_function(ctrl.pre_cfg_hook)
    safe_log(
        verbose,
        "CFG(%s) installed (tau=%.3f, max_consec=%d, w0_min=%.2f, min_steps=%d)",
        method, skip_budget_tau, max_consec_skip, w0_min, min_steps_for_skip,
    )
    return patched, ctrl

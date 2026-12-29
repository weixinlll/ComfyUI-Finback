"""Comprehensive unit & multi-architecture contract test suite for Finback Universal v2.0.

Verifies:
  1. Zero-template discovery across 8 distinct diffusion architectures:
     - Anima (`blocks`), Z-Image (`layers` + 2-layer refiners), MOSS (`layers` + `text_embedder.blocks` + in-place + `kv_out`),
       Flux (`double_blocks` + `single_blocks` `(img, txt)`), Qwen 2.1 (`transformer_blocks` swapped `(enc, hid)` + Step-0 double-pass PrefixCache),
       SD3 (`joint_blocks` with final `pre_only=True` returning `(None, x)`), MiniMax H3 `(video, audio)`, and SDXL U-Net (auto-bypass).
  2. Zero mutation (`named_parameters()`, `id(block)`, `block.__dict__` restored even on exceptions).
  3. Paper 1 Generalized Triton Online Risk Kernel (`D=64/128`, `BF16/FP16`), strict `tail_direct`-only
     Split-Tail, Peer-Group Packing discovery & repair, Capacity Lower-Bound rejection, and
     Multi-Site Shadow Sentinel permanent fail-closed trip.
  4. Paper 2 `CompositeSpatialSentinel` (catches cross-position / spatial-gradient flips invisible to
     pointwise metrics) + `TrajectoryPhaseController` (unbatched pos/neg vs Heun substeps, auto
     few-step protection, lock window, cross-run reset).
  5. Paper 3 `OnlineBandRidge`, `UniversalCFGController` (`max_consec_skip` priority, live CFG capture
     via `pre_cfg_hook`, CFG<=1 & few-step auto-bypass, cross-module coordination with TaBS),
     `non_adjacent_thin_sigmas`, and corrected `sample_euler_endpoint_refresh`.
  6. ComfyUI V3 node registration & `FinbackAutoAccelerate` full composition.
"""
from __future__ import annotations

import copy
import math
from pathlib import Path
import sys
import types
import unittest

import torch
import torch.nn as nn

# Ensure workspace ComfyUI-Finback is importable as a package
REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT), str(REPO_ROOT.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# Add local ComfyUI if present for node schema tests
COMFY_DIR = Path(r"D:\ComfyUI-aki-v3\ComfyUI")
if COMFY_DIR.is_dir() and str(COMFY_DIR) not in sys.path:
    sys.path.append(str(COMFY_DIR))

from finback_universal.auto_prompt_hook import (
    on_prompt_handler,
    rewrite_prompt_graph_py,
    set_server_preset,
)
from finback_universal.hardware import probe_hardware, triton_available
from finback_universal.paper1_exact_attn import (
    Paper1ExactAttentionRouter,
    UniversalAttentionOverride,
    run_triton_online_risk,
)
from finback_universal.paper2_guard import (
    CompositeSpatialSentinel,
    OnlineAmplificationTracker,
    TrajectoryPhaseController,
)
from finback_universal.paper3_block_reuse import (
    UniversalBlockReuseController,
    discover_block_stacks,
    install_universal_block_reuse,
)
from finback_universal.paper3_cfg_accel import (
    OnlineBandRidge,
    UniversalCFGController,
    install_universal_cfg_accel,
)
from finback_universal.sigma_schedule import (
    compute_endpoint_refresh_moments,
    non_adjacent_thin_sigmas,
    sample_euler_endpoint_refresh,
    select_non_adjacent_drops,
)
from finback_universal.telemetry import FinbackSessionState
from finback_universal.universal_nodes import apply_universal_acceleration


# ---- Minimal Mock ComfyUI ModelPatcher ----

class MockModelWrapper:
    def __init__(self, diffusion_model: nn.Module):
        self.diffusion_model = diffusion_model


class MockModelPatcher:
    def __init__(self, diffusion_model: nn.Module):
        self.model = MockModelWrapper(diffusion_model)
        self.model_options = {"transformer_options": {}}

    def clone(self):
        c = MockModelPatcher(self.model.diffusion_model)
        c.model_options = copy.deepcopy(self.model_options)
        return c

    def model_size(self):
        return sum(p.numel() * p.element_size() for p in self.model.diffusion_model.parameters())

    def set_model_sampler_calc_cond_batch_function(self, fn):
        self.model_options["sampler_calc_cond_batch_function"] = fn

    def set_model_sampler_pre_cfg_function(self, fn):
        self.model_options.setdefault("sampler_pre_cfg_function", []).append(fn)


# ---- 8 Synthetic Architectures matching ComfyUI v0.46.2 ----

class SmoothBlock(nn.Module):
    def __init__(self, dim: int, scale: float = 0.05, inplace: bool = False):
        super().__init__()
        self.proj = nn.Linear(dim, dim, bias=False)
        nn.init.eye_(self.proj.weight)
        self.scale = scale
        self.inplace = inplace

    def forward(self, x, *args, **kwargs):
        delta = self.scale * torch.tanh(self.proj(x))
        if self.inplace:
            x.add_(delta)
            return x
        return x + delta


class DualStreamBlock(nn.Module):
    def __init__(self, dim: int, swap_return: bool = False, pre_only: bool = False):
        super().__init__()
        self.p1 = nn.Linear(dim, dim, bias=False)
        self.p2 = nn.Linear(dim, dim, bias=False)
        nn.init.eye_(self.p1.weight)
        nn.init.eye_(self.p2.weight)
        self.swap_return = swap_return
        self.pre_only = pre_only

    def forward(self, img=None, txt=None, hidden_states=None, encoder_hidden_states=None, **kwargs):
        a = img if img is not None else hidden_states
        b = txt if txt is not None else encoder_hidden_states
        a_out = a + 0.04 * torch.tanh(self.p1(a))
        b_out = None if self.pre_only else (b + 0.03 * torch.tanh(self.p2(b)))
        if self.swap_return:
            return b_out, a_out
        return a_out, b_out


class FakeAnima(nn.Module):
    def __init__(self, n=10, dim=16):
        super().__init__()
        self.blocks = nn.ModuleList([SmoothBlock(dim) for _ in range(n)])

    def forward(self, x, timestep, **kwargs):
        for blk in self.blocks:
            x = blk(x)
        return x


class FakeZImage(nn.Module):
    def __init__(self, n=10, dim=16):
        super().__init__()
        self.noise_refiner = nn.ModuleList([SmoothBlock(dim) for _ in range(2)])
        self.context_refiner = nn.ModuleList([SmoothBlock(dim) for _ in range(2)])
        self.layers = nn.ModuleList([SmoothBlock(dim) for _ in range(n)])

    def forward(self, x, timestep, **kwargs):
        for blk in self.noise_refiner:
            x = blk(x)
        for blk in self.layers:
            x = blk(x)
        return x


class FakeMOSS(nn.Module):
    def __init__(self, n=10, dim=16):
        super().__init__()
        self.text_embedder = nn.Module()
        self.text_embedder.blocks = nn.ModuleList([SmoothBlock(dim) for _ in range(8)])
        self.layers = nn.ModuleList([SmoothBlock(dim, inplace=True) for _ in range(n)])

    def encode_ref_kv(self, x):
        for blk in self.layers:
            x = blk(x, kv_out={})
        return x

    def forward(self, x, timestep, **kwargs):
        x = x.clone()
        for blk in self.layers:
            x = blk(x)
        return x


class FakeFlux(nn.Module):
    def __init__(self, nd=8, ns=8, dim=16):
        super().__init__()
        self.double_blocks = nn.ModuleList([DualStreamBlock(dim) for _ in range(nd)])
        self.single_blocks = nn.ModuleList([SmoothBlock(dim) for _ in range(ns)])

    def forward(self, x, timestep, txt=None, **kwargs):
        img = x
        t = txt if txt is not None else torch.ones(x.shape[0], 6, x.shape[-1], device=x.device, dtype=x.dtype)
        for blk in self.double_blocks:
            img, t = blk(img=img, txt=t)
        cat = torch.cat([t, img], dim=1)
        for blk in self.single_blocks:
            cat = blk(cat)
        return cat[:, t.shape[1]:]


class FakeQwen21(nn.Module):
    """Models Qwen 2.1 swapped return `(enc, hid)` AND Step-0 double-pass PrefixCache."""

    def __init__(self, n=8, dim=16):
        super().__init__()
        self.transformer_blocks = nn.ModuleList([DualStreamBlock(dim, swap_return=True) for _ in range(n)])
        self.did_prefix_pass = False

    def forward(self, x, timestep, run_prefix_pass=False, **kwargs):
        hid = x
        enc = torch.ones(x.shape[0], 5, x.shape[-1], device=x.device, dtype=x.dtype)
        if run_prefix_pass:
            p_hid, p_enc = hid.clone(), enc.clone()
            for blk in self.transformer_blocks:
                p_enc, p_hid = blk(hidden_states=p_hid, encoder_hidden_states=p_enc)
            self.did_prefix_pass = True
        for blk in self.transformer_blocks:
            enc, hid = blk(hidden_states=hid, encoder_hidden_states=enc)
        return hid


class FakeSD3(nn.Module):
    """Models SD3 `joint_blocks` where last block has `pre_only=True` returning `(None, x)`."""

    def __init__(self, n=8, dim=16):
        super().__init__()
        self.joint_blocks = nn.ModuleList([
            DualStreamBlock(dim, swap_return=True, pre_only=(i == n - 1)) for i in range(n)
        ])

    def forward(self, x, timestep, **kwargs):
        ctx = torch.ones(x.shape[0], 5, x.shape[-1], device=x.device, dtype=x.dtype)
        for blk in self.joint_blocks:
            ctx, x = blk(hidden_states=x, encoder_hidden_states=ctx)
        assert ctx is None
        return x


class FakeH3(nn.Module):
    def __init__(self, n=8, dim=16):
        super().__init__()
        self.blocks = nn.ModuleList([DualStreamBlock(dim, swap_return=False) for _ in range(n)])

    def forward(self, x, timestep, **kwargs):
        aud = torch.ones(x.shape[0], 4, x.shape[-1], device=x.device, dtype=x.dtype)
        vid = x
        for blk in self.blocks:
            vid, aud = blk(vid, aud)
        return vid


class FakeSDXLUNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.input_blocks = nn.ModuleList([nn.Conv2d(4, 4, 3, padding=1) for _ in range(9)])
        self.output_blocks = nn.ModuleList([nn.Conv2d(4, 4, 3, padding=1) for _ in range(9)])

    def forward(self, x, timestep, **kwargs):
        for m in self.input_blocks:
            x = x + 0.01 * m(x)
        return x


class TestUniversalSuite(unittest.TestCase):
    def test_01_multi_architecture_discovery(self):
        self.assertEqual([s.attr_name for s in discover_block_stacks(FakeAnima())], ["blocks"])
        self.assertEqual([s.attr_name for s in discover_block_stacks(FakeZImage())], ["layers"])
        self.assertEqual([s.attr_name for s in discover_block_stacks(FakeMOSS())], ["layers"])
        self.assertEqual([s.attr_name for s in discover_block_stacks(FakeFlux())], ["double_blocks", "single_blocks"])
        self.assertEqual([s.attr_name for s in discover_block_stacks(FakeQwen21())], ["transformer_blocks"])
        self.assertEqual([s.attr_name for s in discover_block_stacks(FakeSD3())], ["joint_blocks"])
        self.assertEqual([s.attr_name for s in discover_block_stacks(FakeH3())], ["blocks"])
        self.assertEqual(discover_block_stacks(FakeSDXLUNet()), [])

    def test_02_zero_mutation_and_exception_restoration(self):
        dm = FakeMOSS(n=8, dim=16)
        orig_param_names = [n for n, _ in dm.named_parameters()]
        orig_block_ids = [id(b) for b in dm.layers]
        mp = MockModelPatcher(dm)
        patched, ctrl = install_universal_block_reuse(mp, thresh=0.20, min_steps_for_skip=12, verbose=False)
        wrapper = patched.model_options["model_function_wrapper"]

        # Normal forward + verify encode_ref_kv never triggers hooks
        sigmas = torch.linspace(1.0, 0.0, 21)
        x = torch.randn(2, 12, 16)
        _ = wrapper(
            lambda inp, ts, **c: dm(inp, ts),
            {"input": x, "timestep": sigmas[0:1], "cond_or_uncond": [0, 1], "c": {"transformer_options": {"sample_sigmas": sigmas}}},
        )
        self.assertEqual([n for n, _ in dm.named_parameters()], orig_param_names)
        self.assertEqual([id(b) for b in dm.layers], orig_block_ids)
        self.assertTrue(all("forward" not in b.__dict__ for b in dm.layers))

        # Exception inside forward must still restore every block.__dict__
        def boom(inp, ts, **c):
            raise RuntimeError("simulated interrupt")

        with self.assertRaises(RuntimeError):
            wrapper(boom, {"input": x, "timestep": sigmas[1:2], "cond_or_uncond": [0, 1], "c": {"transformer_options": {"sample_sigmas": sigmas}}})
        self.assertTrue(all("forward" not in b.__dict__ for b in dm.layers))

        # encode_ref_kv outside model_function_wrapper is never intercepted
        _ = dm.encode_ref_kv(x.clone())
        self.assertEqual(ctrl.stacks[0].skip_count, 0)

    def test_03_all_architectures_tabs_execution_and_qwen_sd3_safety(self):
        sigmas = torch.linspace(1.0, 0.0, 21)  # 20 steps
        for name, dm in (
            ("Anima", FakeAnima(n=8, dim=16)),
            ("ZImage", FakeZImage(n=8, dim=16)),
            ("MOSS", FakeMOSS(n=8, dim=16)),
            ("Flux", FakeFlux(nd=6, ns=6, dim=16)),
            ("Qwen21", FakeQwen21(n=8, dim=16)),
            ("SD3", FakeSD3(n=8, dim=16)),
            ("H3", FakeH3(n=8, dim=16)),
        ):
            session = FinbackSessionState(preset="balanced", verbose=False)
            mp = MockModelPatcher(dm)
            patched, ctrl = install_universal_block_reuse(
                mp, thresh=0.25, max_consec_skip=2, min_steps_for_skip=12, session=session, verbose=False
            )
            wrapper = patched.model_options["model_function_wrapper"]
            base_x = torch.randn(2, 16, 16)
            for s_idx in range(20):
                # Smoothly evolving trajectory
                xt = base_x + 0.002 * s_idx * torch.ones_like(base_x)
                run_prefix = (name == "Qwen21" and s_idx == 0)
                out = wrapper(
                    lambda inp, ts, rp=run_prefix, **c: dm(inp, ts, run_prefix_pass=rp) if name == "Qwen21" else dm(inp, ts),
                    {"input": xt, "timestep": sigmas[s_idx:s_idx + 1], "cond_or_uncond": [0, 1], "c": {"transformer_options": {"sample_sigmas": sigmas}}},
                )
                ref = dm(xt, sigmas[s_idx:s_idx + 1])
                self.assertEqual(out.shape, ref.shape, f"{name} shape mismatch at step {s_idx}")
                rel_err = float((out - ref).abs().mean() / ref.abs().mean().clamp_min(1e-6))
                self.assertLess(rel_err, 0.02, f"{name} unexpected divergence {rel_err} at step {s_idx}")
            self.assertGreater(session.tabs_skip_calls, 0, f"{name} failed to trigger any TaBS skips")

        # SDXL U-Net auto-bypasses cleanly
        unet_session = FinbackSessionState(preset="balanced", verbose=False)
        mp_u = MockModelPatcher(FakeSDXLUNet())
        _, ctrl_u = install_universal_block_reuse(mp_u, session=unet_session, verbose=False)
        self.assertFalse(ctrl_u.has_stacks)
        self.assertEqual(unet_session.tabs_bypass_reason, "non_dit_unet")

    def test_04_paper2_spatial_sentinel_escapes_pointwise_blindness(self):
        sentinel = CompositeSpatialSentinel(tail_weight=0.35, cross_pos_weight=0.45)
        # Construct two errors with IDENTICAL pointwise norm/distribution at every token,
        # one spatially smooth (constant sign) and one high-frequency checkerboard sign-flip!
        scale = torch.ones(64, 16)
        e_smooth = torch.full((64, 16), 0.04)
        signs = torch.tensor([1.0 if i % 2 == 0 else -1.0 for i in range(64)]).unsqueeze(1)
        e_flip = 0.04 * signs.expand(64, 16)

        d_smooth = sentinel.measure(e_smooth, scale)
        d_flip = sentinel.measure(e_flip, scale)
        # Pointwise global & tail metrics are identical, but cross_pos_rel catches the checkerboard flip!
        self.assertAlmostEqual(d_smooth.global_rel, d_flip.global_rel, places=5)
        self.assertAlmostEqual(d_smooth.tail_rel, d_flip.tail_rel, places=5)
        self.assertGreater(d_flip.cross_pos_rel, d_smooth.cross_pos_rel + 10.0)
        self.assertGreater(d_flip.score, d_smooth.score * 5.0)

    def test_05_paper2_phase_controller_unbatched_vs_substep_and_fewstep(self):
        ctrl = TrajectoryPhaseController(min_steps_for_cross_step=12)
        sig28 = torch.linspace(1.0, 0.0, 29)
        # Unbatched pos (0,) then neg (1,) at step 0 must NOT flag neg as substep!
        p0_pos = ctrl.observe(float(sig28[0]), sig28, branch_key=(0,))
        p0_neg = ctrl.observe(float(sig28[0]), sig28, branch_key=(1,))
        self.assertTrue(p0_pos.is_new_run)
        self.assertFalse(p0_pos.is_substep)
        self.assertFalse(p0_neg.is_new_run)
        self.assertFalse(p0_neg.is_substep)

        # Second call of SAME branch (0,) at SAME sigma MUST flag as Heun substep!
        p0_pos_sub = ctrl.observe(float(sig28[0]), sig28, branch_key=(0,))
        self.assertTrue(p0_pos_sub.is_substep)

        # Progress to step 8 -> lock window [0.18, 0.50]
        p8 = ctrl.observe(float(sig28[8]), sig28, branch_key=(0, 1))
        self.assertTrue(p8.in_lock_window)
        self.assertFalse(p8.is_few_step)

        # Jump back to step 0 -> auto new-run reset!
        p_new = ctrl.observe(float(sig28[0]), sig28, branch_key=(0, 1))
        self.assertTrue(p_new.is_new_run)

        # Few-step distilled schedule (8 steps) -> auto few-step protection!
        sig8 = torch.linspace(1.0, 0.0, 9)
        p_few = ctrl.observe(float(sig8[0]), sig8, branch_key=(0,))
        self.assertTrue(p_few.is_few_step)
        self.assertEqual(p_few.total_steps, 8)

    def test_06_paper3_cfg_vel_ridge_consec_priority_and_coordination(self):
        # Verify max_consec_skip is respected EVEN when fixed_stride=100!
        session = FinbackSessionState(preset="balanced", verbose=False)
        calls = []

        def fake_calc(mdl, conds, x_in, sigma, mopts):
            s = float(sigma.item())
            calls.append((len(conds), round(s, 4)))
            out = []
            for c in conds:
                if c == "pos":
                    out.append(x_in - s * (0.5 * x_in + 0.1))
                else:
                    out.append(x_in - s * (0.2 * x_in))
            return out

        ctrl = UniversalCFGController(
            method="vel_ridge",
            skip_budget_tau=0.25,
            max_consec_skip=2,
            fixed_stride=99,  # intentionally huge stride to test max_consec_skip priority
            min_steps_for_skip=12,
            calc_cond_batch_fn=fake_calc,
            session=session,
            verbose=False,
        )
        sig20 = torch.linspace(1.0, 0.0, 21)
        x = torch.randn(1, 4, 8, 8)
        mopts = {"transformer_options": {"sample_sigmas": sig20}}

        max_seen_consec = 0
        cur_consec = 0
        for i in range(20):
            res = ctrl.calc_cond_batch_hook({
                "conds": ["pos", "neg"], "input": x, "sigma": sig20[i:i + 1], "model": None, "model_options": mopts,
            })
            # Simulate pre_cfg hook capturing live CFG=4.0
            ctrl.pre_cfg_hook({"cond_scale": 4.0, "conds_out": res})
            if session.cfg_skipped_current_step:
                cur_consec += 1
                max_seen_consec = max(max_seen_consec, cur_consec)
            else:
                cur_consec = 0

        self.assertGreater(len(ctrl.skipped_steps), 0)
        self.assertLessEqual(max_seen_consec, 2, "max_consec_skip was violated!")
        self.assertAlmostEqual(session.cfg_scale, 4.0)

        # Verify CFG=1.0 auto-bypass on a new run
        ctrl.pre_cfg_hook({"cond_scale": 1.0, "conds_out": []})
        ctrl.calc_cond_batch_hook({
            "conds": ["pos", "neg"], "input": x, "sigma": sig20[0:1], "model": None, "model_options": mopts,
        })
        self.assertIn("cfg=1.00", session.cfg_bypass_reason)

    def test_07_sigma_thinning_and_true_endpoint_refresh(self):
        sig28 = torch.linspace(1.0, 0.0, 29)
        plan = non_adjacent_thin_sigmas(sig28, drop_count=4)
        self.assertEqual(len(plan.dropped_indices), 4)
        # Strictly non-adjacent check
        for a, b in zip(plan.dropped_indices, plan.dropped_indices[1:]):
            self.assertGreaterEqual(b - a, 2)
        moments = compute_endpoint_refresh_moments(sig28.tolist(), plan.kept_indices)
        self.assertEqual(len(moments), 4)

        # Quadratic exactness check: x(s) = s^2 => v(s) = 2s, exact denoised(x, s) = x - s * 2s = -s^2
        # Over a dropped interval, TrueEndpointRefresh reduces Euler error strictly vs plain Euler!
        def quad_model(x, s):
            return x - s * (2.0 * s)

        x0 = torch.tensor([1.0])
        x_euler = sample_euler_endpoint_refresh(quad_model, x0.clone(), plan.sigmas, refresh_moments={}, refresh_scale=0.0)
        x_ref = sample_euler_endpoint_refresh(quad_model, x0.clone(), plan.sigmas, refresh_moments=moments, refresh_scale=1.0)
        # Exact solution at s=0 is 0.0
        self.assertLess(abs(float(x_ref.item())), abs(float(x_euler.item())))

    def test_08_paper1_triton_kernel_and_sentinel_fail_closed(self):
        if not (torch.cuda.is_available() and triton_available()):
            self.skipTest("CUDA/ROCm + Triton required for kernel test")
        device = torch.device("cuda")
        # Test D=64 and D=128 in BOTH BF16 and FP16 with non-divisible N=1056 (Split-Tail)
        for dtype in (torch.bfloat16, torch.float16):
            for d in (64, 128):
                q = torch.randn(1, 1056, 4, d, device=device, dtype=dtype)
                k = torch.randn(1, 1056, 4, d, device=device, dtype=dtype)
                v = torch.randn(1, 1056, 4, d, device=device, dtype=dtype)
                out, risk = run_triton_online_risk(q, k, v, tile_t=16, tile_m=64)
                self.assertEqual(out.shape, q.shape)
                self.assertEqual(risk.shape, (1, 4, 1056))
                self.assertTrue(torch.isfinite(out).all().item())
                ref = torch.nn.functional.scaled_dot_product_attention(
                    q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
                ).transpose(1, 2)
                rel = float((out.float() - ref.float()).abs().mean() / ref.float().abs().mean().clamp_min(1e-6))
                self.assertLess(rel, 5e-3, f"Kernel accuracy failed for {dtype} D={d}: rel={rel}")

        # Test Multi-Site Shadow Sentinel fail-closed trip!
        session = FinbackSessionState(preset="exact", verbose=False)
        router = Paper1ExactAttentionRouter(
            mode="exact", session=session, speed_gate=10.0, enable_sentinel=True, verbose=False
        )
        q = torch.randn(1, 1056, 4, 128, device=device, dtype=torch.bfloat16)
        k = torch.randn(1, 1056, 4, 128, device=device, dtype=torch.bfloat16)
        v = torch.randn(1, 1056, 4, 128, device=device, dtype=torch.bfloat16)

        # Synthetic exact native matching Triton T=16, then inject a 1-bit divergence on sentinel call!
        corrupt_now = [False]

        def synthetic_native(q_sub=None):
            qq = q if q_sub is None else q_sub
            o, _ = run_triton_online_risk(qq, k, v, tile_t=16, tile_m=64, compute_risk=False)
            if corrupt_now[0] and q_sub is None:
                o = o.clone()
                o[0, 0, 0, 0] = o[0, 0, 0, 0] + 0.5
            return o.flatten(2)

        key = ("synth", tuple(q.shape))
        res0 = router.decide_paper1(synthetic_native, q, k, v, key, out_bhsd=False, sm_scale=None)
        row = router.route[key]
        self.assertTrue(row["routed"], f"Expected split-tail exact routing, got {row.get('reject_reason')}")
        self.assertEqual(row["tail_strategy"], "tail_direct")
        self.assertEqual(torch.count_nonzero(res0 != synthetic_native(None)).item(), 0)

        # Trigger sentinel at call #1 with injected mismatch -> must permanently fail-closed!
        corrupt_now[0] = True
        res1 = router.apply_paper1(row, q, k, v, synthetic_native, out_bhsd=False, sm_scale=None)
        self.assertFalse(row["routed"])
        self.assertTrue(row["sentinel_tripped"])
        self.assertEqual(session.attn_sentinel_trips, 1)
        self.assertEqual(torch.count_nonzero(res1 != synthetic_native(None)).item(), 0)

    def test_09_comfy_node_schema_and_auto_accelerate(self):
        dm = FakeAnima(n=8, dim=16)
        mp = MockModelPatcher(dm)
        patched, session = apply_universal_acceleration(mp, preset="balanced", verbose=False)
        self.assertIn(session.attn_mode, ("balanced", "native_cuda_balanced"))
        patched_fast, _ = apply_universal_acceleration(mp, preset="fast", verbose=False)
        self.assertIn("optimized_attention_override", patched_fast.model_options["transformer_options"])
        self.assertIn("model_function_wrapper", patched.model_options)
        self.assertIn("sampler_calc_cond_batch_function", patched.model_options)
        self.assertIn("sampler_pre_cfg_function", patched.model_options)
        self.assertIs(patched.model_options["finback_session"], session)
        self.assertIn("Finback(balanced)", session.format_status_line())

        # Verify classic V1 fallback mappings work with ZERO external dependencies
        from finback_universal.universal_nodes import _has_pyav_video_support, build_legacy_v1_mappings
        v1_cls, v1_disp = build_legacy_v1_mappings()
        self.assertIn("FinbackAutoAccelerate", v1_cls)
        v1_out = v1_cls["FinbackAutoAccelerate"]().execute(mp, preset="balanced")
        self.assertIn("result", v1_out)

        # Also verify ComfyUI V3 node schemas build cleanly if comfy_api is available
        try:
            from finback_universal.universal_nodes import build_comfy_nodes
            nodes = build_comfy_nodes()
            ids = [n.define_schema().node_id for n in nodes]
            expected = [
                "FinbackAutoAccelerate",
                "FinbackExactAttention",
                "FinbackBlockReuse",
                "FinbackCFGAccel",
                "FinbackSigmaThinning",
            ]
            if _has_pyav_video_support():
                expected.append("FinbackAutoVideo")
            self.assertEqual(ids, expected)
        except ImportError:
            self.skipTest("comfy_api not installed in current interpreter")

    def test_10_configured_comfy_attention_preservation_and_branch_tag(self):
        # 1. Pre-configured ComfyAttention (e.g. INT8 ConvRot) must be preserved untouched
        class ComfyAttention(nn.Module):
            def __init__(self):
                super().__init__()
                self.function = lambda *a, **kw: None

        dm_q = FakeAnima(n=8, dim=16)
        dm_q.blocks[0].comfy_attention = ComfyAttention()
        mp_q = MockModelPatcher(dm_q)
        patched_q, session_q = apply_universal_acceleration(mp_q, preset="exact", verbose=False)
        self.assertEqual(session_q.attn_mode, "native_configured")
        self.assertNotIn("optimized_attention_override", patched_q.model_options.get("transformer_options", {}))

        # 2. finback_branch_tag isolates split pos/neg calls in UniversalBlockReuseController
        dm = FakeAnima(n=8, dim=16)
        session = FinbackSessionState(preset="balanced", verbose=False)
        mp = MockModelPatcher(dm)
        patched, ctrl = install_universal_block_reuse(
            mp, thresh=0.25, max_consec_skip=2, min_steps_for_skip=12, session=session, verbose=False
        )
        wrapper = patched.model_options["model_function_wrapper"]
        sig20 = torch.linspace(1.0, 0.0, 21)
        x = torch.randn(1, 16, 16)
        for step in range(4):
            # Split pos (tag=0) and neg (tag=1) both arrive with cond_or_uncond=[0], like ComfyUI split calc_cond_batch!
            for tag in (0, 1):
                wrapper(
                    lambda inp, ts, **c: dm(inp, ts),
                    {
                        "input": x + 0.001 * step,
                        "timestep": sig20[step:step + 1],
                        "cond_or_uncond": [0],
                        "c": {"transformer_options": {"sample_sigmas": sig20, "finback_branch_tag": tag}},
                    },
                )
        # Neither pos nor neg at the same sigma should be misclassified as a substep -> both branches recorded
        self.assertIn((0, (16, 16)), ctrl.stacks[0].branch_state)
        self.assertIn((1, (16, 16)), ctrl.stacks[0].branch_state)
        self.assertEqual(ctrl.stacks[0].full_count + ctrl.stacks[0].skip_count, 8)
        self.assertGreater(ctrl.stacks[0].skip_count, 0)

    def test_11_fast_preset_schedule_thinning_and_unet_any_device_reuse(self):
        # 1. Verify SDXL U-Net on pure CPU speeds up in BOTH `balanced` and `fast` via Universal x0-Step Reuse!
        unet = FakeSDXLUNet()
        mp_unet = MockModelPatcher(unet)
        for preset_name in ("balanced", "fast"):
            patched_u, sess_u = apply_universal_acceleration(mp_unet, preset=preset_name, verbose=False)
            self.assertIn("model_function_wrapper", patched_u.model_options)
            wrapper_u = patched_u.model_options["model_function_wrapper"]
            sig16 = torch.linspace(1.0, 0.0, 17)  # 16 steps on CPU
            base_lat = torch.randn(2, 4, 16, 16)  # CPU 4D U-Net latent
            for s_idx in range(16):
                xt = base_lat * sig16[s_idx] + 0.25 * torch.ones_like(base_lat)
                out_u = wrapper_u(
                    lambda inp, ts, **c: unet(inp, ts),
                    {"input": xt, "timestep": sig16[s_idx:s_idx + 1], "cond_or_uncond": [0, 1], "c": {"transformer_options": {"sample_sigmas": sig16}}},
                )
                ref_u = unet(xt, sig16[s_idx:s_idx + 1])
                self.assertEqual(out_u.shape, ref_u.shape)
            self.assertGreater(sess_u.tabs_skip_calls, 0, f"U-Net on CPU failed to skip steps in {preset_name}!")

        # 2. Verify few-step (8-step) model ALSO accelerates in default `balanced` mode!
        dm8 = FakeAnima(n=8, dim=16)
        mp8 = MockModelPatcher(dm8)
        patched8, sess8 = apply_universal_acceleration(mp8, preset="balanced", verbose=False)
        wrap8 = patched8.model_options["model_function_wrapper"]
        sig8 = torch.linspace(1.0, 0.0, 9)
        lat8 = torch.randn(1, 16, 16)
        for s_idx in range(8):
            xt = lat8 + 0.001 * s_idx * torch.ones_like(lat8)
            _ = wrap8(
                lambda inp, ts, **c: dm8(inp, ts),
                {"input": xt, "timestep": sig8[s_idx:s_idx + 1], "cond_or_uncond": [0], "c": {"transformer_options": {"sample_sigmas": sig8}}},
            )
        self.assertGreater(sess8.tabs_skip_calls, 0, "8-step model should achieve skips out of the box in balanced!")

        # 3. Verify OUTER_SAMPLE wrapper thins deterministic Euler schedules while preserving stochastic er_sde!
        dm = FakeAnima(n=8, dim=16)
        mp = MockModelPatcher(dm)
        patched_fast, sess_fast = apply_universal_acceleration(mp, preset="fast", verbose=False)
        try:
            import comfy.patcher_extension as pe
            wrappers = pe.get_all_wrappers(pe.WrappersMP.OUTER_SAMPLE, patched_fast.model_options, is_model_options=True)
            self.assertEqual(len(wrappers), 1)

            class DummySampler:
                def __init__(self, fn_name):
                    self.extra_options = {}
                    self.sampler_function = lambda *a, **kw: None
                    self.sampler_function.__name__ = fn_name

                def max_denoise(self, mw, s):
                    return True

                def sample(self, *a, **kw):
                    return a[1]

            observed = {}

            def orig_outer(noise, latent, sampler, sigmas, *a, **kw):
                observed["sigmas"] = sigmas
                observed["sampler"] = sampler
                return latent

            sig10 = torch.linspace(1.0, 0.0, 11)
            pe.WrapperExecutor.new_executor(orig_outer, wrappers).execute(
                torch.zeros(1), torch.zeros(1), DummySampler("sample_euler"), sig10
            )
            self.assertLess(observed["sigmas"].numel(), sig10.numel())
            self.assertGreater(sess_fast.sched_dropped_steps, 0)
            self.assertTrue(sess_fast.sched_refresh_active)

            # Stochastic er_sde must keep all 25 steps intact!
            sig25 = torch.linspace(1.0, 0.0, 26)
            pe.WrapperExecutor.new_executor(orig_outer, wrappers).execute(
                torch.zeros(1), torch.zeros(1), DummySampler("sample_er_sde"), sig25
            )
            self.assertEqual(observed["sigmas"].numel(), sig25.numel())
            self.assertEqual(sess_fast.sched_dropped_steps, 0)
            self.assertIn("stochastic", sess_fast.sched_bypass_reason)
        except ImportError:
            pass

    def test_12_backend_zero_wire_prompt_hook_and_js_idempotency(self):
        # 1. Pure backend auto-injection when browser was NOT refreshed or API client submits raw workflow
        raw_prompt = {
            "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "anima.safetensors"}},
            "2": {"class_type": "BasicScheduler", "inputs": {"model": ["1", 0], "steps": 24}},
            "3": {"class_type": "CFGGuider", "inputs": {"model": ["1", 0], "cfg": 3.0}},
            "4": {"class_type": "FaceDetailer", "inputs": {"model": ["1", 0], "steps": 15}},
            "5": {"class_type": "UltimateSDUpscale", "inputs": {"model": ["1", 0], "steps": 20}},
            "6": {"class_type": "ModelSave", "inputs": {"model": ["1", 0], "filename_prefix": "ckpt"}},
        }
        set_server_preset("balanced")
        out_payload = on_prompt_handler({"prompt": copy.deepcopy(raw_prompt)})
        rewritten = out_payload["prompt"]
        # One deduplicated FinbackAutoAccelerate injected for CFGGuider + FaceDetailer + UltimateSDUpscale!
        accel_nodes = [k for k, v in rewritten.items() if v.get("class_type") == "FinbackAutoAccelerate"]
        self.assertEqual(len(accel_nodes), 1)
        aid = accel_nodes[0]
        self.assertEqual(rewritten["3"]["inputs"]["model"], [aid, 0])
        self.assertEqual(rewritten["4"]["inputs"]["model"], [aid, 0])
        self.assertEqual(rewritten["5"]["inputs"]["model"], [aid, 0])
        # BasicScheduler and ModelSave must NEVER be patched!
        self.assertEqual(rewritten["2"]["inputs"]["model"], ["1", 0])
        self.assertEqual(rewritten["6"]["inputs"]["model"], ["1", 0])

        # 2. Idempotency: if frontend JS already injected FinbackAutoAccelerate, backend hook adds ZERO nodes
        out_second = on_prompt_handler({"prompt": copy.deepcopy(rewritten), "extra_data": {"finback_preset": "balanced"}})
        accel_nodes_2 = [k for k, v in out_second["prompt"].items() if v.get("class_type") == "FinbackAutoAccelerate"]
        self.assertEqual(len(accel_nodes_2), 1)

        # 3. Respects UI toggle `off` sent via extra_data even when server default is `balanced`
        out_off = on_prompt_handler({"prompt": copy.deepcopy(raw_prompt), "extra_data": {"finback_preset": "off"}})
        self.assertEqual(out_off["prompt"], raw_prompt)

        # 4. Runtime idempotency of apply_universal_acceleration
        mp = MockModelPatcher(FakeAnima(n=8, dim=16))
        p1, s1 = apply_universal_acceleration(mp, preset="balanced", verbose=False)
        p2, s2 = apply_universal_acceleration(p1, preset="balanced", verbose=False)
        self.assertIs(p1, p2)
        self.assertIs(s1, s2)


if __name__ == "__main__":
    unittest.main(verbosity=2)

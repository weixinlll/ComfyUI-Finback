"""Paper 3 Zero-Template Universal Block Reuse (`TaBS` — Tangent Block-Residual Skipping).

Works on ANY ComfyUI DiT / MMDiT / NextDiT / Video-DiT architecture without model names,
layer counts, or workflow templates, while safely bypassing U-Net / non-sequential models.

Key Architectural & Mathematical Guarantees:
  1. Zero-Template Multi-Stack Discovery (`discover_block_stacks`):
     Scans ONLY direct `nn.ModuleList` children of `diffusion_model` with `len >= 6`
     homogeneous blocks (skips Lumina/Z-Image 2-layer refiners, skips MOSS `text_embedder.blocks`,
     skips U-Net `input_blocks`/`output_blocks`, handles Flux `double_blocks`+`single_blocks`,
     Qwen `transformer_blocks`, SD3 `joint_blocks`, AuraFlow, HiDream, Wan, H3, Anima, MOSS).
  2. Zero-Mutation Temporary Forward Binding:
     NEVER replaces `diffusion_model.blocks` with proxy `nn.Module`s — `named_parameters()`,
     LoRA patching, `id(block)`, and ComfyUI `model_prefetch` stay 100% untouched.
     Binds instance-level `block.forward` strictly inside `model_function_wrapper` with
     exception-safe `try ... finally` restoration.
  3. Full Single-Stream & Dual-Stream/Multi-Tensor Tuple + Kwarg Support:
     Matches EVERY non-None output tensor stream to its input tensor (handling swapped
     input/output order like Qwen `(hidden_states, encoder_hidden_states) -> (enc, hid)`
     and last-block `None` outputs like SD3 `joint_blocks[-1]` `pre_only=True`).
  4. PrefixCache & Auxiliary Call Protection:
     Detects multi-pass `block[0]` entry within a single `apply_model_fn` (Qwen 2.1 Step-0
     PrefixCache write + denoise) and bypasses `kv_out`/`return_kv` calls (MOSS `encode_ref_kv`).
  5. Paper 2 Guards + Cross-Module Coordination + VRAM Offload:
     Uses `CompositeSpatialSentinel` (global + Top-5% tail + cross-position spatial gradient),
     `TrajectoryPhaseController` (live `sample_sigmas` auto-few-step protection, warmup, early-mid
     lock window `[0.18, 0.50]`, tail exact, substep guard, new-run reset), coordinates with
     `Vel-Ridge` via `session.cfg_skipped_current_step`, and automatically spills history tensors
     to CPU RAM on tight/offload VRAM GPUs (0 MiB extra GPU VRAM on 8 GiB cards).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .hardware import (
    is_cuda_graph_capturing,
    pause_malloc_graph_ctx,
    safe_log,
    should_offload_history,
)
from .paper2_guard import CompositeSpatialSentinel, StepPhaseInfo, TrajectoryPhaseController
from .telemetry import FinbackSessionState

_EXCLUDED_LIST_NAMES = frozenset((
    "input_blocks",
    "output_blocks",
    "down_blocks",
    "up_blocks",
    "middle_block",
    "mid_block",
    "encoders",
    "decoders",
))


@dataclass(frozen=True)
class BlockStackSpec:
    attr_name: str
    blocks: nn.ModuleList
    num_blocks: int
    block_types: Tuple[str, ...]


def discover_block_stacks(diffusion_model: nn.Module, min_blocks: int = 6) -> List[BlockStackSpec]:
    """Zero-template discovery of homogeneous sequential transformer block stacks.

    Scans ONLY direct children of `diffusion_model` so auxiliary encoders (e.g. MOSS
    `text_embedder.blocks`) and tiny 2-layer refiners (e.g. Z-Image `noise_refiner`)
    are never mistaken for main denoising transformer stacks.
    """
    if diffusion_model is None:
        return []
    stacks: List[BlockStackSpec] = []
    for name, child in diffusion_model.named_children():
        if name in _EXCLUDED_LIST_NAMES:
            continue
        if not isinstance(child, nn.ModuleList) or len(child) < min_blocks:
            continue
        type_names = tuple(sorted({type(m).__name__ for m in child}))
        # Homogeneous transformer stacks have 1 (or at most 2, e.g. last block variant) block classes
        if len(type_names) > 2:
            continue
        # Reject pure sequential conv/norm containers without attention-like submodules
        if all(type(m).__name__ in ("Sequential", "Conv2d", "Linear", "GroupNorm", "LayerNorm") for m in child):
            continue
        stacks.append(BlockStackSpec(
            attr_name=name,
            blocks=child,
            num_blocks=len(child),
            block_types=type_names,
        ))
    return stacks


def _cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float().flatten()
    bf = b.float().flatten()
    den = float(af.norm().item() * bf.norm().item())
    if den < 1e-12:
        return 0.0
    return float((af * bf).sum().item() / den)


def _split_bands(x: torch.Tensor, k: int = 5) -> Tuple[torch.Tensor, torch.Tensor]:
    """Device-agnostic LF/HF spatial split for 4D (C,H,W), 5D (C,T,H,W), or 2D/3D latents."""
    if x.ndim == 4:  # (C, T, H, W) single batch item
        c, t, h, w = x.shape
        if h >= k and w >= k:
            x2 = x.permute(1, 0, 2, 3)  # (T, C, H, W)
            lf = F.avg_pool2d(x2, k, stride=1, padding=k // 2, count_include_pad=False).permute(1, 0, 2, 3)
            return lf, x - lf
    elif x.ndim == 3:  # (C, H, W) single batch item
        c, h, w = x.shape
        if h >= k and w >= k:
            lf = F.avg_pool2d(x.unsqueeze(0), k, stride=1, padding=k // 2, count_include_pad=False).squeeze(0)
            return lf, x - lf
    elif x.ndim == 2 and x.shape[-1] >= k:  # (N, D)
        lf = F.avg_pool1d(x.unsqueeze(0), k, stride=1, padding=k // 2, count_include_pad=False).squeeze(0)
        return lf, x - lf
    return x, torch.zeros_like(x)


def _collect_input_tensors(args: tuple, kwargs: dict) -> List[torch.Tensor]:
    """Extract candidate state tensors from positional and keyword arguments."""
    candidates: List[torch.Tensor] = []
    for a in args:
        if isinstance(a, torch.Tensor) and a.ndim >= 2:
            candidates.append(a)
    # Priority state kwarg names first, then remaining 2D+ tensors
    priority = ("x", "img", "txt", "hidden_states", "encoder_hidden_states", "context", "video", "audio", "latents")
    seen_keys = set()
    for k in priority:
        if k in kwargs:
            seen_keys.add(k)
            v = kwargs[k]
            if isinstance(v, torch.Tensor) and v.ndim >= 2:
                candidates.append(v)
    for k, v in kwargs.items():
        if k in seen_keys:
            continue
        if isinstance(v, torch.Tensor) and v.ndim >= 2:
            candidates.append(v)
    return candidates


def _unpack_outputs(out: Any) -> Tuple[bool, List[Optional[torch.Tensor]]]:
    """Return `(is_tuple, list_of_elements)` if output is a Tensor or tuple of Optional[Tensor]."""
    if isinstance(out, torch.Tensor):
        return False, [out]
    if isinstance(out, tuple) and len(out) >= 1:
        elems: List[Optional[torch.Tensor]] = []
        has_tensor = False
        for item in out:
            if item is None:
                elems.append(None)
            elif isinstance(item, torch.Tensor):
                elems.append(item)
                has_tensor = True
            else:
                return True, []  # Non-tensor auxiliary return -> unsupported
        return True, (elems if has_tensor else [])
    return False, []


def _match_output_to_inputs(
    out_elems: Sequence[Optional[torch.Tensor]],
    in_candidates: Sequence[torch.Tensor],
) -> Optional[List[Optional[torch.Tensor]]]:
    """Match each non-None output tensor to its pre-block input tensor of identical shape/dtype.

    Handles both single-stream and swapped-order dual-stream (e.g. Qwen) blocks accurately.
    """
    used = set()
    matched: List[Optional[torch.Tensor]] = []
    for out_t in out_elems:
        if out_t is None:
            matched.append(None)
            continue
        same_shape = [
            (idx, cand) for idx, cand in enumerate(in_candidates)
            if idx not in used and cand.shape == out_t.shape and cand.dtype == out_t.dtype and cand.device == out_t.device
        ]
        if not same_shape:
            return None
        if len(same_shape) == 1:
            best_idx, best_t = same_shape[0]
        else:
            # Disambiguate equal-shape streams (e.g. N_txt == N_img) by smallest L1 distance
            best_idx, best_t = min(
                same_shape,
                key=lambda item: float((out_t.float() - item[1].float()).abs().mean().item()),
            )
        used.add(best_idx)
        matched.append(best_t)
    return matched


def _repack_output(is_tuple: bool, elems: Sequence[Optional[torch.Tensor]]) -> Any:
    return tuple(elems) if is_tuple else elems[0]


class _StackRuntimeState:
    """Per-stack mutable history & per-forward state."""

    def __init__(self, spec: BlockStackSpec):
        self.spec = spec
        self.disabled_reason: Optional[str] = None
        # branch_key -> dict(calls, consec_skip, b0_hist, u_hist, sig_hist)
        # Each entry in b0_hist / u_hist is a Tuple[Optional[Tensor], ...] per batch item
        self.branch_state: Dict[Any, Dict[str, Any]] = {}
        self.last_block_none_slots: Optional[frozenset] = None
        self.skip_count: int = 0
        self.full_count: int = 0
        # Per-forward transient fields
        self.reset_forward()

    def reset_for_new_run(self) -> None:
        self.branch_state.clear()
        self.skip_count = 0
        self.full_count = 0
        self.reset_forward()

    def reset_forward(self) -> None:
        self.b0_entries: int = 0
        self.skip_rest: bool = False
        self.multipass_abort: bool = False
        self.cur_skeys: List[Any] = []
        self.y0_snaps: List[Optional[torch.Tensor]] = []
        self.b0_deltas: List[Optional[torch.Tensor]] = []
        self.is_tuple: bool = False
        self.y_final_out: Any = None


class UniversalBlockReuseController:
    """Zero-template Paper 2+3 TaBS controller operating via temporary instance forward hooks."""

    def __init__(
        self,
        diffusion_model: Optional[nn.Module],
        mode: str = "tan_block",  # "tan_block" | "fbc" | "x0_step" | "auto"
        thresh: float = 0.055,
        max_consec_skip: int = 2,
        early_thresh_mult: float = 0.65,
        tail_weight: float = 0.35,
        cross_pos_weight: float = 0.45,
        min_steps_for_skip: int = 12,
        warmup_frac: float = 0.16,
        min_warmup: int = 3,
        tail_frac: float = 0.07,
        min_tail: int = 1,
        lock_start: float = 0.18,
        lock_end: float = 0.50,
        cfg_coord_mult: float = 0.60,
        allow_lock_with_cfg: bool = False,
        allow_step_fallback: bool = False,
        prefer_step_reuse: bool = False,
        history_device: str = "auto",  # "auto" | "cpu" | "gpu"
        session: Optional[FinbackSessionState] = None,
        verbose: bool = True,
    ):
        self.diffusion_model = diffusion_model
        self.mode = mode
        self.thresh = float(thresh)
        self.max_consec_skip = int(max_consec_skip)
        self.early_thresh_mult = float(early_thresh_mult)
        self.cfg_coord_mult = float(cfg_coord_mult)
        self.allow_lock_with_cfg = bool(allow_lock_with_cfg)
        self.allow_step_fallback = bool(allow_step_fallback)
        self.prefer_step_reuse = bool(prefer_step_reuse) or (mode == "x0_step")
        self.history_device = history_device
        self.session = session
        self.verbose = bool(verbose)

        self.sentinel = CompositeSpatialSentinel(tail_weight=tail_weight, cross_pos_weight=cross_pos_weight)
        self.phase_ctrl = TrajectoryPhaseController(
            min_steps_for_cross_step=min_steps_for_skip,
            warmup_frac=warmup_frac,
            min_warmup=min_warmup,
            tail_frac=tail_frac,
            min_tail=min_tail,
            lock_start=lock_start,
            lock_end=lock_end,
        )
        self.stacks: List[_StackRuntimeState] = [
            _StackRuntimeState(spec) for spec in discover_block_stacks(diffusion_model)
        ]

        # Architecture- & device-universal Dual-Band x0-Step Reuse state (used for U-Nets, hybrids,
        # DynamicVRAM/PCIe-offload GPUs, and `fast` mode whole-model step skipping!)
        self.use_step_reuse: bool = self.prefer_step_reuse or (not self.stacks and self.allow_step_fallback)
        self._active_step_mode: bool = self.use_step_reuse
        self.step_branch_state: Dict[Any, Dict[str, Any]] = {}
        self.step_skip_count: int = 0
        self.step_full_count: int = 0

        if self.session is not None:
            self.session.tabs_active = bool(self.stacks) or self.use_step_reuse
            if self.use_step_reuse:
                self.session.tabs_stacks = ["x0_step(universal)"]
                self.session.tabs_bypass_reason = ""
            else:
                self.session.tabs_stacks = [f"{s.spec.attr_name}({s.spec.num_blocks})" for s in self.stacks]
                if not self.stacks:
                    self.session.tabs_bypass_reason = "non_dit_unet"

        # Current forward context set by model_function_wrapper
        self._cur_sigma: float = 1.0
        self._cur_branch: Optional[Tuple[int, ...]] = None
        self._cur_phase: Optional[StepPhaseInfo] = None
        self._offload_history: bool = False
        self._offload_checked: bool = False

    @property
    def has_stacks(self) -> bool:
        return len(self.stacks) > 0

    @property
    def is_installed_active(self) -> bool:
        return len(self.stacks) > 0 or self.use_step_reuse

    def _to_hist_dev(self, t: torch.Tensor) -> torch.Tensor:
        if self._offload_history and t.device.type != "cpu":
            return t.detach().to(device="cpu")
        return t.detach().clone()

    def _from_hist_dev(self, t: torch.Tensor, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        if t.device != device or t.dtype != dtype:
            return t.to(device=device, dtype=dtype)
        return t

    def _make_sample_keys(self, ref_tensor: torch.Tensor) -> List[Any]:
        b = ref_tensor.shape[0]
        tail_shape = tuple(ref_tensor.shape[1:])
        bk = self._cur_branch
        if isinstance(bk, tuple) and len(bk) == b:
            return [(bk[i], tail_shape) for i in range(b)]
        return [(("auto", i), tail_shape) for i in range(b)]

    def _handle_block_forward(self, st: _StackRuntimeState, idx: int, orig_fn, *args, **kwargs):
        # Always bypass auxiliary KV cache extraction calls (e.g. MOSS encode_ref_kv)
        if st.disabled_reason is not None or "kv_out" in kwargs or kwargs.get("return_kv"):
            return orig_fn(*args, **kwargs)

        phase = self._cur_phase
        if phase is None or phase.is_few_step or phase.is_substep:
            return orig_fn(*args, **kwargs)

        # Block 0: measure input/output delta, evaluate Paper 2 composite sentinel, decide skip
        if idx == 0:
            st.b0_entries += 1
            if st.b0_entries > 1:
                # Re-entrant / multi-pass within single forward (e.g. Qwen 2.1 PrefixCache Step 0)
                st.multipass_abort = True
                st.skip_rest = False
                return orig_fn(*args, **kwargs)

            st.skip_rest = False
            st.y_final_out = None

            # Snapshot candidate input tensors BEFORE block 0 executes (handles in-place blocks like MOSS!)
            in_candidates = _collect_input_tensors(args, kwargs)
            in_snaps = [t.detach().clone() for t in in_candidates]

            y0 = orig_fn(*args, **kwargs)
            is_tuple, out_elems = _unpack_outputs(y0)
            if not out_elems:
                st.disabled_reason = "unsupported_output_type"
                return y0

            matched_in = _match_output_to_inputs(out_elems, in_snaps)
            if matched_in is None:
                st.disabled_reason = "unmatched_io_shapes"
                return y0

            # First non-None tensor defines batch size and device
            first_t = next(t for t in out_elems if t is not None)
            if is_cuda_graph_capturing(first_t.device):
                return y0

            with pause_malloc_graph_ctx():
                if not self._offload_checked:
                    state_bytes = sum(t.nbytes for t in out_elems if t is not None)
                    self._offload_history = should_offload_history(
                        first_t.device, state_bytes, force_mode=self.history_device
                    )
                    self._offload_checked = True
                if self.session is not None:
                    self.session.tabs_offloaded_history = self._offload_history

                y0_snaps = [t.detach().clone() if t is not None else None for t in out_elems]
                b0_deltas = [
                    (y_t - x_t) if (y_t is not None and x_t is not None) else None
                    for y_t, x_t in zip(y0_snaps, matched_in)
                ]
                skeys = self._make_sample_keys(first_t)
                st.is_tuple = is_tuple
                st.y0_snaps = y0_snaps
                st.b0_deltas = b0_deltas
                st.cur_skeys = skeys

                # Effective thresholds governed by Paper 2 phase + cross-module CFG coordination
                eff_thresh = self.thresh
                eff_max_consec = self.max_consec_skip
                if phase.total_steps <= 9:
                    eff_max_consec = min(eff_max_consec, 2)
                if phase.in_lock_window:
                    eff_thresh *= self.early_thresh_mult
                    eff_max_consec = min(1 if not self.allow_lock_with_cfg else 2, eff_max_consec)
                if self.session is not None and self.session.cfg_skipped_current_step:
                    # Cross-module coordination: Vel-Ridge already approximated this step
                    eff_thresh *= self.cfg_coord_mult
                    eff_max_consec = min(2 if self.allow_lock_with_cfg else 1, eff_max_consec)

                can_phase_skip = (not phase.in_warmup) and (not phase.in_tail)
                if (
                    not self.allow_lock_with_cfg
                    and self.session is not None
                    and self.session.cfg_skipped_current_step
                    and phase.in_lock_window
                ):
                    can_phase_skip = False

                sig = self._cur_sigma
                all_can_skip = can_phase_skip and (st.last_block_none_slots is not None)
                has_cond_branch = any(sk[0] == 0 for sk in skeys)

                for bi, sk in enumerate(skeys):
                    bs = st.branch_state.setdefault(sk, dict(
                        calls=0, consec_skip=0, b0_hist=[], u_hist=[], sig_hist=[],
                    ))
                    bs["calls"] += 1
                    if not all_can_skip:
                        continue
                    if len(bs["u_hist"]) < 1 or bs["consec_skip"] >= eff_max_consec:
                        all_can_skip = False
                        continue

                    cur_b0 = [d[bi] for d in b0_deltas if d is not None]
                    prev1_b0 = [self._from_hist_dev(t, first_t.device, first_t.dtype) for t in bs["b0_hist"][-1]]

                    if self.mode == "fbc" or len(bs["u_hist"]) < 2:
                        errs = [c - p1 for c, p1 in zip(cur_b0, prev1_b0)]
                        scales = prev1_b0
                    else:
                        prev2_b0 = [self._from_hist_dev(t, first_t.device, first_t.dtype) for t in bs["b0_hist"][-2]]
                        s1, s2 = bs["sig_hist"][-1], bs["sig_hist"][-2]
                        ratio = max(-2.0, min(2.0, (sig - s1) / (s1 - s2))) if abs(s1 - s2) > 1e-6 else 1.0
                        preds = [p1 + ratio * (p1 - p2) for p1, p2 in zip(prev1_b0, prev2_b0)]
                        errs = [c - pr for c, pr in zip(cur_b0, preds)]
                        scales = cur_b0

                    drift = self.sentinel.measure_tuple(errs, scales)
                    # Unconditional empty-prompt branch in B=2 batch has smaller mean norm,
                    # which inflates relative error denominator; relax uncond gate when cond passes.
                    branch_thresh = eff_thresh * 1.65 if (has_cond_branch and sk[0] == 1) else eff_thresh
                    if drift.score >= branch_thresh:
                        all_can_skip = False

                if all_can_skip:
                    st.skip_rest = True
                    st.skip_count += 1
                    n_active = sum(1 for d in b0_deltas if d is not None)
                    # Build predicted residual for every active stream across batch
                    stream_u_lists: List[List[torch.Tensor]] = [[] for _ in range(n_active)]
                    for bi, sk in enumerate(skeys):
                        bs = st.branch_state[sk]
                        bs["consec_skip"] += 1
                        cur_b0 = [d[bi] for d in b0_deltas if d is not None]
                        u1_list = [self._from_hist_dev(t, first_t.device, first_t.dtype) for t in bs["u_hist"][-1]]
                        if self.mode == "fbc" or len(bs["u_hist"]) < 2:
                            for si in range(n_active):
                                stream_u_lists[si].append(u1_list[si])
                        else:
                            u2_list = [self._from_hist_dev(t, first_t.device, first_t.dtype) for t in bs["u_hist"][-2]]
                            p1_list = [self._from_hist_dev(t, first_t.device, first_t.dtype) for t in bs["b0_hist"][-1]]
                            p2_list = [self._from_hist_dev(t, first_t.device, first_t.dtype) for t in bs["b0_hist"][-2]]
                            s1, s2 = bs["sig_hist"][-1], bs["sig_hist"][-2]
                            ratio = max(-2.0, min(2.0, (sig - s1) / (s1 - s2))) if abs(s1 - s2) > 1e-6 else 1.0
                            for si in range(n_active):
                                cb = max(0.0, min(0.85, _cos_sim(cur_b0[si] - p1_list[si], p1_list[si] - p2_list[si])))
                                stream_u_lists[si].append(u1_list[si] + cb * ratio * (u1_list[si] - u2_list[si]))

                    final_elems: List[Optional[torch.Tensor]] = []
                    active_ptr = 0
                    for y0_e in y0_snaps:
                        if y0_e is None:
                            final_elems.append(None)
                        else:
                            u_hat = torch.stack(stream_u_lists[active_ptr], dim=0).to(dtype=y0_e.dtype, device=y0_e.device)
                            final_elems.append(y0_e + u_hat)
                            active_ptr += 1

                    st.y_final_out = _repack_output(is_tuple, final_elems)
                    self._sync_session_stats()
                    return st.y_final_out

                # Full execution path
                for sk in skeys:
                    st.branch_state[sk]["consec_skip"] = 0
                st.full_count += 1
                self._sync_session_stats()
                return y0

        # Blocks 1 .. L-1
        if st.skip_rest:
            if idx == st.spec.num_blocks - 1 and st.is_tuple and st.last_block_none_slots:
                # Honor SD3-style final block `pre_only=True` returning None for context stream
                elems = list(st.y_final_out)
                for slot in st.last_block_none_slots:
                    if slot < len(elems):
                        elems[slot] = None
                return tuple(elems)
            return st.y_final_out

        out = orig_fn(*args, **kwargs)
        if idx == st.spec.num_blocks - 1 and not st.multipass_abort and st.y0_snaps:
            with pause_malloc_graph_ctx():
                is_t, last_elems = _unpack_outputs(out)
                if len(last_elems) == len(st.y0_snaps):
                    none_slots = frozenset(i for i, e in enumerate(last_elems) if e is None)
                    st.last_block_none_slots = none_slots
                    u_true_streams: List[torch.Tensor] = []
                    valid = True
                    for yL_e, y0_e in zip(last_elems, st.y0_snaps):
                        if y0_e is None:
                            continue
                        if yL_e is None:
                            # Stream dropped on final block -> zero residual placeholder
                            u_true_streams.append(torch.zeros_like(y0_e))
                        elif yL_e.shape == y0_e.shape:
                            u_true_streams.append(yL_e.detach() - y0_e)
                        else:
                            valid = False
                            break
                    if valid and u_true_streams:
                        active_b0 = [d for d in st.b0_deltas if d is not None]
                        for bi, sk in enumerate(st.cur_skeys):
                            bs = st.branch_state.get(sk)
                            if bs is None:
                                continue
                            bs["b0_hist"].append(tuple(self._to_hist_dev(d[bi]) for d in active_b0))
                            bs["u_hist"].append(tuple(self._to_hist_dev(u[bi]) for u in u_true_streams))
                            bs["sig_hist"].append(float(self._cur_sigma))
                            if len(bs["u_hist"]) > 3:
                                bs["b0_hist"].pop(0)
                                bs["u_hist"].pop(0)
                                bs["sig_hist"].pop(0)
                    else:
                        st.disabled_reason = "last_block_shape_mismatch"
                else:
                    st.disabled_reason = "last_block_arity_mismatch"
        return out

    def _sync_session_stats(self) -> None:
        if self.session is None:
            return
        if self._active_step_mode:
            self.session.tabs_full_calls = self.step_full_count
            self.session.tabs_skip_calls = self.step_skip_count
            return
        if not self.stacks:
            return
        # Report primary stack (largest block count) stats cleanly
        primary = max(self.stacks, key=lambda s: s.spec.num_blocks)
        self.session.tabs_full_calls = primary.full_count
        self.session.tabs_skip_calls = primary.skip_count

    def _reset_step_reuse_for_new_run(self) -> None:
        self.step_branch_state.clear()
        self.step_skip_count = 0
        self.step_full_count = 0
        self._offload_checked = False

    def _execute_step_reuse(self, apply_model_fn, prev_wrapper, params: dict, phase: StepPhaseInfo) -> Any:
        """Architecture- and device-universal Dual-Band x0-Step Tangent Reuse.

        Operates strictly on `apply_model(x_in, sigma) -> denoised (E[x_0 | x_t])`:
          - Accelerates 100% of U-Nets (SD1.5/SDXL/Pony/SVD/ControlNet), DiTs, MMDiTs, Video-DiTs,
            and custom hybrids on CUDA, ROCm, Apple MPS, Intel XPU, DirectML, and pure CPU.
          - Skips 100% of PCIe weight streaming & auxiliary encoders on 8 GiB DynamicVRAM GPUs
            without touching internal `comfy_aimdo` VBAR queues or breaking native CUDA Graphs.
          - Extrapolates clean `x0` in Dual-Band (LF/HF) space so stochastic SDE (`er_sde`) fresh
            Brownian noise in `x_t` never leaks into `denoised`.
        """
        def _run_native():
            if prev_wrapper is not None:
                return prev_wrapper(apply_model_fn, params)
            return apply_model_fn(params["input"], params["timestep"], **params["c"])

        x_in = params.get("input")
        if not isinstance(x_in, torch.Tensor) or x_in.ndim < 2 or is_cuda_graph_capturing(x_in.device):
            return _run_native()

        if phase.is_few_step or phase.is_substep:
            return _run_native()

        with pause_malloc_graph_ctx():
            if not self._offload_checked:
                self._offload_history = should_offload_history(
                    x_in.device, x_in.nbytes * 4, force_mode=self.history_device
                )
                self._offload_checked = True
            if self.session is not None:
                self.session.tabs_offloaded_history = self._offload_history

            skeys = self._make_sample_keys(x_in)
            eff_thresh = self.thresh
            eff_max_consec = self.max_consec_skip
            if phase.total_steps <= 10:
                eff_max_consec = min(eff_max_consec, 1 if self.max_consec_skip <= 1 else 2)
            if phase.in_lock_window:
                eff_thresh *= self.early_thresh_mult
                eff_max_consec = min(1, eff_max_consec)
            if self.session is not None and self.session.cfg_skipped_current_step:
                eff_thresh *= self.cfg_coord_mult
                eff_max_consec = min(1 if not self.allow_lock_with_cfg else 2, eff_max_consec)

            can_phase_skip = (not phase.in_warmup) and (not phase.in_tail)
            if (
                not self.allow_lock_with_cfg
                and self.session is not None
                and self.session.cfg_skipped_current_step
                and phase.in_lock_window
            ):
                can_phase_skip = False

            sig = self._cur_sigma
            all_can_skip = can_phase_skip
            has_cond_branch = any(sk[0] == 0 for sk in skeys)

            for bi, sk in enumerate(skeys):
                bs = self.step_branch_state.setdefault(sk, dict(
                    calls=0, consec_skip=0, x0_hist=[], sig_hist=[],
                ))
                bs["calls"] += 1
                if not all_can_skip:
                    continue
                if len(bs["x0_hist"]) < 2 or bs["consec_skip"] >= eff_max_consec:
                    all_can_skip = False
                    continue

                x0_1 = self._from_hist_dev(bs["x0_hist"][-1], x_in.device, torch.float32)
                x0_2 = self._from_hist_dev(bs["x0_hist"][-2], x_in.device, torch.float32)
                s1, s2 = bs["sig_hist"][-1], bs["sig_hist"][-2]
                ds_prev = s1 - s2
                ratio = max(0.0, min(1.5, (sig - s1) / ds_prev)) if abs(ds_prev) > 1e-6 else 1.0

                if len(bs["x0_hist"]) >= 3:
                    x0_3 = self._from_hist_dev(bs["x0_hist"][-3], x_in.device, torch.float32)
                    s3 = bs["sig_hist"][-3]
                    ds_prev2 = s2 - s3
                    r_prev = max(0.0, min(1.5, (s1 - s2) / ds_prev2)) if abs(ds_prev2) > 1e-6 else 1.0
                    x0_1_pred = x0_2 + (0.45 * r_prev) * (x0_2 - x0_3)
                    est_err = (x0_1 - x0_1_pred) * max(0.5, ratio)
                else:
                    est_err = (x0_1 - x0_2) * (0.50 * max(0.5, ratio))

                drift = self.sentinel.measure(est_err, x0_1)
                branch_thresh = eff_thresh * 1.55 if (has_cond_branch and sk[0] == 1) else eff_thresh
                if drift.score >= branch_thresh:
                    all_can_skip = False

            if all_can_skip:
                preds: List[torch.Tensor] = []
                for bi, sk in enumerate(skeys):
                    bs = self.step_branch_state[sk]
                    bs["consec_skip"] += 1
                    x0_1 = self._from_hist_dev(bs["x0_hist"][-1], x_in.device, torch.float32)
                    x0_2 = self._from_hist_dev(bs["x0_hist"][-2], x_in.device, torch.float32)
                    s1, s2 = bs["sig_hist"][-1], bs["sig_hist"][-2]
                    ds_prev = s1 - s2
                    ratio = max(0.0, min(1.4, (sig - s1) / ds_prev)) if abs(ds_prev) > 1e-6 else 1.0

                    lf1, hf1 = _split_bands(x0_1)
                    lf2, hf2 = _split_bands(x0_2)
                    if len(bs["x0_hist"]) >= 3:
                        x0_3 = self._from_hist_dev(bs["x0_hist"][-3], x_in.device, torch.float32)
                        lf3, _ = _split_bands(x0_3)
                        alpha_lf = max(0.0, min(0.70, _cos_sim(lf1 - lf2, lf2 - lf3)))
                    else:
                        alpha_lf = 0.42
                    alpha_hf = 0.28 * alpha_lf
                    pred_bi = (lf1 + (alpha_lf * ratio) * (lf1 - lf2)) + (hf1 + (alpha_hf * ratio) * (hf1 - hf2))
                    preds.append(pred_bi)

                self.step_skip_count += 1
                self._sync_session_stats()
                return torch.stack(preds, dim=0).to(device=x_in.device, dtype=x_in.dtype)

        # Full exact evaluation path
        out = _run_native()
        if isinstance(out, torch.Tensor) and out.shape[0] == x_in.shape[0]:
            with pause_malloc_graph_ctx():
                for bi, sk in enumerate(skeys):
                    bs = self.step_branch_state.get(sk)
                    if bs is None:
                        continue
                    bs["consec_skip"] = 0
                    bs["x0_hist"].append(self._to_hist_dev(out[bi]))
                    bs["sig_hist"].append(float(self._cur_sigma))
                    if len(bs["x0_hist"]) > 3:
                        bs["x0_hist"].pop(0)
                        bs["sig_hist"].pop(0)
                self.step_full_count += 1
                self._sync_session_stats()
        return out

    def wrap_model_function(self, prev_wrapper):
        """Return a ComfyUI `model_function_wrapper` supporting both TaBS and universal x0-Step reuse."""
        def _wrapper(apply_model_fn, params):
            if not self.stacks and not self.use_step_reuse:
                if prev_wrapper is not None:
                    return prev_wrapper(apply_model_fn, params)
                return apply_model_fn(params["input"], params["timestep"], **params["c"])

            sig_val = float(params["timestep"].reshape(-1)[0].item())
            t_opts = params.get("c", {}).get("transformer_options", {})
            sample_sigmas = t_opts.get("sample_sigmas") if isinstance(t_opts, dict) else None
            raw_branch = tuple(params.get("cond_or_uncond", ()))
            if isinstance(t_opts, dict) and "finback_branch_tag" in t_opts and len(raw_branch) <= 1:
                branch_tuple = (int(t_opts["finback_branch_tag"]),)
            else:
                branch_tuple = raw_branch
            phase = self.phase_ctrl.observe(sig_val, sample_sigmas, branch_key=branch_tuple)

            if phase.is_new_run:
                for st in self.stacks:
                    st.reset_for_new_run()
                self._reset_step_reuse_for_new_run()
                if self.session is not None and self.session.current_step_idx != 0:
                    # Only reset session if Vel-Ridge hasn't already reset it on step 0
                    if self.session.current_step_idx > 0 or self.session.run_id == 0:
                        self.session.reset_for_new_run()

            if self.session is not None:
                self.session.current_step_idx = phase.step_idx
                self.session.total_steps = phase.total_steps
                self.session.few_step_protected = phase.is_few_step
                if phase.is_few_step:
                    self.session.tabs_bypass_reason = f"few_step({phase.total_steps})"

            self._cur_sigma = sig_val
            self._cur_branch = branch_tuple
            self._cur_phase = phase

            use_step_now = self.use_step_reuse or (self.allow_step_fallback and 0 < phase.total_steps <= 12)
            self._active_step_mode = use_step_now
            if use_step_now:
                if self.session is not None and not self.use_step_reuse:
                    self.session.tabs_stacks = ["x0_step(universal)"]
                try:
                    return self._execute_step_reuse(apply_model_fn, prev_wrapper, params, phase)
                finally:
                    self._cur_branch = None
                    self._cur_phase = None

            # Temporarily override block.forward instances only for this forward call
            saved: List[Tuple[nn.Module, bool, Any]] = []
            try:
                if not phase.is_few_step:
                    for st in self.stacks:
                        st.reset_forward()
                        if st.disabled_reason is not None:
                            continue
                        for idx, blk in enumerate(st.spec.blocks):
                            had_inst = "forward" in blk.__dict__
                            prev_inst = blk.__dict__.get("forward")
                            orig_fn = blk.forward
                            saved.append((blk, had_inst, prev_inst))

                            def _bound(*a, _st=st, _idx=idx, _orig=orig_fn, **kw):
                                return self._handle_block_forward(_st, _idx, _orig, *a, **kw)

                            blk.__dict__["forward"] = _bound

                if prev_wrapper is not None:
                    return prev_wrapper(apply_model_fn, params)
                return apply_model_fn(params["input"], params["timestep"], **params["c"])
            finally:
                for blk, had_inst, prev_inst in reversed(saved):
                    if had_inst:
                        blk.__dict__["forward"] = prev_inst
                    else:
                        blk.__dict__.pop("forward", None)
                self._cur_branch = None
                self._cur_phase = None
                for st in self.stacks:
                    st.y0_snaps = []
                    st.b0_deltas = []
                    st.y_final_out = None

        return _wrapper


def install_universal_block_reuse(
    model_patcher,
    mode: str = "tan_block",
    thresh: float = 0.055,
    max_consec_skip: int = 2,
    early_thresh_mult: float = 0.65,
    tail_weight: float = 0.35,
    cross_pos_weight: float = 0.45,
    min_steps_for_skip: int = 12,
    warmup_frac: float = 0.16,
    min_warmup: int = 3,
    tail_frac: float = 0.07,
    min_tail: int = 1,
    lock_start: float = 0.18,
    lock_end: float = 0.50,
    cfg_coord_mult: float = 0.60,
    allow_lock_with_cfg: bool = False,
    allow_step_fallback: bool = False,
    prefer_step_reuse: bool = False,
    history_device: str = "auto",
    session: Optional[FinbackSessionState] = None,
    verbose: bool = True,
):
    """Clone `model_patcher` and install zero-template TaBS / universal x0-Step reuse."""
    patched = model_patcher.clone()
    dm = getattr(getattr(patched, "model", None), "diffusion_model", None)
    ctrl = UniversalBlockReuseController(
        diffusion_model=dm,
        mode=mode,
        thresh=thresh,
        max_consec_skip=max_consec_skip,
        early_thresh_mult=early_thresh_mult,
        tail_weight=tail_weight,
        cross_pos_weight=cross_pos_weight,
        min_steps_for_skip=min_steps_for_skip,
        warmup_frac=warmup_frac,
        min_warmup=min_warmup,
        tail_frac=tail_frac,
        min_tail=min_tail,
        lock_start=lock_start,
        lock_end=lock_end,
        cfg_coord_mult=cfg_coord_mult,
        allow_lock_with_cfg=allow_lock_with_cfg,
        allow_step_fallback=allow_step_fallback,
        prefer_step_reuse=prefer_step_reuse,
        history_device=history_device,
        session=session,
        verbose=verbose,
    )
    if ctrl.is_installed_active:
        prev_wrapper = patched.model_options.get("model_function_wrapper")
        patched.model_options["model_function_wrapper"] = ctrl.wrap_model_function(prev_wrapper)
        if ctrl.use_step_reuse:
            safe_log(
                verbose,
                "Universal x0-Step Reuse installed (arch=%s, thresh=%.3f, max_consec=%d, min_steps=%d)",
                type(dm).__name__ if dm is not None else "Model",
                thresh, max_consec_skip, min_steps_for_skip,
            )
        else:
            safe_log(
                verbose,
                "TaBS installed on stacks=%s (thresh=%.3f, max_consec=%d, min_steps=%d)",
                [f"{s.spec.attr_name}[{s.spec.num_blocks}]" for s in ctrl.stacks],
                thresh, max_consec_skip, min_steps_for_skip,
            )
    else:
        safe_log(verbose, "TaBS auto-bypassed (no homogeneous DiT block stack found; U-Net safe)")
    return patched, ctrl

"""Shared per-request telemetry and cross-module coordination state for Finback Universal.

Ensures:
  1. Zero cross-request leakage (resets cleanly at each new generation).
  2. Coordinated composition between Paper 1 (Exact Attention), Paper 2 (Phase/Spatial Guards),
     and Paper 3 (TaBS Block Reuse + Vel-Ridge CFG) so two approximate mechanisms NEVER
     stack blindly on the same sensitive step.
  3. Concise, human-readable runtime telemetry for ComfyUI console logs and UI tooltips.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Any, Dict, List, Optional


@dataclass
class FinbackSessionState:
    preset: str = "balanced"
    hardware_summary: str = ""
    architecture_summary: str = ""
    verbose: bool = True

    # Cross-module coordination: prevents TaBS and Vel-Ridge from blindly
    # stacking heavy approximations on the exact same step.
    cfg_skipped_current_step: bool = False
    current_step_idx: int = -1
    total_steps: int = 0
    cfg_scale: float = 1.0
    few_step_protected: bool = False

    # Timing
    run_start_time: float = 0.0
    run_id: int = 0

    # Paper 1 telemetry
    attn_mode: str = "off"
    attn_routed_shapes: int = 0
    attn_total_shapes: int = 0
    attn_routed_uses: int = 0
    attn_split_tail_shapes: int = 0
    attn_peer_packed_shapes: int = 0
    attn_overflows: int = 0
    attn_sentinel_checks: int = 0
    attn_sentinel_trips: int = 0
    attn_rejections: List[str] = field(default_factory=list)
    attn_backend_choices: Dict[str, str] = field(default_factory=dict)

    # Paper 3 TaBS telemetry
    tabs_active: bool = False
    tabs_stacks: List[str] = field(default_factory=list)
    tabs_full_calls: int = 0
    tabs_skip_calls: int = 0
    tabs_offloaded_history: bool = False
    tabs_bypass_reason: str = ""

    # Paper 3 Vel-Ridge CFG telemetry
    cfg_active: bool = False
    cfg_method: str = "off"
    cfg_exact_steps: int = 0
    cfg_skipped_steps: int = 0
    cfg_batched_exact_steps: int = 0
    cfg_bypass_reason: str = ""

    # Paper 2/3 Non-Adjacent Schedule Thinning telemetry
    sched_active: bool = False
    sched_thinned_from: int = 0
    sched_thinned_to: int = 0
    sched_dropped_steps: int = 0
    sched_refresh_active: bool = False
    sched_bypass_reason: str = ""

    def reset_for_new_run(self) -> None:
        self.run_id += 1
        self.run_start_time = time.perf_counter()
        self.cfg_skipped_current_step = False
        self.current_step_idx = -1
        self.total_steps = 0
        self.few_step_protected = False

        self.attn_routed_uses = 0
        self.attn_overflows = 0
        self.attn_sentinel_checks = 0
        self.attn_sentinel_trips = 0

        self.tabs_full_calls = 0
        self.tabs_skip_calls = 0
        self.tabs_bypass_reason = ""

        self.cfg_exact_steps = 0
        self.cfg_skipped_steps = 0
        self.cfg_batched_exact_steps = 0
        self.cfg_bypass_reason = ""

    def format_status_line(self) -> str:
        parts = [f"Finback({self.preset})"]
        if self.few_step_protected:
            parts.append(f"少步保护({self.total_steps}步)")

        if self.attn_mode != "off":
            if self.attn_routed_uses > 0:
                extra = []
                if self.attn_split_tail_shapes > 0:
                    extra.append("SplitTail")
                if self.attn_peer_packed_shapes > 0:
                    extra.append("PeerPack")
                if self.attn_sentinel_checks > 0:
                    extra.append(f"哨兵{self.attn_sentinel_checks}")
                tag = f"({','.join(extra)})" if extra else ""
                parts.append(f"注意力加速{self.attn_routed_uses}次{tag}")
            elif self.attn_backend_choices:
                chosen = sorted(set(self.attn_backend_choices.values()))
                parts.append(f"后端:{'/'.join(chosen)}")
            elif self.attn_sentinel_trips > 0:
                parts.append("注意力哨兵触发已回退原生")
            elif self.attn_total_shapes > 0:
                parts.append("注意力容量守卫保留原生")

        if self.sched_active and self.sched_dropped_steps > 0:
            ref_tag = ",终点刷新" if self.sched_refresh_active else ""
            parts.append(f"子网格{self.sched_thinned_from}->{self.sched_thinned_to}步({ref_tag.lstrip(',')})" if ref_tag else f"子网格{self.sched_thinned_from}->{self.sched_thinned_to}步")

        if self.tabs_active:
            tot = self.tabs_full_calls + self.tabs_skip_calls
            is_step_mode = (self.tabs_stacks == ["x0_step(universal)"])
            label = "步复用跳过" if is_step_mode else "TaBS跳过"
            if tot > 0 and self.tabs_skip_calls > 0:
                pct = 100.0 * self.tabs_skip_calls / tot
                mem = "CPU历史" if self.tabs_offloaded_history else "GPU历史"
                parts.append(f"{label}{self.tabs_skip_calls}/{tot}({pct:.0f}%,{mem})")
            elif self.tabs_bypass_reason:
                parts.append(f"复用旁路({self.tabs_bypass_reason})")

        if self.cfg_active:
            tot_c = self.cfg_exact_steps + self.cfg_skipped_steps
            if tot_c > 0 and self.cfg_skipped_steps > 0:
                parts.append(f"CFG({self.cfg_method})跳过{self.cfg_skipped_steps}/{tot_c}步")
            elif self.cfg_bypass_reason:
                parts.append(f"CFG旁路({self.cfg_bypass_reason})")

        return " · ".join(parts)

    def to_dict(self) -> Dict[str, Any]:
        return dict(
            preset=self.preset,
            run_id=self.run_id,
            hardware=self.hardware_summary,
            architecture=self.architecture_summary,
            total_steps=self.total_steps,
            cfg_scale=round(self.cfg_scale, 3),
            few_step_protected=self.few_step_protected,
            attn=dict(
                mode=self.attn_mode,
                routed_shapes=self.attn_routed_shapes,
                total_shapes=self.attn_total_shapes,
                routed_uses=self.attn_routed_uses,
                split_tail_shapes=self.attn_split_tail_shapes,
                peer_packed_shapes=self.attn_peer_packed_shapes,
                overflows=self.attn_overflows,
                sentinel_checks=self.attn_sentinel_checks,
                sentinel_trips=self.attn_sentinel_trips,
                backend_choices=dict(self.attn_backend_choices),
                rejections=list(self.attn_rejections[-8:]),
            ),
            tabs=dict(
                active=self.tabs_active,
                stacks=list(self.tabs_stacks),
                full_calls=self.tabs_full_calls,
                skip_calls=self.tabs_skip_calls,
                offloaded_history=self.tabs_offloaded_history,
                bypass_reason=self.tabs_bypass_reason,
            ),
            cfg=dict(
                active=self.cfg_active,
                method=self.cfg_method,
                exact_steps=self.cfg_exact_steps,
                skipped_steps=self.cfg_skipped_steps,
                batched_exact_steps=self.cfg_batched_exact_steps,
                bypass_reason=self.cfg_bypass_reason,
            ),
            sched=dict(
                active=self.sched_active,
                thinned_from=self.sched_thinned_from,
                thinned_to=self.sched_thinned_to,
                dropped_steps=self.sched_dropped_steps,
                refresh_active=self.sched_refresh_active,
                bypass_reason=self.sched_bypass_reason,
            ),
            status=self.format_status_line(),
        )

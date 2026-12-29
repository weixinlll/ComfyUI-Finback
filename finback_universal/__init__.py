"""Finback Universal v2.0 — Zero-Template Acceleration Core (Papers 1, 2, and 3)."""
from .auto_prompt_hook import (
    get_server_preset,
    install_prompt_server_hook,
    on_prompt_handler,
    rewrite_prompt_graph_py,
    set_server_preset,
)
from .hardware import (
    HardwareProfile,
    estimate_model_size_bytes,
    is_cuda_graph_capturing,
    is_cuda_nvidia,
    is_rocm,
    pause_malloc_graph_ctx,
    probe_hardware,
    should_offload_history,
    triton_available,
)
from .paper1_exact_attn import (
    Paper1ExactAttentionRouter,
    UniversalAttentionOverride,
    install_paper1_attention,
    run_triton_online_risk,
)
from .paper2_guard import (
    CompositeDrift,
    CompositeSpatialSentinel,
    OnlineAmplificationTracker,
    StepPhaseInfo,
    TrajectoryPhaseController,
)
from .paper3_block_reuse import (
    BlockStackSpec,
    UniversalBlockReuseController,
    discover_block_stacks,
    install_universal_block_reuse,
)
from .paper3_cfg_accel import (
    OnlineBandRidge,
    UniversalCFGController,
    install_universal_cfg_accel,
)
from .sigma_schedule import (
    ThinnedSchedule,
    compute_endpoint_refresh_moments,
    install_universal_schedule_thinning,
    non_adjacent_thin_sigmas,
    sample_euler_endpoint_refresh,
    select_non_adjacent_drops,
)
from .telemetry import FinbackSessionState
from .universal_nodes import PRESETS, apply_universal_acceleration, build_comfy_nodes

__all__ = [
    "PRESETS",
    "BlockStackSpec",
    "CompositeDrift",
    "CompositeSpatialSentinel",
    "FinbackSessionState",
    "HardwareProfile",
    "OnlineAmplificationTracker",
    "OnlineBandRidge",
    "Paper1ExactAttentionRouter",
    "StepPhaseInfo",
    "ThinnedSchedule",
    "TrajectoryPhaseController",
    "UniversalAttentionOverride",
    "UniversalBlockReuseController",
    "UniversalCFGController",
    "apply_universal_acceleration",
    "build_comfy_nodes",
    "compute_endpoint_refresh_moments",
    "discover_block_stacks",
    "estimate_model_size_bytes",
    "get_server_preset",
    "install_paper1_attention",
    "install_prompt_server_hook",
    "install_universal_block_reuse",
    "install_universal_cfg_accel",
    "install_universal_schedule_thinning",
    "is_cuda_graph_capturing",
    "is_cuda_nvidia",
    "is_rocm",
    "non_adjacent_thin_sigmas",
    "on_prompt_handler",
    "pause_malloc_graph_ctx",
    "probe_hardware",
    "rewrite_prompt_graph_py",
    "run_triton_online_risk",
    "sample_euler_endpoint_refresh",
    "select_non_adjacent_drops",
    "set_server_preset",
    "should_offload_history",
    "triton_available",
]

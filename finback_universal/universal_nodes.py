"""ComfyUI V3 Drop-In Universal Nodes for Finback Universal (Papers 1, 2, 3).

Provides:
  - `FinbackAutoAccelerate`: Single drop-in node ("插件导入就玩") that works on ANY ComfyUI
    diffusion model (DiT, MMDiT, NextDiT, Video-DiT, U-Net, CFG=1 or CFG>1, any steps/size,
    CUDA or ROCm, 8 GiB offload or 48 GiB resident) with ZERO model templates.
  - `FinbackExactAttention`: Standalone Paper 1 Exact Repair + Multi-Site Sentinel router.
  - `FinbackBlockReuse`:     Standalone Paper 3 Zero-Template TaBS + Paper 2 Spatial Sentinel.
  - `FinbackCFGAccel`:       Standalone Paper 3 Zero-Template Vel-Ridge / Vel-Tan CFG accel.
  - `FinbackSigmaThinning`:  Paper 2/3 Non-Adjacent Long-Schedule Thinning + TrueEndpointRefresh.
  - `FinbackAutoVideo`:      Zero-template fast H.264 / NVENC video muxer (silent or with audio).
"""
from __future__ import annotations

from fractions import Fraction
from io import BytesIO
import logging
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch

from .hardware import (
    estimate_model_size_bytes,
    infer_model_device,
    is_cuda_nvidia,
    probe_hardware,
    safe_log,
)
from .paper1_exact_attn import install_paper1_attention
from .paper3_block_reuse import discover_block_stacks, install_universal_block_reuse
from .paper3_cfg_accel import install_universal_cfg_accel
from .sigma_schedule import (
    compute_endpoint_refresh_moments,
    install_universal_schedule_thinning,
    non_adjacent_thin_sigmas,
    sample_euler_endpoint_refresh,
)
from .telemetry import FinbackSessionState


PRESETS: Dict[str, Dict[str, Any]] = {
    "exact": dict(
        attn_mode="exact",
        enable_sched=False,
        enable_tabs=False,
        enable_cfg=False,
    ),
    "balanced": dict(
        attn_mode="balanced",
        enable_sched=False,
        enable_tabs=True,
        prefer_step_reuse=False,
        tabs_thresh=0.145,
        tabs_max_consec=1,
        tabs_early_mult=0.72,
        tabs_tail_w=0.24,
        tabs_cross_w=0.18,
        tabs_min_steps=6,
        tabs_warmup_frac=0.16,
        tabs_min_warmup=3,
        tabs_tail_frac=0.06,
        tabs_min_tail=1,
        tabs_lock_start=0.18,
        tabs_lock_end=0.40,
        tabs_cfg_coord_mult=0.72,
        tabs_allow_lock_with_cfg=False,
        enable_cfg=True,
        cfg_method="vel_ridge",
        cfg_tau=0.135,
        cfg_max_consec=2,
        cfg_w0_min=0.70,
        cfg_min_steps=7,
        cfg_warmup_frac=0.16,
        cfg_min_warmup=3,
        cfg_tail_frac=0.06,
        cfg_min_tail=1,
        cfg_lock_start=0.18,
        cfg_lock_end=0.40,
        cfg_lock_tau_mult=0.72,
        cfg_allow_lock_consec=False,
        cfg_split_margin=0.84,
    ),
    "fast": dict(
        attn_mode="fast",
        enable_sched=True,
        sched_drop_frac=0.25,
        sched_min_steps=7,
        sched_refresh=True,
        enable_tabs=True,
        prefer_step_reuse=True,
        tabs_thresh=0.280,
        tabs_max_consec=2,
        tabs_early_mult=0.82,
        tabs_tail_w=0.18,
        tabs_cross_w=0.14,
        tabs_min_steps=4,
        tabs_warmup_frac=0.15,
        tabs_min_warmup=2,
        tabs_tail_frac=0.05,
        tabs_min_tail=1,
        tabs_lock_start=0.18,
        tabs_lock_end=0.32,
        tabs_cfg_coord_mult=0.90,
        tabs_allow_lock_with_cfg=True,
        enable_cfg=True,
        cfg_method="vel_ridge",
        cfg_tau=0.290,
        cfg_max_consec=3,
        cfg_w0_min=0.68,
        cfg_min_steps=5,
        cfg_warmup_frac=0.14,
        cfg_min_warmup=2,
        cfg_tail_frac=0.05,
        cfg_min_tail=1,
        cfg_lock_start=0.18,
        cfg_lock_end=0.32,
        cfg_lock_tau_mult=0.85,
        cfg_allow_lock_consec=True,
        cfg_split_margin=0.95,
    ),
    "ultra": dict(
        attn_mode="fast",
        enable_sched=True,
        sched_drop_frac=0.33,
        sched_min_steps=6,
        sched_refresh=True,
        enable_tabs=True,
        tabs_thresh=0.340,
        tabs_max_consec=4,
        tabs_early_mult=0.92,
        tabs_tail_w=0.15,
        tabs_cross_w=0.12,
        tabs_min_steps=5,
        tabs_warmup_frac=0.06,
        tabs_min_warmup=2,
        tabs_tail_frac=0.04,
        tabs_min_tail=1,
        tabs_lock_start=0.15,
        tabs_lock_end=0.22,
        tabs_cfg_coord_mult=0.95,
        tabs_allow_lock_with_cfg=True,
        enable_cfg=True,
        cfg_method="vel_ridge",
        cfg_tau=0.360,
        cfg_max_consec=4,
        cfg_w0_min=0.65,
        cfg_min_steps=5,
        cfg_warmup_frac=0.06,
        cfg_min_warmup=2,
        cfg_tail_frac=0.04,
        cfg_min_tail=1,
        cfg_lock_start=0.15,
        cfg_lock_end=0.22,
        cfg_lock_tau_mult=0.92,
        cfg_allow_lock_consec=True,
        cfg_split_margin=0.98,
    ),
    "off": dict(
        attn_mode="off",
        enable_sched=False,
        enable_tabs=False,
        enable_cfg=False,
    ),
}


def _emit_ui_status(session: FinbackSessionState) -> None:
    """Best-effort live telemetry push to ComfyUI frontend via PromptServer."""
    try:
        from server import PromptServer
        srv = getattr(PromptServer, "instance", None)
        if srv is not None:
            srv.send_sync("finback.universal.status", session.to_dict())
    except Exception:
        pass


def apply_universal_acceleration(
    model_patcher,
    preset: str = "balanced",
    enable_attention: bool = True,
    enable_block_reuse: bool = True,
    enable_cfg_accel: bool = True,
    enable_schedule_thinning: bool = True,
    history_device: str = "auto",
    verbose: bool = True,
) -> Tuple[Any, FinbackSessionState]:
    """Programmatic zero-template entrypoint usable both from ComfyUI nodes and standalone scripts.

    Auto-detects GPU hardware, VRAM residency regime, and transformer block stack structure,
    then wires Paper 1 + Paper 2 + Paper 3 cleanly onto a cloned ModelPatcher without mutating
    the input model or requiring any model-specific templates.
    """
    existing_session = getattr(model_patcher, "model_options", {}).get("finback_session")
    if isinstance(existing_session, FinbackSessionState) and existing_session.preset == preset:
        return model_patcher, existing_session

    cfg = PRESETS.get(preset, PRESETS["balanced"])
    model_bytes = estimate_model_size_bytes(model_patcher)
    model_dev = infer_model_device(model_patcher)
    hw = probe_hardware(device=model_dev, model_size_bytes=model_bytes)

    dm = getattr(getattr(model_patcher, "model", None), "diffusion_model", None)
    stacks = discover_block_stacks(dm)
    if dm is not None:
        stack_desc = ",".join(f"{s.attr_name}:{s.num_blocks}" for s in stacks) if stacks else "universal_x0_step"
        arch_str = f"{type(dm).__name__}({stack_desc})"
    else:
        arch_str = "Unknown"

    session = FinbackSessionState(
        preset=preset,
        hardware_summary=hw.summary(),
        architecture_summary=arch_str,
        verbose=verbose,
    )
    if preset == "off":
        return model_patcher, session

    patched = model_patcher.clone()

    # 1. Paper 1: Generalized Exact Attention Repair + Cross-Vendor Backend Router
    attn_mode = cfg.get("attn_mode", "off")
    if enable_attention and attn_mode != "off":
        patched, _ = install_paper1_attention(
            patched,
            mode=attn_mode,
            session=session,
            hw=hw,
            enable_split_tail=True,
            enable_peer_packing=True,
            enable_sentinel=True,
            verbose=verbose,
        )

    # 2. Paper 2 + Paper 3: Automatic Non-Adjacent Schedule Thinning (fast/ultra modes via OUTER_SAMPLE)
    if enable_schedule_thinning and cfg.get("enable_sched", False):
        patched = install_universal_schedule_thinning(
            patched,
            drop_frac=cfg["sched_drop_frac"],
            min_steps=cfg["sched_min_steps"],
            enable_endpoint_refresh=cfg.get("sched_refresh", True),
            session=session,
            verbose=verbose,
        )

    # 3. Paper 3 + Paper 2: Zero-Template Universal Block / x0-Step Reuse
    #    - Resident DiT/MMDiT in balanced mode -> block-0 probed TaBS
    #    - U-Net / Hybrid / DynamicVRAM offload / CPU / fast mode -> whole-model Dual-Band x0-Step Reuse
    #      (skips 100% of PCIe weight streaming & auxiliary encoders with zero VBAR mutation!)
    if enable_block_reuse and cfg.get("enable_tabs", False):
        is_dyn = False
        try:
            if hasattr(patched, "is_dynamic") and callable(patched.is_dynamic):
                is_dyn = bool(patched.is_dynamic())
        except Exception:
            is_dyn = False
        use_whole_step = (
            bool(cfg.get("prefer_step_reuse", False))
            or (not stacks)
            or is_dyn
            or (hw.regime in ("tight", "offload", "cpu"))
        )
        patched, _ = install_universal_block_reuse(
            patched,
            mode="x0_step" if use_whole_step else "tan_block",
            thresh=cfg["tabs_thresh"],
            max_consec_skip=cfg["tabs_max_consec"],
            early_thresh_mult=cfg["tabs_early_mult"],
            tail_weight=cfg["tabs_tail_w"],
            cross_pos_weight=cfg["tabs_cross_w"],
            min_steps_for_skip=cfg["tabs_min_steps"],
            warmup_frac=cfg.get("tabs_warmup_frac", 0.14),
            min_warmup=cfg.get("tabs_min_warmup", 3),
            tail_frac=cfg.get("tabs_tail_frac", 0.07),
            min_tail=cfg.get("tabs_min_tail", 1),
            lock_start=cfg.get("tabs_lock_start", 0.18),
            lock_end=cfg.get("tabs_lock_end", 0.45),
            cfg_coord_mult=cfg.get("tabs_cfg_coord_mult", 0.65),
            allow_lock_with_cfg=cfg.get("tabs_allow_lock_with_cfg", False),
            allow_step_fallback=True,
            prefer_step_reuse=use_whole_step,
            history_device=history_device,
            session=session,
            verbose=verbose,
        )

    # 4. Paper 3 + Paper 2: Zero-Template Velocity-Space CFG Accelerator (Vel-Ridge)
    if enable_cfg_accel and cfg.get("enable_cfg", False):
        patched, _ = install_universal_cfg_accel(
            patched,
            method=cfg["cfg_method"],
            skip_budget_tau=cfg["cfg_tau"],
            max_consec_skip=cfg["cfg_max_consec"],
            w0_min=cfg["cfg_w0_min"],
            use_z0=True,
            min_steps_for_skip=cfg["cfg_min_steps"],
            warmup_frac=cfg.get("cfg_warmup_frac", 0.14),
            min_warmup=cfg.get("cfg_min_warmup", 3),
            tail_frac=cfg.get("cfg_tail_frac", 0.07),
            min_tail=cfg.get("cfg_min_tail", 1),
            lock_start=cfg.get("cfg_lock_start", 0.18),
            lock_end=cfg.get("cfg_lock_end", 0.45),
            lock_tau_mult=cfg.get("cfg_lock_tau_mult", 0.68),
            allow_lock_consec=cfg.get("cfg_allow_lock_consec", False),
            split_margin=cfg.get("cfg_split_margin", 0.78),
            batched_exact=True,
            history_device=history_device,
            session=session,
            verbose=verbose,
        )

    # Attach live session object & lightweight post-step status hook
    patched.model_options["finback_session"] = session
    safe_log(verbose, "Universal(%s) armed | %s | arch=%s", preset, hw.summary(), arch_str)
    _emit_ui_status(session)
    return patched, session


def _encode_auto_video(images: torch.Tensor, fps: float, audio: Optional[dict] = None):
    """Encode sRGB image frames (+ optional audio) to H.264 MP4 with automatic NVENC/CPU fallback."""
    import av
    from av.video.reformatter import ColorPrimaries, ColorRange, ColorTrc, VideoReformatter
    from comfy_api.latest import InputImpl

    if (
        images.ndim != 4
        or images.shape[-1] != 3
        or images.shape[0] == 0
        or any(sz == 0 or sz % 2 for sz in images.shape[1:3])
    ):
        raise ValueError("FinbackAutoVideo requires a non-empty RGB image batch with even height and width.")

    def _run_encode(encoder_name: str) -> BytesIO:
        buf = BytesIO()
        with av.open(buf, mode="w", format="mp4") as output:
            vstream = output.add_stream(encoder_name, rate=Fraction(round(float(fps) * 1000), 1000))
            vstream.height, vstream.width = int(images.shape[1]), int(images.shape[2])
            vstream.pix_fmt = "yuv420p"
            if encoder_name == "h264_nvenc":
                vstream.options = {"preset": "p4", "rc": "constqp", "qp": "18"}
            else:
                vstream.options = {"crf": "18"}

            def _set_color(target):
                target.color_primaries = ColorPrimaries.BT709
                target.color_trc = ColorTrc.IEC61966_2_1
                target.colorspace = 1
                target.color_range = ColorRange.MPEG

            _set_color(vstream.codec_context)
            converter = VideoReformatter()
            for img in images:
                rgb = (img.detach().float().cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
                frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
                frame = converter.reformat(frame, format="yuv420p", dst_colorspace=1)
                _set_color(frame)
                output.mux(vstream.encode(frame))
            output.mux(vstream.encode())

            if audio is not None and isinstance(audio, dict) and "waveform" in audio:
                wf = audio["waveform"]
                sr = int(audio.get("sample_rate", 44100))
                if isinstance(wf, torch.Tensor) and wf.numel() > 0:
                    w = wf.detach().float().cpu()
                    if w.ndim == 3:
                        w = w[0]
                    elif w.ndim == 1:
                        w = w.unsqueeze(0)
                    layout = "mono" if w.shape[0] == 1 else "stereo"
                    if w.shape[0] > 2:
                        w = w[:2]
                    astream = output.add_stream("aac", rate=sr)
                    astream.layout = layout
                    arr = np.ascontiguousarray(w.numpy(), dtype=np.float32)
                    aframe = av.AudioFrame.from_ndarray(arr, format="fltp", layout=layout)
                    aframe.sample_rate = sr
                    output.mux(astream.encode(aframe))
                    output.mux(astream.encode())
        buf.seek(0)
        return buf

    # Prefer NVENC only on NVIDIA GPUs, auto-falling back to lossless-quality libx264/h264
    encoders = ("h264_nvenc", "h264") if is_cuda_nvidia() else ("h264",)
    last_exc = None
    for enc in encoders:
        try:
            return InputImpl.VideoFromFile(_run_encode(enc))
        except Exception as exc:
            last_exc = exc
            logging.debug("[Finback] Video encoder %s unavailable (%s), trying fallback.", enc, exc)
    raise RuntimeError(f"FinbackAutoVideo failed to encode video: {last_exc}") from last_exc


def _has_pyav_video_support() -> bool:
    try:
        import av  # noqa: F401
        from comfy_api.latest import InputImpl  # noqa: F401
        return hasattr(InputImpl, "VideoFromFile")
    except Exception:
        return False


def build_legacy_v1_mappings():
    """Zero-dependency classic ComfyUI V1 fallback mappings (for older ComfyUI without comfy_api.latest)."""

    class FinbackAutoAccelerateV1:
        @classmethod
        def INPUT_TYPES(cls):
            return {
                "required": {
                    "model": ("MODEL",),
                    "preset": (["balanced", "fast", "exact", "off"], {"default": "balanced"}),
                }
            }

        RETURN_TYPES = ("MODEL",)
        FUNCTION = "execute"
        CATEGORY = "Finback"

        def execute(self, model, preset="balanced", **kwargs):
            patched, session = apply_universal_acceleration(model, preset=preset, **kwargs)
            return {"ui": {"finback_universal": [session.format_status_line()]}, "result": (patched,)}

    return (
        {"FinbackAutoAccelerate": FinbackAutoAccelerateV1},
        {"FinbackAutoAccelerate": "Finback · 一键加速"},
    )


def build_comfy_nodes():
    """Lazily define and return ComfyUI V3 node classes (keeps standalone unit tests ComfyUI-free)."""
    from comfy_api.latest import io

    class FinbackAutoAccelerate(io.ComfyNode):
        @classmethod
        def define_schema(cls):
            return io.Schema(
                node_id="FinbackAutoAccelerate",
                display_name="Finback · 一键加速",
                category="Finback",
                description=(
                    "导入即玩的零模板通用加速节点：接在任意模型与采样器之间（通常无需手动添加，右下角悬浮开关默认已自动挂载）。"
                    "自动识别显卡、显存与模型架构，按档位启用无损注意力修复、空间哨兵守卫、通用块复用与速度场 CFG 加速。"
                ),
                inputs=[
                    io.Model.Input("model"),
                    io.Combo.Input(
                        "preset",
                        options=["balanced", "fast", "exact", "off"],
                        default="balanced",
                        tooltip=(
                            "balanced (均衡·默认推荐): 自动协同加速并守住画质细节。\n"
                            "fast (极速): 更高跳过预算，NVIDIA 卡额外启用实测量化注意力。\n"
                            "exact (无损): 严格 0-bit 逐像素无损加速 + 影子哨兵。\n"
                            "off (关): 原生直通。"
                        ),
                    ),
                ],
                outputs=[io.Model.Output()],
            )

        @classmethod
        def execute(
            cls,
            model,
            preset="balanced",
            enable_attention=True,
            enable_block_reuse=True,
            enable_cfg_accel=True,
            history_device="auto",
            verbose=True,
        ):
            patched, session = apply_universal_acceleration(
                model,
                preset=preset,
                enable_attention=enable_attention,
                enable_block_reuse=enable_block_reuse,
                enable_cfg_accel=enable_cfg_accel,
                history_device=history_device,
                verbose=verbose,
            )
            return io.NodeOutput(patched, ui={"finback_universal": [session.format_status_line()]})

    class FinbackExactAttention(io.ComfyNode):
        @classmethod
        def define_schema(cls):
            return io.Schema(
                node_id="FinbackExactAttention",
                display_name="Finback · 论文1 无损注意力修复",
                category="Finback/Advanced",
                is_dev_only=True,
                description=(
                    "论文1通用精确注意力路由：自动探测 D=64/128、BF16/FP16、最优分块 T*、纯 tail_direct "
                    "变长尾段修复、Peer-Group 打包与多点影子哨兵(任何1-bit偏差即永久回退原生)。"
                ),
                inputs=[
                    io.Model.Input("model"),
                    io.Combo.Input("mode", options=["exact", "balanced", "fast", "off"], default="exact"),
                    io.Boolean.Input("enable_split_tail", default=True),
                    io.Boolean.Input("enable_peer_packing", default=True),
                    io.Boolean.Input("enable_sentinel", default=True),
                    io.Int.Input("max_budget", default=256, min=64, max=512, step=64),
                    io.Float.Input("speed_gate", default=0.78, min=0.50, max=0.98, step=0.02),
                ],
                outputs=[io.Model.Output()],
            )

        @classmethod
        def execute(
            cls,
            model,
            mode="exact",
            enable_split_tail=True,
            enable_peer_packing=True,
            enable_sentinel=True,
            max_budget=256,
            speed_gate=0.78,
        ):
            session = FinbackSessionState(preset=f"attn:{mode}")
            patched, _ = install_paper1_attention(
                model,
                mode=mode,
                session=session,
                enable_split_tail=enable_split_tail,
                enable_peer_packing=enable_peer_packing,
                enable_sentinel=enable_sentinel,
                max_budget=max_budget,
                speed_gate=speed_gate,
            )
            patched.model_options["finback_session"] = session
            return io.NodeOutput(patched)

    class FinbackBlockReuse(io.ComfyNode):
        @classmethod
        def define_schema(cls):
            return io.Schema(
                node_id="FinbackBlockReuse",
                display_name="Finback · 论文3 通用块复用 (TaBS)",
                category="Finback/Advanced",
                is_dev_only=True,
                description=(
                    "零模板双流/多流通用切线残差复用：自动发现 DiT/MMDiT/NextDiT 主干块栈，"
                    "结合论文2跨位置空间哨兵与早中期锁窗，兼容原版 LoRA/PrefixCache/动态显存，U-Net 自动旁路。"
                ),
                inputs=[
                    io.Model.Input("model"),
                    io.Combo.Input("mode", options=["tan_block", "fbc"], default="tan_block"),
                    io.Float.Input("thresh", default=0.055, min=0.01, max=0.30, step=0.005),
                    io.Int.Input("max_consec_skip", default=2, min=1, max=6),
                    io.Int.Input("min_steps_for_skip", default=12, min=4, max=30),
                    io.Combo.Input("history_device", options=["auto", "cpu", "gpu"], default="auto"),
                ],
                outputs=[io.Model.Output()],
            )

        @classmethod
        def execute(cls, model, mode="tan_block", thresh=0.055, max_consec_skip=2, min_steps_for_skip=12, history_device="auto"):
            session = FinbackSessionState(preset=f"tabs:{mode}")
            patched, _ = install_universal_block_reuse(
                model,
                mode=mode,
                thresh=thresh,
                max_consec_skip=max_consec_skip,
                min_steps_for_skip=min_steps_for_skip,
                history_device=history_device,
                session=session,
            )
            patched.model_options["finback_session"] = session
            return io.NodeOutput(patched)

    class FinbackCFGAccel(io.ComfyNode):
        @classmethod
        def define_schema(cls):
            return io.Schema(
                node_id="FinbackCFGAccel",
                display_name="Finback · 论文3 通用CFG速度场预测",
                category="Finback/Advanced",
                is_dev_only=True,
                description=(
                    "零模板在线双频带 Ridge 速度场 CFG 加速：自动捕获实时 CFG 与步数，保留原生 B=2 合批，"
                    "自动旁路 CFG<=1 与少步蒸馏模型。"
                ),
                inputs=[
                    io.Model.Input("model"),
                    io.Combo.Input("method", options=["vel_ridge", "vel_tan", "vel_z0"], default="vel_ridge"),
                    io.Float.Input("skip_budget_tau", default=0.055, min=0.01, max=0.25, step=0.005),
                    io.Int.Input("max_consec_skip", default=2, min=1, max=5),
                    io.Int.Input("min_steps_for_skip", default=12, min=4, max=30),
                    io.Combo.Input("history_device", options=["auto", "cpu", "gpu"], default="auto"),
                ],
                outputs=[io.Model.Output()],
            )

        @classmethod
        def execute(cls, model, method="vel_ridge", skip_budget_tau=0.055, max_consec_skip=2, min_steps_for_skip=12, history_device="auto"):
            session = FinbackSessionState(preset=f"cfg:{method}")
            patched, _ = install_universal_cfg_accel(
                model,
                method=method,
                skip_budget_tau=skip_budget_tau,
                max_consec_skip=max_consec_skip,
                min_steps_for_skip=min_steps_for_skip,
                history_device=history_device,
                session=session,
            )
            patched.model_options["finback_session"] = session
            return io.NodeOutput(patched)

    class FinbackSigmaThinning(io.ComfyNode):
        @classmethod
        def define_schema(cls):
            return io.Schema(
                node_id="FinbackSigmaThinning",
                display_name="Finback · 论文2/3 非相邻步长精简",
                category="Finback/Advanced",
                is_dev_only=True,
                description=(
                    "对任意调度器生成的 SIGMAS 进行非相邻内点精简(避免相邻跳步的 2<e_i,e_j> 相长放大)，"
                    "并输出带真端点速度刷新修正的 Euler 采样器。"
                ),
                inputs=[
                    io.Sigmas.Input("sigmas"),
                    io.Int.Input("drop_steps", default=2, min=0, max=12),
                    io.Float.Input("refresh_scale", default=0.50, min=0.0, max=1.0, step=0.05),
                ],
                outputs=[
                    io.Sigmas.Output(display_name="sigmas"),
                    io.Sampler.Output(display_name="endpoint_refresh_sampler"),
                ],
            )

        @classmethod
        def execute(cls, sigmas, drop_steps=2, refresh_scale=0.50):
            import comfy.samplers

            plan = non_adjacent_thin_sigmas(sigmas, int(drop_steps))
            orig_list = plan.orig_sigmas.detach().float().reshape(-1).cpu().tolist()
            moments = compute_endpoint_refresh_moments(orig_list, plan.kept_indices)

            def _sampler_fn(model, x, sigs, extra_args=None, callback=None, disable=None):
                return sample_euler_endpoint_refresh(
                    model, x, sigs,
                    extra_args=extra_args, callback=callback, disable=disable,
                    refresh_moments=moments, refresh_scale=float(refresh_scale),
                )

            sampler = comfy.samplers.KSAMPLER(_sampler_fn)
            return io.NodeOutput(plan.sigmas, sampler)

    class FinbackAutoVideo(io.ComfyNode):
        @classmethod
        def define_schema(cls):
            return io.Schema(
                node_id="FinbackAutoVideo",
                display_name="Finback · 快速视频封装",
                category="Finback",
                description="零模板通用 H.264/NVENC 视频封装节点，支持静音与带音轨输出，自动回退兼容任意显卡。",
                inputs=[
                    io.Image.Input("images"),
                    io.Float.Input("fps", default=24.0, min=1.0, max=120.0),
                    io.Audio.Input("audio", optional=True),
                ],
                outputs=[io.Video.Output()],
            )

        @classmethod
        def execute(cls, images, fps=24.0, audio=None):
            video = _encode_auto_video(images, fps=fps, audio=audio)
            return io.NodeOutput(video, ui={"finback_universal": [f"Finback视频封装({images.shape[0]}帧@{fps:.0f}fps)"]})

    nodes = [
        FinbackAutoAccelerate,
        FinbackExactAttention,
        FinbackBlockReuse,
        FinbackCFGAccel,
        FinbackSigmaThinning,
    ]
    if _has_pyav_video_support():
        nodes.append(FinbackAutoVideo)
    return nodes

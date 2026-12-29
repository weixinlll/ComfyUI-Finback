"""Hardware, backend, and VRAM residency auto-profiler for Finback Universal.

Zero model hardcoding: inspects live GPU vendor (NVIDIA CUDA / AMD ROCm / Apple MPS / CPU),
architecture, free VRAM, model footprint, and Triton availability to select safe runtime
policies (VRAM residency phase-transition law: resident vs tight vs offload).
"""
from __future__ import annotations

import contextlib
from dataclasses import dataclass
import logging
import os
import sys
from typing import Optional

import torch

_TRITON_OK: Optional[bool] = None


def triton_available() -> bool:
    """Return True if Triton is importable and usable on a CUDA/ROCm GPU."""
    global _TRITON_OK
    if _TRITON_OK is not None:
        return _TRITON_OK
    if not torch.cuda.is_available():
        _TRITON_OK = False
        return False
    try:
        import triton  # noqa: F401
        import triton.language  # noqa: F401
        _TRITON_OK = True
    except Exception:
        _TRITON_OK = False
    return _TRITON_OK


def is_rocm() -> bool:
    return bool(getattr(torch.version, "hip", None))


def is_cuda_nvidia(device: Optional[torch.device] = None) -> bool:
    if is_rocm() or not getattr(torch.version, "cuda", None):
        return False
    if device is not None and device.type != "cuda":
        return False
    return torch.cuda.is_available()


def get_free_and_total_vram_bytes(device: Optional[torch.device] = None) -> tuple[int, int]:
    """Safely query (free_bytes, total_bytes) on CUDA/ROCm/XPU, falling back to (0, 0)."""
    if device is not None and device.type == "xpu" and hasattr(torch, "xpu") and torch.xpu.is_available():
        try:
            free_b, total_b = torch.xpu.mem_get_info(device)
            return int(free_b), int(total_b)
        except Exception:
            return 0, 0
    if not torch.cuda.is_available():
        return 0, 0
    if device is not None and device.type != "cuda":
        return 0, 0
    try:
        dev = device if device is not None else torch.device("cuda", torch.cuda.current_device())
        with torch.cuda.device(dev):
            free_b, total_b = torch.cuda.mem_get_info(dev)
            return int(free_b), int(total_b)
    except Exception:
        try:
            props = torch.cuda.get_device_properties(device or 0)
            return 0, int(props.total_memory)
        except Exception:
            return 0, 0


def get_comfy_free_vram_bytes(device: Optional[torch.device] = None) -> int:
    """Use ComfyUI's memory manager when available, otherwise torch.cuda.mem_get_info."""
    try:
        import comfy.model_management as mm
        dev = device if device is not None else mm.get_torch_device()
        return int(mm.get_free_memory(dev))
    except Exception:
        free_b, _ = get_free_and_total_vram_bytes(device)
        return free_b


@dataclass(frozen=True)
class HardwareProfile:
    device_type: str
    vendor: str
    arch: str
    name: str
    total_vram_mib: int
    free_vram_mib: int
    model_size_mib: int
    has_triton: bool
    regime: str  # "resident" | "tight" | "offload" | "cpu"

    @property
    def is_rocm(self) -> bool:
        return self.vendor == "amd"

    @property
    def is_nvidia(self) -> bool:
        return self.vendor == "nvidia"

    @property
    def sm_major(self) -> int:
        if self.vendor == "nvidia" and self.arch.startswith("SM"):
            try:
                return int(self.arch[2:-1]) if len(self.arch) >= 4 else int(self.arch[2:])
            except ValueError:
                return 0
        return 0

    def summary(self) -> str:
        return (
            f"{self.vendor.upper()} {self.arch} ({self.name}) | "
            f"VRAM {self.free_vram_mib}/{self.total_vram_mib} MiB | "
            f"model={self.model_size_mib} MiB | regime={self.regime} | triton={self.has_triton}"
        )


def _detect_default_device() -> torch.device:
    try:
        import comfy.model_management as mm
        return mm.get_torch_device()
    except Exception:
        pass
    if torch.cuda.is_available():
        return torch.device("cuda", torch.cuda.current_device())
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return torch.device("xpu")
    return torch.device("cpu")


def probe_hardware(
    device: Optional[torch.device] = None,
    model_size_bytes: int = 0,
) -> HardwareProfile:
    """Profile live GPU/MPS/XPU/DirectML/CPU hardware and classify VRAM residency regime."""
    if device is None:
        device = _detect_default_device()

    model_mib = int(model_size_bytes // (1024 * 1024)) if model_size_bytes > 0 else 0

    if device.type != "cuda" or not torch.cuda.is_available():
        vendor_map = {
            "mps": "apple",
            "xpu": "intel",
            "npu": "ascend",
            "privateuseone": "directml",
            "cpu": "cpu",
        }
        vendor = vendor_map.get(device.type, device.type)
        free_b, total_b = get_free_and_total_vram_bytes(device)
        total_mib = int(total_b // (1024 * 1024))
        free_mib = int(free_b // (1024 * 1024))
        # Unified-memory (MPS) and XPU/DirectML/CPU benefit directly from whole-step reuse
        regime = "cpu" if device.type == "cpu" else ("tight" if (total_mib > 0 and model_mib > 0.72 * total_mib) else "resident")
        machine_name = os.uname().machine if hasattr(os, "uname") else device.type.upper()
        return HardwareProfile(
            device_type=device.type,
            vendor=vendor,
            arch=device.type,
            name=machine_name,
            total_vram_mib=total_mib,
            free_vram_mib=free_mib,
            model_size_mib=model_mib,
            has_triton=False,
            regime=regime,
        )

    props = torch.cuda.get_device_properties(device)
    free_b, total_b = get_free_and_total_vram_bytes(device)
    total_mib = int(total_b // (1024 * 1024))
    free_mib = int(free_b // (1024 * 1024))
    name = str(getattr(props, "name", "GPU"))

    if is_rocm():
        vendor = "amd"
        arch = str(getattr(props, "gcnArchName", "rocm")).split(":")[0]
    else:
        vendor = "nvidia"
        major, minor = torch.cuda.get_device_capability(device)
        arch = f"SM{major}{minor}"

    # VRAM residency phase-transition classification:
    # - offload: model exceeds 80% of total VRAM (or >62% on <=10 GiB cards where activations + VAE compete)
    # - tight:   free VRAM < 1.5 GiB or model occupies > 65% of total VRAM
    # - resident: model fits comfortably in VRAM without per-layer PCIe weight streaming
    if model_mib > 0 and model_mib > 0.80 * total_mib:
        regime = "offload"
    elif total_mib <= 10240 and model_mib > 0 and model_mib > 0.58 * total_mib:
        regime = "offload"
    elif free_mib < 1536 or (model_mib > 0 and model_mib > 0.65 * total_mib):
        regime = "tight"
    else:
        regime = "resident"

    return HardwareProfile(
        device_type="cuda",
        vendor=vendor,
        arch=arch,
        name=name,
        total_vram_mib=total_mib,
        free_vram_mib=free_mib,
        model_size_mib=model_mib,
        has_triton=triton_available(),
        regime=regime,
    )


def should_offload_history(
    device: torch.device,
    state_bytes_est: int,
    force_mode: str = "auto",
) -> bool:
    """Decide whether block-reuse history tensors should spill to CPU RAM to avoid OOM."""
    if force_mode == "cpu":
        return True
    if force_mode == "gpu":
        return False
    if device.type != "cuda" or not torch.cuda.is_available():
        return False
    free_b, total_b = get_free_and_total_vram_bytes(device)
    if total_b <= 0:
        return True
    # Keep at least 384 MiB (or 4x history working set) free on GPU. Avoid unnecessary
    # synchronous PCIe DtoH/HtoD copies on 8 GiB cards when a 3-4 GiB model is 100% resident!
    min_headroom = max(int(384 * 1024**2), int(4 * max(state_bytes_est, 1)))
    return free_b < min_headroom


def pause_malloc_graph_ctx(sync: bool = False):
    """Return ComfyUI's pause_malloc_graph context manager when active, else nullcontext.

    Prevents ComfyUI v0.46+ aimdo/malloc_graph from recording auxiliary Finback
    metric/cache buffers as graph breaks or rogue allocations. If `comfy.model_prefetch`
    is not yet loaded in `sys.modules`, no malloc_graph can be active so avoid importing it.
    """
    mp = sys.modules.get("comfy.model_prefetch")
    if mp is not None:
        fn = getattr(mp, "pause_malloc_graph", None)
        if fn is not None:
            try:
                return fn(sync=sync)
            except Exception:
                pass
    return contextlib.nullcontext()


def is_cuda_graph_capturing(device: Optional[torch.device] = None) -> bool:
    if not torch.cuda.is_available():
        return False
    if device is not None and device.type != "cuda":
        return False
    try:
        if device is not None:
            with torch.cuda.device(device):
                return bool(torch.cuda.is_current_stream_capturing())
        return bool(torch.cuda.is_current_stream_capturing())
    except Exception:
        return False


def infer_model_device(model_patcher) -> Optional[torch.device]:
    """Infer target execution device directly from `model_patcher` without forcing CUDA spin-up on CPU models."""
    if model_patcher is None:
        return None
    ld = getattr(model_patcher, "load_device", None)
    if isinstance(ld, torch.device):
        return ld
    dm = getattr(getattr(model_patcher, "model", None), "diffusion_model", None)
    if dm is not None:
        try:
            for p in dm.parameters():
                return p.device
        except Exception:
            pass
    return None


def estimate_model_size_bytes(model_patcher) -> int:
    try:
        if hasattr(model_patcher, "model_size"):
            return int(model_patcher.model_size())
    except Exception:
        pass
    try:
        net = model_patcher.model.diffusion_model
        return sum(p.numel() * p.element_size() for p in net.parameters())
    except Exception:
        return 0


def safe_log(verbose: bool, msg: str, *args) -> None:
    if verbose:
        logging.info("[Finback] " + msg, *args)
    else:
        logging.debug("[Finback] " + msg, *args)

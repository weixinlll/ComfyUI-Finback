"""Bounded, read-only page hints for the disk-backed H3 text encoder."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import ctypes
from ctypes import wintypes
import logging
import sys

import torch
import comfy.model_management as mm
from comfy_api.latest import io

from .compatibility import nvidia_device


MIB = 1 << 20


class MemoryStatus(ctypes.Structure):
    _fields_ = [("length", wintypes.DWORD), ("load", wintypes.DWORD)] + [
        (field, ctypes.c_ulonglong) for field in (
            "total", "available", "commit", "commit_free", "virtual", "virtual_free", "extra")]


class Region(ctypes.Structure):
    _fields_ = [("address", ctypes.c_void_p), ("length", ctypes.c_size_t)]


class PageReader:
    def __init__(self):
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        self.process = kernel.GetCurrentProcess()
        self.memory = kernel.GlobalMemoryStatusEx
        self.memory.argtypes = [ctypes.POINTER(MemoryStatus)]
        self.memory.restype = wintypes.BOOL
        self.hint = kernel.PrefetchVirtualMemory
        self.hint.argtypes = [wintypes.HANDLE, ctypes.c_size_t, ctypes.POINTER(Region), wintypes.ULONG]
        self.hint.restype = wintypes.BOOL

    def read(self, weights):
        size = sum(w.nbytes for w in weights)
        status = MemoryStatus()
        status.length = ctypes.sizeof(status)
        if not self.memory(ctypes.byref(status)) or status.available < size + 1800*MIB:
            return 0
        if status.commit_free < 3072*MIB or mm.processing_interrupted():
            return 0
        regions = (Region * len(weights))(*(Region(w.data_ptr(), w.nbytes) for w in weights))
        return size if self.hint(self.process, len(weights), regions, 0) else 0


def mapped_weights(layer):
    tensors = {}
    for param in layer.parameters():
        raw = getattr(param, "_qdata", None)
        if raw is None or raw.device.type != "cpu" or not raw.is_contiguous() or raw.nbytes < MIB:
            continue
        if getattr(raw.untyped_storage(), "_comfy_tensor_mmap_refs", None):
            tensors[raw.data_ptr()] = raw
    # Hold the tensors, including their file mappings, until the worker has joined.
    return [tensors[key] for key in sorted(tensors)]


def encoder_layers(clip):
    if sys.platform != "win32" or not nvidia_device(clip.patcher.load_device):
        return None
    from comfy.text_encoders.minimax import MiniMaxH3TEModel

    patcher = clip.patcher
    encoder = clip.cond_stage_model
    if not isinstance(encoder, MiniMaxH3TEModel):
        return None
    if not patcher.is_dynamic() or not patcher.fast_disk or patcher.patches:
        return None
    device = torch.cuda.get_device_properties(patcher.load_device)
    if device.major != 12 or not 7.5 <= device.total_memory / 2**30 <= 8.5:
        return None
    layers = encoder.qwen3vl_32b.transformer.model.layers
    if len(layers) != 50 or any(layer._forward_pre_hooks for layer in layers):
        return None
    if any(getattr(layer.mlp.down_proj, "quant_format", None) != "nvfp4" for layer in layers):
        return None
    return layers


class Lookahead:
    def __init__(self, layers):
        self.reader = PageReader()
        self.targets = {layer:mapped_weights(target) for layer, target in zip(layers, list(layers)[1:])}
        self.pending = None
        self.sent = 0
        self.disabled = False

    def collect(self):
        if self.pending is not None:
            try:
                self.sent += self.pending.result()
            except Exception:
                self.disabled = True
                logging.info("[Finback] Stopped H3 page hints", exc_info=True)
            self.pending = None

    def before(self, layer, args):
        if self.disabled or (self.pending is not None and not self.pending.done()):
            return
        self.collect()
        if self.disabled:
            return
        try:
            self.pending = self.pool.submit(self.reader.read, self.targets[layer])
        except RuntimeError:
            self.disabled = True

    def install(self, stack):
        if any(not 200*MIB <= sum(w.nbytes for w in group) <= 256*MIB
               for group in self.targets.values()):
            return
        self.pool = stack.enter_context(ThreadPoolExecutor(max_workers=1))
        stack.callback(self.collect)
        for layer in self.targets:
            stack.callback(layer.register_forward_pre_hook(self.before).remove)


def encode_ahead(clip, encode):
    plan = None
    with ExitStack() as stack:
        try:
            layers = encoder_layers(clip)
            if layers is not None:
                plan = Lookahead(layers)
                plan.install(stack)
        except (ImportError, AttributeError, TypeError, RuntimeError, OSError, ValueError):
            stack.close()
            logging.info("[Finback] H3 page hints unavailable")
        output = encode()
    sent = plan.sent if plan else 0
    status = f"H3 文本 · 已提示预读 {sent/MIB:.1f} MiB" if sent else "H3 文本 · 原生编码"
    logging.info("[Finback] %s", status)
    output.ui = {**(output.ui or {}), "finback_auto": [status]}
    return output


class FinbackH3Keyframe(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        from comfy_extras.nodes_minimax_h3 import MiniMaxH3ImageToVideo

        schema = MiniMaxH3ImageToVideo.define_schema()
        schema.node_id = "FinbackH3Keyframe"
        schema.display_name = "Finback H3 Keyframe"
        schema.category = "Finback/internal"
        schema.is_dev_only = True
        return schema

    @classmethod
    def execute(cls, clip, **inputs):
        from comfy_extras.nodes_minimax_h3 import MiniMaxH3ImageToVideo

        return encode_ahead(clip, lambda: MiniMaxH3ImageToVideo.execute(clip=clip, **inputs))


class FinbackH3Reference(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        from comfy_extras.nodes_minimax_h3 import MiniMaxH3ReferenceToVideo

        schema = MiniMaxH3ReferenceToVideo.define_schema()
        schema.node_id = "FinbackH3Reference"
        schema.display_name = "Finback H3 Reference"
        schema.category = "Finback/internal"
        schema.is_dev_only = True
        return schema

    @classmethod
    def execute(cls, clip, **inputs):
        from comfy_extras.nodes_minimax_h3 import MiniMaxH3ReferenceToVideo

        return encode_ahead(clip, lambda: MiniMaxH3ReferenceToVideo.execute(clip=clip, **inputs))


class FinbackH3Text(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="FinbackH3Text", category="Finback/internal", is_dev_only=True,
            inputs=[io.Clip.Input("clip"), io.String.Input("text", multiline=True)],
            outputs=[io.Conditioning.Output()],
        )

    @classmethod
    def execute(cls, clip, text):
        from nodes import CLIPTextEncode

        return encode_ahead(clip, lambda: io.NodeOutput(*CLIPTextEncode().encode(clip, text)))

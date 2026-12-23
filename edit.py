"""Opt-in Qwen condition reuse. Keep the VAE and resizing in the host."""
import hashlib
import json
import logging
from pathlib import Path

import torch
import folder_paths
from comfy.cli_args import args
from comfy_api.latest import io
from safetensors import SafetensorError

from .auto import FinbackAutoEdit, encoder_info
from .prompt import encoder_cache_path, pending, read_entry, write_tensors

CACHE_ERRORS = (OSError, ValueError, TypeError, KeyError, RuntimeError, AttributeError, SafetensorError)


def authorized(name):
    if args.multi_user or args.listen not in ("127.0.0.1", "::1", "localhost") or args.enable_cors_header is not None:
        return False
    settings = Path(folder_paths.get_public_user_directory("default")) / "comfy.settings.json"
    return json.loads(settings.read_bytes()).get(name) is True


def edit_path(graph, node_id, prompt, image, resolution, negative_prompt=None):
    paired = negative_prompt is not None
    setting = "Finback.Local.EditPair" if paired else "Finback.Local.Edit"
    if not authorized(setting) or image.device.type != "cpu" or image.dtype != torch.float32:
        return None
    if image.ndim != 4 or image.shape[0] != 1 or image.nbytes > 64 * 1024**2:
        return None
    inputs = graph.get_node(node_id)["inputs"]
    for field, kind in (("image", "LoadImage"), ("vae", "VAELoader")):
        source, index = inputs[field]
        if index != 0 or graph.get_node(source)["class_type"] != kind:
            return None
    fields = {"prompt": prompt, "resolution": resolution}
    if paired:
        if not isinstance(negative_prompt, str) or "embedding:" in negative_prompt.lower():
            return None
        fields["negative_prompt"] = negative_prompt
    base = encoder_cache_path(graph, inputs["clip"], "FinbackAutoText", fields, automatic=True)
    if base is None:
        return None
    identity = ["edit-pair-v1" if paired else "edit-v1", base.stem, list(image.shape)]
    key = hashlib.sha256(json.dumps(identity).encode())
    key.update(memoryview(image.contiguous().numpy()).cast("B"))
    return base.parent.parent / "edits" / (key.hexdigest() + ".safetensors")


def edit_tensors(conditioning):
    if len(conditioning) != 1:
        return
    value, meta = conditioning[0]
    if set(meta) != {"pooled_output", "image_slots", "reference_latents"} or meta["pooled_output"] is not None:
        return
    slots = meta["image_slots"]
    if len(slots) != 1 or not isinstance(slots[0], int):
        return
    return {"conditioning": value, "image_slots": torch.tensor(slots, dtype=torch.int64)}


def store_edit(path, positive, negative=None):
    tensors = edit_tensors(positive)
    if not tensors:
        return
    if negative is not None:
        other = edit_tensors(negative)
        if not other:
            return
        tensors.update({"negative_" + key: tensor for key, tensor in other.items()})
    write_tensors(path, tensors)


def validate_edit(conditioning):
    value, meta = conditioning[0]
    if set(meta) != {"image_slots", "pooled_output"}:
        raise ValueError("Unexpected edit fields")
    slots = meta["image_slots"]
    if value.ndim != 3 or value.size(0) != 1 or value.size(2) != 4096 or not value.is_floating_point():
        raise ValueError("Incompatible Qwen tensor")
    if slots.shape != (1,) or slots.dtype != torch.int64 or not 0 <= slots.item() <= value.size(1):
        raise ValueError("Invalid reference slot")
    meta["image_slots"] = slots.tolist()
    return conditioning


def read_edit(path, paired=False):
    positive, latent = read_entry(path)
    if latent is not None:
        raise ValueError("Unexpected latent")
    if not paired:
        return validate_edit(positive)
    meta = positive[0][1]
    negative = [[meta.pop("negative_conditioning"),
                 {"image_slots": meta.pop("negative_image_slots"), "pooled_output": None}]]
    return validate_edit(positive), validate_edit(negative)


class SavedConditions:
    """The host consumes positive then negative and attaches fresh reference latents."""
    def __init__(self, positive, negative=None):
        self.outputs = iter((positive, negative if negative is not None else []))

    def tokenize(self, text, **options):
        return None

    def encode_from_tokens_scheduled(self, tokens, **options):
        return next(self.outputs)


class _LocalEdit(io.ComfyNode):
    paired = False

    @classmethod
    def define_schema(cls):
        outputs = [io.Conditioning.Output()]
        if cls.paired:
            outputs.append(io.Conditioning.Output())
        return io.Schema(
            node_id="FinbackLocalEditPair" if cls.paired else "FinbackLocalEdit",
            category="Finback/internal", is_dev_only=True,
            inputs=[io.Clip.Input("clip", lazy=True), io.String.Input("prompt", multiline=True),
                    io.Image.Input("image"), io.Vae.Input("vae"),
                    io.Int.Input("resolution", default=1024, min=0, max=4096, step=32),
                    io.String.Input("negative_prompt", optional=True, default="", multiline=True)],
            outputs=[*outputs, io.Latent.Output()],
            hidden=[io.Hidden.dynprompt, io.Hidden.unique_id],
        )

    @classmethod
    def check_lazy_status(cls, prompt, image, vae, resolution, negative_prompt="", clip=None):
        if clip is not None:
            return []
        graph, node_id = cls.hidden.dynprompt, cls.hidden.unique_id
        try:
            path = edit_path(graph, node_id, prompt, image, resolution, negative_prompt if cls.paired else None)
            if path and path.is_file():
                pending.setdefault(graph, {})[node_id] = read_edit(path, cls.paired)
                return []
        except CACHE_ERRORS:
            logging.info("[Finback] Edit requires fresh encoding")
        return ["clip"]

    @classmethod
    def execute(cls, prompt, image, vae, resolution, negative_prompt="", clip=None):
        from comfy_extras.nodes_qwen import TextEncodeQwenImage21
        graph, node_id = cls.hidden.dynprompt, cls.hidden.unique_id
        cached = pending.get(graph, {}).pop(node_id, None)
        if cached is not None:
            saved = SavedConditions(*cached) if cls.paired else SavedConditions(cached)
            result = TextEncodeQwenImage21.execute(saved, prompt, negative_prompt, vae=vae,
                                                  resolution=resolution, images={"image_1": image})
            logging.info("[Finback] Reused edit conditioning")
            ui = {"finback_auto": ["已复用图文条件，本次重新编码参考图潜变量"]}
            if cls.paired:
                return io.NodeOutput(result[0], result[1], result[2], ui=ui)
            return io.NodeOutput(result[0], result[2], ui=ui)
        if cls.paired:
            result = TextEncodeQwenImage21.execute(clip, prompt, negative_prompt, vae=vae,
                                                  resolution=resolution, images={"image_1": image})
        else:
            result = FinbackAutoEdit.execute(clip, prompt, image, vae, resolution, negative_prompt)
        try:
            if encoder_info(clip):
                path = edit_path(graph, node_id, prompt, image, resolution, negative_prompt if cls.paired else None)
                if path:
                    store_edit(path, result[0], result[1] if cls.paired else None)
        except CACHE_ERRORS:
            logging.info("[Finback] Skipped edit feature storage")
        if cls.paired:
            return io.NodeOutput(result[0], result[1], result[2], ui={"finback_auto": ["本次执行正负图文编码"]})
        return result


# Each node needs its own host schema cache because their output slots differ.
class FinbackLocalEdit(_LocalEdit):
    paired = False


class FinbackLocalEditPair(_LocalEdit):
    paired = True


def text_pair_path(graph, node_id, prompt, negative_prompt):
    if not authorized("Finback.Local.TextPair") or "embedding:" in negative_prompt.lower():
        return None
    inputs = graph.get_node(node_id)["inputs"]
    if inputs["prompt"] != prompt or inputs["negative_prompt"] != negative_prompt:
        return None
    fields = {"prompt": prompt, "negative_prompt": negative_prompt}
    base = encoder_cache_path(graph, inputs["clip"], "FinbackAutoText", fields, automatic=True)
    if base:
        key = hashlib.sha256(("text-pair-v1:" + base.stem).encode()).hexdigest()
        return base.with_name(key + ".safetensors")


def text_pair_tensors(positive, negative):
    tensors = {}
    for name, condition in (("conditioning", positive), ("negative", negative)):
        if len(condition) != 1:
            return None
        value, meta = condition[0]
        if meta != {"pooled_output": None} or value.ndim != 3 or value.shape[0] != 1:
            return None
        if value.shape[2] != 4096 or not value.is_floating_point():
            return None
        tensors[name] = value
    return tensors


class FinbackLocalTextPair(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="FinbackLocalTextPair", category="Finback/internal", is_dev_only=True,
            inputs=[io.Clip.Input("clip", lazy=True), io.String.Input("prompt", multiline=True),
                    io.String.Input("negative_prompt", multiline=True)],
            outputs=[io.Conditioning.Output(), io.Conditioning.Output()],
            hidden=[io.Hidden.dynprompt, io.Hidden.unique_id],
        )

    @classmethod
    def check_lazy_status(cls, prompt, negative_prompt, clip=None):
        if clip is not None:
            return []
        graph, node_id = cls.hidden.dynprompt, cls.hidden.unique_id
        try:
            path = text_pair_path(graph, node_id, prompt, negative_prompt)
            if path and path.is_file():
                positive, latent = read_entry(path)
                negative = [[positive[0][1].pop("negative"), {"pooled_output": None}]]
                if latent is None and text_pair_tensors(positive, negative):
                    pending.setdefault(graph, {})[node_id] = (positive, negative)
                    return []
        except CACHE_ERRORS:
            logging.info("[Finback] Text pair requires fresh encoding")
        return ["clip"]

    @classmethod
    def execute(cls, prompt, negative_prompt, clip=None):
        from comfy_extras.nodes_qwen import TextEncodeQwenImage21
        graph, node_id = cls.hidden.dynprompt, cls.hidden.unique_id
        hit = pending.get(graph, {}).pop(node_id, None)
        if hit is not None:
            logging.info("[Finback] Reused text pair")
            return io.NodeOutput(*hit, ui={"finback_auto": ["已从本机复用正负文本条件"]})
        result = TextEncodeQwenImage21.execute(clip, prompt, negative_prompt, resolution=32)
        try:
            path = text_pair_path(graph, node_id, prompt, negative_prompt)
            if path and encoder_info(clip):
                tensors = text_pair_tensors(result[0], result[1])
                if tensors:
                    write_tensors(path, tensors)
        except CACHE_ERRORS:
            logging.info("[Finback] Skipped text pair storage")
        return io.NodeOutput(result[0], result[1], ui={"finback_auto": ["本次执行正负文本编码"]})

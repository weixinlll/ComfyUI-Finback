"""Opt-in cross-session cache for MOSS, MiniMax and Qwen Image 2.1 text conditioning."""
import hashlib
import json
import logging
import os
from pathlib import Path
import tempfile
import weakref

import torch
from safetensors import SafetensorError, safe_open
from safetensors.torch import save_file

import comfy.model_management
from comfy_api.latest import io
import comfyui_version
import folder_paths


LIMIT = 64 * 1024**2
# A lazy evaluation and its execute call use distinct node classes, but share
# the same dynamic prompt. Keep each hit alive only until the consumer runs.
pending = weakref.WeakKeyDictionary()


def cache_path(graph, node_id):
    links = graph.get_node(node_id)["inputs"]
    source, slot = links["conditioning"]
    encoder = graph.get_node(source)
    kind = encoder["class_type"]
    fields = dict(encoder["inputs"])
    if slot != 0 or kind not in ("CLIPTextEncode", "MiniMaxH3ImageConditioning", "TextEncodeQwenImage21"):
        return None
    if "latent" in links and (kind != "MiniMaxH3ImageConditioning" or links["latent"] != [source, 1]):
        return None
    clip, slot = fields.pop("clip")
    loader = graph.get_node(clip)
    args = loader["inputs"]
    if slot != 0 or loader["class_type"] != "CLIPLoader":
        return None
    if kind == "TextEncodeQwenImage21":
        # Positive output, literal text only. Even a VAE-only edit path must bypass the cache.
        if args.get("type") != "qwen_image" or fields.keys() - {"prompt", "negative_prompt", "resolution"}:
            return None
    elif args.get("type") not in ("moss_image", "minimax"):
        return None
    if any(isinstance(v, (list, dict)) for v in (*fields.values(), *args.values())):
        return None
    text = fields.get("text", fields.get("prompt"))
    if not isinstance(text, str) or "embedding:" in text.lower():
        return None
    path = Path(folder_paths.get_full_path_or_raise("text_encoders", args["clip_name"])).resolve()
    stat = path.stat()
    stamp = [str(path), stat.st_size, stat.st_mtime_ns, stat.st_ino]
    key = [1, comfyui_version.__version__, torch.__version__, stamp, args, kind, fields, "latent" in links]
    name = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()
    return Path(folder_paths.get_system_user_directory("finback")) / "prompts" / (name + ".safetensors")


def read_entry(path):
    with safe_open(str(path), framework="pt", device="cpu") as data:
        if (data.metadata() or {}).get("key") != path.stem or "conditioning" not in data.keys():
            raise ValueError("Wrong prompt cache key")
        tensors = {key: data.get_tensor(key) for key in data.keys()}
    value = tensors.pop("conditioning")
    samples = tensors.pop("samples", None)
    latent = None
    if samples is not None:
        latent = {"samples": samples.to(comfy.model_management.intermediate_device())}
    return [[value, dict(tensors, pooled_output=None)]], latent


def write_entry(path, conditioning, latent):
    if len(conditioning) != 1:
        return
    value, meta = conditioning[0]
    if "pooled_output" not in meta or meta["pooled_output"] is not None:
        return
    tensors = {k: v for k, v in meta.items() if k != "pooled_output"}
    if set(tensors) - {"minimax_token_tags", "attention_mask"}:
        return
    tensors["conditioning"] = value
    if latent is not None:
        if set(latent) != {"samples"}:
            return
        tensors["samples"] = latent["samples"]
    if any(not torch.is_tensor(t) for t in tensors.values()) or sum(t.nbytes for t in tensors.values()) > LIMIT // 4:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as file:
        stage = Path(file.name)
    try:
        save_file({k: t.detach().cpu().contiguous() for k, t in tensors.items()}, str(stage), metadata={"key":path.stem})
        os.replace(stage, path)
    finally:
        stage.unlink(missing_ok=True)
    total = 0
    for item in sorted(path.parent.glob("*.safetensors"), key=lambda p: p.stat().st_mtime_ns, reverse=True):
        if len(item.stem) == 64 and all(c in "0123456789abcdef" for c in item.stem):
            total += item.stat().st_size
            if total > LIMIT:
                item.unlink(missing_ok=True)


class FinbackPromptCache(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="FinbackPromptCache", category="Finback", display_name="Finback · 复用文本条件",
            description="跨重启复用 MOSS、MiniMax 和 Qwen Image 2.1 的纯文本编码。连接原始 CLIPLoader 和文本编码节点。Qwen 连接正向输出，H3 Image 同时接入空潜空间。缓存上限 64 MiB。",
            inputs=[io.Conditioning.Input("conditioning", lazy=True), io.Latent.Input("latent", optional=True, lazy=True)],
            outputs=[io.Conditioning.Output(), io.Latent.Output()],
            hidden=[io.Hidden.dynprompt, io.Hidden.unique_id],
        )

    @classmethod
    def check_lazy_status(cls, conditioning=None, latent=None):
        graph, node_id = cls.hidden.dynprompt, cls.hidden.unique_id
        links = graph.get_node(node_id)["inputs"]
        missing = [name for name, obj in (("conditioning", conditioning), ("latent", latent))
                   if name in links and obj is None]
        if conditioning is None:
            try:
                path = cache_path(graph, node_id)
                if path and path.is_file():
                    pending.setdefault(graph, {})[node_id] = read_entry(path)
                    return []
            except (OSError, ValueError, SafetensorError, RuntimeError) as err:
                logging.warning("[Finback] Re-encoding prompt after cache read failure: %s", err)
        return missing

    @classmethod
    def execute(cls, conditioning=None, latent=None):
        graph, node_id = cls.hidden.dynprompt, cls.hidden.unique_id
        hit = pending.get(graph, {}).pop(node_id, None)
        if hit is not None:
            logging.info("[Finback] Reused text conditioning for node %s", node_id)
            return io.NodeOutput(*hit)
        try:
            path = cache_path(graph, node_id)
            if path:
                write_entry(path, conditioning, latent)
        except (OSError, ValueError, SafetensorError, RuntimeError) as err:
            logging.warning("[Finback] Skipped prompt cache write: %s", err)
        return io.NodeOutput(conditioning, latent)

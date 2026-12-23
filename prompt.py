"""Opt-in cross-session cache for MOSS, MiniMax, Anima and Qwen Image 2.1 text conditioning."""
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

from .compatibility import nvidia_device


LIMIT = 64 * 1024**2


class FinbackPromptPair(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="FinbackPromptPair",
            display_name="Finback · 双提示串行出图",
            category="Finback",
            description="将两个提示词依次编码，再按列表逐张采样。文本接正向编码器，种子接采样器。第二张种子加一。空潜空间批量设为 1。",
            inputs=[
                io.String.Input("first", display_name="第一张", multiline=True),
                io.String.Input("second", display_name="第二张", multiline=True),
                io.Int.Input("seed", display_name="首张种子", default=0, min=0,
                             max=0xffffffffffffffff, control_after_generate=True),
            ],
            outputs=[
                io.String.Output(display_name="正向提示词", is_output_list=True),
                io.Int.Output(display_name="种子", is_output_list=True),
            ],
        )

    @classmethod
    def execute(cls, first, second, seed):
        return io.NodeOutput([first, second], [seed, (seed + 1) % (1 << 64)])


# A lazy evaluation and its execute call use distinct node classes, but share
# the same dynamic prompt. Keep each hit alive only until the consumer runs.
pending = weakref.WeakKeyDictionary()


def cache_path(graph, node_id):
    links = graph.get_node(node_id)["inputs"]
    source, slot = links["conditioning"]
    encoder = graph.get_node(source)
    kind = encoder["class_type"]
    fields = dict(encoder["inputs"])
    automatic = graph.get_node(node_id)["class_type"] == "FinbackAutoLocal"
    if automatic:
        from comfy.cli_args import args
        if args.multi_user or kind not in ("CLIPTextEncode", "FinbackH3Text", "FinbackAutoText"):
            return None
    elif kind not in ("CLIPTextEncode", "MiniMaxH3ImageConditioning", "TextEncodeQwenImage21"):
        return None
    if slot != 0:
        return None
    if "latent" in links:
        latent_slot = {"MiniMaxH3ImageConditioning": 1, "TextEncodeQwenImage21": 2}.get(kind)
        if latent_slot is None or links["latent"] != [source, latent_slot]:
            return None
    clip_link = fields.pop("clip")
    return encoder_cache_path(graph, clip_link, kind, fields, "latent" in links, automatic)


def anima_encoder(path):
    if path.suffix.lower() != ".safetensors":
        return False
    with safe_open(str(path), framework="pt", device="cpu") as data:
        norm = "model.layers.0.post_attention_layernorm.weight"
        qnorm = "model.layers.0.self_attn.q_norm.weight"
        keys = set(data.keys())
        return (norm in keys and qnorm in keys and data.get_slice(norm).get_shape() == [1024]
                and data.get_slice(qnorm).get_shape() == [128])


def encoder_cache_path(graph, clip_link, kind, fields, has_latent=False, automatic=False):
    clip, slot = clip_link
    loader = graph.get_node(clip)
    args = loader["inputs"]
    if slot != 0 or loader["class_type"] != "CLIPLoader":
        return None
    if kind == "FinbackH3Text":
        if not automatic or args.get("type") != "minimax" or set(fields) != {"text"}:
            return None
        # Page hints only change read timing. Reuse existing native H3 entries.
        kind = "CLIPTextEncode"
    if kind in ("TextEncodeQwenImage21", "FinbackAutoText"):
        # Positive output, literal text only. Even a VAE-only edit path must bypass the cache.
        if args.get("type") != "qwen_image" or fields.keys() - {"prompt", "negative_prompt", "resolution"}:
            return None
    elif args.get("type") == "stable_diffusion":
        if not automatic or kind != "CLIPTextEncode" or set(fields) != {"text"}:
            return None
    elif args.get("type") not in ("moss_image", "minimax"):
        return None
    if any(isinstance(v, (list, dict)) for v in (*fields.values(), *args.values())):
        return None
    text = fields.get("text", fields.get("prompt"))
    if not isinstance(text, str) or "embedding:" in text.lower():
        return None
    path = Path(folder_paths.get_full_path_or_raise("text_encoders", args["clip_name"])).resolve()
    if args.get("type") == "stable_diffusion" and not anima_encoder(path):
        return None
    stat = path.stat()
    stamp = [str(path), stat.st_size, stat.st_mtime_ns, stat.st_ino]
    key = [1, comfyui_version.__version__, torch.__version__, stamp, args, kind, fields, has_latent]
    if automatic:
        from comfy.cli_args import args as config
        device = comfy.model_management.get_torch_device()
        if not nvidia_device(device):
            return None
        flags = {k: v for k, v in vars(config).items() if
                 k.endswith("_text_enc") or "attention" in k or k in
                 ("force_fp16", "force_fp32", "deterministic", "fp16_intermediates")}
        key.extend(["local-v1", torch.cuda.get_device_name(device), torch.version.cuda,
                    sorted(str(x) for x in (config.fast or [])), flags])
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
    if set(tensors) - {"minimax_token_tags", "attention_mask", "t5xxl_ids", "t5xxl_weights"}:
        return
    tensors["conditioning"] = value
    if latent is not None:
        if set(latent) != {"samples"}:
            return
        tensors["samples"] = latent["samples"]
    write_tensors(path, tensors)


def write_tensors(path, tensors):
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
            description="跨重启复用 MOSS、MiniMax 和 Qwen Image 2.1 的纯文本编码。连接原始 CLIPLoader 和文本编码节点。Qwen 和 H3 Image 同时接入正向条件与空潜空间。缓存上限 64 MiB。",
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
                    hit = read_entry(path)
                    if ("latent" in links) != (hit[1] is not None):
                        raise ValueError("Prompt cache latent does not match the graph")
                    pending.setdefault(graph, {})[node_id] = hit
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
            return io.NodeOutput(*hit, ui={"finback_auto": ["已从本机复用文本条件"]})
        try:
            path = cache_path(graph, node_id)
            if path:
                write_entry(path, conditioning, latent)
        except (OSError, ValueError, SafetensorError, RuntimeError) as err:
            logging.warning("[Finback] Skipped prompt cache write: %s", err)
        return io.NodeOutput(conditioning, latent, ui={"finback_auto": ["文本条件沿用工作流输入"]})


class FinbackAutoLocal(FinbackPromptCache):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="FinbackAutoLocal", category="Finback/internal", is_dev_only=True,
            inputs=[io.Conditioning.Input("conditioning", lazy=True)],
            outputs=[io.Conditioning.Output(), io.Latent.Output()],
            hidden=[io.Hidden.dynprompt, io.Hidden.unique_id],
        )


class FinbackQwenPositive(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="FinbackQwenPositive", category="Finback", display_name="Finback · Qwen 2.1 正向文生图",
            description="仅适用于 Qwen Image 2.1 纯文生图和 BasicGuider。正向条件接引导器，空潜空间接采样器。开启本机缓存后可跨重启和分辨率复用文本。",
            inputs=[
                io.Clip.Input("clip", lazy=True),
                io.String.Input("prompt", multiline=True, dynamic_prompts=True),
                io.Int.Input("resolution", default=1024, min=32, max=4096, step=32),
                io.Boolean.Input("cache", default=False),
            ],
            outputs=[io.Conditioning.Output(display_name="positive"), io.Latent.Output(display_name="latent")],
            hidden=[io.Hidden.dynprompt, io.Hidden.unique_id],
        )

    @classmethod
    def _path(cls, prompt):
        graph = cls.hidden.dynprompt
        link = graph.get_node(cls.hidden.unique_id)["inputs"]["clip"]
        # Resolution only affects the empty latent generated after encoding.
        fields = {"prompt": prompt, "negative_prompt": ""}
        return encoder_cache_path(graph, link, "TextEncodeQwenImage21", fields)

    @classmethod
    def check_lazy_status(cls, prompt, resolution, cache, clip=None):
        if clip is not None:
            return []
        if cache:
            try:
                path = cls._path(prompt)
                if path and path.is_file():
                    conditioning, latent = read_entry(path)
                    if latent is None:
                        pending.setdefault(cls.hidden.dynprompt, {})[cls.hidden.unique_id] = conditioning
                        return []
            except (OSError, ValueError, SafetensorError, RuntimeError) as err:
                logging.warning("[Finback] Re-encoding Qwen prompt: %s", err)
        return ["clip"]

    @classmethod
    def execute(cls, prompt, resolution, cache, clip=None):
        conditioning = pending.get(cls.hidden.dynprompt, {}).pop(cls.hidden.unique_id, None)
        if conditioning is None:
            tokens = clip.tokenize(prompt, images=[], keep_vision=True, prevent_empty_text=True)
            conditioning = clip.encode_from_tokens_scheduled(tokens)
            if cache:
                try:
                    path = cls._path(prompt)
                    if path:
                        write_entry(path, conditioning, None)
                except (OSError, ValueError, SafetensorError, RuntimeError) as err:
                    logging.warning("[Finback] Skipped Qwen prompt write: %s", err)
        else:
            logging.info("[Finback] Reused Qwen text for node %s", cls.hidden.unique_id)
        side = resolution // 16
        samples = torch.zeros((1, 64, side, side), device=comfy.model_management.intermediate_device())
        return io.NodeOutput(conditioning, {"samples": samples})


def pair_entries(graph, node_id):
    links = graph.get_node(node_id)["inputs"]
    entries = {}
    for name in ("first", "second", "negative"):
        text = links[name]
        if not isinstance(text, str) or text in entries:
            continue
        path = None
        value = None
        try:
            path = encoder_cache_path(graph, links["clip"], "CLIPTextEncode", {"text": text})
            if path and path.is_file():
                value, _ = read_entry(path)
        except (OSError, ValueError, SafetensorError, RuntimeError) as err:
            logging.warning("[Finback] Re-encoding pair input after cache read failure: %s", err)
        entries[text] = (path, value)
    return entries


class FinbackCachedPair(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="FinbackCachedPair", display_name="Finback · 双提示本机复用",
            category="Finback",
            description="两条正向提示共用一条负向提示。MOSS 原始 CLIPLoader 的静态文本编码保存到本机，换种子或重启可复用。空潜空间批量设为 1。",
            inputs=[
                io.Clip.Input("clip", lazy=True),
                io.String.Input("first", display_name="第一张", multiline=True),
                io.String.Input("second", display_name="第二张", multiline=True),
                io.String.Input("negative", display_name="共用负向", multiline=True, default=""),
                io.Int.Input("seed", display_name="首张种子", default=0, min=0,
                             max=0xffffffffffffffff, control_after_generate=True),
            ],
            outputs=[
                io.Conditioning.Output(display_name="正向条件", is_output_list=True),
                io.Conditioning.Output(display_name="负向条件"),
                io.Int.Output(display_name="种子", is_output_list=True),
            ],
            hidden=[io.Hidden.dynprompt, io.Hidden.unique_id],
        )

    @classmethod
    def check_lazy_status(cls, first, second, negative, seed, clip=None):
        if clip is not None:
            return []
        graph, node_id = cls.hidden.dynprompt, cls.hidden.unique_id
        entries = pair_entries(graph, node_id)
        pending.setdefault(graph, {})[node_id] = entries
        if any(entries.get(text, (None, None))[1] is None for text in (first, second, negative)):
            return ["clip"]
        return []

    @classmethod
    def execute(cls, first, second, negative, seed, clip=None):
        from nodes import CLIPTextEncode
        graph, node_id = cls.hidden.dynprompt, cls.hidden.unique_id
        entries = pending.get(graph, {}).pop(node_id, None)
        if entries is None:
            entries = pair_entries(graph, node_id)
        encoded = {}
        hits = 0
        for text in dict.fromkeys((first, second, negative)):
            path, value = entries.get(text, (None, None))
            if value is None:
                value, = CLIPTextEncode().encode(clip, text)
                if path:
                    try:
                        write_entry(path, value, None)
                    except (OSError, ValueError, SafetensorError, RuntimeError) as err:
                        logging.warning("[Finback] Skipped pair cache write: %s", err)
            else:
                hits += 1
            encoded[text] = value
        logging.info("[Finback] Pair cache hits: %d/%d", hits, len(encoded))
        return io.NodeOutput([encoded[first], encoded[second]], encoded[negative],
                             [seed, (seed + 1) % (1 << 64)])

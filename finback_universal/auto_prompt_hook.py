"""Backend zero-wire prompt-graph auto-injector for ComfyUI-Finback.

Hooks `PromptServer.instance.add_on_prompt_handler` on the Python server side so that
100% of workflows are accelerated out-of-the-box with ZERO manual node wiring:
  - Works even if the user restarts ComfyUI without refreshing an already-open browser tab.
  - Works across ComfyUI Desktop, modern Vue Frontend (v1.x+), legacy LiteGraph UI,
    Subgraphs, and external API clients (Krita AI Diffusion, Photoshop, SwarmUI, bots).
  - Inspects live ComfyUI node schemas (`NODE_CLASS_MAPPINGS` / V3 `GET_SCHEMA`) to detect
    EVERY terminal `MODEL` consumer (`KSampler`, `CFGGuider`, `BasicGuider`, `SamplerCustom`,
    `UltimateSDUpscale`, `FaceDetailer`, `ToBasicPipe`, custom video samplers, etc.).
  - Idempotent with `web/lib/rewriter.js`: never double-injects when the frontend rewriter
    or a manual `Finback*` node has already patched an upstream `MODEL` wire.
  - Exposes `GET/POST /finback/preset` so the floating UI toggle stays 100% synchronized
    with the backend default preset (`balanced` | `fast` | `exact` | `off`).
"""
from __future__ import annotations

import copy
import logging
import re
from typing import Any, Dict, List, Optional, Set, Tuple

EXACT_SAMPLER_GUIDER_TYPES: Set[str] = {
    "KSampler",
    "KSamplerAdvanced",
    "SamplerCustom",
    "CFGGuider",
    "BasicGuider",
    "DualCFGGuider",
    "PerpNegGuider",
    "UltimateSDUpscale",
    "UltimateSDUpscaleNoUpscale",
    "UltimateSDUpscaleCustomSample",
    "FaceDetailer",
    "DetailerForEach",
    "DetailerForEachDebug",
    "ToBasicPipe",
}

CONSUMER_OUTPUT_TYPES: Set[str] = {
    "LATENT",
    "IMAGE",
    "GUIDER",
    "BASIC_PIPE",
    "DETAILER_PIPE",
    "PIPE_LINE",
    "VIDEO",
}

FINBACK_MODEL_PATCH_TYPES: Set[str] = {
    "FinbackAutoAccelerate",
    "FinbackAccelerator",
    "FinbackExactAttention",
    "FinbackBlockReuse",
    "FinbackCFGAccel",
    "FinbackSigmaThinning",
    "FinbackAutoMoss",
    "FinbackAutoAnima",
    "FinbackCFGSchedule",
    "FinbackEditGuider",
}

NON_CONSUMER_RE = re.compile(
    r"(loader$|lora|scheduler|patch|compile|cache|sage|sampling|^Finback|save|export|merge|extract)",
    re.IGNORECASE,
)
GENERIC_CONSUMER_RE = re.compile(
    r"(sampler|guider|upscale|detailer|inpaint|pipe)",
    re.IGNORECASE,
)

_SERVER_STATE: Dict[str, Any] = {
    "preset": "balanced",
    "fast_video": True,
    "installed": False,
}


def get_server_preset() -> str:
    return str(_SERVER_STATE.get("preset", "balanced"))


def set_server_preset(preset: str) -> str:
    if preset in ("balanced", "fast", "exact", "ultra", "off"):
        _SERVER_STATE["preset"] = preset
    return get_server_preset()


def _is_link(val: Any) -> bool:
    return (
        isinstance(val, list)
        and len(val) == 2
        and isinstance(val[0], (str, int))
        and isinstance(val[1], int)
        and not isinstance(val[1], bool)
    )


def _inspect_node_outputs_from_registry(class_type: str) -> Optional[Tuple[bool, bool]]:
    """Query live ComfyUI `NODE_CLASS_MAPPINGS` for `(returns_model, returns_consumer_output)`.

    Returns:
      - `(True, _)`     if the node outputs `MODEL` (pass-through patcher like LoRA, ModelSampling, etc.)
      - `(False, True)` if the node does NOT output `MODEL` and outputs `LATENT`/`IMAGE`/`GUIDER`/`*PIPE*`/`VIDEO`
      - `(False, False)` if the node outputs only non-execution metadata (e.g. `SIGMAS` scheduler or `ModelSave`)
      - `None`          if `nodes` registry is unavailable or `class_type` is not registered.
    """
    try:
        import nodes
        cls = nodes.NODE_CLASS_MAPPINGS.get(class_type)
        if cls is None:
            return None
        out_types: List[str] = []
        if hasattr(cls, "GET_SCHEMA"):
            schema = cls.GET_SCHEMA()
            outs = getattr(schema, "outputs", None) or []
            out_types = [str(getattr(o, "io_type", "")).upper() for o in outs]
        else:
            ret = getattr(cls, "RETURN_TYPES", None)
            if ret is None:
                return None
            out_types = [str(t).upper() for t in ret]
        returns_model = "MODEL" in out_types
        returns_consumer = any(
            (t in CONSUMER_OUTPUT_TYPES or "PIPE" in t or "LATENT" in t or "GUIDER" in t)
            for t in out_types
        )
        return returns_model, returns_consumer
    except Exception:
        return None


def _find_model_input_keys(node: Dict[str, Any]) -> List[str]:
    """Return input keys on `node` carrying a `MODEL` wire when `node` is a terminal consumer."""
    if not isinstance(node, dict):
        return []
    class_type = node.get("class_type")
    inputs = node.get("inputs")
    if not isinstance(class_type, str) or not isinstance(inputs, dict):
        return []
    if class_type in FINBACK_MODEL_PATCH_TYPES or class_type.startswith("Finback"):
        return []

    has_model_key = _is_link(inputs.get("model"))

    if class_type in EXACT_SAMPLER_GUIDER_TYPES and has_model_key:
        return ["model"]

    if NON_CONSUMER_RE.search(class_type):
        return []

    reg_info = _inspect_node_outputs_from_registry(class_type)
    if reg_info is not None:
        returns_model, returns_consumer = reg_info
        if returns_model or not returns_consumer:
            return []
        if has_model_key:
            return ["model"]
        # Also check non-standard MODEL input names (e.g. `unet`, `diffusion_model`) via schema
        try:
            import nodes
            cls = nodes.NODE_CLASS_MAPPINGS.get(class_type)
            if cls is not None and hasattr(cls, "INPUT_TYPES"):
                itypes = cls.INPUT_TYPES() or {}
                matched: List[str] = []
                for sec in ("required", "optional"):
                    for k, spec in (itypes.get(sec) or {}).items():
                        if isinstance(spec, (tuple, list)) and len(spec) >= 1 and str(spec[0]).upper() == "MODEL":
                            if _is_link(inputs.get(k)):
                                matched.append(k)
                if matched:
                    return matched
        except Exception:
            pass

    if has_model_key and GENERIC_CONSUMER_RE.search(class_type):
        return ["model"]
    return []


def _has_upstream_finback(graph: Dict[str, Any], start_link: List[Any]) -> bool:
    visited: Set[str] = set()
    stack: List[Any] = [start_link]
    while stack:
        link = stack.pop()
        if not _is_link(link):
            continue
        nid = str(link[0])
        if nid in visited:
            continue
        visited.add(nid)
        node = graph.get(nid)
        if not isinstance(node, dict):
            continue
        ctype = str(node.get("class_type", ""))
        if ctype in FINBACK_MODEL_PATCH_TYPES or ctype.startswith("Finback"):
            return True
        inps = node.get("inputs")
        if isinstance(inps, dict):
            for k in ("model", "unet", "diffusion_model", "basic_pipe", "pipe"):
                if _is_link(inps.get(k)):
                    stack.append(inps[k])
    return False


def _allocate_node_id(graph: Dict[str, Any], base: str) -> str:
    if base not in graph:
        return base
    i = 1
    while f"{base}_{i}" in graph:
        i += 1
    return f"{base}_{i}"


def rewrite_prompt_graph_py(
    graph: Dict[str, Any],
    preset: str = "balanced",
) -> Tuple[Dict[str, Any], List[str]]:
    """Pure-Python equivalent of `rewriteUniversalGraph` with live ComfyUI schema awareness.

    Operates on a shallow/deep copy and returns `(new_graph, injected_node_ids)`.
    """
    if preset == "off" or not isinstance(graph, dict) or not graph:
        return graph, []

    wire_to_targets: Dict[str, Tuple[List[Any], List[Tuple[str, str]]]] = {}
    for nid in list(graph.keys()):
        node = graph.get(nid)
        if not isinstance(node, dict):
            continue
        mkeys = _find_model_input_keys(node)
        for mk in mkeys:
            mlink = node["inputs"][mk]
            if _has_upstream_finback(graph, mlink):
                continue
            wkey = f"{mlink[0]}:{mlink[1]}"
            if wkey not in wire_to_targets:
                wire_to_targets[wkey] = ([str(mlink[0]), int(mlink[1])], [])
            wire_to_targets[wkey][1].append((nid, mk))

    if not wire_to_targets:
        return graph, []

    new_graph = copy.deepcopy(graph)
    injected: List[str] = []
    for wkey, (link, targets) in wire_to_targets.items():
        safe_key = re.sub(r"[^a-zA-Z0-9_]", "_", wkey)
        accel_id = _allocate_node_id(new_graph, f"finback_univ_{safe_key}")
        new_graph[accel_id] = {
            "class_type": "FinbackAutoAccelerate",
            "inputs": {
                "model": link,
                "preset": preset,
            },
        }
        for consumer_id, input_key in targets:
            new_graph[consumer_id]["inputs"][input_key] = [accel_id, 0]
        injected.append(accel_id)

    return new_graph, injected


def on_prompt_handler(json_data: Dict[str, Any]) -> Dict[str, Any]:
    """ComfyUI `PromptServer.on_prompt_handlers` callback."""
    if not isinstance(json_data, dict):
        return json_data
    prompt = json_data.get("prompt")
    if not isinstance(prompt, dict):
        return json_data

    # Respect explicit per-submission preset sent by frontend (`extra_data.finback_preset`),
    # falling back to synced server preset (default `"balanced"` right after install!).
    extra = json_data.get("extra_data")
    req_preset = None
    if isinstance(extra, dict):
        req_preset = extra.get("finback_preset")
    preset = req_preset if req_preset in ("balanced", "fast", "exact", "ultra", "off") else get_server_preset()

    if preset == "off":
        return json_data

    new_prompt, injected = rewrite_prompt_graph_py(prompt, preset=preset)
    if injected:
        json_data = dict(json_data)
        json_data["prompt"] = new_prompt
        logging.info("[Finback] Auto-accelerated %d model wire(s) on backend (preset=%s)", len(injected), preset)
    return json_data


def install_prompt_server_hook() -> bool:
    """Register backend `on_prompt_handler` and `/finback/preset` sync route on `PromptServer.instance`."""
    if _SERVER_STATE.get("installed"):
        return True
    try:
        from aiohttp import web
        from server import PromptServer
        srv = getattr(PromptServer, "instance", None)
        if srv is None:
            return False

        srv.add_on_prompt_handler(on_prompt_handler)

        @srv.routes.get("/finback/preset")
        async def _get_finback_preset(request):
            return web.json_response({"preset": get_server_preset()})

        @srv.routes.post("/finback/preset")
        async def _set_finback_preset(request):
            try:
                body = await request.json()
                p = str(body.get("preset", ""))
                set_server_preset(p)
            except Exception:
                pass
            return web.json_response({"preset": get_server_preset()})

        _SERVER_STATE["installed"] = True
        logging.info("[Finback] Universal zero-wire backend auto-acceleration active (default preset=%s).", get_server_preset())
        return True
    except Exception:
        return False

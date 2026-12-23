"""Portable numerical hints for ordering a local sweep. No graph or prompt serialization."""
import itertools
import json
import math
from statistics import median

FORMAT = "finback-tuning-v1"
MODES = {"quality","auto","native","pytorch","flash","comfy_kitchen_int8","sage","xformers",
         "sub_quad","split","zimage_late","h3_sol","h3_reuse24","h3_reuse","h3_fused","h3_fused_split","h3_fused_reuse"}
OPTIONS = {
    "mode": MODES, "decoder": {"native","spatial","fused","polyphase","guarded","balanced","fast"}, "trajectory": {"original","refined"},
    "anima_recipe": {"source","rot8","keepkv","middle","mlp"},
    "kv_dtype": {"default","int8","int4"}, "reuse": {"auto","cpu","cpu_fused","cpu_int8","gpu_int4","gpu"},
    "guidance": {"full","quality","fast","joint32","mix32"},
}
SCHEDULES = {"FinbackAnimaSampler":"anima", "FinbackMossSigmas":"moss", "FinbackQwenSigmas":"qwen21",
             "FinbackMossSFTSampler":"moss-sft-25",
             "EmptyMiniMaxH3LatentAV":"h3-video", "FinbackH3ImageBatch":"h3-image"}


def number(value, limit=65536):
    if type(value) not in (float, int) or not 0 <= value <= limit:
        raise ValueError("Invalid numeric tuning feature")
    return value


def moss_four_step(graph, sampling):
    """Identify a plain MOSS workflow by its connected conditioning and latent nodes."""
    if (sampling.get("steps") != 4 or sampling.get("cfg") != 1
            or sampling.get("sampler_name") != "euler" or sampling.get("scheduler") != "simple"):
        return False
    latent = graph[sampling["latent_image"][0]]
    positive = graph[sampling["positive"][0]]
    if positive["class_type"] == "FinbackPromptCache":
        source, slot = positive["inputs"]["conditioning"]
        if sampling["positive"][1] != 0 or slot != 0:
            return False
        positive = graph[source]
    if latent["class_type"] != "EmptyFlux2LatentImage" or positive["class_type"] != "CLIPTextEncode":
        return False
    clip = graph[positive["inputs"]["clip"][0]]
    return clip["class_type"] == "CLIPLoader" and clip["inputs"].get("type") == "moss_image"


def moss_sft_25(graph, sampling):
    """Match the fixed mix32 schedule and a plain, unmodified SFT model path."""
    fixed = {"steps": 25, "cfg": 2.5, "sampler_name": "er_sde", "scheduler": "simple"}
    if any(sampling.get(k) != v for k, v in fixed.items()) or sampling.get("denoise", 1) != 1:
        return False
    links = {"model", "positive", "negative", "latent_image"}
    if sampling.keys() - links - fixed.keys() - {"seed", "denoise"}:
        return False

    def source(link):
        if isinstance(link, list) and len(link) == 2 and link[1] == 0:
            return graph.get(link[0], {})
        return {}

    model = source(sampling.get("model"))
    if model.get("class_type") == "FinbackAccelerator":
        if model["inputs"].get("mode") != "native":
            return False
        model = source(model["inputs"].get("model"))
    if model.get("class_type") != "UNETLoader":
        return False
    weights = model["inputs"]
    if (weights.get("unet_name") != "moss_image_sft_int8_convrot.safetensors"
            or weights.get("weight_dtype", "default") != "default"):
        return False
    latent = source(sampling.get("latent_image"))
    if (latent.get("class_type") != "EmptyFlux2LatentImage"
            or latent["inputs"] != {"width": 1024, "height": 1024, "batch_size": 1}):
        return False
    pos, neg = (source(sampling.get(key)) for key in ("positive", "negative"))
    if any(n.get("class_type") != "CLIPTextEncode" for n in (pos, neg)):
        return False
    positive, negative = pos["inputs"], neg["inputs"]
    clip = source(positive.get("clip"))
    return (isinstance(positive.get("text"), str) and negative.get("text") == ""
            and positive.get("clip") == negative.get("clip")
            and clip.get("class_type") == "CLIPLoader" and clip["inputs"].get("type") == "moss_image")


def context(graph, plan):
    nodes = {n["class_type"]: n["inputs"] for n in graph.values()}
    family = next((family for node,family in SCHEDULES.items() if node in nodes), None)
    band = nodes.get("FinbackCalibratedFlow", {}).get("mode")
    if not family and band in ("band4", "band5"):
        family = "qwen21-" + band
    sampler = nodes.get("KSampler", {})
    plain = not family and moss_four_step(graph, sampler)
    if plain:
        family = "moss-simple-4"
    if not family and moss_sft_25(graph, sampler):
        family = "moss-sft-25"
        plain = True
    if not family:
        raise ValueError("Tuning history supports Anima, MOSS, Qwen Image 2.1 and MiniMax H3")
    if family == "qwen21" and nodes["FinbackQwenSigmas"].get("edit"):
        family = "qwen21-edit"
    size = next((nodes[key] for key in ("EmptyLatentImage","EmptyFlux2LatentImage",
                "EmptyMiniMaxH3LatentAV","MiniMaxH3ImageConditioning") if key in nodes), {})
    if plain:
        size = graph[sampler["latent_image"][0]]["inputs"]
    if family == "qwen21" and "SamplerCustomAdvanced" in nodes:
        source, slot = nodes["SamplerCustomAdvanced"]["latent_image"]
        latent = graph[source]
        if latent["class_type"] == "FinbackPromptCache" and slot == 1:
            source, slot = latent["inputs"]["latent"]
            latent = graph[source]
        if latent["class_type"] == "TextEncodeQwenImage21" and slot == 2:
            fields = latent["inputs"]
            if fields.keys() - {"clip", "prompt", "negative_prompt", "resolution"}:
                raise ValueError("Qwen reference images can change the output size")
            side = number(fields.get("resolution", 1024)) or 1024
            size = {"width": side, "height": side}
    shape = [number(size.get(key, default)) for key,default in (("width",0),("height",0),("length",1))]
    if not all(shape):
        raise ValueError("Tuning history requires a fixed output size")
    batch = nodes.get("FinbackH3ImageBatch",{}).get("count", size.get("batch_size",1))
    if "FinbackH3VideoPair" in nodes:
        batch = 2
    shape.append(number(plan.get("burst_images",batch)))
    gpu = (plan["devices"] or [{}])[0]
    vendor = next((s for s in ("NVIDIA","AMD","INTEL","APPLE") if s in gpu.get("name","").upper()),"other")
    capacity = number(gpu.get("total",0), 2**50) / 2**30
    bucket = next((gb for gb in (4,6,8,12,16,24,32,48,80) if capacity <= gb), 96)
    system = plan.get("hardware",{}).get("system")
    return dict(family=family, shape=shape, vendor=vendor, vram_class=bucket if capacity else 0,
                system=system if system in ("Windows","Linux","Darwin") else "other")


def features(run):
    values = {"decoder":"native","trajectory":"original"}
    for key,allowed in OPTIONS.items():
        value = run.get(key)
        if value is not None:
            if value not in allowed:
                raise ValueError(f"Unsupported tuning field {key}")
            values[key] = value
    if "mode" not in values:
        raise ValueError("Unexpected tuning mode")
    for key in ("steps","tile","protect","last_sigma","group_size"):
        if run.get(key) is not None:
            values[key] = number(run[key])
    if type(run.get("fuse",False)) is not bool:
        raise ValueError("Invalid fusion flag")
    values["fuse"] = run.get("fuse",False)
    return values


def export(path, graph, report):
    runs = report["runs"]
    base = number(runs[0]["median_s"])
    base_energy = runs[0].get("median_gpu_j")
    moss = next((n["inputs"] for n in graph.values() if n["class_type"] == "FinbackMossSigmas"), None)
    rows = []
    for run in runs:
        if run.get("decoder") == "guarded" and not any(s.get("decode_path") == "tiny" for s in run["samples"]):
            continue
        row = dict(options=features(run), speedup=round(base / number(run["median_s"]),4),
                   max_mae=round(number(run["max_mae"],1),6))
        if moss and run["steps"] == 3 and "last_sigma" not in row["options"]:
            row["options"]["last_sigma"] = number(moss["last_sigma"], 1)
        if run.get("min_ssim") is not None:
            row["min_ssim"] = round(number(run["min_ssim"]+1,2)-1,6)
        if "max_alpha_error" in run:
            row["max_alpha_error"] = number(run["max_alpha_error"],255)
        if "min_edge_ratio" in run:
            row["min_edge_ratio"] = number(run["min_edge_ratio"],1)
        if "min_local_contrast" in run:
            row["min_local_contrast"] = number(run["min_local_contrast"],1)
        if "max_patch_mae" in run:
            row["max_patch_mae"] = number(run["max_patch_mae"],1)
        if "min_subject_ssim" in run:
            row["min_subject_ssim"] = number(run["min_subject_ssim"]+1,2)-1
        if "min_transparent_fraction" in run:
            row["min_transparent_fraction"] = number(run["min_transparent_fraction"],1)
        if run.get("peak_mib") is not None:
            row["peak_mib"] = 128 * math.ceil(number(run["peak_mib"],2**20) / 128)
        if base_energy and run.get("median_gpu_j"):
            row["energy_ratio"] = round(number(run["median_gpu_j"] / base_energy), 6)
        rows.append(row)
    document = dict(format=FORMAT, workload=context(graph,report["plan"]), rows=rows)
    with path.open("x",encoding="utf8") as stream:
        json.dump(document, stream, indent=2, allow_nan=False)


def parts_for(options, axes, moss_sigma=None):
    opt = features(options)
    steps = opt.get("steps",0)
    sigma = axes[2][0][1]
    if steps == 3 and moss_sigma is not None:
        recorded = opt.get("last_sigma")
        if recorded is None or (sigma is None and recorded != moss_sigma):
            return None
        if sigma is not None:
            sigma = recorded
    elif "last_sigma" in opt:
        return None
    schedule = (steps, sigma, opt["trajectory"])
    parts = (opt.get("anima_recipe"), opt["mode"], schedule, opt.get("tile",0), opt.get("guidance"),
             (opt.get("kv_dtype"),opt.get("reuse")), opt.get("protect"), opt["decoder"],
             opt["fuse"], opt.get("group_size"))
    if all(value in axis for value,axis in zip(parts,axes)):
        return parts


def ordered(paths, graph, plan, axes, *, priority=None):
    # Only prioritize combinations in the user-requested product. The first run is the reference.
    first = tuple(next(iter(axis)) for axis in axes)
    current = context(graph,plan) if paths else None
    moss_sigma = next((n["inputs"]["last_sigma"] for n in graph.values()
                       if n["class_type"] == "FinbackMossSigmas"), None)
    times = {}
    for path in paths:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        if data["format"] != FORMAT:
            raise ValueError("Unexpected Finback history version")
        if data["workload"] != current or parts_for(data["rows"][0]["options"],axes,moss_sigma) != first:
            continue
        for row in data["rows"][1:]:
            parts = parts_for(row["options"],axes,moss_sigma)
            if not parts or parts == first or number(row["max_mae"],1) > plan["max_mae"]:
                continue
            if "min_ssim" in plan and row.get("min_ssim",-2) < plan["min_ssim"]:
                continue
            if "max_alpha_error" in plan and row.get("max_alpha_error",256) > plan["max_alpha_error"]:
                continue
            if "min_edge_ratio" in plan and row.get("min_edge_ratio",-1) < plan["min_edge_ratio"]:
                continue
            if "min_local_contrast" in plan and row.get("min_local_contrast",-1) < plan["min_local_contrast"]:
                continue
            if "max_patch_mae" in plan and row.get("max_patch_mae",2) > plan["max_patch_mae"]:
                continue
            if "min_subject_ssim" in plan and row.get("min_subject_ssim",-2) < plan["min_subject_ssim"]:
                continue
            if "min_transparent_fraction" in plan and row.get("min_transparent_fraction",-1) < plan["min_transparent_fraction"]:
                continue
            if plan.get("max_vram_mib") is not None and row.get("peak_mib",math.inf) > plan["max_vram_mib"]:
                continue
            cost = number(row["speedup"])
            if plan.get("prefer") == "memory":
                cost = -number(row.get("peak_mib",2**20),2**20)
            elif plan.get("prefer") == "energy":
                if "energy_ratio" not in row:
                    continue
                cost = -number(row["energy_ratio"])
            times.setdefault(parts,[]).append(cost)
    preferred = sorted(times, key=lambda parts: median(times[parts]), reverse=True)
    if paths:
        print(f"History prioritized {len(preferred)} requested combinations after the baseline")
    if priority and priority not in times and priority != first:
        preferred.append(priority)
    return itertools.chain([first], preferred,
                           (p for p in itertools.product(*axes) if p != first and p not in times and p != priority))

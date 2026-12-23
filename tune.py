"""Benchmark local ComfyUI image, multi-seed and video workflows."""
import argparse
import hashlib
import io
import itertools
import json
import math
import os
import platform
import statistics
import subprocess
import threading
import time
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import ProxyHandler, build_opener

# The standalone client scores images while ComfyUI holds the weights.
# On Windows, separate NumPy and SciPy BLAS pools can commit over 1 GiB.
if __name__ == "__main__" and os.name == "nt":
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
from PIL import Image


def windows_adapters():
    """Use CPython's local WMI reader when available, preserving the CIM report shape."""
    fields = ("Name", "CurrentHorizontalResolution", "CurrentVerticalResolution",
              "CurrentRefreshRate", "DriverVersion")
    columns = ",".join(fields)
    try:
        import _wmi

        raw = _wmi.exec_query(f"SELECT {columns} FROM Win32_VideoController")
        adapters = []
        for record in raw.strip("\0").split("\0\0"):
            values = dict(pair.split("=", 1) for pair in record.split("\0"))
            if values.keys() != set(fields) or not values["Name"]:
                raise ValueError("Incomplete WMI display information")
            for name in fields[1:4]:
                values[name] = int(values[name]) if values[name] else None
            values["DriverVersion"] = values["DriverVersion"] or None
            adapters.append(values)
        adapters.sort(key=lambda item: item["Name"].casefold())
        return adapters[0] if len(adapters) == 1 else adapters
    except (ImportError, AttributeError, OSError, ValueError):
        command = (
            "[Console]::OutputEncoding=[System.Text.Encoding]::UTF8\n"
            "Get-CimInstance Win32_VideoController | Sort-Object Name | "
            f"Select-Object {columns} | ConvertTo-Json -Compress"
        )
        raw = subprocess.check_output(["powershell.exe", "-NoProfile", "-Command", command],
                                      timeout=10, creationflags=subprocess.CREATE_NO_WINDOW)
        return json.loads(raw)


def machine(index):
    """Record the active display adapters, without inferring MUX state from GPU load."""
    data = {"system": platform.system(), "release": platform.release(), "arch": platform.machine()}
    try:
        import psutil
    except ImportError:
        pass
    else:
        data["ram_mib"] = psutil.virtual_memory().total // 2**20
        battery = psutil.sensors_battery()
        if battery:
            data["ac"] = battery.power_plugged
    if platform.system() == "Windows":
        try:
            data["adapters"] = windows_adapters()
        except (OSError, subprocess.SubprocessError, ValueError):
            pass
    try:
        raw = subprocess.check_output(["nvidia-smi", "-i", str(index), "--format=csv,noheader",
                                       "--query-gpu=name,driver_version,display_active,power.limit"], timeout=8)
        data["nvidia"] = raw.decode(errors="replace").strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return data


def gpu_readers(index):
    try:
        import pynvml

        pynvml.nvmlInit()
        gpu = pynvml.nvmlDeviceGetHandleByIndex(index)
    except (ImportError, OSError):
        return None, None
    except pynvml.NVMLError:
        return None, None

    def read_mj():
        try:
            return pynvml.nvmlDeviceGetTotalEnergyConsumption(gpu)
        except (AttributeError, pynvml.NVMLError):
            return None

    def read_vram():
        return pynvml.nvmlDeviceGetMemoryInfo(gpu).used // 2**20

    return read_vram, read_mj if read_mj() is not None else None


def ram_reader():
    try:
        import psutil
    except ImportError:
        return None
    return lambda: psutil.virtual_memory().available // 2**20


@contextmanager
def memory_samples(read_vram, read_ram):
    used, available = [], []
    if read_vram is None and read_ram is None:
        yield used, available
        return
    stop = threading.Event()

    def monitor():
        while not stop.is_set():
            if read_vram is not None:
                used.append(read_vram())
            if read_ram is not None:
                available.append(read_ram())
            stop.wait(0.1)

    thread = threading.Thread(target=monitor, daemon=True)
    thread.start()
    try:
        yield used, available
    finally:
        stop.set()
        thread.join()


def find_node(graph, kind):
    types = (kind,) if isinstance(kind, str) else kind
    matches = [key for key, node in graph.items() if node["class_type"] in types]
    if len(matches) != 1:
        raise ValueError(f"Expected one {kind} node in the API workflow")
    return matches[0]


def accelerator_node(graph, sampler):
    """Attach native pass-through to the sampler's model path in the in-memory API graph."""
    if any(node["class_type"] == "FinbackAccelerator" for node in graph.values()):
        return find_node(graph, "FinbackAccelerator")

    sampling = graph[sampler]["inputs"]
    target = sampling
    if graph[sampler]["class_type"] == "SamplerCustomAdvanced":
        target = graph[sampling["guider"][0]]["inputs"]
    wrappers = {"QwenImage21Cache", "FinbackQwenReuse", "FinbackMossFusion",
                "ModelSamplingAuraFlow", "ModelSamplingSD3"}
    source = target.get("model")
    if not isinstance(source, list) or len(source) != 2 or source[0] not in graph:
        raise ValueError("Connect a model to the sampler or its guider")
    if graph[source[0]]["class_type"] in wrappers:
        target = graph[source[0]]["inputs"]
        source = target["model"]

    key = str(max((int(k) for k in graph if k.isdecimal()), default=0) + 1)
    graph[key] = {"class_type": "FinbackAccelerator", "inputs": {"model": source, "mode": "native"}}
    target["model"] = [key, 0]
    # Some Finback schedules require the same model link as the sampler.
    if "sigmas" in sampling:
        schedule = graph[sampling["sigmas"][0]]
        if (schedule["class_type"] in ("FinbackMossSigmas", "FinbackCalibratedFlow")
                and schedule["inputs"].get("model") == source):
            schedule["inputs"]["model"] = [key, 0]
    return key


def default_modes(devices, schedule, allowed):
    primary = devices[0] if devices else {}
    if primary.get("type") == "cuda" and "NVIDIA" in primary["name"].upper():
        modes = ["quality", "auto"]
        if schedule == "FinbackZImageSigmas":
            modes.append("zimage_late")
        elif schedule == "FinbackQwenSigmas":
            modes.append("sage")
    else:
        modes = ["native", "pytorch", "sub_quad", "split"]
        if primary.get("type") == "cuda" and "AMD" in primary["name"].upper():
            modes.append("comfy_kitchen_int8")
    return [mode for mode in modes if mode in allowed]


def write_json(path, data):
    stage = path.with_suffix(".tmp")
    stage.write_text(json.dumps(data, indent=2), encoding="utf-8")
    stage.replace(path)


def edge_strength(image, background):
    gray = image[..., :3] @ np.array([.299, .587, .114], dtype=np.float32)
    if image.shape[2] == 4:
        alpha = image[..., 3].astype(np.float32) / 255
        gray = gray * alpha + background * (1 - alpha)
    dx = np.diff(gray, axis=1)
    dy = np.diff(gray, axis=0)
    return float(np.sqrt(((dx * dx).sum(dtype=np.float64) + (dy * dy).sum(dtype=np.float64))
                         / max(1, dx.size + dy.size)))


def subject_metrics(image, reference, similarity):
    """Weight local SSIM by the union of visible pixels, including missed and extra regions."""
    if image.shape[2] == reference.shape[2] == 3:
        a, b = [np.asarray(Image.fromarray(x).convert("L")) for x in (image, reference)]
        return float(similarity(a, b, data_range=255)), 1.0
    a, b = [Image.fromarray(x).convert("RGBA") for x in (image, reference)]
    masks = [x.getchannel("A") for x in (a, b)]
    union = np.maximum(*masks)
    mass = union.sum(dtype=np.float64)
    if not mass:
        return 1.0, 1.0
    overlap = np.minimum(*masks).sum(dtype=np.float64) / mass
    worst = 1.0
    for background in (0, 255):
        gray = []
        for source, mask in zip((a, b), masks):
            canvas = Image.new("RGB", source.size, (background,)*3)
            canvas.paste(source, mask=mask)
            gray.append(np.asarray(canvas.convert("L")))
        _, field = similarity(*gray, data_range=255, full=True)
        worst = min(worst, float(np.average(field, weights=union)))
    return worst, float(overlap)


def local_contrast(image, reference, background=0):
    """Find a missing detail, allowing a four-pixel translation in any direction."""
    def ranges(pixels, margin):
        source = Image.fromarray(pixels)
        if source.mode == "RGBA":
            canvas = Image.new("RGB", source.size, (background,) * 3)
            canvas.paste(source, mask=source.getchannel("A"))
            source = canvas
        gray = np.asarray(source.convert("L"))
        height, width = gray.shape
        # Cover the last partial cell, including on very small images.
        rows = max(8, (height + 3) // 4)
        cols = max(8, (width + 3) // 4)
        cells = np.pad(gray, ((0, rows * 4 - height), (0, cols * 4 - width)), mode="edge")
        cells = cells.reshape(rows, 4, cols, 4)
        def windows(values):
            if margin:
                values = np.pad(values, margin, mode="edge")
            size = 2 + 2 * margin
            return np.lib.stride_tricks.sliding_window_view(values, (size, size))
        high = windows(cells.max((1, 3))).max((2, 3))
        low = windows(cells.min((1, 3))).min((2, 3))
        return high - low

    def average(values):
        # Seven overlapping 8-pixel windows on a 4-pixel grid cover 32 pixels.
        summed = values.cumsum(0, dtype=np.int64).cumsum(1)
        s = np.pad(summed, ((1, 0), (1, 0)))
        return (s[7:, 7:] - s[:-7, 7:] - s[7:, :-7] + s[:-7, :-7]) / 49

    target = ranges(reference, 0).astype(np.int16)
    missing = np.maximum(target - ranges(image, 1), 0)
    # A small luminance floor limits the effect of noise in flat backgrounds.
    loss = average(missing) / (average(target) + 20)
    y, x = np.unravel_index(loss.argmax(), loss.shape)
    return 1 - float(loss[y, x]), int(x * 4), int(y * 4)


def patch_mae(image, reference, background):
    """Maximum visible MAE on 64px windows at stride 32, including far edges."""
    def composite(pixels):
        rgb = pixels[..., :3].astype(np.float32)
        if pixels.shape[2] == 4:
            alpha = pixels[..., 3:].astype(np.float32) / 255
            rgb = rgb * alpha + background * (1 - alpha)
        return rgb

    def starts(length):
        end = max(0, length - 64)
        return np.append(np.arange(0, end, 32), end)

    diff = np.abs(composite(image) - composite(reference)).mean(axis=2)
    height, width = diff.shape
    y = starts(height)
    x = starts(width)
    h, w = min(height, 64), min(width, 64)
    # Sum rows first to keep the second prefix table small for large images.
    rows = np.pad(diff.cumsum(axis=0, dtype=np.float64), ((1, 0), (0, 0)))
    cols = np.pad((rows[y+h] - rows[y]).cumsum(axis=1), ((0, 0), (1, 0)))
    errors = (cols[:, x+w] - cols[:, x]) / (h * w * 255)
    j, i = np.unravel_index(errors.argmax(), errors.shape)
    return float(errors[j, i]), int(x[i]), int(y[j])


def frame_digest(frame):
    return frame.shape, hashlib.sha256(frame).digest()


class VideoReference:
    """Keep pixel digests between requests and reload only differing frames."""

    def __init__(self, row, frames):
        self.images = row["frames"]
        self.digests = [frame_digest(frame) for frame in frames]

    def compare(self, server, frames):
        for image, digest, current in zip(self.images, self.digests, frames, strict=True):
            if frame_digest(current) == digest:
                yield current
                continue
            original = server.frames({"image": image})[0]
            if frame_digest(original) != digest:
                raise RuntimeError("Video reference changed during calibration. Start a new run.")
            yield original


def keep_reference(row, frames):
    # Single images and small bursts are cheap to retain.
    if len(frames) > 8:
        return VideoReference(row, frames)
    return frames


def frame_metrics(frames, references, similarity=None, measure_edges=False, measure_subject=False,
                  measure_transparency=False, measure_local=False, measure_patch=False):
    result = {"mae": 0.0, "max_alpha_error": 0, "alpha_mae": 0.0}
    for index, (img, ref) in enumerate(zip(frames, references, strict=True)):
        if img.shape[:2] != ref.shape[:2]:
            raise ValueError("Candidate image size differs from the reference")
        rgb, target = img[..., :3], ref[..., :3]
        error = float(np.abs(rgb.astype(np.float32) - target).mean() / 255)
        result["mae"] = max(result["mae"], error)
        if measure_transparency:
            # A fully transparent canvas has no subject. Require visible content too.
            fraction = 0.
            if img.shape[2] == 4 and img[..., 3].max() > 8:
                fraction = float(np.mean(img[..., 3] <= 8))
            result["transparent_fraction"] = min(result.get("transparent_fraction", 1.), fraction)
        backgrounds = (0, 255) if img.shape[2] == 4 or ref.shape[2] == 4 else (0,)
        if measure_patch:
            for background in backgrounds:
                peak, x, y = patch_mae(img, ref, background)
                if peak > result.get("patch_mae", -1):
                    result["patch_mae"] = peak
                    result["patch_region"] = dict(frame=index, x=x, y=y, background=background)
        if measure_local:
            for background in backgrounds:
                retained, x, y = local_contrast(img, ref, background)
                if retained < result.get("local_contrast", 2.0):
                    result["local_contrast"] = retained
                    result["contrast_region"] = dict(frame=index, x=x, y=y, background=background)
        if measure_edges:
            for background in backgrounds:
                strength = edge_strength(ref, background)
                ratio = min(1.0, edge_strength(img, background) / strength) if strength else 1.0
                result["edge_retention"] = min(result.get("edge_retention", 1.0), ratio)
        if img.shape[2] == 4 or ref.shape[2] == 4:
            # RGB images are fully opaque. Subtract in signed space.
            alpha = img[..., 3].astype(np.int16) if img.shape[2] == 4 else 255
            expected = ref[..., 3].astype(np.int16) if ref.shape[2] == 4 else 255
            delta = np.abs(alpha - expected)
            result["max_alpha_error"] = max(result["max_alpha_error"], int(delta.max()))
            result["alpha_mae"] = max(result["alpha_mae"], float(delta.mean()))
        if measure_subject:
            subject, overlap = subject_metrics(img, ref, similarity)
            result["subject_ssim"] = min(result.get("subject_ssim", 1.0), subject)
            result["alpha_iou"] = min(result.get("alpha_iou", 1.0), overlap)
        if similarity is not None:
            a = np.asarray(Image.fromarray(target).convert("L"))
            b = np.asarray(Image.fromarray(rgb).convert("L"))
            result["ssim"] = min(result.get("ssim", 1.0), float(similarity(a, b, data_range=255)))
    return result


def meets_limits(run, plan):
    if run.get("decoder") == "guarded" and not any(s.get("decode_path") == "tiny" for s in run["samples"]):
        return False
    if run["max_mae"] > plan["max_mae"]:
        return False
    if "max_patch_mae" in plan and run.get("max_patch_mae", 2) > plan["max_patch_mae"]:
        return False
    if "max_alpha_error" in plan and run.get("max_alpha_error", 256) > plan["max_alpha_error"]:
        return False
    if "min_edge_ratio" in plan and run.get("min_edge_ratio", -1) < plan["min_edge_ratio"]:
        return False
    if "min_local_contrast" in plan and run.get("min_local_contrast", -1) < plan["min_local_contrast"]:
        return False
    if "min_subject_ssim" in plan and run.get("min_subject_ssim", -2) < plan["min_subject_ssim"]:
        return False
    if "min_transparent_fraction" in plan and run.get("min_transparent_fraction", -1) < plan["min_transparent_fraction"]:
        return False
    if plan.get("min_ssim") is not None and run["min_ssim"] < plan["min_ssim"]:
        return False
    if plan.get("max_vram_mib") is not None:
        if run.get("peak_mib") is None or run["peak_mib"] > plan["max_vram_mib"]:
            return False
    if plan.get("min_free_ram_mib") is not None:
        if run.get("free_ram_mib") is None or run["free_ram_mib"] < plan["min_free_ram_mib"]:
            return False
    return True


def near_fastest(report, percent, *, energy=False, prefer="speed"):
    runs = [r for r in report["runs"] if meets_limits(r, report["plan"])]
    if not runs:
        raise ValueError("No measured candidate met the original quality and memory limits")
    fastest = min(r["median_s"] for r in runs)
    limit = fastest * (1 + percent / 100)
    # Keep the time window anchored to the fastest run, even when several
    # successively slower candidates each improve the reference match.
    finalists = [r for r in runs if r["median_s"] <= limit]
    if energy or prefer == "energy":
        measured = [r for r in finalists if (r.get("median_gpu_j") or 0) > 0]
        if not measured:
            raise ValueError("No complete GPU energy measurements within the requested time window")
        return fastest, min(measured, key=lambda r: (r["median_gpu_j"], r["median_s"]))
    if prefer in ("memory", "ram"):
        field = "peak_mib" if prefer == "memory" else "free_ram_mib"
        measured = [r for r in finalists if r.get(field) is not None
                    and all(s.get(field) is not None for s in r.get("samples", []))]
        if not measured:
            raise ValueError(f"No complete {field} measurements within the requested time window")
        direction = 1 if prefer == "memory" else -1
        return fastest, min(measured, key=lambda r: (direction * r[field], r["median_s"]))
    winner = min(finalists, key=lambda r: (-r.get("min_ssim", 0), r["max_mae"], r["median_s"]))
    return fastest, winner


class Comfy:
    def __init__(self, port):
        self.url = f"http://127.0.0.1:{port}"
        self.read_ram = ram_reader()
        self.read_mj = None
        self.opener = build_opener(ProxyHandler({}))
        self.opener.addheaders = [("Content-Type", "application/json")]

    def read(self, path, data=None):
        with self.opener.open(self.url + path, data=data, timeout=60) as response:
            return response.read()

    def submit(self, graph, sampler, decode, output, read_vram, frame_count):
        request = deepcopy(graph)
        key = str(max((int(k) for k in graph if k.isdecimal()), default=0) + 1)
        inputs = request[sampler]["inputs"]
        request[key] = {"class_type": "FinbackFreshLatent", "inputs": {"latent": inputs["latent_image"]}}
        inputs["latent_image"] = [key, 0]
        with memory_samples(read_vram, self.read_ram) as (peaks, available):
            initial_mj = self.read_mj() if self.read_mj else None
            item = self.execute(request)
            final_mj = self.read_mj() if self.read_mj else None
        events = dict(item["status"]["messages"])
        if "execution_interrupted" in events:
            raise InterruptedError("ComfyUI interrupted the current request")
        if "execution_success" not in events:
            raise RuntimeError(events.get("execution_error", {}).get("exception_message", "Run interrupted"))
        cached = events.get("execution_cached", {}).get("nodes", [])
        if any(key in cached for key in (sampler, decode, output)):
            raise RuntimeError("A timed node came from cache. Check the installed FinbackFreshLatent node.")
        seconds = (events["execution_success"]["timestamp"] - events["execution_start"]["timestamp"]) / 1000
        images = item["outputs"][output]["images"]
        if len(images) != frame_count:
            raise RuntimeError(f"Expected {frame_count} frames. Check batch size and VAE.")
        row = {"seconds": seconds, "image": images[0], "peak_mib": max(peaks, default=None),
               "free_ram_mib": min(available, default=None)}
        if graph[decode]["inputs"].get("mode") == "guarded":
            paths = item["outputs"].get(decode, {}).get("finback_decode", [])
            if len(paths) != 1 or paths[0] not in ("tiny", "polyphase", "native"):
                raise RuntimeError("Missing guarded decode decision. Update the server plugin.")
            row["decode_path"] = paths[0]
        if initial_mj is not None and final_mj is not None and final_mj > initial_mj:
            row["gpu_j"] = (final_mj - initial_mj) / 1000
        if frame_count > 1:
            row["frames"] = images
        return row, self.frames(row)

    def frames(self, row):
        frames = []
        for image in row.get("frames", [row["image"]]):
            content = self.read("/view?" + urlencode(image))
            with Image.open(io.BytesIO(content)) as decoded:
                alpha = "A" in decoded.getbands() or "transparency" in decoded.info
                pixels = np.asarray(decoded.convert("RGBA" if alpha else "RGB"))
            if pixels[..., :3].std() < 1.0:
                raise RuntimeError("Image is nearly constant. Check the model and VAE precision.")
            frames.append(pixels)
        return frames

    def burst(self, graph, seed_node, total, sampler, decode, output, read_vram):
        """Time the same consecutive seeds, including the last incomplete group."""
        request = deepcopy(graph)
        inputs = request[seed_node]["inputs"]
        seed, width = inputs["noise_seed"], inputs["count"]
        rows, frames, images = [], [], []
        for offset in range(0, total, width):
            inputs["noise_seed"] = (seed + offset) % (1 << 64)
            inputs["count"] = min(width, total - offset)
            row, generated = self.submit(request, sampler, decode, output, read_vram, inputs["count"])
            rows.append(row)
            frames.extend(generated)
            images.extend(row.get("frames", [row["image"]]))
        peak = max((r["peak_mib"] for r in rows if r["peak_mib"] is not None), default=None)
        free = min((r["free_ram_mib"] for r in rows if r["free_ram_mib"] is not None), default=None)
        times = [r["seconds"] for r in rows]
        batch = dict(seconds=sum(times), request_s=times, image=images[0], frames=images,
                     peak_mib=peak, free_ram_mib=free)
        if all("gpu_j" in row for row in rows):
            batch["gpu_j"] = sum(row["gpu_j"] for row in rows)
        return batch, frames

    def execute(self, graph):
        data = json.dumps({"prompt": graph}).encode()
        prompt_id = json.loads(self.read("/prompt", data))["prompt_id"]
        deadline = time.monotonic() + 1800
        while time.monotonic() < deadline:
            time.sleep(0.05 if self.read_mj else 0.25)
            history = json.loads(self.read("/history/" + prompt_id))
            if prompt_id in history:
                return history[prompt_id]
        else:
            raise TimeoutError(prompt_id)


def plugin_digest():
    digest = hashlib.sha256()
    for path in sorted(Path(__file__).resolve().parent.iterdir()):
        if path.suffix in (".py", ".cu"):
            digest.update(path.name.encode("utf-8"))
            digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def calibration_cost(report, seconds, gpu_j, previous):
    """Charge the measured window once, including warmups and failed candidates."""
    if previous is not None:
        seconds += previous["seconds"]
        if gpu_j is None or previous.get("gpu_j") is None:
            gpu_j = None
        else:
            gpu_j += previous["gpu_j"]
    cost = dict(seconds=seconds, gpu_j=gpu_j)
    if previous and previous.get("incomplete"):
        cost["incomplete"] = True
        return cost
    if not report.get("best"):
        return cost
    baseline, selected = report["runs"][0], report["best"]
    for field, spent, metric in (("median_s", seconds, "time"), ("median_gpu_j", gpu_j, "energy")):
        if spent is None or field not in baseline or field not in selected:
            continue
        saving = baseline[field] - selected[field]
        cost[metric + "_break_even_runs"] = math.ceil(spent / saving) if saving > 0 else None
    return cost


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workflow", type=Path)
    parser.add_argument("--port", type=int, default=8188)
    parser.add_argument("--modes", nargs="+", help="Override device-specific attention candidates")
    parser.add_argument("--anima-recipes", nargs="+", choices=["source","rot8","keepkv","middle","mlp"], default=[],
                        help="Compare Anima 1.2 in-memory quantization against the template's loader setting")
    parser.add_argument("--reference-mode", help="Use this registered attention mode for the baseline")
    parser.add_argument("--protect", nargs="+", type=int, default=[],
                        help="Early steps to protect in Anima auto mode, from 0 to 10")
    parser.add_argument("--fusion", action="store_true",
                        help="Compare Anima INT8 AdaLN/GELU or distilled MOSS INT8 projection fusion on and off")
    parser.add_argument("--kv-dtypes", nargs="+", choices=["default", "int8", "int4"], default=[],
                        help="Storage precision for QwenImage21Cache")
    parser.add_argument("--reuse", nargs="+", choices=["cpu", "cpu_fused", "cpu_int8", "gpu_int4", "gpu"], default=[],
                        help="Compare persistent Qwen 2.1 text or edit prefix caches across seeds")
    parser.add_argument("--steps", nargs="+", type=int, default=[])
    parser.add_argument("--trajectories", nargs="+", choices=["original", "refined"], default=[],
                        help="Compare original and corrected six/seven-step Anima trajectories")
    parser.add_argument("--last-sigmas", nargs="+", type=float, default=[],
                        help="Last noise levels for three-step FinbackMossSigmas")
    parser.add_argument("--group-sizes", nargs="+", type=int, choices=range(1, 9), default=[],
                        help="Compare H3 Image group sizes against single requests for the same seeds")
    parser.add_argument("--guidance", nargs="+", choices=["full", "quality", "fast", "joint32", "mix32"], default=[],
                        help="Guidance variants for FinbackSD15Sampler or FinbackMossSFTSampler")
    parser.add_argument("--quick", action="store_true",
                        help="Prioritize compatible combinations after history. Default to two configurations and two seeds.")
    parser.add_argument("--preset", choices=["lossless", "balanced", "fast"],
                        help="Quick local comparison with pixel-exact, tight or relaxed image limits")
    parser.add_argument("--expected-runs", type=int,
                        help="Estimate time over this many future executions. Small speed-only jobs can keep the input without calibration.")
    parser.add_argument("--repeats", type=int)
    parser.add_argument("--max-configs", type=int,
                        help="Limit new configurations attempted this invocation, including the baseline and failures")
    destination = parser.add_mutually_exclusive_group()
    destination.add_argument("--resume", type=Path, help="Resume a previous results folder on this server")
    destination.add_argument("--output", type=Path, help="Create a new run folder at this path")
    destination.add_argument("--reselect", type=Path, help="Re-evaluate a results folder offline using its original limits")
    destination.add_argument("--export-history", type=Path, metavar="RUN_DIR",
                             help="Write anonymous history.json offline in a completed run directory")
    parser.add_argument("--history", type=Path, nargs="+", help="Prioritize measured options from exported history files")
    parser.add_argument("--local-run", type=Path, help="Reuse a matching local preset result without submitting images")
    parser.add_argument("--within-percent", type=float,
                        help="Allow this percent over the fastest passing run for quality or the preferred resource (default 2 for --reselect)")
    parser.add_argument("--gpu", type=int, default=0, help="NVML device index")
    parser.add_argument("--profile", default="", help="Label for display mode and power settings")
    parser.add_argument("--max-vram-mib", type=int, help="Peak memory for the entire GPU")
    parser.add_argument("--min-free-ram-mib", type=int, help="Minimum available system RAM while sampling")
    parser.add_argument("--prefer", choices=["speed", "memory", "ram", "energy"], default="speed",
                        help="Minimize median time, peak VRAM or median GPU joules, or maximize remaining RAM")
    parser.add_argument("--tiles", type=int, nargs="+", default=[], help="VAE tile sizes, 0 for full decode")
    parser.add_argument("--decoders", nargs="+", choices=["native", "spatial", "fused", "polyphase", "guarded", "balanced", "fast"], default=[],
                        help="Anima or Qwen 2.1: native, spatial, fused, polyphase. MOSS 1024 square: native, polyphase, guarded (lossy, 4 steps). H3 640x384x124: native, balanced, fast.")
    parser.add_argument("--max-mae", type=float, help="Maximum per-image RGB MAE on [0,1] (default 0.02)")
    parser.add_argument("--lossless", action="store_true", help="Require identical RGB and alpha values for every measured frame")
    parser.add_argument("--max-patch-mae", type=float,
                        help="Maximum visible MAE in any 64px window at stride 32 on [0,1]")
    parser.add_argument("--max-alpha-error", type=int, help="Maximum absolute alpha difference at any pixel (0 to 255)")
    parser.add_argument("--min-edge-ratio", type=float, help="Minimum per-frame RMS luminance gradient relative to reference (0 to 1)")
    parser.add_argument("--min-local-contrast", type=float, help="Minimum local contrast retention over 32-pixel regions (0 to 1)")
    parser.add_argument("--min-ssim", type=float, help="Minimum per-image luminance SSIM (requires scikit-image)")
    parser.add_argument("--min-subject-ssim", type=float, help="Minimum SSIM weighted by visible coverage on black and white backgrounds")
    parser.add_argument("--min-transparent-fraction", type=float,
                        help="Require visible content and this fraction of pixels with alpha <= 8 per image")
    args = parser.parse_args()
    if args.local_run and (not args.preset or args.resume or args.history or args.reselect or args.export_history):
        parser.error("Use --local-run with --preset and a new output directory, without --history")
    if args.expected_runs is not None:
        if args.expected_runs < 1 or args.reselect or args.export_history:
            parser.error("--expected-runs needs a positive count for a live comparison")
    if args.preset:
        args.quick = True
        if args.preset == "lossless":
            args.lossless = True
        else:
            if args.lossless:
                parser.error("Use --preset lossless for exact comparisons")
            mae, patch_limit, contrast = (0.001, 0.01, 0.95) if args.preset == "balanced" else (0.02, 0.12, 0.80)
            if args.max_mae is None:
                args.max_mae = mae
            if args.max_patch_mae is None:
                args.max_patch_mae = patch_limit
            if args.min_local_contrast is None:
                args.min_local_contrast = contrast
            if args.max_alpha_error is None:
                args.max_alpha_error = 0
    if args.lossless:
        if args.reselect or args.export_history:
            parser.error("Use --lossless during measurement. Offline operations use the recorded limits.")
        if args.max_mae not in (None, 0) or args.max_alpha_error not in (None, 0):
            parser.error("--lossless requires zero RGB and alpha tolerances")
        args.max_mae = 0.0
        args.max_alpha_error = 0
    elif args.max_mae is None:
        args.max_mae = 0.02
    if args.quick:
        if args.reselect or args.export_history:
            parser.error("--quick is for live measurements")
        if args.max_configs is None:
            args.max_configs = 2
    if args.repeats is None:
        args.repeats = 2 if args.quick else 3
    if args.max_configs is not None:
        if args.max_configs < 1 or args.reselect or args.export_history:
            parser.error("--max-configs requires a positive integer during measurement")
    if args.min_transparent_fraction is not None:
        if not 0 < args.min_transparent_fraction < 1:
            parser.error("Use min-transparent-fraction strictly between 0 and 1")
        if args.reselect or args.export_history:
            parser.error("Set --min-transparent-fraction during measurement. Offline operations use the recorded limits.")
    if args.max_patch_mae is not None:
        if not 0 <= args.max_patch_mae <= 1:
            parser.error("Use max-patch-mae from 0 to 1")
        if args.reselect or args.export_history:
            parser.error("Set --max-patch-mae during measurement. Offline operations use the recorded limits.")
    if args.min_local_contrast is not None:
        if not 0 <= args.min_local_contrast <= 1:
            parser.error("Use min-local-contrast from 0 to 1")
        if args.reselect or args.export_history:
            parser.error("Set --min-local-contrast during measurement. Offline operations use the recorded limits.")
    if args.min_edge_ratio is not None:
        if not 0 <= args.min_edge_ratio <= 1:
            parser.error("Use min-edge-ratio from 0 to 1")
        if args.reselect or args.export_history:
            parser.error("Set --min-edge-ratio during measurement. Offline operations use the recorded limits.")
    if args.max_alpha_error is not None:
        if not 0 <= args.max_alpha_error <= 255:
            parser.error("Use max-alpha-error from 0 to 255")
        if args.reselect or args.export_history:
            parser.error("Set --max-alpha-error during measurement. Offline operations use the recorded limits.")
    if args.within_percent is not None and (args.export_history or not 0 <= args.within_percent <= 100):
        parser.error("Use --within-percent 0 to 100 during measurement or with --reselect")
    if args.min_subject_ssim is not None and (args.reselect or args.export_history):
        parser.error("Set --min-subject-ssim during measurement. Offline operations use the recorded limits.")
    if args.min_ssim is not None or args.min_subject_ssim is not None:
        if any(x is not None and not -1 <= x <= 1 for x in (args.min_ssim, args.min_subject_ssim)):
            parser.error("Use SSIM limits from -1 to 1")
        try:
            from skimage.metrics import structural_similarity
        except ImportError:
            parser.error("SSIM requires scikit-image in the environment running tune.py")
    else:
        structural_similarity = None
    if args.repeats < 1 or not 0 <= args.max_mae <= 1:
        parser.error("Use repeats >= 1 and max-mae from 0 to 1")
    if any(n < 1 for n in args.steps) or any(t and not 256 <= t <= 4096 for t in args.tiles):
        parser.error("Use positive steps and tile sizes of 0 or 256 to 4096")
    source = args.workflow.read_bytes()
    graph = json.loads(source.decode("utf-8-sig"))
    if "nodes" in graph:
        parser.error("Export the workflow in API format")
    if args.history and (args.reselect or args.export_history):
        parser.error("--history is for live measurements")
    if __package__:
        from . import tune_history
    else:
        import tune_history
    if args.export_history:
        previous = json.loads((args.export_history / "results.json").read_text(encoding="utf-8"))
        if not previous["runs"]:
            parser.error("Resume the interrupted baseline before exporting history")
        if previous["plan"]["workflow_sha256"] != hashlib.sha256(source).hexdigest():
            parser.error("Use the exact API template that produced these measurements")
        path = args.export_history / "history.json"
        try:
            tune_history.export(path, graph, previous)
        except (ValueError, FileExistsError) as exc:
            parser.error(str(exc))
        print(path)
        return
    fixed_guidance = ("FinbackSD15Sampler", "FinbackMossSFTSampler")
    sampler = find_node(graph, ("KSampler", "FinbackAnimaSampler", "SamplerCustom", "SamplerCustomAdvanced", *fixed_guidance))
    patch = accelerator_node(graph, sampler)
    kind = graph[sampler]["class_type"]
    plain_sft = kind == "KSampler" and tune_history.moss_sft_25(graph, graph[sampler]["inputs"])
    loader = None
    if args.anima_recipes:
        loader = find_node(graph, "FinbackAnimaLoader")
        if kind != "FinbackAnimaSampler" or graph[patch]["inputs"]["model"] != [loader, 0]:
            parser.error("Connect FinbackAnimaLoader to FinbackAccelerator for --anima-recipes")
    if args.protect and (kind != "FinbackAnimaSampler" or any(not 0 <= n <= 10 for n in args.protect)):
        parser.error("--protect requires FinbackAnimaSampler and values between 0 and 10")
    if plain_sft and args.guidance:
        if set(args.guidance) != {"mix32"} or args.steps:
            parser.error("Plain MOSS SFT supports --guidance mix32 at the original 25 steps")
    elif kind not in fixed_guidance and args.guidance:
        parser.error("--guidance requires FinbackSD15Sampler or FinbackMossSFTSampler")
    if not plain_sft and {"joint32", "mix32"}.intersection(args.guidance) and kind != "FinbackMossSFTSampler":
        parser.error("joint32 and mix32 require FinbackMossSFTSampler")
    if kind in fixed_guidance and args.steps:
        parser.error(f"{kind} uses a fixed schedule. Omit --steps.")
    if kind == "FinbackAnimaSampler" and any(not 4 <= n <= 10 for n in args.steps):
        parser.error("Anima Turbo requires 4 to 10 steps")
    decode = find_node(graph, ("VAEDecode", "VAEDecodeTiled", "FinbackDecode", "FinbackH3SpatialDecode"))
    output = find_node(graph, ("SaveImage", "FinbackSavePNG"))
    config = graph[sampler]["inputs"]
    step_node = sampler
    seed_node, seed_name = sampler, "seed"
    qwen_bands = False
    if kind in ("SamplerCustom", "SamplerCustomAdvanced"):
        step_node = config["sigmas"][0]
        schedule_node = graph[step_node]
        if (schedule_node["class_type"] == "FinbackCalibratedFlow"
                and schedule_node["inputs"]["mode"] in ("band4", "band5")):
            if args.steps:
                parser.error("Qwen band4 and band5 use fixed schedules. Omit --steps.")
            if (kind != "SamplerCustomAdvanced" or config["sampler"] != [step_node, 0]
                    or config["sigmas"] != [step_node, 1]
                    or schedule_node["inputs"]["model"] != graph[config["guider"][0]]["inputs"]["model"]):
                parser.error("Use the same Qwen model, sampler and sigmas as in qwen-band4.api.json")
            qwen_bands = True
        elif schedule_node["class_type"] == "FinbackQwenSigmas":
            if any(not 5 <= n <= 9 for n in args.steps):
                parser.error("Qwen Image 2.1 Turbo requires 5 to 9 steps")
        elif graph[step_node]["class_type"] == "SDTurboScheduler":
            if any(n > 10 for n in args.steps):
                parser.error("SDTurboScheduler requires 1 to 10 steps")
        elif graph[step_node]["class_type"] in ("Flux2Scheduler", "BasicScheduler"):
            if any(n > 4096 for n in args.steps):
                parser.error("Use a scheduler setting of 1 to 4096 steps")
        elif graph[step_node]["class_type"] == "FinbackZImageSigmas":
            if any(not 4 <= n <= 9 for n in args.steps):
                parser.error("Z-Image Turbo requires 4 to 9 steps")
        elif graph[step_node]["class_type"] == "FinbackMossSigmas":
            if any(n not in (3, 4) for n in args.steps):
                parser.error("MOSS with the four-step LoRA requires 3 or 4 steps")
        elif args.steps:
            parser.error("Custom samplers keep the workflow's sigma schedule. Omit --steps.")
        else:
            step_node = sampler
        seed_name = "noise_seed"
    if kind == "SamplerCustomAdvanced":
        seed_node = config["noise"][0]
        model = graph[config["guider"][0]]["inputs"]["model"]
    else:
        model = config["model"]
    cache_kind = graph[model[0]]["class_type"]
    moss_schedule = graph[step_node]["class_type"] == "FinbackMossSigmas"
    moss = moss_schedule or (kind == "KSampler" and tune_history.moss_four_step(graph, config))
    if args.fusion and not moss and kind != "FinbackAnimaSampler":
        parser.error("--fusion requires FinbackAnimaSampler, FinbackMossSigmas or four-step MOSS KSampler")
    moss_fused = moss and cache_kind == "FinbackMossFusion"
    if moss_fused:
        model = graph[model[0]]["inputs"]["model"]
    can_fuse_moss = moss and model == [patch, 0] and (
        not moss_schedule or graph[step_node]["inputs"]["model"] == model)
    if moss and (moss_fused or args.fusion) and not can_fuse_moss:
        parser.error("Feed FinbackMossSigmas directly from FinbackAccelerator and fuse only the sampling model")
    cache = model[0] if cache_kind in ("QwenImage21Cache", "FinbackQwenReuse") else None
    if args.kv_dtypes and cache_kind != "QwenImage21Cache":
        parser.error("--kv-dtypes requires QwenImage21Cache before the guider")
    if args.reuse and (not cache or not (qwen_bands or graph[step_node]["class_type"] == "FinbackQwenSigmas")):
        parser.error("--reuse requires a Qwen Image 2.1 template with a cache node")
    if cache or graph[model[0]]["class_type"] in ("ModelSamplingAuraFlow", "ModelSamplingSD3"):
        model = graph[model[0]]["inputs"]["model"]
    latent = graph[config["latent_image"][0]]
    frame_count = 1
    seed_stride = 1
    if latent["class_type"] in ("FinbackH3ImageBatch", "FinbackH3VideoPair"):
        if model != [seed_node, 0] or config["latent_image"] != [seed_node, 2] or config["noise"] != [seed_node, 1]:
            parser.error("Connect all three outputs of the same H3 multi-seed node")
        model = latent["inputs"]["model"]
    if latent["class_type"] == "FinbackH3ImageBatch":
        frame_count = latent["inputs"]["count"]
        if not isinstance(frame_count, int) or not 1 <= frame_count <= 8:
            parser.error("H3 Image requires a fixed number of 1 to 8 seeds")
        seed_stride = frame_count
    elif latent["class_type"] == "FinbackH3VideoPair":
        original = graph[latent["inputs"]["latent"][0]]
        if original["class_type"] != "EmptyMiniMaxH3LatentAV":
            parser.error("Use EmptyMiniMaxH3LatentAV for two H3 video seeds")
        seed_stride = 2
        latent = original
    if latent["class_type"] == "EmptyHunyuanLatentVideo":
        frame_count = latent["inputs"]["length"]
        if not isinstance(frame_count, int) or frame_count < 1 or (frame_count - 1) % 4:
            parser.error("Wan requires a fixed frame count of 4n + 1")
    elif latent["class_type"] in ("EmptyMiniMaxH3LatentAV", "MiniMaxH3ImageToVideo", "MiniMaxH3ReferenceToVideo"):
        frame_count = latent["inputs"]["length"]
        if not isinstance(frame_count, int) or frame_count < 5 or (frame_count - 5) % 17:
            parser.error("MiniMax H3 requires a fixed frame count of 17n + 5")
        frame_count *= seed_stride
    if (model != [patch, 0] or graph[decode]["inputs"]["samples"] != [sampler, 0]
            or graph[output]["inputs"]["images"] != [decode, 0]):
        parser.error("Connect Finback to the sampler, then VAE decode and SaveImage or FinbackSavePNG")
    seed = graph[seed_node]["inputs"][seed_name]
    initial_steps = graph[step_node]["inputs"].get("steps", 0)
    if not isinstance(seed, int) or not isinstance(initial_steps, int):
        parser.error("Use literal seed and steps")
    if args.trajectories and (kind != "FinbackAnimaSampler" or not {6, 7}.intersection([initial_steps, *args.steps])):
        parser.error("--trajectories needs FinbackAnimaSampler and a 6 or 7 step candidate")
    initial_trajectory = config.get("trajectory", "original")
    initial_sigma = None
    if args.last_sigmas:
        if graph[step_node]["class_type"] != "FinbackMossSigmas" or 3 not in [initial_steps, *args.steps]:
            parser.error("--last-sigmas requires the MOSS tuning template and three steps")
        initial_sigma = graph[step_node]["inputs"]["last_sigma"]
        if any(not 0.625 <= value <= 0.92 for value in [initial_sigma, *args.last_sigmas]):
            parser.error("Use MOSS noise levels between 0.625 and 0.92")
    group_sizes = [None]
    if args.group_sizes:
        if latent["class_type"] != "FinbackH3ImageBatch":
            parser.error("--group-sizes requires the H3 Image multi-seed template")
        group_sizes = list(dict.fromkeys([1, frame_count, *args.group_sizes]))
        seed_stride = max(group_sizes)
    original_tile = graph[decode]["inputs"].get("tile_size", 0)
    initial_decoder = graph[decode]["inputs"].get("mode", "native")
    if initial_decoder == "guarded":
        parser.error("Use native or polyphase as the reference and request --decoders guarded")

    def graph_for(run, compare_fusion):
        candidate = deepcopy(graph)
        if run.get("anima_recipe"):
            loader_id = find_node(graph, "FinbackAnimaLoader")
            candidate[loader_id]["inputs"]["recipe"] = run["anima_recipe"]
        candidate[patch]["inputs"]["mode"] = run["mode"]
        sampling = candidate[sampler]["inputs"]
        if moss and run.get("fuse", False) != moss_fused:
            moss_target = config["guider"][0] if kind == "SamplerCustomAdvanced" else sampler
            inputs = candidate[moss_target]["inputs"]
            if moss_fused:
                inputs["model"] = [patch, 0]
            else:
                key = str(max((int(k) for k in candidate if k.isdecimal()), default=0) + 1)
                candidate[key] = {"class_type": "FinbackMossFusion", "inputs": {"model": [patch, 0]}}
                inputs["model"] = [key, 0]
        if run.get("protect") is not None:
            sampling["protect"] = run["protect"]
            if "fuse" in run and (compare_fusion or run["fuse"] != sampling.get("fuse", False)):
                sampling["fuse"] = run["fuse"]
        if run.get("reuse"):
            candidate[cache] = {"class_type": "FinbackQwenReuse", "inputs": {"model": model, "mode": run["reuse"]}}
        elif run.get("kv_dtype") is not None:
            candidate[cache]["inputs"]["dtype"] = run["kv_dtype"]
        if run.get("steps"):
            candidate[step_node]["inputs"]["steps"] = run["steps"]
        if "trajectory" in run:
            sampling["trajectory"] = run["trajectory"]
        if run.get("last_sigma") is not None:
            candidate[step_node]["inputs"]["last_sigma"] = run["last_sigma"]
        if run.get("group_size") is not None:
            candidate[seed_node]["inputs"]["count"] = run["group_size"]
        if run.get("guidance"):
            if plain_sft:
                if run["guidance"] != "mix32" or sampling["steps"] != 25:
                    raise ValueError("Incompatible MOSS SFT schedule")
                sampling = {k: sampling[k] for k in ("model", "positive", "negative", "latent_image", "seed")}
                candidate[sampler] = {"class_type": "FinbackMossSFTSampler", "inputs": sampling}
            sampling["mode"] = run["guidance"]
        tile = run["tile"]
        decoder = run.get("decoder", "native")
        if tile != original_tile or decoder != initial_decoder:
            vae = candidate[decode]
            vae["inputs"] = {key: vae["inputs"][key] for key in ("samples", "vae")}
            if decoder in ("balanced", "fast"):
                vae["class_type"] = "FinbackH3SpatialDecode"
                vae["inputs"]["mode"] = decoder
            elif decoder != "native":
                vae["class_type"] = "FinbackDecode"
                vae["inputs"].update(mode=decoder, tile_size=tile)
            elif tile:
                vae["class_type"] = "VAEDecodeTiled"
                vae["inputs"].update(tile_size=tile, overlap=64, temporal_size=64, temporal_overlap=8)
            else:
                vae["class_type"] = "VAEDecode"
        return candidate

    if args.reselect:
        previous = json.loads((args.reselect / "results.json").read_text(encoding="utf-8"))
        if previous["plan"]["workflow_sha256"] != hashlib.sha256(source).hexdigest():
            parser.error("Use the exact API template that produced these measurements")
        percent = 2.0 if args.within_percent is None else args.within_percent
        try:
            fastest, winner = near_fastest(previous, percent, prefer=args.prefer)
        except ValueError as exc:
            parser.error(str(exc))
        path = args.reselect / "balanced.api.json"
        compare_fusion = len({r.get("fuse", False) for r in previous["runs"]}) > 1
        write_json(path, graph_for(winner, compare_fusion))
        print(f"{path}: fastest {fastest:.3f}s, within {percent:g}%",
              {k: v for k, v in winner.items() if k != "samples"})
        return
    folder = args.resume or args.output or args.workflow.parent / time.strftime("finback-%Y%m%d-%H%M%S")
    # Compare two warm configurations at a hypothetical 2x speedup. Credit the
    # baseline warmup to both options. Calibration images are not deliverables.
    if (args.expected_runs is not None and args.preset and not args.resume and not args.local_run
            and args.prefer == "speed" and args.within_percent is None
            and args.max_vram_mib is None and args.min_free_ram_mib is None
            and args.min_transparent_fraction is None and not args.reference_mode
            and args.expected_runs <= 3 * args.repeats + 1):
        folder.mkdir()
        (folder / "fallback.api.json").write_bytes(source)
        (folder / "selected.api.json").write_bytes(source)
        write_json(folder / "decision.json", dict(
            decision="keep_input", measured=False, preset=args.preset, expected_runs=args.expected_runs,
            assumed_speedup=2, repeats=args.repeats, break_even_runs=3 * args.repeats + 1,
            workflow_sha256=hashlib.sha256(source).hexdigest()))
        print(f"{folder}: kept input without measurement. Even 2x speed is projected to give no net saving.")
        return
    server = Comfy(args.port)
    queue = json.loads(server.read("/queue"))
    if queue["queue_running"] or queue["queue_pending"]:
        parser.error("Run the test on an idle server")
    if kind == "FinbackAnimaSampler" and "refined" in [initial_trajectory, *args.trajectories]:
        inputs = json.loads(server.read("/object_info/FinbackAnimaSampler"))[kind]["input"]
        if not any("trajectory" in fields for fields in inputs.values()):
            parser.error("Update Finback and restart ComfyUI to enable the refined trajectory")
    info = json.loads(server.read("/object_info/FinbackAccelerator"))["FinbackAccelerator"]
    mode_info = info["input"]["required"]["mode"][1]
    allowed = mode_info["options"]
    if "finback_backends" in mode_info:
        registered = mode_info["finback_backends"]
        available = ["quality", "auto", "native", "h3_sol", "h3_reuse24", "h3_reuse",
                     "h3_fused", "h3_fused_split", "h3_fused_reuse", *registered]
        if "comfy_kitchen_int8" in registered:
            available.append("zimage_late")
        allowed = [m for m in allowed if m in available]
    stats = json.loads(server.read("/system_stats"))
    device = [dict(name=d["name"], type=d["type"], total=d["vram_total"]) for d in stats["devices"]]
    nvidia = device and device[0]["type"] == "cuda" and "NVIDIA" in device[0]["name"].upper()
    read_vram, server.read_mj = gpu_readers(args.gpu) if nvidia else (None, None)
    started = time.monotonic()
    start_mj = server.read_mj() if server.read_mj else None
    if args.prefer == "energy" and server.read_mj is None:
        parser.error("Energy selection requires a local NVIDIA GPU with an NVML energy counter and pynvml")
    if (args.max_vram_mib is not None or args.prefer == "memory") and read_vram is None:
        parser.error("VRAM selection requires a local NVIDIA server, pynvml and a valid GPU index")
    if (args.min_free_ram_mib is not None or args.prefer == "ram") and server.read_ram is None:
        parser.error("System RAM selection requires psutil on the ComfyUI host")
    schedule = "FinbackQwenSigmas" if qwen_bands else graph[step_node]["class_type"]
    quick_decoder = initial_decoder
    quick_fuse = moss_fused
    quick_reuse = None
    if args.quick and nvidia and latent["inputs"].get("batch_size") == 1:
        # Try a same-schedule combination before spending the budget on single-axis changes.
        if can_fuse_moss and initial_steps == 4:
            quick_fuse = True
            if not moss_fused:
                args.fusion = True
        default_speed = args.prefer == "speed" and not any((
            args.modes, args.reference_mode, args.steps, args.tiles, args.decoders, args.fusion
        ))
        if default_speed and plain_sft and args.preset == "fast" and not args.guidance:
            args.guidance = ["mix32"]
        if ((args.prefer == "energy" or default_speed) and not args.reuse and not args.kv_dtypes
                and kind == "SamplerCustomAdvanced" and cache_kind == "QwenImage21Cache"
                and schedule == "FinbackQwenSigmas" and initial_steps == 7 and not schedule_node["inputs"].get("edit")
                and model == [patch, 0] and graph[patch]["inputs"]["mode"] == "native"
                and graph[cache]["inputs"]["dtype"] == "default"
                and graph[config["guider"][0]]["class_type"] == "BasicGuider"
                and graph[config["sampler"][0]]["inputs"].get("sampler_name") == "euler"
                and latent["class_type"] == "EmptyLatentImage"
                and (latent["inputs"].get("width"), latent["inputs"].get("height")) == (1024, 1024)):
            quick_reuse = "cpu_fused"
            args.reuse = [quick_reuse]
        if (initial_decoder == "native" and args.max_mae > 0
                and not original_tile and not any(args.tiles)):
            size = (latent["inputs"].get("width"), latent["inputs"].get("height"))
            if (moss and (moss_schedule or "polyphase" in args.decoders)
                    and initial_steps == 4 and size == (1024, 1024)
                    and (not args.decoders or "polyphase" in args.decoders)):
                quick_decoder = "polyphase"
            elif (kind == "FinbackAnimaSampler" and args.prefer == "memory"
                    and (not args.decoders or "fused" in args.decoders)):
                quick_decoder = "fused"
            if not args.decoders and quick_decoder != initial_decoder:
                args.decoders = [quick_decoder]
    if args.decoders or graph[decode]["class_type"] == "FinbackH3SpatialDecode":
        requested_decoders = {initial_decoder, *args.decoders}
        if latent["class_type"] == "EmptyMiniMaxH3LatentAV":
            shape = tuple(latent["inputs"].get(key) for key in ("width", "height", "length"))
            if shape != (640, 384, 124) or seed_stride != 1 or original_tile or args.tiles:
                parser.error("H3 spatial decoding needs one 640x384x124 clip without --tiles")
            if requested_decoders - {"native", "balanced", "fast"}:
                parser.error("H3 video supports --decoders native balanced fast")
            if requested_decoders - {"native"} and (not device or device[0]["type"] != "cuda"):
                parser.error("H3 spatial decoding needs a CUDA device")
        elif moss or schedule == "FinbackMossSFTSampler":
            if requested_decoders - {"native", "polyphase", "guarded"}:
                parser.error("MOSS supports --decoders native polyphase guarded")
            if "guarded" in requested_decoders and (
                    not moss or initial_steps != 4 or any(n != 4 for n in args.steps) or args.max_mae == 0):
                parser.error("Guarded decoding requires four-step MOSS distillation and a positive MAE allowance")
            shape = tuple(latent["inputs"].get(key) for key in ("width", "height", "batch_size"))
            if requested_decoders - {"native"} and (shape != (1024, 1024, 1) or original_tile or any(args.tiles) or not nvidia):
                parser.error("MOSS polyphase and guarded require a single 1024 square image on NVIDIA CUDA with whole-image decoding")
        elif schedule not in ("FinbackAnimaSampler", "FinbackQwenSigmas"):
            parser.error("--decoders requires an Anima, MOSS, Qwen or H3 video template")
        elif requested_decoders - {"native", "spatial", "fused", "polyphase"}:
            parser.error("Anima and Qwen support --decoders native spatial fused polyphase")
    if args.modes is None:
        args.modes = default_modes(device, schedule, allowed)
    if args.reference_mode:
        graph[patch]["inputs"]["mode"] = args.reference_mode
    requested = {graph[patch]["inputs"]["mode"], *args.modes}
    if "zimage_late" in requested and schedule != "FinbackZImageSigmas":
        parser.error("Use zimage_late with the Z-Image Turbo template")
    reuse_modes = {"h3_reuse24", "h3_reuse", "h3_fused_reuse"}
    if requested.intersection(reuse_modes | {"h3_sol", "h3_fused", "h3_fused_split"}) and (
            latent["class_type"] != "EmptyMiniMaxH3LatentAV" or seed_stride != 1):
        parser.error("Use H3 video modes with the single-clip MiniMax H3 text-to-video template")
    if requested.intersection(reuse_modes) and (
            kind != "SamplerCustomAdvanced" or graph[config["guider"][0]]["class_type"] != "BasicGuider"
            or graph[config["sampler"][0]]["inputs"].get("sampler_name") != "euler"
            or initial_steps != 4):
        parser.error("Use H3 block reuse with four Euler steps and BasicGuider")
    if requested - set(allowed):
        parser.error(f"Available modes: {allowed}")
    initial_fuse = moss_fused if moss else config.get("fuse", False)
    if args.protect and "auto" not in requested and not (initial_fuse or args.fusion):
        parser.error("--protect requires auto attention or Anima fusion")
    initial_guide = config["mode"] if kind in fixed_guidance else None
    initial_kv = graph[cache]["inputs"]["dtype"] if cache_kind == "QwenImage21Cache" else None
    initial_reuse = graph[cache]["inputs"]["mode"] if cache_kind == "FinbackQwenReuse" else None
    initial_cache = (initial_kv, initial_reuse)
    initial_protect = config["protect"] if kind == "FinbackAnimaSampler" else None
    initial_recipe = graph[loader]["inputs"]["recipe"] if loader is not None else None
    initial_mode = graph[patch]["inputs"]["mode"]
    baseline = (initial_recipe, initial_mode, initial_steps, original_tile, initial_guide,
                initial_cache, initial_protect, initial_decoder, initial_fuse, initial_sigma, group_sizes[0], initial_trajectory)
    recipes = dict.fromkeys([initial_recipe, *args.anima_recipes])
    modes = dict.fromkeys([initial_mode, *args.modes])
    steps = dict.fromkeys([initial_steps, *args.steps])
    trajectories = dict.fromkeys([initial_trajectory, *args.trajectories])
    schedules = [(count, initial_sigma, path) for count in steps for path in trajectories
                 if count in (6, 7) or path == initial_trajectory]
    schedules.extend((3, value, initial_trajectory) for value in dict.fromkeys(args.last_sigmas) if value != initial_sigma)
    tiles = dict.fromkeys([original_tile, *args.tiles])
    guides = dict.fromkeys([initial_guide, *args.guidance])
    caches = {initial_cache: None}
    caches.update(dict.fromkeys((k, None) for k in args.kv_dtypes))
    caches.update(dict.fromkeys((None, mode) for mode in args.reuse))
    guards = dict.fromkeys([initial_protect, *args.protect])
    decoders = dict.fromkeys([initial_decoder, *args.decoders])
    fusions = [initial_fuse, not initial_fuse] if args.fusion else [initial_fuse]
    plan = dict(workflow_sha256=hashlib.sha256(source).hexdigest(),
                hardware=machine(args.gpu), profile=args.profile, comfy=stats["system"].get("comfyui_version"),
                devices=device, torch=stats["system"].get("pytorch_version"), os=stats["system"].get("os"),
                repeats=args.repeats, gpu=args.gpu, max_mae=args.max_mae, max_vram_mib=args.max_vram_mib)
    if args.prefer != "speed":
        plan["prefer"] = args.prefer
    if args.within_percent is not None:
        plan["within_percent"] = args.within_percent
    if args.min_free_ram_mib is not None:
        plan["min_free_ram_mib"] = args.min_free_ram_mib
    if args.reference_mode:
        plan["reference_mode"] = args.reference_mode
    if args.min_ssim is not None:
        plan["min_ssim"] = args.min_ssim
    if args.max_alpha_error is not None:
        plan["max_alpha_error"] = args.max_alpha_error
    if args.min_edge_ratio is not None:
        plan["min_edge_ratio"] = args.min_edge_ratio
    if args.min_local_contrast is not None:
        plan["min_local_contrast"] = args.min_local_contrast
    if args.max_patch_mae is not None:
        plan["max_patch_mae"] = args.max_patch_mae
    if args.min_subject_ssim is not None:
        plan["min_subject_ssim"] = args.min_subject_ssim
    if args.min_transparent_fraction is not None:
        plan["min_transparent_fraction"] = args.min_transparent_fraction
    if args.group_sizes:
        plan["burst_images"] = seed_stride
    result_path = folder / "results.json"
    report = {"plan": plan, "runs": [], "plugin_sha256": plugin_digest()}
    axes = (recipes, modes, schedules, tiles, guides, caches, guards, decoders, fusions, group_sizes)
    if args.local_run:
        try:
            local = json.loads((args.local_run / "results.json").read_bytes())
            if local["plan"] != plan or local.get("plugin_sha256") != report["plugin_sha256"]:
                parser.error("Local workflow, system, plugin or limits changed. Omit --local-run to measure again.")
            winner = local["best"]
            measured = next(r for r in local["runs"] if {k:v for k,v in r.items() if k != "samples"} == winner)
            options = tune_history.features(measured)
            if not meets_limits(measured, plan) or not tune_history.parts_for(options, axes, initial_sigma):
                parser.error("Previous selection falls outside the current search or limits")
            options = {key: value for key, value in options.items() if key in measured}
            candidate = graph_for(options, args.fusion)
        except (ValueError, OSError, TypeError, KeyError, StopIteration, IndexError):
            parser.error("Use a completed local preset run with a measured selection")
        folder.mkdir()
        (folder / "fallback.api.json").write_bytes(source)
        write_json(folder / "selected.api.json", candidate)
        write_json(folder / "decision.json", dict(
            decision="reuse_local", measured=False, preset=args.preset,
            workflow_sha256=plan["workflow_sha256"], plugin_sha256=report["plugin_sha256"],
            previous_median_s=winner["median_s"], options=options))
        print(f"{folder}: reused a matching local measurement. No new images submitted.")
        return
    priority = None
    if args.quick and (quick_reuse or quick_decoder != initial_decoder or quick_fuse != moss_fused):
        quick_cache = (None, quick_reuse) if quick_reuse else initial_cache
        priority = (initial_recipe, initial_mode, schedules[0], original_tile, initial_guide,
                    quick_cache, initial_protect, quick_decoder, initial_fuse or quick_fuse, group_sizes[0])
    try:
        if args.history or priority:
            combinations = tune_history.ordered(args.history or (), graph, plan, axes, priority=priority)
        else:
            combinations = itertools.product(*axes)
    except (ValueError, TypeError, KeyError, IndexError, OSError) as exc:
        parser.error(f"Invalid tuning history: {exc}")
    references = []
    def score(result):
        if args.prefer == "energy":
            return result["median_gpu_j"], result["median_s"]
        if args.prefer == "memory":
            return result["peak_mib"], result["median_s"]
        if args.prefer == "ram":
            return -result["free_ram_mib"], result["median_s"]
        return result["median_s"], result["max_mae"]

    best = None
    completed = set()
    if args.resume:
        digest = report["plugin_sha256"]
        report = json.loads(result_path.read_text(encoding="utf-8"))
        if report.get("plugin_sha256") != digest:
            report.pop("plugin_sha256", None)
        if report["plan"] != plan:
            parser.error("Use the original workflow, system, repeat count and quality/memory limits to resume")
        if report["runs"]:
            references = [keep_reference(row, server.frames(row)) for row in report["runs"][0]["samples"]]
        previous = list(report["runs"])
        if args.max_configs is not None:
            # A persistent backend failure must not consume every small resume budget.
            previous.extend(report.get("failures", []))
        completed = {(run.get("anima_recipe", initial_recipe), run["mode"], run["steps"] or 0, run["tile"], run.get("guidance", initial_guide),
                      (run.get("kv_dtype"), run.get("reuse")), run.get("protect", initial_protect), run.get("decoder", "native"),
                      run.get("fuse", False), run.get("last_sigma", initial_sigma), run.get("group_size"),
                      run.get("trajectory", initial_trajectory))
                     for run in previous}
        if "best" in report:
            best = score(report["best"])
    else:
        folder.mkdir()
        (folder / "fallback.api.json").write_bytes(source)
    prior_cost = report.get("calibration")

    def checkpoint():
        # A legacy session has no complete cost history. Avoid projecting a partial bill.
        if not args.resume or prior_cost is not None:
            end_mj = server.read_mj() if server.read_mj else None
            joules = None
            if start_mj is not None and end_mj is not None and end_mj > start_mj:
                joules = (end_mj - start_mj) / 1000
            report["calibration"] = calibration_cost(report, time.monotonic() - started, joules, prior_cost)
            cost = report["calibration"]
            if args.expected_runs is not None and "time_break_even_runs" in cost:
                saving = report["runs"][0]["median_s"] - report["best"]["median_s"]
                cost["expected_runs"] = args.expected_runs
                cost["projected_net_seconds_saved"] = saving * args.expected_runs - cost["seconds"]
        write_json(result_path, report)

    attempted = 0
    for parts in combinations:
        recipe, mode, (count, sigma, trajectory), tile, guide, (kv, reuse), protect, decoder, fuse, group_size = parts
        selection = (recipe, mode, count, tile, guide, (kv, reuse), protect, decoder, fuse, sigma, group_size, trajectory)
        if selection in completed:
            continue
        if mode in reuse_modes and count != 4:
            continue
        if recipe == "source" and fuse and fuse != initial_fuse:
            continue
        if fuse != initial_fuse and protect is not None and protect >= count:
            continue
        if protect != initial_protect:
            if (mode != "auto" and not fuse) or protect > count or protect == min(initial_protect, count):
                continue
        if args.max_configs is not None and attempted >= args.max_configs:
            print(f"Stopped at {attempted} new configurations. Use --resume to measure more.")
            break
        attempted += 1
        settings = {}
        if kind == "FinbackAnimaSampler" and ("trajectory" in config or trajectory != "original"):
            settings["trajectory"] = trajectory
        if sigma is not None and count == 3:
            settings["last_sigma"] = sigma
        if group_size is not None:
            settings["group_size"] = group_size
        options = dict(mode=mode, steps=count, tile=tile, decoder=decoder, guidance=guide,
                       anima_recipe=recipe, kv_dtype=kv, reuse=reuse, protect=protect, fuse=fuse, **settings)
        candidate = graph_for(options, args.fusion)
        params = candidate[seed_node]["inputs"]
        save = candidate[output]["inputs"]
        save["filename_prefix"] = f"{folder.name}/{mode}-{count}-{tile}" + (f"-{guide}" if guide else "")
        if "last_sigma" in settings:
            save["filename_prefix"] += f"-sigma{sigma}"
        if trajectory == "refined":
            save["filename_prefix"] += "-refined"
        if group_size is not None:
            save["filename_prefix"] += f"-group{group_size}"
        if recipe:
            save["filename_prefix"] += "-" + recipe
        if kv:
            save["filename_prefix"] += "-" + kv
        if reuse:
            save["filename_prefix"] += "-reuse-" + reuse
        if protect is not None and (mode == "auto" or fuse):
            save["filename_prefix"] += f"-p{protect}"
        if fuse:
            save["filename_prefix"] += "-moss-fused" if moss else "-adaln"
        if decoder != "native":
            save["filename_prefix"] += "-" + decoder
        rows = []
        if report.get("calibration"):
            # A hard stop during the next trial leaves a usable selection but a partial bill.
            recorded = report["calibration"]
            partial = dict(seconds=recorded["seconds"], gpu_j=recorded.get("gpu_j"), incomplete=True)
            write_json(result_path, dict(report, calibration=partial))
        for i in range(-1, args.repeats):
            params[seed_name] = (seed + i * seed_stride) % (1 << 64)
            try:
                if group_size is not None:
                    row, frames = server.burst(candidate, seed_node, seed_stride, sampler, decode, output, read_vram)
                else:
                    row, frames = server.submit(candidate, sampler, decode, output, read_vram, frame_count)
            except InterruptedError as exc:
                # A cancelled measurement says nothing about backend compatibility.
                checkpoint()
                raise SystemExit(f"Calibration interrupted. Retry with --resume {folder}") from exc
            except RuntimeError as exc:
                if selection == baseline:
                    raise
                failure = dict(mode=mode, anima_recipe=recipe, steps=count, tile=tile, guidance=guide, kv_dtype=kv, reuse=reuse,
                               protect=protect, decoder=decoder, fuse=fuse, seed=params[seed_name], error=str(exc)[:800], **settings)
                report.setdefault("failures", []).append(failure)
                checkpoint()
                print("Skipped", failure, flush=True)
                break
            if i < 0:
                warmup = row
                del frames
                continue
            if selection == baseline:
                references.append(keep_reference(row, frames))
                reference = frames
            else:
                reference = references[i]
                if isinstance(reference, VideoReference):
                    reference = reference.compare(server, frames)
            row["seed"] = params[seed_name]
            row.update(frame_metrics(frames, reference, structural_similarity,
                                     measure_edges=args.min_edge_ratio is not None,
                                     measure_local=args.min_local_contrast is not None,
                                     measure_patch=args.max_patch_mae is not None,
                                     measure_subject=args.min_subject_ssim is not None,
                                     measure_transparency=args.min_transparent_fraction is not None))
            del frames, reference
            rows.append(row)
        if len(rows) != args.repeats:
            continue
        median = statistics.median(row["seconds"] for row in rows)
        worst = max(row["mae"] for row in rows)
        peak = max((row["peak_mib"] for row in rows if row["peak_mib"] is not None), default=None)
        remaining = min((row["free_ram_mib"] for row in rows if row["free_ram_mib"] is not None), default=None)
        summary = dict(mode=mode, steps=count or None, tile=tile, decoder=decoder,
                       warmup_s=warmup["seconds"], warmup_peak_mib=warmup["peak_mib"],
                       warmup_free_ram_mib=warmup["free_ram_mib"], median_s=median,
                       max_mae=worst, peak_mib=peak, free_ram_mib=remaining, samples=rows, **settings)
        if group_size is not None:
            summary["seconds_per_image"] = median / seed_stride
        if all("gpu_j" in row for row in rows):
            summary["median_gpu_j"] = statistics.median(row["gpu_j"] for row in rows)
            if group_size is not None:
                summary["gpu_j_per_image"] = summary["median_gpu_j"] / seed_stride
        elif args.prefer == "energy":
            raise RuntimeError("Incomplete GPU energy samples. Check the NVML counter and resume.")
        if guide:
            summary["guidance"] = guide
        if recipe:
            summary["anima_recipe"] = recipe
        if kv:
            summary["kv_dtype"] = kv
        if reuse:
            summary["reuse"] = reuse
        if protect is not None:
            summary["protect"] = protect
        if protect is not None or moss:
            summary["fuse"] = fuse
        if args.min_ssim is not None:
            summary["min_ssim"] = min(row["ssim"] for row in rows)
        if args.min_edge_ratio is not None:
            summary["min_edge_ratio"] = min(row["edge_retention"] for row in rows)
        if args.min_local_contrast is not None:
            summary["min_local_contrast"] = min(row["local_contrast"] for row in rows)
        if args.max_patch_mae is not None:
            summary["max_patch_mae"] = max(row["patch_mae"] for row in rows)
        if args.min_subject_ssim is not None:
            summary["min_subject_ssim"] = min(row["subject_ssim"] for row in rows)
            summary["min_alpha_iou"] = min(row["alpha_iou"] for row in rows)
        if args.min_transparent_fraction is not None:
            summary["min_transparent_fraction"] = min(row["transparent_fraction"] for row in rows)
        summary["max_alpha_error"] = max(row["max_alpha_error"] for row in rows)
        summary["max_alpha_mae"] = max(row["alpha_mae"] for row in rows)
        report["runs"].append(summary)
        extra = f"protect={protect} fuse={fuse}" if protect is not None else guide or kv or reuse or ""
        if moss:
            extra = f"fuse={fuse}"
        if recipe:
            extra = recipe + " " + extra
        if settings:
            extra += " " + " ".join(f"{key}={value}" for key, value in settings.items())
        print(f"{mode:20} {count or 'fixed'} steps {extra}   {decoder} tile={tile}   {median:.3f}s   max MAE {worst:.4f}   {peak} MiB", flush=True)
        if args.prefer == "ram" and remaining is None:
            raise RuntimeError("Missing system RAM samples")
        if args.prefer == "memory" and peak is None:
            raise RuntimeError("Missing VRAM samples")
        if meets_limits(summary, plan):
            winner = None
            if args.within_percent is not None:
                # A newly faster result can exclude the incumbent and promote an older run.
                _, winner = near_fastest(report, args.within_percent, prefer=args.prefer)
            elif best is None or score(summary) < best:
                winner = summary
            if winner is not None:
                best = score(winner)
                report["best"] = {key: val for key, val in winner.items() if key != "samples"}
                write_json(folder / "selected.api.json", graph_for(winner, args.fusion))
        checkpoint()
    print(folder, report.get("best", "No candidate met all limits"))
    if "calibration" in report:
        cost = report["calibration"]
        print(f"Calibration: {cost['seconds']:.2f}s", end="")
        if cost["gpu_j"] is not None:
            print(f", {cost['gpu_j']:.1f} GPU J", end="")
        print()
        if cost.get("incomplete"):
            print("Partial calibration cost after interruption. Break-even estimate unavailable.")
        for metric in ("time", "energy"):
            key = metric + "_break_even_runs"
            if key in cost:
                runs = cost[key]
                estimate = f"{runs} equivalent runs" if runs else "no measured saving"
                print(f"Estimated {metric} break-even at calibration medians: {estimate}")


if __name__ == "__main__":
    main()

"""Fold the local H3 turbo adapter into a Comfy-native SmoothQuant FP4 checkpoint."""
import argparse
import json
import os
from pathlib import Path
import shutil
import struct
import tempfile
import time

import torch

from comfy_kitchen.backends.eager.w4a8_int8 import _dequant_int4_grouped_to_int8
from pack import Writer, DTYPES, convert, open_weights


def header(stream):
    length, = struct.unpack("<Q", stream.read(8))
    data = json.loads(stream.read(length))
    data.pop("__metadata__", None)
    return data


class WeightStream:
    """Read a layer at a time without reserving file-sized Windows commit."""
    def __init__(self, stream):
        self.stream = stream
        self.tensors = header(stream)
        self.start = stream.tell()
        self.dtypes = {name:dtype for dtype,name in DTYPES.items()}

    def get_tensor(self, name):
        spec = self.tensors[name]
        start, end = spec["data_offsets"]
        self.stream.seek(self.start + start)
        buf = bytearray(end - start)
        if self.stream.readinto(buf) != len(buf):
            raise EOFError(name)
        return torch.frombuffer(buf, dtype=self.dtypes[spec["dtype"]]).reshape(spec["shape"])


def unpack(get, grouped):
    codes = get("weight")
    if grouped:
        rel = get("weight_s_rel")
        scale = get("weight_s_channel")
        weights = torch.empty((len(codes), rel.shape[1]*32), dtype=torch.int8, device="cuda")
        for j in range(0, len(codes), 1024):
            part = slice(j, j + 1024)
            weights[part] = _dequant_int4_grouped_to_int8(codes[part], rel[part], None, 32)
    else:
        weights = codes
        scale = get("weight_scale")
    return torch.ops.comfy_kitchen.dequantize_int8_convrot_weight_dtype(weights, scale.view(-1, 1), 256, 2)


def fold(weight, lora, stem, strength):
    prefix = "diffusion_model." + stem + "."
    a = lora.get_tensor(prefix+"lora_A.weight").cuda()
    b = lora.get_tensor(prefix+"lora_B.weight").cuda()
    alpha = lora.get_tensor(prefix+"alpha").item()
    weight.addmm_(b, a, alpha=strength*alpha/a.shape[0])


def encode(writer, weight, act, stem, edges):
    if stem.startswith("token_refiner."):
        writer.layer(stem, *convert(weight, "rot8"))
        return
    block = int(stem.split(".")[1])
    if block < edges or block >= 50 - edges:
        writer.layer(stem, *convert(weight, "fp8"))
        return
    rms = torch.linalg.vector_norm(weight, dim=0, dtype=torch.float32) / (weight.shape[0] ** .5)
    smooth = (act.get_tensor(stem).cuda().float() / rms.clamp_min(1e-8)).sqrt()
    smooth = (smooth / smooth.mean()).clamp_(.25, 4.)
    weight.mul_(smooth.bfloat16())
    conf, tensors = convert(weight, "nvfp4")
    tensors["pre_quant_scale"] = smooth.reciprocal().bfloat16()
    assert torch.isfinite(tensors["weight_scale_2"]).item()
    writer.layer(stem, conf, tensors)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path, help="MiniMax H3 FL2VA pruned W6A8")
    parser.add_argument("adapter", type=Path, help="FL2V Turbo v1.3 ComfyUI BF16")
    parser.add_argument("scales", type=Path, help="H3 activation scales (200 layers)")
    parser.add_argument("output", type=Path, help="New ComfyUI .safetensors file")
    parser.add_argument("--mixed", action="store_true", help="FP8 for the first/last four blocks, Turbo strength 0.8")
    args = parser.parse_args()
    edges = 4 if args.mixed else 0
    strength = 0.8 if args.mixed else 1.0
    dest = args.output
    start = time.monotonic()
    if dest.suffix != ".safetensors" or dest.exists():
        parser.error("Specify a new .safetensors file")
    dest.parent.mkdir(exist_ok=True, parents=True)
    if shutil.disk_usage(dest.parent).free < 14 * 2**30:
        parser.error("At least 14 GiB free space needed for conversion")
    with tempfile.TemporaryDirectory(prefix=".finback-h3-", dir=dest.parent) as stage:
        partial = Path(stage) / "model.partial"
        write_weights(args, partial, start, edges, strength)
        if os.name == "nt":
            partial.rename(dest)
        else:
            os.link(partial, dest)
    print(dest, dest.stat().st_size, round(time.monotonic()-start,1))


def write_weights(args, partial, start, edges, strength):
    with args.source.open("rb") as stream, args.adapter.open("rb") as lora_file, open_weights(args.scales) as act, partial.open("xb") as out:
        f = WeightStream(stream)
        lora = WeightStream(lora_file)
        writer = Writer(out)
        untouched = set(f.tensors)
        stems = sorted(k.removesuffix(".comfy_quant") for k in f.tensors if k.endswith(".comfy_quant"))
        if len(stems) != 209 or len(lora.tensors) != 624 or len(act.keys()) != 200:
            raise ValueError("Expected FL2VA W6A8, 208 Turbo adapter layers and 200 scale vectors")
        for i, stem in enumerate(stems):
            def get(name):
                k = stem+"."+name
                untouched.remove(k)
                return f.get_tensor(k).cuda()

            desc = json.loads(f.get_tensor(stem+".comfy_quant").numpy().tobytes())
            grouped = stem+".weight_s_rel" in untouched
            expected = {"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": 256}
            if grouped:
                expected.update(format="w6a8_int8", group_size=32)
            if desc != expected:
                raise ValueError(f"Unexpected quantization for {stem}: {desc}")
            untouched.remove(stem+".comfy_quant")
            weight = unpack(get, grouped)
            if stem == "final_layer.video_out":
                writer.add(stem+".weight", weight)
            else:
                fold(weight, lora, stem, strength)
                encode(writer, weight, act, stem, edges)
            del weight
            if i % 40 == 0:
                print(i, round(time.monotonic()-start,1))
        for k in sorted(untouched, key=lambda k: (not f.tensors[k]["dtype"].endswith("32"), k)):
            writer.add(k, f.get_tensor(k))
        writer.finalize({})
    with partial.open("rb") as stream:
        directory = header(stream)
        if sum(k.endswith("pre_quant_scale") for k in directory) != 200 - edges * 8:
            raise ValueError("Missing activation scales in H3 output")
        end = max(item["data_offsets"][1] for item in directory.values())
        if end + stream.tell() != partial.stat().st_size:
            raise ValueError("H3 output size differs from the tensor directory")


if __name__ == "__main__":
    main()

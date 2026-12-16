"""Create a separate, streamed ComfyUI weight file for measured model layouts."""
import argparse
import hashlib
import json
import math
import os
import struct
import sys
import tempfile
import time
import zlib
from pathlib import Path

import torch
from safetensors import safe_open
from comfy_kitchen.tensor.int8 import TensorWiseINT8Layout


DTYPES = {torch.float32: "F32", torch.bfloat16: "BF16", torch.float16: "F16",
          torch.uint8: "U8", torch.int8: "I8", torch.float8_e4m3fn: "F8_E4M3"}
HEADER_BYTES = 256 * 1024
CONVROT = {"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": 256}
RECIPES = {"klein": ["rot8", "nvfp4", "w6a8", "w4a8", "middle", "i8", "mixed", "fp8"],
           "moss": ["rot8"],
           "anima": ["rot8", "middle", "mixed", "nvfp4", "i8", "mlp", "keepkv", "bf16"],
           "qwen": ["fused", "mid", "all", "up", "down", "mlp", "w6a8", "w4a8", "w6mid"]}


class Writer:
    """Write tensors in order, retaining just the directory and quantization metadata."""
    def __init__(self, file):
        self.file = file
        self.header = {}
        self.quant = {}
        self.start = HEADER_BYTES + 8
        self.file.seek(self.start)

    def add(self, name, tensor):
        start = self.file.tell() - self.start
        if name in self.header or start % tensor.element_size():
            raise ValueError(f"Duplicate or unaligned tensor {name}")
        data = tensor.detach().contiguous().view(-1).view(torch.uint8).cpu().numpy()
        self.file.write(memoryview(data))
        self.header[name] = dict(dtype=DTYPES[tensor.dtype], shape=list(tensor.shape),
                                 data_offsets=[start, start + data.nbytes])

    def layer(self, name, config, tensors):
        self.quant[name] = config
        for suffix, tensor in tensors.items():
            self.add(f"{name}.{suffix}", tensor)

    def finalize(self, metadata):
        config = dict(format_version="1.0", layers=self.quant)
        self.header["__metadata__"] = dict(metadata or {})
        if self.quant:
            self.header["__metadata__"]["_quantization_metadata"] = json.dumps(config)
        buf = json.dumps(self.header, separators=(",", ":")).encode()
        if len(buf) > HEADER_BYTES:
            raise ValueError("Unexpected model metadata size")
        self.file.seek(0)
        self.file.write(struct.pack("<Q", HEADER_BYTES))
        self.file.write(buf.ljust(HEADER_BYTES, b" "))


def convert(weight, mode):
    import comfy_kitchen as ck

    if mode == "nvfp4":
        scale = weight.abs().amax().float() / 2688
        values, blocks = ck.quantize_nvfp4(weight, scale)
        return {"format": "nvfp4"}, {"weight_scale_2": scale, "weight_scale": blocks, "weight": values}
    if mode == "fp8":
        scale = weight.abs().amax().float() / 448
        values = ck.quantize_per_tensor_fp8(weight, scale)
        return {"format": "float8_e4m3fn"}, {"weight_scale": scale, "weight": values}
    if mode in ("w4a8", "w6a8"):
        from comfy_kitchen.tensor.w4a8_int8 import AsymW4A8Int8Layout as Grouped

        bits = 4 if mode == "w4a8" else 6
        values, params = Grouped.quantize(weight, bits=bits)
        config = dict(format="asym_w4a8_int8" if bits == 4 else "w6a8_int8",
                      group_size=16, convrot_groupsize=256)
        return config, {"weight" + k: v for k, v in Grouped.state_dict_tensors(values, params).items()}
    if mode not in ("i8", "rot8"):
        raise ValueError(mode)
    values, params = TensorWiseINT8Layout.quantize(weight, per_channel=True, convrot=mode == "rot8")
    config = CONVROT if mode == "rot8" else {"format": "int8_tensorwise"}
    return config, {"weight_scale": params.scale, "weight": values}


def klein(state, writer, recipe):
    projections = {k for k in state.keys() if k.endswith(".weight")
                   and k.startswith(("single_blocks.", "double_blocks."))}
    if len(projections) != 80 or state.get_slice("single_blocks.19.linear1.weight").get_shape() != [27648, 3072]:
        raise ValueError("Expected FLUX.2 Klein 4B BF16 in ComfyUI layout")
    for key in state.keys():
        w = state.get_tensor(key)
        if w.dtype != torch.bfloat16:
            raise ValueError(f"{key} must be BF16")
        if key not in projections:
            writer.add(key, w)
            continue
        part, index, _ = key.split(".", 2)
        middle = part == "single_blocks" and 3 <= int(index) < 17
        mode = recipe
        if recipe == "middle":
            if not middle:
                writer.add(key, w)
                continue
            mode = "rot8"
        if recipe == "mixed":
            mode = "nvfp4" if middle else "rot8"
        if w.ndim != 2 or w.shape[1] % 256:
            raise ValueError(key)
        writer.layer(key.removesuffix(".weight"), *convert(w.cuda(), mode))


def open_weights(path):
    # A private mapping on Windows reserves commit for the full source file,
    # even if the loader keeps only a few of its tensors.
    if os.name == "nt":
        try:
            return safe_open(str(path), framework="pt", backend="pread")
        except TypeError:  # Older safetensors has no backend parameter.
            pass
    return safe_open(str(path), framework="pt")


def anima_adapters(source, adapters, comfy_root=None):
    """Use the installed ComfyUI patch math in workflow order, one linear at a time."""
    if comfy_root is not None:
        if not (comfy_root / "comfy" / "lora.py").is_file():
            raise ValueError("Specify --comfy-root pointing to the installed ComfyUI folder")
        sys.path.insert(0, str(comfy_root))
    import comfy.lora

    mapping = {}
    shapes = {}
    with open_weights(source) as state:
        for key in state.keys():
            if not key.startswith("model.diffusion_model.blocks.") or not key.endswith(".weight"):
                continue
            shape = state.get_slice(key).get_shape()
            if len(shape) == 2:
                shapes[key] = shape
                name = key.removeprefix("model.").removesuffix(".weight")
                mapping[name] = key
                short = name.removeprefix("diffusion_model.").replace(".", "_")
                mapping["lora_unet_" + short] = key
    patches = {}
    for filename, strength in adapters:
        strength = float(strength)
        if not math.isfinite(strength):
            raise ValueError("LoRA strength must be finite")
        with open_weights(filename) as adapter:
            tensors = {key: adapter.get_tensor(key) for key in adapter.keys()}
        parsed = comfy.lora.load_lora(tensors, mapping, log_missing=False)
        used = set()
        for key, patch in parsed.items():
            kind = getattr(patch, "name", None)
            if kind not in ("lora", "loha") or key not in shapes:
                raise ValueError(f"Expected linear LoRA or LoHa on Anima blocks: {key}")
            values = patch.weights
            pairs = 2 if kind == "loha" else 1
            if any(x is not None for x in values[2 * pairs + 1:]):
                raise ValueError(f"Unsupported adapter extension on {key}")
            for i in range(pairs):
                up, down = values[i*3:i*3+2]
                if (up.ndim != 2 or down.ndim != 2 or up.shape[1] != down.shape[0]
                        or [up.shape[0], down.shape[1]] != shapes[key]):
                    raise ValueError(f"Adapter and base model disagree on {key}")
            used.update(patch.loaded_keys)
            patches.setdefault(key, []).append((strength, patch, 1.0, None, None))
        skipped = tensors.keys() - used
        if not parsed or skipped:
            raise ValueError(f"Unmatched tensors in {filename}: {sorted(skipped)[:3]}")

    def merge(key, weight):
        if key not in patches:
            return weight
        return comfy.lora.calculate_weight(patches[key], weight.cuda(), key, intermediate_dtype=weight.dtype)

    return merge


def anima(state, writer, recipe, merge=None):
    """Quantize the large linear projections of the original Anima Turbo v1.2 file."""
    prefix = "model.diffusion_model.blocks."
    projections = {f"{part}.{name}_proj.weight" for part in ("self_attn", "cross_attn")
                   for name in ("k", "v", "q", "output")}
    projections.update(("mlp.layer1.weight", "mlp.layer2.weight"))
    expected = {f"{prefix}{index}.{name}" for index in range(28) for name in projections}
    if not expected.issubset(state.keys()) or state.get_slice(prefix+"0.mlp.layer1.weight").get_shape() != [8192, 2048]:
        raise ValueError("Expected Anima Turbo 2B BF16 with 28 blocks in the official layout")
    for key in state.keys():
        weight = state.get_tensor(key)
        if merge is not None:
            weight = merge(key, weight)
        context = key.endswith(("cross_attn.k_proj.weight", "cross_attn.v_proj.weight"))
        if (key not in expected or recipe == "bf16" or (recipe == "mlp" and ".mlp." not in key)
                or (recipe == "keepkv" and context)):
            writer.add(key, weight)
            continue
        if weight.dtype != torch.bfloat16 or weight.ndim != 2 or weight.shape[1] % 256:
            raise ValueError(f"Invalid BF16 projection {key}")
        index = int(key.split(".")[3])
        middle = 4 <= index <= 23
        # Keep boundary blocks and the first three MLPs in the source precision.
        if index in (0, 27) or (index < 4 and ".mlp." in key) or (recipe == "middle" and not middle):
            writer.add(key, weight)
            continue
        fp4 = recipe == "nvfp4" or (recipe == "mixed" and middle and ".mlp." in key)
        mode = "i8" if recipe == "i8" else "rot8"
        writer.layer(key.removesuffix(".weight"), *convert(weight.cuda(), "nvfp4" if fp4 else mode))


def qwen_format(name, recipe):
    if recipe in ("w6a8", "w4a8"):
        return recipe
    layer = int(name.split(".")[1])
    if recipe == "all" or (recipe == "mlp" and ".img_mlp." in name):
        return "nvfp4"
    if recipe == "down" and ".img_mlp.out" in name and 3 <= layer < 30:
        return "nvfp4"
    if recipe == "up" and ".img_mlp.gate_up" in name and 4 <= layer < 28:
        return "nvfp4"
    if recipe in ("mid", "w6mid") and ".img_mlp." in name and 4 <= layer < 28:
        return "w6a8" if recipe == "w6mid" else "nvfp4"
    return None


def qwen_projection(state, writer, name, recipe):
    names = [name]
    if name.endswith(".img_mlp.gate_layer"):
        names.append(name.removesuffix("gate_layer") + "proj")
        name = name.removesuffix("gate_layer") + "gate_up"

    def join(suffix):
        parts = [state.get_tensor(k + "." + suffix) for k in names]
        return torch.cat(parts, 0) if len(parts) == 2 else parts[0]

    weight = join("weight")
    scale = join("weight_scale")
    for k in names:
        config = json.loads(bytes(state.get_tensor(k + ".comfy_quant").tolist()))
        if config != CONVROT:
            raise ValueError(f"Expected INT8 ConvRot with group size 256 in {k}")
    if weight.dtype != torch.int8 or scale.shape != (weight.shape[0], 1):
        raise ValueError(name)
    mode = qwen_format(name, recipe)
    if mode:
        params = TensorWiseINT8Layout.Params(scale=scale.cuda(), orig_dtype=torch.bfloat16,
                                            orig_shape=weight.shape, convrot=True, convrot_groupsize=256)
        w = TensorWiseINT8Layout.dequantize(weight.cuda(), params)
        writer.layer(name, *convert(w, mode))
    else:
        writer.layer(name, CONVROT, {"weight_scale": scale, "weight": weight})


def qwen(state, writer, recipe):
    suffixes = ["img_mlp.gate_layer", "img_mlp.proj", "img_mlp.out",
                "attn.to_q", "attn.to_k", "attn.to_v", "attn.to_out.0"]
    layers = {f"transformer_blocks.{i}.{suffix}" for i in range(32) for suffix in suffixes}
    found = {k.removesuffix(".comfy_quant") for k in state.keys() if k.endswith(".comfy_quant")}
    if layers != found or state.get_slice("transformer_blocks.0.img_mlp.proj.weight").get_shape() != [12288, 4096]:
        raise ValueError("Expected Qwen Image 2.1 Turbo INT8 ConvRot with separate gate and up projections")
    others = set(state.keys()) - {k + "." + s for k in layers for s in ("weight", "weight_scale", "comfy_quant")}
    for key in sorted(others):
        if key.startswith("transformer_blocks.") and ".img_mlp." in key:
            raise ValueError(f"Unexpected MLP tensor {key}")
        writer.add(key, state.get_tensor(key))
    for name in sorted(layers):
        if not name.endswith(".img_mlp.proj"):
            qwen_projection(state, writer, name, recipe)


def moss_projection(state, adapter, writer, name, strength):
    config = json.loads(bytes(state.get_tensor(name + ".comfy_quant").tolist()))
    values = state.get_tensor(name + ".weight").cuda()
    scale = state.get_tensor(name + ".weight_scale").cuda()
    if config != CONVROT or values.dtype != torch.int8 or scale.shape != (values.shape[0], 1):
        raise ValueError(f"Expected per-channel INT8 ConvRot in {name}")
    params = TensorWiseINT8Layout.Params(scale=scale, orig_dtype=torch.bfloat16,
                                        orig_shape=values.shape, convrot=True, convrot_groupsize=256)
    weight = TensorWiseINT8Layout.dequantize(values, params)
    names = [name]
    if name.endswith(".qkv"):
        names = [name.removesuffix("qkv") + part for part in "qkv"]
    for part, key in zip(weight.chunk(len(names)), names):
        prefix = "diffusion_model." + key
        down = adapter.get_tensor(prefix + ".lora_down.weight").cuda().bfloat16()
        up = adapter.get_tensor(prefix + ".lora_up.weight").cuda().bfloat16()
        if (down.ndim != 2 or up.ndim != 2 or not down.shape[0] or down.shape[0] != up.shape[1]
                or (up.shape[0], down.shape[1]) != part.shape):
            raise ValueError(f"Adapter dimensions disagree with {key}")
        alpha = adapter.get_tensor(prefix + ".alpha").item() / down.shape[0]
        part.add_((up @ down) * (strength * alpha))

    # DynamicVRAM seeds stochastic requantization with the module name, once for all QKV slices.
    seed = zlib.crc32(("diffusion_model." + name).encode())
    encoded, params = TensorWiseINT8Layout.quantize(weight, per_channel=True, convrot=True,
                                                    stochastic_rounding=seed)
    writer.layer(name, CONVROT, {"weight_scale": params.scale, "weight": encoded})


def moss(state, writer, adapters):
    if not adapters or len(adapters) != 1:
        raise ValueError("MOSS rot8 needs one four-step adapter and its strength")
    path, strength = adapters[0]
    strength = float(strength)
    if not math.isfinite(strength) or strength == 0:
        raise ValueError("Choose a finite nonzero MOSS adapter strength")
    layers = [f"layers.{i}.proj.{key}" for i in range(42) for key in ("qkv", "o", "ffn_up_gate", "ffn_down")]
    found = {k.removesuffix(".comfy_quant") for k in state.keys() if k.endswith(".comfy_quant")}
    if found != set(layers) or "shared_block_modulation.weight" not in state.keys():
        raise ValueError("Expected MOSS Image SFT INT8 ConvRot with 42 fused QKV blocks")
    others = set(state.keys()) - {k + "." + s for k in layers for s in ("weight", "weight_scale", "comfy_quant")}
    expected = {f"diffusion_model.layers.{i}.proj.{key}.{suffix}" for i in range(42)
                for key in ("q", "k", "v", "o", "ffn_up_gate", "ffn_down")
                for suffix in ("alpha", "lora_up.weight", "lora_down.weight")}
    with open_weights(path) as adapter:
        if set(adapter.keys()) != expected:
            raise ValueError("Expected MOSS four-step LoRA with separate Q/K/V and alpha for every projection")
        for key in sorted(others):
            if not key.endswith(".config"):
                writer.add(key, state.get_tensor(key))
        for name in layers:
            moss_projection(state, adapter, writer, name, strength)
    # Variable-length attention metadata goes last to keep the matrix offsets aligned.
    for key in sorted(others):
        if key.endswith(".config"):
            writer.add(key, state.get_tensor(key))


@torch.inference_mode()
def pack(model, recipe, source, output, merge=None):
    if recipe not in RECIPES[model] or output.suffix != ".safetensors":
        raise ValueError(f"Choose a .safetensors destination and one of {RECIPES[model]}")
    if output.exists():
        raise FileExistsError(output)
    if recipe != "fused" and not torch.cuda.is_available():
        raise RuntimeError("This conversion needs CUDA")
    start = time.perf_counter()
    torch.set_num_threads(2)
    with tempfile.NamedTemporaryFile(dir=output.parent, suffix=".packing", delete=False) as tmp:
        stage = Path(tmp.name)
    try:
        with open_weights(source) as state, stage.open("wb") as file:
            writer = Writer(file)
            if "_quantization_metadata" in (state.metadata() or {}):
                raise ValueError("Input already packed")
            if model == "moss":
                moss(state, writer, merge)
            elif merge is not None:
                if model != "anima":
                    raise ValueError("Adapter merging supports Anima and MOSS")
                anima(state, writer, recipe, merge)
            else:
                converter = {"klein": klein, "anima": anima, "qwen": qwen}[model]
                converter(state, writer, recipe)
            writer.finalize(state.metadata())
        with safe_open(str(stage), framework="pt", device="cpu") as result:
            layers = json.loads(result.metadata().get("_quantization_metadata", "{}")).get("layers", {})
            if set(result.keys()) != set(writer.header) - {"__metadata__"} or layers != writer.quant:
                raise ValueError("Weight verification failed")
        digest = hashlib.sha256()
        with stage.open("rb") as file:
            for chunk in iter(lambda: file.read(8 << 20), b""):
                digest.update(chunk)
        # Publish without overwriting an existing model even if another writer won the race.
        os.link(stage, output)
    finally:
        stage.unlink(missing_ok=True)
    return dict(model=model, recipe=recipe, layers=len(writer.quant), size=output.stat().st_size,
                seconds=round(time.perf_counter() - start, 2), sha256=digest.hexdigest())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", choices=RECIPES)
    p.add_argument("recipe", help=str(RECIPES))
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--lora", action="append", nargs=2, metavar=("FILE", "STRENGTH"), default=[],
                   help="Apply one MOSS four-step LoRA, or Anima LoRA/LoHa adapters in workflow order.")
    p.add_argument("--comfy-root", type=Path, default=Path(__file__).resolve().parents[2])
    args = p.parse_args()
    if args.lora and args.model not in ("anima", "moss"):
        p.error("--lora requires Anima or MOSS")
    if args.model == "moss" and len(args.lora) != 1:
        p.error("moss rot8 requires exactly one --lora FILE STRENGTH")
    if args.recipe == "bf16" and not args.lora:
        p.error("bf16 creates a merged Anima model and needs --lora")
    merge = None
    if args.model == "moss":
        merge = args.lora
    elif args.lora:
        merge = anima_adapters(args.source, args.lora, args.comfy_root)
    print(json.dumps(pack(args.model, args.recipe, args.source, args.output, merge=merge)))

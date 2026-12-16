"""Full-size contact sheets from small decoders, with exact Euler continuations."""
from pathlib import Path

import torch
from safetensors import safe_open
from comfy import model_management as mm
from comfy_api.latest import io

from .branch import Selection, QWEN_BANDS, fork_preview, schedules, validate

WEIGHTS = {"moss": "taef2", "qwen": "taeqi2_1"}


def proof_path(family):
    import folder_paths
    root = Path(folder_paths.get_system_user_directory("finback"))
    return root / "tiny" / (WEIGHTS[family] + ".safetensors")


def load_proof(family):
    from comfy.taesd.taesd import DecoderFlux2, DecoderF16

    path = proof_path(family)
    if not path.is_file():
        raise FileNotFoundError(f"请先安装 {family} 预览解码器 {path}")
    with torch.device("meta"):
        decoder = DecoderFlux2() if family == "moss" else DecoderF16()
    state = {}
    with safe_open(path, framework="pt", device="cpu") as source:
        for key in source.keys():
            if key.startswith("decoder.layers."):
                # Comfy's extra input clamp occupies slot zero.
                layer, suffix = key.removeprefix("decoder.layers.").split(".", 1)
                state[f"{int(layer)+1}.{suffix}"] = source.get_tensor(key)
    decoder.load_state_dict(state, assign=True)
    return decoder.eval()


def proof_grid(family, full, mode):
    if family == "moss":
        if mode == "detail":
            return full[[0, 1, 2, 4]], 3, None
        return full[[0, 1, 4]], 2, ((.04258, -.00981, -.00715),)
    if mode == "detail":
        grid, weights = QWEN_BANDS[4]
        return full.new_tensor(grid), 2, weights
    weights = ((.12721, -.15250, .11900), (.05765, -.21041, -.07804))
    return full[[0, 1, 2, 8]], 3, weights


class FinbackProofs(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="FinbackProofs", category="Finback", display_name="Finback · 全尺寸候选",
            description="MOSS 四步蒸馏或 Qwen Image 2.1 Turbo，纯文生图。fast 用两步或三步，detail 用三步或四步。轻量预览仅供选片。接构图定稿，固定种子后改编号。",
            inputs=[io.Model.Input("model"), io.Conditioning.Input("conditioning"),
                    io.Latent.Input("latent_image"),
                    io.Int.Input("seed", default=0, min=0, max=0xffffffffffffffff, control_after_generate=True),
                    io.Int.Input("count", default=4, min=1, max=8),
                    io.Combo.Input("mode", options=["fast", "detail"])],
            outputs=[Selection.Output()],
        )

    @classmethod
    def execute(cls, model, conditioning, latent_image, seed, count, mode):
        validate(conditioning, latent_image)
        if seed + count > 2**64:
            raise ValueError("最后一个种子超出 64 位范围。")
        _, full = schedules(model)
        family = "moss" if len(full) == 5 else "qwen"
        quick, shared, bands = proof_grid(family, full, mode)
        forecasts = (fork_preview(model, conditioning, latent_image, seed+i,
                                  quick, full, shared, bands=bands) for i in range(count))
        return decode_proofs(family, forecasts)


def decode_proofs(family, forecasts):
    decoder = load_proof(family)
    device = mm.get_torch_device()
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    entries, views = [], []
    for entry, _ in forecasts:
        samples = entry.image["samples"]
        entry.image = {}
        # Release sampler workspace before allocating the full-size decoder activations.
        pixels = samples.shape[-2] * samples.shape[-1] * 16**2
        fp16_workspace = pixels * (512 if family == "moss" else 192)
        mm.free_memory(fp16_workspace * (2 if dtype == torch.float32 else 1) + 32 * 2**20, device)
        decoder.to(device=device, dtype=dtype, memory_format=torch.channels_last)
        z = entry.model.model.process_latent_in(samples.float()).to(device=device, dtype=dtype)
        rgb = decoder(z)[:, :3].clamp_(0, 1)
        views.append(rgb.movedim(1, -1).contiguous().to(device="cpu", dtype=torch.float32))
        entries.append(entry)
        del rgb, z, samples
    return io.NodeOutput((entries, torch.cat(views)))


def advance(entry, steps):
    full = entry.remaining
    shared = min(steps, len(full)-2)
    if shared < 1:
        raise ValueError("只剩最后一步，请直接选择定稿。")
    quick = torch.cat([full[:shared], full[-1:]])
    return fork_preview(entry.model, entry.conditioning, entry.latent, entry.seed,
                        quick, full, shared, start=entry.state)


class FinbackShortlist(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="FinbackShortlist", category="Finback", display_name="Finback · 候选精看",
            description="MOSS 和 Qwen 纯文生图。留空看全部。输入 2,6 后仅继续这两张，定稿时按新顺序选 1 或 2。至少保留最后一步给原 VAE 定稿。",
            inputs=[Selection.Input("candidates"), io.String.Input("indices", default=""),
                    io.Int.Input("steps", default=2, min=1, max=6)],
            outputs=[Selection.Output()],
        )

    @classmethod
    def execute(cls, candidates, indices, steps):
        if not indices.strip():
            return io.NodeOutput(candidates)
        entries, _ = candidates
        parts = indices.replace("，", " ").replace(",", " ").split()
        if not parts or not all(part.isdecimal() for part in parts):
            raise ValueError("用空格或逗号分隔候选编号，例如 2,6。")
        numbers = [int(part) for part in parts]
        if len(set(numbers)) != len(numbers) or not all(1 <= i <= len(entries) for i in numbers):
            raise ValueError(f"请输入 1 到 {len(entries)} 之间互不重复的编号。")
        _, full = schedules(entries[0].model)
        family = "moss" if len(full) == 5 else "qwen"
        return decode_proofs(family, (advance(entries[i-1], steps) for i in numbers))

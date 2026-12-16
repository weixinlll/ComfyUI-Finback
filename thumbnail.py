"""Small, locally calibrated decoders for internal Euler clean estimates."""
from pathlib import Path

import torch
from torch import nn
from safetensors import safe_open


SPECS = {"anima": (16, 2), "moss": (128, 4), "qwen": (64, 4)}
FORMAT = "finback-x0-rgb-v1"


def network(width, scale):
    return nn.Sequential(
        nn.Conv2d(width, 64, 1),
        nn.SiLU(),
        nn.Conv2d(64, 48, 3, padding=1),
        nn.SiLU(),
        nn.Conv2d(48, 3 * scale * scale, 3, padding=1),
        nn.PixelShuffle(scale),
    )


def weight_path(family):
    import folder_paths
    return Path(folder_paths.get_system_user_directory("finback")) / "thumbs" / f"{family}.safetensors"


def load_decoder(family, path):
    if not Path(path).is_file():
        raise FileNotFoundError(f"缺少 {family} 构图预览权重，请检查 {path}")
    module = network(*SPECS[family])
    with safe_open(path, framework="pt", device="cpu") as source:
        meta = source.metadata() or {}
        if meta.get("family") != family or meta.get("format") != FORMAT:
            raise ValueError(f"需要 {family} 的 {FORMAT} 预览权重。")
        module.load_state_dict({name: source.get_tensor(name) for name in module.state_dict()})
    return module.eval().to(memory_format=torch.channels_last)


@torch.inference_mode()
def thumbnail(module, clean):
    if clean.ndim == 5:
        clean = clean.squeeze(2)
    raw = module.to(clean.device)(clean.half().float())
    return raw.permute(0, 2, 3, 1).add(1).mul_(0.5).clamp_(0, 1).cpu()

"""Use the nonzero temporal slice of a causal convolution for single images."""
import logging
from copy import copy
from types import SimpleNamespace

import torch
import torch.nn.functional as F
import comfy.ops
from comfy_api.latest import io


def conv(module, x):
    with comfy.ops.CastBiasWeightContext(module, x, offloadable=True) as (weight, bias):
        kernel = weight[:, :, -1].contiguous(memory_format=torch.channels_last)
        return F.conv2d(x, kernel, bias, padding=module.padding[1:])


def spatial(model, z, qwen, activation):
    from comfy.ldm.wan import vae, vae2_2

    if qwen:
        z = z.unsqueeze(2)
    decoder = model.decoder
    x = decoder.conv1(model.conv2(z))
    for layer in decoder.middle:
        x = layer(x)
    x = x.squeeze(2).contiguous(memory_format=torch.channels_last)

    def activate(norm, image):
        gamma = norm.gamma.to(image).reshape(-1)
        if norm.bias is not None or gamma.numel() != image.shape[1]:
            raise ValueError("Unsupported Wan RMS layout")
        if activation is not None:
            return activation(image, gamma)
        return F.silu(F.normalize(image, dim=1) * norm.scale * gamma[None, :, None, None])

    def blocks(layers, image):
        for layer in layers:
            if isinstance(layer, (vae.Resample, vae2_2.Resample)):
                image = layer.resample(image)
            elif isinstance(layer, (vae.ResidualBlock, vae2_2.ResidualBlock)):
                ops = layer.residual
                y = conv(ops[2], activate(ops[0], image))
                y = conv(ops[6], activate(ops[3], y))
                skip = image if layer.in_dim == layer.out_dim else conv(layer.shortcut, image)
                image = y.add_(skip)
                del y, skip
            else:
                raise ValueError(f"Unsupported Wan decoder layer {type(layer)}")
        return image

    if qwen:
        for group in decoder.upsamples:
            y = blocks(group.upsamples, x)
            if group.avg_shortcut is not None:
                y.add_(group.avg_shortcut(x.unsqueeze(2), first_chunk=True).squeeze(2))
            x = y
            del y
    else:
        x = blocks(decoder.upsamples, x)
    x = activate(decoder.head[0], x)
    out = conv(decoder.head[2], x)
    return out if qwen else out.unsqueeze(2)


def prepare(vae, latent, mode):
    if (latent.is_nested or vae.device.type != "cuda" or not torch.version.cuda
            or vae.vae_dtype != torch.bfloat16 or latent.shape[0] != 1):
        return vae
    from comfy.ldm.wan.vae import WanVAE
    from comfy.ldm.wan import vae2_2

    model = vae.first_stage_model
    qwen = (type(model) is vae2_2.WanVAE and model.patch_size == 1
            and latent.ndim == 4 and latent.shape[1] == 64 and vae.output_channels == 4)
    anima = (type(model) is WanVAE and latent.ndim == 5 and latent.shape[1:3] == (16, 1)
             and vae.output_channels == 3)
    if not (anima or qwen):
        return vae
    activation = None
    if mode == "fused":
        try:
            from .rms import rms_silu
            activation = rms_silu
        except (ImportError, OSError, RuntimeError) as exc:
            logging.warning("[Finback] Triton unavailable, using spatial decode: %s", exc)

    # Keep ComfyUI's original patcher, device allocation, tiled path and output processing.
    scoped = copy(vae)
    scoped.first_stage_model = SimpleNamespace(decode=lambda z: spatial(model, z, qwen, activation))
    logging.info("[Finback] Single-frame %s decoder: %s", "Qwen" if qwen else "Anima",
                 "fused" if activation else "spatial")
    return scoped


class FinbackDecode(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="FinbackDecode", display_name="Finback · 单帧 VAE 解码", category="Finback",
            description="适用于 Anima 和 Qwen Image 2.1 单张 BF16。fused 可选用 Triton。其他布局沿用原解码器。",
            inputs=[io.Latent.Input("samples"), io.Vae.Input("vae"),
                    io.Combo.Input("mode", options=["fused", "spatial", "native"], default="fused"),
                    io.Int.Input("tile_size", default=0, min=0, max=4096, step=32,
                                 tooltip="0 表示整张解码，显存紧张时可试 512 分块。")],
            outputs=[io.Image.Output()],
        )

    @classmethod
    def execute(cls, samples, vae, mode, tile_size):
        from nodes import VAEDecode, VAEDecodeTiled

        def decode(current):
            if tile_size:
                return VAEDecodeTiled().decode(current, samples, max(tile_size, 64))[0]
            return VAEDecode().decode(current, samples)[0]

        if mode != "native":
            try:
                adapted = prepare(vae, samples["samples"], mode)
                if adapted is not vae:
                    return io.NodeOutput(decode(adapted))
            except (RuntimeError, ValueError, ImportError, OSError, AttributeError, TypeError,
                    AssertionError, IndexError) as exc:
                logging.warning("[Finback] Single-frame decode failed, retrying native: %s", exc)
        return io.NodeOutput(decode(vae))

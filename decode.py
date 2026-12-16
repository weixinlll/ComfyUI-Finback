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


def spatial(model, z, qwen, activation, upsample=None):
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
                image = upsample(layer, image) if upsample is not None else layer.resample(image)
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
            if upsample is not None and group.avg_shortcut is not None:
                layers = group.upsamples
                x = upsample(layers[-1], blocks(layers[:-1], x), group.avg_shortcut, x)
                continue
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


def prepare(vae, latent, mode, *, tile_size=0):
    if latent.is_nested or vae.device.type != "cuda" or not torch.version.cuda or latent.shape[0] != 1:
        return vae
    model = vae.first_stage_model
    if (not tile_size and mode == "polyphase" and latent.shape == (1, 128, 64, 64)
            and vae.vae_dtype == torch.float16 and vae.output_channels == 3):
        from comfy.ldm.models.autoencoder import AutoencoderKL
        from comfy.ldm.modules.diffusionmodules.model import Decoder, fused_norm_served
        if (type(model) is AutoencoderKL and type(model.decoder) is Decoder
                and model.bn is not None and model.decoder.fused_norm
                and fused_norm_served(vae.device, vae.vae_dtype)):
            from .polyphase import flux_decoder
            scoped = copy(vae)
            scoped.first_stage_model = flux_decoder(model)
            logging.info("[Finback] Flux2 FP16 striped polyphase decoder")
            return scoped
        return vae
    if vae.vae_dtype != torch.bfloat16:
        return vae
    from comfy.ldm.wan.vae import WanVAE
    from comfy.ldm.wan import vae2_2

    qwen = (type(model) is vae2_2.WanVAE and model.patch_size == 1
            and latent.ndim == 4 and latent.shape[1] == 64 and vae.output_channels == 4)
    anima = (type(model) is WanVAE and latent.ndim == 5 and latent.shape[1:3] == (16, 1)
             and vae.output_channels == 3)
    if not (anima or qwen):
        return vae
    activation = None
    polyphase = None
    if mode in ("fused", "polyphase"):
        try:
            from .rms import rms_silu
            activation = rms_silu
            if mode == "polyphase":
                from .polyphase import upsample
                polyphase = upsample
        except (ImportError, OSError, RuntimeError) as exc:
            logging.warning("[Finback] Triton unavailable, using spatial decode: %s", exc)

    # Keep ComfyUI's original patcher, device allocation, tiled path and output processing.
    scoped = copy(vae)
    scoped.first_stage_model = SimpleNamespace(decode=lambda z: spatial(model, z, qwen, activation, polyphase))
    backend = "polyphase" if polyphase else ("fused" if activation else "spatial")
    logging.info("[Finback] Single-frame %s decoder: %s", "Qwen" if qwen else "Anima", backend)
    return scoped


class FinbackDecode(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="FinbackDecode", display_name="Finback · 单帧 VAE 解码", category="Finback",
            description="支持 Anima、Qwen Image 2.1 单张 BF16 以及 MOSS 的 Flux2 FP16 单张 1024 方图。其他布局沿用原解码器。",
            inputs=[io.Latent.Input("samples"), io.Vae.Input("vae"),
                    io.Combo.Input("mode", options=["fused", "spatial", "native", "polyphase"], default="fused",
                                   tooltip="polyphase 在低分辨率计算上采样卷积，需要 Triton。MOSS 使用分条重排，需设 tile_size 为 0。半精度舍入会有细微变化。"),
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
                adapted = prepare(vae, samples["samples"], mode, tile_size=tile_size)
                if adapted is not vae:
                    return io.NodeOutput(decode(adapted))
            except (RuntimeError, ValueError, ImportError, OSError, AttributeError, TypeError,
                    AssertionError, IndexError) as exc:
                logging.warning("[Finback] Single-frame decode failed, retrying native: %s", exc)
        return io.NodeOutput(decode(vae))

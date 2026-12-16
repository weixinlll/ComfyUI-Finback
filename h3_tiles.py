"""Optional spatial halo reduction for the causal MiniMax H3 video decoder."""
from copy import copy
import logging

import torch
from comfy_api.latest import io


def reduced_row(model, tiles, indices, full_layers):
    from comfy import ops
    from comfy.ldm.minimax.vae import unpatchify

    decoder = model.decoder
    x = model.post_quant_conv(tiles)
    features = decoder.x_embedder(x.flatten(2).transpose(1, 2))
    tokens = ops.cast_to_input(decoder.register_tokens, features).expand(3, -1, -1)
    features = torch.cat([features, tokens, torch.zeros_like(features[:, :1])], 1)
    coords = decoder._token_ids(7, 16, 16, x.device, x.dtype).expand(3, -1, -1)
    padding = x.new_zeros(3, tokens.shape[1]+1, coords.shape[-1])
    position = decoder.pos_embed(torch.cat([coords, padding], 1))
    batch = torch.arange(3, device=x.device)[:, None]
    selected = indices.to(x.device)
    for index, block in enumerate(decoder.transformer_blocks):
        if index == full_layers:
            features = features[batch, selected]
            position = position[batch, selected]
        features = block(features, position)
    pixels = decoder.proj_out(decoder.norm_out(features))
    return unpatchify(pixels[:, :7*13*14], 3, 7, 13, 14, decoder.out_channels,
                      decoder.patch_size_t, decoder.patch_size)


def spatial_view(vae, latent, full_layers):
    if latent.is_nested:
        latent = latent.unbind()[0]
    model = vae.first_stage_model
    if (latent.shape != (1, 24, 37, 24, 40) or getattr(model, "noncausal", True)
            or model.vae_ratio != 16 or model.tile_size != 256
            or model.tokens_chunk_size != 5 or model.token_overlap != 2
            or len(model.decoder.transformer_blocks) != 36):
        logging.info("[Finback] Using native decode for this VAE or latent shape.")
        return vae

    # Derive both layouts from Comfy's own splitter. Keep all seven temporal positions.
    ys, xs = [model.split_tiles(n)[0] for n in (384, 640)]
    canvas = copy(model)
    canvas.tile_overlap_min = 16
    canvas.tile_size = 208
    rows = canvas.split_tiles(384)
    canvas.tile_size = 224
    columns = canvas.split_tiles(640)
    canvas.split_tiles = {384: rows, 640: columns}.__getitem__
    if (len(ys), len(xs), len(rows[0]), len(columns[0])) != (2, 3, 2, 3):
        return vae

    cells = torch.arange(7*16*16, device="cpu").view(7, 16, 16)
    suffix = torch.arange(cells.numel(), cells.numel()+1+model.decoder.num_register_tokens, device="cpu")
    layout = []
    for y, dest_y in zip(ys, rows[0]):
        top = (dest_y-y)//16
        indices = []
        for x, dest_x in zip(xs, columns[0]):
            left = (dest_x-x)//16
            if not (0 <= top <= 3 and 0 <= left <= 2):
                return vae
            core = cells[:, top:top+13, left:left+14].flatten()
            indices.append(torch.cat([core, suffix]))
        layout.append((y//16, torch.stack(indices)))

    def decode(z, frames=slice(None)):
        from comfy import model_management as mm
        if (z.shape != (1, 24, 7, 24, 40) or z.device.type != "cuda"
                or mm.get_free_memory(z.device) < 384*2**20):
            return model._adaptive_decode(z, frames)
        remaining = iter(layout)

        def decode_row(*args):
            y, indices = next(remaining)
            tiles = torch.cat([z[..., y:y+16, x//16:x//16+16] for x in xs])
            return iter(reduced_row(model, tiles, indices, full_layers).chunk(3))

        chunk = copy(canvas)
        chunk._decode_tile_row = decode_row
        return chunk.tiled_decode(z, frames)

    view = copy(vae)
    view.first_stage_model = copy(model)
    view.first_stage_model._adaptive_decode = decode
    return view


class FinbackH3SpatialDecode(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="FinbackH3SpatialDecode", display_name="Finback · H3 空间分块预览", category="Finback",
            description="H3 原版视频 VAE，640 × 384 × 124 帧。减少空间重叠会改变局部细节。balanced 在前六层保留完整块，fast 从首层缩小。native 使用原解码。",
            inputs=[io.Latent.Input("samples"), io.Vae.Input("vae"),
                    io.Combo.Input("mode", options=["balanced", "fast", "native"])],
            outputs=[io.Image.Output()],
        )

    @classmethod
    def execute(cls, samples, vae, mode):
        from nodes import VAEDecode

        if mode != "native":
            try:
                view = spatial_view(vae, samples["samples"], 6 if mode == "balanced" else 0)
                if view is not vae:
                    return io.NodeOutput(VAEDecode().decode(view, samples)[0])
            except (AttributeError, TypeError, ValueError, IndexError, RuntimeError, ImportError) as exc:
                logging.warning("[Finback] H3 spatial preview failed, retrying native decode: %s", exc)
        return io.NodeOutput(VAEDecode().decode(vae, samples)[0])

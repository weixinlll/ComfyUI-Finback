"""Single-frame nearest upsampling for Wan and Flux2 decoders."""
from copy import copy

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

import comfy.ops


@triton.jit
def _weave(src, skip, dst, H: tl.constexpr, W: tl.constexpr, C: tl.constexpr,
           K: tl.constexpr, T: tl.constexpr, R: tl.constexpr, BLOCK: tl.constexpr):
    offset = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    pos = offset // C
    channel = offset % C
    row = pos // (2 * W)
    col = pos % (2 * W)
    phase = (row % 2) * 2 + col % 2
    # Each phase crops one row and column of the padded convolution.
    low = ((row + 1) // 2) * (W + 1) + (col + 1) // 2
    mask = offset < (4 * H * W * C)
    value = tl.load(src + (low * 4 + phase) * C + channel, mask=mask, other=0.)
    # DupUp3D repeats channels before rearranging them. A single image
    # selects the final temporal slice of each group (first_chunk=True).
    if K > 0:
        source_channel = ((channel * T + T - 1) * 4 + phase) // R
        pixel = (row // 2) * W + col // 2
        residual = tl.load(skip + pixel * K + source_channel, mask=mask, other=0.)
        value = value + residual
    tl.store(dst + offset, value, mask=mask)


def _phases(kernel, axis):
    # Nearest interpolation duplicates each input. The centre tap shares
    # an input with the right tap for even outputs, the left tap for odd ones.
    left, centre, right = kernel.unbind(axis)
    return torch.stack((left, centre + right, left + centre, right), dim=axis)


def phase_weights(conv, x):
    if (conv.padding != (1, 1) or conv.stride != (1, 1) or conv.dilation != (1, 1)
            or conv.groups != 1 or conv.kernel_size != (3, 3)):
        raise ValueError("Unsupported polyphase upsampler")
    with comfy.ops.CastBiasWeightContext(conv, x, offloadable=True) as (weight, bias):
        channels, inputs = weight.shape[:2]
        kernel = _phases(_phases(weight.float(), 2), 3).reshape(channels, inputs, 2, 2, 2, 2)
        kernel = kernel.permute(2, 4, 0, 1, 3, 5).reshape(4 * channels, inputs, 2, 2)
        kernel = kernel.to(dtype=x.dtype, memory_format=torch.channels_last)
        return kernel, None if bias is None else bias.repeat(4)


def upsample(layer, x, shortcut=None, skip=None):
    nearest, conv = layer.resample
    if x.shape[0] != 1 or nearest.mode != "nearest-exact" or nearest.scale_factor != (2., 2.):
        raise ValueError("Unsupported polyphase upsampler")
    kernel, bias = phase_weights(conv, x)
    channels = kernel.shape[0] // 4
    values = F.conv2d(x, kernel, bias, padding=1)

    height, width = x.shape[-2:]
    skip_channels, temporal, repeats = 0, 1, 1
    if shortcut is not None:
        skip_channels = shortcut.in_channels
        temporal = shortcut.factor_t
        repeats = shortcut.repeats
        if (skip.shape != (1, skip_channels, height, width) or shortcut.factor_s != 2
                or channels * temporal * 4 != skip_channels * repeats or temporal < 1):
            raise ValueError("Unexpected single-frame shortcut dimensions")
        skip = skip.contiguous(memory_format=torch.channels_last)
    values = values.contiguous(memory_format=torch.channels_last)
    out = torch.empty((1, channels, 2 * height, 2 * width), device=x.device,
                      dtype=x.dtype, memory_format=torch.channels_last)
    _weave[(triton.cdiv(out.numel(), 512),)](values, skip, out, height, width, channels,
                                             skip_channels, temporal, repeats, 512)
    return out


class FluxUpsample(torch.nn.Module):
    """Write one strip at a time into the decoder's shared NHWC buffer."""
    def __init__(self, layer):
        super().__init__()
        if not layer.with_conv or layer.scale_factor != 2:
            raise ValueError("Expected a 2x Flux2 upsampler")
        self.conv = layer.conv

    def forward(self, x, *, out):
        batch, channels, height, width = x.shape
        if (batch != 1 or out.shape != (1, channels, height * 2, width * 2)
                or not out.is_contiguous(memory_format=torch.channels_last)):
            raise ValueError("Expected shared Flux2 upsampling buffer")
        kernel, bias = phase_weights(self.conv, x)
        # Bound the temporary convolution to about 16 MiB plus halo rows.
        step = max(1, (2 ** 23) // (4 * width * channels))
        alias = x.untyped_storage().data_ptr() == out.untyped_storage().data_ptr()
        for start in range(0, height, step):
            end = min(height, start + step)
            lo, hi = max(0, start - 1), min(height, end + 1)
            if alias and end < height:
                # Keep the preceding row for the next convolution's upper halo.
                write_end = out.data_ptr() + 2 * end * out.stride(2) * out.element_size()
                next_input = x.data_ptr() + (end - 1) * x.stride(2) * x.element_size()
                if write_end > next_input:
                    raise ValueError("Overlapping Flux2 decoder strips")
            values = F.conv2d(x[:, :, lo:hi], kernel, bias, padding=1)
            values = values[:, :, start-lo:end-lo+1].contiguous(memory_format=torch.channels_last)
            dest = out[:, :, 2*start:2*end]
            _weave[(triton.cdiv(dest.numel(), 512),)](values, None, dest, end-start, width, channels,
                                                      0, 1, 1, 512)
            del values
        return out


def flux_decoder(model):
    # Shallow module copies share the original patcher's live weights. Detach
    # the child dictionaries before replacing anything on this decode path.
    def branch(module):
        scoped = copy(module)
        scoped._modules = module._modules.copy()
        return scoped

    scoped = branch(model)
    scoped.decoder = branch(model.decoder)
    scoped.decoder.up = torch.nn.ModuleList(branch(level) for level in model.decoder.up)
    for level in scoped.decoder.up[1:]:
        level.upsample = FluxUpsample(level.upsample)
    return scoped

"""Optional single-frame BF16 kernels. Imported only for the fused decoder."""
import torch
import triton
import triton.language as tl


@triton.jit
def _rms_silu(x, gamma, y, rows, C: tl.constexpr, D: tl.constexpr, M: tl.constexpr):
    i = tl.program_id(0) * M + tl.arange(0, M)
    j = tl.arange(0, D)
    pos = i[:, None] * C + j[None, :]
    valid = (i[:, None] < rows) & (j[None, :] < C)
    a = tl.load(x + pos, mask=valid, other=0.).to(tl.float32)
    w = tl.load(gamma + j, mask=j < C, other=0.).to(tl.float32)
    # Preserve BF16 rounding between the original normalization and scale operations.
    magnitude = tl.sqrt(tl.sum(a * a, axis=1))
    mag = tl.maximum(magnitude, 1.e-12).to(tl.bfloat16).to(tl.float32)
    unit = (a / mag[:, None]).to(tl.bfloat16).to(tl.float32)
    scaled = (unit * tl.sqrt(float(C))).to(tl.bfloat16).to(tl.float32)
    z = (scaled * w[None, :]).to(tl.bfloat16).to(tl.float32)
    tl.store(y + pos, z * tl.sigmoid(z), mask=valid)


def rms_silu(x, gamma):
    image = x.contiguous(memory_format=torch.channels_last)
    result = torch.empty_like(image)
    channels = x.shape[1]
    count = image.numel() // channels
    width = triton.next_power_of_2(channels)
    _rms_silu[(triton.cdiv(count, 16),)](image, gamma.contiguous(), result, count, channels, width, 16)
    return result

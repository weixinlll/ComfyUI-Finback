"""Ordered BF16 ConvRot for 256-wide groups and channel-scaled INT8 CUTLASS."""
from pathlib import Path

import torch
import comfy_kitchen as ck
from comfy_kitchen.backends import cuda


def situ_lookup():
    # Index the two FP32 branches with the original BF16 bit patterns.
    init = torch.cuda._compile_kernel("""
extern "C" __global__ void make_situ(float *table) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    float g = __uint_as_float(i << 16);
    table[i] = 25.f * cap(g / 25.f);
    table[i + 65536] = 4.f * cap(g / 4.f) / (1.f + expf(-g));
}
""", "make_situ", header_code="""
__device__ __forceinline__ float cap(float x) {
    float a = expm1f(-2.f * fabsf(x));
    return copysignf(-a / (2.f + a), x);
}
""", nvcc_options=["--use_fast_math"])
    table = torch.empty(131072, dtype=torch.float32, device="cuda")
    init(grid=(256, 1, 1), block=(256, 1, 1), args=[table])
    return table


class OrderedProjection:
    def __init__(self, *, silu_gate=False, situ_gate=False):
        source = Path(__file__).with_name("conv16.cu").read_text(encoding="utf-8")
        header, body = source.split('extern "C"')
        self.kernel = torch.cuda._compile_kernel('extern "C"' + body, "conv16", header_code=header)
        self.gated_kernel = None
        if situ_gate:
            self.lookup = situ_lookup()
            self.situ_kernel = torch.cuda._compile_kernel(
                'extern "C"' + body, "conv16", header_code="#define SITU_GATE\n" + header,
                nvcc_options=["--use_fast_math"]
            )
        if silu_gate:
            self.gated_kernel = torch.cuda._compile_kernel(
                'extern "C"' + body, "conv16", header_code="#define SILU_GATE\n" + header
            )
        self.gemm = cuda._C.cutlass_int8_dequant
        self.gemm_residual = cuda._C.cutlass_int8_dequant_residual

    def situ(self, x, weight, scale, residual, gate):
        rows = x.flatten(0, 1)
        if (rows.device != self.lookup.device or rows.dtype != torch.bfloat16
                or not rows.is_contiguous() or rows.data_ptr() % 16 or rows.shape[1] != 16384):
            raise ValueError("Expected aligned MOSS BF16 up and gate pairs")
        codes = rows.new_empty(len(rows), 8192, dtype=torch.int8)
        scales = rows.new_empty(len(rows), 1, dtype=torch.float32)
        self.situ_kernel(grid=(len(rows), 1, 1), block=(512, 1, 1), args=[rows, codes, scales, self.lookup])
        return self.project(x, weight, scale, codes, scales, residual=residual, gate=gate)

    def quantize(self, rows, activation_gate=None):
        count, width = rows.shape
        if (not rows.is_cuda or rows.dtype != torch.bfloat16 or not rows.is_contiguous()
                or width % 512 or width > 16384 or rows.data_ptr() % 16):
            raise ValueError("Expected aligned BF16 rows with supported ConvRot width")
        codes = torch.empty_like(rows, dtype=torch.int8)
        scales = rows.new_empty(count, 1, dtype=torch.float32)
        args = [rows, codes, scales]
        kernel = self.kernel
        if activation_gate is not None:
            gate = activation_gate
            if (self.gated_kernel is None or gate.shape != rows.shape or gate.dtype != rows.dtype
                    or gate.device != rows.device or not gate.is_contiguous() or gate.data_ptr() % 16):
                raise ValueError("Expected matching BF16 SiLU gate rows and a gated kernel")
            args.append(gate)
            kernel = self.gated_kernel
        kernel(grid=(count, 1, 1), block=(width // 16, 1, 1), args=args)
        return codes, scales

    def __call__(self, x, weight, scale, *, gelu=False, residual=None, gate=None, bias=None, activation_gate=None):
        if gelu:
            # Keep the native combined GELU, rotation and quantization.
            return ck.int8_linear(x, weight, scale, out_dtype=x.dtype, convrot=True,
                                  input_act="gelu_tanh", residual=residual, residual_scale=gate)
        width = x.shape[-1]
        rows = x.reshape(-1, width).contiguous()
        if activation_gate is not None:
            activation_gate = activation_gate.view_as(rows)
        codes, scales = self.quantize(rows, activation_gate)
        return self.project(x, weight, scale, codes, scales, residual=residual, gate=gate, bias=bias)

    def project(self, x, weight, scale, codes, scales, *, residual=None, gate=None, bias=None):
        n = weight.shape[0]
        if (not weight.is_contiguous() or weight.dtype != torch.int8
                or weight.shape[1] != codes.shape[1] or scale.numel() != n or weight.device != x.device):
            raise ValueError("Ordered projection requires aligned BF16 rows and channel-scaled INT8 weights")
        out = x.new_empty(len(codes), n)
        wrap = cuda._wrap_for_dlpack
        ws = cuda._int8_weight_scale_arg(scale, x.device)
        bias = cuda._empty_cuda_tensor(x.device, x.dtype) if bias is None else bias.to(x).contiguous()
        args = [wrap(codes), wrap(weight), wrap(scales), wrap(ws), wrap(bias)]
        gemm = self.gemm
        if residual is not None:
            skip = residual.reshape(len(codes), n).contiguous()
            if (skip.dtype != x.dtype or skip.device != x.device or skip.data_ptr() % 16
                    or gate.numel() != n or gate.dtype != x.dtype):
                raise ValueError("Expected aligned BF16 residual and one gate per output channel")
            gate = cuda._gemm_vector_arg(gate, x.device, x.dtype)
            args.extend([wrap(gate), wrap(skip)])
            gemm = self.gemm_residual
        stream = torch.cuda.current_stream(x.device).cuda_stream
        if not gemm(*args, wrap(out), cuda.DTYPE_TO_CODE[x.dtype], stream):
            raise NotImplementedError("CUTLASS rejected the ordered projection.")
        return out.view(*x.shape[:-1], n)

// Each half warp owns one 256-point ConvRot group.
// Leave COMPACT undefined to preserve the original summation order.
// Keep a 4x4 fragment per lane. Two radix-4 passes are entirely local.
struct __align__(16) Input { unsigned short x[16]; };
struct __align__(16) Output { signed char x[16]; };

__device__ __forceinline__ float bf(float value) {
    unsigned short bits;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(bits) : "f"(value));
    return __uint_as_float(unsigned(bits) << 16);
}

__device__ __forceinline__ void rotate(float &a, float &b, float &c, float &d) {
    float ab = a + b;
    float diff = a - b;
    float x = (ab + c) - d;
    float y = (ab - c) + d;
    float z = (diff + c) + d;
    float w = (-diff + c) + d;
    a = x;
    b = y;
    c = z;
    d = w;
}

template<int stride>
__device__ __forceinline__ float exchange(float value) {
    int lane = threadIdx.x & 31;
#ifdef COMPACT
    float pair = value + __shfl_xor_sync(0xffffffff, value, stride);
    float sum = pair + __shfl_xor_sync(0xffffffff, pair, 2*stride);
    return sum - 2.0f*__shfl_xor_sync(0xffffffff, value, 3*stride);
#else
    int base = lane & ~(3*stride);
    float a = __shfl_sync(0xffffffff, value, base);
    float b = __shfl_sync(0xffffffff, value, base+stride);
    float c = __shfl_sync(0xffffffff, value, base+2*stride);
    float d = __shfl_sync(0xffffffff, value, base+3*stride);
    int digit = (lane/stride)&3;
    float u = digit==3 ? -a : a;
    u += digit==2 ? -b : b;
    u += digit==1 ? -c : c;
    return u + (digit==0 ? -d : d);
#endif
}

extern "C" __global__ void conv16(const Input* __restrict__ rows, Output* codes, float* scales
#ifdef SITU_GATE
    , const float* __restrict__ lookup
#endif
#ifdef SILU_GATE
    , const Input* __restrict__ gates
#endif
) {
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    float values[16];
#ifdef SITU_GATE
    // MOSS packs [up | gate] in every row. Round before the butterfly.
    int offset = blockIdx.x * blockDim.x + id;
    Input up = rows[offset];
    Input packed_gate = rows[offset + blockDim.x];
    #pragma unroll
    for(int j=0;j<16;++j) {
        values[j] = __fmul_rn(lookup[up.x[j]], lookup[65536 + packed_gate.x[j]]);
    }
#else
    Input raw = rows[id];
    #pragma unroll
    for(int j=0;j<16;++j) values[j] = __uint_as_float(unsigned(raw.x[j])<<16);
#endif
#ifdef SILU_GATE
    // Match the two BF16 roundings of F.silu(gate) * up.
    Input gate = gates[id];
    #pragma unroll
    for(int j=0;j<16;++j) {
        float g = __uint_as_float(unsigned(gate.x[j])<<16);
        values[j] = bf(values[j] * bf(g / (1.0f + expf(-g))));
    }
#endif
    #pragma unroll
    for(int j=0;j<16;j+=4) rotate(values[j],values[j+1],values[j+2],values[j+3]);
    #pragma unroll
    for(int j=0;j<4;++j) rotate(values[j],values[j+4],values[j+8],values[j+12]);
    float peak = 0;
    #pragma unroll
    for(int j=0;j<16;++j) {
        values[j] = exchange<4>(exchange<1>(values[j])) * 0.0625f;
        peak = fmaxf(peak,fabsf(values[j]));
    }
    int lane = threadIdx.x & 31;
    __shared__ float maxima[32];
    #pragma unroll
    for(int mask=16;mask;mask>>=1) peak=fmaxf(peak,__shfl_xor_sync(0xffffffff,peak,mask));
    if(!lane) maxima[threadIdx.x/32]=peak;
    __syncthreads();
    peak = lane<blockDim.x/32 ? maxima[lane] : 0;
    #pragma unroll
    for(int mask=16;mask;mask>>=1) peak=fmaxf(peak,__shfl_xor_sync(0xffffffff,peak,mask));
    float scale = fmaxf(1.e-30f,fminf(peak,3.38953139e38f)*(1.0f/127.0f));
    if(!threadIdx.x) scales[blockIdx.x] = scale;
    float divisor = bf(scale);
    Output result;
    #pragma unroll
    for(int j=0;j<16;++j) {
        float normalized = bf(bf(values[j])/divisor);
        result.x[j] = max(-128,min(127,__float2int_rn(normalized)));
    }
    codes[id] = result;
}

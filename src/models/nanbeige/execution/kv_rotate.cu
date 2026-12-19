// Written for NInfer-3090.
#include "models/nanbeige/execution/kv_rotate.h"

#include <cuda_bf16.h>

#include <cstdint>
#include <stdexcept>

namespace ninfer::models::nanbeige {
namespace {

// One warp per 128-vector: lane l holds elements 4l..4l+3. Stages over strides 1,2 are inside the lane, strides
// 4..64 cross lanes by shuffle (stride 4 -> lane^1, ..., 64 -> lane^16).
__global__ void hadamard128_kernel(__nv_bfloat16* __restrict__ x, std::int64_t n) {
    const std::int64_t vec = static_cast<std::int64_t>(blockIdx.x) * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (vec >= n) return;
    const int lane = threadIdx.x & 31;
    __nv_bfloat16* p = x + vec * 128 + lane * 4;
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] = __bfloat162float(p[j]);
    // strides 1 and 2 within the lane
    {
        const float a = v[0] + v[1], b = v[0] - v[1], c = v[2] + v[3], d = v[2] - v[3];
        v[0] = a + c; v[1] = b + d; v[2] = a - c; v[3] = b - d;
    }
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const bool upper = (lane & off) != 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float other = __shfl_xor_sync(0xffffffffu, v[j], off);
            v[j] = upper ? other - v[j] : v[j] + other;
        }
    }
    const float s = 0.08838834764831845f; // 1/sqrt(128)
#pragma unroll
    for (int j = 0; j < 4; ++j) p[j] = __float2bfloat16_rn(v[j] * s);
}

} // namespace

void hadamard128_bf16_inplace(Tensor& x, cudaStream_t stream) {
    if (x.dtype != DType::BF16 || x.ne[0] != 128) { throw std::invalid_argument("hadamard128: BF16 [128, n] expected"); }
    std::int64_t n = 1;
    for (int d = 1; d < 4; ++d) { if (x.ne[d] > 0) n *= x.ne[d]; }
    constexpr int kWarps = 8;
    const std::int64_t blocks = (n + kWarps - 1) / kWarps;
    hadamard128_kernel<<<static_cast<unsigned>(blocks), kWarps * 32, 0, stream>>>(
        static_cast<__nv_bfloat16*>(x.data), n);
}

} // namespace ninfer::models::nanbeige

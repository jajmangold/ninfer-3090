// SM70 blockwise FP8 (E4M3 + UE8M0, block 32) quantize/dequantize kernels.
// Plain CUDA + warp shuffles; the E4M3 conversions use the exact FP16 bridge
// semantics of cuda_fp8.h (verified bit-exact vs the host reference on V100).
#pragma once

#include "ops/common/warp.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

namespace ninfer::ops::detail {

inline constexpr int kFp8BlockwiseBlock = 32;
inline constexpr float kFp8BlockwiseE4M3Max = 448.0f;
inline constexpr float kFp8BlockwiseScaleFloor = 1e-10f;

// One warp per (token, 32-block). Lane i owns element i: absmax reduce,
// frexp-exact scale byte (never 0xFF), RN-even codes via the E4M3 cast.
__global__ __launch_bounds__(32) void fp8_blockwise_quantize_kernel(
    const __nv_bfloat16* __restrict__ x, std::uint8_t* __restrict__ codes,
    std::uint8_t* __restrict__ scales, std::int64_t k, std::int64_t tokens) {
    const std::int64_t block = static_cast<std::int64_t>(blockIdx.x);
    const std::int64_t blocks_per_row = k / kFp8BlockwiseBlock;
    if (block >= tokens * blocks_per_row) return;
    const std::int64_t t = block / blocks_per_row;
    const std::int64_t b = block - t * blocks_per_row;
    const int lane = static_cast<int>(threadIdx.x);
    const std::int64_t base = t * k + b * kFp8BlockwiseBlock;
    const float v = static_cast<float>(x[base + lane]);
    // Full-warp max on every lane (the down-butterfly alone only completes
    // lane 0; the xor-butterfly in warp_max completes all lanes).
    const float amax = warp_max(fabsf(v));
    // Bit-exact scale byte: 2^ceil(log2(max(y, 1e-10))) via frexp, which is
    // exact, unlike log2f at 1-ulp-above-power-of-two inputs.
    const float y = amax / kFp8BlockwiseE4M3Max;
    const float c = y < kFp8BlockwiseScaleFloor ? kFp8BlockwiseScaleFloor : y;
    int e = 0;
    const float m = frexpf(c, &e);
    int eu = (m == 0.5f) ? e - 1 : e;
    int bits = eu + 127;
    if (bits < 1) bits = 1;
    if (bits > 254) bits = 254;
    const float s = ::exp2f(static_cast<float>(eu));
    const float inv = 1.0f / s;
    // fminf/fmaxf clamp order (NaN -> -448), mirroring the reference kernel.
    float q = v * inv;
    q = fminf(fmaxf(q, -kFp8BlockwiseE4M3Max), kFp8BlockwiseE4M3Max);
    __nv_fp8_e4m3 code(q);
    codes[base + lane] = code.__x;
    if (lane == 0) scales[t * (k / kFp8BlockwiseBlock) + b] = static_cast<std::uint8_t>(bits);
}

// Grid-stride dequantize: out = E4M3(code) * 2^(scale-127), RN-even bf16.
// A 0xFF scale (reserved) decodes to NaN.
__global__ void fp8_blockwise_dequantize_kernel(const std::uint8_t* __restrict__ codes,
                                                const std::uint8_t* __restrict__ scales,
                                                __nv_bfloat16* __restrict__ y,
                                                std::int64_t n, std::int64_t k) {
    const std::int64_t blocks_per_row = k / kFp8BlockwiseBlock;
    for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n; i += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
        __nv_fp8_e4m3 code;
        code.__x = codes[i];
        const float w = static_cast<float>(static_cast<__half>(code));
        const std::int64_t t = i / k;
        const std::int64_t b = (i - t * k) / kFp8BlockwiseBlock;
        const unsigned sb = scales[t * blocks_per_row + b];
        const float s =
            (sb == 0xFF) ? nanf("") : ::exp2f(static_cast<float>(static_cast<int>(sb) - 127));
        y[i] = __float2bfloat16_rn(w * s);
    }
}

} // namespace ninfer::ops::detail

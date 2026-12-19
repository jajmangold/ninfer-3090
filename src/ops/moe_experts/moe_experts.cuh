// SM70 MoE expert kernels: fused clamped-relu2 activation (manual RN-even
// BF16 pack, bit-identical to the host reference except libdevice tanhf),
// token-major FP32 combine, and the cuBLAS-batched GEMM setup.
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstring>

namespace ninfer::ops::detail {

__device__ __forceinline__ std::uint16_t moe_bf16_pack(float x) {
    std::uint32_t u;
    std::memcpy(&u, &x, 4);
    if ((u & 0x7fffffffu) >= 0x7f800000u) {
        if ((u & 0x7fffffffu) == 0x7f800000u) return static_cast<std::uint16_t>(u >> 16);
        return static_cast<std::uint16_t>((u >> 16) | 0x40u);
    }
    const std::uint32_t lsb = (u >> 16) & 1u;
    return static_cast<std::uint16_t>((u + 0x7fffu + lsb) >> 16);
}

__device__ __forceinline__ float moe_bf16_unpack(std::uint16_t b) {
    std::uint32_t u = static_cast<std::uint32_t>(b) << 16;
    float x;
    std::memcpy(&x, &u, 4);
    return x;
}

// y[i] = (w ? w[i] : 1) * bf16(relu(bf16(clamp*tanh(x[i]/clamp)))^2).
// With clamp <= 0 the tanh soft clamp is skipped (plain relu^2).
__global__ void moe_clamped_relu2_kernel(const float* __restrict__ x, const float* __restrict__ w,
                                         float clamp, float* __restrict__ y, std::int64_t n) {
    for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n; i += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
        const float v = x[i];
        const float t = clamp > 0.0f ? clamp * tanhf(v / clamp) : v;
        const float b = moe_bf16_unpack(moe_bf16_pack(t));
        const float r = b > 0.0f ? b : 0.0f;
        const float s = moe_bf16_unpack(moe_bf16_pack(r * r));
        y[i] = w ? w[i] * s : s;
    }
}

// Per-route fused activation for the expert path: row r of h (length inter)
// gets weight w[r]. h is [R, I] row-major FP32.
__global__ void moe_expert_act_kernel(const float* __restrict__ h, const float* __restrict__ w,
                                      float clamp, float* __restrict__ out, std::int64_t inter,
                                      std::int64_t routes) {
    for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < routes * inter;
         i += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
        const std::int64_t r = i / inter;
        const float v = h[i];
        const float t = clamp > 0.0f ? clamp * tanhf(v / clamp) : v;
        const float b = moe_bf16_unpack(moe_bf16_pack(t));
        const float rr = b > 0.0f ? b : 0.0f;
        const float s = moe_bf16_unpack(moe_bf16_pack(rr * rr));
        out[i] = w[r] * s;
    }
}

// Token-major FP32 combine: out[t] = sum_j parts[t*K + j], sequential adds.
__global__ void moe_route_combine_kernel(const float* __restrict__ parts, float* __restrict__ out,
                                         std::int64_t width, std::int64_t tokens,
                                         std::int64_t routes_per_token) {
    for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < width * tokens;
         i += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
        const std::int64_t w = i % width;
        const std::int64_t t = i / width;
        float acc = 0.0f;
        for (std::int64_t j = 0; j < routes_per_token; ++j)
            acc += parts[(t * routes_per_token + j) * width + w];
        out[i] = acc;
    }
}

} // namespace ninfer::ops::detail

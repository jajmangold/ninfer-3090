// SM70 top-K MoE router: one warp per token row, K in [1, 32], E in [K, 1024].
// Selection replicates the reference fused_logit_bias_topk exactly: signed
// int32 radix keys (NaN largest, +0 above -0), ascending-index tiebreak,
// above-kth-then-equal output order, exact-pairing renorm sum.
#pragma once

#include "ops/common/warp.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstring>

namespace ninfer::ops::detail {

inline constexpr int kMoeTopkKeyMin = (-2147483647 - 1);

__device__ __forceinline__ std::int32_t moe_topk_radix_key(float x) {
    std::uint32_t bits;
    std::memcpy(&bits, &x, 4);
    std::int32_t key;
    std::memcpy(&key, &bits, 4);
    if (x != x) return 2147483647;
    if (key < 0) key ^= 0x7FFFFFFF;
    return key;
}

__device__ __forceinline__ int moe_topk_warp_max_int(int x) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        int y = __shfl_xor_sync(kFullWarpMask, x, offset);
        x = y > x ? y : x;
    }
    return x;
}

__device__ __forceinline__ int moe_topk_warp_min_int(int x) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        int y = __shfl_xor_sync(kFullWarpMask, x, offset);
        x = y < x ? y : x;
    }
    return x;
}

// K <= 32 slots (slot j owned by lane j), E <= 1024 experts strided over
// the warp (lane l owns l, l+32, ...). out_id/weights layout matches the
// host reference tests/ops/moe_topk_ref.h bit-for-bit on ids and order.
template <bool kHasPad>
__global__ __launch_bounds__(32) void moe_topk_route_kernel(
    const float* __restrict__ scores, const float* __restrict__ bias,
    float* __restrict__ weights, std::int32_t* __restrict__ ids,
    const std::uint8_t* __restrict__ pad, std::int64_t experts, std::int64_t top_k,
    std::int64_t tokens, float routed_scale, float eps, bool renormalize) {
    const std::int64_t t = static_cast<std::int64_t>(blockIdx.x);
    const int lane = static_cast<int>(threadIdx.x);
    if (t >= tokens) return;
    if constexpr (kHasPad) {
        if (pad[t]) {
            for (int j = lane; j < top_k; j += 32) {
                ids[t * top_k + j] = -1;
                weights[t * top_k + j] = 0.0f;
            }
            return;
        }
    }
    // Owned keys (strided) + selection rounds.
    int keys[32];
    int count = 0;
    for (std::int64_t e = lane; e < experts; e += 32) {
        keys[count++] =
            moe_topk_radix_key(scores[t * experts + e] + bias[e]);
    }
    int my_id = 0, my_key = kMoeTopkKeyMin;
    for (std::int64_t j = 0; j < top_k; ++j) {
        int m = kMoeTopkKeyMin;
        for (int i = 0; i < count; ++i)
            if (keys[i] > m) m = keys[i];
        m = moe_topk_warp_max_int(m);
        int idx = static_cast<int>(experts);
        for (int i = 0; i < count; ++i)
            if (keys[i] == m && lane + i * 32 < idx) idx = lane + i * 32;
        idx = moe_topk_warp_min_int(idx);
        if (lane == j) {
            my_id = idx;
            my_key = m;
        }
        for (int i = 0; i < count; ++i)
            if (lane + i * 32 == idx) keys[i] = kMoeTopkKeyMin;
    }
    // Rank order via the reference c/pos argsort: slot l holds rank pos_l;
    // lane r collects the expert at rank r, so lane r owns rank r outright
    // afterwards and writes its own slot. c values are distinct (the group
    // stride E exceeds any id gap), so ranks form a permutation.
    int kth = (lane < top_k) ? my_key : 2147483647;
    kth = moe_topk_warp_min_int(kth);
    int c = 2 * static_cast<int>(experts) + lane;
    if (lane < top_k) c = (my_key == kth ? static_cast<int>(experts) : 0) + my_id;
    int pos = 0;
    for (std::int64_t j = 0; j < top_k; ++j) {
        const int cj = __shfl_sync(kFullWarpMask, c, static_cast<int>(j));
        if (lane < top_k && cj < c) ++pos;
    }
    int my_out = -1;
    for (std::int64_t r = 0; r < top_k; ++r) {
        const unsigned ball =
            __ballot_sync(kFullWarpMask, lane < top_k && pos == r);
        const int src = __ffs(ball) - 1;
        const int idr = __shfl_sync(kFullWarpMask, my_id, src);
        if (lane == r) my_out = idr;
    }
    float sx = 0.0f;
    if (lane < top_k) sx = scores[t * experts + my_out];
    float sig = 0.0f;
    if (lane < top_k) sig = 1.0f / (1.0f + expf(-sx));
    // Renorm sum with the reference pairing: BLOCK_K = 2*last_pow2(K) with
    // last_pow2 the largest power of two <= K.
    int bw = 1;
    while ((bw << 1) <= top_k) bw <<= 1;
    float s = (lane < top_k) ? sig : 0.0f;
    // All lanes execute the shfl uniformly ( Volta shfl_sync requires every
    // masked lane to participate): out-of-range slots are invalid and read
    // as lane 0, then discarded. slot lane+bw >= 32 is always invalid for
    // K <= 32, hence exactly 0.
    const int src0 = (lane + bw < 32) ? lane + bw : 0;
    float hi = __shfl_sync(kFullWarpMask, s, src0);
    if (lane + bw >= 32) hi = 0.0f;
    float a = s + hi;
    for (int half = bw / 2; half >= 2; half /= 2) {
        const int src = (lane < half) ? lane + half : 31;
        const float fetched = __shfl_sync(kFullWarpMask, a, src);
        if (lane < half) a = a + fetched;
    }
    // Final pair sum (covers bw == 1 too: a_1 is zero there because slot 1
    // is invalid when K == 1).
    float total =
        __shfl_sync(kFullWarpMask, a, 0) + __shfl_sync(kFullWarpMask, a, 1);
    float w = sig;
    if (renormalize) w = sig / (total + eps) * routed_scale;
    else w = sig * routed_scale;
    // Lane r owns rank r (my_out[r], w[r]): write its own slot.
    if (lane < top_k) {
        weights[t * top_k + lane] = w;
        ids[t * top_k + lane] = my_out;
    }
}

} // namespace ninfer::ops::detail

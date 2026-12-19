#pragma once

#include "core/device.h"
#include "core/tensor.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ninfer::ops {

// Top-K MoE router for the NemoChonk scheme (NemotronShortcutMoE
// route_logit_space, as run by the reference fused_logit_bias_topk):
// per token row, top-K of (scores + bias) with torch.topk order/tie
// semantics over E experts, weights = sigmoid(unbiased score) /
// (row sum + eps) * routed_scale, ids int32. A row whose padding byte is
// nonzero gets id -1 / weight 0 on every slot.
//
// Differences from the in-tree sparse_moe route (top-8, softmax, 256
// experts, descending ids): this op takes runtime K in [1, 32] and E in
// [K, 1024], selects on biased scores, weights with a renormalized
// sigmoid, and emits ids in torch.topk(sorted=False) order (strictly
// above the k-th key in ascending id order, then equal keys ascending).
// The renormalizing sum uses the reference's exact pairing with
// BLOCK_K = 2*last_pow2(K) (see tests/ops/moe_topk_ref.h); sigmoid is
// libdevice expf with IEEE division, matching the reference kernel
// bit-for-bit on identical inputs but NOT glibc expf (1-ulp diffs exist,
// pinned by /tmp/exp_probe.cu). Contracts that need cross-libc bit parity
// on weights should compare with tolerance (2^-19 relative); ids and
// order are bit-exact unconditionally.
//
// Shapes (E contiguous): scores FP32 {E, T}, bias FP32 {E},
// weights FP32 {K, T}, ids I32 {K, T}. is_padding is absent when
// data == nullptr, else U8 {T}. T >= 1. SM70: one warp per row, no
// tensor cores.
void moe_topk_route(const Tensor& scores, const Tensor& bias, Tensor& weights, Tensor& ids,
                    const Tensor& is_padding, float routed_scale, float eps, bool renormalize,
                    cudaStream_t stream);

// Config contract: one warp per row holds K slots and E/32 strided keys.
inline constexpr int kMoeTopkMaxK = 32;
inline constexpr int kMoeTopkMaxE = 1024;

} // namespace ninfer::ops

#pragma once

#include "core/device.h"
#include "core/tensor.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ninfer::ops {

// Clamped ReLU^2 activation shared by the NemoChonk routed and shared
// experts (moe/kernels.py `_expert_mm` FIRST epilogue and mlp.py
// NemotronShortcutClampedActivation + squared relu):
//
//   t = clamp > 0 ? clamp * tanh(x / clamp) : x
//   b = bf16_rn(t)            (round-half-even, manual bit pack)
//   r = max(b, 0)
//   s = bf16_rn(r * r)        (round-half-even)
//   y = weights ? weights * s : s
//
// x and y are FP32 with identical shapes (operated on as flat numel);
// weights is absent when data == nullptr, else FP32 with the same numel.
// tanh is libdevice tanhf; the host reference uses double tanh, so
// cross-libc agreement is 1-2 ulp — compare with tolerance, except the
// exact zones (zeros, saturation, relu cutoff) which are bit-exact.
// SM70: pure SIMT elementwise, no tensor cores.
void moe_clamped_relu2(const Tensor& x, const Tensor& weights, float clamp, Tensor& y,
                       cudaStream_t stream);

// One MoE expert MLP per route in latent space (NemotronShortcutRoutedExperts
// math, moe/kernels.py `routed_experts` FIRST+SECOND halves):
//
//   h = bf16(x) @ up[e]^T            (FP32 accumulate, per-route expert e)
//   h = clamped_relu2(h) * w         (fused; w = route weight)
//   y = h @ down[e]^T                (FP32 accumulate)
//
// x is BF16 {W, R} (W contiguous, one latent row per route), expert_ids is
// I32 {R} with 0 <= id < E (out-of-range ids are a contract violation;
// the reference zeroes other ranks' experts, which is an EP concern),
// route_weights is FP32 {R}, up is BF16 {W, I, E} (up[e] is I x W
// row-major), down is BF16 {I, W, E} (down[e] is W x I row-major), out is
// FP32 {W, R} per-route (NOT token-summed; see moe_route_combine).
// GEMMs run on cuBLAS batched tensor cores (BF16 in, FP32 accumulate);
// accumulation order inside cuBLAS is unspecified, so compare against the
// FP64 ideal with tolerance (1e-4 relative covers it).
void moe_expert_forward(const Tensor& x, const Tensor& expert_ids, const Tensor& route_weights,
                        const Tensor& up, const Tensor& down, float clamp, Tensor& out,
                        cudaStream_t stream);

// Token-major combine of per-route expert outputs: parts is FP32 {W, R}
// with R == T * routes_per_token, out is FP32 {W, T},
// out[t] = sum_{j < routes_per_token} parts[t*K + j] in row order (FP32
// sequential adds; bit-exact vs the same-order host loop). For reference
// parity (sorted-by-expert accumulation) sort routes by (token, expert)
// before the expert call.
void moe_route_combine(const Tensor& parts, Tensor& out, std::int64_t routes_per_token,
                       cudaStream_t stream);

} // namespace ninfer::ops

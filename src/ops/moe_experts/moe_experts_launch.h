#pragma once

// Host-side launch shims: the .cu translation unit owns all <<<>>> sites and
// the cuBLAS calls.
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ninfer::ops::detail {

void launch_moe_clamped_relu2(const float* x, const float* weights, float clamp, float* y,
                              std::int64_t n, cudaStream_t stream);

void launch_moe_expert_act(const float* h, const float* weights, float clamp, float* out,
                           std::int64_t inter, std::int64_t routes, cudaStream_t stream);

void launch_moe_route_combine(const float* parts, float* out, std::int64_t width,
                              std::int64_t tokens, std::int64_t routes_per_token,
                              cudaStream_t stream);

void launch_moe_batched_gemm_up(const void* const* a_array, const void* const* b_array,
                                void* const* c_array, int inter, int routes, int width,
                                std::int64_t experts, cudaStream_t stream);

void launch_moe_batched_gemm_down(const void* const* a_array, const void* const* b_array,
                                  void* const* c_array, int width, int routes, int inter,
                                  std::int64_t experts, cudaStream_t stream);

} // namespace ninfer::ops::detail

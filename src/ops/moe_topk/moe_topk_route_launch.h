#pragma once

// Host-side launch shims: the .cu translation unit owns all <<<>>> sites.
#include <cuda_runtime.h>

#include <cstdint>

namespace ninfer::ops::detail {

void launch_moe_topk_route(const float* scores, const float* bias, float* weights,
                           std::int32_t* ids, const std::uint8_t* pad, std::int64_t experts,
                           std::int64_t top_k, std::int64_t tokens, float routed_scale,
                           float eps, bool renormalize, cudaStream_t stream);

} // namespace ninfer::ops::detail

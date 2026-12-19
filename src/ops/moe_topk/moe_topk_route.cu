// SM70 launch shims for the top-K MoE router (owns all <<<>>> sites).
#include "core/device.h"
#include "ops/moe_topk/moe_topk_route.cuh"
#include "ops/moe_topk/moe_topk_route_launch.h"

namespace ninfer::ops::detail {

void launch_moe_topk_route(const float* scores, const float* bias, float* weights,
                           std::int32_t* ids, const std::uint8_t* pad, std::int64_t experts,
                           std::int64_t top_k, std::int64_t tokens, float routed_scale,
                           float eps, bool renormalize, cudaStream_t stream) {
    if (pad == nullptr) {
        moe_topk_route_kernel<false>
            <<<static_cast<unsigned>(tokens), 32, 0, stream>>>(
                scores, bias, weights, ids, nullptr, experts, top_k, tokens, routed_scale,
                eps, renormalize);
    } else {
        moe_topk_route_kernel<true>
            <<<static_cast<unsigned>(tokens), 32, 0, stream>>>(
                scores, bias, weights, ids, pad, experts, top_k, tokens, routed_scale,
                eps, renormalize);
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::detail

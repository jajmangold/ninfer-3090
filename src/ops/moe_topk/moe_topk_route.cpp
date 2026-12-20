// Top-K MoE router op entry point: validation, then the SM70 one-warp-per-row
// kernel via the .cu launch shims.
#include "ninfer/ops/moe_topk_route.h"

#include "ops/moe_topk/moe_topk_route_launch.h"

#include <cmath>
#include <stdexcept>

namespace ninfer::ops {
namespace {

void require_owned(const Tensor& t, DType dtype, const char* name, std::int64_t d0,
                   std::int64_t d1) {
    if (t.dtype != dtype) {
        throw std::invalid_argument(std::string("moe_topk_route: ") + name +
                                    " has wrong dtype");
    }
    if (t.ne[0] != d0 || t.ne[1] != d1) {
        throw std::invalid_argument(std::string("moe_topk_route: ") + name +
                                    " has wrong shape");
    }
    if (!t.is_contiguous()) {
        throw std::invalid_argument(std::string("moe_topk_route: ") + name +
                                    " must be contiguous");
    }
    if (t.data == nullptr) {
        throw std::invalid_argument(std::string("moe_topk_route: ") + name +
                                    " data must be non-null");
    }
}

} // namespace

void moe_topk_route(const Tensor& scores, const Tensor& bias, Tensor& weights, Tensor& ids,
                    const Tensor& is_padding, float routed_scale, float eps, bool renormalize,
                    cudaStream_t stream) {
    if (scores.dtype != DType::FP32) {
        throw std::invalid_argument("moe_topk_route: scores must be FP32");
    }
    const std::int64_t experts = scores.ne[0];
    const std::int64_t tokens = scores.ne[1];
    if (tokens <= 0) {
        throw std::invalid_argument("moe_topk_route: T must be positive");
    }
    if (weights.dtype != DType::FP32 || ids.dtype != DType::I32) {
        throw std::invalid_argument("moe_topk_route: weights must be FP32 and ids I32");
    }
    const std::int64_t top_k = weights.ne[0];
    if (top_k <= 0 || top_k > kMoeTopkMaxK) {
        throw std::invalid_argument("moe_topk_route: K must be in [1, 32]");
    }
    if (experts < top_k || experts > kMoeTopkMaxE) {
        throw std::invalid_argument("moe_topk_route: E must be in [K, 1024]");
    }
    if (!std::isfinite(routed_scale) || routed_scale == 0.0f) {
        throw std::invalid_argument("moe_topk_route: routed_scale must be finite nonzero");
    }
    if (!(eps >= 0.0f)) {
        throw std::invalid_argument("moe_topk_route: eps must be non-negative");
    }
    require_owned(scores, DType::FP32, "scores", experts, tokens);
    require_owned(bias, DType::FP32, "bias", experts, 1);
    require_owned(weights, DType::FP32, "weights", top_k, tokens);
    require_owned(ids, DType::I32, "ids", top_k, tokens);
    const std::uint8_t* pad = nullptr;
    if (is_padding.data != nullptr) {
        require_owned(is_padding, DType::U8, "is_padding", tokens, 1);
        pad = static_cast<const std::uint8_t*>(is_padding.data);
    }
    detail::launch_moe_topk_route(static_cast<const float*>(scores.data),
                                  static_cast<const float*>(bias.data),
                                  static_cast<float*>(weights.data),
                                  static_cast<std::int32_t*>(ids.data), pad, experts, top_k,
                                  tokens, routed_scale, eps, renormalize, stream);
}

} // namespace ninfer::ops

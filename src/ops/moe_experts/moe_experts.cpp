// MoE expert op entry points: validation, then SM70 kernels / cuBLAS.
#include "ninfer/ops/moe_experts.h"

#include "ops/moe_experts/moe_experts_launch.h"

#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

namespace ninfer::ops {
namespace {

void require_same_numel(const Tensor& a, const Tensor& b, const char* what) {
    if (a.numel() != b.numel()) {
        throw std::invalid_argument(std::string("moe experts: ") + what +
                                    " numel mismatch");
    }
}

void require_flat(const Tensor& t, DType dtype, const char* name) {
    if (t.dtype != dtype) {
        throw std::invalid_argument(std::string("moe experts: ") + name +
                                    " has wrong dtype");
    }
    if (!t.is_contiguous()) {
        throw std::invalid_argument(std::string("moe experts: ") + name +
                                    " must be contiguous");
    }
    if (t.data == nullptr) {
        throw std::invalid_argument(std::string("moe experts: ") + name +
                                    " data must be non-null");
    }
}

struct DeviceScratch {
    explicit DeviceScratch(std::size_t bytes) : bytes_(bytes) {
        if (bytes_ > 0) CUDA_CHECK(cudaMalloc(&p_, bytes_));
    }
    ~DeviceScratch() {
        if (p_ != nullptr) cudaFree(p_);
    }
    DeviceScratch(const DeviceScratch&) = delete;
    DeviceScratch& operator=(const DeviceScratch&) = delete;
    void* get() const { return p_; }

  private:
    void* p_ = nullptr;
    std::size_t bytes_ = 0;
};

} // namespace

void moe_clamped_relu2(const Tensor& x, const Tensor& weights, float clamp, Tensor& y,
                       cudaStream_t stream) {
    require_flat(x, DType::FP32, "x");
    require_flat(y, DType::FP32, "y");
    require_same_numel(x, y, "x/y");
    const float* w = nullptr;
    if (weights.data != nullptr) {
        require_flat(weights, DType::FP32, "weights");
        require_same_numel(x, weights, "x/weights");
        w = static_cast<const float*>(weights.data);
    }
    if (!(clamp >= 0.0f) && !(clamp <= 0.0f)) {
        throw std::invalid_argument("moe experts: clamp must not be NaN");
    }
    detail::launch_moe_clamped_relu2(static_cast<const float*>(x.data), w, clamp,
                                     static_cast<float*>(y.data), x.numel(), stream);
}

void moe_expert_forward(const Tensor& x, const Tensor& expert_ids, const Tensor& route_weights,
                        const Tensor& up, const Tensor& down, float clamp, Tensor& out,
                        cudaStream_t stream) {
    require_flat(x, DType::BF16, "x");
    require_flat(expert_ids, DType::I32, "expert_ids");
    require_flat(route_weights, DType::FP32, "route_weights");
    require_flat(up, DType::BF16, "up");
    require_flat(down, DType::BF16, "down");
    require_flat(out, DType::FP32, "out");
    const std::int64_t width = x.ne[0];
    const std::int64_t routes = x.ne[1];
    if (width <= 0 || routes <= 0) {
        throw std::invalid_argument("moe experts: x must be {W, R} with W,R > 0");
    }
    if (expert_ids.numel() != routes || route_weights.numel() != routes) {
        throw std::invalid_argument("moe experts: ids/weights must have R entries");
    }
    // up {W, I, E}: up[e] is I x W row-major. down {I, W, E}: down[e] is W x I.
    const std::int64_t inter = up.ne[1];
    const std::int64_t experts = up.ne[2];
    if (inter <= 0 || experts <= 0 || up.ne[0] != width) {
        throw std::invalid_argument("moe experts: up must be {W, I, E}");
    }
    if (down.ne[0] != inter || down.ne[1] != width || down.ne[2] != experts) {
        throw std::invalid_argument("moe experts: down must be {I, W, E}");
    }
    if (out.ne[0] != width || out.ne[1] != routes) {
        throw std::invalid_argument("moe experts: out must be {W, R}");
    }
    if (!(clamp >= 0.0f) && !(clamp <= 0.0f)) {
        throw std::invalid_argument("moe experts: clamp must not be NaN");
    }
    // Route-id range is a host-visible contract: copy ids back once. R is at
    // most tens of thousands of int32s; the sync cost is negligible next to
    // two batched GEMMs and documents the EP handoff (out-of-range routes
    // contribute zero there; here they are rejected).
    std::vector<std::int32_t> ids(static_cast<std::size_t>(routes));
    CUDA_CHECK(cudaMemcpyAsync(ids.data(), expert_ids.data, ids.size() * sizeof(std::int32_t),
                               cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    for (std::int64_t r = 0; r < routes; ++r) {
        if (ids[static_cast<std::size_t>(r)] < 0 || ids[static_cast<std::size_t>(r)] >= experts) {
            throw std::invalid_argument("moe experts: expert id out of [0, E)");
        }
    }
    const auto* x_b = static_cast<const std::uint16_t*>(x.data);
    const auto* up_b = static_cast<const std::uint16_t*>(up.data);
    const auto* down_b = static_cast<const std::uint16_t*>(down.data);
    std::vector<const void*> a_up(ids.size()), b_up(ids.size());
    std::vector<const void*> a_down(ids.size()), b_down(ids.size());
    std::vector<void*> c_up(ids.size()), c_down(ids.size());
    DeviceScratch hidden(static_cast<std::size_t>(routes) * inter * sizeof(float));
    auto* h = static_cast<float*>(hidden.get());
    auto* y = static_cast<float*>(out.data);
    for (std::size_t r = 0; r < ids.size(); ++r) {
        const std::size_t e = static_cast<std::size_t>(ids[r]);
        a_up[r] = up_b + e * inter * width;
        b_up[r] = x_b + r * width;
        c_up[r] = h + r * inter;
        a_down[r] = down_b + e * width * inter;
        b_down[r] = h + r * inter;
        c_down[r] = y + r * width;
    }
    DeviceScratch d_a_up(ids.size() * sizeof(void*));
    DeviceScratch d_b_up(ids.size() * sizeof(void*));
    DeviceScratch d_c_up(ids.size() * sizeof(void*));
    DeviceScratch d_a_down(ids.size() * sizeof(void*));
    DeviceScratch d_b_down(ids.size() * sizeof(void*));
    DeviceScratch d_c_down(ids.size() * sizeof(void*));
    CUDA_CHECK(cudaMemcpyAsync(d_a_up.get(), a_up.data(), ids.size() * sizeof(void*),
                               cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_b_up.get(), b_up.data(), ids.size() * sizeof(void*),
                               cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_c_up.get(), c_up.data(), ids.size() * sizeof(void*),
                               cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_a_down.get(), a_down.data(), ids.size() * sizeof(void*),
                               cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_b_down.get(), b_down.data(), ids.size() * sizeof(void*),
                               cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_c_down.get(), c_down.data(), ids.size() * sizeof(void*),
                               cudaMemcpyHostToDevice, stream));
    const auto* au = static_cast<const void* const*>(d_a_up.get());
    const auto* bu = static_cast<const void* const*>(d_b_up.get());
    auto* cu = static_cast<void* const*>(d_c_up.get());
    const auto* ad = static_cast<const void* const*>(d_a_down.get());
    const auto* bd = static_cast<const void* const*>(d_b_down.get());
    auto* cd = static_cast<void* const*>(d_c_down.get());
    detail::launch_moe_batched_gemm_up(au, bu, cu, static_cast<int>(inter),
                                       static_cast<int>(routes), static_cast<int>(width),
                                       experts, stream);
    detail::launch_moe_expert_act(h, static_cast<const float*>(route_weights.data), clamp, h,
                                  inter, routes, stream);
    detail::launch_moe_batched_gemm_down(ad, bd, cd, static_cast<int>(width),
                                         static_cast<int>(routes), static_cast<int>(inter),
                                         experts, stream);
}

void moe_route_combine(const Tensor& parts, Tensor& out, std::int64_t routes_per_token,
                       cudaStream_t stream) {
    require_flat(parts, DType::FP32, "parts");
    require_flat(out, DType::FP32, "out");
    const std::int64_t width = parts.ne[0];
    const std::int64_t routes = parts.ne[1];
    if (width <= 0 || routes_per_token <= 0 || routes <= 0) {
        throw std::invalid_argument("moe experts: combine needs W,R,K > 0");
    }
    if (routes % routes_per_token != 0) {
        throw std::invalid_argument("moe experts: R must be a multiple of K");
    }
    if (out.ne[0] != width || out.ne[1] != routes / routes_per_token) {
        throw std::invalid_argument("moe experts: out must be {W, T}");
    }
    detail::launch_moe_route_combine(static_cast<const float*>(parts.data),
                                     static_cast<float*>(out.data), width,
                                     routes / routes_per_token, routes_per_token, stream);
}

} // namespace ninfer::ops

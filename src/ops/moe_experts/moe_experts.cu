// SM70 launch shims for MoE expert kernels + cuBLAS batched expert GEMMs
// (BF16 in, FP32 accumulate on tensor cores).
#include "core/device.h"
#include "ops/moe_experts/moe_experts.cuh"
#include "ops/moe_experts/moe_experts_launch.h"

#include <cublas_v2.h>

#include <stdexcept>
#include <string>
#include <vector>

namespace ninfer::ops::detail {
namespace {

void check_blas(cublasStatus_t status, const char* what) {
    if (status != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(std::string("moe experts cuBLAS: ") + what);
    }
}

cublasHandle_t moe_blas_handle() {
    static cublasHandle_t handle = nullptr;
    if (handle == nullptr) check_blas(cublasCreate(&handle), "cublasCreate");
    return handle;
}

void batched_gemm(const void* const* a_array, const void* const* b_array, void* const* c_array,
                  bool trans_a, int m, int n, int k, int lda, int ldb, int ldc, int batches,
                  cudaStream_t stream) {
    cublasHandle_t blas = moe_blas_handle();
    check_blas(cublasSetStream(blas, stream), "cublasSetStream");
    const float alpha = 1.0f, beta = 0.0f;
    check_blas(cublasGemmBatchedEx(blas, trans_a ? CUBLAS_OP_T : CUBLAS_OP_N, CUBLAS_OP_N, m,
                                  n, k, &alpha, a_array, CUDA_R_16BF, lda, b_array,
                                  CUDA_R_16BF, ldb, &beta, c_array, CUDA_R_32F, ldc,
                                  batches, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT),
               "cublasGemmBatchedEx");
}

} // namespace

void launch_moe_clamped_relu2(const float* x, const float* weights, float clamp, float* y,
                              std::int64_t n, cudaStream_t stream) {
    constexpr int kThreads = 256;
    const std::int64_t grid = (n + kThreads - 1) / kThreads;
    moe_clamped_relu2_kernel<<<static_cast<unsigned>(grid), kThreads, 0, stream>>>(
        x, weights, clamp, y, n);
    CUDA_CHECK(cudaGetLastError());
}

void launch_moe_expert_act(const float* h, const float* weights, float clamp, float* out,
                           std::int64_t inter, std::int64_t routes, cudaStream_t stream) {
    constexpr int kThreads = 256;
    const std::int64_t n = routes * inter;
    const std::int64_t grid = (n + kThreads - 1) / kThreads;
    moe_expert_act_kernel<<<static_cast<unsigned>(grid), kThreads, 0, stream>>>(
        h, weights, clamp, out, inter, routes);
    CUDA_CHECK(cudaGetLastError());
}

void launch_moe_route_combine(const float* parts, float* out, std::int64_t width,
                              std::int64_t tokens, std::int64_t routes_per_token,
                              cudaStream_t stream) {
    constexpr int kThreads = 256;
    const std::int64_t n = width * tokens;
    const std::int64_t grid = (n + kThreads - 1) / kThreads;
    moe_route_combine_kernel<<<static_cast<unsigned>(grid), kThreads, 0, stream>>>(
        parts, out, width, tokens, routes_per_token);
    CUDA_CHECK(cudaGetLastError());
}

// Up: Y[R, I] = X[R, W] @ U_e[I, W]^T, computed as Y^T = U @ X^T.
void launch_moe_batched_gemm_up(const void* const* a_array, const void* const* b_array,
                                void* const* c_array, int inter, int routes, int width,
                                std::int64_t experts, cudaStream_t stream) {
    (void)experts;
    batched_gemm(a_array, b_array, c_array, true, inter, routes, width, width, width, inter,
                 routes, stream);
}

// Down: Y2[R, W] = H[R, I] @ D_e[W, I]^T, computed as Y2^T = D @ H^T.
void launch_moe_batched_gemm_down(const void* const* a_array, const void* const* b_array,
                                  void* const* c_array, int width, int routes, int inter,
                                  std::int64_t experts, cudaStream_t stream) {
    (void)experts;
    batched_gemm(a_array, b_array, c_array, true, width, routes, inter, inter, inter, width,
                 routes, stream);
}

} // namespace ninfer::ops::detail

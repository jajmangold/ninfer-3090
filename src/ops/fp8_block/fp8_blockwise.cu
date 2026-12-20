// SM70 launch shims for the blockwise FP8 kernels (owns all <<<>>> sites).
#include "core/device.h"
#include "ops/fp8_block/fp8_blockwise.cuh"
#include "ops/fp8_block/fp8_blockwise_launch.h"

namespace ninfer::ops::detail {

void launch_fp8_blockwise_quantize(const __nv_bfloat16* x, std::uint8_t* codes,
                                   std::uint8_t* scales, std::int64_t k,
                                   std::int64_t tokens, cudaStream_t stream) {
    const std::int64_t blocks = tokens * (k / kFp8BlockwiseBlock);
    fp8_blockwise_quantize_kernel<<<static_cast<unsigned>(blocks), 32, 0, stream>>>(
        x, codes, scales, k, tokens);
    CUDA_CHECK(cudaGetLastError());
}

void launch_fp8_blockwise_dequantize(const std::uint8_t* codes, const std::uint8_t* scales,
                                     __nv_bfloat16* y, std::int64_t n, std::int64_t k,
                                     cudaStream_t stream) {
    constexpr int kThreads = 256;
    const std::int64_t grid = (n + kThreads - 1) / kThreads;
    fp8_blockwise_dequantize_kernel<<<static_cast<unsigned>(grid), kThreads, 0, stream>>>(
        codes, scales, y, n, k);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::detail

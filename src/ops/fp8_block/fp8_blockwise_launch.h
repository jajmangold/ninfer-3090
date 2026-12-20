#pragma once

// Host-side launch shims: the .cu translation unit owns all <<<>>> launches
// so the validating .cpp stays plain host C++ (the g++/nvcc split the
// linear_attention ops use).
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace ninfer::ops::detail {

void launch_fp8_blockwise_quantize(const __nv_bfloat16* x, std::uint8_t* codes,
                                   std::uint8_t* scales, std::int64_t k,
                                   std::int64_t tokens, cudaStream_t stream);

void launch_fp8_blockwise_dequantize(const std::uint8_t* codes, const std::uint8_t* scales,
                                     __nv_bfloat16* y, std::int64_t n, std::int64_t k,
                                     cudaStream_t stream);

} // namespace ninfer::ops::detail

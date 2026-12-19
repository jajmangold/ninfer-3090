// Blockwise FP8 (E4M3 + UE8M0) quantize/dequantize op entry points.
#include "ninfer/ops/fp8_blockwise.h"

#include "ops/fp8_block/fp8_blockwise_launch.h"

#include <stdexcept>

namespace ninfer::ops {
namespace {

void require_2d(const Tensor& t, DType dtype, const char* name, std::int64_t d0,
                std::int64_t d1) {
    if (t.dtype != dtype) {
        throw std::invalid_argument(std::string("fp8 blockwise: ") + name +
                                    " has wrong dtype");
    }
    if (t.ne[0] != d0 || t.ne[1] != d1) {
        throw std::invalid_argument(std::string("fp8 blockwise: ") + name +
                                    " has wrong shape");
    }
    if (!t.is_contiguous()) {
        throw std::invalid_argument(std::string("fp8 blockwise: ") + name +
                                    " must be contiguous");
    }
    if (t.data == nullptr) {
        throw std::invalid_argument(std::string("fp8 blockwise: ") + name +
                                    " data must be non-null");
    }
}

} // namespace

void fp8_e4m3_block_quantize(const Tensor& x, Tensor& codes, Tensor& scales,
                             cudaStream_t stream) {
    if (x.dtype != DType::BF16) {
        throw std::invalid_argument("fp8_e4m3_block_quantize: x must be BF16");
    }
    const std::int64_t tokens = x.ne[1];
    const std::int64_t k = x.ne[0];
    if (tokens <= 0 || k <= 0 || k % kFp8BlockwiseBlock != 0) {
        throw std::invalid_argument(
            "fp8_e4m3_block_quantize: K must be a positive multiple of 32");
    }
    require_2d(x, DType::BF16, "x", k, tokens);
    require_2d(codes, DType::U8, "codes", k, tokens);
    require_2d(scales, DType::U8, "scales", k / kFp8BlockwiseBlock, tokens);
    detail::launch_fp8_blockwise_quantize(static_cast<const __nv_bfloat16*>(x.data),
                                          static_cast<std::uint8_t*>(codes.data),
                                          static_cast<std::uint8_t*>(scales.data), k,
                                          tokens, stream);
}

void fp8_e4m3_block_dequantize(const Tensor& codes, const Tensor& scales, Tensor& y,
                               cudaStream_t stream) {
    if (codes.dtype != DType::U8) {
        throw std::invalid_argument("fp8_e4m3_block_dequantize: codes must be U8");
    }
    const std::int64_t tokens = codes.ne[1];
    const std::int64_t k = codes.ne[0];
    if (tokens <= 0 || k <= 0 || k % kFp8BlockwiseBlock != 0) {
        throw std::invalid_argument(
            "fp8_e4m3_block_dequantize: K must be a positive multiple of 32");
    }
    require_2d(codes, DType::U8, "codes", k, tokens);
    require_2d(scales, DType::U8, "scales", k / kFp8BlockwiseBlock, tokens);
    require_2d(y, DType::BF16, "y", k, tokens);
    const std::int64_t n = tokens * k;
    detail::launch_fp8_blockwise_dequantize(static_cast<const std::uint8_t*>(codes.data),
                                            static_cast<const std::uint8_t*>(scales.data),
                                            static_cast<__nv_bfloat16*>(y.data), n, k,
                                            stream);
}

} // namespace ninfer::ops

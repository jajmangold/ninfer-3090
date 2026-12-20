#pragma once

#include "core/device.h"
#include "core/tensor.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ninfer::ops {

// Blockwise FP8 (E4M3 + UE8M0) quantize/dequantize for the NemoChonk BLOCK
// quantization scheme (params.json `quantization`: qformat fp8_e4m3, dynamic
// per-token activations, weight blocks of 1 row x 32 K, UE8M0 scales).
// Reusable, config-free contract: the block size is fixed at 32 by the
// format, so the only validation is K % 32 == 0. Model code owns the
// packing of these bytes into Weight/checkpoint layouts; this op owns the
// exact numeric contract, verified against the Mistral reference kernel's
// scale rule (tests/ops/fp8_block_ref.h).
//
// Codes are raw E4M3 bytes (exponent bias 7, extended normals through
// exp=15, max magnitude 448, NaN = 0x7F/0xFF only). Scales are raw UE8M0
// bytes with value 2^(bits-127); 0xFF is reserved and decodes to NaN.
// The quantizer never emits 0xFF: its scale is
// 2^ceil(log2(max(absmax/448, 1e-10))), computed bit-exactly (frexp, no
// log2f edge), clamped to [0x01, 0xFE]. Element quantization clamps with
// fminf/fmaxf semantics (NaN input maps to -448, like the reference) and
// rounds half-even. The dequantizer is bit-exact: out = E4M3(code) * scale.
//
// SM70: plain CUDA + warp shuffles, no tensor cores, no sm_80+
// instructions; the E4M3 widening uses the exact FP16 bridge like the
// existing fp8 A16 path.

inline constexpr int kFp8BlockwiseBlock = 32;

// Dynamic per-token activation quantize: x is BF16 with K contiguous
// (Tensor shape {K, T}, K % 32 == 0), codes is U8 {K, T}, scales is U8
// {K/32, T}. No other arguments may overlap each other.
void fp8_e4m3_block_quantize(const Tensor& x, Tensor& codes, Tensor& scales,
                             cudaStream_t stream);

// Blockwise dequantize: codes U8 {K, T}, scales U8 {K/32, T} (K % 32 == 0),
// y is BF16 {K, T}. A 0xFF scale decodes to NaN (reserved encoding).
void fp8_e4m3_block_dequantize(const Tensor& codes, const Tensor& scales, Tensor& y,
                               cudaStream_t stream);

} // namespace ninfer::ops

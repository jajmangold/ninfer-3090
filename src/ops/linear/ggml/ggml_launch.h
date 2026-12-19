#pragma once

// Private launchers of the GGML block-format linears (src/ops/linear/ggml). Not a contract: the
// wrappers in linear.cpp and wrapper/linear_add.cpp validate and dispatch through ggml_dispatch.h.

#include "core/weight.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ninfer::ops::detail {

// Decode route, 1 <= t <= kGgmlDecodeMaxTokens: one kernel that applies the Q8_1 cast to x in
// shared memory and runs a dp4a GEMV over the weight rows. `residual` selects the LinearAdd
// epilogue (out += W x); otherwise out = W x.
template <QType F>
void ggml_mmvq_launch(const std::uint8_t* w, const __nv_bfloat16* x, __nv_bfloat16* out,
                      std::int32_t n, std::int32_t k, std::int32_t t, bool residual,
                      cudaStream_t stream);

// The opt-in int8 tensor-core decode route (ggml_mma_decode.cuh, LinearPolicy::AllowA8GgmlDecodeMma),
// 1 <= t <= kGgmlDecodeMaxTokens: the same Q8_1 cast in shared memory, then mma.sync s8 tiles of 16
// rows by 8 columns in ggml_mma_emulation.h's fixed order. w is 16-byte aligned and n % 16 == 0.
// The staged decode route (sm_70 builds; ggml_mmvq.cuh, mmvq_body's Direct): x cast once into
// `staged` (ggml_mmvq_staged_bytes(k, t) bytes, 16-byte aligned), then the GEMV reads it. Returns
// false, launching nothing, when the build, the format or K does not take it; the caller then runs
// ggml_mmvq_launch, which gives the same bits.
template <QType F>
bool ggml_mmvq_staged_launch(const std::uint8_t* w, const __nv_bfloat16* x, unsigned char* staged,
                             __nv_bfloat16* out, std::int32_t n, std::int32_t k, std::int32_t t, bool residual,
                             cudaStream_t stream);

// The staging bytes of one staged call: T * K codes, then T * K / 32 FP32 scales.
inline std::size_t ggml_mmvq_staged_bytes(std::int32_t k, std::int32_t t) {
    return static_cast<std::size_t>(t) * static_cast<std::size_t>(k) +
           static_cast<std::size_t>(t) * static_cast<std::size_t>(k / 32) * 4;
}

template <QType F>
void ggml_mma_decode_launch(const std::uint8_t* w, const __nv_bfloat16* x, __nv_bfloat16* out,
                            std::int32_t n, std::int32_t k, std::int32_t t, bool residual,
                            cudaStream_t stream);

// linear_pair's decode route: out1 = W1 x and out2 = W2 x in one launch, each row computed as
// ggml_mmvq_launch computes it. (first, second, n1, n2, k) must satisfy ggml_pair_registered.
void ggml_mmvq_pair_launch(QType first, QType second, const std::uint8_t* w1, const std::uint8_t* w2,
                           const __nv_bfloat16* x, __nv_bfloat16* out1, __nv_bfloat16* out2, std::int32_t n1,
                           std::int32_t n2, std::int32_t k, std::int32_t t, cudaStream_t stream);

// The sm_70 tensor-core route of the Q8_0 linears (ggml_q8_hmma.cuh): mma.sync.m8n8k4 over the
// GEMV's Q8_1 cast, with the one-column GEMV's bits in every column. Returns false, launching
// nothing, unless the build is sm_70, NINFER_GGML_Q8_HMMA is not 0, K is 2048 or 4096,
// ggml_q8_hmma_min_tokens(k) <= t <= kGgmlQ8HmmaMaxTokens, N is a multiple of 16 (any N for fp32)
// and w and x are 16-byte aligned. Needs no workspace.
std::int32_t ggml_q8_hmma_min_tokens(std::int32_t k);
// The sm_70 tensor-core route of the IQ4_XS linears (ggml_iq4_hmma.cuh), K = 3072: bit-exact with the
// decode GEMV at kGgmlIq4HmmaMinTokens <= t <= kGgmlIq4HmmaMaxTokens, N a multiple of 16, 16-byte aligned weight.
bool ggml_iq4_hmma_covers(std::int32_t n, std::int32_t k, std::int32_t t);
// K = 6144 / 10752 at t = 9..16: the activation cast runs once into `stage` (ggml_iq4_hmma_gx_stage_bytes(k),
// 16-byte aligned), the tensor-core kernel reads it from global memory.
std::size_t ggml_iq4_hmma_gx_stage_bytes(std::int32_t k);
bool ggml_iq4_hmma_gx_launch(const std::uint8_t* w, const __nv_bfloat16* x, __nv_bfloat16* out, std::int32_t n,
                             std::int32_t k, std::int32_t t, bool residual, unsigned char* stage, cudaStream_t stream);
bool ggml_iq4_hmma_launch(const std::uint8_t* w, const __nv_bfloat16* x, __nv_bfloat16* out, std::int32_t n,
                          std::int32_t k, std::int32_t t, bool residual, cudaStream_t stream);
bool ggml_q8_hmma_covers(std::int32_t k);
bool ggml_q8_hmma_launch(const std::uint8_t* w, const __nv_bfloat16* x, __nv_bfloat16* out, std::int32_t n,
                         std::int32_t k, std::int32_t t, bool residual, cudaStream_t stream);
bool ggml_q8_hmma_pair_launch(const std::uint8_t* w1, const std::uint8_t* w2, const __nv_bfloat16* x,
                              __nv_bfloat16* out1, __nv_bfloat16* out2, std::int32_t n1, std::int32_t n2,
                              std::int32_t k, std::int32_t t, cudaStream_t stream);
bool ggml_q8_hmma_fp32_launch(const std::uint8_t* w, const __nv_bfloat16* x, float* out, std::int32_t n,
                              std::int32_t k, std::int32_t t, cudaStream_t stream);

// Wide route: int8 tensor-core GEMM over the Q8_1 activation in (xq, xd), written by
// ggml_quantize_q8_1_launch. Requires n % 128 == 0 and k % 128 == 0.
template <QType F>
void ggml_mmq_launch(const std::uint8_t* w, const std::int8_t* xq, const float* xd,
                     __nv_bfloat16* out, std::int32_t n, std::int32_t k, std::int32_t t,
                     bool residual, float* partial, std::int32_t splits, cudaStream_t stream);
// `splits` > 1 divides K over that many CTA slices: `partial` (ggml_mmq_partial_bytes(n, t, splits)
// device bytes, 16-byte aligned) holds their FP32 tiles and a reduce kernel sums them in slice order.
// choose_splits: enough k slices to put about 6.5 CTAs per SM in flight (the 128-row MMQ tile leaves most
// SMs idle at small T), at most 3 and never under four k tiles per slice. Tuned with Optuna on IQ4_XS
// Nanbeige (T = 12..64, 80-SM V100): beyond three slices the reduce traffic outweighs the occupancy.
inline std::int32_t ggml_mmq_choose_splits(std::int32_t n, std::int32_t k, std::int32_t t, std::int32_t sms) {
    const std::int32_t tok   = t <= 32 ? 32 : 64;
    const std::int32_t ctas  = (n / 128) * ((t + tok - 1) / tok);
    const std::int32_t tiles = k / 128;
    const std::int32_t want  = sms * 13 / 2;
    std::int32_t splits      = (want + ctas - 1) / ctas;
    splits                   = splits > tiles / 4 ? tiles / 4 : splits;
    return splits < 1 ? 1 : (splits > 3 ? 3 : splits);
}
inline std::size_t ggml_mmq_partial_bytes(std::int32_t n, std::int32_t t, std::int32_t splits) {
    return splits > 1 ? static_cast<std::size_t>(splits) * static_cast<std::size_t>(n) * static_cast<std::size_t>(t) * sizeof(float) : 0;
}

// The Q8_1 cast of a BF16 [K,T] activation: xq int8 [T][K] (row t at xq + t k) and one FP32 scale
// per 32 values, xd [T][K / 32]. k % 32 == 0.
void ggml_quantize_q8_1_launch(const __nv_bfloat16* x, std::int32_t k, std::int32_t t,
                               std::int8_t* xq, float* xd, cudaStream_t stream);

} // namespace ninfer::ops::detail

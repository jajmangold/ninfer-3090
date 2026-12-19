#pragma once

// Fork-only (agents/nanbeige NB-028): sm_70 tensor-core route of the IQ4_XS linears at verify widths, the Q8_0
// route's (ggml_q8_hmma.cuh) kernel with IQ4_XS weight staging. mma.sync.m8n8k4 (FP16 operands, FP32
// accumulation) in place of the dp4a GEMV for T up to 16 (K = 3072 smem-staged int8/FP16 activations; K = 6144/10752 via a cast pre-pass in global memory): the codebook values and Q8_1 codes are
// integers in [-127, 127], exact in binary16, so every 32-value block sum is exact and the
// column results are the GEMV's bit for bit (same chains, same fold order, same butterfly).

#include "ops/linear/ggml/ggml_blocks.cuh"
#include "ops/linear/ggml/ggml_mmvq.cuh"
#include "ops/linear/ggml/ggml_q8_hmma.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ninfer::ops::ggml {

// CB 32-value sub-blocks of one row per chunk = CB / 8 IQ4_XS super-blocks of 136 bytes.
template <int CB>
struct Iq4HmmaChunk {
    static constexpr int kRowBytes  = CB / 8 * 136;
    static constexpr int kStride    = kRowBytes + 4; // an odd word count
    static constexpr int kUnits     = kQ8HmmaTileRows * kRowBytes / 16;
    static constexpr int kPerThread = (kUnits + kQ8HmmaThreads - 1) / kQ8HmmaThreads;
    static_assert(kRowBytes % 16 == 0 && (kStride / 4) % 2 == 1);
};

template <int K>
struct Iq4HmmaGeometry {
    static constexpr int kSubs     = K / kSubValues;
    static constexpr int kLanes    = mmvq_lanes_per_row(kSubs);
    static constexpr int kRowBytes = K / 256 * 136;
    static_assert(K % 256 == 0 && (kLanes == 16 || kLanes == 32));
};

// Sub-blocks per chunk: the whole row (one barrier round per tile) when it fits.
template <int K>
inline constexpr int kIq4HmmaChunkBlocks = (K / 32 <= 96) ? K / 32 : 32;

template <int K, int TP, bool GX = false, bool X8 = false>
constexpr std::size_t iq4_hmma_shared_bytes() {
    using G                        = Iq4HmmaGeometry<K>;
    constexpr std::size_t x_bytes  = GX ? 0 : static_cast<std::size_t>(TP) * ((X8 ? K : 2 * K) + 16);
    constexpr std::size_t chunk    = static_cast<std::size_t>(kQ8HmmaTileRows) * Iq4HmmaChunk<kIq4HmmaChunkBlocks<K>>::kStride;
    constexpr std::size_t red      = static_cast<std::size_t>(16) * TP * kQ8HmmaRedStride * 4;
    constexpr std::size_t body     = TP == 8 ? (chunk + red) : (chunk > red ? chunk : red);
    return x_bytes + (GX ? 0 : static_cast<std::size_t>(TP) * G::kSubs * 4) + body;
}

// Pre-pass: the Q8_1 cast of the activations done once (not per CTA). xg: TP rows of 2K bytes in the
// kernel's smem layout (two K-byte halves of 16-byte parts per 32-value sub-block); xdg: TP x kSubs scales.
template <int K, int TP>
__global__ void __launch_bounds__(256) ggml_iq4_hmma_cast_kernel(const __nv_bfloat16* __restrict__ x,
                                                                 unsigned char* __restrict__ xg,
                                                                 float* __restrict__ xdg, int t_real) {
    constexpr int kSubs      = K / kSubValues;
    constexpr int kCastLanes = 4;
    const int part           = static_cast<int>(threadIdx.x) % kCastLanes;
    const int g              = static_cast<int>(blockIdx.x) * (256 / kCastLanes) + static_cast<int>(threadIdx.x) / kCastLanes;
    if (g >= TP * kSubs) { return; }
    const bool real = g < t_real * kSubs;
    const int t     = g / kSubs;
    const int gi    = g - t * kSubs;
    float value[32 / kCastLanes];
    const uint4 raw = real ? *reinterpret_cast<const uint4*>(x + static_cast<std::size_t>(t) * K + kSubValues * gi + 8 * part)
                           : make_uint4(0, 0, 0, 0);
    const std::uint32_t bits[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        value[2 * i]     = __uint_as_float(bits[i] << 16);
        value[2 * i + 1] = __uint_as_float(bits[i] & 0xFFFF0000U);
    }
    int words[8 / kCastLanes];
    const float d = quantize_q8_1_part<kCastLanes>(value, words);
    uint4 h4      = make_uint4(0, 0, 0, 0);
    if (real) {
        q8_hmma_i8x4_to_h2x2(static_cast<unsigned>(words[0]), h4.x, h4.y);
        q8_hmma_i8x4_to_h2x2(static_cast<unsigned>(words[1]), h4.z, h4.w);
    }
    *reinterpret_cast<uint4*>(xg + static_cast<std::size_t>(t) * 2 * K + (part < 2 ? 0 : K) + 32 * gi + 16 * (part & 1)) = h4;
    if (part == 0) { xdg[static_cast<std::size_t>(g)] = real ? d : 0.0F; }
}

// x is BF16 [K, t] (column c at x + c K); out OutType [n, t]; 1 <= t <= TP; K / 32 a multiple of 32.
template <int K, int TP, bool Residual, class OutType = __nv_bfloat16, bool GX = false, int MinBlocks = 1, bool X8 = false>
__global__ void __launch_bounds__(kQ8HmmaThreads, MinBlocks)
    ggml_iq4_hmma_kernel(const std::uint8_t* __restrict__ w1, const __nv_bfloat16* __restrict__ x,
                         OutType* __restrict__ out1, int n1, int t_real, const unsigned char* __restrict__ xg = nullptr,
                         const float* __restrict__ xdg = nullptr) {
    using G                      = Iq4HmmaGeometry<K>;
    constexpr bool kSeparateRed  = TP == 8;
    constexpr int kCB            = kIq4HmmaChunkBlocks<K>;
    using C                      = Iq4HmmaChunk<kCB>;
    constexpr int kTG            = TP / 8;
    constexpr int kChunks        = (G::kSubs + kCB - 1) / kCB;
    constexpr int kUnitsRow      = C::kRowBytes / 16;
    constexpr int kXHStride      = 2 * K + 16;
    constexpr int kXBufBytes     = GX ? 0 : TP * (X8 ? K + 16 : kXHStride);
    constexpr int kXStride       = GX ? 2 * K : (X8 ? K + 16 : kXHStride);

    extern __shared__ __align__(16) unsigned char smem[];
    auto* xh  = smem;
    auto* xd_sm = reinterpret_cast<float*>(smem + kXBufBytes);
    const unsigned char* xhp = GX ? xg : xh;
    const float* xdp         = GX ? xdg : xd_sm;
    auto* xd                 = xd_sm;
    auto* wch = smem + kXBufBytes + (GX ? 0 : TP * G::kSubs * 4);
    auto* red = reinterpret_cast<float*>(kSeparateRed ? (wch + kQ8HmmaTileRows * C::kStride) : wch);

    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;

    Tables tables;
    load_tables<QType::GGML_IQ4_XS>(tables, nullptr);

    const int tiles = (n1 + kQ8HmmaTileRows - 1) / kQ8HmmaTileRows;
    int tile        = static_cast<int>(blockIdx.x);

    uint4 pre[C::kPerThread];
#define NINFER_IQ4_HMMA_LOAD_CHUNK(TL, U)                                                                    \
    _Pragma("unroll") for (int k = 0; k < C::kPerThread; ++k) {                                              \
        const int idx = static_cast<int>(threadIdx.x) + k * kQ8HmmaThreads;                                  \
        if (idx < C::kUnits && (TL) < tiles) { pre[k] = make_uint4(0, 0, 0, 0); }                    \
        if (idx < C::kUnits && (TL) < tiles && (U) * C::kRowBytes + (idx % kUnitsRow) * 16 < G::kRowBytes) {                                                               \
            const int r   = idx / kUnitsRow;                                                                 \
            const int c   = idx - r * kUnitsRow;                                                             \
            const int row = (TL) * kQ8HmmaTileRows + r;                                                      \
            pre[k]        = row < n1 ? __ldg(reinterpret_cast<const uint4*>(w1 + static_cast<std::size_t>(row) * G::kRowBytes + \
                                                                          (U) * C::kRowBytes) + c)           \
                                     : make_uint4(0, 0, 0, 0);                                               \
        }                                                                                                    \
    }

    NINFER_IQ4_HMMA_LOAD_CHUNK(tile, 0)

    // The Q8_1 cast, as the Q8 route's (four lanes per 32-value group), stored as exact FP16.
    if constexpr (!GX) {
        constexpr int kCastLanes = 4;
        const int part           = lane % kCastLanes;
        for (int base = warp * (32 / kCastLanes); base < TP * G::kSubs; base += kQ8HmmaThreads / kCastLanes) {
            const int g     = base + lane / kCastLanes;
            const bool real = g < t_real * G::kSubs;
            const int t     = g / G::kSubs;
            const int gi    = g - t * G::kSubs;
            float value[32 / kCastLanes];
            const uint4 raw = real ? *reinterpret_cast<const uint4*>(x + static_cast<std::size_t>(t) * K +
                                                                     kSubValues * gi + 8 * part)
                                   : make_uint4(0, 0, 0, 0);
            const std::uint32_t bits[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                value[2 * i]     = __uint_as_float(bits[i] << 16);
                value[2 * i + 1] = __uint_as_float(bits[i] & 0xFFFF0000U);
            }
            int words[8 / kCastLanes];
            const float d = quantize_q8_1_part<kCastLanes>(value, words);
            if (g < TP * G::kSubs) {
                if constexpr (X8) {
                    *reinterpret_cast<uint2*>(xh + t * kXStride + 32 * gi + 8 * part) =
                        real ? make_uint2(static_cast<unsigned>(words[0]), static_cast<unsigned>(words[1])) : make_uint2(0, 0);
                } else {
                    uint4 h4 = make_uint4(0, 0, 0, 0);
                    if (real) {
                        q8_hmma_i8x4_to_h2x2(static_cast<unsigned>(words[0]), h4.x, h4.y);
                        q8_hmma_i8x4_to_h2x2(static_cast<unsigned>(words[1]), h4.z, h4.w);
                    }
                    *reinterpret_cast<uint4*>(xh + t * kXHStride + (part < 2 ? 0 : K) + 32 * gi + 16 * (part & 1)) = h4;
                }
                if (part == 0) { xd[g] = real ? d : 0.0F; }
            }
        }
    }

    const int quad  = (lane >> 2) & 3;
    const int qrow  = quad & 1;
    const int qhalf = quad >> 1;
    const int pos   = (lane & 3) + ((lane >> 4) & 1) * 4;
    const int r0     = ((lane >> 1) & 1) << 1;
    const int t0     = (((lane >> 4) & 1) << 2) | (lane & 1);
    const auto owner = [&](int r) { return (r & 3) | ((r & 4) << 2) | (quad << 2); };
    const int src0 = owner(r0), src1 = owner(r0 + 1), src4 = owner(r0 + 4), src5 = owner(r0 + 5);
    const int my_r = qrow * 8 + pos;
    const int cb0  = warp + 16 * qhalf;

    __syncthreads(); // xh/xd visible before the tile loop

    for (; tile < tiles; tile += static_cast<int>(gridDim.x)) {
        float acc[kTG][8];
#pragma unroll
        for (int a = 0; a < kTG; ++a)
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[a][i] = 0.0F;

#pragma unroll 1
        for (int u = 0; u < kChunks; ++u) {
            if (u > 0 || !kSeparateRed) { __syncthreads(); }
#pragma unroll
            for (int k = 0; k < C::kPerThread; ++k) {
                const int idx = static_cast<int>(threadIdx.x) + k * kQ8HmmaThreads;
                if (idx < C::kUnits) {
                    const int r = idx / kUnitsRow, c = idx - r * kUnitsRow;
                    auto* dst   = reinterpret_cast<std::uint32_t*>(wch + r * C::kStride + c * 16);
                    dst[0]      = pre[k].x;
                    dst[1]      = pre[k].y;
                    dst[2]      = pre[k].z;
                    dst[3]      = pre[k].w;
                }
            }
            __syncthreads();
            if (u + 1 < kChunks) {
                NINFER_IQ4_HMMA_LOAD_CHUNK(tile, u + 1)
            } else {
                NINFER_IQ4_HMMA_LOAD_CHUNK(tile + static_cast<int>(gridDim.x), 0)
            }

#pragma unroll
            for (int sub = 0; sub < kCB / 32; ++sub) {
            const int cb = cb0 + 32 * sub; // sub-block of the chunk
            const int s  = u * kCB + cb;  // sub-block of the row
            const bool ok = G::kSubs % kCB == 0 || s < G::kSubs; // the last chunk of K/32 not a multiple of kCB is partial
            // Sub-block cb of tile row my_r: super-block sb, sub-block ib of it.
            const int sbk = cb >> 3, ib = cb & 7;
            // Activation fragments first: independent of the weights, so their latency (global in GX
            // mode) overlaps the weight decode.
            uint4 ahh0[2][kTG], ahh1[2][kTG];
            float xaa[kTG], xbb[kTG];
#pragma unroll
            for (int half = 0; half < 2; ++half)
#pragma unroll
                for (int a = 0; a < kTG; ++a) {
                    if constexpr (X8) {
                        // int8 codes: one 16-byte load = this half's 16 values; converted per use below.
                        const auto* ap = reinterpret_cast<const uint4*>(xhp + static_cast<std::size_t>((a * 8 + pos)) * kXStride + 32 * s + 16 * half);
                        ahh0[half][a]  = ok ? ap[0] : make_uint4(0, 0, 0, 0);
                        ahh1[half][a]  = make_uint4(0, 0, 0, 0);
                    } else {
                        const auto* ap = reinterpret_cast<const uint4*>(xhp + static_cast<std::size_t>((a * 8 + pos)) * kXStride + half * K + 32 * s);
                        ahh0[half][a]  = ok ? ap[0] : make_uint4(0, 0, 0, 0);
                        ahh1[half][a]  = ok ? ap[1] : make_uint4(0, 0, 0, 0);
                    }
                }
#pragma unroll
            for (int a = 0; a < kTG; ++a) {
                xaa[a] = ok ? xdp[(a * 8 + t0) * G::kSubs + s] : 0.0F;
                xbb[a] = ok ? xdp[(a * 8 + t0 + 2) * G::kSubs + s] : 0.0F;
            }
            const auto* hp = reinterpret_cast<const std::uint32_t*>(wch + my_r * C::kStride + sbk * 136);
            const std::uint32_t h0 = hp[0], h1 = hp[1];
            const int ls     = static_cast<int>(((h1 >> (8 * (ib >> 1) + 4 * (ib & 1))) & 0x0FU) |
                                            ((((h0 >> 16) >> (2 * ib)) & 3U) << 4));
            const float wsc  = __half2float(__ushort_as_half(static_cast<unsigned short>(h0 & 0xFFFFU))) *
                              static_cast<float>(ls - 32);
            const auto* qp   = reinterpret_cast<const std::uint32_t*>(wch + my_r * C::kStride + sbk * 136 + 8 + 16 * ib);
            int codes[8];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int2 v = iq4_lookup(static_cast<int>(qp[j]), tables.kv);
                codes[j]     = v.x;
                codes[4 + j] = v.y;
            }

            float d[kTG][8];
#pragma unroll
            for (int a = 0; a < kTG; ++a)
#pragma unroll
                for (int i = 0; i < 8; ++i) d[a][i] = 0.0F;
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                uint4 ah0[kTG], ah1[kTG];
#pragma unroll
                for (int a = 0; a < kTG; ++a) { ah0[a] = ahh0[half][a]; ah1[a] = ahh1[half][a]; }
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    unsigned b0, b1;
                    q8_hmma_i8x4_to_h2x2(static_cast<unsigned>(codes[half * 4 + q]), b0, b1);
#pragma unroll
                    for (int a = 0; a < kTG; ++a) {
                        unsigned a0, a1;
                        if constexpr (X8) {
                            const unsigned word = q == 0 ? ah0[a].x : q == 1 ? ah0[a].y : q == 2 ? ah0[a].z : ah0[a].w;
                            q8_hmma_i8x4_to_h2x2(word, a0, a1);
                        } else {
                            a0 = q == 0 ? ah0[a].x : q == 1 ? ah0[a].z : q == 2 ? ah1[a].x : ah1[a].z;
                            a1 = q == 0 ? ah0[a].y : q == 1 ? ah0[a].w : q == 2 ? ah1[a].y : ah1[a].w;
                        }
                        q8_hmma_m8n8k4(d[a], a0, a1, b0, b1);
                    }
                }
            }
            const float w0 = __shfl_sync(0xFFFFFFFFU, wsc, src0), w1s = __shfl_sync(0xFFFFFFFFU, wsc, src1);
            const float w4 = __shfl_sync(0xFFFFFFFFU, wsc, src4), w5 = __shfl_sync(0xFFFFFFFFU, wsc, src5);
            float f[kTG][8];
#pragma unroll
            for (int a = 0; a < kTG; ++a) {
                const float xa = xaa[a];
                const float xb = xbb[a];
                f[a][0] = w0 * xa;
                f[a][1] = w1s * xa;
                f[a][2] = w0 * xb;
                f[a][3] = w1s * xb;
                f[a][4] = w4 * xa;
                f[a][5] = w5 * xa;
                f[a][6] = w4 * xb;
                f[a][7] = w5 * xb;
            }
            if constexpr (G::kLanes == 16) {
#pragma unroll
                for (int a = 0; a < kTG; ++a)
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const float d2 = __shfl_down_sync(0xFFFFFFFFU, d[a][i], 8);
                        const float f2 = __shfl_down_sync(0xFFFFFFFFU, f[a][i], 8);
                        acc[a][i]      = fmaf(d2, f2, fmaf(d[a][i], f[a][i], acc[a][i]));
                    }
            } else {
#pragma unroll
                for (int a = 0; a < kTG; ++a)
#pragma unroll
                    for (int i = 0; i < 8; ++i) acc[a][i] = fmaf(d[a][i], f[a][i], acc[a][i]);
            }
            }
        }
        if constexpr (G::kLanes == 32) {
#pragma unroll
            for (int a = 0; a < kTG; ++a)
#pragma unroll
                for (int i = 0; i < 8; ++i) acc[a][i] = acc[a][i] + __shfl_down_sync(0xFFFFFFFFU, acc[a][i], 8);
        }
        if constexpr (!kSeparateRed) { __syncthreads(); }
        if (qhalf == 0) {
#pragma unroll
            for (int a = 0; a < kTG; ++a)
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int row = qrow * 8 + ((i & 1) | r0 | (i & 4));
                    const int col = a * 8 + ((i & 2) | t0);
                    red[(warp * TP + col) * kQ8HmmaRedStride + row] = acc[a][i];
                }
        }
        __syncthreads();
        const int row0 = tile * kQ8HmmaTileRows;
        for (int idx = static_cast<int>(threadIdx.x); idx < kQ8HmmaTileRows * TP; idx += kQ8HmmaThreads) {
            const int col = idx / kQ8HmmaTileRows;
            const int row = idx - col * kQ8HmmaTileRows;
            if (col >= t_real || row0 + row >= n1) { continue; }
            float v[16];
#pragma unroll
            for (int c = 0; c < 16; ++c) v[c] = red[(c * TP + col) * kQ8HmmaRedStride + row];
#pragma unroll
            for (int h = 8; h >= 1; h >>= 1)
#pragma unroll
                for (int c = 0; c < h; ++c) v[c] = v[c] + v[c + h];
            const std::size_t o = static_cast<std::size_t>(col) * n1 + row0 + row;
            float y             = v[0];
            if constexpr (std::is_same_v<OutType, float>) {
                out1[o] = y;
            } else {
                if constexpr (Residual) y += __bfloat162float(out1[o]);
                out1[o] = __float2bfloat16_rn(y);
            }
        }
    }
#undef NINFER_IQ4_HMMA_LOAD_CHUNK
}

} // namespace ninfer::ops::ggml

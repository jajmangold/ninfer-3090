#pragma once

// Fork-only (agents/nanbeige NB-032): Volta tensor-core flash attention for the tiled (prefill) path.
//
// The Ampere-shaped tiled kernel (tiled_mma.cuh) runs on sm_70 through a scalar FP32 emulation of
// mma.m16n8k16 (ops/common/volta_compat.cuh: all-lane shuffles + FMAs, no tensor cores). This kernel
// computes the same attention with nvcuda::wmma 16x16x16 FP16 tiles (FP32 accumulation): Q, K and V
// are converted from BF16 (or dequantized from Int8Group64) to FP16 while staging, probabilities
// are FP16. Numerics differ slightly from the BF16-operand kernel (finer mantissa, narrower exponent
// range: BF16 values are clamped to +-65504); same online-softmax recurrence and causal alignment.

#include "ops/softmax_attention/dense/causal_cache/bf16/tiled_mma.cuh"

#include <mma.h>

namespace ninfer::ops::detail {

template <class Geometry, class Schedule>
struct Bf16KvWmmaLayout {
    static constexpr int D     = Geometry::kHeadDim;
    static constexpr int Br    = Schedule::kQueryRows;
    static constexpr int Bc    = Schedule::kKeyRows;
    static constexpr int W     = Schedule::kWarps;
    static constexpr int LD    = D + 8;  // halves; 16-byte multiple, bank-skewed
    static constexpr int SLD   = Bc + 4; // floats
    static constexpr int PLD   = Bc + 8; // halves
    static constexpr int kQ    = Br * LD * 2;
    static constexpr int kK    = Bc * LD * 2;
    static constexpr int kS    = W * 16 * SLD * 4;
    static constexpr int kP    = W * 16 * PLD * 2;
    static constexpr int kAl   = W * 16 * 4;
    static constexpr int kBytes = kQ + 2 * kK + kS + kP + kAl;
};

// True when the WMMA kernel handles this geometry/schedule (8 warps x 16 rows is the limit of the 96 KB budget).
template <class Geometry, class Schedule>
inline constexpr bool bf16_kv_wmma_supported =
    Geometry::kHeadDim == 128 && Schedule::kQueryRows == 64 && Schedule::kKeyRows == 64 &&
    Bf16KvWmmaLayout<Geometry, Schedule>::kBytes <= kMaxDynamicSharedBytes;

__device__ __forceinline__ uint4 bf16x8_to_half8_clamped(uint4 v) {
    const unsigned w[4] = {v.x, v.y, v.z, v.w};
    unsigned o[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float lo = __uint_as_float(w[i] << 16);
        float hi = __uint_as_float(w[i] & 0xffff0000u);
        lo       = fminf(fmaxf(lo, -65504.0f), 65504.0f);
        hi       = fminf(fmaxf(hi, -65504.0f), 65504.0f);
        const __half2 h = __floats2half2_rn(lo, hi);
        o[i]            = *reinterpret_cast<const unsigned*>(&h);
    }
    return make_uint4(o[0], o[1], o[2], o[3]);
}

template <typename Geometry, class Schedule, int Quantized, typename Metadata>
__launch_bounds__(Schedule::kThreads, 1) __global__
    void bf16_kv_tiled_wmma_kernel(const __nv_bfloat16* __restrict__ q,
                                   const __nv_bfloat16* __restrict__ cache_k,
                                   const __nv_bfloat16* __restrict__ cache_v,
                                   const std::int8_t* __restrict__ cache_k_i8,
                                   const std::int8_t* __restrict__ cache_v_i8,
                                   const __half* __restrict__ cache_k_scales,
                                   const __half* __restrict__ cache_v_scales, Metadata metadata,
                                   const std::int32_t* __restrict__ positions, float scale,
                                   __nv_bfloat16* __restrict__ out, std::int32_t width) {
    using namespace nvcuda;
    using L = Bf16KvWmmaLayout<Geometry, Schedule>;
    constexpr int D       = L::D;
    constexpr int Br      = L::Br;
    constexpr int Bc      = L::Bc;
    constexpr int LD      = L::LD;
    constexpr int SLD     = L::SLD;
    constexpr int PLD     = L::PLD;
    constexpr int Threads = Schedule::kThreads;
    constexpr int VecRow  = D / 8;
    constexpr unsigned FullMask = 0xffffffffu;
    static_assert(Br == Schedule::kWarps * 16 && Bc % 16 == 0 && D % 16 == 0);

    extern __shared__ __align__(128) unsigned char wmma_smem[];
    __half* q_s  = reinterpret_cast<__half*>(wmma_smem);
    __half* k_s  = q_s + Br * LD;
    __half* v_s  = k_s + Bc * LD;
    float* s_all = reinterpret_cast<float*>(v_s + Bc * LD);
    __half* p_all = reinterpret_cast<__half*>(s_all + Schedule::kWarps * 16 * SLD);
    float* al_all = reinterpret_cast<float*>(p_all + Schedule::kWarps * 16 * PLD);

    const int q_block = static_cast<int>(blockIdx.x);
    const int q_head  = static_cast<int>(blockIdx.y);
    const int tid     = static_cast<int>(threadIdx.x);
    const int warp    = tid >> 5;
    const int lane    = tid & 31;
    const int q0      = q_block * Br;
    const int kv_head = q_head / Geometry::GroupSize;
    const int tokens  = metadata.valid_tokens(width);

    if (q_head >= Geometry::QHeads || q0 >= width) { return; }
    if (q0 >= tokens) {
        causal_zero_rows<Geometry>(out, q_head, q0, min(q0 + Br, width), tid, Threads);
        return;
    }
    const int base_pos              = positions[0];
    const std::int32_t* block_table = metadata.block_table();

    float* s_w  = s_all + warp * 16 * SLD;
    __half* p_w = p_all + warp * 16 * PLD;
    float* al_w = al_all + warp * 16;

    // Q tile -> FP16 (rows past the valid tokens are zero).
    {
        constexpr int QRowStride     = D * Geometry::QHeads;
        const __nv_bfloat16* q_block_ptr = q + causal_q_index<Geometry>(q_head, 0, q0);
        for (int chunk = tid; chunk < Br * VecRow; chunk += Threads) {
            const int row = chunk / VecRow;
            const int d   = (chunk % VecRow) * 8;
            uint4 v       = make_uint4(0, 0, 0, 0);
            if (q0 + row < tokens) {
                v = bf16x8_to_half8_clamped(*reinterpret_cast<const uint4*>(&q_block_ptr[row * QRowStride + d]));
            }
            *reinterpret_cast<uint4*>(&q_s[row * LD + d]) = v;
        }
    }

    // Accumulator element -> tile row map of this architecture's 16x16 float fragment, read back from
    // a fragment loaded from a table whose entry is its row.
    int row_of[8];
    {
        for (int i = lane; i < 256; i += 32) { s_w[(i >> 4) * SLD + (i & 15)] = static_cast<float>(i >> 4); }
        __syncwarp();
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> cal;
        wmma::load_matrix_sync(cal, s_w, SLD, wmma::mem_row_major);
#pragma unroll
        for (int e = 0; e < 8; ++e) { row_of[e] = static_cast<int>(cal.x[e]); }
        __syncwarp();
    }

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc_o[D / 16];
#pragma unroll
    for (int i = 0; i < D / 16; ++i) { wmma::fill_fragment(acc_o[i], 0.0f); }

    Bf16KvSoftmaxRow state; // one query row per lane pair; both lanes keep the same maximum
    const int srow  = lane >> 1;
    const int shalf = lane & 1;
    const int qrow  = q0 + warp * 16 + srow;
    const bool qvalid = qrow < tokens;
    const int qabs    = base_pos + qrow;

    const int tile_rows     = min(Br, tokens - q0);
    const int max_query_abs = base_pos + q0 + tile_rows - 1;
    const int n_block_max   = (max_query_abs / Bc) + 1;
    const float scale_l2    = scale * kLog2E;

    for (int kb = 0; kb < n_block_max; ++kb) {
        const int k0            = kb * Bc;
        const int physical_page = block_table[k0 >> kPagedKVPageShift];

        __syncthreads(); // q_s published (first tile) / previous tile's K, V reads finished
        // Stage K and V as FP16.
        if constexpr (!Quantized) {
            const __nv_bfloat16* kblk = cache_k + paged_kv_element_offset<D, Geometry::KVHeads>(
                                                      physical_page, kv_head, k0 & kPagedKVPageMask, 0);
            const __nv_bfloat16* vblk = cache_v + paged_kv_element_offset<D, Geometry::KVHeads>(
                                                      physical_page, kv_head, k0 & kPagedKVPageMask, 0);
            for (int chunk = tid; chunk < Bc * VecRow; chunk += Threads) {
                const int key_l = chunk / VecRow;
                const int d     = (chunk % VecRow) * 8;
                uint4 kv        = make_uint4(0, 0, 0, 0), vv = make_uint4(0, 0, 0, 0);
                if (k0 + key_l <= max_query_abs) {
                    kv = bf16x8_to_half8_clamped(*reinterpret_cast<const uint4*>(&kblk[key_l * D + d]));
                    vv = bf16x8_to_half8_clamped(*reinterpret_cast<const uint4*>(&vblk[key_l * D + d]));
                }
                *reinterpret_cast<uint4*>(&k_s[key_l * LD + d]) = kv;
                *reinterpret_cast<uint4*>(&v_s[key_l * LD + d]) = vv;
            }
        } else {
            constexpr int KB = kv_key_bits(Quantized), VB = kv_value_bits(Quantized);
            constexpr int KRow = KB == 4 ? D / 2 : D, VRow = VB == 4 ? D / 2 : D;
            constexpr int KGroup = KB == 4 ? 32 : 64, VGroup = VB == 4 ? 32 : 64;
            const std::int8_t* kblk = cache_k_i8 + paged_kv_element_offset<KRow, Geometry::KVHeads>(
                                                       physical_page, kv_head, k0 & kPagedKVPageMask, 0);
            const std::int8_t* vblk = cache_v_i8 + paged_kv_element_offset<VRow, Geometry::KVHeads>(
                                                       physical_page, kv_head, k0 & kPagedKVPageMask, 0);
            // 16 codes at dim d of one key row as 16 int8 codes (4 words, byte i = code i)
            const auto fetch16 = []<int Bits>(const std::int8_t* row, int d, unsigned* w, std::integral_constant<int, Bits>) {
                if constexpr (Bits == 4) {
                    const uint2 p = *reinterpret_cast<const uint2*>(row + d / 2);
                    const unsigned in[2] = {p.x, p.y};
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
#pragma unroll
                        for (int q = 0; q < 2; ++q) {
                            unsigned r = 0;
#pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                const unsigned nib = (in[h] >> (4 * (4 * q + j))) & 0xFu;
                                r |= (static_cast<unsigned>(static_cast<int>(nib ^ 8u) - 8) & 0xFFu) << (8 * j);
                            }
                            w[2 * h + q] = r;
                        }
                    }
                } else {
                    const int4 p = *reinterpret_cast<const int4*>(row + d);
                    w[0] = p.x; w[1] = p.y; w[2] = p.z; w[3] = p.w;
                }
            };
            constexpr int VecI8 = D / 16;
            for (int chunk = tid; chunk < Bc * VecI8; chunk += Threads) {
                const int key_l = chunk / VecI8;
                const int d     = (chunk % VecI8) * 16;
                uint4 k0v = make_uint4(0, 0, 0, 0), k1v = k0v, v0v = k0v, v1v = k0v;
                if (k0 + key_l <= max_query_abs) {
                    const int slot = (k0 + key_l) & kPagedKVPageMask;
                    const float ks = __half2float(cache_k_scales[paged_kv_element_offset<D / KGroup, Geometry::KVHeads>(physical_page, kv_head, slot, d / KGroup)]);
                    const float vs = __half2float(cache_v_scales[paged_kv_element_offset<D / VGroup, Geometry::KVHeads>(physical_page, kv_head, slot, d / VGroup)]);
                    unsigned kw[4], vw[4];
                    fetch16(kblk + key_l * KRow, d, kw, std::integral_constant<int, KB>{});
                    fetch16(vblk + key_l * VRow, d, vw, std::integral_constant<int, VB>{});
                    unsigned ko[8], vo[8];
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const int i0 = 2 * j, i1 = 2 * j + 1;
                        const auto kb0 = static_cast<std::int8_t>(kw[i0 >> 2] >> ((i0 & 3) * 8));
                        const auto kb1 = static_cast<std::int8_t>(kw[i1 >> 2] >> ((i1 & 3) * 8));
                        const auto vb0 = static_cast<std::int8_t>(vw[i0 >> 2] >> ((i0 & 3) * 8));
                        const auto vb1 = static_cast<std::int8_t>(vw[i1 >> 2] >> ((i1 & 3) * 8));
                        const __half2 kh = __floats2half2_rn(static_cast<float>(kb0) * ks, static_cast<float>(kb1) * ks);
                        const __half2 vh = __floats2half2_rn(static_cast<float>(vb0) * vs, static_cast<float>(vb1) * vs);
                        ko[j] = *reinterpret_cast<const unsigned*>(&kh);
                        vo[j] = *reinterpret_cast<const unsigned*>(&vh);
                    }
                    k0v = make_uint4(ko[0], ko[1], ko[2], ko[3]);
                    k1v = make_uint4(ko[4], ko[5], ko[6], ko[7]);
                    v0v = make_uint4(vo[0], vo[1], vo[2], vo[3]);
                    v1v = make_uint4(vo[4], vo[5], vo[6], vo[7]);
                }
                *reinterpret_cast<uint4*>(&k_s[key_l * LD + d])     = k0v;
                *reinterpret_cast<uint4*>(&k_s[key_l * LD + d + 8]) = k1v;
                *reinterpret_cast<uint4*>(&v_s[key_l * LD + d])     = v0v;
                *reinterpret_cast<uint4*>(&v_s[key_l * LD + d + 8]) = v1v;
            }
        }
        __syncthreads();

        // S = Q K^T for this warp's 16 query rows.
#pragma unroll
        for (int nt = 0; nt < Bc / 16; ++nt) {
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> sacc;
            wmma::fill_fragment(sacc, 0.0f);
#pragma unroll
            for (int kk = 0; kk < D / 16; ++kk) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b;
                wmma::load_matrix_sync(a, q_s + (warp * 16) * LD + kk * 16, LD);
                wmma::load_matrix_sync(b, k_s + (nt * 16) * LD + kk * 16, LD);
                wmma::mma_sync(sacc, a, b, sacc);
            }
            wmma::store_matrix_sync(s_w + nt * 16, sacc, SLD, wmma::mem_row_major);
        }
        __syncwarp();

        // Online softmax: lane pair (2r, 2r+1) owns row r, 32 key columns each.
        float sc[Bc / 2];
        float mx = -CUDART_INF_F;
#pragma unroll
        for (int j = 0; j < Bc / 2; ++j) {
            const int col = shalf * (Bc / 2) + j;
            float s       = s_w[srow * SLD + col];
            s             = (qvalid && (k0 + col) <= qabs) ? s : -CUDART_INF_F;
            sc[j]         = s;
            mx            = fmaxf(mx, s);
        }
        mx = fmaxf(mx, __shfl_xor_sync(FullMask, mx, 1));
        const float alpha = state.update<true>(mx, scale_l2);
        float ls          = 0.0f;
#pragma unroll
        for (int j = 0; j < Bc / 2; ++j) {
            const int col = shalf * (Bc / 2) + j;
            const float p = (sc[j] > -CUDART_INF_F) ? exp2_approx(__fmaf_rn(sc[j], scale_l2, -state.scaled_maximum)) : 0.0f;
            ls += p;
            p_w[srow * PLD + col] = __float2half_rn(p);
        }
        state.accumulate(alpha, ls);
        if (shalf == 0) { al_w[srow] = alpha; }
        __syncwarp();

        // O = O * alpha + P V.
        float a_e[8];
#pragma unroll
        for (int e = 0; e < 8; ++e) { a_e[e] = al_w[row_of[e]]; }
#pragma unroll
        for (int dt = 0; dt < D / 16; ++dt) {
#pragma unroll
            for (int e = 0; e < 8; ++e) { acc_o[dt].x[e] *= a_e[e]; }
#pragma unroll
            for (int kk = 0; kk < Bc / 16; ++kk) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> pa;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> vb;
                wmma::load_matrix_sync(pa, p_w + kk * 16, PLD);
                wmma::load_matrix_sync(vb, v_s + (kk * 16) * LD + dt * 16, LD);
                wmma::mma_sync(acc_o[dt], pa, vb, acc_o[dt]);
            }
        }
    }

    // Normalize and store.
    float total = state.sum + __shfl_xor_sync(FullMask, state.sum, 1);
    const float inv = total > 0.0f ? __frcp_rn(total) : 0.0f;
#pragma unroll
    for (int dt = 0; dt < D / 16; ++dt) {
        wmma::store_matrix_sync(s_w, acc_o[dt], SLD, wmma::mem_row_major);
        __syncwarp();
        if (qrow < tokens) {
#pragma unroll
            for (int jj = 0; jj < 4; ++jj) {
                const int c = shalf * 8 + 2 * jj;
                const float a = s_w[srow * SLD + c] * inv;
                const float b = s_w[srow * SLD + c + 1] * inv;
                *reinterpret_cast<unsigned*>(out + causal_q_index<Geometry>(q_head, dt * 16 + c, qrow)) = pack_bf16x2(a, b);
            }
        }
        __syncwarp();
    }
    causal_zero_rows<Geometry>(out, q_head, tokens, min(q0 + Br, width), tid, Threads);
}

} // namespace ninfer::ops::detail

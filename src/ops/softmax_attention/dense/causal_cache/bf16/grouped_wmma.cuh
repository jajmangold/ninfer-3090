#pragma once

// Fork-only (agents/nanbeige NB-055): Volta tensor-core split-K attention for the grouped (decode / verify) path.
//
// bf16_kv_grouped_mma_kernel runs its matrix multiplies through the scalar emulation of mma.m16n8k16 on sm_70
// (about 190 FFMA/SHFL instructions per MMA; V100 has no bf16 tensor cores), which makes one 32-key tile cost
// ~30k cycles per CTA. This kernel keeps the grouped kernel's contract (same grid, same split partition, same
// partial acc / max / sum outputs consumed by bf16_kv_merge_kernel) but computes Q K^T and P V with
// nvcuda::wmma 16x16x16 FP16 tiles (FP32 accumulation), the way the tiled prefill kernel does. Operands are
// converted from BF16 (or dequantised from the int8 / int4 planes) to FP16 while staging; BF16 values are
// clamped to +-65504. Same online-softmax recurrence, same causal alignment, one 16-row warp per query block.
// Supports one batch row, no fused cache append (the Nanbeige append is a separate kernel).

#include "ops/softmax_attention/dense/causal_cache/bf16/tiled_wmma.cuh"
#include "ops/softmax_attention/dense/causal_cache/bf16/epilogue.cuh"
#include "ops/softmax_attention/dense/causal_cache/bf16/split_policy.h"
#include "ops/softmax_attention/dense/causal_cache/bf16/softmax.cuh"

#include <mma.h>

namespace ninfer::ops::detail {

template <class G, class S>
struct Bf16KvGroupedWmmaLayout {
    static constexpr int D   = G::kHeadDim;
    static constexpr int M   = S::kQueryRows;
    static constexpr int KT  = S::kKeyRows;
    static constexpr int W   = S::kWarpsQ; // compute warps (16 query rows each)
    static constexpr int LD  = D + 8;
    static constexpr int SLD = KT + 4;
    static constexpr int PLD = KT + 8;
    static constexpr int kQ  = M * LD * 2;
    static constexpr int kK  = KT * LD * 2;
    static constexpr int kS  = W * 16 * SLD * 4;
    static constexpr int kP  = W * 16 * PLD * 2;
    static constexpr int kAl = W * 16 * 4;
    static constexpr int kBytes = kQ + 2 * kK + kS + kP + kAl;
};

template <class G, class S>
inline constexpr bool bf16_kv_grouped_wmma_supported =
    G::kHeadDim == 128 && S::kKeyRows % 16 == 0 && Bf16KvGroupedWmmaLayout<G, S>::kBytes <= kMaxDynamicSharedBytes;

template <class G, class S, bool Masked, int Quantized>
__launch_bounds__(S::kLaunchBoundThreads, 2) __global__
    void bf16_kv_grouped_wmma_kernel(const __nv_bfloat16* __restrict__ q, const int* __restrict__ positions,
                                     const __nv_bfloat16* __restrict__ cache_k,
                                     const __nv_bfloat16* __restrict__ cache_v,
                                     const std::int8_t* __restrict__ cache_k_i8,
                                     const std::int8_t* __restrict__ cache_v_i8,
                                     const __half* __restrict__ cache_k_scales,
                                     const __half* __restrict__ cache_v_scales, const int* __restrict__ tables,
                                     const int* __restrict__ validity, const int* __restrict__ table_rows,
                                     int table_stride, int runtime_width, float scale, Bf16KvPartition partition,
                                     CausalPartialView partial) {
    using namespace nvcuda;
    using L = Bf16KvGroupedWmmaLayout<G, S>;
    constexpr int D       = L::D;
    constexpr int M       = L::M;
    constexpr int KT      = L::KT;
    constexpr int LD      = L::LD;
    constexpr int SLD     = L::SLD;
    constexpr int PLD     = L::PLD;
    constexpr int Threads = S::kThreads;
    constexpr int VecRow  = D / 8;
    constexpr unsigned FullMask = 0xffffffffu;
    constexpr int GS = G::GroupSize;

    extern __shared__ __align__(128) unsigned char wmma_smem[];
    __half* q_s   = reinterpret_cast<__half*>(wmma_smem);
    __half* k_s   = q_s + M * LD;
    __half* v_s   = k_s + KT * LD;
    float* s_all  = reinterpret_cast<float*>(v_s + KT * LD);
    __half* p_all = reinterpret_cast<__half*>(s_all + L::W * 16 * SLD);
    float* al_all = reinterpret_cast<float*>(p_all + L::W * 16 * PLD);

    const int width = S::kFixedWidth ? S::kFixedWidth : runtime_width;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int head      = S::kFixedWidth ? blockIdx.x : blockIdx.x % G::KVHeads;
    const int tile      = S::kFixedWidth ? 0 : blockIdx.x / G::KVHeads;
    const int split     = blockIdx.y;
    const int row_begin = tile * M, packed_rows = width * GS;
    const int live      = Masked ? min(max(validity[0], 0), width) : width;
    const auto neutral  = [&]() {
        for (int i = tid; i < M * (D / 2); i += Threads) {
            const int row = row_begin + i / (D / 2), d = i % (D / 2) * 2;
            if (row < packed_rows) {
                const int token = row / GS;
                const int h     = head * GS + row % GS;
                bf16_kv_store_pair<G, true>(partial, nullptr, h, token, d, width, split, 0.0f, 0.0f, -CUDART_INF_F, 0.0f);
            }
        }
    };
    // one batch row: the partial views are already positioned at batch 0
    if (row_begin >= live * GS) return;
    const int window = positions[live - 1] + 1;
    const auto work  = partition.live(window);
    if (split >= work.splits) return;
    const int start     = split * work.keys_per_split;
    const int stop      = min(window, start + work.keys_per_split);
    const int table_row = table_rows ? table_rows[0] : 0;
    const int* table    = tables + static_cast<std::int64_t>(table_row) * table_stride;
    const int last_token = min(live, div_up(row_begin + M, GS)) - 1;
    const int end        = min(stop, positions[last_token] + 1);
    if (start >= end) {
        neutral();
        return;
    }
    const int kv_head = head;

    // Q tile -> FP16; row r = packed (token, head-in-group) pair, rows past the live tokens are zero.
    for (int chunk = tid; chunk < M * VecRow; chunk += Threads) {
        const int row = chunk / VecRow;
        const int d   = (chunk % VecRow) * 8;
        const int packed = row_begin + row;
        const int token  = packed / GS;
        uint4 v          = make_uint4(0, 0, 0, 0);
        if (packed < packed_rows && token < live) {
            const int h = head * GS + packed % GS;
            v = bf16x8_to_half8_clamped(*reinterpret_cast<const uint4*>(q + causal_q_index<G>(h, d, token)));
        }
        *reinterpret_cast<uint4*>(&q_s[row * LD + d]) = v;
    }

    const bool compute = warp < L::W;
    float* s_w  = s_all + (compute ? warp : 0) * 16 * SLD;
    __half* p_w = p_all + (compute ? warp : 0) * 16 * PLD;
    float* al_w = al_all + (compute ? warp : 0) * 16;

    int row_of[8];
    if (compute) {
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

    Bf16KvSoftmaxRow state;
    const int srow  = lane >> 1;
    const int shalf = lane & 1;
    const int my_row    = warp * 16 + srow;
    const int my_packed = row_begin + my_row;
    const int my_token  = my_packed / GS;
    const bool qvalid   = compute && my_packed < packed_rows && my_token < live;
    const int qabs      = qvalid ? positions[my_token] : -1;
    const float scale_l2 = scale * kLog2E;

    for (int k0 = start; k0 < end; k0 += KT) {
        __syncthreads(); // q_s published / previous tile's K, V reads finished
        const int page = table[k0 >> kPagedKVPageShift];
        if constexpr (!Quantized) {
            const __nv_bfloat16* kblk = cache_k + paged_kv_element_offset<D, G::KVHeads>(page, kv_head, k0 & kPagedKVPageMask, 0);
            const __nv_bfloat16* vblk = cache_v + paged_kv_element_offset<D, G::KVHeads>(page, kv_head, k0 & kPagedKVPageMask, 0);
            for (int chunk = tid; chunk < KT * VecRow; chunk += Threads) {
                const int key_l = chunk / VecRow;
                const int d     = (chunk % VecRow) * 8;
                uint4 kv = make_uint4(0, 0, 0, 0), vv = kv;
                if (k0 + key_l < end) {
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
            const std::int8_t* kblk = cache_k_i8 + paged_kv_element_offset<KRow, G::KVHeads>(page, kv_head, k0 & kPagedKVPageMask, 0);
            const std::int8_t* vblk = cache_v_i8 + paged_kv_element_offset<VRow, G::KVHeads>(page, kv_head, k0 & kPagedKVPageMask, 0);
            const auto fetch16 = []<int Bits>(const std::int8_t* row, int d, unsigned* w, std::integral_constant<int, Bits>) {
                if constexpr (Bits == 4) {
                    const uint2 p = *reinterpret_cast<const uint2*>(row + d / 2);
                    const unsigned in[2] = {p.x, p.y};
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
#pragma unroll
                        for (int qq = 0; qq < 2; ++qq) {
                            unsigned r = 0;
#pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                const unsigned nib = (in[h] >> (4 * (4 * qq + j))) & 0xFu;
                                r |= (static_cast<unsigned>(static_cast<int>(nib ^ 8u) - 8) & 0xFFu) << (8 * j);
                            }
                            w[2 * h + qq] = r;
                        }
                    }
                } else {
                    const int4 p = *reinterpret_cast<const int4*>(row + d);
                    w[0] = p.x; w[1] = p.y; w[2] = p.z; w[3] = p.w;
                }
            };
            constexpr int VecI8 = D / 16;
            for (int chunk = tid; chunk < KT * VecI8; chunk += Threads) {
                const int key_l = chunk / VecI8;
                const int d     = (chunk % VecI8) * 16;
                uint4 k0v = make_uint4(0, 0, 0, 0), k1v = k0v, v0v = k0v, v1v = k0v;
                if (k0 + key_l < end) {
                    const int slot = (k0 + key_l) & kPagedKVPageMask;
                    const float ks = __half2float(cache_k_scales[paged_kv_element_offset<D / KGroup, G::KVHeads>(page, kv_head, slot, d / KGroup)]);
                    const float vs = __half2float(cache_v_scales[paged_kv_element_offset<D / VGroup, G::KVHeads>(page, kv_head, slot, d / VGroup)]);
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

        if (compute) {
            // S = Q K^T for this warp's 16 query rows.
#pragma unroll
            for (int nt = 0; nt < KT / 16; ++nt) {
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

            // Online softmax: lane pair (2r, 2r+1) owns row r, KT / 2 key columns each.
            float sc[KT / 2];
            float mx = -CUDART_INF_F;
#pragma unroll
            for (int j = 0; j < KT / 2; ++j) {
                const int col = shalf * (KT / 2) + j;
                float s       = s_w[srow * SLD + col];
                s             = (qvalid && (k0 + col) < end && (k0 + col) <= qabs) ? s : -CUDART_INF_F;
                sc[j]         = s;
                mx            = fmaxf(mx, s);
            }
            mx = fmaxf(mx, __shfl_xor_sync(FullMask, mx, 1));
            const float alpha = state.update<true>(mx, scale_l2);
            float ls          = 0.0f;
#pragma unroll
            for (int j = 0; j < KT / 2; ++j) {
                const int col = shalf * (KT / 2) + j;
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
                for (int kk = 0; kk < KT / 16; ++kk) {
                    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> pa;
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> vb;
                    wmma::load_matrix_sync(pa, p_w + kk * 16, PLD);
                    wmma::load_matrix_sync(vb, v_s + (kk * 16) * LD + dt * 16, LD);
                    wmma::mma_sync(acc_o[dt], pa, vb, acc_o[dt]);
                }
            }
        }
    }

    if (!compute) { return; }
    const float total = state.sum + __shfl_xor_sync(FullMask, state.sum, 1);
    const float m     = state.maximum * scale_l2;
    const int h_row   = head * GS + my_packed % GS;
#pragma unroll
    for (int dt = 0; dt < D / 16; ++dt) {
        wmma::store_matrix_sync(s_w, acc_o[dt], SLD, wmma::mem_row_major);
        __syncwarp();
        if (my_packed < packed_rows && my_token < width) {
#pragma unroll
            for (int jj = 0; jj < 4; ++jj) {
                const int c = shalf * 8 + 2 * jj;
                bf16_kv_store_pair<G, true>(partial, nullptr, h_row, my_token, dt * 16 + c, width, split,
                                            s_w[srow * SLD + c], s_w[srow * SLD + c + 1], m, total);
            }
        }
        __syncwarp();
    }
}

} // namespace ninfer::ops::detail

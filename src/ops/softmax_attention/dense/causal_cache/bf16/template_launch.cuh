#pragma once

#include "ops/common/smem_limit.h"
#include "core/device.h"
#include "ops/softmax_attention/dense/causal_cache/bf16/grouped_mma.cuh"
#include "ops/softmax_attention/dense/causal_cache/bf16/tiled_mma.cuh"
#include "ops/softmax_attention/dense/causal_cache/bf16/tiled_wmma.cuh"
#include "ops/softmax_attention/dense/causal_cache/bf16/grouped_wmma.cuh"
#include <cstdlib>
#include <cstring>
#include "ops/softmax_attention/dense/causal_cache/bf16/merge.cuh"
#include <stdexcept>

namespace ninfer::ops::detail {

template <class Geometry, bool Writable>
void validate_bf16_kv_operands(const CausalAttentionOperands& p,
                               const Bf16KvCacheView<Writable>& cache) {
    const auto aligned = [](const void* pointer) {
        return pointer && reinterpret_cast<std::uintptr_t>(pointer) % 16 == 0;
    };
    if (p.head_dim != Geometry::kHeadDim || cache.head_dim != Geometry::kHeadDim ||
        p.query_heads != Geometry::QHeads || cache.kv_heads != Geometry::KVHeads || !aligned(p.q) ||
        !aligned(p.out) || !aligned(cache.keys) || !aligned(cache.values) || !p.positions ||
        !cache.tables || p.width <= 0 || p.batch < 1 || p.batch > 65535 ||
        cache.table_stride <= 0 || p.visible_capacity <= 0 ||
        static_cast<std::int64_t>(p.visible_capacity) >
            static_cast<std::int64_t>(cache.table_stride) * kPagedKVPageSize ||
        (cache.valid_columns && !cache.table_rows))
        throw std::invalid_argument("BF16 KV template operands do not match its geometry/layout");
}

template <int Bytes, auto Kernel>
int bf16_kv_dynamic_shared() {
    static_assert(Bytes <= kMaxDynamicSharedBytes);
    if constexpr (Bytes > 48 * 1024) {
        configure_cuda_device_once([] {
            return cudaFuncSetAttribute(Kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, Bytes);
        });
    }
    return Bytes;
}

// sm_70 builds: the Volta tensor-core grouped (decode / verify) kernel instead of the emulated-MMA one.
// NINFER_ATTN_GROUPED_WMMA=0 keeps the emulated kernel (for A/B runs). Read once.
inline bool bf16_kv_grouped_wmma_enabled() {
#if defined(NINFER_SM70)
    static const bool on = [] {
        const char* v = std::getenv("NINFER_ATTN_GROUPED_WMMA");
        return v == nullptr || std::strcmp(v, "0") != 0;
    }();
    return on;
#else
    return false;
#endif
}

template <class G, class S, bool MultiBatch, bool Masked, int Quantized, bool Writable, class Input>
void launch_bf16_kv_grouped_mma(const CausalAttentionOperands& p, Bf16KvCacheView<Writable> cache,
                                Input input, Bf16KvPartition partition, CausalPartialView partials,
                                cudaStream_t stream) {
    static_assert(Writable == Input::writes_cache);
    validate_bf16_kv_operands<G>(p, cache);
    if ((S::kFixedWidth && p.width != S::kFixedWidth) || partition.capacity < 1 ||
        partition.capacity > 256 || partition.normal_target < 1 || partition.long_target < 1 ||
        partition.key_rows != S::kKeyRows ||
        partition.live(p.visible_capacity).splits > partition.capacity || !partials.acc ||
        !partials.maximum || !partials.sum || MultiBatch != (p.batch > 1) ||
        Masked != (cache.valid_columns != nullptr))
        throw std::invalid_argument("BF16 grouped attention: invalid partition or metadata");
    if constexpr (Input::writes_cache) {
        if (!input.k || !input.v) throw std::invalid_argument("BF16 grouped append requires K/V");
    }
    if constexpr (!MultiBatch && !Input::writes_cache && bf16_kv_grouped_wmma_supported<G, S>) {
        if (bf16_kv_grouped_wmma_enabled()) {
            constexpr auto wkernel = bf16_kv_grouped_wmma_kernel<G, S, Masked, Quantized>;
            const int wbytes = bf16_kv_dynamic_shared<Bf16KvGroupedWmmaLayout<G, S>::kBytes, wkernel>();
            const dim3 wgrid(G::KVHeads * div_up(p.width * G::GroupSize, S::kQueryRows), partition.capacity, 1);
            wkernel<<<wgrid, S::kThreads, wbytes, stream>>>(
                p.q, p.positions, cache.keys, cache.values, cache.k_codes, cache.v_codes, cache.k_scales,
                cache.v_scales, cache.tables, cache.valid_columns, cache.table_rows, cache.table_stride, p.width,
                p.scale, partition, partials);
            CUDA_CHECK(cudaGetLastError());
            return;
        }
    }
    {
        constexpr auto kernel = bf16_kv_grouped_mma_kernel<G, S, MultiBatch, Masked, Quantized, Input>;
        constexpr int bytes   = sizeof(Bf16KvGroupedStorage<G, S>);
        int dynamic           = 0;
        if constexpr (bytes > 48 * 1024) dynamic = bf16_kv_dynamic_shared<bytes, kernel>();
        const dim3 grid(G::KVHeads * div_up(p.width * G::GroupSize, S::kQueryRows),
                        partition.capacity, p.batch);
        kernel<<<grid, S::kThreads, dynamic, stream>>>(
            p.q, input, p.positions, cache.keys, cache.values, cache.k_codes, cache.v_codes,
            cache.k_scales, cache.v_scales, cache.tables, cache.valid_columns, cache.table_rows,
            cache.table_stride, p.width, p.scale, partition, partials);
    }
    CUDA_CHECK(cudaGetLastError());
}

template <class G, class S, bool MultiBatch, bool Masked, bool Writable>
void launch_bf16_kv_merge(const CausalAttentionOperands& p, Bf16KvCacheView<Writable> cache,
                          Bf16KvPartition partition, CausalPartialView partials,
                          cudaStream_t stream) {
    if (partition.capacity > S::kThreads)
        throw std::invalid_argument("BF16 merge capacity exceeds the reduction block");
    const dim3 grid(G::QHeads, div_up(G::kHeadDim, S::kDChunk), p.width * p.batch);
    bf16_kv_merge_kernel<G, S, MultiBatch, Masked><<<grid, S::kThreads, 0, stream>>>(
        partials.acc, partials.maximum, partials.sum, p.positions, cache.valid_columns, p.width,
        p.batch, partition, p.out);
    CUDA_CHECK(cudaGetLastError());
}

// sm_70 builds: the Volta tensor-core (WMMA) tiled kernel instead of the emulated-MMA one.
// NINFER_ATTN_WMMA=0 keeps the emulated kernel (for A/B runs). Read once.
inline bool bf16_kv_wmma_enabled() {
#if defined(NINFER_SM70)
    static const bool on = [] {
        const char* v = std::getenv("NINFER_ATTN_WMMA");
        return v == nullptr || std::strcmp(v, "0") != 0;
    }();
    return on;
#else
    return false;
#endif
}

template <class Geometry, class Schedule, int Quantized>
void launch_bf16_kv_tiled_mma(const CausalAttentionOperands& p, Bf16KvReadView cache,
                              cudaStream_t stream) {
    validate_bf16_kv_operands<Geometry>(p, cache);
    if (p.batch != 1)
        throw std::invalid_argument("BF16 tiled attention requires a complete single-row query");
    const auto launch = [&]<class Metadata>(Metadata metadata) {
        if constexpr (bf16_kv_wmma_supported<Geometry, Schedule>) {
            if (bf16_kv_wmma_enabled()) {
                // 32-key tiles with two CTAs per SM (48 KB each) by default; NINFER_ATTN_WMMA_KT=64 keeps the
                // single-CTA 64-key schedule (for A/B runs).
                static const bool kt64 = [] {
                    const char* v = std::getenv("NINFER_ATTN_WMMA_KT");
                    return v != nullptr && std::strcmp(v, "64") == 0;
                }();
                const auto run = [&]<class WS>() {
                    constexpr auto wkernel = bf16_kv_tiled_wmma_kernel<Geometry, WS, Quantized, Metadata>;
                    const int wbytes = bf16_kv_dynamic_shared<Bf16KvWmmaLayout<Geometry, WS>::kBytes, wkernel>();
                    const dim3 wgrid(div_up(p.width, WS::kQueryRows), Geometry::QHeads / WS::kHeads);
                    wkernel<<<wgrid, WS::kThreads, wbytes, stream>>>(
                        p.q, cache.keys, cache.values, cache.k_codes, cache.v_codes, cache.k_scales, cache.v_scales,
                        metadata, p.positions, p.scale, p.out, p.width);
                    CUDA_CHECK(cudaGetLastError());
                };
                // NINFER_ATTN_WMMA_HEADS=2 runs two query heads of a KV group a CTA, sharing each staged K/V tile. Measured
                // no faster than one head (one CTA a SM leaves its staging unoverlapped), so one head is the default.
                static const bool one_head = [] {
                    const char* v = std::getenv("NINFER_ATTN_WMMA_HEADS");
                    return v == nullptr || std::strcmp(v, "2") != 0;
                }();
                if (kt64) run.template operator()<Schedule>();
                else if (one_head || Geometry::GroupSize % 2 != 0) run.template operator()<Bf16KvTiledMmaSchedule<Schedule::kQueryRows, 32, 2>>();
                else run.template operator()<Bf16KvTiledMmaSchedule<Schedule::kQueryRows, 32, 1, 2>>();
                return;
            }
        }
        constexpr auto kernel = bf16_kv_tiled_mma_kernel<Geometry, Schedule, Quantized, Metadata>;
        const int bytes =
            bf16_kv_dynamic_shared<bf16_kv_tiled_shared_bytes<Geometry, Schedule>, kernel>();
        const dim3 grid(div_up(p.width, Schedule::kQueryRows), Geometry::QHeads);
        kernel<<<grid, Schedule::kThreads, bytes, stream>>>(p.q, cache.keys, cache.values, cache.k_codes, cache.v_codes, cache.k_scales, cache.v_scales, metadata,
                                                            p.positions, p.scale, p.out, p.width);
        CUDA_CHECK(cudaGetLastError());
    };
    if (!cache.table_rows) {
        launch(PagedKVDirectMetadata{cache.tables});
    } else if (cache.valid_columns) {
        launch(PagedKVBatchMetadata<true>{cache.tables, cache.valid_columns, cache.table_rows,
                                          cache.table_stride});
    } else {
        launch(PagedKVBatchMetadata<false>{cache.tables, nullptr, cache.table_rows,
                                           cache.table_stride});
    }
}

} // namespace ninfer::ops::detail

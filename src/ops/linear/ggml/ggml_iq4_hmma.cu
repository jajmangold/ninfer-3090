// The sm_70 tensor-core route of the IQ4_XS linears at verify widths (ggml_iq4_hmma.cuh).
#include "ninfer/ops/linear.h"
#include "ops/linear/ggml/ggml_launch.h"
#include "ops/linear/ggml/ggml_shapes.h"

#if defined(NINFER_SM70)
#include "ops/linear/ggml/ggml_iq4_hmma.cuh"
#endif

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace ninfer::ops::detail {

namespace {

#if defined(NINFER_SM70)
// NINFER_GGML_IQ4_HMMA=0 keeps the dp4a routes (the same bits; for A/B runs). Read once.
bool iq4_hmma_enabled() {
    static const bool enabled = [] {
        const char* v = std::getenv("NINFER_GGML_IQ4_HMMA");
        return v == nullptr || std::strcmp(v, "0") != 0;
    }();
    return enabled;
}

std::int32_t sm_count() {
    static std::int32_t cache[64] = {};
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess || device < 0 || device >= 64) { return 80; }
    if (cache[device] == 0) {
        int sms = 0;
        cache[device] = cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device) == cudaSuccess && sms > 0 ? sms : 80;
    }
    return cache[device];
}

template <int K, int TP, bool Residual, bool X8>
void launch_instance(const std::uint8_t* w, const __nv_bfloat16* x, __nv_bfloat16* out, std::int32_t n, std::int32_t t,
                     cudaStream_t stream) {
    constexpr std::size_t shared = ggml::iq4_hmma_shared_bytes<K, TP, false, X8>();
    auto kernel                  = ggml::ggml_iq4_hmma_kernel<K, TP, Residual, __nv_bfloat16, false, 1, X8>;
    // Per call: the attribute is per device context and cheap.
    (void)cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(shared));
    const std::int32_t tiles = (n + ggml::kQ8HmmaTileRows - 1) / ggml::kQ8HmmaTileRows;
    const std::int32_t grid  = std::min(tiles, sm_count());
    kernel<<<grid, ggml::kQ8HmmaThreads, shared, stream>>>(w, x, out, n, t, nullptr, nullptr);
}

template <int K, bool Residual>
void launch_gx(const std::uint8_t* w, const __nv_bfloat16* x, __nv_bfloat16* out, std::int32_t n, std::int32_t t,
               unsigned char* stage, cudaStream_t stream) {
    constexpr int TP             = 16;
    constexpr std::size_t shared = ggml::iq4_hmma_shared_bytes<K, TP, true, false>();
    auto kernel                  = ggml::ggml_iq4_hmma_kernel<K, TP, Residual, __nv_bfloat16, true, 1, false>;
    (void)cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(shared));
    auto* xdg = reinterpret_cast<float*>(stage + static_cast<std::size_t>(TP) * 2 * K);
    ggml::ggml_iq4_hmma_cast_kernel<K, TP><<<(TP * (K / 32) * 4 + 255) / 256, 256, 0, stream>>>(x, stage, xdg, t);
    const std::int32_t tiles = (n + ggml::kQ8HmmaTileRows - 1) / ggml::kQ8HmmaTileRows;
    kernel<<<std::min(tiles, sm_count()), ggml::kQ8HmmaThreads, shared, stream>>>(w, x, out, n, t, stage, xdg);
}
#endif

} // namespace

std::size_t ggml_iq4_hmma_gx_stage_bytes(std::int32_t k) {
    // 16 columns of FP16 codes (2 bytes a value) + their Q8_1 scales, 256-byte aligned.
    return k == 6144 || k == 10752 ? (static_cast<std::size_t>(16) * (2 * k + k / 32 * 4) + 255) / 256 * 256 : 0;
}

bool ggml_iq4_hmma_gx_launch(const std::uint8_t* w, const __nv_bfloat16* x, __nv_bfloat16* out, std::int32_t n,
                             std::int32_t k, std::int32_t t, bool residual, unsigned char* stage,
                             cudaStream_t stream) {
#if defined(NINFER_SM70)
    if (!iq4_hmma_enabled() || stage == nullptr || ggml_iq4_hmma_gx_stage_bytes(k) == 0 || n % ggml::kQ8HmmaTileRows != 0 ||
        t < 9 || t > 16 || (reinterpret_cast<std::uintptr_t>(w) & 15U) != 0 || (reinterpret_cast<std::uintptr_t>(x) & 15U) != 0 ||
        (reinterpret_cast<std::uintptr_t>(stage) & 15U) != 0) {
        return false;
    }
    if (k == 6144) {
        residual ? launch_gx<6144, true>(w, x, out, n, t, stage, stream) : launch_gx<6144, false>(w, x, out, n, t, stage, stream);
    } else {
        residual ? launch_gx<10752, true>(w, x, out, n, t, stage, stream) : launch_gx<10752, false>(w, x, out, n, t, stage, stream);
    }
    return true;
#else
    (void)w, (void)x, (void)out, (void)n, (void)k, (void)t, (void)residual, (void)stage, (void)stream;
    return false;
#endif
}

bool ggml_iq4_hmma_covers(std::int32_t n, std::int32_t k, std::int32_t t) {
#if defined(NINFER_SM70)
    // NINFER_GGML_IQ4_HMMA_MIN_T lowers the minimum width (experiment: columns beyond t are padding in the TP = 8 tile).
    static const std::int32_t min_t = [] {
        const char* v = std::getenv("NINFER_GGML_IQ4_HMMA_MIN_T");
        return v != nullptr ? std::max<std::int32_t>(1, std::atoi(v)) : kGgmlIq4HmmaMinTokens;
    }();
    return iq4_hmma_enabled() && k == 3072 && n % ggml::kQ8HmmaTileRows == 0 && t >= min_t &&
           t <= kGgmlIq4HmmaMaxTokens;
#else
    (void)n, (void)k, (void)t;
    return false;
#endif
}

bool ggml_iq4_hmma_launch(const std::uint8_t* w, const __nv_bfloat16* x, __nv_bfloat16* out, std::int32_t n,
                          std::int32_t k, std::int32_t t, bool residual, cudaStream_t stream) {
#if defined(NINFER_SM70)
    if (!ggml_iq4_hmma_covers(n, k, t) || (reinterpret_cast<std::uintptr_t>(w) & 15U) != 0 ||
        (reinterpret_cast<std::uintptr_t>(x) & 15U) != 0) {
        return false;
    }
    if (t <= 8) {
        if (residual) {
            launch_instance<3072, 8, true, false>(w, x, out, n, t, stream);
        } else {
            launch_instance<3072, 8, false, false>(w, x, out, n, t, stream);
        }
    } else if (residual) {
        launch_instance<3072, 16, true, true>(w, x, out, n, t, stream);
    } else {
        launch_instance<3072, 16, false, true>(w, x, out, n, t, stream);
    }
    return true;
#else
    (void)w, (void)x, (void)out, (void)n, (void)k, (void)t, (void)residual, (void)stream;
    return false;
#endif
}

} // namespace ninfer::ops::detail

// Top-K MoE router validation on V100: bit-exact ids/order vs the
// torch-cross-checked host reference, weights within expf tolerance,
// padding rows, NaN/inf/tie adversarial inputs, validation rejections.
#include "ninfer/ops/moe_topk_route.h"

#include "ops/moe_topk_ref.h"
#include "ops/op_tester.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <random>
#include <vector>

namespace {

using ninfer::DType;
using ninfer::Tensor;
using ninfer::test::from_device;
using ninfer::test::GuardedDeviceBuffer;
using ninfer::test::to_device;
namespace ref = ninfer::test::moe_topk_ref;

int failures = 0;

int run_case(const char* name, int tokens, int experts, int top_k, std::uint32_t seed,
             float routed_scale, float eps, bool renormalize, bool with_pad) {
    std::mt19937 gen(seed);
    std::uniform_real_distribution<float> dist(-6.0f, 6.0f);
    std::vector<float> hs(static_cast<std::size_t>(tokens) * experts);
    std::vector<float> hb(experts);
    for (float& x : hs) x = dist(gen);
    for (float& x : hb) x = 0.5f * dist(gen);
    // Curated adversarial row 0: ties, signed zeros, infinities.
    if (experts >= 8) {
        hs[0] = 1.5f;
        hs[1] = 1.5f;
        hs[2] = -0.0f;
        hs[3] = 0.0f;
        hs[4] = std::numeric_limits<float>::infinity();
        hs[5] = -std::numeric_limits<float>::infinity();
        hs[6] = 2.0f;
        hs[7] = 2.0f;
        hb[0] = 0.0f;
        hb[1] = 0.0f;
        hb[2] = 0.0f;
        hb[3] = 0.0f;
    }
    std::vector<std::uint8_t> hpad(tokens, 0);
    if (with_pad && tokens >= 3) {
        hpad[1] = 1;
        hpad[tokens - 1] = 1;
    }
    auto ds = to_device(hs);
    auto db = to_device(hb);
    auto dp = to_device(hpad);
    GuardedDeviceBuffer dw(static_cast<std::size_t>(tokens) * top_k * 4);
    GuardedDeviceBuffer di(static_cast<std::size_t>(tokens) * top_k * 4);
    Tensor scores(ds.p, DType::FP32, {experts, tokens});
    Tensor bias(db.p, DType::FP32, {experts, 1});
    Tensor weights(dw.data(), DType::FP32, {top_k, tokens});
    Tensor ids(di.data(), DType::I32, {top_k, tokens});
    Tensor pad(dp.p, DType::U8, {tokens, 1});
    Tensor nopad(nullptr, DType::U8, {1, 1});
    try {
        ninfer::ops::moe_topk_route(scores, bias, weights, ids, with_pad ? pad : nopad,
                                    routed_scale, eps, renormalize, nullptr);
    } catch (const std::exception& e) {
        std::printf("FAIL %s: unexpected throw: %s\n", name, e.what());
        return 1;
    }
    cudaDeviceSynchronize();
    const ref::Routed want = ref::reference_route(
        hs.data(), hb.data(), tokens, experts, top_k, routed_scale, eps, renormalize,
        with_pad ? hpad.data() : nullptr);
    const std::vector<std::int32_t> got_i =
        from_device<std::int32_t>(di.data(), (std::size_t)tokens * top_k);
    const std::vector<float> got_w =
        from_device<float>(dw.data(), (std::size_t)tokens * top_k);
    int rc = 0;
    for (std::size_t i = 0; i < got_i.size(); ++i) {
        if (got_i[i] != want.ids[i]) {
            std::printf("FAIL %s id[%zu] = %d want %d\n", name, i, got_i[i], want.ids[i]);
            rc = 1;
            if (i > 4) break;
        }
    }
    double worst = 0.0;
    for (std::size_t i = 0; i < got_w.size(); ++i) {
        const double w = want.weights[i], g = got_w[i];
        if (std::isnan(w)) {
            if (!std::isnan(g)) {
                std::printf("FAIL %s: expected NaN weight at %zu, got %a\n", name, i, g);
                rc = 1;
            }
            continue;
        }
        if (std::isnan(g)) {
            std::printf("FAIL %s: unexpected NaN weight at %zu (want %a)\n", name, i, w);
            rc = 1;
            continue;
        }
        const double allowed = std::fabs(w) * 1.9073486328125e-06 + 1e-45;
        const double err = std::fabs(g - w);
        if (!(err <= allowed)) {
            std::printf("FAIL %s weight[%zu] = %a want %a err %g > %g\n", name, i, g, w,
                        err, allowed);
            rc = 1;
            break;
        }
        worst = std::max(worst, err / (std::fabs(w) + 1e-30));
    }
    if (!rc)
        std::printf("ok %s T=%d E=%d K=%d ids bit-exact, worst weight rel err %.3g\n", name,
                    tokens, experts, top_k, worst);
    return rc | dw.verify_guards(name) | di.verify_guards(name);
}

int run_nan_case() {
    const char* name = "moe-nan";
    const int tokens = 2, experts = 64, top_k = 5;
    std::vector<float> hs(tokens * experts, 0.25f);
    std::vector<float> hb(experts, 0.0f);
    hs[10] = std::numeric_limits<float>::quiet_NaN(); // row 0: NaN must win
    auto ds = to_device(hs);
    auto db = to_device(hb);
    GuardedDeviceBuffer dw(tokens * top_k * 4);
    GuardedDeviceBuffer di(tokens * top_k * 4);
    Tensor scores(ds.p, DType::FP32, {experts, tokens});
    Tensor bias(db.p, DType::FP32, {experts, 1});
    Tensor weights(dw.data(), DType::FP32, {top_k, tokens});
    Tensor ids(di.data(), DType::I32, {top_k, tokens});
    Tensor nopad(nullptr, DType::U8, {1, 1});
    try {
        ninfer::ops::moe_topk_route(scores, bias, weights, ids, nopad, 3.16f, 1e-20f, true,
                                    nullptr);
    } catch (const std::exception& e) {
        std::printf("FAIL %s: unexpected throw: %s\n", name, e.what());
        return 1;
    }
    cudaDeviceSynchronize();
    const std::vector<std::int32_t> got_i = from_device<std::int32_t>(di.data(), 10);
    const std::vector<float> got_w = from_device<float>(dw.data(), 10);
    bool found = false;
    for (int j = 0; j < top_k; ++j) {
        if (got_i[j] == 10) {
            found = true;
            if (!std::isnan(got_w[j])) {
                std::printf("FAIL %s: NaN score weight must be NaN, got %a\n", name,
                            (double)got_w[j]);
                return 1;
            }
        }
    }
    if (!found) {
        std::printf("FAIL %s: NaN score not selected\n", name);
        return 1;
    }
    std::printf("ok %s NaN selected with NaN weight\n", name);
    return dw.verify_guards(name) | di.verify_guards(name);
}

int run_rejections() {
    int rc = 0;
    auto expect_throw = [&](const char* what, auto fn) {
        try {
            fn();
            std::printf("FAIL rejection %s: no throw\n", what);
            rc = 1;
        } catch (const std::invalid_argument&) {
        } catch (const std::exception& e) {
            std::printf("FAIL rejection %s: wrong exception: %s\n", what, e.what());
            rc = 1;
        }
    };
    auto ds = to_device(std::vector<float>(128, 1.0f));
    auto db = to_device(std::vector<float>(64, 0.0f));
    auto dw = to_device(std::vector<float>(20, 0.0f));
    auto di = to_device(std::vector<std::int32_t>(20, 0));
    Tensor s(ds.p, DType::FP32, {64, 2});
    Tensor b(db.p, DType::FP32, {64, 1});
    Tensor w(dw.p, DType::FP32, {10, 2});
    Tensor ii(di.p, DType::I32, {10, 2});
    Tensor nopad(nullptr, DType::U8, {1, 1});
    Tensor w33(dw.p, DType::FP32, {33, 1});
    Tensor badd(db.p, DType::FP32, {63, 1});
    Tensor wu8(dw.p, DType::U8, {10, 2});
    Tensor padbad(db.p, DType::U8, {3, 1});
    expect_throw("K=33", [&] {
        ninfer::ops::moe_topk_route(s, b, w33, ii, nopad, 3.16f, 1e-20f, true, nullptr);
    });
    expect_throw("E<K", [&] {
        Tensor s2(ds.p, DType::FP32, {4, 2});
        Tensor b2(db.p, DType::FP32, {4, 1});
        ninfer::ops::moe_topk_route(s2, b2, w, ii, nopad, 3.16f, 1e-20f, true, nullptr);
    });
    expect_throw("bias shape", [&] {
        ninfer::ops::moe_topk_route(s, badd, w, ii, nopad, 3.16f, 1e-20f, true, nullptr);
    });
    expect_throw("weights dtype", [&] {
        ninfer::ops::moe_topk_route(s, b, wu8, ii, nopad, 3.16f, 1e-20f, true, nullptr);
    });
    expect_throw("pad shape", [&] {
        ninfer::ops::moe_topk_route(s, b, w, ii, padbad, 3.16f, 1e-20f, true, nullptr);
    });
    if (!rc) std::printf("ok rejections\n");
    return rc;
}

} // namespace

int main() {
    if (ninfer::test::cuda_unavailable()) {
        std::printf("SKIP: no CUDA device\n");
        return 77;
    }
    int failures = 0;
    failures += run_case("moe-topk nemo", 4, 512, 10, 101, 3.16f, 1e-20f, true, false);
    failures += run_case("moe-topk nemo-pad", 5, 512, 10, 102, 3.16f, 1e-20f, true, true);
    failures += run_case("moe-topk small", 2, 16, 3, 103, 1.0f, 1e-20f, true, false);
    failures += run_case("moe-topk k8", 3, 64, 8, 104, 2.5f, 1e-12f, true, false);
    failures += run_case("moe-topk norenorm", 3, 64, 8, 105, 2.5f, 1e-12f, false, false);
    failures += run_case("moe-topk k1", 5, 512, 1, 106, 3.16f, 1e-20f, true, false);
    failures += run_case("moe-topk k31", 2, 512, 31, 107, 1.0f, 1e-20f, true, false);
    failures += run_case("moe-topk k32", 2, 64, 32, 108, 1.0f, 1e-20f, true, false);
    failures += run_case("moe-topk narrow", 6, 100, 7, 109, 1.5f, 1e-20f, true, true);
    failures += run_nan_case();
    failures += run_rejections();
    if (failures) {
        std::printf("FAIL moe_topk_route: %d\n", failures);
        return 1;
    }
    std::printf("ALL PASS\n");
    return 0;
}

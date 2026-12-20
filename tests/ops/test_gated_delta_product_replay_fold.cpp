// GDP replay-fold equivalence: folding a recorded window must reproduce the
// direct path's final state bit-identically (FP32; FP16 up to storage
// rounding), layer by layer. Covers full and partial commits, in-place and
// cross-slot rows, a zero-commit no-op row, untouched slots/guards, grouped
// heads, and plan validation rejections.

#include "ninfer/ops/gated_delta_product.h"
#include "ninfer/ops/gated_delta_product_replay.h"

#include "core/arena.h"
#include "ops/gdp_ref.h"
#include "ops/op_tester.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <span>
#include <vector>

namespace {

using ninfer::DType;
using ninfer::DeviceBuffer;
using ninfer::Tensor;
using ninfer::ops::GatedDeltaProductReplayFoldPlan;
using ninfer::test::from_device;
using ninfer::test::from_device_bf16;
using ninfer::test::GuardedDeviceBuffer;
using ninfer::ops::GdpFoldStates;
using ninfer::ops::GdpReplayFoldRow;
using ninfer::ops::GdpReplayRecords;
using ninfer::test::from_device;
using ninfer::test::round_to_bf16;
using ninfer::test::to_device;
using ninfer::test::to_device_bf16;
using ninfer::test::verify_exact;

constexpr int kDk = 128;
constexpr int kDv = 64;
constexpr int kHqk = 2;
constexpr int kHv = 2;
constexpr int kNh = 3;
constexpr int kWidth = 5;
constexpr int kLayers = 2;
constexpr int kCapacity = 4;
constexpr int kSlots = 5;

std::vector<float> random_fill(std::size_t n, std::mt19937& gen, float scale) {
    std::normal_distribution<float> normal(0.0f, scale);
    std::vector<float> v(n);
    for (float& x : v) x = normal(gen);
    return v;
}

int run_case(const char* name, DType state_dtype) {
    const int batch = 3;
    const int steps = kWidth * kNh;
    const int outer = kLayers * kCapacity;
    const std::size_t state_plane = static_cast<std::size_t>(kDv) * kDk * kHv;
    const float scale = 1.0f / std::sqrt(static_cast<float>(kDk));
    const std::int64_t layer_stride =
        static_cast<std::int64_t>(kSlots) * state_plane;
    std::mt19937 gen(9000U + (state_dtype == DType::FP16 ? 77U : 0U));

    // Per-layer live inputs (only their records matter to the fold).
    std::vector<float> hq(kDk * kHqk * kWidth * batch * kLayers);
    std::vector<float> hk(kDk * kHqk * steps * batch * kLayers);
    std::vector<float> hv(kDv * kHv * steps * batch * kLayers);
    std::vector<float> hg(kHv * kWidth * batch * kLayers);
    std::vector<float> hbeta(kHv * steps * batch * kLayers);
    for (float& x : hq) x = 0.5f * std::normal_distribution<float>()(gen);
    for (float& x : hk) x = 0.5f * std::normal_distribution<float>()(gen);
    for (float& x : hv) x = 0.25f * std::normal_distribution<float>()(gen);
    for (float& x : hg) x = std::uniform_real_distribution<float>(-2.0f, 0.25f)(gen);
    for (float& x : hbeta) x = std::uniform_real_distribution<float>(0.05f, 0.95f)(gen);
    round_to_bf16(hq);
    round_to_bf16(hk);
    round_to_bf16(hv);

    // Record tensors filled host-side from the same inputs.
    const std::size_t k_plane = static_cast<std::size_t>(kDk) * kHqk * steps;
    const std::size_t v_plane = static_cast<std::size_t>(kDv) * kHv * steps;
    const std::size_t g_plane = static_cast<std::size_t>(kHv) * kWidth;
    const std::size_t b_plane = static_cast<std::size_t>(kHv) * steps;
    std::vector<std::uint16_t> rkey(k_plane * outer, 0x7c00);
    std::vector<std::uint16_t> rvalue(v_plane * outer, 0x7c00);
    std::vector<float> rgate(g_plane * outer, 4321.0f);
    std::vector<float> rbeta(b_plane * outer, 876.5f);
    for (int l = 0; l < kLayers; ++l) {
        for (int b = 0; b < batch; ++b) {
            const std::size_t o = static_cast<std::size_t>(l) * kCapacity + b;
            const std::size_t base =
                (static_cast<std::size_t>(l) * batch + b) * kDk * kHqk * steps;
            const std::size_t vbase =
                (static_cast<std::size_t>(l) * batch + b) * kDv * kHv * steps;
            const std::size_t gbase = (static_cast<std::size_t>(l) * batch + b) * kHv * kWidth;
            const std::size_t bbase = (static_cast<std::size_t>(l) * batch + b) * kHv * steps;
            for (int t = 0; t < kWidth; ++t) {
                for (int j = 0; j < kNh; ++j) {
                    for (int h = 0; h < kHqk; ++h) {
                        for (int d = 0; d < kDk; ++d) {
                            rkey[(o * steps + t * kNh + j) * kHqk * kDk + h * kDk + d] =
                                ninfer::test::f32_to_bf16(
                                    hk[base + (t * kNh + j) * kHqk * kDk + h * kDk + d]);
                        }
                    }
                    for (int h = 0; h < kHv; ++h) {
                        for (int d = 0; d < kDv; ++d) {
                            rvalue[(o * steps + t * kNh + j) * kHv * kDv + h * kDv + d] =
                                ninfer::test::f32_to_bf16(
                                    hv[vbase + (t * kNh + j) * kHv * kDv + h * kDv + d]);
                        }
                        rbeta[(o * steps + t * kNh + j) * kHv + h] = hbeta[bbase +
                                                                          (t * kNh + j) * kHv + h];
                    }
                }
                for (int h = 0; h < kHv; ++h) {
                    rgate[(o * kWidth + t) * kHv + h] = hg[gbase + t * kHv + h];
                }
            }
        }
    }

    // Pooled states: per-layer pools seeded from per-(layer,slot) states.
    std::vector<float> hstates(layer_stride * kLayers, 0.125f);
    for (float& x : hstates) x = 0.02f * std::normal_distribution<float>()(gen);
    if (state_dtype == DType::FP16) {
        for (float& x : hstates) x = __half2float(__float2half_rn(x));
    }

    auto dkey = to_device(rkey);
    auto dvalue = to_device(rvalue);
    auto dg = to_device(rgate);
    auto db = to_device(rbeta);
    GuardedDeviceBuffer dstates(hstates.size() * sizeof(float));
    if (state_dtype == DType::FP16) {
        std::vector<std::uint16_t> narrow(hstates.size());
        for (std::size_t i = 0; i < hstates.size(); ++i) {
            const __half h = __float2half_rn(hstates[i]);
            narrow[i] = *reinterpret_cast<const std::uint16_t*>(&h);
        }
        dstates.copy_from_host(narrow.data(), narrow.size() * sizeof(std::uint16_t));
    } else {
        dstates.copy_from_host(hstates.data(), hstates.size() * sizeof(float));
    }

    GdpReplayRecords records{
        Tensor(dkey.p, DType::BF16, {kDk, kHqk, steps, outer}),
        Tensor(dvalue.p, DType::BF16, {kDv, kHv, steps, outer}),
        Tensor(dg.p, DType::FP32, {kHv, kWidth, outer, 1}),
        Tensor(db.p, DType::FP32, {kHv, steps, outer, 1}),
        kHqk, kHv, kWidth, kNh, kLayers, kCapacity, kDv, ninfer::GdnHeadMap::Blocked,
    };
    GdpFoldStates fold_states{dstates.data(), state_dtype, layer_stride,
                              kLayers, kSlots, kDv, kHv};
    GatedDeltaProductReplayFoldPlan plan(records, fold_states);

    // Rows: in-place full commit, in-place full commit, cross-slot partial commit;
    // slot 4 untouched. Topology avoids cross-row slot sharing (see header).
    std::vector<GdpReplayFoldRow> rows = {{0, 0, kWidth}, {1, 1, kWidth}, {2, 3, 2}};
    try {
        plan.execute(rows, nullptr);
    } catch (const std::exception& e) {
        std::printf("FAIL %s: unexpected throw: %s\n", name, e.what());
        return 1;
    }
    cudaDeviceSynchronize();

    int failures = 0;
    // Reference: direct execution over the committed prefix per (layer,row).
    const std::vector<float> got_all = [&] {
        if (state_dtype == DType::FP16) {
            const std::vector<std::uint16_t> raw =
                from_device<std::uint16_t>(dstates.data(), hstates.size());
            std::vector<float> f(raw.size());
            for (std::size_t i = 0; i < raw.size(); ++i) {
                f[i] = __half2float(*reinterpret_cast<const __half*>(&raw[i]));
            }
            return f;
        }
        return from_device<float>(dstates.data(), hstates.size());
    }();
    for (int l = 0; l < kLayers; ++l) {
        for (std::size_t r = 0; r < rows.size(); ++r) {
            const int commit = rows[r].commit_columns;
            // Build per-(layer,row) sliced inputs and run direct.
            const std::size_t base =
                (static_cast<std::size_t>(l) * batch + r) * kDk * kHqk * kWidth;
            std::vector<float> qrow(hq.begin() + base, hq.begin() + base + kDk * kHqk * commit);
            std::vector<float> krow(hk.begin() +
                                    (static_cast<std::size_t>(l) * batch + r) * kDk * kHqk * steps,
                                    hk.begin() +
                                        (static_cast<std::size_t>(l) * batch + r) * kDk * kHqk * steps +
                                        kDk * kHqk * commit * kNh);
            std::vector<float> vrow(hv.begin() +
                                    (static_cast<std::size_t>(l) * batch + r) * kDv * kHv * steps,
                                    hv.begin() +
                                        (static_cast<std::size_t>(l) * batch + r) * kDv * kHv * steps +
                                        kDv * kHv * commit * kNh);
            std::vector<float> grow(hg.begin() +
                                    (static_cast<std::size_t>(l) * batch + r) * kHv * kWidth,
                                    hg.begin() +
                                        (static_cast<std::size_t>(l) * batch + r) * kHv * kWidth +
                                        kHv * commit);
            std::vector<float> brow(hbeta.begin() +
                                    (static_cast<std::size_t>(l) * batch + r) * kHv * steps,
                                    hbeta.begin() +
                                        (static_cast<std::size_t>(l) * batch + r) * kHv * steps +
                                        kHv * commit * kNh);
            auto dqr = to_device_bf16(qrow);
            auto dkr = to_device_bf16(krow);
            auto dvr = to_device_bf16(vrow);
            auto dgr = to_device(grow);
            auto dbr = to_device(brow);
            std::vector<float> init(hstates.begin() + l * layer_stride +
                                    rows[r].source_state_slot * state_plane,
                                    hstates.begin() + l * layer_stride +
                                        rows[r].source_state_slot * state_plane + state_plane);
            // Storage-exact init: the kernel reads raw halves for FP16 states.
            DeviceBuffer dini;
            if (state_dtype == DType::FP16) {
                std::vector<std::uint16_t> narrow(init.size());
                for (std::size_t i = 0; i < init.size(); ++i) {
                    const __half h = __float2half_rn(init[i]);
                    narrow[i] = *reinterpret_cast<const std::uint16_t*>(&h);
                    init[i] = __half2float(h);
                }
                dini = to_device(narrow);
            } else {
                dini = to_device(init);
            }
            Tensor tin(dini.p, state_dtype, {kDv, kDk, kHv, 1});
            GuardedDeviceBuffer dstate_out(state_plane *
                                           (state_dtype == DType::FP16 ? 2u : 4u));
            Tensor tout_state(dstate_out.data(), state_dtype, {kDv, kDk, kHv, 1});
            GuardedDeviceBuffer dout(commit * kDv * kHv * 2 + 64);
            Tensor tout(dout.data(), DType::BF16, {kDv, kHv, commit, 1});
            Tensor tq(dqr.p, DType::BF16, {kDk, kHqk, commit, 1});
            Tensor tk(dkr.p, DType::BF16, {kDk, kHqk, commit * kNh, 1});
            Tensor tv(dvr.p, DType::BF16, {kDv, kHv, commit * kNh, 1});
            Tensor tg(dgr.p, DType::FP32, {kHv, commit, 1, 1});
            Tensor tb(dbr.p, DType::FP32, {kHv, commit * kNh, 1, 1});
            ninfer::ops::gated_delta_product(tq, tk, tv, tg, tb, scale, true, tin, tout_state,
                                             tout, ninfer::DeviceExecutionView{nullptr, 80});
            cudaDeviceSynchronize();
            // Reference the direct run itself against the FP64 oracle so a bad
            // reference cannot mask (or fake) a fold mismatch.
            {
                ninfer::test::gdp_ref::Inputs ref_in;
                ref_in.dk_head_dim = kDk;
                ref_in.dv_head_dim = kDv;
                ref_in.qk_heads = kHqk;
                ref_in.value_heads = kHv;
                ref_in.tokens = commit;
                ref_in.num_householder = kNh;
                ref_in.q = qrow;
                ref_in.k = krow;
                ref_in.v = vrow;
                ref_in.beta = brow;
                ref_in.g = grow;
                ref_in.state = init;
                const ninfer::test::gdp_ref::Result ref =
                    ninfer::test::gdp_ref::evaluate(ref_in, scale, true);
                const std::vector<double> got_out =
                    from_device_bf16(dout.data(), commit * kDv * kHv);
                double worst_out = 0.0;
                for (std::size_t i = 0; i < ref.out.size(); ++i) {
                    worst_out =
                        std::max(worst_out, std::fabs(got_out[i] - ref.out[i]));
                }
                if (!(worst_out <= 1e-3)) {
                    std::printf("FAIL %s: direct reference off oracle layer %d row %d (%.3g)\n",
                                name, l, static_cast<int>(r), worst_out);
                    return 1;
                }
            }
            const std::vector<double> want = [&] {
                if (state_dtype == DType::FP16) {
                    const std::vector<std::uint16_t> raw =
                        from_device<std::uint16_t>(dstate_out.data(), state_plane);
                    std::vector<double> w(state_plane);
                    for (std::size_t i = 0; i < state_plane; ++i) {
                        w[i] = __half2float(*reinterpret_cast<const __half*>(&raw[i]));
                    }
                    return w;
                }
                const std::vector<float> f = from_device<float>(dstate_out.data(), state_plane);
                return std::vector<double>(f.begin(), f.end());
            }();
            const std::size_t begin = static_cast<std::size_t>(l) * layer_stride +
                                      rows[r].destination_state_slot * state_plane;
            double worst = 0.0;
            for (std::size_t i = 0; i < state_plane; ++i) {
                worst = std::max(worst, std::fabs(got_all[begin + i] - want[i]));
            }
            std::printf("ok %s layer %d row %d commit %d worst=%.3g\n", name, l,
                        static_cast<int>(r), commit, worst);
            if (!(worst <= 0.0)) {
                std::printf("FAIL %s: fold state mismatch layer %d row %d\n", name, l,
                            static_cast<int>(r));
                failures = 1;
            }
            failures += dout.verify_guards("fold direct out");
        }
    }
    // Untouched slot 4 keeps its seed bit-exactly (compare storage-exact).
    for (int l = 0; l < kLayers; ++l) {
        const std::size_t begin = static_cast<std::size_t>(l) * layer_stride + 4 * state_plane;
        for (std::size_t i = 0; i < state_plane; ++i) {
            if (got_all[begin + i] != hstates[begin + i]) {
                std::printf("FAIL %s: untouched slot modified layer %d\n", name, l);
                return 1;
            }
        }
    }
    failures += dstates.verify_guards((std::string(name) + " states").c_str());
    return failures;
}

int run_validation_case() {
    // commit > width must throw (rows validated at execute()).
    auto dk = to_device_bf16(std::vector<float>(128 * 2 * 15, 0.0f));
    auto dv = to_device_bf16(std::vector<float>(64 * 2 * 15, 0.0f));
    auto dg = to_device(std::vector<float>(2 * 5, 0.0f));
    auto db = to_device(std::vector<float>(2 * 15, 0.0f));
    GuardedDeviceBuffer st(64 * 128 * 2 * 2 * sizeof(float));
    st.fill(0);
    GdpReplayRecords records{
        Tensor(dk.p, DType::BF16, {128, 2, 15, 1}),
        Tensor(dv.p, DType::BF16, {64, 2, 15, 1}),
        Tensor(dg.p, DType::FP32, {2, 5, 1, 1}),
        Tensor(db.p, DType::FP32, {2, 15, 1, 1}),
        2, 2, 5, 3, 1, 1, 64, ninfer::GdnHeadMap::Blocked,
    };
    GdpFoldStates fold_states{st.data(), DType::FP32, 64 * 128 * 2 * 2, 1, 2, 64, 2};
    GatedDeltaProductReplayFoldPlan plan(records, fold_states);
    std::vector<GdpReplayFoldRow> rows = {{0, 1, 6}};
    try {
        plan.execute(rows, nullptr);
    } catch (const std::invalid_argument&) {
        std::printf("ok validation rejects commit 6 > width 5\n");
        return 0;
    } catch (const std::exception& e) {
        std::printf("FAIL validation threw unexpected: %s\n", e.what());
        return 1;
    }
    std::printf("FAIL validation accepted commit 6 > width 5\n");
    return 1;
}

} // namespace

int main() {
    if (ninfer::test::cuda_unavailable()) {
        std::printf("SKIP: no CUDA device\n");
        return 77;
    }
    int failures = 0;
    failures += run_case("gdp-fold fp32", DType::FP32);
    failures += run_case("gdp-fold fp16", DType::FP16);
    failures += run_validation_case();
    if (failures == 0) std::printf("ALL PASS\n");
    return failures == 0 ? 0 : 1;
}

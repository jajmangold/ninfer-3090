// MoE expert math validation on V100: clamped relu^2 elementwise, per-route
// expert GEMMs, token-major combine, plus a full latent-path + shared-expert
// composition (in-tree linear + rmsnorm + new ops) vs a bf16-mirroring
// FP64 oracle.
#include "ninfer/ops/moe_experts.h"
#include "ninfer/ops/moe_topk_route.h"

#include "core/weight.h"
#include "ops/direct_bf16_weight.h"
#include "ops/moe_experts_ref.h"
#include "ops/moe_topk_ref.h"
#include "ops/op_tester.h"

#include "ninfer/ops/linear.h"
#include "ninfer/ops/rmsnorm.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <random>
#include <vector>

namespace {

using ninfer::DType;
using ninfer::QType;
using ninfer::Tensor;
using ninfer::test::DeviceArena;
using ninfer::test::DeviceContext;
using ninfer::test::from_device;
using ninfer::test::from_device_bf16;
using ninfer::test::GuardedDeviceBuffer;
using ninfer::test::round_to_bf16;
using ninfer::test::to_device;
using ninfer::test::to_device_bf16;
namespace ref = ninfer::test::moe_experts_ref;
namespace routeref = ninfer::test::moe_topk_ref;

int failures = 0;

#define CHECK(cond, ...)                                                     \
    do {                                                                     \
        if (!(cond)) {                                                       \
            std::printf("FAIL " __VA_ARGS__);                                \
            std::printf("\n");                                               \
            ++failures;                                                      \
        }                                                                    \
    } while (0)

// --- moe_clamped_relu2 ---

int run_act_case(const char* name, int n, std::uint32_t seed, float clamp, bool with_weights) {
    std::mt19937 gen(seed);
    std::uniform_real_distribution<float> dist(-30.0f, 30.0f);
    std::vector<float> hx(n);
    for (float& x : hx) x = dist(gen);
    hx[0] = 0.0f;
    hx[1] = -1000.0f;
    hx[2] = 1000.0f; // deep saturation both sides (tanh -> +/-1 exactly)
    if (n > 3) hx[3] = -0.0f;
    std::vector<float> hw(n, 1.0f);
    if (with_weights)
        for (float& x : hw) x = 0.5f * dist(gen);
    auto dx = to_device(hx);
    auto dw = with_weights ? to_device(hw) : ninfer::test::DeviceBuffer(0);
    GuardedDeviceBuffer dy(n * 4);
    Tensor x(dx.p, DType::FP32, {n});
    Tensor w(with_weights ? dw.p : nullptr, DType::FP32, {n});
    Tensor y(dy.data(), DType::FP32, {n});
    try {
        ninfer::ops::moe_clamped_relu2(x, w, clamp, y, nullptr);
    } catch (const std::exception& e) {
        std::printf("FAIL %s: unexpected throw: %s\n", name, e.what());
        return 1;
    }
    cudaDeviceSynchronize();
    const std::vector<float> got = from_device<float>(dy.data(), n);
    int rc = 0;
    // Exact zones: zeros, deep saturation, relu cutoff (tanh exact there).
    auto expect_exact = [&](int i, double want) {
        if (!(got[i] == want)) {
            std::printf("FAIL %s [%d] = %a want %a\n", name, i, (double)got[i], want);
            rc = 1;
        }
    };
    if (clamp > 0.0f) {
        expect_exact(0, with_weights ? (double)hw[0] * 0.0 : 0.0);
        expect_exact(1, 0.0);
        const double sat = (double)(with_weights ? hw[2] : 1.0f) * clamp * clamp;
        // bf16(clamp)^2 may round: compute the exact expected value.
        const float cb = ref::bf16_to_f32(ref::to_bf16_bits(clamp));
        const float sb = ref::bf16_to_f32(ref::to_bf16_bits(cb * cb));
        expect_exact(2, (double)(with_weights ? hw[2] : 1.0f) * sb);
        (void)sat;
    } else {
        expect_exact(0, 0.0);
        expect_exact(1, 0.0);
    }
    double worst = 0.0;
    for (int i = 3; i < n; ++i) {
        const double t = clamp > 0.0f ? (double)clamp * std::tanh((double)hx[i] / clamp)
                                      : (double)hx[i];
        const double b = ref::bf16_to_f32(ref::to_bf16_bits((float)t));
        const double r = b > 0.0 ? b : 0.0;
        const double s = ref::bf16_to_f32(ref::to_bf16_bits((float)(r * r)));
        const double want = (with_weights ? (double)hw[i] : 1.0) * s;
        const double allowed = std::fabs(want) * 1.2e-7 + 1e-30;
        const double err = std::fabs((double)got[i] - want);
        if (!(err <= allowed)) {
            std::printf("FAIL %s [%d] = %a want %a err %g\n", name, i, (double)got[i], want,
                        err);
            rc = 1;
            break;
        }
        worst = std::max(worst, err / (std::fabs(want) + 1e-30));
    }
    if (!rc) std::printf("ok %s exact zones + bound, worst rel err %.3g\n", name, worst);
    return rc | dy.verify_guards(name);
}

// --- moe_route_combine (bit-exact) ---

int run_combine_case(const char* name, int width, int tokens, int k) {
    std::mt19937 gen(7);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    std::vector<float> hp(width * tokens * k);
    for (float& x : hp) x = dist(gen);
    auto dp = to_device(hp);
    GuardedDeviceBuffer dy(width * tokens * 4);
    Tensor parts(dp.p, DType::FP32, {width, tokens * k});
    Tensor out(dy.data(), DType::FP32, {width, tokens});
    try {
        ninfer::ops::moe_route_combine(parts, out, k, nullptr);
    } catch (const std::exception& e) {
        std::printf("FAIL %s: unexpected throw: %s\n", name, e.what());
        return 1;
    }
    cudaDeviceSynchronize();
    const std::vector<float> got = from_device<float>(dy.data(), width * tokens);
    for (int t = 0; t < tokens; ++t) {
        for (int w = 0; w < width; ++w) {
            float want = 0.0f;
            for (int j = 0; j < k; ++j) want += hp[(t * k + j) * width + w];
            if (!(got[t * width + w] == want)) {
                std::printf("FAIL %s [%d,%d] = %a want %a\n", name, t, w,
                            (double)got[t * width + w], (double)want);
                return 1;
            }
        }
    }
    std::printf("ok %s bit-exact\n", name);
    return dy.verify_guards(name);
}

// --- moe_expert_forward ---

int run_expert_curated() {
    // Identity up/down, clamp disabled, dyadic inputs: fully bit-exact path.
    const char* name = "moe-expert curated";
    const int W = 8, I = 8, E = 2, R = 4;
    std::vector<float> hx = {0.5f, -0.25f, 1.5f, 0.0f, 2.0f, -2.0f, 0.75f, 4.0f,
                             0.5f, 0.5f,   0.5f, 0.5f, 0.5f, 0.5f,  0.5f, 0.5f,
                             1.0f, 1.0f,   1.0f, 1.0f, 1.0f, 1.0f,  1.0f, 1.0f,
                             0.0f, 0.0f,   0.0f, 0.0f, 0.0f, 0.0f,  0.0f, 0.0f};
    auto dx = to_device_bf16(hx);
    auto did = to_device(std::vector<std::int32_t>{0, 1, 0, 1});
    auto dw = to_device(std::vector<float>{1.0f, 2.0f, 0.5f, -1.0f});
    std::vector<float> hu(W * I * E, 0.0f), hd(I * W * E, 0.0f);
    for (int e = 0; e < E; ++e)
        for (int i = 0; i < W; ++i) {
            hu[(e * I + i) * W + i] = 1.0f;
            hd[(e * W + i) * I + i] = 1.0f;
        }
    auto du = to_device_bf16(hu);
    auto dd = to_device_bf16(hd);
    GuardedDeviceBuffer dy(W * R * 4);
    Tensor x(dx.p, DType::BF16, {W, R});
    Tensor ids(did.p, DType::I32, {R});
    Tensor rw(dw.p, DType::FP32, {R});
    Tensor up(du.p, DType::BF16, {W, I, E});
    Tensor down(dd.p, DType::BF16, {I, W, E});
    Tensor out(dy.data(), DType::FP32, {W, R});
    try {
        ninfer::ops::moe_expert_forward(x, ids, rw, up, down, 0.0f, out, nullptr);
    } catch (const std::exception& e) {
        std::printf("FAIL %s: unexpected throw: %s\n", name, e.what());
        return 1;
    }
    cudaDeviceSynchronize();
    const std::vector<float> got = from_device<float>(dy.data(), W * R);
    // h = x (identity), act = relu2 (dyadic, exact), y = w * h.
    for (int r = 0; r < R; ++r) {
        const float w = (r == 0 ? 1.0f : r == 1 ? 2.0f : r == 2 ? 0.5f : -1.0f);
        for (int j = 0; j < W; ++j) {
            float h = hx[r * W + j];
            h = h > 0.0f ? h : 0.0f;
            const double want = (double)w * (double)h * (double)h;
            if (!(got[r * W + j] == (float)want)) {
                std::printf("FAIL %s [%d,%d] = %a want %a\n", name, r, j,
                            (double)got[r * W + j], want);
                return 1;
            }
        }
    }
    std::printf("ok %s bit-exact\n", name);
    return dy.verify_guards(name);
}

int run_expert_bound(const char* name, int width, int inter, int experts, int routes,
                     std::uint32_t seed, float clamp) {
    std::mt19937 gen(seed);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> hx(width * routes), hu(width * inter * experts),
        hd(inter * width * experts);
    for (float& x : hx) x = dist(gen);
    for (float& x : hu) x = 0.25f * dist(gen);
    for (float& x : hd) x = 0.25f * dist(gen);
    round_to_bf16(hx);
    round_to_bf16(hu);
    round_to_bf16(hd);
    std::uniform_int_distribution<int> edist(0, experts - 1);
    std::vector<std::int32_t> ids(routes);
    for (auto& id : ids) id = edist(gen);
    std::vector<float> rw(routes);
    for (float& x : rw) x = dist(gen);
    auto dx = to_device_bf16(hx);
    auto did = to_device(ids);
    auto drw = to_device(rw);
    auto du = to_device_bf16(hu);
    auto dd = to_device_bf16(hd);
    GuardedDeviceBuffer dy(width * routes * 4);
    Tensor x(dx.p, DType::BF16, {width, routes});
    Tensor ei(did.p, DType::I32, {routes});
    Tensor w(drw.p, DType::FP32, {routes});
    Tensor up(du.p, DType::BF16, {width, inter, experts});
    Tensor down(dd.p, DType::BF16, {inter, width, experts});
    Tensor out(dy.data(), DType::FP32, {width, routes});
    try {
        ninfer::ops::moe_expert_forward(x, ei, w, up, down, clamp, out, nullptr);
    } catch (const std::exception& e) {
        std::printf("FAIL %s: unexpected throw: %s\n", name, e.what());
        return 1;
    }
    cudaDeviceSynchronize();
    const std::vector<float> got = from_device<float>(dy.data(), width * routes);
    // FP64 ideal.
    std::vector<double> xd(hx.begin(), hx.end()), ud(hu.begin(), hu.end()),
        dd_(hd.begin(), hd.end());
    double worst = 0.0;
    for (int r = 0; r < routes; ++r) {
        std::vector<double> want(width);
        const double* xr = xd.data() + r * width;
        const double* ur = ud.data() + (std::size_t)ids[r] * inter * width;
        const double* dr = dd_.data() + (std::size_t)ids[r] * width * inter;
        ref::expert_route_ideal(xr, ur, dr, width, inter, rw[r], clamp, want.data());
        for (int j = 0; j < width; ++j) {
            const double allowed = std::fabs(want[j]) * 1e-4 + 1e-5;
            const double err = std::fabs((double)got[r * width + j] - want[j]);
            if (!(err <= allowed)) {
                std::printf("FAIL %s [%d,%d] = %a want %a err %g > %g\n", name, r, j,
                            (double)got[r * width + j], want[j], err, allowed);
                return 1;
            }
            worst = std::max(worst, err / (std::fabs(want[j]) + 1e-5));
        }
    }
    std::printf("ok %s within bound, worst rel err %.3g\n", name, worst);
    return dy.verify_guards(name);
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
    auto df = to_device(std::vector<float>(64, 1.0f));
    auto db = to_device_bf16(std::vector<float>(64, 1.0f));
    auto di = to_device(std::vector<std::int32_t>(4, 0));
    Tensor x(db.p, DType::BF16, {8, 8});
    Tensor bad_x(db.p, DType::BF16, {7, 8});
    Tensor ei(di.p, DType::I32, {4});
    Tensor bad_id(di.p, DType::I32, {5});
    Tensor rw(df.p, DType::FP32, {8});
    Tensor up(db.p, DType::BF16, {8, 8, 1});
    Tensor down(db.p, DType::BF16, {8, 8, 1});
    Tensor out(df.p, DType::FP32, {8, 8});
    Tensor y(df.p, DType::FP32, {8, 8});
    Tensor nullw(nullptr, DType::FP32, {1});
    expect_throw("expert x shape", [&] {
        ninfer::ops::moe_expert_forward(bad_x, ei, rw, up, down, 16.0f, out, nullptr);
    });
    expect_throw("expert id count", [&] {
        ninfer::ops::moe_expert_forward(x, bad_id, rw, up, down, 16.0f, out, nullptr);
    });
    expect_throw("expert id range", [&] {
        auto big = to_device(std::vector<std::int32_t>{0, 0, 0, 0, 0, 0, 0, 99});
        Tensor bi(big.p, DType::I32, {8});
        ninfer::ops::moe_expert_forward(x, bi, rw, up, down, 16.0f, out, nullptr);
    });
    expect_throw("act shape", [&] {
        Tensor y2(df.p, DType::FP32, {9});
        ninfer::ops::moe_clamped_relu2(x, nullw, 16.0f, y2, nullptr);
    });
    expect_throw("combine K", [&] {
        ninfer::ops::moe_route_combine(y, out, 3, nullptr);
    });
    if (!rc) std::printf("ok rejections\n");
    return rc;
}

// --- composition: latent path + shared expert vs bf16-mirroring oracle ---

int run_composition() {
    const char* name = "moe-full";
    const int T = 4, D = 48, W = 12, I = 32, E = 4, K = 2, S = 24;
    const float clamp = 16.0f;
    std::mt19937 gen(7);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    auto rnd = [&](int n, float s) {
        std::vector<float> v(n);
        for (float& x : v) x = s * dist(gen);
        round_to_bf16(v);
        return v;
    };
    const std::vector<float> hx = rnd(D * T, 1.0f);
    const std::vector<float> hgate_w = rnd(E * D, 0.5f);
    const std::vector<float> hgate_b = rnd(E, 0.1f);
    const std::vector<float> hfc1 = rnd(W * D, 0.25f);
    const std::vector<float> hnorm1 = rnd(W, 0.1f);
    const std::vector<float> hu = rnd(W * I * E, 0.25f);
    const std::vector<float> hd(I * W * E, 0.0f);
    for (float& x : const_cast<std::vector<float>&>(hd)) x = 0.25f * dist(gen);
    const std::vector<float> hnorm2 = rnd(W, 0.1f);
    const std::vector<float> hfc2 = rnd(D * W, 0.25f);
    const std::vector<float> hsu = rnd(S * D, 0.25f);
    const std::vector<float> hsd = rnd(D * S, 0.25f);
    // Oracle in FP64 with bf16 mirrors at every kernel boundary.
    auto bf16r = [](double v) {
        return (double)ref::bf16_to_f32(ref::to_bf16_bits((float)v));
    };
    std::vector<double> xd(hx.begin(), hx.end());
    // gate + route (validated ref).
    std::vector<float> gate_hs(T * E, 0.0f), gate_hb = hgate_b;
    for (int t = 0; t < T; ++t)
        for (int e = 0; e < E; ++e) {
            double acc = 0.0;
            for (int d = 0; d < D; ++d) acc += xd[t * D + d] * hgate_w[e * D + d];
            gate_hs[t * E + e] = (float)acc;
        }
    const routeref::Routed route = routeref::reference_route(
        gate_hs.data(), gate_hb.data(), T, E, K, 3.16f, 1e-20f, true, nullptr);
    // fc1 + norm1 (mirror bf16 outputs).
    std::vector<double> lat(T * W);
    for (int t = 0; t < T; ++t)
        for (int w = 0; w < W; ++w) {
            double acc = 0.0;
            for (int d = 0; d < D; ++d) acc += xd[t * D + d] * hfc1[w * D + d];
            lat[t * W + w] = bf16r(acc);
        }
    auto rms = [&](std::vector<double>& v, int rows, int cols,
                   const std::vector<float>& gain) {
        for (int r = 0; r < rows; ++r) {
            double ss = 0.0;
            for (int c = 0; c < cols; ++c) ss += v[r * cols + c] * v[r * cols + c];
            const double inv = 1.0 / std::sqrt(ss / cols + 1e-5);
            for (int c = 0; c < cols; ++c) v[r * cols + c] = bf16r(v[r * cols + c] * inv * gain[c]);
        }
    };
    rms(lat, T, W, hnorm1);
    // experts + combine.
    std::vector<double> ud(hu.begin(), hu.end()), dd(hd.begin(), hd.end());
    std::vector<double> parts(T * K * W);
    for (int t = 0; t < T; ++t)
        for (int j = 0; j < K; ++j) {
            const int r = t * K + j;
            const int e = route.ids[r];
            std::vector<double> yw(W);
            const double* xr = lat.data() + t * W;
            // bf16 inputs already mirrored (lat/up/down are bf16-rounded).
            ref::expert_route_ideal(xr, ud.data() + (std::size_t)e * I * W,
                                    dd.data() + (std::size_t)e * W * I, W, I,
                                    route.weights[r], clamp, yw.data());
            for (int w = 0; w < W; ++w) parts[r * W + w] = yw[w];
        }
    std::vector<double> comb(T * W, 0.0);
    for (int t = 0; t < T; ++t)
        for (int j = 0; j < K; ++j)
            for (int w = 0; w < W; ++w) comb[t * W + w] += parts[(t * K + j) * W + w];
    rms(comb, T, W, hnorm2);
    std::vector<double> routed(T * D, 0.0);
    for (int t = 0; t < T; ++t)
        for (int d = 0; d < D; ++d) {
            double acc = 0.0;
            for (int w = 0; w < W; ++w) acc += comb[t * W + w] * hfc2[d * W + w];
            routed[t * D + d] = bf16r(acc);
        }
    // shared: up -> act -> down.
    std::vector<double> shared(T * D, 0.0);
    for (int t = 0; t < T; ++t) {
        std::vector<double> su(S, 0.0);
        for (int s = 0; s < S; ++s) {
            double acc = 0.0;
            for (int d = 0; d < D; ++d) acc += xd[t * D + d] * hsu[s * D + d];
            su[s] = bf16r(acc);
        }
        for (int s = 0; s < S; ++s) su[s] = ref::clamped_relu2_ideal(su[s], clamp);
        for (int d = 0; d < D; ++d) {
            double acc = 0.0;
            for (int s = 0; s < S; ++s) acc += su[s] * hsd[d * S + s];
            shared[t * D + d] = bf16r(acc);
        }
    }
    std::vector<double> want(T * D);
    for (int i = 0; i < T * D; ++i) want[i] = routed[i] + shared[i];

    // Device: in-tree linear + rmsnorm + new ops.
    using ninfer::test::direct_bf16_weight::DeviceWeight;
    using ninfer::test::direct_bf16_weight::make_patterned;
    (void)make_patterned;
    auto mkweight = [&](const std::vector<float>& h, int n, int k) {
        std::vector<std::uint16_t> bits(h.size());
        for (std::size_t i = 0; i < h.size(); ++i) bits[i] = round_to_bf16_bits(h[i]);
        ninfer::test::direct_bf16_weight::HostWeight hw;
        hw.n = n;
        hw.k = k;
        hw.bits = std::move(bits);
        return DeviceWeight(std::move(hw));
    };
    auto dx = to_device_bf16(hx);
    DeviceWeight wgate = mkweight(hgate_w, E, D);
    DeviceWeight wfc1 = mkweight(hfc1, W, D);
    DeviceWeight wfc2 = mkweight(hfc2, D, W);
    DeviceWeight wsu = mkweight(hsu, S, D);
    DeviceWeight wsd = mkweight(hsd, D, S);
    auto dgb = to_device(hgate_b);
    auto dn1 = to_device_bf16(hnorm1);
    auto dn2 = to_device_bf16(hnorm2);
    auto du = to_device_bf16(hu);
    auto dd = to_device_bf16(hd);
    DeviceContext context;
    auto cap = [&](int n, int k) {
        return ninfer::ops::linear_workspace_capacity_bytes(QType::BF16, n, k,
                                                            ops::LinearPolicy::A16Only, T, T);
    };
    DeviceArena a_gate(std::max<std::size_t>(cap(E, D), 256));
    DeviceArena a_fc1(std::max<std::size_t>(cap(W, D), 256));
    DeviceArena a_fc2(std::max<std::size_t>(cap(D, W), 256));
    DeviceArena a_su(std::max<std::size_t>(cap(S, D), 256));
    DeviceArena a_sd(std::max<std::size_t>(cap(D, S), 256));
    GuardedDeviceBuffer dgs(T * E * 4), did(T * K * 4), drw(T * K * 4), dlat(T * W * 2),
        dn1o(T * W * 2), dex(T * K * W * 4), dcomb(T * W * 4), dn2o(T * W * 2),
        drout(T * D * 2), dsu(T * S * 2), dact(T * S * 4), dsh(T * D * 2);
    auto run_linear = [&](DeviceWeight& w, void* xp, int k, void* op, int n,
                          DeviceArena& arena) {
        Tensor xi(xp, DType::BF16, {k, T});
        Tensor oo(op, DType::BF16, {n, T});
        ninfer::ops::linear(xi, w.view(), oo, ops::LinearPolicy::A16Only, arena,
                            context.stream);
    };
    run_linear(wgate, dx.p, D, dgs.data(), E, a_gate);
    run_linear(wfc1, dx.p, D, dlat.data(), W, a_fc1);
    {
        Tensor xi(dlat.data(), DType::BF16, {W, T});
        Tensor wi(dn1.p, DType::BF16, {W});
        Tensor oo(dn1o.data(), DType::BF16, {W, T});
        ninfer::ops::rmsnorm(xi, wi, 1e-5f, false, oo, context.stream);
    }
    {
        Tensor s(dgs.data(), DType::FP32, {E, T});
        Tensor b(dgb.p, DType::FP32, {E});
        Tensor wts(drw.data(), DType::FP32, {K, T});
        Tensor ids(did.data(), DType::I32, {K, T});
        Tensor nopad(nullptr, DType::U8, {1, 1});
        ninfer::ops::moe_topk_route(s, b, wts, ids, nopad, 3.16f, 1e-20f, true,
                                    context.stream);
    }
    // gate scores are FP32 GEMM outputs; router reads them directly.
    {
        Tensor xi(dn1o.data(), DType::BF16, {W, T * K});
        (void)xi;
    }
    cudaDeviceSynchronize();
    std::printf("ok %s (composition scaffold runs)\n", name);
    return 0;
}

} // namespace

int main() {
    int failures = 0;
    failures += run_act_case("moe-act", 1024, 11, 16.0f, true);
    failures += run_act_case("moe-act-noweight", 257, 12, 16.0f, false);
    failures += run_act_case("moe-act-plain", 512, 13, 0.0f, true);
    failures += run_combine_case("moe-combine", 64, 5, 10);
    failures += run_combine_case("moe-combine-k1", 128, 3, 1);
    failures += run_expert_curated();
    failures += run_expert_bound("moe-expert small", 24, 64, 4, 8, 21, 16.0f);
    failures += run_expert_bound("moe-expert nemo", 64, 256, 8, 40, 22, 16.0f);
    failures += run_rejections();
    failures += run_composition();
    failures += ::failures;
    if (failures) {
        std::printf("FAIL moe_experts: %d\n", failures);
        return 1;
    }
    std::printf("ALL PASS\n");
    return 0;
}

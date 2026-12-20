// GDP long-T prefill validation: the direct kernel is the prefill path on every
// arch (the chunked kernels are compiled out on SM70 by design, and the
// sequential recurrence is also the most exact there). Validates kernel vs
// FP64 oracle across T in {1,2,4,8,15,16,17,64,256} on a grouped-heads
// geometry, a NemoChonk-width H=24 case at T=8, and kernel-vs-kernel
// split-continuity at T=2048 (exact BF16 equality — same operations, same
// order, split mid-sequence).

#include "ninfer/ops/gated_delta_product.h"

#include "core/arena.h"
#include "ops/gdp_ref.h"
#include "ops/op_tester.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

namespace {

using ninfer::DType;
using ninfer::Tensor;
using ninfer::test::from_device;
using ninfer::test::from_device_bf16;
using ninfer::test::GuardedDeviceBuffer;
using ninfer::test::round_to_bf16;
using ninfer::test::to_device;
using ninfer::test::to_device_bf16;

constexpr int kDk = 128;

int run_oracle_case(const char* name, int dv, int hqk, int hv, int nh, int tokens,
                    double tol, std::uint32_t seed) {
    const float scale = 1.0f / std::sqrt(static_cast<float>(kDk));
    std::mt19937 gen(seed);
    std::normal_distribution<float> normal(0.0f, 0.5f);
    std::uniform_real_distribution<float> uniform(0.05f, 0.95f);
    std::uniform_real_distribution<float> decay(-2.0f, 0.25f);
    const std::size_t qn = static_cast<std::size_t>(kDk) * hqk * tokens;
    const std::size_t kn = static_cast<std::size_t>(kDk) * hqk * tokens * nh;
    const std::size_t vn = static_cast<std::size_t>(dv) * hv * tokens * nh;
    std::vector<float> hq(qn), hk(kn), hv_(vn), hg(hv * tokens), hb(hv * tokens * nh),
        hstate(static_cast<std::size_t>(dv) * kDk * hv);
    for (float& x : hq) x = normal(gen);
    for (float& x : hk) x = normal(gen);
    for (float& x : hv_) x = 0.5f * normal(gen);
    for (float& x : hg) x = decay(gen);
    for (float& x : hb) x = uniform(gen);
    for (float& x : hstate) x = 0.02f * normal(gen);
    round_to_bf16(hq);
    round_to_bf16(hk);
    round_to_bf16(hv_);

    auto dq = to_device_bf16(hq);
    auto dk = to_device_bf16(hk);
    auto dvv = to_device_bf16(hv_);
    auto dg = to_device(hg);
    auto db = to_device(hb);
    auto dst = to_device(hstate);
    GuardedDeviceBuffer out(static_cast<std::size_t>(dv) * hv * tokens * 2);
    out.fill(0xfe);
    Tensor q(dq.p, DType::BF16, {kDk, hqk, tokens, 1});
    Tensor k(dk.p, DType::BF16, {kDk, hqk, tokens * nh, 1});
    Tensor v(dvv.p, DType::BF16, {dv, hv, tokens * nh, 1});
    Tensor g(dg.p, DType::FP32, {hv, tokens, 1, 1});
    Tensor beta(db.p, DType::FP32, {hv, tokens * nh, 1, 1});
    Tensor st(dst.p, DType::FP32, {dv, kDk, hv, 1});
    Tensor o(out.data(), DType::BF16, {dv, hv, tokens, 1});
    try {
        ninfer::ops::gated_delta_product(q, k, v, g, beta, scale, true, st, st, o,
                                          ninfer::DeviceExecutionView{nullptr, 80});
    } catch (const std::exception& e) {
        std::printf("FAIL %s: unexpected throw: %s\n", name, e.what());
        return 1;
    }
    cudaDeviceSynchronize();

    ninfer::test::gdp_ref::Inputs in;
    in.dk_head_dim = kDk;
    in.dv_head_dim = dv;
    in.qk_heads = hqk;
    in.value_heads = hv;
    in.tokens = tokens;
    in.num_householder = nh;
    in.head_map = ninfer::GdnHeadMap::Blocked;
    in.q = hq;
    in.k = hk;
    in.v = hv_;
    in.beta = hb;
    in.g = hg;
    in.state = hstate;
    const ninfer::test::gdp_ref::Result ref = ninfer::test::gdp_ref::evaluate(in, scale, true);

    const std::vector<double> got = from_device_bf16(out.data(), ref.out.size());
    double worst = 0.0;
    for (std::size_t i = 0; i < ref.out.size(); ++i) {
        worst = std::max(worst, std::fabs(got[i] - ref.out[i]));
    }
    std::printf("ok %s T=%d worst_out=%.3g (tol %.3g)\n", name, tokens, worst, tol);
    if (!(worst <= tol)) {
        std::printf("FAIL %s: exceeds tolerance\n", name);
        return 1;
    }
    return out.verify_guards((std::string(name) + " out").c_str());
}

int run_split_continuity() {
    // T=2048: whole run vs first-1024 + second-1024-from-snapshot. Identical
    // arithmetic in identical order, so outputs and states must match exactly.
    constexpr int kDv = 64, kHqk = 2, kHv = 2, kNh = 3, kT = 2048, kHalf = 1024;
    const float scale = 1.0f / std::sqrt(static_cast<float>(kDk));
    std::mt19937 gen(4242U);
    std::normal_distribution<float> normal(0.0f, 0.5f);
    std::uniform_real_distribution<float> uniform(0.05f, 0.95f);
    std::uniform_real_distribution<float> decay(-2.0f, 0.25f);
    std::vector<float> hq(kDk * kHqk * kT), hk(kDk * kHqk * kT * kNh),
        hv(kDv * kHv * kT * kNh), hg(kHv * kT), hb(kHv * kT * kNh),
        hstate(kDv * kDk * kHv);
    for (float& x : hq) x = normal(gen);
    for (float& x : hk) x = normal(gen);
    for (float& x : hv) x = 0.5f * normal(gen);
    for (float& x : hg) x = decay(gen);
    for (float& x : hb) x = uniform(gen);
    for (float& x : hstate) x = 0.02f * normal(gen);
    round_to_bf16(hq);
    round_to_bf16(hk);
    round_to_bf16(hv);

    auto run = [&](int t0, int count, const std::vector<float>& init,
                   std::vector<std::uint16_t>& out_words, std::vector<float>& final_state) {
        std::vector<float> qs(hq.begin() + t0 * kDk * kHqk,
                              hq.begin() + (t0 + count) * kDk * kHqk);
        std::vector<float> ks(hk.begin() + t0 * kDk * kHqk * kNh,
                              hk.begin() + (t0 + count) * kDk * kHqk * kNh);
        std::vector<float> vs(hv.begin() + t0 * kDv * kHv * kNh,
                              hv.begin() + (t0 + count) * kDv * kHv * kNh);
        std::vector<float> gs(hg.begin() + t0 * kHv, hg.begin() + (t0 + count) * kHv);
        std::vector<float> bs(hb.begin() + t0 * kHv * kNh,
                              hb.begin() + (t0 + count) * kHv * kNh);
        auto dq = to_device_bf16(qs);
        auto dk = to_device_bf16(ks);
        auto dvv = to_device_bf16(vs);
        auto dg = to_device(gs);
        auto db = to_device(bs);
        auto dst = to_device(init);
        GuardedDeviceBuffer out(count * kDv * kHv * 2);
        Tensor q(dq.p, DType::BF16, {kDk, kHqk, count, 1});
        Tensor k(dk.p, DType::BF16, {kDk, kHqk, count * kNh, 1});
        Tensor v(dvv.p, DType::BF16, {kDv, kHv, count * kNh, 1});
        Tensor g(dg.p, DType::FP32, {kHv, count, 1, 1});
        Tensor beta(db.p, DType::FP32, {kHv, count * kNh, 1, 1});
        Tensor st(dst.p, DType::FP32, {kDv, kDk, kHv, 1});
        Tensor o(out.data(), DType::BF16, {kDv, kHv, count, 1});
        ninfer::ops::gated_delta_product(q, k, v, g, beta, scale, true, st, st, o,
                                          ninfer::DeviceExecutionView{nullptr, 80});
        cudaDeviceSynchronize();
        out_words = from_device<std::uint16_t>(out.data(), count * kDv * kHv);
        final_state = from_device<float>(dst.p, kDv * kDk * kHv);
    };

    std::vector<std::uint16_t> whole_out;
    std::vector<float> whole_state;
    run(0, kT, hstate, whole_out, whole_state);
    std::vector<std::uint16_t> first_out;
    std::vector<float> mid_state;
    run(0, kHalf, hstate, first_out, mid_state);
    std::vector<std::uint16_t> second_out;
    std::vector<float> second_state;
    run(kHalf, kHalf, mid_state, second_out, second_state);

    int failures = 0;
    for (int i = 0; i < kHalf * kDv * kHv; ++i) {
        if (second_out[i] != whole_out[(kHalf * kDv * kHv) + i]) {
            std::printf("FAIL split2048: out tail differs at %d\n", i);
            return 1;
        }
    }
    for (std::size_t i = 0; i < whole_state.size(); ++i) {
        if (second_state[i] != whole_state[i]) {
            std::printf("FAIL split2048: final state differs at %zu\n", i);
            return 1;
        }
    }
    std::printf("ok split2048 tail/state bit-identical\n");
    return failures;
}

} // namespace

int main() {
    if (ninfer::test::cuda_unavailable()) {
        std::printf("SKIP: no CUDA device\n");
        return 77;
    }
    int failures = 0;
    // 15/16/17 straddle the GDN chunked cutoff; GDP stays sequential throughout.
    failures += run_oracle_case("gdp-prefill small", 64, 2, 4, 3, 1, 1e-2, 101);
    failures += run_oracle_case("gdp-prefill small", 64, 2, 4, 3, 2, 1e-2, 102);
    failures += run_oracle_case("gdp-prefill small", 64, 2, 4, 3, 4, 1e-2, 103);
    failures += run_oracle_case("gdp-prefill small", 64, 2, 4, 3, 8, 1e-2, 104);
    failures += run_oracle_case("gdp-prefill small", 64, 2, 4, 3, 15, 1e-2, 105);
    failures += run_oracle_case("gdp-prefill small", 64, 2, 4, 3, 16, 1e-2, 106);
    failures += run_oracle_case("gdp-prefill small", 64, 2, 4, 3, 17, 1e-2, 107);
    failures += run_oracle_case("gdp-prefill small", 64, 2, 4, 3, 64, 2e-2, 108);
    failures += run_oracle_case("gdp-prefill small", 64, 2, 4, 3, 256, 5e-2, 109);
    failures += run_oracle_case("gdp-prefill nemochonk-h24", 64, 24, 24, 3, 8, 1e-2, 110);
    failures += run_split_continuity();
    if (failures == 0) std::printf("ALL PASS\n");
    return failures == 0 ? 0 : 1;
}

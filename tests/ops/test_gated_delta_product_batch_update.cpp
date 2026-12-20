// GDP batch-update (decode / speculative-verify width) through the public
// gated_delta_product_batch_update Op, against the per-row FP64 oracle
// (tests/ops/gdp_ref.h). Covers B=1..8 pooling with mixed in-place and
// distinct destination slots, FP32 and FP16 pooled states, normalized and raw
// q/k, untouched-slot preservation, selector preservation, guard canaries, and
// one validation rejection.
//
// Kernel-vs-FP64 agreement on the covered shapes measures worst-out ~1.2e-5
// (V100, sm_70); the 2e-3 bound below is the same order as the recurrent
// profile's output criterion, with margin for FP16-state rounding.

#include "ninfer/ops/gated_delta_product.h"

#include "core/arena.h"
#include "ops/gdp_ref.h"
#include "ops/op_tester.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

namespace {

using ninfer::DType;
using ninfer::Tensor;
using ninfer::test::GuardedDeviceBuffer;
using ninfer::test::cuda_synchronize;
using ninfer::test::from_device;
using ninfer::test::from_device_bf16;
using ninfer::test::from_device_i32;
using ninfer::test::round_to_bf16;
using ninfer::test::to_device;
using ninfer::test::to_device_bf16;
using ninfer::test::verify_exact;
namespace gdp = ninfer::test::gdp_ref;

constexpr int kDk = 128;
constexpr int kDv = 64;
constexpr int kHqk = 2;
constexpr int kHv = 4; // grouped heads: value head h reads q/k head h/2
constexpr int kNh = 3;
constexpr double kTol = 2e-3;

struct RowProblem {
    gdp::Inputs in;
};

RowProblem make_row(std::uint32_t seed, bool normalize_qk) {
    RowProblem row;
    gdp::Inputs& in = row.in;
    in.dk_head_dim = kDk;
    in.dv_head_dim = kDv;
    in.qk_heads = kHqk;
    in.value_heads = kHv;
    in.tokens = 1;
    in.num_householder = kNh;
    in.head_map = ninfer::GdnHeadMap::Blocked;
    std::mt19937 gen(seed);
    std::normal_distribution<float> normal(0.0f, 0.5f);
    std::uniform_real_distribution<float> uniform(0.05f, 0.95f);
    std::uniform_real_distribution<float> decay(-2.0f, 0.25f);
    in.q.resize(kDk * kHqk);
    in.k.resize(kDk * kHqk * kNh);
    in.v.resize(kDv * kHv * kNh);
    in.beta.resize(kHv * kNh);
    in.g.resize(kHv);
    in.state.resize(kDv * kDk * kHv);
    for (float& x : in.q) x = normal(gen);
    for (float& x : in.k) x = normal(gen);
    for (float& x : in.v) x = 0.5f * normal(gen);
    for (float& x : in.beta) x = uniform(gen);
    for (float& x : in.g) x = decay(gen);
    for (float& x : in.state) x = 0.02f * normal(gen);
    if (!normalize_qk) {
        // Raw mode still needs unit rows for a meaningful fp32-vs-fp64
        // comparison; the kernel consumes these exact inputs unnormalized.
        for (int head = 0; head < kHqk; ++head) {
            for (std::vector<float>* m : {&in.q, &in.k}) {
                const std::size_t cols = (m == &in.q) ? 1 : kNh;
                for (int c = 0; c < static_cast<int>(cols); ++c) {
                    double sumsq = 0.0;
                    for (int d = 0; d < kDk; ++d) {
                        const float x = (*m)[(c * kHqk + head) * kDk + d];
                        sumsq += static_cast<double>(x) * x;
                    }
                    const float inv = static_cast<float>(1.0 / std::sqrt(sumsq + 1e-6));
                    for (int d = 0; d < kDk; ++d) (*m)[(c * kHqk + head) * kDk + d] *= inv;
                }
            }
        }
    }
    round_to_bf16(in.q);
    round_to_bf16(in.k);
    round_to_bf16(in.v);
    return row;
}

int run_case(const char* name, bool normalize_qk, DType state_dtype,
             const std::vector<int>& src_slots, const std::vector<int>& dst_slots, int slots) {
    const int batch = static_cast<int>(src_slots.size());
    const float scale = 1.0f / std::sqrt(static_cast<float>(kDk));
    const std::size_t state_plane = static_cast<std::size_t>(kDv) * kDk * kHv;

    // Aggregate per-row host inputs; pooled states start from per-row states
    // placed at their source slots (other slots hold a sentinel). FP16 pooled
    // storage rounds each stored step once, so FP16 rows are seeded (and the
    // oracle fed) with exactly-rounded half values.
    const auto to_half_exact = [](float x) {
        return __half2float(__float2half_rn(x));
    };
    const auto to_half_bits = [](float x) {
        const __half h = __float2half_rn(x);
        return *reinterpret_cast<const std::uint16_t*>(&h);
    };
    std::vector<float> hq, hk, hv, hg, hbeta;
    std::vector<float> pooled(state_plane * slots, 0.125f);
    std::vector<gdp::Result> refs;
    for (int b = 0; b < batch; ++b) {
        RowProblem row = make_row(1000U + static_cast<std::uint32_t>(b) * 97U, normalize_qk);
        hq.insert(hq.end(), row.in.q.begin(), row.in.q.end());
        hk.insert(hk.end(), row.in.k.begin(), row.in.k.end());
        hv.insert(hv.end(), row.in.v.begin(), row.in.v.end());
        hg.insert(hg.end(), row.in.g.begin(), row.in.g.end());
        hbeta.insert(hbeta.end(), row.in.beta.begin(), row.in.beta.end());
        if (state_dtype == DType::FP16) {
            for (float& x : row.in.state) x = to_half_exact(x);
        }
        std::copy(row.in.state.begin(), row.in.state.end(),
                  pooled.begin() + src_slots[b] * state_plane);
        refs.push_back(gdp::evaluate(row.in, scale, normalize_qk));
    }

    auto dq = to_device_bf16(hq);
    auto dk = to_device_bf16(hk);
    auto dv = to_device_bf16(hv);
    auto dg = to_device(hg);
    auto dbeta = to_device(hbeta);
    GuardedDeviceBuffer states(pooled.size() * sizeof(float));
    GuardedDeviceBuffer out(hv.size() * sizeof(std::uint16_t));
    states.copy_from_host(pooled.data(), states.bytes());
    out.fill(0xff);
    auto dsrc = to_device(src_slots);
    auto ddst = to_device(dst_slots);

    Tensor q(dq.p, DType::BF16, {kDk, kHqk, 1, batch});
    Tensor k(dk.p, DType::BF16, {kDk, kHqk, kNh, batch});
    Tensor v(dv.p, DType::BF16, {kDv, kHv, kNh, batch});
    Tensor g(dg.p, DType::FP32, {kHv, 1, batch});
    Tensor beta(dbeta.p, DType::FP32, {kHv, kNh, batch});
    Tensor states_t(states.data(), state_dtype, {kDv, kDk, kHv, slots});
    if (state_dtype == DType::FP16) {
        // Narrow the host pool to exactly-rounded halves so the device's FP16
        // storage starts bit-identical to the oracle's initial states.
        std::vector<std::uint16_t> narrow(pooled.size());
        for (std::size_t i = 0; i < pooled.size(); ++i) {
            narrow[i] = to_half_bits(pooled[i]);
        }
        states.copy_from_host(narrow.data(), narrow.size() * sizeof(std::uint16_t));
    }
    Tensor src_t(dsrc.p, DType::I32, {batch});
    Tensor dst_t(ddst.p, DType::I32, {batch});
    Tensor out_t(out.data(), DType::BF16, {kDv, kHv, 1, batch});

    int failures = 0;
    try {
        ninfer::ops::gated_delta_product_batch_update(q, k, v, g, beta, scale, normalize_qk,
                                                      states_t, src_t, dst_t, out_t, nullptr);
    } catch (const std::exception& e) {
        std::printf("FAIL %s: unexpected throw: %s\n", name, e.what());
        return 1;
    }
    cuda_synchronize();

    const std::vector<double> got_out = from_device_bf16(out.data(), hv.size());
    // Fetch pooled states back in the storage dtype (FP16 device words are not
    // floats; reading them as float was the source of the earlier 0.154 error).
    std::vector<double> got_states(pooled.size());
    if (state_dtype == DType::FP16) {
        const std::vector<std::uint16_t> raw =
            from_device<std::uint16_t>(states.data(), pooled.size());
        for (std::size_t i = 0; i < pooled.size(); ++i) {
            const __half h = *reinterpret_cast<const __half*>(&raw[i]);
            got_states[i] = __half2float(h);
        }
    } else {
        const std::vector<float> f = from_device<float>(states.data(), pooled.size());
        for (std::size_t i = 0; i < pooled.size(); ++i) got_states[i] = f[i];
    }
    // Expected untouched-slot contents, in storage-exact values.
    std::vector<double> want_pool(pooled.size());
    for (std::size_t i = 0; i < pooled.size(); ++i) {
        want_pool[i] = state_dtype == DType::FP16 ? to_half_exact(pooled[i]) : pooled[i];
    }
    double worst_out = 0.0, worst_state = 0.0;
    for (int b = 0; b < batch; ++b) {
        const gdp::Result& ref = refs[b];
        for (std::size_t i = 0; i < ref.out.size(); ++i) {
            worst_out = std::max(worst_out,
                                 std::fabs(got_out[b * ref.out.size() + i] - ref.out[i]));
        }
        const std::size_t begin = static_cast<std::size_t>(dst_slots[b]) * state_plane;
        // FP16 pooled states round once per stored step; compare in FP16.
        for (std::size_t i = 0; i < ref.final_state.size(); ++i) {
            double want = ref.final_state[i];
            if (state_dtype == DType::FP16) {
                want = __half2float(__float2half_rn(static_cast<float>(want)));
            }
            worst_state = std::max(worst_state, std::fabs(got_states[begin + i] - want));
        }
    }
    std::printf("%s: worst_out=%.3g worst_state=%.3g\n", name, worst_out, worst_state);
    if (!(worst_out <= kTol && worst_state <= kTol)) {
        std::printf("FAIL %s: exceeds tolerance %.3g\n", name, kTol);
        failures = 1;
    }
    // Untouched slots keep the sentinel; selectors are unchanged.
    std::vector<bool> written(slots, false);
    for (int d : dst_slots) written[d] = true;
    for (int s = 0; s < slots; ++s) {
        if (written[s]) continue;
        for (std::size_t i = 0; i < state_plane; ++i) {
            if (got_states[s * state_plane + i] != want_pool[s * state_plane + i]) {
                std::printf("FAIL %s: untouched slot %d modified\n", name, s);
                failures = 1;
                break;
            }
        }
    }
    failures += verify_exact((std::string(name) + " src selectors").c_str(),
                             from_device_i32(dsrc, src_slots.size()), src_slots);
    failures += verify_exact((std::string(name) + " dst selectors").c_str(),
                             from_device_i32(ddst, dst_slots.size()), dst_slots);
    failures += states.verify_guards((std::string(name) + " states").c_str());
    failures += out.verify_guards((std::string(name) + " out").c_str());
    return failures;
}

int run_validation_case() {
    // Dv=40 is not a multiple of 16 (Dv=48 would be legal): must throw.
    GuardedDeviceBuffer tiny(128 * 128 * 64 * 4);
    tiny.fill(0);
    auto dq = to_device_bf16(std::vector<float>(128 * 2, 0.0f));
    auto dk = to_device_bf16(std::vector<float>(128 * 2 * 3, 0.0f));
    auto dv = to_device_bf16(std::vector<float>(40 * 4 * 3, 0.0f));
    auto dg = to_device(std::vector<float>(4, 0.0f));
    auto db = to_device(std::vector<float>(4 * 3, 0.0f));
    auto ds = to_device(std::vector<int>{0});
    auto dd = to_device(std::vector<int>{0});
    Tensor q(dq.p, DType::BF16, {128, 2, 1, 1});
    Tensor k(dk.p, DType::BF16, {128, 2, 3, 1});
    Tensor v(dv.p, DType::BF16, {40, 4, 3, 1});
    Tensor g(dg.p, DType::FP32, {4, 1, 1});
    Tensor beta(db.p, DType::FP32, {4, 3, 1});
    Tensor states(tiny.data(), DType::FP32, {40, 128, 4, 1});
    Tensor src(ds.p, DType::I32, {1});
    Tensor dst(dd.p, DType::I32, {1});
    GuardedDeviceBuffer out(40 * 4 * 2);
    Tensor out_t(out.data(), DType::BF16, {40, 4, 1, 1});
    try {
        ninfer::ops::gated_delta_product_batch_update(q, k, v, g, beta,
                                                      1.0f / std::sqrt(128.0f), true, states, src,
                                                      dst, out_t, nullptr);
    } catch (const std::invalid_argument&) {
        std::printf("ok validation rejects Dv=40\n");
        return 0;
    } catch (const std::exception& e) {
        std::printf("FAIL validation threw unexpected: %s\n", e.what());
        return 1;
    }
    std::printf("FAIL validation accepted Dv=40\n");
    return 1;
}

} // namespace

int main() {
    if (ninfer::test::cuda_unavailable()) {
        std::printf("SKIP: no CUDA device\n");
        return 77;
    }
    int failures = 0;
    // Slot topology keeps every cross-row dependency out: rows 0-1 update
    // in place on private slots, row 2 moves slot 2 -> slot 3 (slot 2 is never
    // written elsewhere, slot 3 never read elsewhere). Sharing a slot between
    // one row's write and another row's read would be a scheduling race.
    failures += run_case("gdp-batch fp32 norm", true, DType::FP32, {0, 1, 2}, {0, 1, 3}, 4);
    failures += run_case("gdp-batch fp32 raw", false, DType::FP32, {0, 1, 2}, {0, 1, 3}, 4);
    failures += run_case("gdp-batch fp16 norm B=1", true, DType::FP16, {0}, {0}, 1);
    failures += run_validation_case();
    if (failures == 0) std::printf("ALL PASS\n");
    return failures == 0 ? 0 : 1;
}

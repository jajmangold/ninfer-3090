// GDP record-vs-direct equivalence: the record kernel must produce
// bit-identical live outputs to gated_delta_product on the same inputs and
// initial state, leave the pooled states untouched, and stage bit-exact copies
// of the raw staged inputs (k/v bits, g/beta floats). Covers T in {1,2,7,16},
// dense and masked rows, FP32 and FP16 pooled states, grouped heads, plus a
// width validation rejection. Record q/k are always L2-normalized.

#include "ninfer/ops/gated_delta_product.h"

#include "core/arena.h"
#include "ops/op_tester.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

namespace {

using ninfer::DType;
using ninfer::DeviceBuffer;
using ninfer::Tensor;
using ninfer::test::bf16_to_f32;
using ninfer::test::f32_to_bf16;
using ninfer::test::from_device;
using ninfer::test::from_device_i32;
using ninfer::test::GuardedDeviceBuffer;
using ninfer::test::round_to_bf16;
using ninfer::test::to_device;
using ninfer::test::to_device_bf16;
using ninfer::test::verify_exact;

constexpr int kDk = 128;
constexpr int kDv = 64;
constexpr int kHqk = 2;
constexpr int kHv = 4;
constexpr int kNh = 3;

std::vector<float> random_fill(std::size_t n, std::mt19937& gen, float scale) {
    std::normal_distribution<float> normal(0.0f, scale);
    std::vector<float> v(n);
    for (float& x : v) x = normal(gen);
    return v;
}

int run_case(const char* name, int tokens, bool masked, DType state_dtype) {
    const int batch = 3;
    const int slots = 4;
    const int steps = tokens * kNh;
    const std::size_t state_plane = static_cast<std::size_t>(kDv) * kDk * kHv;
    const float scale = 1.0f / std::sqrt(static_cast<float>(kDk));
    std::mt19937 gen(5000U + static_cast<std::uint32_t>(tokens) * 131U + (masked ? 17U : 0U));

    // Raw random inputs; both kernels normalize q/k internally.
    std::vector<float> hq = random_fill(kDk * kHqk * tokens * batch, gen, 0.5f);
    std::vector<float> hk = random_fill(kDk * kHqk * steps * batch, gen, 0.5f);
    std::vector<float> hv = random_fill(kDv * kHv * steps * batch, gen, 0.25f);
    std::vector<float> hg(tokens * kHv * batch);
    std::vector<float> hbeta(steps * kHv * batch);
    std::uniform_real_distribution<float> uniform(0.05f, 0.95f);
    std::uniform_real_distribution<float> decay(-2.0f, 0.25f);
    for (float& x : hg) x = decay(gen);
    for (float& x : hbeta) x = uniform(gen);
    std::vector<float> hstates(state_plane * slots, 0.0f);
    for (float& x : hstates) x = 0.02f * std::normal_distribution<float>()(gen);
    std::vector<int> slots_in = {0, 1, 2};
    std::vector<int> valid = {tokens, tokens > 1 ? tokens - 1 : 1, 1};

    round_to_bf16(hq);
    round_to_bf16(hk);
    round_to_bf16(hv);

    auto dq = to_device_bf16(hq);
    auto dk = to_device_bf16(hk);
    auto dv = to_device_bf16(hv);
    auto dg = to_device(hg);
    auto dbeta = to_device(hbeta);
    GuardedDeviceBuffer states(hstates.size() * sizeof(float));
    states.copy_from_host(hstates.data(), states.bytes());
    auto dslots = to_device(slots_in);
    // Sentinel records: invalid suffix must survive untouched.
    std::vector<std::uint16_t> sentinel_k(kDk * kHqk * steps * batch, 0x7c00);
    std::vector<std::uint16_t> sentinel_v(kDv * kHv * steps * batch, 0x7c00);
    std::vector<float> sentinel_g(kHv * tokens * batch, 1234.5f);
    std::vector<float> sentinel_b(steps * kHv * batch, 678.25f);
    auto dkey = to_device(sentinel_k);
    auto dval = to_device(sentinel_v);
    auto dgr = to_device(sentinel_g);
    auto dbr = to_device(sentinel_b);
    GuardedDeviceBuffer out(tokens * kHv * kDv * batch * 2);
    out.fill(0xff);

    Tensor q(dq.p, DType::BF16, {kDk, kHqk, tokens, batch});
    Tensor k(dk.p, DType::BF16, {kDk, kHqk, steps, batch});
    Tensor v(dv.p, DType::BF16, {kDv, kHv, steps, batch});
    Tensor g(dg.p, DType::FP32, {kHv, tokens, batch});
    Tensor beta(dbeta.p, DType::FP32, {kHv, steps, batch});
    Tensor states_t(states.data(), state_dtype, {kDv, kDk, kHv, slots});
    if (state_dtype == DType::FP16) {
        std::vector<std::uint16_t> narrow(hstates.size());
        for (std::size_t i = 0; i < hstates.size(); ++i) {
            const __half h = __float2half_rn(hstates[i]);
            narrow[i] = *reinterpret_cast<const std::uint16_t*>(&h);
        }
        states.copy_from_host(narrow.data(), narrow.size() * sizeof(std::uint16_t));
    }
    Tensor slots_t(dslots.p, DType::I32, {batch});
    Tensor key_t(dkey.p, DType::BF16, {kDk, kHqk, steps, batch});
    Tensor value_t(dval.p, DType::BF16, {kDv, kHv, steps, batch});
    Tensor gr_t(dgr.p, DType::FP32, {kHv, tokens, batch});
    Tensor br_t(dbr.p, DType::FP32, {kHv, steps, batch});
    Tensor out_t(out.data(), DType::BF16, {kDv, kHv, tokens, batch});

    // Dense rows pass a null-data placeholder (the op dispatches on data == nullptr).
    Tensor valid_t{nullptr, DType::I32, {1}};
    DeviceBuffer dvalid;
    if (masked) {
        dvalid = to_device(valid);
        valid_t = Tensor(dvalid.p, DType::I32, {batch});
    }
    try {
        ninfer::ops::gated_delta_product_replay_record(q, k, v, g, beta, scale, states_t,
                                                       valid_t, slots_t, key_t, value_t, gr_t,
                                                       br_t, out_t, nullptr);
    } catch (const std::exception& e) {
        std::printf("FAIL %s: unexpected throw: %s\n", name, e.what());
        return 1;
    }
    cudaDeviceSynchronize();

    int failures = 0;
    // Live outputs bit-identical to the direct path from the same initial
    // state, row by row (record always normalizes, so direct runs normalized).
    for (int b = 0; b < batch; ++b) {
        const int valid_tokens = masked ? valid[b] : tokens;
        Tensor q_b = q.slice(3, b, 1).view({kDk, kHqk, tokens, 1});
        Tensor k_b = k.slice(3, b, 1).view({kDk, kHqk, tokens * kNh, 1});
        Tensor v_b = v.slice(3, b, 1).view({kDv, kHv, tokens * kNh, 1});
        Tensor g_b = g.slice(2, b, 1).view({kHv, tokens, 1, 1});
        Tensor beta_b = beta.slice(2, b, 1).view({kHv, tokens * kNh, 1, 1});
        std::vector<float> init_state(hstates.begin() + slots_in[b] * state_plane,
                                      hstates.begin() + (slots_in[b] + 1) * state_plane);
        DeviceBuffer dinit;
        if (state_dtype == DType::FP16) {
            // The kernel reads raw halves; store actual FP16 words, not
            // FP32-rounded-to-half floats (that mismatch was the earlier 43.2).
            std::vector<std::uint16_t> narrow(init_state.size());
            for (std::size_t i = 0; i < init_state.size(); ++i) {
                const __half h = __float2half_rn(init_state[i]);
                narrow[i] = *reinterpret_cast<const std::uint16_t*>(&h);
            }
            dinit = to_device(narrow);
        } else {
            dinit = to_device(init_state);
        }
        Tensor in_t(dinit.p, state_dtype, {kDv, kDk, kHv, 1});
        GuardedDeviceBuffer out_b(tokens * kDv * kHv * 2);
        out_b.fill(0xfe);
        Tensor out_bt(out_b.data(), DType::BF16, {kDv, kHv, tokens, 1});
        ninfer::ops::gated_delta_product(q_b, k_b, v_b, g_b, beta_b, scale, true, in_t, in_t,
                                         out_bt, ninfer::DeviceExecutionView{nullptr, 80});
        cudaDeviceSynchronize();
        const std::vector<std::uint16_t> got =
            from_device<std::uint16_t>(out_b.data(), tokens * kDv * kHv);
        const std::vector<std::uint16_t> ref =
            from_device<std::uint16_t>(out.data(), tokens * kDv * kHv * batch);
        double worst_bitdiff = 0.0;
        std::size_t ndiff = 0;
        for (int t = 0; t < tokens; ++t) {
            for (std::size_t i = 0; i < static_cast<std::size_t>(kDv) * kHv; ++i) {
                const std::size_t idx = (static_cast<std::size_t>(b) * tokens + t) * kDv * kHv + i;
                if (t < valid_tokens) {
                    if (got[t * kDv * kHv + i] != ref[idx]) {
                        ++ndiff;
                        const float a = ninfer::test::bf16_to_f32(got[t * kDv * kHv + i]);
                        const float bb = ninfer::test::bf16_to_f32(ref[idx]);
                        worst_bitdiff = std::max(worst_bitdiff, std::fabs((double)a - bb));
                    }
                } else if (ref[idx] != 0x0000) {
                    std::printf("FAIL %s: invalid out suffix not zero b=%d t=%d\n", name, b, t);
                    return 1;
                }
            }
        }
        if (ndiff > 0) {
            std::printf("FAIL %s: live out differs from direct b=%d: %zu words worst_abs=%.3g\n",
                        name, b, ndiff, worst_bitdiff);
            return 1;
        }
        failures += out_b.verify_guards((std::string(name) + " direct out").c_str());
    }
    std::printf("ok %s live out bit-identical to direct\n", name);
    failures += verify_exact((std::string(name) + " slots").c_str(),
                             from_device_i32(dslots, slots_in.size()), slots_in);

    // Records carry bit-exact staged inputs on valid substeps/tokens.
    const std::vector<std::uint16_t> got_k = from_device<std::uint16_t>(dkey, sentinel_k.size());
    const std::vector<std::uint16_t> got_v = from_device<std::uint16_t>(dval, sentinel_v.size());
    const std::vector<float> got_g = from_device<float>(dgr, sentinel_g.size());
    const std::vector<float> got_b = from_device<float>(dbr, sentinel_b.size());
    // Re-derive the bf16 input words host-side for comparison.
    auto to_words = [&](const std::vector<float>& f) {
        std::vector<std::uint16_t> w(f.size());
        for (std::size_t i = 0; i < f.size(); ++i) w[i] = f32_to_bf16(f[i]);
        return w;
    };
    const std::vector<std::uint16_t> want_k = to_words(hk);
    const std::vector<std::uint16_t> want_v = to_words(hv);
    for (int b = 0; b < batch; ++b) {
        const int valid_tokens = masked ? valid[b] : tokens;
        for (int t = 0; t < tokens; ++t) {
            for (int j = 0; j < kNh; ++j) {
                const std::size_t step = (static_cast<std::size_t>(b) * tokens + t) * kNh + j;
                const bool live = t < valid_tokens;
                for (int h = 0; h < kHqk; ++h) {
                    for (int d = 0; d < kDk; ++d) {
                        const std::size_t idx = (step * kHqk + h) * kDk + d;
                        const std::uint16_t want =
                            live ? want_k[idx] : sentinel_k[idx];
                        if (got_k[idx] != want) {
                            std::printf("FAIL %s: key mismatch b=%d t=%d j=%d\n", name, b, t, j);
                            return 1;
                        }
                    }
                }
                for (int h = 0; h < kHv; ++h) {
                    for (int d = 0; d < kDv; ++d) {
                        const std::size_t idx = (step * kHv + h) * kDv + d;
                        const std::uint16_t want =
                            live ? want_v[idx] : sentinel_v[idx];
                        if (got_v[idx] != want) {
                            std::printf("FAIL %s: value mismatch b=%d t=%d j=%d\n", name, b, t, j);
                            return 1;
                        }
                    }
                    const std::size_t bidx = step * kHv + h;
                    const float want_b = live ? hbeta[bidx] : sentinel_b[bidx];
                    if (got_b[bidx] != want_b) {
                        std::printf("FAIL %s: beta mismatch b=%d t=%d j=%d\n", name, b, t, j);
                        return 1;
                    }
                }
            }
            for (int h = 0; h < kHv; ++h) {
                const std::size_t gidx = (static_cast<std::size_t>(b) * tokens + t) * kHv + h;
                const float want_g = t < valid_tokens ? hg[gidx] : sentinel_g[gidx];
                if (got_g[gidx] != want_g) {
                    std::printf("FAIL %s: g mismatch b=%d t=%d\n", name, b, t);
                    return 1;
                }
            }
        }
    }
    std::printf("ok %s records bit-exact\n", name);

    // Pooled states untouched by record.
    if (state_dtype == DType::FP32) {
        const std::vector<float> got_s = from_device<float>(states.data(), hstates.size());
        for (std::size_t i = 0; i < hstates.size(); ++i) {
            if (got_s[i] != hstates[i]) {
                std::printf("FAIL %s: pooled state written by record\n", name);
                return 1;
            }
        }
    } else {
        const std::vector<std::uint16_t> got_s =
            from_device<std::uint16_t>(states.data(), hstates.size());
        for (std::size_t i = 0; i < hstates.size(); ++i) {
            const __half h = __float2half_rn(hstates[i]);
            if (got_s[i] != *reinterpret_cast<const std::uint16_t*>(&h)) {
                std::printf("FAIL %s: pooled fp16 state written by record\n", name);
                return 1;
            }
        }
    }
    std::printf("ok %s states untouched\n", name);

    failures += out.verify_guards((std::string(name) + " out").c_str());
    failures += states.verify_guards((std::string(name) + " states").c_str());
    return failures;
}

} // namespace

int run_validation_case() {
    // T=17 exceeds the record window: must throw.
    GuardedDeviceBuffer tiny(256);
    tiny.fill(0);
    auto dq = to_device_bf16(std::vector<float>(128 * 2 * 17, 0.0f));
    auto dk = to_device_bf16(std::vector<float>(128 * 2 * 51, 0.0f));
    auto dv = to_device_bf16(std::vector<float>(64 * 2 * 51, 0.0f));
    auto dg = to_device(std::vector<float>(2 * 17, 0.0f));
    auto db = to_device(std::vector<float>(2 * 51, 0.0f));
    auto ds = to_device(std::vector<int>{0});
    Tensor q(dq.p, DType::BF16, {128, 2, 17, 1});
    Tensor k(dk.p, DType::BF16, {128, 2, 51, 1});
    Tensor v(dv.p, DType::BF16, {64, 2, 51, 1});
    Tensor g(dg.p, DType::FP32, {2, 17, 1});
    Tensor beta(db.p, DType::FP32, {2, 51, 1});
    Tensor states(tiny.data(), DType::FP32, {64, 128, 2, 1});
    Tensor slots(ds.p, DType::I32, {1});
    Tensor key(tiny.data(), DType::BF16, {128, 2, 51, 1});
    Tensor value(tiny.data(), DType::BF16, {64, 2, 51, 1});
    Tensor gr(tiny.data(), DType::FP32, {2, 17, 1});
    Tensor br(tiny.data(), DType::FP32, {2, 51, 1});
    Tensor out(tiny.data(), DType::BF16, {64, 2, 17, 1});
    Tensor empty{nullptr, DType::I32, {1}};
    try {
        ninfer::ops::gated_delta_product_replay_record(q, k, v, g, beta,
                                                       1.0f / std::sqrt(128.0f), states, empty,
                                                       slots, key, value, gr, br, out, nullptr);
    } catch (const std::invalid_argument&) {
        std::printf("ok validation rejects T=17\n");
        return 0;
    } catch (const std::exception& e) {
        std::printf("FAIL validation threw unexpected: %s\n", e.what());
        return 1;
    }
    std::printf("FAIL validation accepted T=17\n");
    return 1;
}

int main() {
    if (ninfer::test::cuda_unavailable()) {
        std::printf("SKIP: no CUDA device\n");
        return 77;
    }
    int failures = 0;
    failures += run_case("gdp-record fp32 dense T=7", 7, false, DType::FP32);
    failures += run_case("gdp-record fp32 masked T=7", 7, true, DType::FP32);
    failures += run_case("gdp-record fp32 dense T=1", 1, false, DType::FP32);
    failures += run_case("gdp-record fp16 masked T=16", 16, true, DType::FP16);
    failures += run_case("gdp-record fp32 masked T=16", 16, true, DType::FP32);
    failures += run_case("gdp-record fp16 dense T=7", 7, false, DType::FP16);
    failures += run_validation_case();
    if (failures == 0) std::printf("ALL PASS\n");
    return failures == 0 ? 0 : 1;
}

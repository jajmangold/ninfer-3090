// Written for NInfer-3090.
// moe_situ_experts' MXFP4 (relu2) variant (#77 S3) against the FP64 oracle of nemochonk_moe_ref.h.
// Contract (fixed in the red commit, before any kernel): the bank carries four MXFP4 planes
// (SituExpertBank::mxfp4_w1/mxfp4_w1_scales/mxfp4_w2/mxfp4_w2_scales, format QType::MXFP4), hidden is the
// moe_latent width, one up projection W1 [I, H] per expert, a = (max(0, min(W1 z, 16)))^2, y = W2 a [H],
// out = sum_s weights[s] * y_s in slot order (or the y_s themselves, [H, k*T], with weights null).
// FP32 activations and accumulation; E2M1 low-nibble-first pairs, one UE8M0 byte per 32 values ×2^(byte-127).
//
// Criterion (fixed in the red commit, D-019's bar carried over unchanged): |err| <= 1e-5 * max|out| against
// the FP64 oracle; two runs bit-identical; every column of a T-column call bit-identical to its own T = 1
// call. Cases: NemoChonk geometry E16 H768 I4096 with T ∈ {1, 3, 16}, k = 10, per-block scale draws from
// {62, 90, 103, 104, 125}; a uniform-byte sweep e = 62..127 at minimal geometry (E2 H32 I32 T1 k1, z gained
// by 2^(122-e) so the scaled bar measures decode, not FP32 flush-to-zero — chonk D-022's construction);
// one full-geometry low-byte case (e = 62); the weights == null entries route; refusals (null scale plane,
// multipliers set, H % 32 != 0, empty bank).

#include "ninfer/ops/moe_situ.h"

#include "core/arena.h"
#include "ops/nemochonk_moe_ref.h"
#include "ops/op_tester.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

namespace t   = ninfer::test;
namespace ref = ninfer::test::nemochonk_ref;
using ninfer::DType;
using ninfer::Tensor;
using Vec = std::vector<double>;

int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
        ++failures;
    }
}

// One matrix bank's packed codes [E, rows, cols/2] and scales [E, rows, cols/32]. Legacy mode draws each
// block's scale byte from {62, 90, 103, 104, 125} (checkpoint range 62..125 straddling the FP16 window edge
// 104, D-017); uniform mode (uniform_byte != 0) pins every block to that byte.
struct MxBankHost {
    std::vector<std::uint8_t> codes, scales;
};

MxBankHost make_mxbank(int E, int rows, int cols, std::mt19937& rng, int uniform_byte = 0) {
    static constexpr int kDraws[5] = {62, 90, 103, 104, 125};
    MxBankHost m;
    m.codes.resize(static_cast<std::size_t>(E) * rows * (cols / 2));
    m.scales.resize(static_cast<std::size_t>(E) * rows * (cols / 32));
    for (std::size_t r = 0; r < static_cast<std::size_t>(E) * rows; ++r) {
        for (int g = 0; g < cols / 32; ++g) {
            m.scales[r * (cols / 32) + g] =
                static_cast<std::uint8_t>(uniform_byte != 0 ? uniform_byte : kDraws[rng() % 5]);
            for (int i = g * 32; i < g * 32 + 32; i += 2) {
                const int lo = static_cast<int>(rng() % 16), hi = static_cast<int>(rng() % 16);
                m.codes[r * (cols / 2) + i / 2] = static_cast<std::uint8_t>(lo | (hi << 4));
            }
        }
    }
    return m;
}

struct CaseData {
    MxBankHost w1, w2;
    std::vector<float> z, wts;
    std::vector<int> ids;
};

// One rng stream, consumed in chonk's order: w1, w2, z, weights, ids (k distinct experts per token).
CaseData make_case(int E, int H, int I, int T, int k, std::uint32_t seed, int uniform_byte = 0) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> d(-1.0F, 1.0F);
    CaseData c;
    c.w1 = make_mxbank(E, I, H, rng, uniform_byte);
    c.w2 = make_mxbank(E, H, I, rng, uniform_byte);
    // Uniform-byte cases gain z by an exact power of two (2^(122-e)): at e = 62 with plain z the relu2
    // accumulators underflow FP32 and the case would measure flush-to-zero, not decode. The gain keeps the
    // accumulator/clamp regime identical at every byte; the scaled bar divides the uniform rescale out.
    const float amp = uniform_byte != 0 ? std::ldexp(1.0F, 122 - uniform_byte) : 1.0F;
    c.z.resize(static_cast<std::size_t>(T) * H);
    for (auto& v : c.z) { v = d(rng) * amp; }
    c.wts.resize(static_cast<std::size_t>(T) * k);
    for (auto& v : c.wts) { v = 0.1F + 0.9F * (d(rng) * 0.5F + 0.5F); }
    c.ids.resize(static_cast<std::size_t>(T) * k);
    for (int tt = 0; tt < T; ++tt) {
        std::vector<int> perm(E);
        for (int i = 0; i < E; ++i) { perm[i] = i; }
        std::shuffle(perm.begin(), perm.end(), rng);
        for (int s = 0; s < k; ++s) { c.ids[static_cast<std::size_t>(tt) * k + s] = perm[s]; }
    }
    return c;
}

// The device side of one case: bank planes, z, ids, weights, out, and the arena they run in.
struct RunCase {
    ninfer::ops::SituExpertBank bank;
    ninfer::DeviceBuffer w1, w1s, w2, w2s, dz, did, dw, dout;
    int E = 0, H = 0, I = 0, T = 0, k = 0;

    explicit RunCase(const CaseData& c, int experts, int hidden, int inter, int cols, int top_k, bool with_weights = true)
        : E(experts), H(hidden), I(inter), T(cols), k(top_k) {
        w1  = t::to_device(c.w1.codes);
        w1s = t::to_device(c.w1.scales);
        w2  = t::to_device(c.w2.codes);
        w2s = t::to_device(c.w2.scales);
        dz  = t::to_device(c.z);
        did = t::to_device_i32(c.ids);
        dw  = with_weights ? t::to_device(c.wts) : ninfer::DeviceBuffer();
        dout = ninfer::DeviceBuffer(static_cast<std::size_t>(H) * (with_weights ? T : T * k) * 4);
        bank.format            = ninfer::QType::MXFP4;
        bank.mxfp4_w1          = static_cast<const std::uint8_t*>(w1.p);
        bank.mxfp4_w1_scales   = static_cast<const std::uint8_t*>(w1s.p);
        bank.mxfp4_w2          = static_cast<const std::uint8_t*>(w2.p);
        bank.mxfp4_w2_scales   = static_cast<const std::uint8_t*>(w2s.p);
        bank.experts           = E;
        bank.hidden            = H;
        bank.intermediate      = I;
    }

    std::vector<float> run(bool with_weights = true) {
        const Tensor tz = Tensor(dz.p, DType::FP32, {H, T});
        const Tensor tids = Tensor(did.p, DType::I32, {k, T});
        const Tensor tw = Tensor(dw.p, DType::FP32, {k, T});
        Tensor tout = Tensor(dout.p, DType::FP32, {H, with_weights ? T : T * k});
        ninfer::DeviceArena arena(ninfer::ops::moe_situ_experts_workspace_bytes(bank, static_cast<std::int64_t>(T) * k) + 4096);
        ninfer::ops::moe_situ_experts(bank, tz, tids, with_weights ? &tw : nullptr, 4.0F, 25.0F, arena, tout, nullptr);
        t::cuda_synchronize();
        return t::from_device<float>(dout, static_cast<std::size_t>(H) * (with_weights ? T : T * k));
    }
};

double scaled_error(const std::vector<float>& got, const Vec& want, double& scale_out) {
    double scale = 0;
    for (double v : want) { scale = std::max(scale, std::fabs(v)); }
    scale_out = scale;
    if (got.size() != want.size()) { return 1e30; }
    double worst = 0;
    for (std::size_t i = 0; i < want.size(); ++i) {
        if (!std::isfinite(got[i])) { return 1e30; }
        worst = std::max(worst, std::fabs(static_cast<double>(got[i]) - want[i]));
    }
    return scale > 0 ? worst / scale : worst;
}

bool bit_equal(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0);
}

// One weighted case against the oracle, with its two-runs bit-identity; returns the first run's output.
std::vector<float> run_weighted(const std::string& name, const CaseData& c, int E, int H, int I, int T, int k) {
    RunCase rc(c, E, H, I, T, k);
    check(rc.bank.mxfp4(), name + ": bank.mxfp4() predicate");
    const Vec want = ref::relu2_moe(c.w1.codes, c.w1.scales, c.w2.codes, c.w2.scales, E, H, I, c.z, c.ids, &c.wts, T, k);
    const std::vector<float> got0 = rc.run(), got1 = rc.run();
    double scale = 0;
    const double worst = scaled_error(got0, want, scale);
    std::printf("%-52s max scaled error %.3e (out scale %.3e)\n", name.c_str(), worst, scale);
    check(worst <= 1e-5, name + ": outside 1e-5 * max|out|");
    check(bit_equal(got0, got1), name + ": two runs differ");
    return got0;
}

void test_full_geometry() {
    const int E = 16, H = 768, I = 4096, k = 10;
    std::vector<float> t16_out;
    for (const int T : {1, 3, 16}) {
        const std::string name = "full-geom E16 H768 I4096 T" + std::to_string(T) + " k10";
        const CaseData c = make_case(E, H, I, T, k, static_cast<std::uint32_t>(T == 1 ? 4 : T == 3 ? 3 : 43));
        const std::vector<float> got = run_weighted(name, c, E, H, I, T, k);
        if (T == 16) { t16_out = got; }
    }
    // Per-column T1 == T16 bit-identity over the T16 case's own data (chonk seeds: T16 seed 43 above).
    {
        const int T = 16;
        const CaseData c = make_case(E, H, I, T, k, 43);
        bool same = t16_out.size() == static_cast<std::size_t>(H) * T;
        for (int col = 0; col < T && same; ++col) {
            CaseData one = c; // same bank planes; only this column's z/ids/weights below
            one.z.assign(c.z.begin() + static_cast<std::size_t>(col) * H, c.z.begin() + static_cast<std::size_t>(col + 1) * H);
            one.ids.assign(c.ids.begin() + static_cast<std::size_t>(col) * k, c.ids.begin() + static_cast<std::size_t>(col + 1) * k);
            one.wts.assign(c.wts.begin() + static_cast<std::size_t>(col) * k, c.wts.begin() + static_cast<std::size_t>(col + 1) * k);
            RunCase r1(one, E, H, I, 1, k);
            const std::vector<float> col_out = r1.run();
            same = same && std::memcmp(col_out.data(), t16_out.data() + static_cast<std::size_t>(col) * H, H * sizeof(float)) == 0;
        }
        check(same, "full-geom T16: a column differs from its own T=1 call");
        std::printf("%-52s every column bit-exact with T = 1\n", "full-geom T16 columns");
    }
    // The checkpoint-minimum byte at full geometry (uniform e = 62, z gained; D-017's flush regime is FP16-only).
    {
        const CaseData c = make_case(E, H, I, 3, k, 42, 62);
        run_weighted("full-geom lowbyte E16 H768 I4096 T3 k10 e62", c, E, H, I, 3, k);
    }
}

void test_sweep() {
    for (int e = 62; e <= 127; ++e) {
        const std::string name = "sweep e=" + std::to_string(e) + " E2 H32 I32 T1 k1";
        const CaseData c = make_case(2, 32, 32, 1, 1, static_cast<std::uint32_t>(1000 + e), e);
        run_weighted(name, c, 2, 32, 32, 1, 1);
    }
}

void test_unweighted() {
    const int E = 4, H = 64, I = 128, T = 3, k = 2;
    const CaseData c = make_case(E, H, I, T, k, 7);
    RunCase rc(c, E, H, I, T, k, /*with_weights=*/false);
    const Vec want = ref::relu2_moe(c.w1.codes, c.w1.scales, c.w2.codes, c.w2.scales, E, H, I, c.z, c.ids, nullptr, T, k);
    const std::vector<float> got = rc.run(/*with_weights=*/false);
    double scale = 0;
    const double worst = scaled_error(got, want, scale);
    std::printf("%-52s max scaled error %.3e (out scale %.3e)\n", "weights==null E4 H64 I128 T3 k2", worst, scale);
    check(worst <= 1e-5, "weights==null: outside 1e-5 * max|out|");
}

void test_refusals() {
    const int E = 2, H = 32, I = 32, T = 1, k = 1;
    const CaseData c = make_case(E, H, I, T, k, 9);
    RunCase rc(c, E, H, I, T, k);
    ninfer::DeviceBuffer dummy(64);
    const auto refuses = [&](const ninfer::ops::SituExpertBank& bad, const std::string& what) {
        bool refused = false;
        try {
            ninfer::DeviceArena arena(4096);
            const Tensor tz = Tensor(rc.dz.p, DType::FP32, {H, T});
            const Tensor tids = Tensor(rc.did.p, DType::I32, {k, T});
            const Tensor tw = Tensor(rc.dw.p, DType::FP32, {k, T});
            Tensor tout = Tensor(rc.dout.p, DType::FP32, {bad.hidden > 0 ? bad.hidden : H, T});
            ninfer::ops::moe_situ_experts(bad, tz, tids, &tw, 4.0F, 25.0F, arena, tout, nullptr);
        } catch (const std::invalid_argument&) {
            refused = true;
        }
        check(refused, "refusal: " + what + " was accepted");
    };
    {
        auto bad = rc.bank;
        bad.mxfp4_w1_scales = nullptr;
        refuses(bad, "null scale plane");
    }
    {
        auto bad = rc.bank;
        bad.gate_up_scale = static_cast<const float*>(dummy.p);
        refuses(bad, "gate_up multiplier set");
    }
    {
        auto bad = rc.bank;
        bad.down_scale = static_cast<const float*>(dummy.p);
        refuses(bad, "down multiplier set");
    }
    {
        auto bad = rc.bank;
        bad.hidden = H + 16; // 48: not a multiple of 32
        refuses(bad, "H % 32 != 0");
    }
    {
        auto bad = rc.bank;
        bad.experts = 0;
        refuses(bad, "empty bank (experts == 0)");
    }
}

} // namespace

int main() {
    if (t::cuda_unavailable()) {
        std::printf("SKIP: no CUDA device\n");
        return 77;
    }
    {
        cudaDeviceProp prop{};
        int dev = 0;
        cudaGetDevice(&dev);
        if (cudaGetDeviceProperties(&prop, dev) == cudaSuccess) {
            std::printf("device: %s (visible index %d)\n", prop.name, dev);
        }
    }
    test_full_geometry();
    test_sweep();
    test_unweighted();
    test_refusals();
    std::printf("%s (%d failures)\n", failures != 0 ? "FAIL" : "ALL PASS", failures);
    return failures != 0 ? 1 : 0;
}

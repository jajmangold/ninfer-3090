// FP8 blockwise (E4M3 + UE8M0, block 32) quantize/dequantize validation on
// V100: format goldens from V100 probes, kernel-vs-reference bit-exactness,
// error bounds, and validation rejections.
#include "ninfer/ops/fp8_blockwise.h"

#include "ops/fp8_block_ref.h"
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
using ninfer::test::from_device_bf16;
using ninfer::test::GuardedDeviceBuffer;
using ninfer::test::round_to_bf16;
using ninfer::test::to_device;
using ninfer::test::to_device_bf16;
namespace ref = ninfer::test::fp8_block_ref;

int failures = 0;

#define CHECK(cond, ...)                                                     \
    do {                                                                     \
        if (!(cond)) {                                                       \
            std::printf("FAIL " __VA_ARGS__);                                \
            std::printf("\n");                                               \
            ++failures;                                                      \
        }                                                                    \
    } while (0)

// --- format goldens (pinned by /tmp/fp8_probe.cu + /tmp/fp8_tie.cu on V100)

void test_e4m3_goldens() {
    const std::pair<unsigned, double> decodes[] = {
        {0x00, 0.0}, {0x01, 0x1p-9}, {0x07, 0.013671875}, {0x08, 0x1p-6},
        {0x38, 1.0}, {0x3C, 1.5}, {0x40, 2.0}, {0x77, 240.0}, {0x7A, 320.0},
        {0x7B, 352.0}, {0x7C, 384.0}, {0x7D, 416.0}, {0x7E, 448.0},
        {0x80, -0.0}, {0x87, -0.013671875}, {0xF7, -240.0}, {0xF8, -256.0},
        {0xFB, -352.0}, {0xFC, -384.0}, {0xFD, -416.0}, {0xFE, -448.0},
    };
    for (auto [code, want] : decodes) {
        const double got = ref::e4m3_decode(code);
        CHECK(got == want || (want == 0.0 && got == 0.0 && std::signbit(got) == std::signbit(want)),
              "e4m3_decode 0x%02X = %a want %a", code, got, want);
    }
    CHECK(std::isnan(ref::e4m3_decode(0x7F)), "e4m3_decode 0x7F must be NaN");
    CHECK(std::isnan(ref::e4m3_decode(0xFF)), "e4m3_decode 0xFF must be NaN");

    const std::pair<float, unsigned> encodes[] = {
        {0.0f, 0x00}, {-0.0f, 0x80}, {0.5f, 0x30}, {1.0f, 0x38}, {1.75f, 0x3E},
        {2.0f, 0x40}, {3.0f, 0x44}, {240.0f, 0x77}, {224.0f, 0x76}, {448.0f, 0x7E},
        {440.0f, 0x7E}, {449.0f, 0x7E}, {1e-7f, 0x00}, {1e-8f, 0x00}, {-449.0f, 0xFE},
        {0.0625f, 0x18}, {0.03125f, 0x10}, {0.046875f, 0x14}, {6.5f, 0x4D}, {7.0f, 0x4E},
        // Exact ties resolve half-even (device probe).
        {2.125f, 0x40}, {2.375f, 0x42}, {0x1p-10f, 0x00}, {0x1.8p-9f, 0x02},
        {336.0f, 0x7A}, {100.0f, 0x6C}, {12.5f, 0x54},
    };
    for (auto [x, want] : encodes) {
        // Same clamp order as the quantize path: fminf/fmaxf (NaN -> -448).
        const float c = fminf(fmaxf(x, -ref::kE4M3Max), ref::kE4M3Max);
        const unsigned got = ref::e4m3_encode(c);
        CHECK(got == want, "e4m3_encode %a = 0x%02X want 0x%02X", (double)x, got, want);
    }
    // NaN input maps to -448 through the fminf/fmaxf clamp order.
    float nan = std::numeric_limits<float>::quiet_NaN();
    float c = fminf(fmaxf(nan, -ref::kE4M3Max), ref::kE4M3Max);
    CHECK(ref::e4m3_encode(c) == ref::kNanCodeScale, "NaN must quantize to 0xFE, got 0x%02X",
          ref::e4m3_encode(c));
    CHECK(ref::e4m3_encode(fminf(fmaxf(1.0f / 0.0f, -ref::kE4M3Max), ref::kE4M3Max)) == 0x7E,
          "inf saturates to 0x7E");
    CHECK(ref::e4m3_encode(fminf(fmaxf(-1.0f / 0.0f, -ref::kE4M3Max), ref::kE4M3Max)) == 0xFE,
          "-inf saturates to 0xFE");
}

void test_ue8m0_goldens() {
    CHECK(ref::ue8m0_decode(0x7F) == 1.0, "ue8m0 0x7F = 1");
    CHECK(ref::ue8m0_decode(0x80) == 2.0, "ue8m0 0x80 = 2");
    CHECK(ref::ue8m0_decode(0x7E) == 0.5, "ue8m0 0x7E = 0.5");
    CHECK(ref::ue8m0_decode(0x00) == std::ldexp(1.0, -127), "ue8m0 0x00 = 2^-127");
    CHECK(std::isnan(ref::ue8m0_decode(0xFF)), "ue8m0 0xFF = NaN");
    CHECK(ref::ue8m0_encode(1.0f) == 0x7F, "scale 1 -> 0x7F");
    CHECK(ref::ue8m0_encode(2.0f) == 0x80, "scale 2 -> 0x80");
    CHECK(ref::ue8m0_encode(0.5f) == 0x7E, "scale 0.5 -> 0x7E");
    CHECK(ref::ue8m0_encode(146.2f) == 0x87, "scale 146.2 -> 0x87");
    CHECK(ref::ue8m0_encode(1.0000001f) == 0x80, "just above 1 -> 0x80");
    CHECK(ref::ue8m0_encode(0.0f) != 0xFF, "zero scale never 0xFF");
}

// --- kernel tests

int run_quantize_case(const char* name, int tokens, int k, std::uint32_t seed,
                      float lo, float hi) {
    std::mt19937 gen(seed);
    std::uniform_real_distribution<float> dist(lo, hi);
    std::vector<float> hx(static_cast<std::size_t>(tokens) * k);
    for (float& x : hx) x = dist(gen);
    // Force curated values into the first blocks: exact halves, ties,
    // saturation corners, zeros, subnormal-scale values.
    const float curated[] = {0.0f, -0.0f, 1.0f, -1.0f, 2.125f, 2.375f, 336.0f,
                             100.0f, 12.5f, 440.0f, 449.0f, -449.0f, 1e-7f, 3.0f,
                             0.0625f, 448.0f, -448.0f, 6.5f, 7.0f, 0.5f};
    for (std::size_t i = 0; i < sizeof(curated) / sizeof(curated[0]) && i < hx.size(); ++i)
        hx[i] = curated[i];
    round_to_bf16(hx); // reference reads exactly what the kernel reads

    auto dx = to_device_bf16(hx);
    GuardedDeviceBuffer dcodes(hx.size()), dscales(hx.size() / 32);
    Tensor x(dx.p, DType::BF16, {k, tokens});
    Tensor codes(dcodes.data(), DType::U8, {k, tokens});
    Tensor scales(dscales.data(), DType::U8, {k / 32, tokens});
    try {
        ninfer::ops::fp8_e4m3_block_quantize(x, codes, scales, nullptr);
    } catch (const std::exception& e) {
        std::printf("FAIL %s: unexpected throw: %s\n", name, e.what());
        return 1;
    }
    cudaDeviceSynchronize();
    const ref::Quantized want = ref::reference_quantize(hx.data(), tokens, k);
    const std::vector<std::uint8_t> got_c = from_device<std::uint8_t>(dcodes.data(), hx.size());
    const std::vector<std::uint8_t> got_s =
        from_device<std::uint8_t>(dscales.data(), hx.size() / 32);
    int bad = 0;
    for (std::size_t i = 0; i < hx.size(); ++i) {
        if (got_c[i] != want.codes[i] && bad < 8) {
            std::printf("FAIL %s code[%zu] = 0x%02X want 0x%02X (x=%a)\n", name, i, got_c[i],
                        want.codes[i], (double)hx[i]);
            ++bad;
        }
    }
    const std::size_t ns = hx.size() / 32;
    for (std::size_t i = 0; i < ns; ++i) {
        if (got_s[i] == 0xFF) {
            std::printf("FAIL %s: quantizer emitted reserved scale 0xFF\n", name);
            return 1;
        }
        if (got_s[i] != want.scales[i] && bad < 8) {
            std::printf("FAIL %s scale[%zu] = 0x%02X want 0x%02X\n", name, i, got_s[i],
                        want.scales[i]);
            ++bad;
        }
    }
    if (bad) return 1;
    std::printf("ok %s T=%d K=%d codes+scales bit-exact\n", name, tokens, k);
    return dcodes.verify_guards(name) | dscales.verify_guards(name);
}

int run_dequantize_case(const char* name, int tokens, int k, std::uint32_t seed) {
    std::mt19937 gen(seed);
    std::uniform_int_distribution<int> code_dist(0, 255);
    std::uniform_int_distribution<int> scale_dist(0x60, 0x8A);
    std::vector<std::uint8_t> codes(static_cast<std::size_t>(tokens) * k);
    std::vector<std::uint8_t> scales(static_cast<std::size_t>(tokens) * (k / 32));
    for (auto& c : codes) c = static_cast<std::uint8_t>(code_dist(gen));
    for (auto& s : scales) s = static_cast<std::uint8_t>(scale_dist(gen));
    // Curated: exact products (bit-exact check), reserved scale, NaN codes.
    // Block 0: 1.0 * 2 = 2.0 exactly. Block 2: 1.5 * 0.5 = 0.75 exactly.
    // Block 1 (indices 32..63): reserved 0xFF scale -> all NaN.
    // Index 65: NaN code under a valid scale -> NaN.
    codes[0] = 0x38;
    scales[0] = 0x80;
    codes[64] = 0x3C;
    scales[2] = 0x7E;
    scales[1] = 0xFF;
    codes[32] = 0x38;
    codes[65] = 0x7F;

    auto dc = to_device(codes);
    auto ds = to_device(scales);
    GuardedDeviceBuffer dy(codes.size() * 2);
    Tensor c(dc.p, DType::U8, {k, tokens});
    Tensor s(ds.p, DType::U8, {k / 32, tokens});
    Tensor y(dy.data(), DType::BF16, {k, tokens});
    try {
        ninfer::ops::fp8_e4m3_block_dequantize(c, s, y, nullptr);
    } catch (const std::exception& e) {
        std::printf("FAIL %s: unexpected throw: %s\n", name, e.what());
        return 1;
    }
    cudaDeviceSynchronize();
    const std::vector<double> got = from_device_bf16(dy.data(), codes.size());
    const std::vector<double> ideal = ref::reference_dequantize(codes.data(), scales.data(),
                                                                tokens, k);
    if (!(got[0] == 2.0)) {
        std::printf("FAIL %s: curated 1.0*2 = %a, want 2.0\n", name, got[0]);
        return 1;
    }
    if (!(got[64] == 0.75)) {
        std::printf("FAIL %s: curated 1.5*0.5 = %a, want 0.75\n", name, got[64]);
        return 1;
    }
    for (int i = 32; i < 64; ++i) {
        if (!std::isnan(got[i])) {
            std::printf("FAIL %s: 0xFF scale block must decode NaN, [%d] = %a\n", name, i,
                        got[i]);
            return 1;
        }
    }
    if (!std::isnan(got[65])) {
        std::printf("FAIL %s: NaN code under valid scale must decode NaN, got %a\n", name,
                    got[65]);
        return 1;
    }
    double worst = 0.0;
    for (std::size_t i = 0; i < codes.size(); ++i) {
        if (i == 0 || i == 64 || i == 65 || (i >= 32 && i < 64)) continue;
        if (std::isnan(ideal[i])) {
            if (!std::isnan(got[i])) {
                std::printf("FAIL %s: expected NaN at %zu, got %a\n", name, i, got[i]);
                return 1;
            }
            continue;
        }
        // Bound: one float rounding + RN-even bf16 pack of the product.
        const double allowed = std::fabs(ideal[i]) * 1.52587890625e-05 + 1e-30;
        const double err = std::fabs(got[i] - ideal[i]);
        if (err > allowed) {
            std::printf("FAIL %s: [%zu] got %a want %a err %g > %g\n", name, i, got[i],
                        ideal[i], err, allowed);
            return 1;
        }
        worst = std::max(worst, err / (std::fabs(ideal[i]) + 1e-30));
    }
    std::printf("ok %s T=%d K=%d curated bit-exact, worst rel err %.3g\n", name, tokens, k,
                worst);
    return dy.verify_guards(name);
}

int run_roundtrip_case(const char* name, int tokens, int k, std::uint32_t seed) {
    std::mt19937 gen(seed);
    std::uniform_real_distribution<float> dist(-4.0f, 4.0f);
    std::vector<float> hx(static_cast<std::size_t>(tokens) * k);
    for (float& x : hx) x = dist(gen);
    round_to_bf16(hx);
    auto dx = to_device_bf16(hx);
    GuardedDeviceBuffer dcodes(hx.size()), dscales(hx.size() / 32), dy(hx.size() * 2);
    Tensor x(dx.p, DType::BF16, {k, tokens});
    Tensor codes(dcodes.data(), DType::U8, {k, tokens});
    Tensor scales(dscales.data(), DType::U8, {k / 32, tokens});
    Tensor y(dy.data(), DType::BF16, {k, tokens});
    try {
        ninfer::ops::fp8_e4m3_block_quantize(x, codes, scales, nullptr);
        ninfer::ops::fp8_e4m3_block_dequantize(codes, scales, y, nullptr);
    } catch (const std::exception& e) {
        std::printf("FAIL %s: unexpected throw: %s\n", name, e.what());
        return 1;
    }
    cudaDeviceSynchronize();
    const ref::Quantized q = ref::reference_quantize(hx.data(), tokens, k);
    const std::vector<double> got = from_device_bf16(dy.data(), hx.size());
    for (std::size_t i = 0; i < hx.size(); ++i) {
        const double s = ref::ue8m0_decode(q.scales[i / 32]);
        const double allowed = std::fabs((double)hx[i]) * 0.125 + s * 0.001953125 + 1e-6;
        if (std::fabs(got[i] - hx[i]) > allowed) {
            std::printf("FAIL %s: [%zu] x=%a rt=%a allowed=%g\n", name, i, (double)hx[i],
                        got[i], allowed);
            return 1;
        }
    }
    std::printf("ok %s T=%d K=%d roundtrip within bound\n", name, tokens, k);
    return dcodes.verify_guards(name) | dscales.verify_guards(name) | dy.verify_guards(name);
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
    auto dx = to_device_bf16(std::vector<float>(64, 1.0f));
    auto db = to_device(std::vector<std::uint8_t>(64, 0x38));
    auto ds = to_device(std::vector<std::uint8_t>(2, 0x7F));
    Tensor x(dx.p, DType::BF16, {32, 2});
    Tensor c(db.p, DType::U8, {32, 2});
    Tensor ux(db.p, DType::U8, {32, 2}); // wrong dtype for x
    Tensor s(ds.p, DType::U8, {1, 2});
    Tensor bad_k(dx.p, DType::BF16, {48, 2});
    Tensor bad_c(db.p, DType::U8, {48, 2});
    expect_throw("K%32 quantize", [&] {
        Tensor y(dx.p, DType::BF16, {48, 2});
        Tensor cc(db.p, DType::U8, {48, 2});
        Tensor ss(ds.p, DType::U8, {1, 2});
        ninfer::ops::fp8_e4m3_block_quantize(bad_k, cc, ss, nullptr);
    });
    expect_throw("dtype quantize", [&] { ninfer::ops::fp8_e4m3_block_quantize(ux, c, s, nullptr); });
    expect_throw("codes dtype dequant", [&] {
        Tensor y(dx.p, DType::BF16, {32, 2});
        ninfer::ops::fp8_e4m3_block_dequantize(x, s, y, nullptr);
    });
    expect_throw("K mismatch dequant", [&] {
        Tensor y(dx.p, DType::BF16, {32, 2});
        ninfer::ops::fp8_e4m3_block_dequantize(bad_c, s, y, nullptr);
    });
    if (!rc) std::printf("ok rejections\n");
    return rc;
}

} // namespace

int main() {
    test_e4m3_goldens();
    test_ue8m0_goldens();
    if (failures) {
        std::printf("FAIL format goldens: %d\n", failures);
        return 1;
    }
    std::printf("ok format goldens\n");
    failures += run_quantize_case("fp8q small", 1, 32, 11, -4.0f, 4.0f);
    failures += run_quantize_case("fp8q wide", 2, 64, 12, -500.0f, 500.0f);
    failures += run_quantize_case("fp8q nemo-dim", 4, 3072, 13, -2.0f, 2.0f);
    failures += run_quantize_case("fp8q nemo-latent", 8, 768, 14, -6.0f, 6.0f);
    failures += run_quantize_case("fp8q nemo-expert", 5, 4096, 15, -1.0f, 1.0f);
    failures += run_quantize_case("fp8q nemo-head", 16, 128, 16, -8.0f, 8.0f);
    failures += run_dequantize_case("fp8d small", 2, 64, 21);
    failures += run_dequantize_case("fp8d nemo-dim", 4, 3072, 22);
    failures += run_roundtrip_case("fp8rt", 4, 3072, 31);
    failures += run_roundtrip_case("fp8rt tiny", 2, 64, 32);
    failures += run_rejections();
    if (failures) {
        std::printf("FAIL fp8_blockwise: %d\n", failures);
        return 1;
    }
    std::printf("ALL PASS\n");
    return 0;
}

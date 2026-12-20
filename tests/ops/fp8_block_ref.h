// Host FP64/FP32 reference for the NemoChonk BLOCK fp8 scheme
// (params.json `quantization`: E4M3 codes, UE8M0 per-32 scales).
//
// E4M3 semantics mirror CUDA's __nv_fp8_e4m3 on SM70, pinned empirically by
// /tmp/fp8_probe.cu + /tmp/fp8_tie.cu: bias 7, exp-15 extended normals, max
// 448, NaN = 0x7F/0xFF only, round-half-even, raw cast saturates.
// UE8M0 semantics mirror torch.float8_e8m0fnu (bias 127, 0xFF = NaN).
#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace ninfer::test::fp8_block_ref {

inline constexpr int kBlock = 32;
inline constexpr float kE4M3Max = 448.0f;
inline constexpr float kScaleFloor = 1e-10f;
// Reference clamps with fminf/fmaxf (NaN -> -448), never the raw cast.
inline constexpr unsigned kNanCodeScale = 0xFE; // what NaN input quantizes to

namespace detail {

inline std::uint32_t f32_bits(float x) {
    std::uint32_t u;
    std::memcpy(&u, &x, 4);
    return u;
}

inline float bits_f32(std::uint32_t u) {
    float x;
    std::memcpy(&x, &u, 4);
    return x;
}

// Exact binary exponent: floor(log2(a)) for finite a > 0.
inline int ilog2_floor(float a) {
    int e = 0;
    ::frexpf(a, &e);
    return e - 1;
}

} // namespace detail

// Exact E4M3 value of a code (bias 7; exp 15 normal unless mantissa is 7).
[[nodiscard]] inline double e4m3_decode(unsigned code) {
    const unsigned s = code >> 7;
    const unsigned e = (code >> 3) & 0xF;
    const unsigned m = code & 0x7;
    if (e == 15 && m == 7) return s ? -std::numeric_limits<double>::quiet_NaN()
                                    : std::numeric_limits<double>::quiet_NaN();
    double v;
    if (e == 0) {
        v = std::ldexp(static_cast<double>(m), -9); // 0.mmm * 2^-6
    } else {
        v = std::ldexp(8.0 + static_cast<double>(m), static_cast<int>(e) - 10);
    }
    return s ? -v : v;
}

// Correctly-rounded round-half-even E4M3 encode of a finite float already
// clamped to [-448, 448]. Matches CUDA's __nv_fp8_e4m3 cast bit-for-bit
// (verified on V100, including exact ties).
[[nodiscard]] inline unsigned e4m3_encode(float x) {
    const unsigned s = detail::f32_bits(x) >> 31;
    const float a = std::fabs(x);
    if (a == 0.0f) return s << 7;
    unsigned e, m;
    if (a < 0x1p-6f) {
        // Subnormal: multiples of 2^-9, round-half-even to integer.
        const double n = static_cast<double>(a) * 512.0; // exact in double
        const double fl = std::floor(n);
        const double d = n - fl;
        unsigned long long ni = static_cast<unsigned long long>(fl);
        if (d > 0.5 || (d == 0.5 && (ni & 1ULL))) ++ni;
        if (ni >= 8ULL) { // exact 2^-6 -> smallest normal
            e = 1;
            m = 0;
        } else {
            e = 0;
            m = static_cast<unsigned>(ni);
        }
    } else {
        int E = detail::ilog2_floor(a); // a in [2^E, 2^(E+1))
        if (E > 8) E = 8;               // cannot happen post-clamp; defensive
        const double ulp = std::ldexp(1.0, E - 3);
        const double n = static_cast<double>(a) / ulp; // exact: a float, ulp 2^k
        const double fl = std::floor(n);
        const double d = n - fl;
        unsigned long long ni = static_cast<unsigned long long>(fl);
        if (d > 0.5 || (d == 0.5 && (ni & 1ULL))) ++ni;
        if (ni >= 16ULL) { // round-up overflows the mantissa
            ++E;
            ni = 8ULL;
        }
        if (E > 8) { // saturate (defensive; clamp prevents this)
            e = 15;
            m = 6;
        } else {
            e = static_cast<unsigned>(E + 7);
            m = static_cast<unsigned>(ni - 8ULL);
        }
    }
    return (s << 7) | ((e & 0xF) << 3) | (m & 0x7);
}

// UE8M0 scale byte for a block: 2^ceil(log2(max(y, 1e-10))), frexp-exact
// (avoids the log2f 1-ulp-above-power-of-two edge), clamped to [1, 254]
// so 0xFF (NaN) is never emitted by the encoder.
[[nodiscard]] inline unsigned ue8m0_encode(float y) {
    float c = y < kScaleFloor ? kScaleFloor : y;
    int e = 0;
    const float m = ::frexpf(c, &e);
    int eu = (m == 0.5f) ? e - 1 : e;
    int bits = eu + 127;
    if (bits < 1) bits = 1;
    if (bits > 254) bits = 254;
    return static_cast<unsigned>(bits);
}

[[nodiscard]] inline double ue8m0_decode(unsigned bits) {
    if (bits == 0xFF) return std::numeric_limits<double>::quiet_NaN();
    return std::ldexp(1.0, static_cast<int>(bits) - 127);
}

struct Quantized {
    std::vector<std::uint8_t> codes;  // [T, K]
    std::vector<std::uint8_t> scales; // [T, K/32]
};

// Reference quantize: float32 arithmetic throughout (mirrors the device:
// absmax in f32, y = absmax/448 in f32, inv = 1/y, fminf/fmaxf clamp).
[[nodiscard]] inline Quantized reference_quantize(const float* x, int tokens, int k) {
    Quantized q;
    q.codes.resize(static_cast<std::size_t>(tokens) * k);
    q.scales.resize(static_cast<std::size_t>(tokens) * (k / kBlock));
    for (int t = 0; t < tokens; ++t) {
        for (int b = 0; b < k / kBlock; ++b) {
            float amax = 0.0f;
            for (int i = 0; i < kBlock; ++i) {
                const float v = x[(static_cast<std::size_t>(t) * k) + b * kBlock + i];
                const float av = std::fabs(v);
                amax = amax > av ? amax : av; // NaN-free inputs in the contract
            }
            const float y = amax / kE4M3Max;
            const unsigned sb = ue8m0_encode(y);
            q.scales[(static_cast<std::size_t>(t) * (k / kBlock)) + b] =
                static_cast<std::uint8_t>(sb);
            const float s = std::ldexp(1.0f, static_cast<int>(sb) - 127);
            const float inv = 1.0f / s;
            for (int i = 0; i < kBlock; ++i) {
                float v = x[(static_cast<std::size_t>(t) * k) + b * kBlock + i] * inv;
                v = v < -kE4M3Max ? -kE4M3Max : v; // fmaxf order: NaN -> -448
                v = v > kE4M3Max ? kE4M3Max : v;
                q.codes[(static_cast<std::size_t>(t) * k) + b * kBlock + i] =
                    static_cast<std::uint8_t>(e4m3_encode(v));
            }
        }
    }
    return q;
}

// Reference dequantize in fp64 (exact: E4M3 values and 2^e are exact).
[[nodiscard]] inline std::vector<double> reference_dequantize(const std::uint8_t* codes,
                                                              const std::uint8_t* scales,
                                                              int tokens, int k) {
    std::vector<double> y(static_cast<std::size_t>(tokens) * k);
    for (int t = 0; t < tokens; ++t) {
        for (int b = 0; b < k / kBlock; ++b) {
            const double s = ue8m0_decode(scales[(static_cast<std::size_t>(t) * (k / kBlock)) + b]);
            for (int i = 0; i < kBlock; ++i) {
                y[(static_cast<std::size_t>(t) * k) + b * kBlock + i] =
                    e4m3_decode(codes[(static_cast<std::size_t>(t) * k) + b * kBlock + i]) * s;
            }
        }
    }
    return y;
}

} // namespace ninfer::test::fp8_block_ref

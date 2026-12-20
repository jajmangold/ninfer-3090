#pragma once

// FP64 oracle for NemoChonk's MXFP4 routed experts (the relu2 variant of the moe_situ family, #77 S3).
// Host-only, no CUDA, in the inkling2_reference.h idiom.
//
// MXFP4 decode (NOT the NVFP4 walk of inkling2_reference.h::decode_nvfp4): each row of K values (K a multiple
// of 32) is packed as K/2 code bytes holding consecutive E2M1 pairs, low nibble first (value 2*i is the low
// nibble of byte i, value 2*i+1 the high nibble), and one UE8M0 scale byte per 32 consecutive values. A value
// is kMxfp4Codes[nibble] * 0.5 * 2^(byte - 127): kMxfp4Codes holds the doubled E2M1 magnitudes (sign included),
// matching the kernel's doubled-int decode folded with a half power of two (chonk moe_relu2.cu dequant4 +
// half_pow2, D-020).

#include "ops/inkling2_reference.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace ninfer::test::nemochonk_ref {

using Vec = std::vector<double>;

// The MXFP4 decode of `rows` rows of K values, row-major [rows, K].
inline Vec decode_mxfp4(const std::vector<std::uint8_t>& codes, const std::vector<std::uint8_t>& scales, int rows, int K) {
    if (K % 32 != 0) { throw std::invalid_argument("MXFP4 K must be a multiple of 32"); }
    if (codes.size() != static_cast<std::size_t>(rows) * (K / 2) || scales.size() != static_cast<std::size_t>(rows) * (K / 32)) {
        throw std::invalid_argument("MXFP4 codes/scales size a row count and width do not fit");
    }
    Vec out(static_cast<std::size_t>(rows) * K);
    for (int r = 0; r < rows; ++r) {
        const std::uint8_t* crow = codes.data() + static_cast<std::size_t>(r) * (K / 2);
        const std::uint8_t* srow = scales.data() + static_cast<std::size_t>(r) * (K / 32);
        double* dst              = out.data() + static_cast<std::size_t>(r) * K;
        for (int g = 0; g < K / 32; ++g) {
            const double scale = std::ldexp(1.0, static_cast<int>(srow[g]) - 127);
            for (int i = 0; i < 32; ++i) {
                const std::uint8_t byte = crow[g * 16 + i / 2];
                const int nibble        = (i % 2 == 0) ? (byte & 0xF) : (byte >> 4);
                dst[g * 32 + i]         = inkling2_ref::kMxfp4Codes[nibble] * 0.5 * scale;
            }
        }
    }
    return out;
}

// Squared ReLU: (max(0, min(v, 16)))^2.
inline double relu2(double v) {
    const double c = std::max(0.0, std::min(v, 16.0));
    return c * c;
}

// One decoded row's dot with x[0..K): decodes the row's 32-groups on the fly (the same walk as decode_mxfp4).
inline double mxfp4_row_dot(const std::uint8_t* crow, const std::uint8_t* srow, int K, const double* x) {
    double acc = 0;
    for (int g = 0; g < K / 32; ++g) {
        const double scale = std::ldexp(1.0, static_cast<int>(srow[g]) - 127);
        for (int i = 0; i < 32; ++i) {
            const std::uint8_t byte = crow[g * 16 + i / 2];
            const int nibble        = (i % 2 == 0) ? (byte & 0xF) : (byte >> 4);
            acc += inkling2_ref::kMxfp4Codes[nibble] * 0.5 * scale * x[g * 32 + i];
        }
    }
    return acc;
}

// The relu2 MoE evaluator over packed banks, in fork shapes: w1 codes/scales are [E, I, H/2] / [E, I, H/32],
// w2 codes/scales are [E, H, I/2] / [E, H, I/32] (expert-major contiguous, as SituExpertBank's MXFP4 planes are
// bound); z is FP32 [H, T] column-major (column t at z[t*H]); ids/weights are the flat [k*T] slot order
// (entry t*k + s), ids[t*k + s] the expert of slot s of column t. Mirrors chonk test_moe_relu2.cu's oracle:
//   a = relu2(W1_e z[:, t]);  y = W2_e a;  out[:, t] = sum_s weights[t*k+s] * y_s   (slots in order, from 0).
// With weights null, out holds the per-entry y instead: column t*k + s at out[(t*k+s)*H ..].
inline Vec relu2_moe(const std::vector<std::uint8_t>& w1, const std::vector<std::uint8_t>& w1s, const std::vector<std::uint8_t>& w2,
                     const std::vector<std::uint8_t>& w2s, int E, int H, int I, const std::vector<float>& z,
                     const std::vector<int>& ids, const std::vector<float>* weights, int T, int k) {
    (void)E;
    const int entries = T * k;
    Vec out(static_cast<std::size_t>(H) * (weights != nullptr ? T : entries), 0.0);
    std::vector<double> zd(z.begin(), z.end()), a(I);
    for (int t = 0; t < T; ++t) {
        for (int s = 0; s < k; ++s) {
            const int entry = t * k + s, e = ids[entry];
            const std::uint8_t* w1e = w1.data() + static_cast<std::size_t>(e) * I * (H / 2);
            const std::uint8_t* w1se = w1s.data() + static_cast<std::size_t>(e) * I * (H / 32);
            for (int i = 0; i < I; ++i) {
                a[i] = relu2(mxfp4_row_dot(w1e + static_cast<std::size_t>(i) * (H / 2), w1se + static_cast<std::size_t>(i) * (H / 32), H,
                                           zd.data() + static_cast<std::size_t>(t) * H));
            }
            const std::uint8_t* w2e = w2.data() + static_cast<std::size_t>(e) * H * (I / 2);
            const std::uint8_t* w2se = w2s.data() + static_cast<std::size_t>(e) * H * (I / 32);
            double* dst = weights != nullptr ? out.data() + static_cast<std::size_t>(t) * H : out.data() + static_cast<std::size_t>(entry) * H;
            const double w = weights != nullptr ? static_cast<double>((*weights)[entry]) : 1.0;
            for (int h = 0; h < H; ++h) {
                const double y = mxfp4_row_dot(w2e + static_cast<std::size_t>(h) * (I / 2), w2se + static_cast<std::size_t>(h) * (I / 32), I, a.data());
                dst[h] += w * y;
            }
        }
    }
    return out;
}

} // namespace ninfer::test::nemochonk_ref

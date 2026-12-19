// Host reference for the NemoChonk MoE expert math
// (NemotronShortcutRoutedExperts via moe/kernels.py `routed_experts`, and
// NemotronShortcutMLP for the shared experts).
//
// Per route (expert e, router weight w): h = x @ up[e]^T (FP32 ideal),
// h = bf16(clamp * tanh(h / clamp)) back in FP32 (clamp > 0; plain
// pass-through when clamp <= 0), h = bf16(relu(h)^2) in FP32,
// h *= w, y = h @ down[e]^T. Shared experts: up (dim -> S) ->
// act -> down (S -> dim), BF16 ideal. The combine sums token-major
// route groups in row order (the caller sorts by (token, expert) for
// reference parity; the reference sorts routes by expert id before
// accumulating).
#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace ninfer::test::moe_experts_ref {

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

} // namespace detail

// Round-half-even float32 -> BF16 bits (matches __float2bfloat16_rn).
[[nodiscard]] inline std::uint16_t to_bf16_bits(float x) {
    const std::uint32_t u = detail::f32_bits(x);
    if ((u & 0x7fffffffu) >= 0x7f800000u) { // inf/nan: saturate like the cast
        if ((u & 0x7fffffffu) == 0x7f800000u) return static_cast<std::uint16_t>(u >> 16);
        return static_cast<std::uint16_t>((u >> 16) | 0x40); // quiet nan
    }
    const std::uint32_t lsb = (u >> 16) & 1u;
    return static_cast<std::uint16_t>((u + 0x7fffu + lsb) >> 16);
}

[[nodiscard]] inline float bf16_to_f32(std::uint16_t b) {
    return detail::bits_f32(static_cast<std::uint32_t>(b) << 16);
}

// Ideal clamped relu^2 of one element (double tanh, exact bf16 steps).
[[nodiscard]] inline double clamped_relu2_ideal(double x, double clamp) {
    double t = x;
    if (clamp > 0.0) t = clamp * std::tanh(x / clamp);
    const double b = bf16_to_f32(to_bf16_bits(static_cast<float>(t)));
    const double r = b > 0.0 ? b : 0.0;
    return bf16_to_f32(to_bf16_bits(static_cast<float>(r * r)));
}

// One route's expert MLP in FP64 (ideal GEMMs).
inline void expert_route_ideal(const double* x, const double* up, const double* down, int w,
                               int inter, double weight, double clamp, double* y) {
    std::vector<double> h(inter);
    for (int i = 0; i < inter; ++i) {
        double acc = 0.0;
        for (int j = 0; j < w; ++j) acc += x[j] * up[i * w + j];
        h[i] = clamped_relu2_ideal(acc, clamp) * weight;
    }
    for (int j = 0; j < w; ++j) {
        double acc = 0.0;
        for (int i = 0; i < inter; ++i) acc += h[i] * down[j * inter + i];
        y[j] = acc;
    }
}

} // namespace ninfer::test::moe_experts_ref

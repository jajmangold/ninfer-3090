// Host reference for the NemoChonk MoE router
// (NemotronShortcutMoE.route_logit_space as run by
// fused_logit_bias_topk in /tmp/ref_moe_fused_topk.py).
//
// Per token row: top-K of (scores + bias) with torch.topk order/tie
// semantics, weights = sigmoid(unbiased score) / (row sum + eps) *
// routed_scale, ids int32, padding rows -> id -1 / weight 0.
//
// Key order (signed int32 radix, mirroring TopKTypeConfig<float>): NaN is
// the largest key, then +inf .. +0.0, -0.0 .. -inf; among equal keys the
// lower index wins. Output order: ids whose key is strictly above the
// k-th key in ascending id order, then ids equal to the k-th key in
// ascending id order. The renormalizing sum uses the reference's exact
// pairing: with BLOCK_K = 2*last_pow2(K), BW = BLOCK_K/2,
// b[j] = s[j]+s[j+BW] (s[K..BLOCK_K) = 0), then the halving tree
// b[j] += b[j+half] for j < half, half = BW/2 down to 1... i.e. total =
// ((s0+s8)+(s4+s12)) + ((s1+s9)+(s5+s13)) + ... for K=10.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace ninfer::test::moe_topk_ref {

inline constexpr float kDefaultEps = 1e-20f;

// Signed-int32 radix key of a float32 score, exactly as the reference:
// negative bit patterns xor 0x7FFFFFFF, NaN maps to INT32_MAX. Padding and
// taken lanes use INT32_MIN (smaller than any float key).
[[nodiscard]] inline std::int32_t radix_key(float x, bool valid) {
    if (!valid) return std::numeric_limits<std::int32_t>::min();
    if (x != x) return std::numeric_limits<std::int32_t>::max();
    std::uint32_t bits;
    std::memcpy(&bits, &x, 4);
    std::int32_t key;
    std::memcpy(&key, &bits, 4);
    if (key < 0) key ^= 0x7FFFFFFF;
    return key;
}

struct Routed {
    std::vector<float> weights;    // [T, K] row-major
    std::vector<std::int32_t> ids; // [T, K] row-major
};

// Reference router. scores unbiased [T, E] row-major, bias [E].
// has_padding=false ignores is_padding. renorm=false skips the division
// (reference RENORMALIZE flag). Matches the reference kernel's arithmetic:
// float32 sigmoid 1/(1+expf(-x)), exact pairing sum, IEEE division.
[[nodiscard]] inline Routed reference_route(const float* scores, const float* bias, int tokens,
                                            int experts, int top_k, float routed_scale,
                                            float eps, bool renormalize,
                                            const std::uint8_t* is_padding) {
    Routed r;
    r.weights.assign(static_cast<std::size_t>(tokens) * top_k, 0.0f);
    r.ids.assign(static_cast<std::size_t>(tokens) * top_k, -1);
    std::vector<std::int32_t> keys(experts);
    std::vector<std::int32_t> sel_id(top_k);
    std::vector<std::int32_t> sel_key(top_k);
    for (int t = 0; t < tokens; ++t) {
        if (is_padding && is_padding[t]) continue; // id -1, weight 0
        for (int e = 0; e < experts; ++e) keys[e] = radix_key(scores[(std::size_t)t * experts + e] + bias[e], true);
        // K selection rounds (ascending-index tiebreak, taken lanes removed).
        for (int j = 0; j < top_k; ++j) {
            std::int32_t m = keys[0];
            for (int e = 1; e < experts; ++e)
                if (keys[e] > m) m = keys[e];
            int idx = 0;
            while (keys[idx] != m) ++idx;
            sel_id[j] = idx;
            sel_key[j] = m;
            keys[idx] = std::numeric_limits<std::int32_t>::min();
        }
        // Output order: above-kth ascending, then equal ascending. Rank-sort
        // by (grp, id) exactly like the reference kernel's c/pos argsort
        // (c values are distinct: the group stride E exceeds any id gap).
        std::int32_t kth = sel_key[0];
        for (int j = 1; j < top_k; ++j)
            if (sel_key[j] < kth) kth = sel_key[j];
        for (int j = 0; j < top_k; ++j) {
            const int c = (sel_key[j] == kth ? experts : 0) + sel_id[j];
            int pos = 0;
            for (int i = 0; i < top_k; ++i) {
                const int ci = (sel_key[i] == kth ? experts : 0) + sel_id[i];
                if (ci < c) ++pos;
            }
            r.ids[(std::size_t)t * top_k + pos] = sel_id[j];
        }
        // Weights from the unbiased scores, in output order.
        for (int j = 0; j < top_k; ++j) {
            const int id = r.ids[(std::size_t)t * top_k + j];
            const float sx = scores[(std::size_t)t * experts + id];
            r.weights[(std::size_t)t * top_k + j] = 1.0f / (1.0f + ::expf(-sx));
        }
        if (renormalize) {
            int bw = 1;
            while ((bw << 1) <= top_k) bw <<= 1; // largest power of two <= K
            // BLOCK_K = 2*bw slots; s[K..BLOCK_K) = 0.
            std::vector<float> b(bw, 0.0f);
            for (int j = 0; j < bw; ++j) {
                const float a = j < top_k ? r.weights[(std::size_t)t * top_k + j] : 0.0f;
                const float c = j + bw < top_k ? r.weights[(std::size_t)t * top_k + j + bw] : 0.0f;
                b[j] = a + c;
            }
            if (bw == 1) {
                // BLOCK_K = 2: total = s0 + s1.
                b[0] = (top_k > 0 ? r.weights[(std::size_t)t * top_k] : 0.0f) +
                       (top_k > 1 ? r.weights[(std::size_t)t * top_k + 1] : 0.0f);
            } else {
                // Halving tree down to two partials; the reference sums the
                // final pair instead of one more halving step.
                for (int half = bw / 2; half >= 2; half /= 2) {
                    for (int j = 0; j < half; ++j) b[j] = b[j] + b[j + half];
                }
            }
            const float total = bw == 1 ? b[0] : b[0] + b[1];
            const float den = total + eps;
            for (int j = 0; j < top_k; ++j)
                r.weights[(std::size_t)t * top_k + j] =
                    r.weights[(std::size_t)t * top_k + j] / den * routed_scale;
        } else {
            for (int j = 0; j < top_k; ++j)
                r.weights[(std::size_t)t * top_k + j] *= routed_scale;
        }
    }
    return r;
}

} // namespace ninfer::test::moe_topk_ref

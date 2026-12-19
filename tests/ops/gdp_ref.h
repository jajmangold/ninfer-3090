#pragma once

// FP64 CPU oracle for the Gated DeltaProduct recurrence (NemoChonk GDP).
//
// Reference math: flash-linear-attention, FLA commit 11ea1b72
// (fla/ops/gated_delta_product/naive.py -> naive_recurrent_gated_delta_product)
// and the model-side projection layout in fla/layers/gated_deltaproduct.py.
// Per token, with decay applied first and the readout last:
//
//   S  <- alpha * S                                  (alpha = exp(g), or 1)
//   repeat num_householder times:
//     S  <- S + beta_j * (v_j - S . k_j) (x) k_j    (outer product over (Dk,Dv))
//   o  <- (S . q_scaled),  q_scaled = scale * q     (o[v] = sum_k S[k,v] q[k])
//
// where S is (Dk x Dv) per value head. Optional L2 normalization of q/k rows
// (eps 1e-6) mirrors the kernel flag both GDN and GDP expose. The output gate
// (Mamba2/FusedRMSNormGated in the modeling code) is model-side; this oracle
// optionally applies only its elementwise multiply, o *= sigmoid(gate), when a
// gate vector is supplied, so kernel-vs-model placement stays explicit.
//
// Layouts mirror tests/ops/gdn_ref.h: q is (T,Hqk,Dk), k is (T*nh,Hqk,Dk),
// v is (T*nh,Hv,Dv), beta is (T*nh,Hv), g is (T,Hv) or empty (= None),
// state is (Hv,Dv,Dk): per-head rows are value slots, columns are key slots,
// exactly the register-tile convention of recurrent.cuh (state[r][c] lives at
// row r, column c). nh = num_householder; the j-th triple of token t sits at
// step (t*nh+j). Value head h reads q/k head gdn-style (Blocked/Tiled).

#include "core/gdn_head_map.h"

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace ninfer::test::gdp_ref {

using ninfer::GdnHeadMap;

struct Inputs {
    std::int64_t dk_head_dim    = 0;
    std::int64_t dv_head_dim    = 0;
    std::int64_t qk_heads       = 0;
    std::int64_t value_heads    = 0;
    std::int64_t tokens         = 0;
    std::int64_t num_householder = 1;
    GdnHeadMap head_map         = GdnHeadMap::Blocked;

    // q/k/v hold the exact FP32 values of their public tensors; the rest are FP32.
    std::vector<float> q;      // (T, Hqk, Dk)
    std::vector<float> k;      // (T*nh, Hqk, Dk)
    std::vector<float> v;      // (T*nh, Hv, Dv)
    std::vector<float> beta;   // (T*nh, Hv)
    std::vector<float> g;      // (T, Hv); empty means no decay (alpha = 1)
    std::vector<float> state;  // (Hv, Dk, Dv)
    // Optional elementwise output-gate logits (T, Hv, Dv); empty means no gate.
    std::vector<float> gate;
};

struct Result {
    std::vector<double> out;         // (T, Hv, Dv)
    std::vector<double> final_state; // (Hv, Dk, Dv)
    std::vector<double> snapshots;   // (T, Hv, Dk, Dv) when requested
};

inline Result evaluate(const Inputs& in, double scale, bool normalize_qk,
                       bool record_snapshots = false) {
    const std::int64_t Dk  = in.dk_head_dim;
    const std::int64_t Dv  = in.dv_head_dim;
    const std::int64_t Hqk = in.qk_heads;
    const std::int64_t Hv  = in.value_heads;
    const std::int64_t T   = in.tokens;
    const std::int64_t Nh  = in.num_householder;
    if (Dk <= 0 || Dv <= 0 || Hqk <= 0 || Hv < Hqk || Hv % Hqk != 0 || T <= 0 || Nh <= 0) {
        throw std::invalid_argument("gdp_ref: invalid geometry");
    }
    const bool has_decay = !in.g.empty();
    const bool has_gate  = !in.gate.empty();
    const auto expect = [&](std::size_t got, std::size_t want, const char* what) {
        if (got != want) { throw std::invalid_argument("gdp_ref: bad size for " + std::string(what)); }
    };
    expect(in.q.size(), static_cast<std::size_t>(T * Hqk * Dk), "q");
    expect(in.k.size(), static_cast<std::size_t>(T * Nh * Hqk * Dk), "k");
    expect(in.v.size(), static_cast<std::size_t>(T * Nh * Hv * Dv), "v");
    expect(in.beta.size(), static_cast<std::size_t>(T * Nh * Hv), "beta");
    if (has_decay) { expect(in.g.size(), static_cast<std::size_t>(T * Hv), "g"); }
    expect(in.state.size(), static_cast<std::size_t>(Hv * Dk * Dv), "state");
    if (has_gate) { expect(in.gate.size(), static_cast<std::size_t>(T * Hv * Dv), "gate"); }

    // Logical q/k (optional L2 normalization), q pre-scaled exactly like the
    // reference (q * scale before the readout projection).
    std::vector<double> q_logical(static_cast<std::size_t>(T * Hqk * Dk));
    std::vector<double> k_logical(static_cast<std::size_t>(T * Nh * Hqk * Dk));
    for (std::int64_t t = 0; t < T; ++t) {
        for (std::int64_t h = 0; h < Hqk; ++h) {
            const std::size_t b = static_cast<std::size_t>((t * Hqk + h) * Dk);
            double sumsq = 0.0;
            for (std::int64_t d = 0; d < Dk; ++d) {
                const double x = static_cast<double>(in.q[b + static_cast<std::size_t>(d)]);
                q_logical[b + static_cast<std::size_t>(d)] = x;
                sumsq += x * x;
            }
            double inv = scale;
            if (normalize_qk) { inv *= 1.0 / std::sqrt(sumsq + 1.0e-6); }
            for (std::int64_t d = 0; d < Dk; ++d) { q_logical[b + static_cast<std::size_t>(d)] *= inv; }
        }
        for (std::int64_t j = 0; j < Nh; ++j) {
            for (std::int64_t h = 0; h < Hqk; ++h) {
                const std::size_t b = static_cast<std::size_t>(((t * Nh + j) * Hqk + h) * Dk);
                double sumsq = 0.0;
                for (std::int64_t d = 0; d < Dk; ++d) {
                    const double x = static_cast<double>(in.k[b + static_cast<std::size_t>(d)]);
                    k_logical[b + static_cast<std::size_t>(d)] = x;
                    sumsq += x * x;
                }
                if (normalize_qk) {
                    const double inv = 1.0 / std::sqrt(sumsq + 1.0e-6);
                    for (std::int64_t d = 0; d < Dk; ++d) { k_logical[b + static_cast<std::size_t>(d)] *= inv; }
                }
            }
        }
    }

    const auto qk_head = [&](std::int64_t h) {
        return gdn_qk_head(h, Hv, Hqk, in.head_map);
    };

    Result result;
    result.out.resize(static_cast<std::size_t>(T * Hv * Dv));
    result.final_state.resize(static_cast<std::size_t>(Hv * Dk * Dv));
    if (record_snapshots) { result.snapshots.resize(static_cast<std::size_t>(T * Hv * Dk * Dv)); }

    std::vector<double> state(static_cast<std::size_t>(Dv * Dk));
    std::vector<double> delta(static_cast<std::size_t>(Dv));
    for (std::int64_t h = 0; h < Hv; ++h) {
        const std::size_t state_base = static_cast<std::size_t>(h * Dv * Dk);
        for (std::int64_t i = 0; i < Dv * Dk; ++i) {
            state[static_cast<std::size_t>(i)] =
                static_cast<double>(in.state[state_base + static_cast<std::size_t>(i)]);
        }
        const std::int64_t qh = qk_head(h);
        for (std::int64_t t = 0; t < T; ++t) {
            const double alpha =
                has_decay ? std::exp(static_cast<double>(in.g[static_cast<std::size_t>(t * Hv + h)])) : 1.0;
            for (std::int64_t i = 0; i < Dv * Dk; ++i) { state[static_cast<std::size_t>(i)] *= alpha; }

            for (std::int64_t j = 0; j < Nh; ++j) {
                const std::int64_t step = t * Nh + j;
                const std::size_t k_base =
                    static_cast<std::size_t>((step * Hqk + qh) * Dk);
                const std::size_t v_base =
                    static_cast<std::size_t>((step * Hv + h) * Dv);
                const double beta_j =
                    static_cast<double>(in.beta[static_cast<std::size_t>(step * Hv + h)]);
                for (std::int64_t r = 0; r < Dv; ++r) {
                    double dot = 0.0;
                    for (std::int64_t c = 0; c < Dk; ++c) {
                        dot += state[static_cast<std::size_t>(r * Dk + c)] *
                               k_logical[k_base + static_cast<std::size_t>(c)];
                    }
                    delta[static_cast<std::size_t>(r)] =
                        beta_j * (static_cast<double>(in.v[v_base + static_cast<std::size_t>(r)]) - dot);
                }
                for (std::int64_t r = 0; r < Dv; ++r) {
                    const double row_delta = delta[static_cast<std::size_t>(r)];
                    for (std::int64_t c = 0; c < Dk; ++c) {
                        state[static_cast<std::size_t>(r * Dk + c)] +=
                            row_delta * k_logical[k_base + static_cast<std::size_t>(c)];
                    }
                }
            }

            const std::size_t q_base = static_cast<std::size_t>((t * Hqk + qh) * Dk);
            const std::size_t o_base = static_cast<std::size_t>((t * Hv + h) * Dv);
            for (std::int64_t r = 0; r < Dv; ++r) {
                double acc = 0.0;
                for (std::int64_t c = 0; c < Dk; ++c) {
                    acc += state[static_cast<std::size_t>(r * Dk + c)] *
                           q_logical[q_base + static_cast<std::size_t>(c)];
                }
                if (has_gate) {
                    const double logit =
                        static_cast<double>(in.gate[o_base + static_cast<std::size_t>(r)]);
                    acc *= 1.0 / (1.0 + std::exp(-logit));
                }
                result.out[o_base + static_cast<std::size_t>(r)] = acc;
            }
            if (record_snapshots) {
                const std::size_t snap_base =
                    static_cast<std::size_t>(t) * static_cast<std::size_t>(Hv * Dk * Dv) + state_base;
                for (std::int64_t i = 0; i < Dk * Dv; ++i) {
                    result.snapshots[snap_base + static_cast<std::size_t>(i)] =
                        state[static_cast<std::size_t>(i)];
                }
            }
        }
        for (std::int64_t i = 0; i < Dk * Dv; ++i) {
            result.final_state[state_base + static_cast<std::size_t>(i)] =
                state[static_cast<std::size_t>(i)];
        }
    }
    return result;
}

} // namespace ninfer::test::gdp_ref

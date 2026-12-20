#pragma once

// Written for NInfer-3090. NemoChonk parameter binding (slice S7a, #79):
// the logical parameter census of a Config (mirroring the converter's
// _expected allowlist in tools/convert/nemochonk.py, qscale mates excluded —
// the converter drops and counts them) and its binding through
// artifact::Binder. Structural only: binding records ParameterReferences
// (name, shape, residency intent) and allocates nothing. Device
// materialization strategy for the 63.4 GB checkpoint is undecided
// (docs/maintainer/nemochonk-model.md), there is no forward path yet, and
// no correctness claim is made (#68 open).

#include "artifact/binder.h"
#include "core/weight.h"
#include "models/nemochonk/config.h"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace ninfer::models::nemochonk {

// One logical parameter the converter emits for a Config, in converter
// census order. expert_bank marks the stacked MXFP4 expert banks
// (exact_format MXFP4); router_biases carry exact_format FP32.
struct ParameterSpec {
    std::string name;
    artifact::Shape shape;
    bool expert_bank = false;
    std::optional<QType> exact_format;
};

[[nodiscard]] std::vector<ParameterSpec> expected_parameters(const Config& config);

struct ConnectionWeights {
    artifact::ParameterReference reader;
    artifact::ParameterReference writer;
    artifact::ParameterReference discount;
};

struct GdpWeights {
    artifact::ParameterReference query;
    artifact::ParameterReference key;
    artifact::ParameterReference value;
    artifact::ParameterReference output_gate;
    artifact::ParameterReference output;
    artifact::ParameterReference q_conv;
    artifact::ParameterReference k_conv;
    artifact::ParameterReference v_conv;
    artifact::ParameterReference beta;
    artifact::ParameterReference decay;
    artifact::ParameterReference decay_a_log;
    artifact::ParameterReference decay_dt_bias;
    artifact::ParameterReference output_norm;
};

struct MqaWeights {
    artifact::ParameterReference query;
    artifact::ParameterReference key;
    artifact::ParameterReference value;
    artifact::ParameterReference output;
    artifact::ParameterReference indexer_query;
    artifact::ParameterReference indexer_key;
    artifact::ParameterReference indexer_weights;
    artifact::ParameterReference indexer_k_norm;
    artifact::ParameterReference indexer_k_norm_bias;
    artifact::ParameterReference q_input_norm;
    artifact::ParameterReference q_input_norm_bias;
};

struct MoeWeights {
    artifact::ParameterReference router;
    artifact::ParameterReference router_biases;
    artifact::ParameterReference down_projection;
    artifact::ParameterReference up_projection;
    artifact::ParameterReference expert_norm;
    artifact::ParameterReference shared_w1;
    artifact::ParameterReference shared_w2;
    artifact::ParameterReference pre_norm;
    artifact::ParameterReference shortcut_reader;
    artifact::ParameterReference experts_w1;  // MXFP4 bank [E*ffn_hidden, latent]
    artifact::ParameterReference experts_w2;  // MXFP4 bank [E*latent, ffn_hidden]
};

struct DenseWeights {
    artifact::ParameterReference w1;
    artifact::ParameterReference w2;
};

struct LayerWeights {
    std::uint32_t index = 0;  // physical layer index == opening slot index
    std::optional<GdpWeights> gdp;
    std::optional<MqaWeights> mqa;
    std::optional<artifact::ParameterReference> attention_norm;
    std::optional<ConnectionWeights> attention_connection;
    std::optional<artifact::ParameterReference> ffn_norm;
    std::optional<ConnectionWeights> ffn_connection;
    std::optional<MoeWeights> moe;
    std::optional<DenseWeights> dense;
};

// Every census parameter bound, in census order in `references`, plus the
// structured per-layer view over the same references.
struct BoundParameters {
    artifact::ParameterReference token_embedding;
    artifact::ParameterReference output_head;
    artifact::ParameterReference final_norm;
    artifact::ParameterReference readout_logit;
    std::vector<LayerWeights> layers;
    std::vector<artifact::ParameterReference> references;
};

// Binds every expected parameter (Device residency intent, exact formats for
// the MXFP4 banks and the FP32 router biases). Throws ArtifactError naming
// the parameter on a missing binding or a shape/format mismatch.
[[nodiscard]] BoundParameters bind_parameters(artifact::Binder& binder, const Config& config);

// True when the artifact's text component carries the NemoChonk config pair
// (slice S7b, #79): Engine dispatch recognition only — no materialization or
// forward path exists yet (#68 open).
[[nodiscard]] bool is_nemochonk(const artifact::Reader& reader);

}  // namespace ninfer::models::nemochonk

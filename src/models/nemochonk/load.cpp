// Written for NInfer-3090. NemoChonk parameter census + binding (slice S7a,
// #79) and MXFP4 expert-bank binding (#77 S4, see load.h). The census mirrors the converter's _expected allowlist
// (tools/convert/nemochonk.py): direct tensors by logical name/shape, the two
// stacked MXFP4 expert banks per MoE layer, qscale mates excluded (dropped
// and counted by the converter). GDP key/value (and k/v conv, beta) carry
// the householder multiple exactly as censused there; which axis the
// multiple runs along is UNVERIFIED (converter note), recorded here as shape
// census only.

#include "models/nemochonk/model.h"
#include "models/nemochonk/load.h"

#include <cstdint>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace ninfer::models::nemochonk {
namespace {

using artifact::Shape;
using artifact::ArtifactError;

std::string layer_prefix(std::uint32_t index) {
    return "text/layers/" + std::to_string(index);
}

void connection_specs(std::vector<ParameterSpec>& specs, const std::string& prefix,
                      std::uint64_t streams) {
    specs.push_back({prefix + "/reader", {streams}, false, std::nullopt, ParamFamily::NormConnection});
    specs.push_back({prefix + "/writer", {streams}, false, std::nullopt, ParamFamily::NormConnection});
    specs.push_back({prefix + "/discount", {streams}, false, std::nullopt, ParamFamily::NormConnection});
}

// One complete stored object, the inkling2 loader's whole_parent pattern: a bank view
// covering anything else (a row slice, several parents) has no single code/scale plane
// pair to split.
const WeightParent& whole_parent(const BoundWeight& weight) {
    if (weight.view.parts.size() != 1 || !is_complete_weight(weight.view)) {
        throw ArtifactError(weight.name + ": must be one complete stored object");
    }
    return *weight.view.parts.front().parent;
}

struct Planes {
    const std::uint8_t* codes = nullptr;
    const std::uint8_t* scales = nullptr;
};

// The code/scale plane bases of one bank parent, checked against the config-derived
// shape. Scales sit at the geometry's 256-byte-aligned scale offset in natural UE8M0
// order (x1 per 32 values, weight_view.cpp's Mxfp4Planes): no swizzle, no divisor.
Planes bank_planes(const BoundWeight& weight, std::uint64_t rows, std::uint64_t cols) {
    const WeightParent& parent = whole_parent(weight);
    const WeightGeometry& geometry = parent.geometry;
    if (geometry.format != QType::MXFP4 || geometry.layout != QuantLayout::Mxfp4Planes) {
        throw ArtifactError(weight.name + ": the expert bank must be mxfp4_planes_v1 MXFP4");
    }
    if (geometry.shape.size() != 2 || geometry.shape[0] != rows || geometry.shape[1] != cols) {
        throw ArtifactError(weight.name + ": expert bank shape does not match config experts/latent/ffn_hidden");
    }
    if (parent.data == nullptr) {
        throw ArtifactError(weight.name + ": expert bank is not resident");
    }
    const auto* codes = reinterpret_cast<const std::uint8_t*>(parent.data);
    const std::uint8_t* scales = codes + geometry.scale_offset;
    if (reinterpret_cast<std::uintptr_t>(codes) % 16 != 0 || reinterpret_cast<std::uintptr_t>(scales) % 16 != 0) {
        throw ArtifactError(weight.name + ": expert bank planes must be 16-byte aligned");
    }
    return {codes, scales};
}

void require_config(const Config& config) {
    if (config.experts == 0 || config.moe_latent == 0 || config.ffn_hidden == 0 ||
        config.moe_latent % 32 != 0 || config.ffn_hidden % 32 != 0) {
        throw ArtifactError("nemochonk: MXFP4 expert banks need experts, moe_latent and ffn_hidden, the last two multiples of 32");
    }
}

}  // namespace

std::vector<ParameterSpec> expected_parameters(const Config& c) {
    const std::uint64_t h = c.hidden_size;
    std::vector<ParameterSpec> specs;
    specs.push_back({"text/token_embedding", {c.vocab_size, h}, false, std::nullopt, ParamFamily::Global});
    specs.push_back({"text/output_head", {c.vocab_size, h}, false, std::nullopt, ParamFamily::Global});
    specs.push_back({"text/final_norm", {h}, false, std::nullopt, ParamFamily::Global});
    specs.push_back({"text/readout_logit", {c.streams}, false, std::nullopt, ParamFamily::Global});

    for (const LayerBinding& layer : c.layers) {
        const std::string L = layer_prefix(layer.index);
        if (layer.attention == AttentionKind::Gdp) {
            const std::uint64_t q = std::uint64_t(c.gdp_heads) * c.gdp_dk;
            const std::uint64_t v = std::uint64_t(c.gdp_heads) * c.gdp_dv;
            const std::uint64_t house = c.gdp_householder;
            const std::string g = L + "/gdp";
            specs.push_back({g + "/query", {q, h}, false, std::nullopt, ParamFamily::Gdp});
            specs.push_back({g + "/key", {q * house, h}, false, std::nullopt, ParamFamily::Gdp});
            specs.push_back({g + "/value", {v * house, h}, false, std::nullopt, ParamFamily::Gdp});
            specs.push_back({g + "/output_gate", {v, h}, false, std::nullopt, ParamFamily::Gdp});
            specs.push_back({g + "/output", {h, v}, false, std::nullopt, ParamFamily::Gdp});
            specs.push_back({g + "/q_conv", {q, c.gdp_conv_kernel}, false, std::nullopt, ParamFamily::Gdp});
            specs.push_back({g + "/k_conv", {q * house, c.gdp_conv_kernel}, false, std::nullopt, ParamFamily::Gdp});
            specs.push_back({g + "/v_conv", {v * house, c.gdp_conv_kernel}, false, std::nullopt, ParamFamily::Gdp});
            specs.push_back({g + "/beta", {std::uint64_t(c.gdp_heads) * house, h}, false,
                             std::nullopt, ParamFamily::Gdp});
            specs.push_back({g + "/decay", {c.gdp_heads, h}, false, std::nullopt, ParamFamily::Gdp});
            specs.push_back({g + "/decay_a_log", {c.gdp_heads}, false, std::nullopt, ParamFamily::Gdp});
            specs.push_back({g + "/decay_dt_bias", {c.gdp_heads}, false, std::nullopt, ParamFamily::Gdp});
            specs.push_back({g + "/output_norm", {v}, false, std::nullopt, ParamFamily::Gdp});
        } else if (layer.attention == AttentionKind::Mqa) {
            const std::uint64_t rows_q = std::uint64_t(c.mqa_q_heads) * c.mqa_head_dim;
            const std::uint64_t rows_kv = std::uint64_t(c.mqa_kv_heads) * c.mqa_head_dim;
            const std::uint64_t idx_q = std::uint64_t(c.indexer_heads) * c.indexer_dim;
            const std::string a = L + "/attention";
            specs.push_back({a + "/query", {rows_q, h}, false, std::nullopt, ParamFamily::Mqa});
            specs.push_back({a + "/key", {rows_kv, h}, false, std::nullopt, ParamFamily::Mqa});
            specs.push_back({a + "/value", {rows_kv, h}, false, std::nullopt, ParamFamily::Mqa});
            specs.push_back({a + "/output", {h, rows_q}, false, std::nullopt, ParamFamily::Mqa});
            specs.push_back({a + "/indexer/query", {idx_q, h}, false, std::nullopt, ParamFamily::Mqa});
            specs.push_back({a + "/indexer/key", {c.indexer_dim, h}, false, std::nullopt, ParamFamily::Mqa});
            specs.push_back({a + "/indexer/weights", {c.indexer_heads, h}, false, std::nullopt, ParamFamily::Mqa});
            specs.push_back({a + "/indexer/k_norm", {c.indexer_dim}, false, std::nullopt, ParamFamily::Mqa});
            specs.push_back({a + "/indexer/k_norm_bias", {c.indexer_dim}, false, std::nullopt, ParamFamily::Mqa});
            specs.push_back({a + "/indexer/q_input_norm", {h}, false, std::nullopt, ParamFamily::Mqa});
            specs.push_back({a + "/indexer/q_input_norm_bias", {h}, false, std::nullopt, ParamFamily::Mqa});
        }
        if (layer.attention) {
            specs.push_back({L + "/attention_norm", {h}, false, std::nullopt, ParamFamily::NormConnection});
            connection_specs(specs, L + "/attention_connection", c.streams);
        }
        if (layer.ffn == FfnKind::Moe) {
            const std::string m = L + "/moe";
            specs.push_back({L + "/ffn_norm", {h}, false, std::nullopt, ParamFamily::NormConnection});
            connection_specs(specs, L + "/ffn_connection", c.streams);
            specs.push_back({m + "/router", {c.experts, h}, false, std::nullopt, ParamFamily::MoeNonExpert});
            specs.push_back({m + "/router_biases", {c.experts}, false, QType::FP32, ParamFamily::MoeNonExpert});
            specs.push_back({m + "/down_projection", {c.moe_latent, h}, false, std::nullopt, ParamFamily::MoeNonExpert});
            specs.push_back({m + "/up_projection", {h, c.moe_latent}, false, std::nullopt, ParamFamily::MoeNonExpert});
            specs.push_back({m + "/expert_norm", {c.moe_latent}, false, std::nullopt, ParamFamily::MoeNonExpert});
            specs.push_back({m + "/shared/w1", {c.ffn_hidden, h}, false, std::nullopt, ParamFamily::MoeNonExpert});
            specs.push_back({m + "/shared/w2", {h, c.ffn_hidden}, false, std::nullopt, ParamFamily::MoeNonExpert});
            specs.push_back({m + "/pre_norm", {h}, false, std::nullopt, ParamFamily::MoeNonExpert});
            specs.push_back({m + "/shortcut_reader", {c.streams}, false, std::nullopt, ParamFamily::MoeNonExpert});
            specs.push_back({m + "/experts/w1",
                             {std::uint64_t(c.experts) * c.ffn_hidden, c.moe_latent}, true,
                             QType::MXFP4, ParamFamily::ExpertBank});
            specs.push_back({m + "/experts/w2",
                             {std::uint64_t(c.experts) * c.moe_latent, c.ffn_hidden}, true,
                             QType::MXFP4, ParamFamily::ExpertBank});
        } else if (layer.ffn == FfnKind::Dense) {
            specs.push_back({L + "/ffn_norm", {h}, false, std::nullopt, ParamFamily::NormConnection});
            connection_specs(specs, L + "/ffn_connection", c.streams);
            specs.push_back({L + "/mlp/w1", {c.dense_hidden, h}, false, std::nullopt, ParamFamily::Dense});
            specs.push_back({L + "/mlp/w2", {h, c.dense_hidden}, false, std::nullopt, ParamFamily::Dense});
        }
    }
    return specs;
}

BoundParameters bind_parameters(artifact::Binder& binder, const Config& config) {
    return bind_parameters(binder, config, PlacementPolicy{});
}

BoundParameters bind_parameters(artifact::Binder& binder, const Config& config,
                                const PlacementPolicy& policy) {
    const std::vector<ParameterSpec> specs = expected_parameters(config);
    BoundParameters bound;
    bound.references.reserve(specs.size());
    std::unordered_map<std::string, artifact::ParameterReference> by_name;
    by_name.reserve(specs.size());
    for (const ParameterSpec& spec : specs) {
        artifact::ParameterReference ref = binder.parameter(
            spec.name, spec.shape, policy.residency_for(spec.family), spec.exact_format);
        by_name.emplace(spec.name, ref);
        bound.references.push_back(std::move(ref));
    }
    const auto get = [&](const std::string& name) { return by_name.at(name); };
    const auto connection = [&](const std::string& prefix) {
        return ConnectionWeights{get(prefix + "/reader"), get(prefix + "/writer"),
                                 get(prefix + "/discount")};
    };
    bound.token_embedding = get("text/token_embedding");
    bound.output_head = get("text/output_head");
    bound.final_norm = get("text/final_norm");
    bound.readout_logit = get("text/readout_logit");
    for (const LayerBinding& layer : config.layers) {
        const std::string L = layer_prefix(layer.index);
        LayerWeights w;
        w.index = layer.index;
        if (layer.attention == AttentionKind::Gdp) {
            const std::string g = L + "/gdp";
            w.gdp = GdpWeights{get(g + "/query"), get(g + "/key"), get(g + "/value"),
                               get(g + "/output_gate"), get(g + "/output"), get(g + "/q_conv"),
                               get(g + "/k_conv"), get(g + "/v_conv"), get(g + "/beta"),
                               get(g + "/decay"), get(g + "/decay_a_log"),
                               get(g + "/decay_dt_bias"), get(g + "/output_norm")};
        } else if (layer.attention == AttentionKind::Mqa) {
            const std::string a = L + "/attention";
            w.mqa = MqaWeights{get(a + "/query"), get(a + "/key"), get(a + "/value"),
                               get(a + "/output"), get(a + "/indexer/query"),
                               get(a + "/indexer/key"), get(a + "/indexer/weights"),
                               get(a + "/indexer/k_norm"), get(a + "/indexer/k_norm_bias"),
                               get(a + "/indexer/q_input_norm"),
                               get(a + "/indexer/q_input_norm_bias")};
        }
        if (layer.attention) {
            w.attention_norm = get(L + "/attention_norm");
            w.attention_connection = connection(L + "/attention_connection");
        }
        if (layer.ffn == FfnKind::Moe) {
            const std::string m = L + "/moe";
            w.ffn_norm = get(L + "/ffn_norm");
            w.ffn_connection = connection(L + "/ffn_connection");
            w.moe = MoeWeights{get(m + "/router"), get(m + "/router_biases"),
                               get(m + "/down_projection"), get(m + "/up_projection"),
                               get(m + "/expert_norm"), get(m + "/shared/w1"),
                               get(m + "/shared/w2"), get(m + "/pre_norm"),
                               get(m + "/shortcut_reader"), get(m + "/experts/w1"),
                               get(m + "/experts/w2")};
        } else if (layer.ffn == FfnKind::Dense) {
            w.ffn_norm = get(L + "/ffn_norm");
            w.ffn_connection = connection(L + "/ffn_connection");
            w.dense = DenseWeights{get(L + "/mlp/w1"), get(L + "/mlp/w2")};
        }
        bound.layers.push_back(std::move(w));
    }
    return bound;
}

bool is_nemochonk(const artifact::Reader& reader) { return is_nemochonk_config(reader.directory()); }

MoeLayerWeights bind_moe_layer_weights(artifact::Binder& binder, std::uint32_t layer, const Config& config,
                                       std::vector<artifact::ParameterReference>& references,
                                       const PlacementPolicy& policy) {
    require_config(config);
    const std::uint64_t experts = config.experts, latent = config.moe_latent, inter = config.ffn_hidden;
    const std::string prefix = "text/layers/" + std::to_string(layer) + "/moe/experts/";
    MoeLayerWeights weights;
    weights.w1 = references.size();
    references.push_back(binder.parameter(prefix + "w1", {experts * inter, latent}, policy.expert_bank, QType::MXFP4));
    weights.w2 = references.size();
    references.push_back(binder.parameter(prefix + "w2", {experts * latent, inter}, policy.expert_bank, QType::MXFP4));
    return weights;
}

ops::SituExpertBank bind_bank(const std::vector<BoundWeight>& bound, const MoeLayerWeights& weights, const Config& config) {
    require_config(config);
    if (weights.gate_up_scale != kNoWeight || weights.down_scale != kNoWeight) {
        throw ArtifactError("nemochonk: MXFP4 expert banks take no per-expert multipliers");
    }
    if (weights.w1 >= bound.size() || weights.w2 >= bound.size()) {
        throw ArtifactError("nemochonk: expert bank index out of range");
    }
    const std::uint64_t experts = config.experts, latent = config.moe_latent, inter = config.ffn_hidden;
    const Planes w1 = bank_planes(bound.at(weights.w1), experts * inter, latent);
    const Planes w2 = bank_planes(bound.at(weights.w2), experts * latent, inter);

    ops::SituExpertBank bank;
    bank.format = QType::MXFP4;
    bank.mxfp4_w1 = w1.codes;
    bank.mxfp4_w1_scales = w1.scales;
    bank.mxfp4_w2 = w2.codes;
    bank.mxfp4_w2_scales = w2.scales;
    bank.experts = static_cast<std::int32_t>(config.experts);
    bank.hidden = static_cast<std::int32_t>(config.moe_latent);
    bank.intermediate = static_cast<std::int32_t>(config.ffn_hidden);
    return bank;
}

}  // namespace ninfer::models::nemochonk

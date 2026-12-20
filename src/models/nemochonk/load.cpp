// Written for NInfer-3090. NemoChonk MoE expert-bank binding; see load.h.

#include "models/nemochonk/load.h"

#include <cstdint>
#include <stdexcept>
#include <utility>

namespace ninfer::models::nemochonk {
namespace {

using artifact::ArtifactError;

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

MoeLayerWeights bind_moe_layer_weights(artifact::Binder& binder, std::uint32_t layer, const Config& config,
                                       std::vector<artifact::ParameterReference>& references) {
    require_config(config);
    const std::uint64_t experts = config.experts, latent = config.moe_latent, inter = config.ffn_hidden;
    const std::string prefix = "text/layers/" + std::to_string(layer) + "/moe/experts/";
    MoeLayerWeights weights;
    weights.w1 = references.size();
    references.push_back(binder.parameter(prefix + "w1", {experts * inter, latent}, artifact::Residency::Device, QType::MXFP4));
    weights.w2 = references.size();
    references.push_back(binder.parameter(prefix + "w2", {experts * latent, inter}, artifact::Residency::Device, QType::MXFP4));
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

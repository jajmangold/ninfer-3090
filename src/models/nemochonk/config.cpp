// Written for NInfer-3090. The pattern follows src/models/inkling2/config.cpp.

#include "models/nemochonk/config.h"

#include <cmath>
#include <limits>
#include <string>

namespace ninfer::models::nemochonk {
namespace {

using artifact::ArtifactError;
using artifact::Json;

constexpr const char* kArchitecture = "nemochonk";
constexpr const char* kModelType    = "nemochonk_text";

std::uint32_t integer(const Json& value, std::string_view label, bool positive = true) {
    const auto n = artifact::require_u64(value, label, positive);
    if (n > std::numeric_limits<std::uint32_t>::max()) { throw ArtifactError(std::string(label) + ": exceeds u32"); }
    return static_cast<std::uint32_t>(n);
}

std::uint32_t dimension(const Json& config, const char* name) { return integer(config.at(name), name); }

float real(const Json& config, const char* name, bool positive = true) {
    const auto& value = config.at(name);
    if (!value.is_number()) { throw ArtifactError(std::string(name) + " must be a real value"); }
    const float result = value.get<float>();
    if (!std::isfinite(result) || (positive ? result <= 0 : result < 0)) {
        throw ArtifactError(std::string(name) + " must be finite" + (positive ? " and positive" : " and non-negative"));
    }
    return result;
}

Config build(const Json& v) {
    if (v.at("architecture") != kArchitecture || v.at("model_type") != kModelType) {
        throw ArtifactError("text component is not NemoChonk");
    }
    Config c;
    c.streams = dimension(v, "streams");
    if (c.streams != 3) { throw ArtifactError("streams: the wide-residual spec fixes 3 streams"); }
    c.hidden_size   = dimension(v, "hidden_size");
    c.vocab_size    = dimension(v, "vocab_size");
    c.rms_norm_eps  = real(v, "rms_norm_eps");
    c.gdp_heads       = dimension(v, "gdp_heads");
    c.gdp_dk          = dimension(v, "gdp_dk");
    c.gdp_dv          = dimension(v, "gdp_dv");
    c.gdp_conv_kernel = dimension(v, "gdp_conv_kernel");
    c.gdp_householder = dimension(v, "gdp_householder");
    c.mqa_q_heads    = dimension(v, "mqa_q_heads");
    c.mqa_kv_heads   = dimension(v, "mqa_kv_heads");
    c.mqa_head_dim   = dimension(v, "mqa_head_dim");
    c.indexer_heads  = dimension(v, "indexer_heads");
    c.indexer_dim    = dimension(v, "indexer_dim");
    c.indexer_topk   = dimension(v, "indexer_topk");
    c.experts          = dimension(v, "experts");
    c.experts_per_token = dimension(v, "experts_per_token");
    c.moe_latent       = dimension(v, "moe_latent");
    c.ffn_hidden       = dimension(v, "ffn_hidden");
    c.dense_hidden     = dimension(v, "dense_hidden");
    c.routed_scale     = real(v, "routed_scale");
    const auto& pattern = v.at("hybrid_layer_pattern");
    if (!pattern.is_string()) { throw ArtifactError("hybrid_layer_pattern must be a string"); }
    c.pattern   = pattern.get<std::string>();
    c.layers    = parse_pattern(c.pattern);
    c.num_slots = static_cast<std::uint32_t>(c.pattern.size());
    return c;
}

}  // namespace

std::uint32_t Config::count_attention(AttentionKind kind) const noexcept {
    std::uint32_t n = 0;
    for (const LayerBinding& layer : layers) { if (layer.attention == kind) { ++n; } }
    return n;
}

std::uint32_t Config::count_ffn(FfnKind kind) const noexcept {
    std::uint32_t n = 0;
    for (const LayerBinding& layer : layers) { if (layer.ffn == kind) { ++n; } }
    return n;
}

std::vector<LayerBinding> parse_pattern(std::string_view pattern) {
    if (pattern.empty()) { throw ArtifactError("hybrid_layer_pattern: empty pattern"); }
    std::vector<LayerBinding> layers;
    std::optional<LayerBinding> open;
    const auto flush = [&]() {
        if (open) { layers.push_back(*open); open.reset(); }
    };
    for (std::size_t i = 0; i < pattern.size(); ++i) {
        const char slot = pattern[i];
        const auto index = static_cast<std::uint32_t>(i);
        switch (slot) {
            case 'M':
            case '*':
                flush();
                open = LayerBinding{index, slot == 'M' ? AttentionKind::Gdp : AttentionKind::Mqa, std::nullopt};
                break;
            case 'E':
                if (!open) { throw ArtifactError("hybrid_layer_pattern: E slot without an open attention layer"); }
                if (open->ffn) { throw ArtifactError("hybrid_layer_pattern: second E slot for one layer"); }
                open->ffn = FfnKind::Moe;
                break;
            case '-':
                flush();
                layers.push_back(LayerBinding{index, std::nullopt, FfnKind::Dense});
                break;
            default:
                throw ArtifactError(std::string("hybrid_layer_pattern: unknown symbol '") + slot + "'");
        }
    }
    flush();
    return layers;
}

bool is_nemochonk_config(const artifact::Directory& directory) {
    if (!directory.components.contains("text")) { return false; }
    const auto& config = directory.component("text").config;
    return config.contains("model_type") && config.at("model_type") == kModelType;
}

Config parse_config(const Json& value) {
    try {
        return build(value);
    } catch (const std::exception& error) {
        throw ArtifactError(std::string("NemoChonk config: ") + error.what());
    }
}

}  // namespace ninfer::models::nemochonk

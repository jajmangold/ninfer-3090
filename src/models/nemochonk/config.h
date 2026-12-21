#pragma once

// Written for NInfer-3090. NemoChonk's text config as the converter writes it
// (tools/convert/nemochonk.py), and the hybrid layer pattern grouping of
// docs/maintainer/nemochonk-model.md: the 72-char pattern is a sequence of
// sublayer slots; an M/* slot opens a physical layer (named by its slot
// index), a following E slot joins it as the MoE FFN, and a '-' slot is a
// standalone dense-FFN layer.

#include "artifact/schema.h"

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::models::nemochonk {

enum class AttentionKind { Gdp, Mqa };
enum class FfnKind { Moe, Dense };

struct LayerBinding {
    std::uint32_t index = 0;  // physical layer index == opening slot index
    std::optional<AttentionKind> attention;
    std::optional<FfnKind> ffn;
};

struct Config {
    std::uint32_t hidden_size = 0, vocab_size = 0, num_slots = 0;
    float rms_norm_eps = 0;
    std::uint32_t streams = 0;  // wide-residual stream count; the spec fixes 3
    // GDP (gated delta product) block.
    std::uint32_t gdp_heads = 0, gdp_dk = 0, gdp_dv = 0, gdp_conv_kernel = 0, gdp_householder = 0;
    // MQA sparse attention block with its DSA indexer.
    std::uint32_t mqa_q_heads = 0, mqa_kv_heads = 0, mqa_head_dim = 0;
    std::uint32_t indexer_heads = 0, indexer_dim = 0, indexer_topk = 0;
    // MoE and dense FFN blocks.
    std::uint32_t experts = 0, experts_per_token = 0, moe_latent = 0;
    std::uint32_t ffn_hidden = 0, dense_hidden = 0;
    float routed_scale = 0;

    std::string pattern;  // hybrid_layer_pattern: one char per slot (M/* attention, E MoE, - dense)
    std::vector<LayerBinding> layers;  // physical layers, ascending index

    [[nodiscard]] std::uint32_t count_attention(AttentionKind kind) const noexcept;
    [[nodiscard]] std::uint32_t count_ffn(FfnKind kind) const noexcept;
};

// The grouping rule above. Throws ArtifactError on an empty pattern, an
// unknown symbol, an E slot with no open attention layer, or a second E
// slot for the same layer.
[[nodiscard]] std::vector<LayerBinding> parse_pattern(std::string_view pattern);

[[nodiscard]] bool is_nemochonk_config(const artifact::Directory& directory);
[[nodiscard]] Config parse_config(const artifact::Json& config);

}  // namespace ninfer::models::nemochonk

// Written for NInfer-3090.
//
// NemoChonk's hybrid layer pattern (docs/maintainer/nemochonk-model.md): the
// 72-char pattern is a slot sequence; an M/* slot opens a physical layer, a
// following E slot joins it as the MoE FFN, and '-' is a standalone dense
// layer. The real pattern must yield 44 layers (32 GDP, 8 MQA attentions;
// 28 MoE, 4 dense FFNs), E-slot indices own no layer, and malformed patterns
// are rejected.

#include "models/nemochonk/config.h"

#include <cstdint>
#include <cstdio>
#include <string>

namespace {

using ninfer::models::nemochonk::AttentionKind;
using ninfer::models::nemochonk::Config;
using ninfer::models::nemochonk::FfnKind;

int failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAILED: %s\n", what);
        ++failures;
    }
}

template <typename F>
bool throws(F&& f) {
    try {
        f();
    } catch (const std::exception&) {
        return true;
    }
    return false;
}

const char* kPattern =
    "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";

const ninfer::models::nemochonk::LayerBinding* at(const Config& c, std::uint32_t index) {
    for (const auto& layer : c.layers) {
        if (layer.index == index) { return &layer; }
    }
    return nullptr;
}

}  // namespace

int main() {
    using namespace ninfer::models::nemochonk;

    // The real pattern, through parse_config with the checkpoint's dimensions.
    std::string json_text = R"({
        "architecture": "nemochonk", "model_type": "nemochonk_text",
        "hidden_size": 3072, "vocab_size": 262144, "rms_norm_eps": 1e-5, "streams": 3,
        "gdp_heads": 24, "gdp_dk": 128, "gdp_dv": 64, "gdp_conv_kernel": 4, "gdp_householder": 3,
        "mqa_q_heads": 16, "mqa_kv_heads": 1, "mqa_head_dim": 256,
        "indexer_heads": 4, "indexer_dim": 128, "indexer_topk": 2048,
        "experts": 512, "experts_per_token": 10, "moe_latent": 768,
        "ffn_hidden": 4096, "dense_hidden": 12288, "routed_scale": 3.16,
        "hybrid_layer_pattern": ")";
    json_text += kPattern;
    json_text += "\"}";
    const Config c = parse_config(ninfer::artifact::Json::parse(json_text));

    check(c.num_slots == 72, "pattern has 72 slots");
    check(c.layers.size() == 44, "pattern groups into 44 physical layers");
    check(c.count_attention(AttentionKind::Gdp) == 32, "32 GDP attention sublayers");
    check(c.count_attention(AttentionKind::Mqa) == 8, "8 MQA attention sublayers");
    check(c.count_ffn(FfnKind::Moe) == 28, "28 MoE FFN sublayers");
    check(c.count_ffn(FfnKind::Dense) == 4, "4 dense FFN sublayers");
    check(c.gdp_dv == 64 && c.experts == 512 && c.streams == 3, "dimensions round-trip");

    // Spot bindings pinned against the checkpoint census.
    check(at(c, 0) && at(c, 0)->attention == AttentionKind::Gdp && !at(c, 0)->ffn,
          "layer 0: GDP only (next slot is a dense layer)");
    check(at(c, 1) && !at(c, 1)->attention && at(c, 1)->ffn == FfnKind::Dense,
          "layer 1: standalone dense FFN");
    check(at(c, 5) && at(c, 5)->attention == AttentionKind::Mqa && at(c, 5)->ffn == FfnKind::Moe,
          "layer 5: MQA attention + following E slot's MoE");
    check(at(c, 7) && at(c, 7)->attention == AttentionKind::Gdp && at(c, 7)->ffn == FfnKind::Moe,
          "layer 7: GDP attention + MoE");
    check(at(c, 6) == nullptr, "slot 6 is an E slot: no physical layer 6");
    check(at(c, 71) && !at(c, 71)->attention && at(c, 71)->ffn == FfnKind::Dense,
          "layer 71: standalone dense FFN");
    bool ascending = true;
    for (std::size_t i = 1; i < c.layers.size(); ++i) {
        ascending = ascending && c.layers[i].index > c.layers[i - 1].index;
    }
    check(ascending, "layer indices strictly ascending");

    // Malformed patterns are rejected.
    check(throws([] { static_cast<void>(parse_pattern("")); }), "empty pattern rejected");
    check(throws([] { static_cast<void>(parse_pattern("EM")); }), "leading E slot rejected");
    check(throws([] { static_cast<void>(parse_pattern("MEE")); }), "second E slot for one layer rejected");
    check(throws([] { static_cast<void>(parse_pattern("MZ")); }), "unknown symbol rejected");
    check(throws([] {
              parse_config(ninfer::artifact::Json::parse(
                  R"({"architecture": "nemochonk", "model_type": "nemochonk_text", "streams": 4})"));
          }),
          "streams != 3 rejected (before any field reads fail the other way)");
    check(!throws([] { parse_pattern("M"); }), "single GDP slot is a valid one-layer pattern");
    check(!throws([] { parse_pattern("-"); }), "single dense slot is a valid one-layer pattern");

    if (failures != 0) {
        std::fprintf(stderr, "%d check(s) failed\n", failures);
        return 1;
    }
    std::printf("nemochonk config: all checks passed\n");
    return 0;
}

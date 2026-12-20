// Written for NInfer-3090.
//
// Slice S5 (#79): the python converter's emitted text config read back through the C++
// parser. tests/fixtures/nemochonk/text_config.json is serialized from the real converter
// path (tests/convert/nemochonk_fixture.py's toy checkpoint -> build_model -> Model.config
// in tools/convert/nemochonk.py); parse_config must recover it field-for-field. The toy
// pattern ME-M*E- groups into layer 0 GDP+MoE, layer 2 dense, layer 3 GDP only,
// layer 4 MQA+MoE, layer 6 dense (E slots 1 and 5 own no physical layer).

#include "models/nemochonk/config.h"

#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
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

const ninfer::models::nemochonk::LayerBinding* at(const Config& c, std::uint32_t index) {
    for (const auto& layer : c.layers) {
        if (layer.index == index) { return &layer; }
    }
    return nullptr;
}

}  // namespace

int main() {
    using namespace ninfer::models::nemochonk;

    const std::filesystem::path fixture = std::filesystem::path(NINFER_SOURCE_DIR) / "tests" /
                                          "fixtures" / "nemochonk" / "text_config.json";
    std::ifstream input(fixture, std::ios::binary);
    const std::string text{std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>()};
    check(!text.empty(), "converter-emitted text-config fixture is present and non-empty");
    if (text.empty()) {
        std::fprintf(stderr, "%d check(s) failed\n", failures);
        return 1;
    }

    const auto json = ninfer::artifact::Json::parse(text);
    check(json.is_object() && json.size() == 24, "fixture carries exactly the 24 contract fields");
    const Config c = parse_config(json);

    // Field-for-field against the python-emitted dict (nemochonk_fixture constants).
    check(c.hidden_size == 64, "hidden_size round-trips");
    check(c.vocab_size == 128, "vocab_size round-trips");
    check(c.rms_norm_eps == 1e-5f, "rms_norm_eps round-trips bit-exact (F32)");
    check(c.streams == 3, "streams round-trips");
    check(c.gdp_heads == 4 && c.gdp_dk == 16 && c.gdp_dv == 8, "GDP head dims round-trip");
    check(c.gdp_conv_kernel == 4 && c.gdp_householder == 2, "GDP conv/householder round-trip");
    check(c.mqa_q_heads == 4 && c.mqa_kv_heads == 1 && c.mqa_head_dim == 16, "MQA dims round-trip");
    check(c.indexer_heads == 2 && c.indexer_dim == 8 && c.indexer_topk == 16, "indexer dims round-trip");
    check(c.experts == 4 && c.experts_per_token == 2 && c.moe_latent == 32, "MoE dims round-trip");
    check(c.ffn_hidden == 64 && c.dense_hidden == 96, "FFN dims round-trip");
    check(c.routed_scale == 3.16f, "routed_scale round-trips bit-exact (F32)");
    check(c.pattern == "ME-M*E-", "hybrid_layer_pattern round-trips");

    // The toy pattern's grouping, through the same parse_config.
    check(c.num_slots == 7, "toy pattern has 7 slots");
    check(c.layers.size() == 5, "toy pattern groups into 5 physical layers");
    check(c.count_attention(AttentionKind::Gdp) == 2, "2 GDP attention sublayers");
    check(c.count_attention(AttentionKind::Mqa) == 1, "1 MQA attention sublayer");
    check(c.count_ffn(FfnKind::Moe) == 2, "2 MoE FFN sublayers");
    check(c.count_ffn(FfnKind::Dense) == 2, "2 dense FFN sublayers");
    check(at(c, 0) && at(c, 0)->attention == AttentionKind::Gdp && at(c, 0)->ffn == FfnKind::Moe,
          "layer 0: GDP attention + following E slot's MoE");
    check(at(c, 2) && !at(c, 2)->attention && at(c, 2)->ffn == FfnKind::Dense,
          "layer 2: standalone dense FFN");
    check(at(c, 3) && at(c, 3)->attention == AttentionKind::Gdp && !at(c, 3)->ffn,
          "layer 3: GDP only (next slot opens an MQA layer)");
    check(at(c, 4) && at(c, 4)->attention == AttentionKind::Mqa && at(c, 4)->ffn == FfnKind::Moe,
          "layer 4: MQA attention + MoE");
    check(at(c, 6) && !at(c, 6)->attention && at(c, 6)->ffn == FfnKind::Dense,
          "layer 6: standalone dense FFN");
    check(at(c, 1) == nullptr && at(c, 5) == nullptr, "E slots 1 and 5 own no physical layer");

    if (failures != 0) {
        std::fprintf(stderr, "%d check(s) failed\n", failures);
        return 1;
    }
    std::printf("nemochonk config round-trip: all checks passed\n");
    return 0;
}

// Written for NInfer-3090.
//
// Slice S7b (#79): Engine dispatch recognition for NemoChonk artifacts.
// Structural only (no materialization, no forward, no correctness claim):
//  1. is_nemochonk(Reader) recognises an artifact whose text config is the
//     converter fixture (architecture/model_type nemochonk pair).
//  2. The registry resolves ("nemochonk", "nemochonk_text") to
//     Architecture::NemoChonk and names it "nemochonk".
//  3. Negative control: the same artifact with model_type mutated to
//     qwen3_5_text is NOT recognised as NemoChonk.
//  4. Regression: a bogus architecture pair still throws invalid_argument.

#include "artifact/reader.h"
#include "artifact/schema.h"
#include "models/nemochonk/model.h"
#include "models/registry.h"

#include <array>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <random>
#include <stdexcept>
#include <string>

namespace {

using ninfer::artifact::Json;

int failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAILED: %s\n", what);
        ++failures;
    }
}

std::string read_file(const std::filesystem::path& path) {
    std::ifstream input(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>()};
}

// Writes a minimal single-file artifact carrying only components.text.config.
std::filesystem::path write_config_artifact(const Json& config) {
    std::random_device entropy;
    const auto dir = std::filesystem::temp_directory_path() /
                     ("ninfer-nemochonk-dispatch-" + std::to_string(entropy()));
    std::filesystem::create_directory(dir);
    const auto entry = dir / "model.ninfer";

    Json root;
    root["components"] = {{"text", {{"config", config}, {"resources", Json::object()}}}};
    root["objects"] = Json::array(
        {{{"id", "o0"},
          {"kind", "tensor"},
          {"shape", Json::array({1})},
          {"format", "bf16"},
          {"layout", "contiguous_le_v1"},
          {"offset", 0},
          {"bytes", 2}}});
    root["bindings"] = Json::object({{"dispatch/fixture_dummy", {{"object", "o0"}}}});
    root["uses"] = Json::array();
    root["files"] = Json::array({{{"path", nullptr}, {"payload_bytes", 4096}}});
    root["metadata"] = {{"name", "nemochonk-dispatch-test"}};

    const std::string text = root.dump();
    std::array<std::byte, 32> header{};
    const std::array<unsigned char, 8> magic = {'N', 'I', 'N', 'F', 'E', 'R', 0, 3};
    for (std::size_t i = 0; i < magic.size(); ++i) {
        header[i] = std::byte(magic[i]);
    }
    for (int i = 0; i < 8; ++i) {
        header[8 + i] = std::byte((text.size() >> (8 * i)) & 255);
    }
    header[16] = std::byte{0x71};
    std::ofstream file(entry, std::ios::binary | std::ios::trunc);
    file.write(reinterpret_cast<const char*>(header.data()),
               static_cast<std::streamsize>(header.size()));
    file.write(text.data(), static_cast<std::streamsize>(text.size()));
    const std::size_t position = 32 + text.size();
    const std::size_t aligned = (position + 4095) / 4096 * 4096;
    file.write(std::string(aligned - position, '\0').data(),
               static_cast<std::streamsize>(aligned - position));
    file.write(std::string(4096, '\0').data(), 4096);
    return entry;
}

}  // namespace

int main() {
    using namespace ninfer::models;
    using namespace ninfer::models::nemochonk;

    const std::filesystem::path fixture_dir = std::filesystem::path(NINFER_SOURCE_DIR) /
                                              "tests" / "fixtures" / "nemochonk";
    const std::string config_text = read_file(fixture_dir / "text_config.json");
    check(!config_text.empty(), "text-config fixture present");
    const Json config = Json::parse(config_text);

    const auto nemo_path = write_config_artifact(config);
    {
        const ninfer::artifact::Reader reader(nemo_path);
        check(is_nemochonk(reader), "nemochonk fake artifact recognised");
    }

    Json mutated = config;
    mutated["model_type"] = "qwen3_5_text";
    const auto other_path = write_config_artifact(mutated);
    {
        const ninfer::artifact::Reader reader(other_path);
        check(!is_nemochonk(reader), "qwen3_5_text artifact not recognised as nemochonk");
    }

    check(resolve_architecture("nemochonk", "nemochonk_text") == Architecture::NemoChonk,
          "registry resolves nemochonk pair");
    check(architecture_name(Architecture::NemoChonk) == "nemochonk",
          "registry names nemochonk");

    bool threw = false;
    try {
        (void)resolve_architecture("bogus", "x");
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    check(threw, "bogus pair still throws invalid_argument");

    if (failures != 0) {
        std::fprintf(stderr, "%d check(s) failed\n", failures);
        return 1;
    }
    std::printf("ok nemochonk dispatch recognition + registry (S7b)\n");
    return 0;
}

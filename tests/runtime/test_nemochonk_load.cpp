// Written for NInfer-3090.
//
// Slice S7a (#79): NemoChonk parameter binding, structural only (no forward,
// no device materialization, no correctness claim — #68 stays open).
//  1. expected_parameters(parse_config(fixture)) must equal the converter's
//     Model.parameters census (tests/fixtures/nemochonk/parameters.json,
//     generated from the toy checkpoint through the real build_model path):
//     same names, same shapes, same MXFP4 bank flags, census order aside.
//  2. bind_parameters over a fake artifact carrying exactly the fixture
//     census must succeed and reference every parameter.
//  3. Refusals: a config whose bank shape disagrees with the artifact, and
//     an artifact missing one binding, both throw ArtifactError.

#include "artifact/binder.h"
#include "artifact/schema.h"
#include "models/nemochonk/config.h"
#include "models/nemochonk/model.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <random>
#include <set>
#include <string>
#include <vector>

namespace {

using ninfer::artifact::ArtifactError;
using ninfer::artifact::Json;
using ninfer::artifact::Shape;
using ninfer::models::nemochonk::Config;
using ninfer::models::nemochonk::ParameterSpec;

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

std::uint64_t numel(const Shape& shape) {
    std::uint64_t n = 1;
    for (const std::uint64_t d : shape) { n *= d; }
    return n;
}

// One fake-artifact object per census entry: bf16/fp32 contiguous, MXFP4 banks
// in planes layout (256-byte aligned code plane + scale plane, layouts.py).
struct FakeObject {
    std::string name;
    Shape shape;
    bool bank = false;
    std::string format;
    std::string layout;
    std::uint64_t bytes = 0;
};

std::uint64_t align256(std::uint64_t v) { return (v + 255) / 256 * 256; }

FakeObject fake_object(const std::string& name, Shape shape, bool bank) {
    FakeObject o;
    o.name = name;
    o.shape = std::move(shape);
    o.bank = bank;
    if (bank) {
        o.format = "mxfp4";
        o.layout = "mxfp4_planes_v1";
        const std::uint64_t n = o.shape.at(0), k = o.shape.at(1);
        o.bytes = align256(n * k / 2) + n * k / 32;
    } else if (name.ends_with("/moe/router_biases")) {
        o.format = "fp32";
        o.layout = "contiguous_le_v1";
        o.bytes = numel(o.shape) * 4;
    } else {
        o.format = "bf16";
        o.layout = "contiguous_le_v1";
        o.bytes = numel(o.shape) * 2;
    }
    return o;
}

// Writes a single-file artifact (model.ninfer) with one object per entry and
// a binding per name; `drop` omits one binding (refusal case).
std::filesystem::path write_fake_artifact(const std::vector<FakeObject>& objects,
                                          const std::string& drop = {}) {
    std::random_device entropy;
    const auto dir = std::filesystem::temp_directory_path() /
                     ("ninfer-nemochonk-load-" + std::to_string(entropy()));
    std::filesystem::create_directory(dir);
    const auto entry = dir / "model.ninfer";

    Json root;
    root["components"] = {{"text", {{"config", Json::object()}, {"resources", Json::object()}}}};
    root["objects"] = Json::array();
    root["bindings"] = Json::object();
    root["uses"] = Json::array();
    std::uint64_t offset = 0;
    for (std::size_t i = 0; i < objects.size(); ++i) {
        const auto& o = objects[i];
        offset = align256(offset);
        const std::string id = "o" + std::to_string(i);
        Json shape = Json::array();
        for (const std::uint64_t d : o.shape) { shape.push_back(d); }
        root["objects"].push_back({{"id", id},
                                   {"kind", "tensor"},
                                   {"shape", shape},
                                   {"format", o.format},
                                   {"layout", o.layout},
                                   {"offset", offset},
                                   {"bytes", o.bytes}});
        if (o.name != drop) { root["bindings"][o.name] = {{"object", id}}; }
        offset += o.bytes;
    }
    root["files"] = Json::array({{{"path", nullptr}, {"payload_bytes", offset}}});
    root["metadata"] = {{"name", "nemochonk-load-test"}};

    const std::string text = root.dump();
    std::array<std::byte, 32> header{};
    const std::array<unsigned char, 8> magic = {'N', 'I', 'N', 'F', 'E', 'R', 0, 3};
    for (std::size_t i = 0; i < magic.size(); ++i) { header[i] = std::byte(magic[i]); }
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
    file.write(std::string(offset, '\0').data(), static_cast<std::streamsize>(offset));
    return entry;
}

struct CensusEntry {
    std::string name;
    Shape shape;
    bool bank = false;
};

std::vector<CensusEntry> load_census(const std::filesystem::path& fixture) {
    std::vector<CensusEntry> entries;
    for (const auto& e : Json::parse(read_file(fixture))) {
        CensusEntry c;
        c.name = e.at("name").get<std::string>();
        for (const auto& d : e.at("shape")) { c.shape.push_back(d.get<std::uint64_t>()); }
        c.bank = e.at("bank").get<bool>();
        entries.push_back(std::move(c));
    }
    return entries;
}

}  // namespace

int main() {
    using namespace ninfer::models::nemochonk;
    const auto fixture_dir = std::filesystem::path(NINFER_SOURCE_DIR) / "tests" / "fixtures" /
                             "nemochonk";
    const std::string config_text = read_file(fixture_dir / "text_config.json");
    check(!config_text.empty(), "text-config fixture present");
    const Config config = parse_config(Json::parse(config_text));
    const std::vector<CensusEntry> census = load_census(fixture_dir / "parameters.json");
    check(!census.empty(), "converter census fixture present and non-empty");

    // 1. Census equality: names, shapes, bank flags (as sets).
    const std::vector<ParameterSpec> specs = expected_parameters(config);
    check(specs.size() == census.size(), "census size matches converter Model.parameters");
    {
        std::set<std::string> got, want;
        for (const auto& s : specs) { got.insert(s.name); }
        for (const auto& c : census) { want.insert(c.name); }
        check(got == want, "census names equal converter names (no missing, no extra)");
        check(got.size() == specs.size(), "census names are unique");
    }
    for (const auto& c : census) {
        const auto it = std::find_if(specs.begin(), specs.end(), [&](const ParameterSpec& s) {
            return s.name == c.name;
        });
        check(it != specs.end() && it->shape == c.shape && it->expert_bank == c.bank,
              ("census entry matches converter: " + c.name).c_str());
    }
    check(std::count_if(census.begin(), census.end(),
                        [](const CensusEntry& c) { return c.bank; }) == 4,
          "toy census carries 4 MXFP4 banks (2 MoE layers x w1/w2)");

    // Fake artifact carrying exactly the converter census.
    std::vector<FakeObject> objects;
    for (const auto& c : census) { objects.push_back(fake_object(c.name, c.shape, c.bank)); }
    const auto entry = write_fake_artifact(objects);

    // 2. Bind succeeds and references every census parameter.
    {
        ninfer::artifact::Reader reader(entry);
        ninfer::artifact::Binder binder(reader);
        const BoundParameters bound = bind_parameters(binder, config);
        check(bound.references.size() == census.size(), "bind references every parameter");
        std::set<std::string> names;
        for (const auto& r : bound.references) { names.insert(r.name); }
        for (const auto& c : census) { check(names.contains(c.name), "bound set covers census"); }
        check(bound.layers.size() == config.layers.size(), "bound layers follow config grouping");
    }

    // 3a. Refusal: config bank shape disagrees with the artifact.
    {
        Config wrong = config;
        wrong.experts += 1;
        ninfer::artifact::Reader reader(entry);
        ninfer::artifact::Binder binder(reader);
        bool threw = false;
        try {
            (void)bind_parameters(binder, wrong);
        } catch (const ArtifactError&) {
            threw = true;
        }
        check(threw, "shape-mismatched bank shape is refused");
    }

    // 3b. Refusal: artifact missing one binding.
    {
        const auto broken = write_fake_artifact(objects, "text/layers/0/gdp/query");
        ninfer::artifact::Reader reader(broken);
        ninfer::artifact::Binder binder(reader);
        bool threw = false;
        try {
            (void)bind_parameters(binder, config);
        } catch (const ArtifactError&) {
            threw = true;
        }
        check(threw, "missing binding is refused");
    }

    std::error_code ec;
    std::filesystem::remove_all(entry.parent_path(), ec);

    if (failures != 0) {
        std::fprintf(stderr, "%d check(s) failed\n", failures);
        return 1;
    }
    std::printf("nemochonk load binding: all checks passed\n");
    return 0;
}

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
//  4. Slice S8a (#79, D-033 falsifier): bind_parameters over a real
//     converter-emitted artifact (tests/fixtures/nemochonk/toy_artifact.ninfer,
//     generated via nemochonk_fixture.write -> build_model ->
//     nemochonk_direct -> convert(device="cpu")) must succeed with the
//     config parsed from the artifact's own components.text.config, carry
//     the census name/shape set, exact mxfp4/mxfp4_planes_v1 banks and
//     exact-FP32 router_biases, and demand the same layer-0 bank objects
//     as bind_moe_layer_weights (#77 S4). No census fix is applied here:
//     a refusal reopens S7a per D-033 rather than weakening this case.
//  5. Slice S8 prototype (#79): per-family PlacementPolicy threaded through
//     bind_parameters/bind_moe_layer_weights into Binder::finish() plan
//     accounting over the real toy artifact. Default policy must reproduce
//     the pre-S8 all-Device plan exactly (no silent default flip); the
//     prototype policy (expert banks Pinned, sibling dsv4 shape) must move
//     exactly the 4 bank objects to the pinned block; a conflicting bank
//     residency demanded on the same Binder must refuse at finish().
//     Structural only: no materialization, no Engine wiring (owner-gated).

#include "artifact/binder.h"
#include "artifact/schema.h"
#include "models/nemochonk/config.h"
#include "models/nemochonk/load.h"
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

    // 4. Real converter-emitted artifact (D-033 falsifier): config comes
    //    from the artifact itself, not the JSON fixture. Exact-format
    //    demands inside bind_parameters/Binder already refuse a non-MXFP4
    //    bank or non-FP32 router_biases; the checks below additionally
    //    pin the stored format/layout strings and geometry enums, and
    //    every bound shape against the census fixture.
    {
        const auto real_entry = fixture_dir / "toy_artifact.ninfer";
        check(std::filesystem::exists(real_entry), "real converter toy artifact fixture present");
        try {
            ninfer::artifact::Reader reader(real_entry);
            const Config real_config =
                parse_config(reader.directory().component("text").config);
            check(real_config.pattern == config.pattern && real_config.experts == config.experts &&
                      real_config.moe_latent == config.moe_latent &&
                      real_config.ffn_hidden == config.ffn_hidden,
                  "artifact-embedded config matches the text_config fixture dims");
            ninfer::artifact::Binder binder(reader);
            const BoundParameters real_bound = bind_parameters(binder, real_config);
            check(real_bound.references.size() == 95, "real artifact binds exactly 95 references");
            check(real_bound.references.size() == census.size(),
                  "real artifact reference count equals census size");
            {
                std::set<std::string> got, want;
                for (const auto& r : real_bound.references) { got.insert(r.name); }
                for (const auto& c : census) { want.insert(c.name); }
                check(got == want, "real artifact name set equals census name set");
            }
            const auto find_ref = [&](const std::string& name) {
                return std::find_if(real_bound.references.begin(), real_bound.references.end(),
                                    [&](const auto& r) { return r.name == name; });
            };
            for (const auto& c : census) {
                const auto it = find_ref(c.name);
                check(it != real_bound.references.end() && it->shape == c.shape,
                      ("real artifact bound shape matches census: " + c.name).c_str());
            }
            // (b) Exact formats survive real emission.
            int banks_checked = 0;
            for (const auto& c : census) {
                if (!c.bank) { continue; }
                ++banks_checked;
                const auto it = find_ref(c.name);
                check(it != real_bound.references.end(), "census bank is bound from real artifact");
                if (it == real_bound.references.end() || it->binding.parts.size() != 1) {
                    check(false, ("bank binding is a single object: " + c.name).c_str());
                    continue;
                }
                const auto handle = it->binding.parts.front().object;
                const auto& tensor = reader.directory().tensor(handle);
                const auto& geometry = reader.geometry(handle);
                check(tensor.format == "mxfp4" && tensor.layout == "mxfp4_planes_v1",
                      ("bank stored as mxfp4/mxfp4_planes_v1: " + c.name).c_str());
                check(geometry.format == ninfer::QType::MXFP4 &&
                          geometry.layout == ninfer::QuantLayout::Mxfp4Planes,
                      ("bank geometry is MXFP4/Mxfp4Planes: " + c.name).c_str());
                check(it->residency == ninfer::artifact::Residency::Device,
                      ("bank bound Device-resident: " + c.name).c_str());
            }
            check(banks_checked == 4, "real artifact check covered all 4 census MXFP4 banks");
            for (const char* layer : {"0", "4"}) {
                const std::string name =
                    std::string("text/layers/") + layer + "/moe/router_biases";
                const auto it = find_ref(name);
                check(it != real_bound.references.end(), "router_biases bound from real artifact");
                if (it == real_bound.references.end() || it->binding.parts.size() != 1) {
                    check(false, ("router_biases binding is a single object: " + name).c_str());
                    continue;
                }
                const auto handle = it->binding.parts.front().object;
                const auto& tensor = reader.directory().tensor(handle);
                const auto& geometry = reader.geometry(handle);
                check(tensor.format == "fp32" && geometry.format == ninfer::QType::FP32,
                      ("router_biases stored exact FP32: " + name).c_str());
                check(it->shape == Shape{real_config.experts},
                      ("router_biases shape is [experts]: " + name).c_str());
            }
            // (c) Cross-check vs #77's bind_moe_layer_weights on the same
            //     Binder. Binding/Part have no operator==, so compare
            //     field-wise (whole_object, elements, part object handle
            //     + begin/end) plus name/shape/residency. ObjectHandle
            //     itself is equality-comparable. bind_bank is not called:
            //     it needs materialized views, which is GPU-side scope
            //     already covered by test_nemochonk_mxfp4_bind.cpp.
            std::vector<ninfer::artifact::ParameterReference> moe_refs;
            const MoeLayerWeights moe =
                bind_moe_layer_weights(binder, 0, real_config, moe_refs);
            check(moe_refs.size() == 2 && moe.w1 == 0 && moe.w2 == 1,
                  "bind_moe_layer_weights demands exactly the two layer-0 banks");
            const auto same_binding = [](const ninfer::artifact::ParameterReference& a,
                                         const ninfer::artifact::ParameterReference& b) {
                if (a.name != b.name || a.shape != b.shape || a.residency != b.residency ||
                    a.binding.whole_object != b.binding.whole_object ||
                    a.binding.elements != b.binding.elements ||
                    a.binding.parts.size() != b.binding.parts.size()) {
                    return false;
                }
                for (std::size_t i = 0; i < a.binding.parts.size(); ++i) {
                    const auto& pa = a.binding.parts[i];
                    const auto& pb = b.binding.parts[i];
                    if (!(pa.object == pb.object) || pa.begin != pb.begin || pa.end != pb.end) {
                        return false;
                    }
                }
                return true;
            };
            const auto w1 = find_ref("text/layers/0/moe/experts/w1");
            const auto w2 = find_ref("text/layers/0/moe/experts/w2");
            check(w1 != real_bound.references.end() && w2 != real_bound.references.end(),
                  "layer-0 banks present in bind_parameters references");
            if (w1 != real_bound.references.end() && w2 != real_bound.references.end() &&
                moe_refs.size() == 2) {
                check(same_binding(*w1, moe_refs.at(moe.w1)),
                      "layer-0 w1: bind_parameters and bind_moe_layer_weights demand the same object");
                check(same_binding(*w2, moe_refs.at(moe.w2)),
                      "layer-0 w2: bind_parameters and bind_moe_layer_weights demand the same object");
                check(w1->shape == Shape{real_config.experts * real_config.ffn_hidden,
                                         real_config.moe_latent} &&
                          w2->shape == Shape{real_config.experts * real_config.moe_latent,
                                             real_config.ffn_hidden},
                      "layer-0 bank shapes are config-derived [E*ffn,latent]/[E*latent,ffn]");
            }
        } catch (const std::exception& e) {
            check(false, (std::string("real converter artifact bind threw: ") + e.what()).c_str());
        }
    }
    // 5. S8 placement prototype: PlacementPolicy -> MaterializationPlan.
    {
        using ninfer::artifact::MaterializationPlan;
        using ninfer::artifact::Residency;
        using ninfer::models::nemochonk::PlacementPolicy;
        const auto real_entry = fixture_dir / "toy_artifact.ninfer";
        std::set<std::string> bank_names;
        for (const auto& c : census) {
            if (c.bank) { bank_names.insert(c.name); }
        }
        check(bank_names.size() == 4, "S8: census carries exactly 4 MXFP4 banks");
        const auto plan_accounting_ok = [](const MaterializationPlan& plan, std::size_t devices,
                                           std::size_t pinned) {
            if (plan.device_objects.size() != devices || plan.pinned_objects.size() != pinned) {
                return false;
            }
            std::uint64_t prev_end = 0;
            for (std::size_t i = 0; i < plan.device_objects.size(); ++i) {
                const auto& p = plan.device_objects[i];
                if (p.rank != 0 || p.offset % 256 != 0 || p.offset < prev_end) { return false; }
                prev_end = p.offset + p.bytes;
            }
            if (devices != 0 && prev_end != plan.device_capacity(0)) { return false; }
            prev_end = 0;
            for (std::size_t i = 0; i < plan.pinned_objects.size(); ++i) {
                const auto& p = plan.pinned_objects[i];
                if (p.offset % 256 != 0 || p.offset < prev_end) { return false; }
                prev_end = p.offset + p.bytes;
            }
            return pinned == 0 ? plan.pinned_capacity_bytes == 0
                               : prev_end == plan.pinned_capacity_bytes;
        };
        try {
            ninfer::artifact::Reader reader(real_entry);
            const Config real_config =
                parse_config(reader.directory().component("text").config);
            // Default policy: byte-identical intent to the pre-S8 binding.
            {
                ninfer::artifact::Binder binder(reader);
                const BoundParameters bound =
                    bind_parameters(binder, real_config, PlacementPolicy{});
                bool all_device = true;
                for (const auto& r : bound.references) {
                    all_device &= (r.residency == Residency::Device);
                }
                check(all_device, "S8 default policy: every reference Device-resident");
                const MaterializationPlan plan = std::move(binder).finish();
                check(plan.device_rank_count() == 1, "S8 default policy: single-rank plan");
                check(plan.evictable_tail_bytes == 0 &&
                          plan.evictable_tail_offset == 0,
                      "S8 default policy: no evictable tail");
                check(plan_accounting_ok(plan, 95, 0),
                      "S8 default policy: 95 device objects, pinned block empty");
            }
            // Prototype policy: expert banks Pinned (dsv4 sibling shape).
            {
                PlacementPolicy policy;
                policy.expert_bank = Residency::Pinned;
                ninfer::artifact::Binder binder(reader);
                const BoundParameters bound = bind_parameters(binder, real_config, policy);
                int bank_pinned = 0, other_device = 0;
                std::vector<std::size_t> pinned_handles;
                for (const auto& r : bound.references) {
                    const bool is_bank = bank_names.contains(r.name) != 0;
                    if (is_bank) {
                        bank_pinned += (r.residency == Residency::Pinned) ? 1 : 0;
                        if (r.binding.parts.size() == 1) {
                            pinned_handles.push_back(r.binding.parts.front().object.index);
                        }
                    } else {
                        other_device += (r.residency == Residency::Device) ? 1 : 0;
                    }
                }
                check(bank_pinned == 4 && other_device == 91,
                      "S8 prototype policy: 4 bank refs Pinned, 91 others Device");
                const MaterializationPlan plan = std::move(binder).finish();
                check(plan_accounting_ok(plan, 91, 4),
                      "S8 prototype policy: 91 device + 4 pinned objects, capacities exact");
                bool pinned_set_ok = plan.pinned_objects.size() == pinned_handles.size();
                const auto has_index = [](const std::vector<std::size_t>& v, std::size_t idx) {
                    return std::find(v.begin(), v.end(), idx) != v.end();
                };
                std::vector<std::size_t> device_handles;
                for (const auto& p : plan.device_objects) { device_handles.push_back(p.object.index); }
                for (const auto& p : plan.pinned_objects) {
                    pinned_set_ok &= has_index(pinned_handles, p.object.index);
                    pinned_set_ok &= !has_index(device_handles, p.object.index);
                }
                check(pinned_set_ok,
                      "S8 prototype policy: pinned set == bank objects, disjoint from device");
            }
            // Conflict control: one Binder, two bank residencies -> finish() refuses.
            {
                PlacementPolicy policy;
                policy.expert_bank = Residency::Pinned;
                ninfer::artifact::Binder binder(reader);
                (void)bind_parameters(binder, real_config, policy);
                std::vector<ninfer::artifact::ParameterReference> moe_refs;
                (void)bind_moe_layer_weights(binder, 0, real_config, moe_refs);
                bool refused = false;
                try {
                    (void)std::move(binder).finish();
                } catch (const ArtifactError&) {
                    refused = true;
                }
                check(refused, "S8 conflict: bank Pinned + Device on one Binder refuses");
            }
        } catch (const std::exception& e) {
            check(false, (std::string("S8 placement prototype threw: ") + e.what()).c_str());
        }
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

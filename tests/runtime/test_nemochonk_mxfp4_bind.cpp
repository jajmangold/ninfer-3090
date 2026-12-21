// Written for NInfer-3090.
//
// Slice S4 (#77): bind one NemoChonk MoE layer's MXFP4 expert banks from a converter artifact
// and run them. The artifact is the toy checkpoint of tests/convert/nemochonk_fixture.py
// (E=4, moe_latent=32, ffn_hidden=64, pattern ME-M*E-) converted with the nemochonk_direct
// recipe; this test takes its entry path as argv[1] (exit 77, a ctest skip, without it).
// Layer 0 is GDP+MoE, so its banks are text/layers/0/moe/experts/w1 [E*I, latent] and
// .../w2 [E*latent, I] in mxfp4_planes_v1. The flow mirrors the artifact materialization
// tests (Reader + Binder + materialize + bind_view) and the nemochonk config tests'
// check idiom; the bind under test is models/nemochonk/load.h's bind_bank, which splits
// each bank's code/scale planes by its weight_view geometry (scale offset x1, no swizzle)
// and fills a moe_situ MXFP4 SituExpertBank (multipliers null, read-only).
//
// Criterion (fixed in the red commit, S3's bar carried over unchanged): the bound bank run
// through moe_situ_experts matches the FP64 oracle of tests/ops/nemochonk_moe_ref.h fed
// from the artifact's own bytes with |err| <= 1e-5 * max|out|, and a second run is
// bit-identical. Refusals: a non-MXFP4 tensor bound as a bank, per-expert multipliers
// present, a misaligned bank base, and an expert count that disagrees with the config.
// GPU test (default label): it launches the S3 kernel, so it is on neither the cpu nor
// the host-only list; without CUDA or the fixture argument it exits 77 (skip).

#include "models/nemochonk/config.h"
#include "models/nemochonk/load.h"

#include "artifact/binder.h"
#include "artifact/materializer.h"
#include "artifact/reader.h"
#include "artifact/views.h"
#include "core/device.h"
#include "ninfer/ops/moe_situ.h"
#include "ops/nemochonk_moe_ref.h"
#include "ops/op_tester.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

namespace ref = ninfer::test::nemochonk_ref;
using ninfer::DType;
using ninfer::Tensor;
using ninfer::models::nemochonk::BoundWeight;
using ninfer::models::nemochonk::Config;
using ninfer::models::nemochonk::MoeLayerWeights;

int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::fprintf(stderr, "FAILED: %s\n", what.c_str());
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

// One bank tensor's planes as the oracle consumes them, read back from the artifact file:
// codes are the first code_bytes payload bytes, scales follow at the geometry's scale
// offset (256-byte aligned, x1 natural order).
struct BankPlanes {
    std::vector<std::uint8_t> codes, scales;
};

BankPlanes artifact_planes(const ninfer::artifact::Reader& reader, ninfer::artifact::ObjectHandle handle,
                           std::uint64_t want_codes, std::uint64_t want_scales) {
    const auto& geometry = reader.geometry(handle);
    const std::vector<std::byte> bytes = reader.read_object(handle);
    check(geometry.code_bytes == want_codes && geometry.scale_bytes == want_scales,
          "artifact geometry matches the config-derived plane sizes");
    check(bytes.size() >= geometry.scale_offset + geometry.scale_bytes, "artifact object holds both planes");
    BankPlanes planes;
    const auto* base = reinterpret_cast<const std::uint8_t*>(bytes.data());
    planes.codes.assign(base, base + geometry.code_bytes);
    planes.scales.assign(base + geometry.scale_offset, base + geometry.scale_offset + geometry.scale_bytes);
    return planes;
}

double scaled_error(const std::vector<float>& got, const std::vector<double>& want) {
    double scale = 0;
    for (const double v : want) { scale = std::max(scale, std::fabs(v)); }
    if (got.size() != want.size()) { return 1e30; }
    double worst = 0;
    for (std::size_t i = 0; i < want.size(); ++i) {
        if (!std::isfinite(got[i])) { return 1e30; }
        worst = std::max(worst, std::fabs(static_cast<double>(got[i]) - want[i]));
    }
    return scale > 0 ? worst / scale : worst;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        int count = 0;
        const cudaError_t devices = cudaGetDeviceCount(&count);
        if (devices == cudaErrorNoDevice || devices == cudaErrorInsufficientDriver ||
            (devices == cudaSuccess && count == 0)) {
            std::printf("SKIP: no CUDA device\n");
            return 77;
        }
        if (argc != 2) {
            std::printf("SKIP: usage: %s <converter-fixture .ninfer entry>\n", argv[0]);
            return 77;
        }

        ninfer::DeviceContext device;
        ninfer::artifact::Reader reader(argv[1]);
        check(ninfer::models::nemochonk::is_nemochonk_config(reader.directory()),
              "fixture artifact is a NemoChonk text artifact");
        const Config config =
            ninfer::models::nemochonk::parse_config(reader.directory().component("text").config);
        const int E = static_cast<int>(config.experts), H = static_cast<int>(config.moe_latent),
                  I = static_cast<int>(config.ffn_hidden);
        check(E == 4 && H == 32 && I == 64, "toy fixture dims (E=4, latent=32, ffn_hidden=64)");

        ninfer::artifact::Binder binder(reader);
        std::vector<ninfer::artifact::ParameterReference> references;
        const MoeLayerWeights weights = ninfer::models::nemochonk::bind_moe_layer_weights(binder, 0, config, references);
        const std::size_t router_index = references.size();
        references.push_back(binder.parameter("text/layers/0/moe/router",
                                              {config.experts, config.hidden_size},
                                              ninfer::artifact::Residency::Device, ninfer::QType::BF16));
        auto backing = ninfer::artifact::materialize(reader, std::move(binder).finish(), device);
        std::vector<BoundWeight> bound;
        bound.reserve(references.size());
        for (const auto& reference : references) {
            bound.push_back({reference.name, ninfer::artifact::bind_view(reference, backing)});
        }

        const auto bank = ninfer::models::nemochonk::bind_bank(bound, weights, config);
        check(bank.format == ninfer::QType::MXFP4 && bank.mxfp4(), "bound bank is MXFP4");
        check(bank.experts == E && bank.hidden == H && bank.intermediate == I,
              "bound bank geometry is (experts, moe_latent, ffn_hidden)");
        check(bank.gate_up_scale == nullptr && bank.down_scale == nullptr, "bound bank has no multipliers");
        check(bank.records == nullptr && bank.gate_up == nullptr && bank.down == nullptr && !bank.tiled,
              "bound bank carries no other form and is not tiled");

        // Plane bases split by geometry: codes at the parent base, scales at +scale_offset.
        const auto plane_bases = [](const BoundWeight& weight, const std::uint8_t* codes, const std::uint8_t* scales) {
            const auto& parent = *weight.view.parts.front().parent;
            const auto* base = reinterpret_cast<const std::uint8_t*>(parent.data);
            return codes == base && scales == base + parent.geometry.scale_offset &&
                   reinterpret_cast<std::uintptr_t>(codes) % 16 == 0 &&
                   reinterpret_cast<std::uintptr_t>(scales) % 16 == 0;
        };
        check(plane_bases(bound.at(weights.w1), bank.mxfp4_w1, bank.mxfp4_w1_scales),
              "w1 planes split at the geometry scale offset, 16-byte aligned");
        check(plane_bases(bound.at(weights.w2), bank.mxfp4_w2, bank.mxfp4_w2_scales),
              "w2 planes split at the geometry scale offset, 16-byte aligned");

        // Oracle planes from the artifact bytes; deterministic toy inputs over every expert.
        const BankPlanes w1 = artifact_planes(reader, references.at(weights.w1).binding.parts.front().object,
                                              static_cast<std::uint64_t>(E) * I * (H / 2),
                                              static_cast<std::uint64_t>(E) * I * (H / 32));
        const BankPlanes w2 = artifact_planes(reader, references.at(weights.w2).binding.parts.front().object,
                                              static_cast<std::uint64_t>(E) * H * (I / 2),
                                              static_cast<std::uint64_t>(E) * H * (I / 32));
        const int T = 2, k = 2;
        std::mt19937 rng(1234);
        std::uniform_real_distribution<float> draw(-1.0F, 1.0F);
        std::vector<float> z(static_cast<std::size_t>(T) * H);
        for (auto& v : z) { v = draw(rng); }
        const std::vector<int> ids = {0, 2, 3, 1};
        const std::vector<float> wts = {0.3F, 0.7F, 0.6F, 0.4F};

        const auto run_kernel = [&]() {
            auto dz  = ninfer::test::to_device(z);
            auto did = ninfer::test::to_device_i32(ids);
            auto dw  = ninfer::test::to_device(wts);
            ninfer::DeviceBuffer dout(static_cast<std::size_t>(H) * T * 4);
            const Tensor tz = Tensor(dz.p, DType::FP32, {H, T});
            const Tensor tids = Tensor(did.p, DType::I32, {k, T});
            const Tensor tw = Tensor(dw.p, DType::FP32, {k, T});
            Tensor tout = Tensor(dout.p, DType::FP32, {H, T});
            ninfer::DeviceArena arena(ninfer::ops::moe_situ_experts_workspace_bytes(bank, static_cast<std::int64_t>(T) * k) + 4096);
            ninfer::ops::moe_situ_experts(bank, tz, tids, &tw, 4.0F, 25.0F, arena, tout, nullptr);
            ninfer::test::cuda_synchronize();
            return ninfer::test::from_device<float>(dout, static_cast<std::size_t>(H) * T);
        };
        const std::vector<double> want = ref::relu2_moe(w1.codes, w1.scales, w2.codes, w2.scales, E, H, I, z, ids, &wts, T, k);
        const std::vector<float> got0 = run_kernel(), got1 = run_kernel();
        const double worst = scaled_error(got0, want);
        std::printf("artifact-bound MXFP4 bind: max scaled error %.3e (bar 1e-5)\n", worst);
        check(worst <= 1e-5, "artifact-bound kernel outside 1e-5 * max|out|");
        check(got0.size() == got1.size() &&
                  std::memcmp(got0.data(), got1.data(), got0.size() * sizeof(float)) == 0,
              "two runs differ");

        // Refusals.
        {
            MoeLayerWeights bad = weights;
            bad.w1 = router_index; // BF16 router tensor bound as an MXFP4 bank
            check(throws([&] { static_cast<void>(ninfer::models::nemochonk::bind_bank(bound, bad, config)); }),
                  "refusal: BF16 tensor bound as w1 was accepted");
        }
        {
            MoeLayerWeights bad = weights;
            bad.gate_up_scale = weights.w1; // a multiplier id where none may exist
            check(throws([&] { static_cast<void>(ninfer::models::nemochonk::bind_bank(bound, bad, config)); }),
                  "refusal: multiplier present was accepted");
        }
        {
            ninfer::WeightParent fake = *bound.at(weights.w1).view.parts.front().parent;
            fake.data += 1; // one byte off the 16-byte bank-base alignment
            std::vector<BoundWeight> shifted = bound;
            shifted.at(weights.w1).view.parts.front().parent = &fake;
            check(throws([&] { static_cast<void>(ninfer::models::nemochonk::bind_bank(shifted, weights, config)); }),
                  "refusal: misaligned bank base was accepted");
        }
        {
            Config bad = config;
            bad.experts += 1; // config-derived shapes no longer match the stored banks
            check(throws([&] { static_cast<void>(ninfer::models::nemochonk::bind_bank(bound, weights, bad)); }),
                  "refusal: expert count mismatch was accepted");
        }

        if (failures != 0) {
            std::fprintf(stderr, "%d check(s) failed\n", failures);
            return 1;
        }
        std::printf("nemochonk MXFP4 bind: all checks passed\n");
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FAILED: %s\n", error.what());
        return 1;
    }
}


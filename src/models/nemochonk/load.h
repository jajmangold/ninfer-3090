#pragma once

// Written for NInfer-3090. NemoChonk MoE expert-bank binding (#77 S4): one layer's two
// mxfp4_planes_v1 banks (text/layers/<slot>/moe/experts/w1|w2, tools/convert/nemochonk.py)
// split into their code/scale planes by weight_view geometry and handed to the moe_situ
// MXFP4 variant as a SituExpertBank. Banks bind read-only and device-resident: the planes
// already sit in the kernel's expert-major order, so there is no tiling or re-encoding
// pass (that machinery is NVFP4-only). No registry arm here: full-model recognition is
// post-S4 scope; this header is the binding half only.

#include "artifact/binder.h"
#include "core/weight_view.h"
#include "models/nemochonk/config.h"
#include "models/nemochonk/model.h"
#include "ninfer/ops/moe_situ.h"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace ninfer::models::nemochonk {

// Index of a bound parameter in a BoundWeight vector, or kNoWeight when absent (the
// multiplier slots below). Mirrors inkling2's WeightId idiom without importing its types.
inline constexpr std::size_t kNoWeight = std::numeric_limits<std::size_t>::max();

struct BoundWeight {
    std::string name;
    WeightView view;
};

// One MoE layer's bank parameters. gate_up_scale/down_scale name per-expert multiplier
// tensors when a caller supplies them; MXFP4 banks have none, and bind_bank refuses any
// layer that carries them (the kernel requires null multipliers too).
struct MoeLayerWeights {
    std::size_t w1 = kNoWeight, w2 = kNoWeight;
    std::size_t gate_up_scale = kNoWeight, down_scale = kNoWeight;
};

// Demands layer `layer`'s two expert banks from `binder` (residency from
// `policy.expert_bank`, Device by default; exact MXFP4 format, shapes
// [E*ffn_hidden, moe_latent] / [E*moe_latent, ffn_hidden] from `config`),
// appends their references to `references` in demand order, and returns their indices.
// Throws ArtifactError when the artifact lacks a bank or its shape disagrees. Callers
// binding through bind_parameters on the same Binder must pass the same policy, or
// finish() refuses the conflicting bank residencies.
[[nodiscard]] MoeLayerWeights bind_moe_layer_weights(artifact::Binder& binder, std::uint32_t layer, const Config& config,
                                                     std::vector<artifact::ParameterReference>& references,
                                                     const PlacementPolicy& policy = PlacementPolicy{});

// The layer's routed experts as a moe_situ_experts MXFP4 bank: format QType::MXFP4,
// hidden = moe_latent, intermediate = ffn_hidden, experts from `config`, the four planes
// split at each parent geometry's scale offset, multipliers null, not tiled. Refuses
// (ArtifactError) a multiplier-carrying layer, a bank that is not one complete
// mxfp4_planes_v1 MXFP4 parent of the config-derived shape, a null or misaligned base.
[[nodiscard]] ops::SituExpertBank bind_bank(const std::vector<BoundWeight>& bound, const MoeLayerWeights& weights,
                                            const Config& config);

}  // namespace ninfer::models::nemochonk

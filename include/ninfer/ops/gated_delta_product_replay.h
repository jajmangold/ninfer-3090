#pragma once

#include "core/device.h"
#include "core/gdn_head_map.h"
#include "core/tensor.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace ninfer::ops {

using ninfer::GdnHeadMap;

/**
 * One replay-fold row: replays record columns [0,commit_columns) — token
 * columns, each fanning out over the window's num_householder substeps —
 * starting from source_state_slot and publishing to destination_state_slot.
 * commit_columns is in [0,width]; zero is a strict no-op for the row.
 */
struct GdpReplayFoldRow {
    std::int32_t source_state_slot;
    std::int32_t destination_state_slot;
    std::int32_t commit_columns;
};

/**
 * A GDP replay window over `layers` layers and `record_capacity` batch rows.
 * key/value fan k/v over nh substeps per token: key is BF16 [Dk,Hqk,W*nh,outer],
 * value BF16 [Dv,Hv,W*nh,outer]; g stays per token (FP32 [Hv,W,outer]) while
 * beta fans out (FP32 [Hv,W*nh,outer]). outer = layers * record_capacity, and
 * window (layer L, row b) starts at outer index L * record_capacity + b.
 * Dv is in [16,128], a multiple of 16; Dk is fixed at 128.
 */
struct GdpReplayRecords {
    Tensor key;
    Tensor value;
    Tensor g;
    Tensor beta;
    std::int32_t qk_heads;
    std::int32_t value_heads;
    std::int32_t width;
    std::int32_t num_householder;
    std::int32_t layers;
    std::int32_t record_capacity;
    std::int32_t dv_dim;
    GdnHeadMap map;
};

/** Pooled GDP states folded into: one [Dv,Dk,Hv,Slots] pool per layer. */
struct GdpFoldStates {
    void* data;
    DType dtype; // FP32 or FP16
    std::int64_t layer_stride_elements;
    std::int32_t layers;
    std::int32_t slots;
    std::int32_t dv_dim;
    std::int32_t value_heads;
};

/**
 * Prepared Op: gated_delta_product_replay_fold.
 *
 * Replays each row's [0,commit_columns) record prefix across every layer and
 * publishes the final state to the row's destination slot, with no live
 * outputs. rows[b] maps to physical record row b. Destinations are distinct
 * across active rows, and no row may read a slot another row writes (blocks
 * run unordered; an in-place row's own slot is the only sharing allowed).
 * Folded states must be bit-identical (FP32; FP16 up to storage rounding) to
 * the same-width direct execution from the same initial state.
 *
 * Construction validates the immutable record/state geometry once. execute()
 * validates active rows (1..8, within record_capacity), slot ranges, and
 * commit extents. Owns no workspace or device allocation.
 */
class GatedDeltaProductReplayFoldPlan {
public:
    GatedDeltaProductReplayFoldPlan(const GdpReplayRecords& records,
                                    const GdpFoldStates& states);

    void execute(std::span<const GdpReplayFoldRow> rows, cudaStream_t stream) const;

private:
    GdpReplayRecords records_;
    GdpFoldStates states_;
};

} // namespace ninfer::ops

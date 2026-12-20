#pragma once

#include "core/gdn_head_map.h"
#include "core/gdn_replay_records.h"
#include "core/linear_attention_state.h"
#include "core/tensor.h"

#include <cuda_runtime.h>

#include <cstdint>

namespace ninfer::ops::detail::gated_delta_net {

struct alignas(16) GdnReplayFoldKernelRow {
    std::int32_t source_state_slot;
    std::int32_t destination_state_slot;
    std::int32_t commit_columns;
    std::int32_t reserved = 0;
};

struct alignas(16) GdnReplayFoldKernelRows {
    GdnReplayFoldKernelRow row[8];
};

void launch_recurrent(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& g,
                      const Tensor& beta, float scale, bool normalize_qk, Tensor& ssm_state,
                      Tensor& out, cudaStream_t stream, GdnHeadMap map = GdnHeadMap::Blocked);

void launch_recurrent_inout(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& g,
                            const Tensor& beta, float scale, bool normalize_qk,
                            const Tensor& ssm_state_in, Tensor& ssm_state_out, Tensor& out,
                            cudaStream_t stream, GdnHeadMap map = GdnHeadMap::Blocked);

void launch_recurrent_batch_update(const Tensor& q, const Tensor& k, const Tensor& v,
                                   const Tensor& g, const Tensor& beta, float scale,
                                   bool normalize_qk, Tensor& ssm_states,
                                   const Tensor& source_state_slots,
                                   const Tensor& destination_state_slots, Tensor& out,
                                   cudaStream_t stream, GdnHeadMap map = GdnHeadMap::Blocked);

void launch_recurrent_record(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& g,
                             const Tensor& beta, float scale, const Tensor& ssm_states,
                             const Tensor& valid_columns, const Tensor& initial_state_slots,
                             Tensor& key_record, Tensor& value_record, Tensor& gate_record,
                             Tensor& out, cudaStream_t stream,
                             GdnHeadMap map = GdnHeadMap::Blocked);

// Gated DeltaProduct direct recurrence. q is BF16 [Dk,Hqk,T] with Dk == 128;
// k is BF16 [Dk,Hqk,T*nh], v/out are BF16 [Dv,Hv,T(*nh for v)]; g is FP32
// [Hv,T], beta is FP32 [Hv,T*nh]; state is [Dk,Dv,Hv]. Dv covers the value rows
// (16 <= Dv <= 128, multiple of 16); nh >= 1 sub-steps fan k/v/beta out per
// token. Same supported (normalize_qk, StateT, map) combinations as the GDN
// direct path.
void launch_gdp_recurrent(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& g,
                          const Tensor& beta, float scale, bool normalize_qk,
                          const Tensor& ssm_state_in, Tensor& ssm_state_out, Tensor& out,
                          cudaStream_t stream, GdnHeadMap map = GdnHeadMap::Blocked);

// Gated DeltaProduct batch update: one token for each of B independent pooled
// state slots. q is BF16 [Dk,Hqk,1,B], k [Dk,Hqk,nh,B], v [Dv,Hv,nh,B],
// g [Hv,1,B], beta [Hv,nh,B], out [Dv,Hv,1,B]; states [Dv,Dk,Hv,Slots].
void launch_gdp_batch_update(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& g,
                             const Tensor& beta, float scale, bool normalize_qk,
                             Tensor& ssm_states, const Tensor& source_state_slots,
                             const Tensor& destination_state_slots, Tensor& out,
                             cudaStream_t stream, GdnHeadMap map = GdnHeadMap::Blocked);

// Gated DeltaProduct replay window: per (layer, batch-row) substep-fanned
// records. key/value fan k/v over nh substeps per token; g stays per token.
struct GdpReplaySpec {
    std::int32_t qk_heads;
    std::int32_t value_heads;
    std::int32_t width; // T tokens per window
    std::int32_t num_householder;
    std::int32_t layers;
    std::int32_t record_capacity;
    std::int32_t dv_dim;
    GdnHeadMap map;
};

struct GdpReplayRecords {
    Tensor key;   // BF16 [Dk,Hqk,(T*nh),outer]
    Tensor value; // BF16 [Dv,Hv,(T*nh),outer]
    Tensor g;     // FP32 [Hv,T,outer]
    Tensor beta;  // FP32 [Hv,(T*nh),outer]
    GdpReplaySpec spec;
};

template <class StateT>
struct GdpFoldStates {
    StateT* base;
    std::int64_t layer_stride; // elements per layer
};

struct GdpFoldStatesBase {
    void* base;
    std::int64_t layer_stride;
    DType dtype;

    template <class StateT>
    GdpFoldStates<StateT> as() const {
        return {static_cast<StateT*>(base), layer_stride};
    }
};

inline constexpr int kGdpFoldMaxRows = 8;

// Gated DeltaProduct record: runs the GDP sequence over a width-T window (T in
// [1,16], q/k always L2-normalized) while staging every staged input
// bit-exactly into substep-fanned record tensors. Dense when valid_columns is
// null, masked per batch row otherwise. Never writes the pooled states.
void launch_gdp_record(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& g,
                       const Tensor& beta, float scale, const Tensor& ssm_states,
                       const Tensor& valid_columns, const Tensor& initial_state_slots,
                       Tensor& key_record, Tensor& value_record, Tensor& g_record,
                       Tensor& beta_record, Tensor& out, cudaStream_t stream,
                       GdnHeadMap map = GdnHeadMap::Blocked);

// Gated DeltaProduct replay fold: replays commit_columns tokens per active row
// from the records into the pooled states. No live outputs. States hold one
// [Dv,Dk,Hv,Slots] pool per layer, `layers` deep.
void launch_gdp_fold(const GdpReplayRecords& records, GdpFoldStatesBase& states,
                     const GdnReplayFoldKernelRows& rows, std::int32_t active_rows,
                     cudaStream_t stream);

void launch_replay_fold(const GdnReplayRecords& records, LinearAttentionStateAllLayersView states,
                        const GdnReplayFoldKernelRows& rows, std::int32_t active_rows,
                        cudaStream_t stream);

// FP16 recurrent-state storage around the FP32-interfaced chunked kernels.
void widen_state_fp16_to_fp32(const Tensor& in, Tensor& out, cudaStream_t stream);
void narrow_state_fp32_to_fp16(const Tensor& in, Tensor& out, cudaStream_t stream);

} // namespace ninfer::ops::detail::gated_delta_net

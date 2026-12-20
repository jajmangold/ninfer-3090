#pragma once

#include "core/device.h"
#include "core/gdn_head_map.h"
#include "core/tensor.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ninfer::ops {

using ninfer::GdnHeadMap;

/**
 * Returns the transient arena capacity required by gated_delta_product. The
 * recurrent implementation currently provided needs no transient storage, so
 * this returns zero; the query exists so model code keeps a single call site
 * when the chunked prefill path lands (NEMO-005).
 */
[[nodiscard]] std::size_t gated_delta_product_workspace_capacity_bytes();

/**
 * Applies the Gated DeltaProduct recurrence independently for each value head h
 * (NemoChonk GDP: Dk=128, Dv=64, three Householder updates per token). Its Q/K
 * head is qh=gdn_qk_head(h, Hv, Hqk, map) (core/gdn_head_map.h). Starting from
 * S_h, for t in increasing order:
 *
 *   S_h = exp(g[h,t]) * S_h
 *   repeat num_householder times (sub-step j):
 *     S_h = S_h + outer(beta[h,t,j] * (v[:,h,t,j] - S_h * k[:,qh,t,j]),
 *                       k[:,qh,t,j])
 *   ideal[:,h,t] = scale * S_h * q[:,qh,t].
 *
 * Shapes/dtypes are q BF16 [Dk,Hqk,T] with Dk == 128, k BF16 [Dk,Hqk,T*nh],
 * v/out BF16 [Dv,Hv,T] (v [Dv,Hv,T*nh]), g FP32 [Hv,T], beta FP32 [Hv,T*nh],
 * and state FP32 or FP16 [Dv,Dk,Hv] (value rows, key columns per head),
 * where 16 <= Dv <= 128 is a multiple of
 * 16, nh >= 1, Hqk >= 1, Hv >= Hqk, and Hv % Hqk == 0. `scale` is 1/sqrt(Dk).
 * When `normalize_qk` is true, the kernel consumes raw q/k and applies
 * x / sqrt(sum(x^2) + 1e-6) independently to every 128-element row before using
 * it. The oracle (tests/ops/gdp_ref.h) evaluates the complete recurrence
 * naively in FP64. T may be any positive value.
 *
 * `ssm_state_in` and `ssm_state_out` may be disjoint or exactly the same
 * storage. No other arguments may overlap each other. `execution` supplies the
 * stream and physical SM count for launch decomposition.
 */
void gated_delta_product(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& g,
                         const Tensor& beta, float scale, bool normalize_qk,
                         const Tensor& ssm_state_in, Tensor& ssm_state_out, Tensor& out,
                         DeviceExecutionView execution, GdnHeadMap map = GdnHeadMap::Blocked);

/**
 * One-token update for B independent state-pool slots. q is contiguous BF16
 * [Dk,Hqk,1,B], k [Dk,Hqk,nh,B], v [Dv,Hv,nh,B], g FP32 [Hv,1,B],
 * beta FP32 [Hv,nh,B], out BF16 [Dv,Hv,1,B], `ssm_states` FP32 or FP16
 * [Dv,Dk,Hv,Slots], and both selector tensors are contiguous device I32 [B].
 * B is in [1,8]. Row b reads source_state_slots[b] and publishes the
 * transition to destination_state_slots[b]; selectors may be equal for an
 * in-place row. Destination slots are distinct across active rows, and no row
 * may read a slot another row writes (blocks run unordered; such sharing is a
 * read/write race, not a defined ordering). `map` pairs value and Q/K heads
 * as above. This form uses no arena allocation.
 */
void gated_delta_product_batch_update(const Tensor& q, const Tensor& k, const Tensor& v,
                                      const Tensor& g, const Tensor& beta, float scale,
                                      bool normalize_qk, Tensor& ssm_states,
                                      const Tensor& source_state_slots,
                                      const Tensor& destination_state_slots, Tensor& out,
                                      cudaStream_t stream, GdnHeadMap map = GdnHeadMap::Blocked);

/**
 * One record window of T tokens (T in [1,16]) for a later replay fold, over B
 * independent state-pool slots (B in [1,8]). Shapes mirror gated_delta_product
 * with a batch axis: q is contiguous BF16 [Dk,Hqk,T,B], k [Dk,Hqk,T*nh,B],
 * v [Dv,Hv,T*nh,B], g FP32 [Hv,T,B], beta FP32 [Hv,T*nh,B], and `ssm_states`
 * (read-only here) is FP32 or FP16 [Dv,Dk,Hv,Slots]. initial_state_slots is
 * device I32 [B]; valid_columns is empty for dense rows or device I32 [B] with
 * every extent in [1,T]. The record tensors receive bit-preserving copies of
 * the staged inputs: key_record BF16 [Dk,Hqk,T*nh,B], value_record BF16
 * [Dv,Hv,T*nh,B], g_record FP32 [Hv,T,B] (per token), beta_record FP32
 * [Hv,T*nh,B]; out is BF16 [Dv,Hv,T,B]. The invalid record suffix is
 * unchanged, while the invalid out suffix is exact BF16 zero. Like the GDN
 * record kernel, q/k are always L2-normalized. Live out and the final pooled
 * states (never written) must match the direct execution bit-identically.
 */
void gated_delta_product_replay_record(const Tensor& q, const Tensor& k, const Tensor& v,
                                       const Tensor& g, const Tensor& beta, float scale,
                                       const Tensor& ssm_states, const Tensor& valid_columns,
                                       const Tensor& initial_state_slots, Tensor& key_record,
                                       Tensor& value_record, Tensor& g_record, Tensor& beta_record,
                                       Tensor& out, cudaStream_t stream,
                                       GdnHeadMap map = GdnHeadMap::Blocked);

} // namespace ninfer::ops

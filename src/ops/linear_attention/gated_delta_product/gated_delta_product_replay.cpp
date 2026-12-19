#include "ninfer/ops/gated_delta_product_replay.h"

#include "core/device.h"
#include "ops/linear_attention/gated_delta_net/launch.h"

#include <cstdint>
#include <stdexcept>
#include <string>

namespace ninfer::ops {
namespace {

void require_shape(const Tensor& t, std::int32_t n0, std::int32_t n1, std::int32_t n2,
                   std::int32_t n3, const char* name) {
    if (t.ne[0] != n0 || t.ne[1] != n1 || t.ne[2] != n2 || t.ne[3] != n3) {
        throw std::invalid_argument(std::string("gated_delta_product_replay_fold: invalid shape for ") +
                                    name);
    }
}

void require_state_dtype(DType dtype, const char* what) {
    if (dtype != DType::FP32 && dtype != DType::FP16) {
        throw std::invalid_argument(std::string("gated_delta_product_replay_fold: ") + what +
                                    " must be FP32 or FP16");
    }
}

void validate_plan(const GdpReplayRecords& records, const GdpFoldStates& states) {
    constexpr std::int32_t kDk = 128;
    const auto& r              = records;
    if (r.qk_heads <= 0 || r.value_heads < r.qk_heads || r.value_heads % r.qk_heads != 0) {
        throw std::invalid_argument("gated_delta_product_replay_fold: invalid head counts");
    }
    if (r.width <= 0 || r.width > 16 || r.num_householder <= 0) {
        throw std::invalid_argument("gated_delta_product_replay_fold: width must be in [1,16]");
    }
    if (r.dv_dim < 16 || r.dv_dim > kDk || r.dv_dim % 16 != 0) {
        throw std::invalid_argument("gated_delta_product_replay_fold: invalid Dv");
    }
    if (r.layers <= 0 || r.record_capacity <= 0) {
        throw std::invalid_argument("gated_delta_product_replay_fold: invalid layers/capacity");
    }
    const std::int32_t steps = r.width * r.num_householder;
    const std::int32_t outer = r.layers * r.record_capacity;
    auto req = [&](const Tensor& t, DType dtype, std::int32_t n0, std::int32_t n1,
                   std::int32_t n2, const char* name) {
        if (t.dtype != dtype) {
            throw std::invalid_argument(
                std::string("gated_delta_product_replay_fold: ") + name + " has wrong dtype");
        }
        require_shape(t, n0, n1, n2, outer, name);
        if (!t.is_contiguous() || t.data == nullptr) {
            throw std::invalid_argument(
                std::string("gated_delta_product_replay_fold: ") + name +
                " must be contiguous and non-null");
        }
    };
    req(records.key, DType::BF16, kDk, r.qk_heads, steps, "key records");
    req(records.value, DType::BF16, r.dv_dim, r.value_heads, steps, "value records");
    require_shape(records.g, r.value_heads, r.width, outer, 1, "g records");
    require_shape(records.beta, r.value_heads, steps, outer, 1, "beta records");
    for (const Tensor* t : {&records.g, &records.beta}) {
        if (t->dtype != DType::FP32 || !t->is_contiguous() || t->data == nullptr) {
            throw std::invalid_argument(
                std::string("gated_delta_product_replay_fold: g/beta records must be "
                            "contiguous non-null FP32"));
        }
    }

    require_state_dtype(states.dtype, "fold states");
    if (states.data == nullptr || states.layers != r.layers || states.slots <= 0 ||
        states.dv_dim != r.dv_dim || states.value_heads != r.value_heads) {
        throw std::invalid_argument("gated_delta_product_replay_fold: invalid fold states");
    }
    const std::int64_t slot_stride =
        static_cast<std::int64_t>(r.value_heads) * r.dv_dim * kDk;
    if (states.layer_stride_elements < static_cast<std::int64_t>(states.slots) * slot_stride) {
        throw std::invalid_argument(
            "gated_delta_product_replay_fold: layer stride too small for slots");
    }
}

} // namespace

GatedDeltaProductReplayFoldPlan::GatedDeltaProductReplayFoldPlan(const GdpReplayRecords& records,
                                                                 const GdpFoldStates& states)
    : records_(records), states_(states) {
    validate_plan(records_, states_);
}

void GatedDeltaProductReplayFoldPlan::execute(std::span<const GdpReplayFoldRow> rows,
                                              cudaStream_t stream) const {
    if (rows.empty() || rows.size() > 8 ||
        static_cast<std::int32_t>(rows.size()) > records_.record_capacity) {
        throw std::invalid_argument("gated_delta_product_replay_fold: invalid active row count");
    }
    detail::gated_delta_net::GdnReplayFoldKernelRows packed{};
    for (std::size_t b = 0; b < rows.size(); ++b) {
        const auto& row = rows[b];
        if (row.source_state_slot < 0 || row.source_state_slot >= states_.slots ||
            row.destination_state_slot < 0 || row.destination_state_slot >= states_.slots) {
            throw std::invalid_argument("gated_delta_product_replay_fold: slot out of range");
        }
        if (row.commit_columns < 0 || row.commit_columns > records_.width) {
            throw std::invalid_argument("gated_delta_product_replay_fold: commit out of range");
        }
        packed.row[b] = {row.source_state_slot, row.destination_state_slot, row.commit_columns, 0};
    }
    for (std::size_t a = 0; a < rows.size(); ++a) {
        for (std::size_t b = 0; b < rows.size(); ++b) {
            if (a == b) continue;
            const auto& dst = rows[a];
            const auto& src = rows[b];
            if (dst.destination_state_slot == src.destination_state_slot) {
                throw std::invalid_argument(
                    "gated_delta_product_replay_fold: destinations must be distinct");
            }
            if (dst.destination_state_slot == src.source_state_slot &&
                dst.destination_state_slot != dst.source_state_slot) {
                throw std::invalid_argument(
                    "gated_delta_product_replay_fold: destination overwrites another row's source");
            }
        }
    }
    detail::gated_delta_net::GdpReplayRecords detail_records{
        records_.key,
        records_.value,
        records_.g,
        records_.beta,
        {records_.qk_heads,
         records_.value_heads,
         records_.width,
         records_.num_householder,
         records_.layers,
         records_.record_capacity,
         records_.dv_dim,
         records_.map},
    };
    detail::gated_delta_net::GdpFoldStatesBase detail_states{
        states_.data,
        states_.layer_stride_elements,
        states_.dtype,
    };
    detail::gated_delta_net::launch_gdp_fold(detail_records, detail_states, packed,
                                             static_cast<std::int32_t>(rows.size()), stream);
}

} // namespace ninfer::ops

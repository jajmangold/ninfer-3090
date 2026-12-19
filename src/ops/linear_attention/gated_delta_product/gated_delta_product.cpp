#include "ninfer/ops/gated_delta_product.h"

#include "core/device.h"
#include "ops/linear_attention/gated_delta_net/launch.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace ninfer::ops {
namespace {

inline constexpr std::int32_t kGdpStateKDim = 128;

void require_dtype(const Tensor& t, DType dtype, const char* name) {
    if (t.dtype != dtype) { throw std::invalid_argument(std::string("gated_delta_product: ") + name); }
}

void require_state_dtype(const Tensor& tensor, const char* message) {
    if (tensor.dtype != DType::FP32 && tensor.dtype != DType::FP16) {
        throw std::invalid_argument(std::string("gated_delta_product: ") + message);
    }
}

void require_shape(const Tensor& t, std::int32_t n0, std::int32_t n1, std::int32_t n2,
                   std::int32_t n3, const char* name) {
    if (t.ne[0] != n0 || t.ne[1] != n1 || t.ne[2] != n2 || t.ne[3] != n3) {
        throw std::invalid_argument(std::string("gated_delta_product: invalid shape for ") + name);
    }
}

void require_contiguous_nonnull(const Tensor& t, const char* name) {
    if (!t.is_contiguous()) {
        throw std::invalid_argument(std::string("gated_delta_product: ") + name +
                                    " must be contiguous");
    }
    if (t.data == nullptr) {
        throw std::invalid_argument(std::string("gated_delta_product: ") + name +
                                    " data must be non-null");
    }
}

void validate_gdp_recurrent(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& g,
                            const Tensor& beta, float scale, const Tensor& ssm_state_in,
                            const Tensor& ssm_state_out, const Tensor& out) {
    require_dtype(q, DType::BF16, "q must be BF16");
    require_dtype(k, DType::BF16, "k must be BF16");
    require_dtype(v, DType::BF16, "v must be BF16");
    require_dtype(out, DType::BF16, "out must be BF16");
    require_dtype(g, DType::FP32, "g must be FP32");
    require_dtype(beta, DType::FP32, "beta must be FP32");
    require_state_dtype(ssm_state_in, "ssm_state_in must be FP32 or FP16");
    require_state_dtype(ssm_state_out, "ssm_state_out must be FP32 or FP16");
    if (ssm_state_in.dtype != ssm_state_out.dtype) {
        throw std::invalid_argument("gated_delta_product: state read/write dtypes differ");
    }

    if (q.ne[0] != kGdpStateKDim || k.ne[0] != kGdpStateKDim) {
        throw std::invalid_argument(
            "gated_delta_product: q/k head dimension is fixed at 128 in this revision");
    }
    const std::int32_t dv = v.ne[0];
    if (dv < 16 || dv > kGdpStateKDim || dv % 16 != 0) {
        throw std::invalid_argument(
            "gated_delta_product: v head dimension must be a multiple of 16 in [16,128]");
    }
    if (out.ne[0] != dv) {
        throw std::invalid_argument("gated_delta_product: out head dimension must match v");
    }
    const std::int32_t qk_heads    = q.ne[1];
    const std::int32_t value_heads  = v.ne[1];
    const std::int32_t tokens       = q.ne[2];
    if (qk_heads <= 0 || value_heads < qk_heads || value_heads % qk_heads != 0 || tokens <= 0) {
        throw std::invalid_argument("gated_delta_product: invalid heads or token count");
    }
    if (q.ne[3] != 1 || out.ne[3] != 1) {
        throw std::invalid_argument("gated_delta_product: q/out batch must be 1");
    }
    if (k.ne[2] % tokens != 0) {
        throw std::invalid_argument(
            "gated_delta_product: k columns must fan out over q columns by an integer");
    }
    const std::int32_t num_householder = k.ne[2] / tokens;
    require_shape(k, kGdpStateKDim, qk_heads, tokens * num_householder, 1, "k");
    require_shape(v, dv, value_heads, tokens * num_householder, 1, "v");
    require_shape(out, dv, value_heads, tokens, 1, "out");
    require_shape(g, value_heads, tokens, 1, 1, "g");
    require_shape(beta, value_heads, tokens * num_householder, 1, 1, "beta");
    require_shape(ssm_state_in, dv, kGdpStateKDim, value_heads, 1, "ssm_state_in");
    require_shape(ssm_state_out, dv, kGdpStateKDim, value_heads, 1, "ssm_state_out");

    require_contiguous_nonnull(q, "q");
    require_contiguous_nonnull(k, "k");
    require_contiguous_nonnull(v, "v");
    require_contiguous_nonnull(g, "g");
    require_contiguous_nonnull(beta, "beta");
    require_contiguous_nonnull(ssm_state_in, "ssm_state_in");
    require_contiguous_nonnull(ssm_state_out, "ssm_state_out");
    require_contiguous_nonnull(out, "out");

    const float expected_scale = 1.0f / std::sqrt(static_cast<float>(kGdpStateKDim));
    if (!std::isfinite(scale) || scale <= 0.0f || std::abs(scale - expected_scale) > 1.0e-6f) {
        throw std::invalid_argument("gated_delta_product: scale must be 1/sqrt(128)");
    }
}

} // namespace

std::size_t gated_delta_product_workspace_capacity_bytes() { return 0; }

void gated_delta_product(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& g,
                         const Tensor& beta, float scale, bool normalize_qk,
                         const Tensor& ssm_state_in, Tensor& ssm_state_out, Tensor& out,
                         DeviceExecutionView execution, GdnHeadMap map) {
    validate_gdp_recurrent(q, k, v, g, beta, scale, ssm_state_in, ssm_state_out, out);
    if (execution.multiprocessor_count <= 0) {
        throw std::invalid_argument("gated_delta_product: invalid SM count");
    }
    detail::gated_delta_net::launch_gdp_recurrent(q, k, v, g, beta, scale, normalize_qk,
                                                  ssm_state_in, ssm_state_out, out,
                                                  execution.stream, map);
}

void validate_gdp_batch_update(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& g,
                               const Tensor& beta, float scale, const Tensor& ssm_states,
                               const Tensor& source_state_slots,
                               const Tensor& destination_state_slots, const Tensor& out) {
    constexpr std::int32_t kMaximumBatch = 8;
    require_dtype(q, DType::BF16, "q must be BF16");
    require_dtype(k, DType::BF16, "k must be BF16");
    require_dtype(v, DType::BF16, "v must be BF16");
    require_dtype(out, DType::BF16, "out must be BF16");
    require_dtype(g, DType::FP32, "g must be FP32");
    require_dtype(beta, DType::FP32, "beta must be FP32");
    require_state_dtype(ssm_states, "ssm_states must be FP32 or FP16");
    require_dtype(source_state_slots, DType::I32, "source_state_slots must be I32");
    require_dtype(destination_state_slots, DType::I32, "destination_state_slots must be I32");

    if (q.ne[0] != kGdpStateKDim || k.ne[0] != kGdpStateKDim) {
        throw std::invalid_argument(
            "gated_delta_product: q/k head dimension is fixed at 128 in this revision");
    }
    const std::int32_t dv = v.ne[0];
    if (dv < 16 || dv > kGdpStateKDim || dv % 16 != 0) {
        throw std::invalid_argument(
            "gated_delta_product: v head dimension must be a multiple of 16 in [16,128]");
    }
    if (out.ne[0] != dv) {
        throw std::invalid_argument("gated_delta_product: out head dimension must match v");
    }
    const std::int32_t qk_heads   = q.ne[1];
    const std::int32_t value_heads = v.ne[1];
    const std::int32_t batch       = q.ne[3];
    if (qk_heads <= 0 || value_heads < qk_heads || value_heads % qk_heads != 0 || batch <= 0 ||
        batch > kMaximumBatch || q.ne[2] != 1) {
        throw std::invalid_argument("gated_delta_product: batch update requires B=1..8 and W=1");
    }
    const std::int32_t num_householder = k.ne[2];
    if (num_householder <= 0) {
        throw std::invalid_argument("gated_delta_product: batch update requires nh>=1");
    }
    require_shape(q, kGdpStateKDim, qk_heads, 1, batch, "q");
    require_shape(k, kGdpStateKDim, qk_heads, num_householder, batch, "k");
    require_shape(v, dv, value_heads, num_householder, batch, "v");
    require_shape(out, dv, value_heads, 1, batch, "out");
    require_shape(g, value_heads, 1, batch, 1, "g");
    require_shape(beta, value_heads, num_householder, batch, 1, "beta");
    if (ssm_states.ne[0] != dv || ssm_states.ne[1] != kGdpStateKDim ||
        ssm_states.ne[2] != value_heads || ssm_states.ne[3] <= 0) {
        throw std::invalid_argument("gated_delta_product: invalid shape for pooled ssm_states");
    }
    require_shape(source_state_slots, batch, 1, 1, 1, "source_state_slots");
    require_shape(destination_state_slots, batch, 1, 1, 1, "destination_state_slots");

    require_contiguous_nonnull(q, "q");
    require_contiguous_nonnull(k, "k");
    require_contiguous_nonnull(v, "v");
    require_contiguous_nonnull(g, "g");
    require_contiguous_nonnull(beta, "beta");
    require_contiguous_nonnull(ssm_states, "ssm_states");
    require_contiguous_nonnull(source_state_slots, "source_state_slots");
    require_contiguous_nonnull(destination_state_slots, "destination_state_slots");
    require_contiguous_nonnull(out, "out");

    const float expected_scale = 1.0f / std::sqrt(static_cast<float>(kGdpStateKDim));
    if (!std::isfinite(scale) || scale <= 0.0f || std::abs(scale - expected_scale) > 1.0e-6f) {
        throw std::invalid_argument("gated_delta_product: scale must be 1/sqrt(128)");
    }
}

void gated_delta_product_batch_update(const Tensor& q, const Tensor& k, const Tensor& v,
                                      const Tensor& g, const Tensor& beta, float scale,
                                      bool normalize_qk, Tensor& ssm_states,
                                      const Tensor& source_state_slots,
                                      const Tensor& destination_state_slots, Tensor& out,
                                      cudaStream_t stream, GdnHeadMap map) {
    validate_gdp_batch_update(q, k, v, g, beta, scale, ssm_states, source_state_slots,
                              destination_state_slots, out);
    detail::gated_delta_net::launch_gdp_batch_update(q, k, v, g, beta, scale, normalize_qk,
                                                     ssm_states, source_state_slots,
                                                     destination_state_slots, out, stream, map);
}

void validate_gdp_replay_record(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& g,
                                const Tensor& beta, float scale, const Tensor& ssm_states,
                                const Tensor& valid_columns, const Tensor& initial_state_slots,
                                const Tensor& key_record, const Tensor& value_record,
                                const Tensor& g_record, const Tensor& beta_record,
                                const Tensor& out) {
    constexpr std::int32_t kMaximumBatch = 8;
    require_dtype(q, DType::BF16, "q must be BF16");
    require_dtype(k, DType::BF16, "k must be BF16");
    require_dtype(v, DType::BF16, "v must be BF16");
    require_dtype(out, DType::BF16, "out must be BF16");
    require_dtype(g, DType::FP32, "g must be FP32");
    require_dtype(beta, DType::FP32, "beta must be FP32");
    require_state_dtype(ssm_states, "ssm_states must be FP32 or FP16");
    require_dtype(initial_state_slots, DType::I32, "initial_state_slots must be I32");
    require_dtype(key_record, DType::BF16, "key_record must be BF16");
    require_dtype(value_record, DType::BF16, "value_record must be BF16");
    require_dtype(g_record, DType::FP32, "g_record must be FP32");
    require_dtype(beta_record, DType::FP32, "beta_record must be FP32");

    if (q.ne[0] != kGdpStateKDim || k.ne[0] != kGdpStateKDim) {
        throw std::invalid_argument(
            "gated_delta_product: q/k head dimension is fixed at 128 in this revision");
    }
    const std::int32_t dv = v.ne[0];
    if (dv < 16 || dv > kGdpStateKDim || dv % 16 != 0) {
        throw std::invalid_argument(
            "gated_delta_product: v head dimension must be a multiple of 16 in [16,128]");
    }
    if (out.ne[0] != dv) {
        throw std::invalid_argument("gated_delta_product: out head dimension must match v");
    }
    const std::int32_t qk_heads    = q.ne[1];
    const std::int32_t value_heads  = v.ne[1];
    const std::int32_t tokens       = q.ne[2];
    const std::int32_t batch        = q.ne[3];
    if (qk_heads <= 0 || value_heads < qk_heads || value_heads % qk_heads != 0) {
        throw std::invalid_argument("gated_delta_product: invalid heads");
    }
    if (tokens <= 0 || tokens > 16 || batch <= 0 || batch > kMaximumBatch) {
        throw std::invalid_argument(
            "gated_delta_product: record requires T in [1,16] and B in [1,8]");
    }
    if (k.ne[2] % tokens != 0) {
        throw std::invalid_argument(
            "gated_delta_product: k columns must fan out over q columns by an integer");
    }
    const std::int32_t num_householder = k.ne[2] / tokens;
    const std::int32_t steps           = tokens * num_householder;
    require_shape(q, kGdpStateKDim, qk_heads, tokens, batch, "q");
    require_shape(k, kGdpStateKDim, qk_heads, steps, batch, "k");
    require_shape(v, dv, value_heads, steps, batch, "v");
    require_shape(out, dv, value_heads, tokens, batch, "out");
    require_shape(g, value_heads, tokens, batch, 1, "g");
    require_shape(beta, value_heads, steps, batch, 1, "beta");
    if (ssm_states.ne[0] != dv || ssm_states.ne[1] != kGdpStateKDim ||
        ssm_states.ne[2] != value_heads || ssm_states.ne[3] <= 0) {
        throw std::invalid_argument("gated_delta_product: invalid shape for pooled ssm_states");
    }
    require_shape(initial_state_slots, batch, 1, 1, 1, "initial_state_slots");
    require_shape(key_record, kGdpStateKDim, qk_heads, steps, batch, "key_record");
    require_shape(value_record, dv, value_heads, steps, batch, "value_record");
    require_shape(g_record, value_heads, tokens, batch, 1, "g_record");
    require_shape(beta_record, value_heads, steps, batch, 1, "beta_record");

    require_contiguous_nonnull(q, "q");
    require_contiguous_nonnull(k, "k");
    require_contiguous_nonnull(v, "v");
    require_contiguous_nonnull(g, "g");
    require_contiguous_nonnull(beta, "beta");
    require_contiguous_nonnull(ssm_states, "ssm_states");
    require_contiguous_nonnull(initial_state_slots, "initial_state_slots");
    require_contiguous_nonnull(key_record, "key_record");
    require_contiguous_nonnull(value_record, "value_record");
    require_contiguous_nonnull(g_record, "g_record");
    require_contiguous_nonnull(beta_record, "beta_record");
    require_contiguous_nonnull(out, "out");
    if (valid_columns.data != nullptr) {
        require_dtype(valid_columns, DType::I32, "valid_columns must be I32");
        require_shape(valid_columns, batch, 1, 1, 1, "valid_columns");
        require_contiguous_nonnull(valid_columns, "valid_columns");
    }

    const float expected_scale = 1.0f / std::sqrt(static_cast<float>(kGdpStateKDim));
    if (!std::isfinite(scale) || scale <= 0.0f || std::abs(scale - expected_scale) > 1.0e-6f) {
        throw std::invalid_argument("gated_delta_product: scale must be 1/sqrt(128)");
    }
}

void gated_delta_product_replay_record(const Tensor& q, const Tensor& k, const Tensor& v,
                                       const Tensor& g, const Tensor& beta, float scale,
                                       const Tensor& ssm_states, const Tensor& valid_columns,
                                       const Tensor& initial_state_slots, Tensor& key_record,
                                       Tensor& value_record, Tensor& g_record, Tensor& beta_record,
                                       Tensor& out, cudaStream_t stream, GdnHeadMap map) {
    validate_gdp_replay_record(q, k, v, g, beta, scale, ssm_states, valid_columns,
                               initial_state_slots, key_record, value_record, g_record,
                               beta_record, out);
    detail::gated_delta_net::launch_gdp_record(q, k, v, g, beta, scale, ssm_states, valid_columns,
                                               initial_state_slots, key_record, value_record,
                                               g_record, beta_record, out, stream, map);
}

} // namespace ninfer::ops

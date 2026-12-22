#include "core/weight.h"
#include "ops/sparse_moe/decode/sparse_moe_decode.h"

#include "core/layout.h"

#include <cstdlib>
#include <map>
#include <mutex>
#include <stdexcept>
#include <tuple>

namespace ninfer::ops::detail {
namespace {
// The D4 epilogue warms at most this many bytes of the next consumer's weights: far below the
// 96 MiB L2, so the warmed block cannot evict what it was meant to help.
constexpr std::size_t kNextWeightPrefetchLimit = std::size_t{8} << 20;
} // namespace

std::size_t sparse_moe_decode_workspace_bytes(std::int32_t top_k) {
    WorkspaceLayoutBuilder layout;
    (void)allocate_sparse_moe_decode_workspace(layout, top_k);
    return layout.peak_bytes(1);
}

SparseMoeDecodePlan resolve_sparse_moe_decode_plan(QType routed_gate_up, QType routed_down,
                                                   std::int32_t top_k,
                                                   const SparseMoeHints& hints) {
    const bool main_profile =
        routed_gate_up == QType::Q4_G64_FP16 &&
        (routed_down == QType::Q5_G64_FP16 || routed_down == QType::Q6_G64_FP16);
    const bool mtp_profile =
        routed_gate_up == QType::Q8_G32_FP16 && routed_down == QType::Q8_G32_FP16;
    if (!main_profile && !mtp_profile) {
        throw std::invalid_argument("sparse_moe: unsupported routed codec profile");
    }

    // Activation quantization changes greedy output. Keep both stages opt-in,
    // including the Volta top-16 route that reuses the D3 input across experts.
    // The env vars are read on every call (not cached-static), so a setenv
    // between calls still takes effect exactly as before this cache existed;
    // no test flips them mid-process today, but the contract is preserved.
    // Only the workspace-layout size is cached, keyed by the resolved flags
    // together with the codec profile and top_k. Per-call hints below are
    // applied after the lookup and are never cached.
    bool dp4a_d3 = false;
    bool dp4a_d4 = false;
    if (const char* env = std::getenv("NINFER_MOE_DP4A")) {
        dp4a_d3 = dp4a_d4 = env[0] != '0';
    }
    if (const char* env = std::getenv("NINFER_MOE_DP4A_D3")) {
        dp4a_d3 = env[0] != '0';
    }
    if (const char* env = std::getenv("NINFER_MOE_DP4A_D4")) {
        dp4a_d4 = env[0] != '0';
    }

    using PlanKey = std::tuple<int, int, std::int32_t, bool, bool>;
    // Function-local static mutex + map, matching the cache pattern in
    // causal_cache/small_t_k8v4.cu. The wrapper otherwise keeps no statics.
    static std::mutex mutex;
    static std::map<PlanKey, std::size_t> workspace_bytes_by_key;
    const PlanKey key{static_cast<int>(routed_gate_up), static_cast<int>(routed_down), top_k, dp4a_d3,
                      dp4a_d4};
    std::size_t workspace_bytes = 0;
    {
        const std::scoped_lock lock(mutex);
        const auto found = workspace_bytes_by_key.find(key);
        if (found != workspace_bytes_by_key.end()) {
            workspace_bytes = found->second;
        } else {
            workspace_bytes = sparse_moe_decode_workspace_bytes(top_k);
            workspace_bytes_by_key.emplace(key, workspace_bytes);
        }
    }

    SparseMoeDecodePlan plan;
    plan.workspace_bytes = workspace_bytes;
    plan.dp4a_d3         = dp4a_d3;
    plan.dp4a_d4         = dp4a_d4;
    if (hints.next_weight_prefetch != nullptr) {
        plan.next_weight_prefetch = hints.next_weight_prefetch;
        plan.next_weight_prefetch_bytes =
            hints.next_weight_prefetch_bytes < kNextWeightPrefetchLimit
                ? hints.next_weight_prefetch_bytes
                : kNextWeightPrefetchLimit;
    }
    return plan;
}

} // namespace ninfer::ops::detail

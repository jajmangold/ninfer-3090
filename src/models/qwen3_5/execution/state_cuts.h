#pragma once

// The columns a prefill chunk's GDN layers decompose their recurrent state at when the chunk holds
// a checkpoint (TextContext::set_prefill_state_split): the checkpoint's column and every boundary
// strictly inside the chunk, ascending, each once. A long merged prompt call can carry any number of
// rewrite execution frontiers in one chunk (agent prompts with many compaction points and a
// 2048-token chunk), so the list is not bounded.

#include <algorithm>
#include <cstdint>
#include <span>
#include <vector>

namespace ninfer::models::qwen3_5::execution {

// chunk_begin: the chunk's absolute first position; len: its columns; split_column: the
// checkpoint's column inside it (0 < split_column < len).
inline void collect_state_cuts(std::int32_t split_column, std::span<const std::uint32_t> boundaries,
                               std::int64_t chunk_begin, std::int32_t len,
                               std::vector<std::int32_t>& cuts) {
    cuts.clear();
    cuts.push_back(split_column);
    for (const std::uint32_t boundary : boundaries) {
        const std::int64_t column = static_cast<std::int64_t>(boundary) - chunk_begin;
        if (column <= 0 || column >= len || column == split_column) { continue; }
        cuts.push_back(static_cast<std::int32_t>(column));
    }
    std::sort(cuts.begin(), cuts.end());
    cuts.erase(std::unique(cuts.begin(), cuts.end()), cuts.end());
}

} // namespace ninfer::models::qwen3_5::execution

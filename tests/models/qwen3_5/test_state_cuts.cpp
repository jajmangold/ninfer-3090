// collect_state_cuts (models/qwen3_5/execution/state_cuts.h): the GDN decomposition columns of a
// prefill chunk that holds a checkpoint. Regression: a merged agent-prompt call with more than eight
// rewrite execution frontiers inside one 2048-token chunk used to throw "prefill state split has too
// many boundaries" (fixed array of 8) and fail the request.

#include "models/qwen3_5/execution/state_cuts.h"

#include <cstdint>
#include <iostream>
#include <vector>

namespace {

using ninfer::models::qwen3_5::execution::collect_state_cuts;

int failures = 0;

void expect(bool ok, const char* what) {
    if (!ok) {
        std::cerr << "FAIL: " << what << '\n';
        ++failures;
    }
}

} // namespace

int main() {
    std::vector<std::int32_t> cuts;

    // Chunk [100000, 102048), checkpoint at column 1500, 40 frontiers every 64 tokens from 99,968.
    std::vector<std::uint32_t> boundaries;
    for (std::uint32_t b = 99968; b < 99968 + 40 * 64; b += 64) { boundaries.push_back(b); }
    collect_state_cuts(1500, boundaries, 100000, 2048, cuts);
    // Frontiers strictly inside: 100032 .. 102016 -> columns 32 .. 2016 step 64 (32 of them), plus 1500.
    expect(cuts.size() == 33, "every inside frontier and the checkpoint are kept (33 > 8)");
    bool ascending = true;
    for (std::size_t i = 1; i < cuts.size(); ++i) { ascending = ascending && cuts[i - 1] < cuts[i]; }
    expect(ascending, "cuts ascending and unique");
    expect(cuts.front() == 32 && cuts.back() == 2016, "first and last inside frontier");

    // Frontiers at the chunk edges, outside it, on the checkpoint or repeated are dropped.
    collect_state_cuts(10, std::vector<std::uint32_t>{0, 5, 10, 10, 20, 20, 64, 70}, 0, 64, cuts);
    expect((cuts == std::vector<std::int32_t>{5, 10, 20}), "edges, checkpoint and repeats dropped");

    // No frontiers: only the checkpoint.
    collect_state_cuts(7, {}, 0, 64, cuts);
    expect((cuts == std::vector<std::int32_t>{7}), "checkpoint alone");

    std::cout << (failures == 0 ? "OK" : "FAIL") << " qwen3_5 state cuts\n";
    return failures == 0 ? 0 : 1;
}

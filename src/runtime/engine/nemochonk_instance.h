#pragma once

// Written for NInfer-3090. NemoChonk Engine dispatch (slice S7b, #79):
// recognition only. A NemoChonk artifact is recognised explicitly and
// refused with a named error — there is no Engine materialization or
// forward path yet (correctness acceptance #68 open; residency strategy
// undecided). No instance type exists until a serving slice lands.

#include <filesystem>

namespace ninfer::runtime {

// True when the artifact at `artifact` carries the NemoChonk text config.
// Never throws: an unreadable or foreign artifact is simply not NemoChonk.
[[nodiscard]] bool artifact_is_nemochonk(const std::filesystem::path& artifact) noexcept;

// Always throws std::invalid_argument: the predicate is re-checked so a
// routing mistake fails loudly instead of constructing the wrong model.
[[noreturn]] void construct_nemochonk(const std::filesystem::path& artifact);

}  // namespace ninfer::runtime

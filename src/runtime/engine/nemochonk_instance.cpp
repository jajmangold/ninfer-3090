// Written for NInfer-3090. NemoChonk Engine dispatch (slice S7b, #79):
// recognition + explicit refusal. The predicate mirrors
// dsv4_instance.cpp's artifact_is_dsv4; construct_nemochonk allocates
// nothing and always throws until a serving Engine arm exists.

#include "runtime/engine/nemochonk_instance.h"

#include "artifact/reader.h"
#include "models/nemochonk/model.h"

#include <stdexcept>

namespace ninfer::runtime {

bool artifact_is_nemochonk(const std::filesystem::path& artifact) noexcept {
    try {
        const artifact::Reader reader(artifact);
        return models::nemochonk::is_nemochonk(reader);
    } catch (...) {
        return false;
    }
}

[[noreturn]] void construct_nemochonk(const std::filesystem::path& artifact) {
    if (!artifact_is_nemochonk(artifact)) {
        throw std::invalid_argument("construct_nemochonk called on a non-NemoChonk artifact");
    }
    throw std::invalid_argument(
        "NemoChonk artifact recognised (S1-S7a) but no Engine materialization/forward yet "
        "(#79; correctness #68 open)");
}

}  // namespace ninfer::runtime

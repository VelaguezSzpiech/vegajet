// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "ir/lower/model.hpp"
#include <string>

namespace universal::lower {
// Single-file GGUF v2/v3, little endian. Owns copied tensor payloads; the mapping
// is released before return. Intended for bounded CPU reference runs, not GPU
// placement or loading an arbitrarily large model. Unknown semantics fail closed.
struct GgufLoadOptions {
    uint64_t max_tensor_bytes = 1ull << 30;
    uint64_t max_total_bytes = 2ull << 30;
};
ModelDesc load_gguf(const std::string& path, const GgufLoadOptions& = {});
} // namespace universal::lower

// SPDX-License-Identifier: AGPL-3.0-only
// Narrow diagnostic gate. The general RawBatch host proof can exercise more
// rows and longer contexts on CPU, but only two replicated states fit here.
#pragma once
#include "native_batch.hpp"
#include "tools/hy41_determinism.hpp"
#include <cstdlib>
#include <string_view>

namespace vegajet::hy41::slots {
constexpr uint64_t kSerialBytes[] = {28554136576ULL, 28487334144ULL, 28455893248ULL};
constexpr uint64_t kExtraBytes = 2340096000ULL;
constexpr uint64_t expected_taken(uint32_t c) {
    return c < kCards ? kSerialBytes[c] + kExtraBytes : UINT64_MAX;
}

template<class Cases>
bool bounded_admission(uint32_t width, uint32_t context, uint32_t format, bool checked,
                       const Cases& cases) {
    const auto env_is = [](const char* key, std::string_view value) {
        const auto* p = std::getenv(key);
        return p && std::string_view(p) == value;
    };
    if (width != 2 || context != 262144 || format != far::kFar8 || !checked ||
        !diagnostic::reset_padding() || !env_is("HY41_TRACE_COMMITTED", "2") ||
        std::getenv("ROOM_COUNT") || std::getenv("HY41_BEST") ||
        std::getenv("HY41_OVERLAY_BASE") || std::getenv("LD_PRELOAD") ||
        cases.size() != width || NativeState(context).bytes() != kExtraBytes)
        return false;
    // Keep this stage confined to short, deep-reader, full diagnostic rows.
    // Prompt bytes and slot identities are independently pinned by the runner.
    for (const auto& c : cases)
        if (c.tokens.size() <= kTopPositions || c.tokens.size() > 3497 || c.gen != 12)
            return false;
    return true;
}
}  // namespace vegajet::hy41::slots

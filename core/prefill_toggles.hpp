// SPDX-License-Identifier: AGPL-3.0-only
// Default-off runtime toggles for the batched-prefill levers. Every lever must be inert unless its variable is
// set to 1 (also accepted: true / on), so a production run keeps the sealed baseline path bit-for-bit and the new
// kernels are only reachable on purpose:
//   VEGAJET_PREFILL_W4A8   : arm the double-buffered 64x128 W4A8 prefill GEMM (vj_prefill_w4a8.hsaco)
//   VEGAJET_PLE_PREGATHER : gather + dequantize PLE rows with the one-shot OpenMP host gather
//   VEGAJET_DUAL_SPLITK   : let the prefill launch planner engage Split-K on skinny projections
// Header-only so every translation unit that reads a toggle (including the standalone KFD stub) links without
// pulling in the core library.
#pragma once

#include <cstdlib>
#include <cstring>

namespace vegajet::toggles {

// True for the affirmative spellings ("1", "true", "on"); null and anything else is false.
inline bool env_on(const char* value) {
    if (!value) return false;
    return std::strcmp(value, "1") == 0 || std::strcmp(value, "true") == 0 || std::strcmp(value, "on") == 0;
}

// Literal getenv names keep the CLI reference's environment audit exhaustive.
inline bool prefill_w4a8() { return env_on(std::getenv("VEGAJET_PREFILL_W4A8")); }
inline bool ple_pregather() { return env_on(std::getenv("VEGAJET_PLE_PREGATHER")); }
inline bool dual_splitk() { return env_on(std::getenv("VEGAJET_DUAL_SPLITK")); }

} // namespace vegajet::toggles

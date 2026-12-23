// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include <cstdlib>
#include <cstring>

namespace vjtm {
// POST_ONLY is the existing MEGA + NO_PRE packet policy. Use the same
// producers, eligibility checks and template keys; never mutate the environment.
inline bool post_only(const char* (*get)(const char*) = nullptr) {
    constexpr auto name = "VJ_DS41_VERIFY_TRUNK_MEGA_POST_ONLY";
    const char* v = get ? get(name) : std::getenv(name);
    return v && !std::strcmp(v, "1");
}
inline bool enabled() {
    const char* v = std::getenv("VJ_DS41_VERIFY_TRUNK_MEGA");
    return (v && !std::strcmp(v, "1")) || post_only();
}
inline bool no_pre() {
    const char* v = std::getenv("VJ_DS41_VERIFY_TRUNK_MEGA_NO_PRE");
    return (v && !std::strcmp(v, "1")) || post_only();
}
}  // namespace vjtm

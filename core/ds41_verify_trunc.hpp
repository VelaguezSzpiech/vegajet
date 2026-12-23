// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

#include "core/spec_cascade.hpp"
#include "ops/kernels/vj_ds41_verify_gu_woa_v3.hpp"
#include "ops/kernels/vj_ds41_verify_m12.hpp"
#include <algorithm>
#include <vector>
#include <cstdlib>
#include <cstring>

namespace vegajet::ds41trunc {
inline bool enabled() {
    const char* v = std::getenv("VJ_DS41_VERIFY_MOE_TRUNC_MASK");
    return v && !std::strcmp(v, "1");
}

// Zero means the ordinary unmasked pass. Only a failed survival test in the
// neural prefix discards rows: an unscored suffix is not a string of p=0s.
inline uint32_t live_rows(const float* probs, uint32_t neural, spec_cascade::DsparkConfidenceConfig cfg) {
    if (!neural || !probs || cfg.p_min <= 0 || cfg.lean_m2) return 0;
    cfg.max_keep = neural; // include a scored DLoop continuation
    const auto k = spec_cascade::dspark_confidence_keep_probs(probs, neural, cfg);
    return k < neural ? k + 1u : 0u; // root and row k (predicts the bonus) are live
}

inline size_t draft_limit(size_t proposed, uint32_t live) {
    return live ? std::min(proposed, size_t(live - 1u)) : proposed;
}

inline size_t matches(const int32_t* draft, const int32_t* preds, size_t limit) {
    size_t i = 0;
    while (i < limit && preds[i] == draft[i]) ++i;
    return i;
}

// Both direct GU and staged prep start with VerifyGuMArgs. The paired down
// consumes the same packed idx VA. Copy only IDs; weights remain row-local.
// Each barrier-ordered copy doubles the initialized span (no overlapping
// memcpy, no device readback). At M=12 this costs at most four packets.
template<class Copy>
bool route_copies(const std::vector<uint8_t>& args, uint32_t M, uint32_t live, Copy copy) {
    static_assert(offsetof(vjverify::v3::GuArgs, gu) == 0);
    constexpr uint32_t row = vjverify::kVerifyRouted * sizeof(int32_t);
    if (!live || live == M) return true;
    if (live > M || M > vjburst::width ||
        (args.size() != sizeof(vjverify::VerifyGuMArgs) && args.size() != sizeof(vjverify::v3::GuArgs))) return false;
    vjverify::VerifyGuMArgs gu;
    std::memcpy(&gu, args.data(), sizeof gu);
    if (gu.M != M || gu.coprune_flags || !gu.idx || gu.idx % 4 || gu.idx > UINT64_MAX - M * row) return false;
    const uint64_t src = gu.idx + (live - 1u) * row;
    for (uint32_t m = live; m < M;) {
        const uint32_t n = std::min(m - live + 1u, M - m);
        copy(gu.idx + m * row, src, n * row);
        m += n;
    }
    return true;
}
} // namespace vegajet::ds41trunc

// SPDX-License-Identifier: AGPL-3.0-only
// VJ_DS41_SCRATCH_ALIAS=1 (default 0 until verified): opt-in aliasing of non-overlapping temporary
// device workspaces in the DS41 engine. A workspace may share bytes only when its lifetime phases are
// disjoint and its [offset, offset+bytes) range stays inside the host allocation, clear of any persistent
// barrier lines. Every alias is checked at setup time (no release-build asserts-only enforcement):
//   * indexer score scratch is per-token scratch rewritten before every IndexerTopK read; all layers
//     share one rank-local pool (the score array is dead as soon as that layer's attention launch ends);
//   * fast_prefill descriptor staging (prefill-only) shares the decode values arena (decode-only);
//   * the grouped-MoE prefill scratch (prefill-only, MoE phase) aliases the unused data part of the CSA
//     Split-KV workspace (attention phase); its persistent barrier lines live after kSplitDataBytes and
//     are never overlapped.
#pragma once

#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace vegajet::ds41_scratch_alias {

inline bool env_on(const char* (*getenv_fn)(const char*) = nullptr) {
    const char* v = getenv_fn ? getenv_fn("VJ_DS41_SCRATCH_ALIAS") : std::getenv("VJ_DS41_SCRATCH_ALIAS");
    if (!v || !*v) return false;
    return !std::strcmp(v, "1") || !std::strcmp(v, "on") || !std::strcmp(v, "true") || !std::strcmp(v, "yes");
}

// Lifetime phases. A value written/read only in one phase may share storage with a value of a phase that
// has no bit in common. Persistent state carries kPersistent and is never an alias target.
enum Phase : uint32_t {
    kDecode = 1u << 0,    // M=1 decode
    kPrefill = 1u << 1,   // chunked batched prefill
    kVerify = 1u << 2,    // batched speculative verify
    kAttn = 1u << 3,      // per-layer attention / indexer phase (inside a token)
    kMoe = 1u << 4,       // per-layer routed-MoE phase (inside a token)
    kPersistent = 1u << 5 // survives tokens / chunks
};

inline bool phases_disjoint(uint32_t a, uint32_t b) { return (a & b) == 0u; }

// Range check for an alias slice [off, off+bytes) inside [0, limit), with optional reserved barrier prefix.
inline bool slice_fits(uint64_t off, uint64_t bytes, uint64_t limit) {
    return off <= limit && bytes <= limit - off;
}
inline bool ranges_overlap(uint64_t a0, uint64_t a1, uint64_t b0, uint64_t b1) {
    return a0 < b1 && b0 < a1;
}

struct Slot {
    const char* name = "";
    uint64_t base = 0, bytes = 0;
    uint32_t phases = 0;
};

// Strict alias assertion: the destination slot must not be persistent, the phases must be disjoint, and
// the byte range must fit the host allocation without touching reserved trailing barrier lines.
inline bool can_alias(const Slot& dst, const Slot& src, uint64_t host_bytes, uint64_t reserved_from = UINT64_MAX) {
    if (!src.bytes || !host_bytes) return false;
    if ((dst.phases & kPersistent) || (src.phases & kPersistent)) return false;
    if (!phases_disjoint(dst.phases, src.phases)) return false;
    if (!slice_fits(0, dst.bytes, host_bytes)) return false;
    if (!slice_fits(src.base, src.bytes, host_bytes)) return false;
    if (reserved_from != UINT64_MAX && src.base + src.bytes > reserved_from) return false;
    return true;
}

}  // namespace vegajet::ds41_scratch_alias

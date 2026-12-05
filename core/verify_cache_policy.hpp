// SPDX-License-Identifier: AGPL-3.0-only
// Per-expert cache policy for one TreeWY verify batch (host only, CPU only).
//
// A verify batch of M = K + 1 tokens loads the union of the predicted routed experts, and each distinct
// (layer, expert) pair is loaded once per pass. What the load instruction should do with the pair depends on
// whether another token of the SAME batch will read it again:
//
//   hits >= 2, or an expert the layer always keeps resident (shared):
//       glc = 0, slc = 0  -> value 0, cached in L2. Reused before the pass ends; a non-temporal hint here is
//       a measured regression (AGENTS.md dead ends: blanket glc=1 slc=1 on MoE sub-fields), so it never gets
//       streamed even when the batch is large.
//   exactly one hit, not shared:
//       glc = 1, slc = 1  -> value 3 (GLC bit = 1, SLC bit = 2), evict-first: a stream of one-shot experts
//       must not push the shared/reused ones out of L2.
//   not routed by any token of the batch:
//       value 0xFF, untouched. Also the value of every entry of a shared expert the pass never loads: the
//       hint belongs to the load, and a shared expert that is not loaded has no load to hint.
//
// The result is one compact table per layer (n_experts bytes, one byte per expert id), so the caller can
// copy it straight into the verify pass' per-expert weight-load descriptors. The routing is the predicted
// routing of the batch: predicted_routing() of the spec runtime already returns one spec_cascade::Routing
// ([layer] -> expert ids) per token, so that type is reused unchanged.
#pragma once

#include "core/spec_cascade.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace vegajet::spec {

// Load hints. The bit values are the instruction's own: GLC is bit 0, SLC is bit 1.
enum : uint8_t {
    kVerifyCacheKeep = 0x00,    // glc = 0, slc = 0: keep in L2 (hits >= 2, or shared)
    kVerifyCacheStream = 0x03,  // glc = 1, slc = 1: evict-first (exactly one hit, not shared)
    kVerifyCacheUnused = 0xFF,  // not routed by this batch: no load, no hint
};

struct VerifyCachePolicy {
    uint32_t n_layers = 0, n_experts = 0;
    std::vector<std::vector<uint8_t>> flags;  // [layer][expert], kVerifyCache* values
    uint32_t used = 0;                        // entries != 0xFF (weight loads the pass performs)
    uint32_t kept = 0;                        // entries == 0
    uint32_t streamed = 0;                    // entries == 3

    // Flag of one (layer, expert); 0xFF for an out-of-range pair.
    uint8_t at(uint32_t layer, uint32_t expert) const;
    // Table footprint, n_layers * n_experts bytes.
    size_t bytes() const { return flags.size() * size_t(n_experts); }
};

// predicted[i] = predicted routing of verify token i (i = 0 is the verified root, then the drafts): exactly
// n_layers entries, expert ids < n_experts, duplicates inside one token counted once. shared[layer] lists the
// ids that layer keeps resident (may be empty, and shared may be empty for "no shared experts"). Expert ids
// are not remapped: the table is indexed by the routed id.
bool verify_cache_policy(const std::vector<spec_cascade::Routing>& predicted,
                         const std::vector<std::vector<uint16_t>>& shared, uint32_t n_layers,
                         uint32_t n_experts, VerifyCachePolicy* out, std::string* err = nullptr);

}  // namespace vegajet::spec

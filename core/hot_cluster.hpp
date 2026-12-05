// SPDX-License-Identifier: AGPL-3.0-only
// Hot-tensor VA clustering for the KFD arena.
//
// Decode at M = 1 reads every dense tensor once per token but only top_k / n_experts of the routed experts. Packing
// the tensors that are read on every token into the fewest 2 MiB-aligned BO chunks keeps their translations in a
// small, stable set of GPU TLB entries while the routed experts stream through the rest of the arena. This planner
// picks the hot set and its order from per-token read rates only (no model names): highest reads-per-byte first,
// then larger first, then by name, into `chunks` x `chunk_bytes` (default 5 x 512 MiB, the KfdArena BO size), and
// applies it through KfdArena's HOT tier (enable_tiers), whose boundary is a BO chunk boundary.
#pragma once

#include "core/kfd_device.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace vegajet::hotva {

struct Candidate {
    std::string name;
    uint64_t bytes = 0;
    double reads_per_token = 0.0;  // expected fraction of the tensor read per decoded token (1 = all of it)
};

struct Placement {
    std::string name;
    uint64_t bytes = 0;
    uint64_t offset = 0;  // arena-relative
};

struct Plan {
    uint32_t chunks = 0;
    uint64_t chunk_bytes = 0;
    std::vector<Placement> hot;     // in placement order, offsets inside [0, chunks * chunk_bytes)
    std::vector<std::string> cold;  // everything else, in input order
    uint64_t hot_bytes = 0;         // bytes placed in the hot tier (aligned)
    double hot_read_share = 0.0;    // share of the per-token read bytes served from the hot tier
};

constexpr uint64_t kAlign = 4096;

// `align` must be a power of two. Tensors larger than the whole hot tier are never hot.
Plan plan_hot_cluster(const std::vector<Candidate>& tensors, uint32_t chunks = 5,
                      uint64_t chunk_bytes = kfd::kArenaChunkBytes, uint64_t align = kAlign);

// Applies the plan to an empty arena: enable_tiers(chunks * chunk_bytes) and one HOT allocation per hot tensor, in
// plan order. Returns false (arena untouched on the enable failure, rolled back on a mismatch) with the reason when
// the arena cannot hold the plan or an allocation lands somewhere other than the planned offset.
bool apply_hot_cluster(kfd::KfdArena& arena, const Plan& plan, std::string* why);

}  // namespace vegajet::hotva

// SPDX-License-Identifier: AGPL-3.0-only
// Expert down product in sets: launch arguments and the split of the rows (kernel, host, CPU proof). Weights as in vj_hy41_exp_abi.hpp.
//
// A group takes one set of kSetExperts experts and M = kSets rows at a time, instead of one row of all 16 experts: the activations it needs are
// 8 KB instead of 32 KB. The sums of a set go to mid; the last of the kSets groups with the same rows adds them, in the order of
// vj_hy41_down_row1_*. The groups are numbered set by set.
//
// Overlap: with ready != 0 the launch needs no barrier behind gate/up (vj_hy41_gu_ready_*). A gate/up group adds 1 to ready[set] when its rows
// are in a; a down group waits for need arrivals of its own four experts only. The packet processor places down groups after every gate/up group
// has its place, so a waiting group takes nothing from the groups it waits for. The wait ends after kReadyPolls polls: status = 1, no result.
// The last down group of a set clears its two words, so the same words serve every layer; the launch after down keeps its barrier.
#pragma once
#include "ops/kernels/hy41/vj_hy41_exp_abi.hpp"

namespace vegajet::hy41 {
constexpr uint32_t kDownSetAbi = 0x44534531u;
constexpr uint32_t kSetExperts = 4u, kSets = kExpSlots / kSetExperts;
constexpr uint32_t kSetPart = 128u;                    // most rows of a group
constexpr uint32_t kSetCells = kDownUnits / 16u;       // counters: one per group of rows and 64 rows, never cleared, count modulo kSets
struct alignas(8) DownSetArgs {
    uint64_t w, ids;
    uint64_t wt;    // f32[16]
    uint64_t a;     // f32[16][512]
    uint64_t out;   // f32[1536]
    uint64_t mid;   // f32[kSets][1536], scratch of this launch
    uint64_t cnt;   // u32[kSetCells], a multiple of kSets before and after every launch
    uint64_t ready;  // SetReady[kSets], zero before the first launch, or 0: everything in a is there already
    uint64_t status; // u32, set to 1 when a wait ran out
    uint32_t stride, q, rem, abi;  // tile t = group % tiles: q8_units(t, q, rem) steps of kSets rows
    uint32_t tiles, need;          // groups = tiles * kSets; need: gate/up groups per set
};
static_assert(sizeof(DownSetArgs) == 96);
struct alignas(64) SetReady { uint32_t arrived, pad0[7], passed, pad1[7]; };
static_assert(sizeof(SetReady) == 64);
constexpr uint32_t kReadyPolls = 1u << 17;             // about a tenth of a second
struct alignas(8) GuReadyArgs { GuArgs gu; uint64_t ready; };
static_assert(sizeof(GuReadyArgs) == 64);
// IQ3_S for the byte kernels: the sign of weight j of eight in bit j of its byte (A = idx0 | signs 0..7 << 8 | idx1 << 16 | signs 8..15 << 24)
// instead of the order of pack_exp_unit. One packed unit in place, same bytes. abi kDownSetSigns says that this was done.
constexpr uint32_t kDownSetSigns = 0x44534532u;
#if !defined(__HIP__)
inline void pack_exp_signs(uint8_t* unit, uint32_t nb) {
    for (uint32_t b = 0; b < nb; ++b) for (uint32_t l = 0; l < 16u; ++l) {
        uint8_t* p = unit + exp_off(21u, nb, b, l).a; uint32_t s = 0;
        for (uint32_t k = 0; k < 8u; ++k) s |= ((p[1] >> (7u - k)) & 1u) << (2u * k) | ((p[3] >> (7u - k)) & 1u) << (2u * k + 1u);
        p[1] = uint8_t(s), p[3] = uint8_t(s >> 8);
    }
}
#endif
constexpr uint32_t set_groups(uint32_t tiles) { return tiles * kSets; }
// ---- gate/up that pulls its work (vj_hy41_gu_pull_*): few groups stay for the whole launch and take the next two rows from a common counter,
// experts in order, so the first sets are complete early and all groups end together. Down follows without a barrier and needs kPullNeed arrivals a set.
constexpr uint32_t kPullAbi = 0x48595031u, kPullRows = 2u, kPullPer = kGuUnits / kPullRows, kPullAll = kExpSlots * kPullPer, kPullNeed = kSetExperts * kPullPer;
constexpr uint32_t kPullFixed = 2u;    // the first rounds of a group are its own by number: group + round * groups
constexpr uint32_t kPullCap = 40u;     // most rounds of a group (its local memory); groups * cap >= kPullAll
constexpr uint32_t kPullPolls = 1u << 17;
struct PullCount { uint32_t next, pad0[15], done, status, pad1[14]; };   // next and done are zero between launches; status 0 = fine
static_assert(sizeof(PullCount) == 128);
struct PullArgs {
    uint64_t w, ids, u, a;     // as GuArgs
    uint64_t count;            // PullCount
    uint64_t ready;            // SetReady[kSets]
    uint32_t stride; float clamp;
    uint32_t groups, abi;
};
static_assert(sizeof(PullArgs) == 64);
constexpr bool pull_groups_ok(uint32_t groups) { return groups && groups * kPullFixed <= kPullAll && groups * kPullCap >= kPullAll; }
}  // namespace vegajet::hy41

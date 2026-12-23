// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include <stdint.h>
namespace fitq_prefill {
using U=uint32_t;
constexpr U max_rows=128, max_experts=224, slots=6;
struct Group { U n, owner[max_rows]; };
struct GroupArgs {
    uint64_t ids, weights, compact, groups;
    U m, experts, id_stride, wt_stride; // bytes
};
struct Project {
    uint64_t bank, frames, out, groups;
    U k, experts;
    float unit;
    U reserved;
};
static_assert(sizeof(GroupArgs)==48 && sizeof(Project)==48);
// Aligned payloads: the eight-byte Q8 header starts at +8 mod 16.
// Once inverse completes, dy is reused for the 12-row shared W4 tiles.
struct Layout {
    uint64_t result, dy, gate, up, frame, frames, compact, groups, bytes;
    Layout(uint64_t base,U m) : result(base), dy(result+m*6*5120*4), gate(dy+m*6*5120*4),
        up(gate+m*6*768*4), frame(up+m*6*768*4+8), frames(frame+m*5136),
        compact(frames+m*6*784-8), groups(compact+m*48),
        bytes(groups-base+max_experts*sizeof(Group)) {}
};
inline constexpr const char* symbols[]={"vj_prefill_fitq_groups","vj_prefill_fitq_project","vj_prefill_fitq_bridge",
    "vj_ds41_fitq_act_bridge","vj_ds41_fitq_inverse_hdr","vj_ds41_fitq_w4_pack",
    "vj_ds41_fitq_w4_gu_act","vj_ds41_fitq_w4_combine"};
}

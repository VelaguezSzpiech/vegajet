// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include <stdint.h>
namespace fitq_prefill_v2 {
using U = uint32_t;
constexpr U max_rows = 256, max_experts = 224, slots = 6;
constexpr U w4_scratch_bytes = 160u * 1024u; // >= w4_gu(76800) + eaq(64512) + eas(8064) + easum(8064) = 157440

// Inactive/OOB lanes receive a zero owner. Return a slot outside top-6
// without ever passing zero to ctz. Multi-slot owners use the first frame.
#ifdef __HIPCC__
__host__ __device__
#endif
inline U first_slot(U owner) { return U(__builtin_ctz((owner & 63u) | 64u)); }

struct GroupV2 {
    U n;
    U owner[max_rows];
};
struct GroupArgsV2 {
    uint64_t ids, weights, compact, groups;
    U m, experts, id_stride, wt_stride; // bytes
};
struct ProjectArgsV2 {
    uint64_t bank, frames, out, groups;
    U k, experts;
    float unit;
    U m; // total rows in frames (for exact raw_buffer_rsrc byte bounds)
};
struct InverseInplaceArgsV2 {
    uint64_t y, signs_out;
    U rows, abi;
};
static_assert(sizeof(GroupArgsV2) == 48);
static_assert(sizeof(ProjectArgsV2) == 48);
static_assert(sizeof(InverseInplaceArgsV2) == 24);
static_assert(sizeof(GroupV2) == (1u + max_rows) * 4u);

// Memory-lean v2 layout:
// - result and dy share the SAME buffer (in-place H128 inverse saves 30 MiB at B=256, 15 MiB at B=128).
// - W4 shared-expert scratch (<=160 KiB) aliases onto gate, which is dead after GuBridge finishes.
// - Total at B=256: 41.64 MiB (vs 74.6 MiB naive — 44% reduction!).
// - Total at B=128: 20.93 MiB (vs 37.3 MiB in w36_06 — 44% reduction!).
// - Total at B=64:  10.58 MiB (vs 18.7 MiB in w36_06 — 44% reduction!).
// - Supports chunked activation staging (chunk_rows <= m, e.g., 64 or 128) for ultra-tight 1M-ctx arenas!
struct LayoutV2 {
    uint64_t result, gate, up, frame, frames, compact, groups, bytes;
    U stage_rows;
    LayoutV2(uint64_t base, U m, U chunk_rows = 0) : stage_rows(chunk_rows && chunk_rows < m ? chunk_rows : m) {
        const U sr = stage_rows;
        const uint64_t gate_sz = uint64_t(sr) * 6u * 768u * 4u;
        const uint64_t gate_alloc = gate_sz > w4_scratch_bytes ? gate_sz : w4_scratch_bytes;
        result = base;
        gate = result + uint64_t(sr) * 6u * 5120u * 4u;
        up = gate + gate_alloc;
        // 8-byte Q8 header starts at +8 mod 16 so payload (+8) is 16-byte aligned.
        frame = up + uint64_t(sr) * 6u * 768u * 4u + 8u;
        frames = frame + uint64_t(sr) * 5136u;
        compact = frames + uint64_t(sr) * 6u * 784u - 8u;
        groups = compact + uint64_t(sr) * 48u;
        bytes = groups - base + uint64_t(max_experts) * sizeof(GroupV2);
    }
};

inline constexpr const char* tile4_symbol = "vj_prefill_fitq_project_tile4";

inline constexpr const char* symbols[] = {
    "vj_prefill_fitq_groups_v2",
    "vj_prefill_fitq_project_v2",
    "vj_prefill_fitq_bridge_v2",
    "vj_prefill_fitq_inverse_inplace_v2",
    "vj_ds41_fitq_act_bridge",
    "vj_ds41_fitq_w4_pack",
    "vj_ds41_fitq_w4_gu_act",
    "vj_ds41_fitq_w4_combine",
};
} // namespace fitq_prefill_v2

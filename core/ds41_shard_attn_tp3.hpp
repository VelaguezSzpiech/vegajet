// SPDX-License-Identifier: AGPL-3.0-only
// VJ_DS41_SHARD_ATTN_TP3=1 (opt-in, default OFF): head-parallel TP=3 sharding of the otherwise-replicated DS41 attention trunk.
//
// `heads` attention heads are partitioned contiguously across `tp` symmetric ranks by the ceil/floor split
// (64 -> 22 / 21 / 21, 128 -> 43 / 43 / 42): every head belongs to exactly one rank, ordered, with no gap/overlap.
// wq_b rows (heads_per_rank * head_dim) and the q RoPE rows follow that partition; csa_attn runs only this rank's
// head range and writes zero rows for foreign heads.  wo_a is block-diagonal over `groups` (=8) groups of
// group_heads = heads / groups (=8) heads each; the contiguous head span touches a contiguous group span
// [g0, g1) (3 / 4 / 3 groups for 64 heads at TP=3).  Each rank keeps only its touched wo_a row blocks and the matching
// wo_b K-column block [g0*R, g1*R), so boundary groups shared by adjacent ranks agree by addition: the single
// existing wo_b ArTile AllReduce sums the partial outputs to the exact full-head result. No extra BAR0 AllReduce.
#pragma once

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace vegajet::shard_attn_tp3 {

inline bool env_on(const char* (*getenv_fn)(const char*) = nullptr) {
    const char* v = getenv_fn ? getenv_fn("VJ_DS41_SHARD_ATTN_TP3") : std::getenv("VJ_DS41_SHARD_ATTN_TP3");
    return v && *v && (!std::strcmp(v, "1") || !std::strcmp(v, "on") || !std::strcmp(v, "true") || !std::strcmp(v, "yes"));
}

struct HeadSpan {
    uint32_t begin = 0, end = 0;
    uint32_t size() const { return end > begin ? end - begin : 0u; }
};

inline bool group_align_24_16_24_on(const char* (*getenv_fn)(const char*) = nullptr) {
    const char* v = getenv_fn ? getenv_fn("VJ_DS41_SHARD_ATTN_24_16_24") : std::getenv("VJ_DS41_SHARD_ATTN_24_16_24");
    return v && *v && (!std::strcmp(v, "1") || !std::strcmp(v, "on") || !std::strcmp(v, "true") || !std::strcmp(v, "yes"));
}

// Contiguous head partition: default ceil/floor (64 -> 22/21/21, groups 3/4/3);
// when VJ_DS41_SHARD_ATTN_24_16_24=1 on 64 heads / TP=3, align strictly on 8-head o_group boundaries
// (24 / 16 / 24 -> groups 3 / 2 / 3), placing the 2-group slice on rank 1 (PCIe Gen3 x8) with zero foreign heads.
inline HeadSpan head_slice(uint32_t n_heads, uint32_t tp, uint32_t rank) {
    if (tp == 0 || rank >= tp || n_heads == 0) return {};
    if (n_heads == 64u && tp == 3u && group_align_24_16_24_on()) {
        static constexpr HeadSpan k241624[3] = {{0u, 24u}, {24u, 40u}, {40u, 64u}};
        return k241624[rank];
    }
    const uint32_t base = n_heads / tp, rem = n_heads % tp;
    const uint32_t begin = rank * base + (rank < rem ? rank : rem);
    return {begin, begin + base + (rank < rem ? 1u : 0u)};
}

inline std::vector<HeadSpan> head_slices(uint32_t n_heads, uint32_t tp) {
    std::vector<HeadSpan> out;
    out.reserve(tp);
    for (uint32_t r = 0; r < tp; ++r) out.push_back(head_slice(n_heads, tp, r));
    return out;
}

// True iff the tp head_slice ranges partition [0, n_heads) exactly: in order, no gap, no overlap.
inline bool partition_covers(uint32_t n_heads, uint32_t tp) {
    uint32_t at = 0;
    for (uint32_t r = 0; r < tp; ++r) {
        const HeadSpan s = head_slice(n_heads, tp, r);
        if (s.begin != at || s.end < s.begin || s.end > n_heads) return false;
        at = s.end;
    }
    return at == n_heads;
}

struct GroupSpan {
    uint32_t begin = 0, end = 0;
    uint32_t size() const { return end > begin ? end - begin : 0u; }
};

// The contiguous group span [g0, g1) touched by a contiguous head span. Requires heads % groups == 0.
inline GroupSpan groups_touched(uint32_t groups, uint32_t n_heads, HeadSpan heads) {
    if (!groups || !n_heads || n_heads % groups) return {};
    const uint32_t gph = n_heads / groups;
    if (heads.size() == 0) return {};
    const uint32_t g0 = heads.begin / gph;
    const uint32_t g1 = (heads.end + gph - 1u) / gph;
    return {g0, g1 > groups ? groups : g1};
}

// True iff `name` is the main-attention tensor with role suffix `role` (e.g. "attn_q_b.weight"): either the global
// "/<role>" or the per-layer "blk.<L>.<role>". False for an indexer sub-projection such as
// "blk.<L>.indexer.attn_q_b.weight", which shares the suffix but is replicated (its top-k must agree on every rank)
// and must never receive the head/group shard geometry of the main attention trunk.
inline bool is_main_attn_tensor(const std::string& name, const char* role) {
    if (!role) return false;
    const size_t rl = std::strlen(role);
    if (name.size() < rl || name.compare(name.size() - rl, rl, role) != 0) return false;
    if (name.size() == rl) return true;
    const char sep = name[name.size() - rl - 1];
    if (sep != '.' && sep != '/') return false;
    const size_t at = name.size() - rl;  // start of the role segment
    static const char kIdx[] = ".indexer.";
    const size_t il = sizeof(kIdx) - 1;
    if (at >= il && name.compare(at - il, il, kIdx) == 0) return false;
    return true;
}

// Geometry contract: 64 heads / 512 head_dim / 8 groups / 1024 o_lora on the DS41 CSA trunk, tp in 2..4.
inline bool eligible(uint32_t n_heads, uint32_t head_dim, uint32_t groups, uint32_t o_lora, uint32_t tp) {
    if (tp < 2 || tp > 4 || !n_heads || !head_dim || !groups || !o_lora) return false;
    if (n_heads % groups != 0 || n_heads < tp) return false;
    if ((head_dim % 32u) != 0u || (head_dim % 64u) != 0u) return false;
    if ((o_lora % 32u) != 0u) return false;
    if (!partition_covers(n_heads, tp)) return false;
    for (uint32_t r = 0; r < tp; ++r) {
        const GroupSpan gs = groups_touched(groups, n_heads, head_slice(n_heads, tp, r));
        if (gs.size() == 0) return false;
    }
    return true;
}

}  // namespace vegajet::shard_attn_tp3

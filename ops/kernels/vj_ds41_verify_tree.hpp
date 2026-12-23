// SPDX-License-Identifier: AGPL-3.0-only
// DS41 branching tree verify: W88 M<=6 or adaptive prose M<=12.
//
// One verify pass carries a token tree in M "physical" rows. Row 0 is the already-emitted anchor (always
// committed); every other row has exactly one parent with a smaller index. The whole topology is a single
// 64-bit word, `anc`: legacy byte masks or tagged triangular masks (see mask below). Because ancestors form
// one root->m chain with strictly increasing indices, everything else is derived from it:
//     depth(m)        = popcount(mask(m)) - 1           (logical RoPE / causal position = pos0 + depth)
//     at_depth(m, e)  = index of the e-th lowest set bit of mask(m)   (the ancestor at depth e, e <= depth)
//
// Memory contract ("root in place, branches in scratch"):
//   - Row 0 writes the live window ring / compressor pool ring / compressed caches exactly like linear verify.
//   - Rows with depth >= 1 write their window KV row, pool state and published compressed rows to per-layer
//     branch scratch indexed by PHYSICAL row; the live caches are never touched by a branch row, so a rejected
//     branch needs no undo and no rollback.
//   - Readers (attention window / compressed rows, pool completion, indexer score) resolve a logical position
//     q >= pos0 + 1 to the scratch row of the reader's ancestor at depth q - pos0, everything older to the live
//     cache. After acceptance, vj_ds41_verify_tree_commit copies the winning path into the live caches.
// The linear (VJ_DS41_VERIFY_TREE=0) objects do not include this header's kernels and are byte-identical.
#pragma once
#include "vj_ds41_verify_attn_abi.hpp"
#include "vj_ds41_verify_idx.hpp"
#include <stddef.h>
#include <stdint.h>

#if defined(__HIPCC__) && !defined(VJ_DS41_CSA_CPU_EMU)
#define VJ_TREE_HD __host__ __device__ __forceinline__
#else
#define VJ_TREE_HD inline
#endif

namespace vjds41tree {
inline constexpr uint32_t kLegacyRows = 6, kMaxRows = 12;
inline constexpr uint64_t kWide = 1ull << 63;
inline constexpr uint32_t kWidePath = 1u << 31;
inline constexpr uint32_t kWinBytes = 528;       // FP8 E4M3 [512] + E8M0 [16] window row
inline constexpr uint32_t kSlots = 128;          // window ring slots
inline constexpr const char* kObject = "vj_ds41_verify_tree_m.hsaco";
inline constexpr const char* kIdxObject = "vj_ds41_verify_tree_idx_m.hsaco";
inline constexpr const char* kMx4Object = "vj_ds41_verify_tree_mx4_m.hsaco";
inline constexpr const char* kSelectObject = "vj_ds41_verify_tree_select_m.hsaco";
// Version one symbol per object: never send triangular masks to stale byte-only kernels.
inline constexpr const char* kRopeRingSymbol = "vj_ds41_verify_rope_ring_tree_m12";
inline constexpr const char* kCsaSplitKvSymbol = "vj_ds41_verify_csa_splitkv_tree_m";
inline constexpr const char* kCsaSplitKvReduceSymbol = "vj_ds41_verify_csa_splitkv_reduce_tree_m";
inline constexpr const char* kCommitSymbol = "vj_ds41_verify_tree_commit_m12";
inline constexpr const char* kPoolSymbol = "vj_ds41_pool_tree_m";
inline constexpr const char* kFp4Symbol = "vj_ds41_fp4_row_fast_tree_m";
inline constexpr const char* kScoreSymbol = "vj_ds41_idx_score_tree_m";
inline constexpr const char* kMx4WriteSymbol = "vj_ds41_ikey_mx4_write_tree_m";
inline constexpr const char* kMx4ScoreSymbol = "vj_ds41_idx_score_mx4_tree_m";
inline constexpr const char* kSelectSymbol = "vj_ds41_idx_select_fast_tree_m12";

// Root and self are implicit. Row m>=2 needs bits for rows 1..m-1 only:
// 1+...+10 = 55 bits total, leaving the kernarg sizes and cache keys unchanged.
VJ_TREE_HD uint32_t offset(uint32_t m) { return (m - 1u) * (m - 2u) / 2u; }
VJ_TREE_HD uint32_t mask(uint64_t anc, uint32_t m) {
    if (!(anc & kWide)) return m < kLegacyRows ? uint32_t(anc >> (8u * m)) & 0xffu : 0u;
    if (m < 2u) return 1u | (1u << m);
    const uint32_t self = 1u << m;
    return self | 1u | ((uint32_t(anc >> offset(m)) << 1u) & (self - 1u));
}
VJ_TREE_HD uint32_t depth(uint64_t anc, uint32_t m) { return __builtin_popcount(mask(anc, m)) - 1u; }
VJ_TREE_HD uint32_t nth_row(uint32_t bits, uint32_t n) {
    for (uint32_t i = 0; i < n; ++i) bits &= bits - 1u;
    return bits ? uint32_t(__builtin_ctz(bits)) : 0u;
}
// Index of the e-th lowest set bit of the row's ancestor mask (the ancestor at depth e). No loop-carried
// memory; at most kMaxRows-1 scalar iterations, and the result is wave-uniform whenever m and e are.
VJ_TREE_HD uint32_t at_depth(uint64_t anc, uint32_t m, uint32_t e) {
    return nth_row(mask(anc, m), e);
}
// Window row seen at window index t by a row of depth d and ancestor mask `anc`/m (t in [lo, 128)).
// e = q - pos0 for the logical position q = pos0 + d - 127 + t; e <= d is on the reader's own path.
VJ_TREE_HD uint64_t window_va(uint64_t win, uint64_t tree_win, uint32_t pos0, uint64_t anc, uint32_t m,
                              uint32_t d, uint32_t t) {
    const uint32_t e = (t + 1u + d) & (kSlots - 1u);
    if (e <= d && e != 0u) return tree_win + uint64_t(at_depth(anc, m, e)) * kWinBytes;
    return win + uint64_t((pos0 + e) & (kSlots - 1u)) * kWinBytes;
}
// Compressed row k (ratio r): rows completed at depth >= 1 are branch-local.
VJ_TREE_HD uint64_t entry_va(uint64_t live, uint64_t live_stride, uint64_t tree, uint64_t tree_stride,
                             uint32_t pos0, uint32_t ratio, uint64_t anc, uint32_t m, uint32_t k) {
    if (ratio && uint64_t(k + 1u) * ratio > uint64_t(pos0) + 1u) {
        const uint32_t e = (k + 1u) * ratio - 1u - pos0;
        return tree + uint64_t(at_depth(anc, m, e)) * tree_stride;
    }
    return live + uint64_t(k) * live_stride;
}

// Kernargs. All live in the existing BatchDispatch kernarg budget (<= 256 B).
struct alignas(16) RopeRingTreeArgs {      // = RopeRingMArgs (240 B) + tree_win + anc
    vjds41verifyattn::RopeRingMArgs rope;  // ring.start_pos = pos0 (root); x_stride = per physical row
    uint64_t tree_win;                     // [M][528] branch window rows (row 0 unused: root writes the live ring)
    uint64_t anc;
};
struct alignas(16) CsaTreeArgs {           // = CsaSplitKvMArgs (unchanged layout) + tree fields
    vjds41verifyattn::CsaSplitKvMArgs split; // attn.csa.pos = pos0, attn.undo unused (0), wph in 2..4
    uint64_t anc;
    uint64_t tree_win;                     // [M][528]
    uint64_t tree_cmp;                     // [M][cmp_stride] branch compressed rows (row j = published by row j)
    uint64_t reserved;
};
struct alignas(16) CommitEntry {           // one live cache of one layer
    uint64_t live, tree;                   // live cache base, branch scratch base
    uint32_t kind;                         // 0 = ring (slot = pos % n), 1 = completed entry (slot = pos / n on completion)
    uint32_t n;                            // ring slots or compression ratio
    uint32_t row_bytes;                    // bytes copied per row (multiple of 4)
    uint32_t live_stride;                  // bytes between live slots
    uint32_t tree_stride;                  // bytes between scratch rows
    uint32_t reserved[3];
};
struct alignas(16) CommitArgs {
    uint64_t entries;                      // CommitEntry[n_entries] (device memory, built once per graph)
    uint64_t status;
    uint32_t n_entries, pos0;
    uint32_t path;                         // legacy 3-bit indices or kWidePath | accepted row bitset
    uint32_t accepted;                     // L = number of accepted draft rows (0 = anchor only)
};
static_assert(sizeof(RopeRingTreeArgs) == 256 && offsetof(RopeRingTreeArgs, tree_win) == 240, "RopeRingTreeArgs");
static_assert(sizeof(CsaTreeArgs) == 208 && offsetof(CsaTreeArgs, anc) == 176 && offsetof(CsaTreeArgs, tree_cmp) == 192,
              "CsaTreeArgs");
static_assert(sizeof(CommitEntry) == 48 && sizeof(CommitArgs) == 32, "CommitArgs");
inline constexpr uint32_t kRopeRingKernargBytes = 256;
inline constexpr uint32_t kCsaSplitKvKernargBytes = 208;
inline constexpr uint32_t kCsaSplitKvReduceKernargBytes = 208;
inline constexpr uint32_t kCommitKernargBytes = 32;
inline constexpr uint32_t kMx4WriteKernargBytes = 136;
inline constexpr uint32_t kMx4ScoreKernargBytes = 136;
inline constexpr uint32_t kPoolKernargBytes = 136, kFp4KernargBytes = 136, kScoreKernargBytes = 136,
                          kSelectKernargBytes = 136;

// Commit addressing shared by the kernel and the CPU reference.
VJ_TREE_HD bool commit_slot(const CommitEntry& c, uint32_t pos, uint64_t* dst_off) {
    if (c.kind == 0u) { *dst_off = uint64_t(pos % c.n) * c.live_stride; return true; }
    if ((pos + 1u) % c.n != 0u) return false;
    *dst_off = uint64_t(pos / c.n) * c.live_stride;
    return true;
}
VJ_TREE_HD uint32_t path_row(uint32_t path, uint32_t e) {
    if (path & kWidePath) return nth_row(path & ~kWidePath, e - 1u);
    return (path >> (3u * (e - 1u))) & 7u;
}
}  // namespace vjds41tree

namespace vjidx {
// Batched indexer/compressor tree twin args (Args layout from vj_ds41_verify_idx.hpp, then tree fields).
struct TreeIdxArgs {
    Args rows;              // pos0 = root position; per-row bases/strides by PHYSICAL row
    uint32_t pad;
    uint32_t tree_stride;   // bytes between branch rows in `tree`
    uint64_t anc;
    uint64_t tree;          // pool: [M][2*dim] f32 states; fp4: [M][row] published rows; score: [M] f32 or packed keys
    uint64_t gather;        // pool only: [M][ratio][2*dim] f32 completion staging (ratio <= kTreeGatherRatio)
};
inline constexpr uint32_t kTreeGatherRatio = 4;
static_assert(sizeof(TreeIdxArgs) == 136, "TreeIdxArgs");
}  // namespace vjidx

namespace vjds41tree {
// The packed tree pair is specialized to dim 128; the live row has no scratch padding.
inline constexpr uint32_t kMx4RowBytes = 68;
VJ_TREE_HD uint64_t mx4_key(const vjidx::TreeIdxArgs& p, uint32_t m, uint32_t t) {
    return entry_va(p.rows.base[1], kMx4RowBytes, p.tree, p.tree_stride, p.rows.pos0, p.rows.ratio, p.anc, m, t);
}
// Pool state slot s of the group completed by branch row m (depth >= 1): position q = (pos / r) * r + s.
VJ_TREE_HD uint64_t pool_src(const vjidx::TreeIdxArgs& p, uint32_t m, uint32_t s) {
    const uint32_t r = p.rows.param[1], pos0 = p.rows.pos0, pos = pos0 + depth(p.anc, m);
    const uint32_t q = (pos / r) * r + s;
    const uint64_t state = 8ull * p.rows.param[2];
    if (q > pos0) return p.tree + uint64_t(at_depth(p.anc, m, q - pos0)) * p.tree_stride;
    return p.rows.base[3] + uint64_t(s) * state;
}
}  // namespace vjds41tree
#undef VJ_TREE_HD

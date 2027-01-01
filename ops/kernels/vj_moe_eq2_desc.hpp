// SPDX-License-Identifier: AGPL-3.0-only
// Equation 2 (MoE expert-union + bit-aligned bandwidth) ABI contract.
//
// One deduced expert batch is executed as ONE union pass: the M * top_k routed (token, slot) pairs are
// deduplicated into U unique experts, each expert's rows are visited once, and every slot that selected it
// reuses that pass (worst case M=8, top_k=8 -> 64 slots -> 64 unique experts; typical U is far smaller).
// This is the only place the union shape, the cache-hint contract and the weight layout are defined:
//   * the CPU planner (core/eq2_union_planner.hpp) produces Eq2ExpertUnionPlan,
//   * the load-time repacker (core/eq2_quant_repack.hpp) produces Eq2WeightLayout'd planes,
//   * the gfx906 kernels (ops/kernels/vj_moe_eq2.hip) consume both, unchanged.
// Plain data and pure inline helpers only: this header is compiled by both the host (C++17, no HIP) and the
// device compiler, so it must not allocate, throw, or include a GPU runtime header.
#pragma once

#include <cstdint>
#include <type_traits>

// The pure helpers below are compiled into the gfx906 kernels as well as the host planner, so they must be callable
// from device code. Everything marked VJ_EQ2_HD is a leaf: no allocation, no I/O, no globals, same result on both.
#if defined(__HIP__) || defined(__HIPCC__) || defined(__CUDACC__)
#define VJ_EQ2_HD __host__ __device__
#else
#define VJ_EQ2_HD
#endif

namespace vegajet::eq2 {

// ---------------------------------------------------------------------------------------------------
// Hard bounds
// ---------------------------------------------------------------------------------------------------
inline constexpr uint32_t kMaxM = 8;                          // tokens per union batch
inline constexpr uint32_t kMaxTopK = 8;                       // experts per token
inline constexpr uint32_t kMaxSlots = kMaxM * kMaxTopK;       // 64 (token, slot) routing pairs
inline constexpr uint32_t kMaxUnion = kMaxSlots;              // dedup never yields more experts than slots
inline constexpr uint32_t kMaxExpertId = 512;                 // planner domain (E = 128 / 256 / 512)

// One lane-private partial per token in workgroup LDS. A token selected by a
// routed slot is a runtime index, so this offset must not index a private array.
inline constexpr uint32_t kDownPartialThreads = 256u;
// Each staged GU activation slice contains 16 local 32-column blocks. Global
// model block numbers address the input plane, never the chunk-local LDS.
VJ_EQ2_HD constexpr uint32_t gu_activation_offset(uint32_t token, uint32_t lane) {
    return token * 512u + (lane & 15u) * 32u;
}
VJ_EQ2_HD constexpr uint32_t down_partial_index(uint32_t token, uint32_t lane) {
    return token * kDownPartialThreads + lane;
}
VJ_EQ2_HD constexpr uint32_t down_partial_count() { return kMaxM * kDownPartialThreads; }
VJ_EQ2_HD inline float down_partial_fma(float old, float ca, float cb, int32_t da, int32_t db) {
    const float a = __builtin_fmaf(ca, static_cast<float>(da), old);
    return __builtin_fmaf(cb, static_cast<float>(db), a);
}

// ---------------------------------------------------------------------------------------------------
// TP=3 sharding of a 512-column expert FFN plane -> 160 / 192 / 160.
//
// A shard boundary MUST be a multiple of 32 columns, not 16. VJ_Q4_DOT8 and VJ_Q3_DOT8 both block weights in
// groups of 32 that share one FP16 scale, so a 16-aligned boundary such as the 176 / 160 / 176 split splits a
// scale group between two ranks. Two consequences, both measured on this ABI before the split was changed:
//   * a shard that re-derives its own scale grid gives the two halves of a split group different d values -- a
//     silent lossy requant (up to 2x on the affected half), which the project's rules forbid outright;
//   * keeping the scale global-aligned instead leaves the last code block of a 16-aligned shard as a half block
//     (88 B rows for 176 columns = 5.5 blocks of 16 B), so the 8-weight word packing no longer lines up with the
//     nibble convention the kernels decode.
// With 32-aligned shards every code block and every scale group is contained in exactly one rank, the concatenated
// shards reproduce the single-rank plane bit-exactly, and each row is exactly cols/2 B for VJ_Q4_DOT8. The
// bandwidth split stays proportional to the numbers measured for these three cards (192 is the middle rank, which
// carries the extra 32 columns); it is the alignment, not the intent, that changed.
// ---------------------------------------------------------------------------------------------------
inline constexpr uint32_t kQuantumCols = 32;
inline constexpr uint32_t kTp3ShardQuanta[3] = {5u, 6u, 5u};
inline constexpr uint32_t kTp3ShardCols[3] = {160u, 192u, 160u};
inline constexpr uint32_t kTp3TotalQuanta = 16u;              // 5 + 6 + 5
inline constexpr uint32_t kTp3TotalCols = 512u;               // 160 + 192 + 160

// First column of `rank`'s shard, and its width. Out-of-range ranks return (0, 0): a caller that cannot be
// served must see an empty shard, never a silently clamped one.
VJ_EQ2_HD inline uint32_t tp3_shard_cols(uint32_t rank) { return rank < 3u ? kTp3ShardCols[rank] : 0u; }
VJ_EQ2_HD inline uint32_t tp3_shard_begin(uint32_t rank) {
    if (rank == 0u) return 0u;
    if (rank == 1u) return kTp3ShardCols[0];
    if (rank == 2u) return kTp3ShardCols[0] + kTp3ShardCols[1];
    return 0u;
}
// Number of contiguous 32-column quanta owned by `rank` whose start lies inside the shard.
VJ_EQ2_HD inline uint32_t tp3_shard_quanta(uint32_t rank) { return rank < 3u ? kTp3ShardQuanta[rank] : 0u; }
// Whether a 32-column quantum belongs to `rank` (its first column decides; quanta never straddle).
VJ_EQ2_HD inline bool tp3_owns_quantum(uint32_t rank, uint32_t quantum) {
    return quantum < kTp3TotalQuanta && quantum >= tp3_shard_begin(rank) / kQuantumCols &&
           quantum < (tp3_shard_begin(rank) + tp3_shard_cols(rank)) / kQuantumCols;
}

// ---------------------------------------------------------------------------------------------------
// TCC anti-camping: WG `wg` starts its K walk at tile (wg * 16) % num_k_tiles and wraps. Sibling WGs that
// read the same rows then land on different 256 B TCC channels while each still reads every tile once, and
// no row is padded to an odd number of 256 B tiles (measured 6-9% slower on MI50).
// ---------------------------------------------------------------------------------------------------
VJ_EQ2_HD inline uint32_t k_start(uint32_t wg_id, uint32_t num_k_tiles) {
    return num_k_tiles ? (wg_id * kQuantumCols) % num_k_tiles : 0u;
}
VJ_EQ2_HD inline uint32_t k_tile_at(uint32_t wg_id, uint32_t iter, uint32_t num_k_tiles) {
    return num_k_tiles ? (k_start(wg_id, num_k_tiles) + iter) % num_k_tiles : 0u;
}

// ---------------------------------------------------------------------------------------------------
// LDS staging of the fused SiLU(gate) * up product: 32 floats per row + 4 B pad (+1 float) so the stride is
// 132 B and consecutive rows do not share an LDS bank on every access.
// ---------------------------------------------------------------------------------------------------
inline constexpr uint32_t kLdsProdFloats = 32u;
inline constexpr uint32_t kLdsPadBytes = 4u;
inline constexpr uint32_t kLdsRowStrideBytes = kLdsProdFloats * 4u + kLdsPadBytes;  // 132 B
inline constexpr uint32_t kLdsTileBytes = kLdsProdFloats * kLdsRowStrideBytes;      // per WG tile

// ---------------------------------------------------------------------------------------------------
// Cache hints. `use_l2_cache` is 1 for weights an expert row read more than once in the batch (hit_count >= 2)
// or any shared expert: those reads stay in L2 (glc = 0, slc = 0). A 1-hit routed expert is streamed
// nontemporally (glc = 1, slc = 1) so it cannot evict the multi-hit working set.
// eq2_mubuf_aux() is the aux operand of __builtin_amdgcn_raw_buffer_load_* (bit 0 = glc, bit 1 = slc), so the
// kernels take the same integer the planner decided on.
// ---------------------------------------------------------------------------------------------------
inline constexpr uint32_t kMubufAuxGlc = 1u;
inline constexpr uint32_t kMubufAuxSlc = 2u;
VJ_EQ2_HD inline uint32_t mubuf_aux(uint32_t use_l2_cache) {
    return use_l2_cache ? 0u : (kMubufAuxGlc | kMubufAuxSlc);
}
VJ_EQ2_HD inline uint32_t use_l2_cache_for(uint32_t hit_count, uint32_t is_shared) {
    return (hit_count >= 2u || is_shared) ? 1u : 0u;
}

// ---------------------------------------------------------------------------------------------------
// Expert-union plan
// ---------------------------------------------------------------------------------------------------
// Heaviest-first ordering key: a slot sorts before another if its expert is hit more often; ties break on
// the (token, slot) pair so the plan is a pure function of the routing ids.
struct alignas(8) SlotRef {
    uint32_t token_idx;   // 0 .. M-1
    uint32_t slot_idx;    // 0 .. top_k-1
};

struct alignas(16) ExpertEntry {
    uint32_t expert_id;    // global expert id in [0, n_experts_local)
    uint32_t hit_count;    // number of (token, slot) pairs that selected it, >= 1
    uint32_t slot_begin;   // first index into Eq2ExpertUnionPlan::slots
    uint32_t slot_count;   // == hit_count
    uint32_t is_shared;    // 1 for an expert flagged shared by the model's moe config
    uint32_t use_l2_cache; // see use_l2_cache_for()
    uint32_t shard;        // TP rank owning this expert (planner sets; kernels may ignore for TP=1)
    uint32_t reserved0;
};
static_assert(std::is_trivially_copyable<ExpertEntry>::value, "ExpertEntry POD");

// Weight-major CSR over experts: expert e's slots are slots[slot_begin .. slot_begin + slot_count).
// `slots` is ordered heaviest-first inside each expert (stable in (token, slot) order for equal weights).
struct alignas(16) Eq2ExpertUnionPlan {
    uint32_t M;              // 1 .. kMaxM
    uint32_t top_k;          // 1 .. kMaxTopK
    uint32_t n_experts_local; // planner domain for this rank (E / tp world for sharded experts)
    uint32_t n_union;        // U: entries of `experts`
    uint32_t n_slots;        // M * top_k: entries of `slots`
    uint32_t tp_rank;        // 0 .. tp_world-1 (0 for TP=1)
    uint32_t tp_world;       // 1 or 3
    uint32_t n_streamed;     // experts with use_l2_cache == 0 (1-hit routed)
    ExpertEntry experts[kMaxUnion];
    SlotRef slots[kMaxSlots];
};
static_assert(std::is_trivially_copyable<Eq2ExpertUnionPlan>::value, "Eq2ExpertUnionPlan POD");

// Invariants a consumer may rely on. Returns the first violated clause as a static string, or nullptr when the
// plan is well formed. Shared by the planner's tests, the CPU oracle and the runtime toggle so there is exactly
// one definition of "valid plan".
inline const char* plan_violation(const Eq2ExpertUnionPlan& p) {
    if (p.M == 0u || p.M > kMaxM) return "M out of range";
    if (p.top_k == 0u || p.top_k > kMaxTopK) return "top_k out of range";
    if (p.n_experts_local == 0u || p.n_experts_local > kMaxExpertId) return "n_experts_local out of range";
    if (p.tp_world != 1u && p.tp_world != 3u) return "tp_world must be 1 or 3";
    if (p.tp_rank >= p.tp_world) return "tp_rank out of range";
    if (p.n_slots != p.M * p.top_k) return "n_slots != M * top_k";
    if (p.n_union == 0u || p.n_union > p.n_slots) return "n_union out of range";
    uint32_t expect_begin = 0, streamed = 0;
    for (uint32_t e = 0; e < p.n_union; ++e) {
        const ExpertEntry& x = p.experts[e];
        if (x.expert_id >= p.n_experts_local) return "expert_id out of range";
        if (x.hit_count == 0u) return "hit_count == 0";
        if (x.slot_count != x.hit_count) return "slot_count != hit_count";
        if (x.slot_begin != expect_begin) return "expert slot ranges are not contiguous";
        if (x.is_shared > 1u) return "is_shared is not a flag";
        if (x.use_l2_cache != use_l2_cache_for(x.hit_count, x.is_shared)) return "cache hint disagrees with hit_count";
        if (x.use_l2_cache == 0u) ++streamed;
        expect_begin += x.slot_count;
        // Heaviest-first: 2+-hit experts, then 1-hit experts, then (inside a tier) a strict id order so the plan
        // is a pure function of the routing ids and never depends on iteration order.
        if (e && p.experts[e - 1u].hit_count < x.hit_count) return "experts are not sorted heaviest-first";
        if (e && p.experts[e - 1u].hit_count == x.hit_count && p.experts[e - 1u].expert_id > x.expert_id)
            return "equal-hit experts are not in ascending id order";
        if (e && p.experts[e - 1u].expert_id == x.expert_id) return "duplicate expert in union";
    }
    if (expect_begin != p.n_slots) return "expert slot ranges do not cover every slot";
    if (streamed != p.n_streamed) return "n_streamed disagrees with the cache hints";
    for (uint32_t s = 0; s < p.n_slots; ++s) {
        if (p.slots[s].token_idx >= p.M) return "slot token_idx out of range";
        if (p.slots[s].slot_idx >= p.top_k) return "slot slot_idx out of range";
    }
    // Every (token, slot) pair appears exactly once, so a union pass visits each routing pair once.
    for (uint32_t t = 0; t < p.M; ++t) {
        for (uint32_t k = 0; k < p.top_k; ++k) {
            uint32_t n = 0;
            for (uint32_t s = 0; s < p.n_slots; ++s) {
                if (p.slots[s].token_idx == t && p.slots[s].slot_idx == k) ++n;
            }
            if (n != 1u) return "a (token, slot) pair is missing or duplicated";
        }
    }
    return nullptr;
}

// ---------------------------------------------------------------------------------------------------
// Weight layout: bit-aligned split planes on clean 128-bit strides.
// ---------------------------------------------------------------------------------------------------
enum class WeightFormat : uint32_t {
    VJ_Q4_DOT8 = 0,  // 8 signed nibbles per uint32 (low nibble = weight 4j+b, high = 16+4j+b) + FP16 d per 32
    VJ_Q3_DOT8 = 1,  // zero-LUT 3-bit: two interleaved 2-bit low words + 1 MSB bitplane
};

// The Q3 planes are merged in registers with no LUT and no LDS:
//   code_nibbles = V_AND_OR_B32(msb_plane, 0x44444444, low_bits)  ==  (msb & 0x44444444) | low_bits
// where low_bits already holds bits 0..1 of every nibble and msb_plane holds bit 2 in the 0x4 lane.
inline constexpr uint32_t kQ3MsbMergeMask = 0x44444444u;
inline constexpr uint32_t kQ3LowLaneMask = 0x33333333u;

struct alignas(16) Eq2WeightLayout {
    uint32_t format;           // WeightFormat
    uint32_t rows;             // output rows of this plane (expert width for gate/up, model width for down)
    uint32_t cols;             // logical columns in this plane (== shard width for a column shard)
    uint32_t code_row_bytes;   // bytes of code data per row: cols/2 for Q4, ceil(cols/32)*12 for Q3
    uint32_t code_row_stride;  // physical stride, 16-byte aligned, never odd-256 B padded
    uint32_t scale_row_bytes;  // FP16 scales for the global 32-weight groups the plane touches
    uint32_t scale_row_stride; // physical stride, 16-byte aligned
    uint32_t num_k_tiles;      // code_row_bytes / 256 (+1) TCC tiles touched by the k_start stagger
    uint32_t tp_rank, tp_world;
    uint32_t col_offset;       // global first column of this shard (TP), else 0
    uint32_t scale_first_group;// global 32-weight group index of the plane's first scale entry
};
static_assert(std::is_trivially_copyable<Eq2WeightLayout>::value, "Eq2WeightLayout POD");

VJ_EQ2_HD inline uint32_t align16(uint32_t x) { return (x + 15u) & ~15u; }

// Code bytes of one row. The two formats have different natural granularities, and the TP=3 shard widths
// (176 / 160 / 176) are multiples of 16 but not of 32, so the granularity decides the real cost:
//   VJ_Q4_DOT8: one uint32 holds 8 signed nibbles, the v_dot8_i32_i4 group width, so a row is exactly cols/2 B
//               with NO padding at all (176 -> 88 B). The FP16 scale of a 32-weight group that a shard boundary
//               splits is stored on both ranks and both halves use the same d, which is bit-exact.
//   VJ_Q3_DOT8: bit-aligned 3 bpw, packed as 32-weight blocks of 12 B (8 B of low 2-bit planes + 4 B MSB), so a
//               32-aligned shard needs cols/32 blocks exactly (160 -> 60 B, 192 -> 72 B, 512 -> 192 B).
inline constexpr uint32_t kQ4GroupWeights = 8u;   // one uint32 of 8 signed nibbles
inline constexpr uint32_t kQ3BlockWeights = 32u;  // two 2-bit planes (8 B) + MSB plane (4 B)
inline constexpr uint32_t kQ3BlockBytes = 12u;

VJ_EQ2_HD inline uint32_t code_row_bytes(WeightFormat f, uint32_t cols) {
    if (f == WeightFormat::VJ_Q4_DOT8) return (cols / kQ4GroupWeights) * 4u;
    return ((cols + kQ3BlockWeights - 1u) / kQ3BlockWeights) * kQ3BlockBytes;
}
// FP16 scales are GLOBAL-group aligned, never re-derived per shard. The TP=3 shard widths 176 / 160 / 176 are
// quantum-16, not 32, boundaries, so a shard can start or end inside a scale group (176 = 5.5 groups). A shard that
// re-derived its own scale grid would give the two halves of one group different d values -- that is a silent
// lossy requant (measured up to 2x on the split half), not a sharding detail. Instead each plane stores the scales
// of the global groups it touches, and column c of the plane uses group ((col_offset + c) / 32). A split group
// therefore keeps ONE d on both ranks and the concatenated shards reproduce the single-rank plane bit-exactly.
VJ_EQ2_HD inline uint32_t scale_first_group(uint32_t col_offset) { return col_offset / 32u; }
VJ_EQ2_HD inline uint32_t scale_last_group(uint32_t cols, uint32_t col_offset) {
    return (col_offset + cols - 1u) / 32u;
}
VJ_EQ2_HD inline uint32_t scale_groups(uint32_t cols, uint32_t col_offset) {
    return scale_last_group(cols, col_offset) - scale_first_group(col_offset) + 1u;
}
VJ_EQ2_HD inline uint32_t scale_row_bytes(uint32_t cols, uint32_t col_offset) { return scale_groups(cols, col_offset) * 2u; }
// Local scale index of local column c: 0 for the plane's first global group.
VJ_EQ2_HD inline uint32_t scale_index(uint32_t cols, uint32_t col_offset, uint32_t c) {
    (void)cols;
    return ((col_offset + c) / 32u) - scale_first_group(col_offset);
}

// Fills `out` for a plane of (rows, cols) in `format`. Clean 128-bit strides: no odd-256 B padding, no swizzle.
VJ_EQ2_HD inline Eq2WeightLayout make_layout(WeightFormat f, uint32_t rows, uint32_t cols, uint32_t tp_rank = 0u,
                                   uint32_t tp_world = 1u, uint32_t col_offset = 0u) {
    Eq2WeightLayout l{};
    l.format = static_cast<uint32_t>(f);
    l.rows = rows;
    l.cols = cols;
    l.code_row_bytes = code_row_bytes(f, cols);
    l.code_row_stride = align16(l.code_row_bytes);
    l.scale_row_bytes = scale_row_bytes(cols, col_offset);
    l.scale_row_stride = align16(l.scale_row_bytes);
    l.scale_first_group = scale_first_group(col_offset);
    l.num_k_tiles = (l.code_row_stride + 255u) / 256u;
    l.tp_rank = tp_rank;
    l.tp_world = tp_world;
    l.col_offset = col_offset;
    return l;
}

// A layout is acceptable only if its strides are 16-byte aligned and its TCC tile count is not an odd 256 B pad.
VJ_EQ2_HD inline bool layout_ok(const Eq2WeightLayout& l) {
    if (l.format > static_cast<uint32_t>(WeightFormat::VJ_Q3_DOT8)) return false;
    if (l.rows == 0u || l.cols == 0u || l.code_row_bytes == 0u) return false;
    // Quantum-16 shard widths; VJ_Q4_DOT8 additionally needs whole 8-weight groups (it has no block padding).
    if (l.cols % kQuantumCols != 0u) return false;
    if (l.format == static_cast<uint32_t>(WeightFormat::VJ_Q4_DOT8) && l.cols % kQ4GroupWeights != 0u) return false;
    if (l.code_row_bytes != code_row_bytes(static_cast<WeightFormat>(l.format), l.cols)) return false;
    if (l.scale_row_bytes != scale_row_bytes(l.cols, l.col_offset)) return false;
    if (l.scale_first_group != scale_first_group(l.col_offset)) return false;
    if (l.code_row_stride % 16u != 0u || l.scale_row_stride % 16u != 0u) return false;
    if (l.code_row_stride < l.code_row_bytes || l.scale_row_stride < l.scale_row_bytes) return false;
    if (l.tp_world != 1u && l.tp_world != 3u) return false;
    if (l.tp_rank >= l.tp_world) return false;
    if (l.tp_world == 3u &&
        (l.cols != tp3_shard_cols(l.tp_rank) || l.col_offset != tp3_shard_begin(l.tp_rank))) {
        return false;
    }
    // Every shard boundary is a whole 32-weight scale group, so the plane's own grid is the global grid.
    if ((l.col_offset % kQuantumCols) != 0u) return false;
    if (l.num_k_tiles != (l.code_row_stride + 255u) / 256u) return false;
    return true;
}

} // namespace vegajet::eq2

#undef VJ_EQ2_HD

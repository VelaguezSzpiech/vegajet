// SPDX-License-Identifier: AGPL-3.0-only
// Hybrid TP3-Attention / EP3-MoE planner, VRAM ledger, and BAR0 All-to-All ABI
// for DS4.1 GIGA FITQ on 3x MI50 (gfx906).
//
// Opt-in ONLY via VJ_DS41_MOE_EP3=1 (default OFF).
#pragma once

#include <cstdint>

#if defined(__HIPCC__) || defined(__HIP__)
#define VJ_EP3_HD __host__ __device__ __forceinline__
#else
#define VJ_EP3_HD inline
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <vector>
#endif

namespace vegajet::ds41::ep3 {
// Reserve once, before the rank upload loop. A shared raw view must inherit
// the owner's actual transport, never probe for an unrelated replacement.
template<class Backend, class State>
bool admit_window(Backend& be, uint32_t rank, State& s, const State* owner,
                  uint64_t full, uint64_t compact, uint64_t flags) {
    if (owner) return owner->rx_uc && owner->rx && owner->flag && owner->rx_bytes;
    for (uint64_t bytes : {full, compact}) {
        uint64_t rx = 0, flag = 0;
        if (!be.peer_buffers(rank, bytes, flags, &rx, &flag)) continue;
        if (!rx || !flag) return false;
        s.rx = rx;
        s.flag = flag;
        s.rx_bytes = bytes;
        s.rx_uc = true;
        return true;
    }
    return false;
}

// ---------------------------------------------------------------------------
// Architecture & protocol constants
// ---------------------------------------------------------------------------
inline constexpr uint32_t kRanks = 3u;
inline constexpr uint32_t kMaxM = 12u;
inline constexpr uint32_t kTopK = 6u;
inline constexpr uint32_t kMaxExpertsGiga = 224u;
inline constexpr uint32_t kMaxExpertsHard = 384u;
inline constexpr uint32_t kDim = 5120u;
inline constexpr uint32_t kInterTp3 = 768u;
inline constexpr uint32_t kInterFull = 2304u;  // 3 * 768 unsharded DS4.1 expert

inline constexpr uint64_t kSignBytes = 2ull*(kDim+kInterFull)/8;
static_assert(kSignBytes == 1856);
inline constexpr bool valid_slice(uint64_t first, uint64_t count, uint64_t size) {
    return size <= kMaxExpertsHard && count && first <= size && count <= size-first;
}
inline constexpr bool bank_shape(bool down, uint64_t rows, uint64_t cols) {
    return down ? rows==kDim && cols==kInterFull : rows==kInterFull && cols==kDim;
}

// Fixed maximum pitches keep every plane disjoint even for scalar replay.
// Headers start at +8 so their Q8 payloads are 16-byte aligned.
struct Scratch {
    static constexpr uint64_t slots = 6*kMaxM;
    static constexpr uint64_t result = 0, dy = slots*kDim*4, gate = 2*dy;
    static constexpr uint64_t up = gate+slots*kInterFull*4, act = up+slots*kInterFull*4;
    static constexpr uint64_t input = act+slots*kInterFull*4+8;
    static constexpr uint64_t frames = input+kMaxM*(kDim+16);
    static constexpr uint64_t shared = frames-8+slots*(kInterFull+16);
    static constexpr uint64_t bytes = shared+kMaxM*(kDim+160*8+2*kInterTp3*4);
};

// Spatial BAR0 tile geometry (matches vj_ds41_verify_ar_post_v5):
// 40 tiles x 128 FP32 columns = 5120 columns.
// 40 <= 64 guarantees zero flag-slot aliasing under (tile & 63).
inline constexpr uint32_t kTiles = 40u;
inline constexpr uint32_t kTileCols = kDim / kTiles;  // 128 FP32 = 64 packed u32 FP16 pairs
inline constexpr uint32_t kFlagTiles = 64u;
inline constexpr uint32_t kPeerFlagU32Stride = 1024u;  // 64 x 64 B isolated UC lines per peer
inline constexpr uint32_t kPeerFlagBytes = kRanks * kPeerFlagU32Stride * 4u;  // 12,288 B per card
inline constexpr uint32_t kThreadsPerTile = 256u;
inline constexpr uint64_t kTimeoutTicks = 200000000ull;  // s_memrealtime 100 MHz => 2.0 s
inline constexpr uint32_t kEpochResetLimit = (1u << 29);

// Hard VRAM arena ceiling per MI50 card: 30.2 GiB (aligned down to 2 MiB in KFD runtime).
inline constexpr uint64_t kArenaCeilingBytes = 302ull * (1ull << 30) / 10;          // floor(30.2 * 2^30)
inline constexpr uint64_t kArenaCeilingAlignedBytes = 32426164224ull;   // align_down(kArenaCeilingBytes, 2 MiB)

// Flags in Ep3AllToAllArgs::flags
inline constexpr uint32_t kFlagNone = 0u;
inline constexpr uint32_t kFlagSelectiveDispatch = 1u << 0;  // push only when dest_mask[m] requests peer
inline constexpr uint32_t kFlagSkipBadCheck = 1u << 1;       // reserved; cannot bypass wire validation
inline constexpr uint32_t kFlagFp16Wire = 1u << 2;           // mandatory on MI50 BAR0 (2x FP16/u32)

// Status bits (sticky abort protocol matches vegajet::bar0)
inline constexpr uint32_t kStatusBadInput = 1u << 0;
inline constexpr uint32_t kStatusAbort = 1u << 1;   // sticky timeout / peer abort / NaN-Inf poison
inline constexpr uint32_t kStatusEpochErr = 1u << 2;

static_assert(kTiles * kTileCols == kDim, "40 tiles must tile d_model=5120 evenly");
static_assert(kTiles <= kFlagTiles, "EP3 tile count must fit 64-slot BAR0 flag ring without aliasing");
static_assert((kTileCols & 1u) == 0u, "tile_cols must be even for FP16-pair packing");
static_assert(kInterFull == kRanks * kInterTp3, "unsharded DS4.1 expert is 3 * 768");

// ---------------------------------------------------------------------------
// Opt-in toggle (default OFF)
// ---------------------------------------------------------------------------
#if !defined(__HIP_DEVICE_COMPILE__)
inline bool enabled() {
    const char* v = std::getenv("VJ_DS41_MOE_EP3");
    return v && std::strcmp(v, "1") == 0;
}
#endif

// ---------------------------------------------------------------------------
// Wrap-safe epoch & bounds helpers (host + device)
// ---------------------------------------------------------------------------
// IEEE unsigned magnitudes reject NaN/Inf even with finite-math optimizations.
VJ_EP3_HD bool fits_f16(float x) {
    return (__builtin_bit_cast(uint32_t, x) & 0x7fffffffu) <= __builtin_bit_cast(uint32_t, 65504.0f);
}

VJ_EP3_HD constexpr bool epoch_reached(uint32_t flag, uint32_t epoch) {
    return static_cast<int32_t>(flag - epoch) >= 0;
}

VJ_EP3_HD constexpr bool tiles_alias_free(uint32_t tiles) {
    return tiles != 0u && tiles <= kFlagTiles;
}

VJ_EP3_HD constexpr uint64_t fitq_t3_bytes(uint64_t rows, uint64_t cols) {
    return (rows && cols && rows <= 0xffffffffull && cols <= 0xffffffffull &&
            (rows % 16u) == 0u && (cols % 128u) == 0u)
               ? (rows / 16u) * (cols / 16u) * 96u + 2ull * rows
               : 0ull;
}

VJ_EP3_HD constexpr uint64_t bar0_bank_bytes(uint32_t m_max, uint32_t dim = kDim) {
    // One double-buffered FP16-wire RX arena: [2 parity banks][kRanks senders][m_max][dim] * 2 B
    return 2ull * kRanks * m_max * dim * 2ull;
}

VJ_EP3_HD constexpr bool rx_fits(uint32_t m, uint32_t dim, uint64_t capacity_bytes) {
    return bar0_bank_bytes(m, dim) <= capacity_bytes;
}

// ---------------------------------------------------------------------------
// BAR0 All-to-All kernel ABI (flat 16-byte aligned, <= 160 B kernarg)
// ---------------------------------------------------------------------------
// Wire layout for both dispatch and combine RX buffers:
//   base + (((epoch & 1) * kRanks + sender) * m_stride + m) * (kDim * 2) + tile * 256 + pair * 4
// where m_stride == args.m_max (fixed stride per bank avoids variable bank sizing).
//
// Flag slot layout (UC coherent host/BAR0 memory, 64 B isolated cacheline per tile):
//   peer_flag[dst] + (sender * kPeerFlagU32Stride + (tile & 63) * 16) * 4
//
// Dispatch dest_mask[m]: bit `c` (0..2) is 1 iff token `m` routes >= 1 expert owned by rank `c`.
struct alignas(16) Ep3AllToAllArgs {
    uint64_t in_ptr;                  // FP32 [M][kDim]: local tokens (dispatch) or local expert partial (combine)
    uint64_t out_ptr;                 // FP32 [kRanks][M][kDim] (dispatch) or [M][kDim] (combine)
    uint64_t peer_rx[kRanks];         // peer c's RX arena [2][kRanks][m_max][kDim] FP16
    uint64_t peer_flag[kRanks];       // peer c's UC flag array [kRanks][kPeerFlagU32Stride] u32
    uint64_t local_rx;                // this rank's RX arena (alias of peer_rx[me])
    uint64_t local_flag;              // this rank's UC flag array (alias of peer_flag[me])
    uint64_t dest_mask_ptr;           // const uint32_t [M]: bitmask of target ranks (dispatch only; 0 => all)
    uint64_t status_ptr;              // uint32_t* sticky status/abort word (0 disallowed for waits)
    uint32_t me;                      // 0..2
    uint32_t m;                       // 1..12 active tokens
    uint32_t m_max;                   // RX slot stride (>= m, <= kMaxM)
    uint32_t epoch;                   // non-zero monotonic epoch (< kEpochResetLimit before reset)
    uint32_t flags;                   // kFlag*
    uint32_t reserved[3];             // zero-initialized padding
};
static_assert(sizeof(Ep3AllToAllArgs) == 128, "Ep3AllToAllArgs must be exactly 128 bytes");
static_assert((sizeof(Ep3AllToAllArgs) % 16) == 0, "Ep3AllToAllArgs must be 16-byte aligned");

// Per-token routing summary produced before dispatch_post.
struct Ep3RouteToken {
    uint32_t dest_mask;               // bit r set iff rank r owns >= 1 active slot for this token
    uint32_t slot_owner[kTopK];       // owner rank 0..2 (or 0xffffffff for inactive slot)
    uint32_t slot_local_id[kTopK];    // local expert index on owner rank
};

// ---------------------------------------------------------------------------
// Host-side Expert Ownership Map & Exact VRAM Accounting
// ---------------------------------------------------------------------------
#if !defined(__HIP_DEVICE_COMPILE__)

enum class Ep3Placement : uint32_t {
    Naive = 0,    // rank r gets floor(E/3) + (r < E%3)
    Rotated = 1,  // same balanced count, shifted by running prefix sum(E_k % 3) % 3
};

struct Ep3LayerMap {
    uint32_t layer = 0;
    uint32_t total_experts = 0;
    uint32_t start[kRanks]{};
    uint32_t count[kRanks]{};

    bool valid() const {
        if (!total_experts || total_experts > kMaxExpertsHard) return false;
        uint32_t sum = 0;
        for (uint32_t r = 0; r < kRanks; ++r) {
            if (start[r] != sum || count[r] > total_experts-sum) return false;
            sum += count[r];
        }
        return sum == total_experts;
    }

    // O(1) ownership lookup (global expert id -> owner rank 0..2, or kRanks if out of range)
    uint32_t owner_rank(uint32_t global_e) const {
        if (global_e >= total_experts) return kRanks;
        for (uint32_t r = 0; r < kRanks; ++r) {
            if (global_e >= start[r] && global_e-start[r] < count[r]) return r;
        }
        return kRanks;
    }

    uint32_t local_index(uint32_t global_e) const {
        const uint32_t r = owner_rank(global_e);
        return (r < kRanks) ? (global_e - start[r]) : UINT32_MAX;
    }

    uint32_t global_index(uint32_t rank, uint32_t local_e) const {
        if (rank >= kRanks || local_e >= count[rank]) return UINT32_MAX;
        return start[rank] + local_e;
    }

    // Build contiguous balanced partition across ranks 0, 1, 2 with starting rank phase.
    static Ep3LayerMap build(uint32_t layer, uint32_t e, uint32_t phase = 0u) {
        Ep3LayerMap m{};
        m.layer = layer;
        m.total_experts = e;
        const uint32_t q = e / kRanks;
        const uint32_t rem = e % kRanks;
        for (uint32_t i = 0; i < kRanks; ++i) {
            const uint32_t r = (phase + i) % kRanks;
            m.count[r] = q + (i < rem ? 1u : 0u);
        }
        uint32_t cursor = 0;
        for (uint32_t r = 0; r < kRanks; ++r) {
            m.start[r] = cursor;
            cursor += m.count[r];
        }
        return m;
    }
};

// Host planner entry point: build one layer's contiguous balanced ownership map with the
// running rotated phase (prefix sum of previous layers' E % kRanks).
inline Ep3LayerMap plan_layer(uint32_t layer, uint32_t total_experts, uint32_t phase = 0u) {
    return Ep3LayerMap::build(layer, total_experts, phase);
}

inline Ep3LayerMap plan_layer(uint32_t layer, const std::vector<uint32_t>& widths,
                               Ep3Placement placement = Ep3Placement::Rotated) {
    uint32_t prefix = 0u;
    for (uint32_t l = 0; l < layer && l < static_cast<uint32_t>(widths.size()); ++l)
        if (placement == Ep3Placement::Rotated) prefix = (prefix + (widths[l] % kRanks)) % kRanks;
    const uint32_t e = layer < static_cast<uint32_t>(widths.size()) ? widths[layer] : 0u;
    return Ep3LayerMap::build(layer, e, prefix);
}

inline Ep3LayerMap plan_layer(const std::vector<uint32_t>& widths, uint32_t layer,
                               Ep3Placement placement = Ep3Placement::Rotated) {
    return plan_layer(layer, widths, placement);
}

struct Ep3ScheduleMap {
    std::vector<Ep3LayerMap> layers;
    std::array<uint32_t, kRanks> total_experts{};
    Ep3Placement placement = Ep3Placement::Rotated;

    uint32_t expert_skew() const {
        uint32_t mn = total_experts[0], mx = total_experts[0];
        for (uint32_t r = 1; r < kRanks; ++r) {
            if (total_experts[r] < mn) mn = total_experts[r];
            if (total_experts[r] > mx) mx = total_experts[r];
        }
        return mx - mn;
    }

    static Ep3ScheduleMap build(const std::vector<uint32_t>& widths,
                                Ep3Placement placement = Ep3Placement::Rotated) {
        Ep3ScheduleMap sm{};
        sm.placement = placement;
        sm.layers.reserve(widths.size());
        uint32_t prefix = 0;
        for (uint32_t l = 0; l < static_cast<uint32_t>(widths.size()); ++l) {
            const uint32_t phase = (placement == Ep3Placement::Rotated) ? prefix : 0u;
            Ep3LayerMap lm = Ep3LayerMap::build(l, widths[l], phase);
            for (uint32_t r = 0; r < kRanks; ++r) sm.total_experts[r] += lm.count[r];
            prefix = (prefix + (widths[l] % kRanks)) % kRanks;
            sm.layers.push_back(lm);
        }
        return sm;
    }
};

struct Ep3VramLedger {
    uint32_t inter_dim = kInterFull;
    uint32_t dim = kDim;
    uint64_t tp3_expert_bytes_per_rank = 0;
    uint64_t tp3_sign_tail_per_rank = 0;
    uint64_t tp3_total_moe_per_rank = 0;

    std::array<uint32_t, kRanks> ep3_experts{};
    std::array<uint64_t, kRanks> ep3_expert_bytes{};
    uint64_t ep3_sign_tail_per_rank = 0;
    uint64_t ep3_bar0_dispatch_rx = 0;
    uint64_t ep3_bar0_combine_rx = 0;
    uint64_t ep3_bar0_flags = 0;
    uint64_t ep3_bar0_total = 0;
    std::array<uint64_t, kRanks> ep3_total_moe{};
    uint64_t non_expert_reserve_bytes = 0;
    std::array<uint64_t, kRanks> ep3_grand_total{};
    bool fits_arena_ceiling = false;
    bool fits_arena_aligned = false;
    int64_t max_rank_delta_vs_tp3 = 0;  // negative => EP3 saves VRAM vs TP3

    static Ep3VramLedger compute(const Ep3ScheduleMap& sm,
                                 uint32_t inter_dim = kInterFull,
                                 uint32_t dim = kDim,
                                 uint32_t m_max = kMaxM,
                                 uint64_t non_expert_reserve_bytes = 0) {
        Ep3VramLedger lg{};
        lg.inter_dim = inter_dim;
        lg.dim = dim;
        lg.non_expert_reserve_bytes = non_expert_reserve_bytes;
        const uint64_t n_layers = sm.layers.size();
        uint64_t sum_e = 0;
        for (const auto& lm : sm.layers) sum_e += lm.total_experts;

        // TP3 baseline: every rank holds all E_l experts sliced to inter/3.
        const uint64_t tp3_inter = (inter_dim == kInterFull) ? kInterTp3 : inter_dim;
        const uint64_t tp3_per_e = 2ull * fitq_t3_bytes(tp3_inter, dim) + fitq_t3_bytes(dim, tp3_inter);
        lg.tp3_expert_bytes_per_rank = sum_e * tp3_per_e;
        lg.tp3_sign_tail_per_rank = n_layers * (2ull * (dim + tp3_inter) / 8ull);
        lg.tp3_total_moe_per_rank = lg.tp3_expert_bytes_per_rank + lg.tp3_sign_tail_per_rank;

        // EP3: each rank holds its assigned subset at full unsharded inter_dim.
        const uint64_t ep3_per_e = 2ull * fitq_t3_bytes(inter_dim, dim) + fitq_t3_bytes(dim, inter_dim);
        lg.ep3_sign_tail_per_rank = n_layers * (2ull * (dim + inter_dim) / 8ull);
        lg.ep3_bar0_dispatch_rx = bar0_bank_bytes(m_max, dim);
        lg.ep3_bar0_combine_rx = bar0_bank_bytes(m_max, dim);
        // Dispatch + combine UC flag rings (2 * 12 KiB = 24 KiB per card).
        lg.ep3_bar0_flags = 2ull * kPeerFlagBytes;
        lg.ep3_bar0_total = lg.ep3_bar0_dispatch_rx + lg.ep3_bar0_combine_rx + lg.ep3_bar0_flags;

        uint64_t max_moe = 0;
        uint64_t max_grand = 0;
        for (uint32_t r = 0; r < kRanks; ++r) {
            lg.ep3_experts[r] = sm.total_experts[r];
            lg.ep3_expert_bytes[r] = uint64_t(sm.total_experts[r]) * ep3_per_e;
            lg.ep3_total_moe[r] = lg.ep3_expert_bytes[r] + lg.ep3_sign_tail_per_rank + lg.ep3_bar0_total;
            lg.ep3_grand_total[r] = lg.ep3_total_moe[r] + non_expert_reserve_bytes;
            if (lg.ep3_total_moe[r] > max_moe) max_moe = lg.ep3_total_moe[r];
            if (lg.ep3_grand_total[r] > max_grand) max_grand = lg.ep3_grand_total[r];
        }
        lg.fits_arena_ceiling = (max_grand <= kArenaCeilingBytes);
        lg.fits_arena_aligned = (max_grand <= kArenaCeilingAlignedBytes);
        lg.max_rank_delta_vs_tp3 = static_cast<int64_t>(max_moe) - static_cast<int64_t>(lg.tp3_total_moe_per_rank);
        return lg;
    }
};

// Host validation for an Ep3AllToAllArgs descriptor before AQL submission.
inline bool validate_args(const Ep3AllToAllArgs& a, uint64_t rx_capacity_bytes = 0) {
    if (a.me >= kRanks || !a.m || a.m > kMaxM || a.m_max < a.m || a.m_max > kMaxM) return false;
    if (!a.epoch || a.epoch >= kEpochResetLimit) return false;
    if (!a.in_ptr || !a.out_ptr || !a.local_rx || !a.local_flag || !a.status_ptr) return false;
    if ((a.in_ptr & 15u) || (a.out_ptr & 15u) || (a.local_rx & 15u) || (a.local_flag & 63u)) return false;
    for (uint32_t c = 0; c < kRanks; ++c) {
        if (!a.peer_rx[c] || !a.peer_flag[c]) return false;
        if ((a.peer_rx[c] & 15u) || (a.peer_flag[c] & 63u)) return false;
    }
    if (!tiles_alias_free(kTiles)) return false;
    if (rx_capacity_bytes && !rx_fits(a.m_max, kDim, rx_capacity_bytes)) return false;
    return true;
}

#endif  // !__HIP_DEVICE_COMPILE__

}  // namespace vegajet::ds41::ep3

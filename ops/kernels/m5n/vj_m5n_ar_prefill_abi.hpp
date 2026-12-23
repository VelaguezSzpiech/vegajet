// SPDX-License-Identifier: AGPL-3.0-only
// Host/device ABI for vectorized FP16 BAR0 prefill all-reduce (<=32 tiles, uint4 bursts, 4 banks):
//   - Split-phase push + fused recv_writemix_q8 / recv_latnorm_q8 (hides MoE u_mix & u_lat ARs behind compute)
//   - Single-launch 50/0/50 asymmetric RS+AG (cuts x8 PCIe bottleneck traffic by 4x vs FP32 all-to-all)
#pragma once
#include <cstdint>

#include "ops/kernels/m5n/vj_m5n_gemm_q8_abi.hpp"

namespace vegajet::m5n {

inline constexpr uint32_t kPArRanks = 3u;
inline constexpr uint32_t kPArBanks = 4u;
inline constexpr uint32_t kPArMaxTiles = 32u;  // strictly <= 40 BAR0 tile law
// Capacity per (bank, sender) in FP16 elements: 60 * 3840 = 230,400 elems (460,800 B, multiple of 256 B).
inline constexpr uint32_t kPArCapElems = 230400u;
// Capacity in uint4 (8 FP16 = 16 B): 230,400 / 8 = 28,800 uint4s.
inline constexpr uint32_t kPArCapU4 = kPArCapElems / 8u;

struct ArPrefillKA {
    float* x;                     // local FP32 partial [count] (read on push, written on rsag)
    void* inbox[kPArRanks];       // uncached VRAM: [4 banks][3 senders][kPArCapU4] * 16 B (8 FP16 each)
    uint32_t* flags[kPArRanks];   // uncached VRAM: [4 banks][3 senders][32 tiles][16 u32]
    uint32_t* status;             // pinned host word: sticky abort flag
    uint32_t me;                  // this rank 0..2
    uint32_t slow_rank;           // x8 rank 0..2 for 50/0/50 RS+AG (owner0/owner1 are the other 2)
    uint32_t count;               // elements (multiple of 8, <= kPArCapElems)
    uint32_t seq;                 // monotonic sequence id (RS+AG uses seq for P1, seq+1 for P2)
    uint32_t ntiles;              // tiles launched (<= kPArMaxTiles, even for RS+AG)
    uint32_t pad;
};

// Fused recv of u_mix (pushed with seq) + write_mix (streams S update + up to 2 normed reads with optional FP32 & Q8 out).
// Grid: M (one 1024-thread WG per token; token t maps to AR tile t & 31).
struct ArRecvWriteMixKA {
    ArPrefillKA ar;
    WriteMixQ8KA wm;
    uint32_t M;
    uint32_t pad;
};

// Fused recv of u_lat (pushed with seq) + RMSNorm * gamma + Q8 quant of this rank's 256-col slice [col_off..col_off+256)
// written directly into [M][out_stride] at column offset dst_col (hs) so shdown_latup reads one contiguous Q8 matrix!
// Grid: M (one 256-thread WG per token; token t maps to AR tile t & 31).
struct ArRecvLatNormQ8KA {
    ArPrefillKA ar;
    const float* gamma;     // [768] routed_norm
    float* out_f;           // optional full [M][768] fp32 output (non-null only when dumping or needed)
    int8_t* out_q;          // [M][out_stride] int8 buffer (writes at col dst_col .. dst_col+255)
    float* out_s;           // [M][out_stride/32] f32 scales (writes at block dst_col/32 .. +7)
    uint32_t M;
    uint32_t src_col;       // rank * 256 (0, 256, or 512)
    uint32_t dst_col;       // hs (1376, 1376, or 1344)
    uint32_t out_stride;    // hs + 256 (1632, 1632, or 1600)
    float eps;
    uint32_t pad;
};

// Fused 50/0/50 asymmetric FP16 RS+AG (token-aligned, <=32 tiles) + wide-residual write + 1..2 normed reads + Q8 quant.
// Grid: min(M, 32), block: 1024. Deletes 44 standalone write_mix_q8 launches + HBM round-trips!
struct ArRsagWriteMixKA {
    ArPrefillKA ar;
    WriteMixQ8KA wm;
    uint32_t M;
    uint32_t pad;
};

}  // namespace vegajet::m5n

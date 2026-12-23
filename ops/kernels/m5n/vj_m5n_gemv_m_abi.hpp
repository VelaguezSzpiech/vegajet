// SPDX-License-Identifier: AGPL-3.0-only
// Kernel arguments of the fast verify launches (M = 2..4 rows, --fast-m). Every result has the bits of the one-token path.
#pragma once
#include <stdint.h>

#include "ops/kernels/m5n/m5n_abi.hpp"
#include "ops/kernels/m5n/vj_m5n_glue_abi.hpp"
#include "ops/kernels/vj_m5n_gdp_abi.hpp"

namespace vegajet::m5n {

inline constexpr uint32_t kFastMaxM = 4, kFastSetMaxSegs = 5;

// One Q8 matrix product y[t] = W x[t]. Flags:
//   kSegCrelu2: the output passes through relu(16 tanh(v / 16))^2
//   kSegQ8Out:  the output is also stored in Q8 form (y_xq, y_xd); needs 32 rows per workgroup (rg = 8) and cols >= 1024
//   kSegHNorm:  xq is fp32 [m][512]; RMSNorm per head of 64 with weights o_norm, then quantized here (cols = 512)
inline constexpr uint32_t kSegCrelu2 = 1, kSegQ8Out = 2, kSegHNorm = 4;
struct FastSeg {
    const int8_t* wq;     // [rows][cols]
    const uint16_t* wd;   // [rows][cols/32] fp16 scales
    const int8_t* xq;     // [m][cols] int8; xd == nullptr: each row is followed by its cols/32 fp32 scales
    const float* xd;      // [m][cols/32]
    float* y;             // [m][y_stride]
    int8_t* y_xq;         // [m][y_q_cols]
    float* y_xd;          // [m][y_q_cols/32]
    const float* o_norm;  // [512]
    uint32_t rows, cols, y_stride, y_q_cols;
    uint32_t wg_end;      // end of this segment's workgroups in a set
    uint32_t flags;
};
// Rows of W per row group: 4 (one per wave), for 512 columns 8 (two per wave).
inline constexpr uint32_t fast_wgs(uint32_t rows, uint32_t cols, uint32_t rg) {
    const uint32_t per = (cols == 512u ? 8u : 4u) * rg;
    return (rows + per - 1u) / per;
}

// gate_wgs groups of GDP gate logits (one per head, into gdp.rec), router_wgs of the bf16 router (4 rows each), then the
// products. Block 256.
struct GemvSetFastKA {
    FastSeg seg[kFastSetMaxSegs];
    GdpKA gdp;
    FmvKA router;
    uint32_t nseg, gate_wgs, router_wgs, rg, m;
};

// ar_mix for m rows with the Q8 form of every read. Grid m, block 1024.
struct MixFastKA {
    AllreduceKA ar;
    WriteMixKA mix;
};
// Block 1024: groups 0..m-1 exchange the mixer update of row t and apply it, the others are the experts' down products
// on grid (items, 3, down.nchunk).
struct DownMixFastKA {
    AllreduceKA ar;
    WriteMixKA mix;
    ::m5n::DownArgs down;
    uint32_t items, m;
};
// Block 256: groups 0..m-1 sum, exchange and norm the latent of row t (its 256 columns also in Q8 form behind the shared
// hidden values), the others are the shared up product.
struct UpLatFastKA {
    FastSeg up;
    AllreduceKA ar;
    ::m5n::ReduceArgs red;
    ::m5n::NormArgs norm;
    uint32_t lat_first, m, rg;  // norm.out and up.y_xq rows are up.y_stride = up.y_q_cols apart; the latent starts at column up.rows
};
// Block 256: o_wgs of the mixer output product, prep_wgs of idx_prep, then the experts' up products on (items, rest / items).
struct Stage2FastKA {
    FastSeg o;
    ::m5n::UpArgs up;
    ::m5n::IdxPrepArgs prep;
    uint32_t o_wgs, items, prep_wgs, m, rg;
};
// attn_merge that also stores its output in Q8 form.
struct AttnMergeQ8KA {
    ::m5n::AttnMergeArgs a;
    int8_t* xq;  // [M][nh * 256]
    float* xd;
};

}  // namespace vegajet::m5n

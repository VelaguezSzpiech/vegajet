// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include <stdint.h>

#include "ops/gemv_q8_fused.hpp"
#include "ops/kernels/m5n/m5n_abi.hpp"
#include "ops/kernels/m5n/vj_m5n_glue_abi.hpp"
#include "ops/kernels/vj_m5n_gdp_abi.hpp"

// One launch per stage of a one-token block: kernels whose work is independent share a grid (block 256).
namespace vegajet::m5n {
// gdp_wgs groups of gdp_step4, ln_wgs of layernorm, then one wave each: router (moe), 12 quant (moe), 4 kv_append and
// 2 nh attn_q (attn).
struct Stage1KA {
    GdpKA gdp;
    ::m5n::LayerNormArgs ln;
    ::m5n::RouterArgs router;
    ::m5n::QuantArgs quant;
    ::m5n::KvAppendArgs kv;
    ::m5n::AttnQArgs q;
    ::m5n::PlanArgs plan;  // 2..4 rows only
    uint32_t gdp_wgs, ln_wgs, moe_waves, attn_waves;
};
// o_wgs groups of the mixer output GEMV (per-head norm applied), prep_wgs (0 or 1) of the attention index preparation, then experts up on grid (items, rest / items).
struct Stage2KA {
    ops::GemvQ8FusedKA o;
    uint64_t o_norm;
    ::m5n::UpArgs up;
    ::m5n::IdxPrepArgs prep;
    uint32_t o_wgs, items, prep_wgs;
};
// block 1024: group 0 sums this rank's update ar.x[0, 3072) over the ranks and applies write_mix with it (mix.u is
// ignored); group 1 (grid 2, MoE) sums the ten experts' latent partials, exchanges them as ar.x[3072, 3840) and applies
// the routed-expert norm (norm.latent is ignored). Both sums are also stored to ar.x.
// vj_m5n_ar_mix_m (2..4 rows): groups 0..m-1 as group 0 for row t, groups m..2m-1 as group 1; the latents lie behind the m updates.
struct ArMixKA {
    AllreduceKA ar;
    WriteMixKA mix;
    ::m5n::ReduceArgs red;
    ::m5n::NormArgs norm;
    uint32_t lat_first;  // norm.out receives elements [lat_first, lat_first + 256) of the normed latent
    uint32_t m, lat_stride;  // vj_m5n_ar_mix_m: rows; norm.out row stride
};
// block 1024: group 0 is group 0 of ArMixKA, the others the experts' down products on grid (items, 3, down.nchunk).
struct DownMixKA {
    AllreduceKA ar;
    WriteMixKA mix;
    ::m5n::DownArgs down;
    uint32_t items;
};
// block 256: group 0 sums the experts' partials, exchanges them as ar.x[3072, 3840) (same number as the mixer's exchange
// before it) and applies the routed-expert norm; the others are the shared up product with its activation.
struct UpLatKA {
    ops::GemvQ8FusedKA up;
    AllreduceKA ar;
    ::m5n::ReduceArgs red;
    ::m5n::NormArgs norm;
    uint32_t lat_first;  // norm.out receives elements [lat_first, lat_first + 256) of the normed latent
    uint32_t m, lat_stride;  // vj_m5n_ar_mix_m: rows; norm.out row stride
};
// block 256: attn.nchunk groups of attn_chunk, then the experts' down products on grid (items, 12, down.nchunk).
struct AttnDownKA {
    ::m5n::AttnChunkArgs attn;
    ::m5n::DownArgs down;
    uint32_t items;
};
}  // namespace vegajet::m5n

// SPDX-License-Identifier: AGPL-3.0-only
// Token-bucketed grouped-MoE prefill ABI for the Q3_DOT8 (routed) + W4_DOT8 (shared) MoE codec.
//
// Row-interleaved weight image of one expert row (K elements):
//   Q3_DOT8:  codes = K*3/8 bytes (32 weights = 12 B, bit-plane packed unsigned 0..7), then meta =
//             (K/64)*4 B (one {fp16 scale, fp16 zero} per 64 weights)    -> K=768: 288+48=336 B
//                                                                              K=5120: 1920+320=2240 B
//   W4_DOT8:  codes = K/2 bytes (natural nibble order, signed int4), then meta = (K/32)*2 B
//             (fp16 scale per 32 weights, no zero point)                  -> K=768: 384+48=432 B
//                                                                              K=5120: 2560+320=2880 B
// Activation Q8 planes (canonical signed int8 codes + f32 scale + i32 code sum per 32 block):
//   xq_stripe is the byte permutation a Q3 block dot consumes: for a 32-element block, word j byte k is
//   element (j&3) + 4k + (j>=4 ? 16 : 0). xq_nibble is the plain canonical order the W4 expansion
//   consumes (word j byte k = element 4j + k).
//
// Kernels in ops/kernels/vj_prefill_moe_q3_grouped.hip:
//   vj_prefill_moe_q3_prep      f32 x -> xq_stripe / xq_nibble / xs / xsum
//   vj_prefill_moe_q3_gu{4,8}   bucketed gate+up + clamped SwiGLU + Q8 quant -> eaq/eas (scale+sum pair)
//   vj_prefill_moe_q3_dn{4,8}   bucketed routed (Q3) down -> ed[sel][drows]
//   vj_prefill_moe_q3_dns{4,8}  bucketed shared (W4) down -> ed[sel][drows]
//   vj_prefill_moe_q3_combine   out[m][d] = sum_j wts[m][j] * ed[slot_of[m][j]][d], j ascending
// Every launch takes exactly 24 B of explicit kernargs (hidden_block_count_x at +24).
#pragma once
#include <cstddef>
#include <cstdint>

namespace vjq3 {

constexpr uint32_t kThreads = 256u;
constexpr uint32_t kTile4 = 4u, kTile8 = 8u, kTile16 = 16u;
constexpr uint32_t kMaxT = 8u;
constexpr uint32_t kKernargBytes = 24u;
// Fast-prefill chunk cap: a single chunk may hold up to 512 prompt tokens (the kernels' 32-bit MUBUF
// offsets bound it; the host picks the largest M that fits the 30.5 GiB arena and the AllReduce RX buffer).
// Was 128: 32x the routed-expert weight reuse at M=256/512 (~2.5k/4.9k tok/s HBM floor vs ~1.4k at M=128).
constexpr uint32_t kMaxM = 512u;
// Worst-case CSR selection count M * top_k (top_k <= 8) = 4096.
constexpr uint32_t kMaxSel = kMaxM * 8u;

static constexpr uint32_t q3_row_bytes(uint32_t K) { return (K * 3u) / 8u + K / 16u; }  // (K*3/8) + (K/64)*4
static constexpr uint32_t w4_row_bytes(uint32_t K) { return K / 2u + K / 16u; }  // K/2 + (K/32)*2

struct alignas(8) Args {
    uint64_t desc;
    uint32_t M;
    uint32_t reserved;
    uint64_t status;
};
static_assert(sizeof(Args) == 24 && offsetof(Args, status) == 16, "MoE prefill 24 B kernarg ABI");

// CSR work list: routed expert buckets ascend by expert id (selections token-major inside a bucket);
// one trailing shared bucket holds every slot (top_k - 1) selection of every token. tile_meta is
// {bucket, first_selection, count, flags} with flags bit 0 = shared (W4) codec.
struct Csr {
    uint32_t nb = 0, total = 0, ntiles = 0;
    uint32_t tile = kTile8;
    // device arrays (host builds these vectors, uploads them once)
    uint32_t expert_ids[1024];
    uint32_t token_off[1025];
    uint32_t token_idx[kMaxSel];
    float token_wts[kMaxSel];
    uint32_t slot_of[kMaxSel];
    uint32_t tile_meta[4 * kMaxSel];
};

// Host CSR builder. `ids` is [M][top_k] int32 (last slot = shared expert, ignored value), `wts` [M][top_k] f32.
inline bool build_csr(const int32_t* ids, const float* wts, uint32_t M, uint32_t top_k, uint32_t experts,
                      uint32_t tile, Csr& out) {
    if (!ids || !wts || M == 0u || M > kMaxM || top_k < 2u || top_k > 8u || experts == 0u || experts > 1023u ||
        (tile != kTile4 && tile != kTile16 && tile != kTile8))
        return false;
    const uint32_t routed_k = top_k - 1u;
    const uint32_t total = M * top_k;
    uint32_t count[1024] = {};
    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t j = 0; j < routed_k; ++j) {
            const int32_t e = ids[m * top_k + j];
            if (e < 0 || static_cast<uint32_t>(e) >= experts) return false;
            count[e]++;
        }
    }
    uint32_t nb = 0;
    for (uint32_t e = 0; e < experts; ++e)
        if (count[e]) out.expert_ids[nb++] = e;
    // trailing shared bucket (always present: every token has the shared expert)
    out.expert_ids[nb] = experts;
    const uint32_t shared_bucket = nb;
    const uint32_t nb_all = nb + 1u;
    // prefix offsets over routed buckets + shared bucket (M selections)
    uint32_t cur = 0;
    uint32_t b = 0;
    for (uint32_t e = 0; e < experts; ++e) {
        if (!count[e]) continue;
        out.token_off[b++] = cur;
        cur += count[e];
    }
    out.token_off[shared_bucket] = cur;
    cur += M;
    out.token_off[nb_all] = cur;
    if (cur != total) return false;
    // scatter: routed selections ascending expert, token-major inside each bucket
    uint32_t cursor[1024] = {};
    for (uint32_t i = 0; i < nb_all; ++i) cursor[i] = out.token_off[i];
    // map expert -> bucket index
    int32_t expert_bucket[1024];
    for (uint32_t e = 0; e < 1024; ++e) expert_bucket[e] = -1;
    for (uint32_t i = 0; i < nb; ++i) expert_bucket[out.expert_ids[i]] = static_cast<int32_t>(i);
    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t j = 0; j < routed_k; ++j) {
            const uint32_t e = static_cast<uint32_t>(ids[m * top_k + j]);
            const uint32_t bi = static_cast<uint32_t>(expert_bucket[e]);
            const uint32_t pos = cursor[bi]++;
            out.token_idx[pos] = m;
            out.token_wts[pos] = wts[m * top_k + j];
            out.slot_of[m * top_k + j] = pos;
        }
        // shared expert: slot top_k - 1
        const uint32_t pos = cursor[shared_bucket]++;
        out.token_idx[pos] = m;
        out.token_wts[pos] = wts[m * top_k + routed_k];
        out.slot_of[m * top_k + routed_k] = pos;
    }
    // tiles
    uint32_t nt = 0;
    for (uint32_t i = 0; i < nb_all; ++i) {
        const uint32_t beg = out.token_off[i];
        const uint32_t cnt = out.token_off[i + 1u] - beg;
        const uint32_t flags = (i == shared_bucket) ? 1u : 0u;
        uint32_t s0 = beg;
        uint32_t rem = cnt;
        while (rem) {
            const uint32_t t = rem > tile ? tile : rem;
            out.tile_meta[nt * 4u + 0u] = i;
            out.tile_meta[nt * 4u + 1u] = s0;
            out.tile_meta[nt * 4u + 2u] = t;
            out.tile_meta[nt * 4u + 3u] = flags;
            ++nt;
            s0 += t;
            rem -= t;
        }
    }
    out.nb = nb_all;
    out.total = total;
    out.ntiles = nt;
    out.tile = tile;
    return true;
}

inline uint32_t pick_tile(uint32_t total, uint32_t nb_all, uint32_t max_tile = kTile8) {
    if (nb_all == 0u) return kTile4;
    const uint32_t fill = total / nb_all;
    if (max_tile >= kTile8 && fill >= kTile4) return kTile8;
    return kTile4;
}

// Descriptor (256 B, 16 B aligned). All plane offsets fit the 32-bit MUBUF range; the host checks it.
struct alignas(16) GroupedQ3Desc {
    uint64_t gu_w1, gu_w3;     // routed Q3 gate/up images (expert 0 slab)
    uint64_t sh_w1, sh_w3;     // shared W4 gate/up images
    uint64_t dn_w2;            // routed Q3 down image
    uint64_t sh_w2;            // shared W4 down image
    uint64_t xq_stripe, xq_nibble, xs, xsum;
    uint64_t idx, wts;
    uint64_t eaq, eas;          // eaq: i8 [sel][inter]; eas: {f32 scale, i32 sum} pair per 32 block (8 B)
    uint64_t ed, out;
    uint64_t expert_ids, token_off, token_idx, token_wts, slot_of, tile_meta;
    uint64_t x;                // f32 [M][dim] raw activation input for the prep kernel
    // Relative byte offsets from `eaq` of the `eas` and `ed` planes. The three planes live in one
    // contiguous slab so the kernels build ONE MUBUF resource for them (SGPR budget): low 32 = off_eas,
    // high 32 = off_ed. Host must place eas at eaq + off_eas and ed at eaq + off_ed.
    uint64_t rel_offsets;
    uint32_t gu_row_stride, gu_expert_stride, sh_gu_stride;
    uint32_t dn_row_stride, dn_expert_stride, sh_dn_stride;
    uint32_t dim, inter, drows, top_k, experts, nb, ntiles, tile;
    uint32_t aflags;
    float swiglu_limit;
};
static_assert(sizeof(GroupedQ3Desc) == 256 && offsetof(GroupedQ3Desc, expert_ids) == 16 * 8, "GroupedQ3Desc ABI");
static_assert(offsetof(GroupedQ3Desc, x) == 22 * 8 && offsetof(GroupedQ3Desc, dim) == 216 &&
                  offsetof(GroupedQ3Desc, swiglu_limit) == 252, "GroupedQ3Desc shape offset");

constexpr uint64_t make_rel_offsets(uint32_t off_eas, uint32_t off_ed) {
    return static_cast<uint64_t>(off_eas) | (static_cast<uint64_t>(off_ed) << 32);
}
inline bool shape_ok(const GroupedQ3Desc& d, uint32_t M) {
    if (M == 0u || M > kMaxM) return false;
    if (d.dim == 0u || (d.dim % 256u) != 0u || d.dim > 16384u) return false;    // 8 lanes * 32-blocks
    if (d.inter == 0u || (d.inter % 128u) != 0u || d.inter > 16384u) return false;  // 4 lanes * 32-blocks
    if (d.drows == 0u || (d.drows % 64u) != 0u || d.drows > 16384u) return false;
    if (d.top_k < 2u || d.top_k > 8u || d.experts == 0u || d.experts > 1023u) return false;
    if (d.tile != kTile4 && d.tile != kTile8) return false;
    if (d.ntiles == 0u || d.ntiles > kMaxSel) return false;
    if (d.gu_row_stride < q3_row_bytes(d.dim) || d.dn_row_stride < q3_row_bytes(d.inter)) return false;
    if (d.sh_gu_stride < w4_row_bytes(d.dim) || d.sh_dn_stride < w4_row_bytes(d.inter)) return false;
    if (d.gu_expert_stride < d.inter * d.gu_row_stride) return false;
    if (d.dn_expert_stride < d.drows * d.dn_row_stride) return false;
    if (!(d.swiglu_limit > 0.0f)) return false;
    if (!d.gu_w1 || !d.gu_w3 || !d.sh_w1 || !d.sh_w3 || !d.dn_w2 || !d.sh_w2) return false;
    if (!d.xq_stripe || !d.xq_nibble || !d.xs || !d.xsum || !d.idx || !d.wts) return false;
    if (!d.eaq || !d.eas || !d.ed || !d.out) return false;
    if (d.eas != d.eaq + (d.rel_offsets & 0xFFFFFFFFull)) return false;
    if (d.ed != d.eaq + (d.rel_offsets >> 32)) return false;
    if (!d.expert_ids || !d.token_off || !d.token_idx || !d.token_wts || !d.slot_of || !d.tile_meta) return false;
    return true;
}

}  // namespace vjq3

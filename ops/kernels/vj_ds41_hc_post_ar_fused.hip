// SPDX-License-Identifier: AGPL-3.0-only
// vj_ds41_hc_post_ar_fused -- the mHC hc_post expand step fused with the TP=3 BAR0 dual-BAR AllReduce.
//
// Replaces, for one hc site (attn or ffn):
//     ArTile phase of the producing launch  { f = sum over ranks of partial }   (TP = 3)
//   + launch { vj_ds41_hc_post }            { y = post * f + comb * res }       (rows re-read from HBM)
// with one kernel that reduces the partial in place and applies hc_post to the same rows while the
// reduced value is still in registers, so the reduced sublayer output is never written to HBM and never
// read back.
//
// Reference (inference/model.py Block.hc_post):
//     y[k][d] = post[k] * f[d] + sum_j comb[j][k] * res[j][d]
// with `res` the 4-stream residual *before* the sublayer, `f` the (all-reduced) sublayer output, and the
// result written back over `res` in place (or to `dst` when non-zero). Every thread reads its 4 residual
// lanes for a row before writing any of them (the aliasing contract vj_ds41_hc.hip documents).
//
// BAR0 PROTOCOL (ops/kernels/vj_bar0_direct_push.hiph, mandatory for this kernel):
//   * payload slot = writer rank `me` (never the destination card index `c`), packed FP16 pairs in the
//     `(epoch & 1)` double bank: word = (epoch&1)*nranks*(n*dim/2) + me*(n*dim/2) + (m*dim + row)/2
//     on every card's `peer_rx[c]`. Two consecutive epochs therefore never share a bank.
//   * publish ordering: every wave drains its own stores (`s_waitcnt vmcnt(0); s_waitcnt lgkmcnt(0)`),
//     then a workgroup `__syncthreads()`; only thread 0 of the last-arriving workgroup runs
//     `leader_publish()` = `s_waitcnt vmcnt(0); __threadfence_system();` then posts flag
//     `[me][tile] = epoch` to every card at `peer_flag[c] + me*kPeerFlagU32Stride + (tile&63)*16`.
//   * wait/acquire: `leader_wait()` polls every sender's flag with the wrap-safe
//     `epoch_reached(flag, epoch)` (`(int32_t)(flag - epoch) >= 0`), bounds the spin with the header's
//     clock timeout + sticky abort, then runs `__threadfence_system()` (= `buffer_wbinvl1_vol` on
//     gfx906) before any receive word is read.
//   * reduce: card order is fixed 0, 1, 2 (`((f0 + f1) + f2)`); receive words are read through `glc slc`
//     loads, never from a stale L1 line, and the FP16 pairs are widened to fp32 before accumulation.
//   * the receive buffer must hold two epochs: `2 * nranks * n * dim` fp16 elements (4 * nranks * n * dim
//     bytes), and each flag array must be `nranks * kPeerFlagU32Stride` u32 words (the 64-slot stride is
//     part of kPeerFlagU32Stride = 1024).
//
// grid = tiles * splits (tiles = ceil(dim / tile_rows), 20 x 1 = 20 workgroups for dim = 5120),
// block = 256. `VjDs41HcPostArArgs` is passed by value; no local copy of the descriptor (0 B scratch).
// `splits == 1` is the recommended configuration: the workgroup that pushed a tile is the one that
// fences and publishes it. `wire` selects only the input image of `partial` (0 = fp32, 1 = fp16);
// the BAR0 wire itself is always the header's banked FP16-pair format.
#include <hip/hip_runtime.h>
#include <stdint.h>

#include "vj_ds41_fused_math.hpp"
#include "ops/kernels/vj_bar0_direct_push.hiph"

#define VJ_HC_POST_MAX_RANKS 3u
#define VJ_HC_POST_MAX_TILES 40u

namespace {

enum : uint32_t {
    kWireF32 = 0u,      // partial input is fp32 (the BAR0 wire is still the header's FP16 pairs)
    kWireF16 = 1u       // partial input is an fp16 image
};
enum : uint32_t { kStatusTimeout = 2u, kStatusBadArgs = 1u };

}  // namespace

struct VjDs41HcPostArArgs {
    uint64_t partial;                  // [n][dim] this rank's sublayer output: fp32 (wire=1: fp16 image)
    uint64_t rx;                       // [2 banks][nranks][n][dim] FP16-pair receive buffer (u32 words)
    uint64_t peer_rx[VJ_HC_POST_MAX_RANKS];
    uint64_t flag;                     // [nranks][kPeerFlagU32Stride] u32, slot writer*stride + (tile&63)*16
    uint64_t peer_flag[VJ_HC_POST_MAX_RANKS];
    uint64_t counters;                 // tiles u32, splits > 1 arrivals only
    uint64_t post;                     // [n][4] fp32
    uint64_t comb;                     // [n][16] fp32
    uint64_t res;                      // [n][4][dim] fp32, read and written in place
    uint64_t dst;                      // optional out-of-place destination (0 = write over `res`)
    uint64_t out;                      // optional [n][dim] fp32 reduced sublayer output
    uint64_t status;                   // optional u32 error word (atomicOr)
    uint32_t n, dim, tile_rows, splits, me, nranks, wire, flags, epoch;
};
// 16 pointers (10 scalar + 2 x 3 peer) then 9 x u32, padded to an 8 B boundary.
static_assert(sizeof(VjDs41HcPostArArgs) == 16u * 8u + 9u * 4u + 4u, "kernarg image = 168 B");

extern "C" __global__ __launch_bounds__(vjf::kThreads) void vj_ds41_hc_post_ar_fused(const VjDs41HcPostArArgs a) {
    const uint32_t tid = threadIdx.x, wg = blockIdx.x;
    VJG<uint32_t> status = vjg<uint32_t>(a.status);
    // Uniform guards: every workgroup decides identically, so no workgroup can wait on one that returned.
    bool bad = (a.n == 0u || a.dim == 0u || a.tile_rows == 0u || a.splits == 0u ||
                a.nranks < 1u || a.nranks > VJ_HC_POST_MAX_RANKS || a.me >= a.nranks ||
                a.epoch == 0u || a.partial == 0u || a.rx == 0u || a.flag == 0u ||
                (a.dim & 1u) != 0u || (a.tile_rows & 1u) != 0u || a.wire > kWireF16 ||
                (a.splits > 1u && a.counters == 0u));
    for (uint32_t c = 0u; !bad && c < a.nranks; ++c)
        if (a.peer_rx[c] == 0u || a.peer_flag[c] == 0u) bad = true;
    if (bad) {
        if (tid == 0u && a.status) atomicOr(status, kStatusBadArgs);
        return;
    }
    const uint32_t tiles = (a.dim + a.tile_rows - 1u) / a.tile_rows;
    if (tiles > VJ_HC_POST_MAX_TILES || uint32_t(gridDim.x) < tiles * a.splits) {
        if (tid == 0u && a.status) atomicOr(status, kStatusBadArgs);
        return;
    }
    const uint32_t tile = wg / a.splits, slice = wg - tile * a.splits;
    if (tile >= tiles) return;

    const uint32_t dim = a.dim, nv = a.n, nranks = a.nranks, me = a.me, epoch = a.epoch;
    const uint32_t r0 = tile * a.tile_rows;
    uint32_t rows = dim - r0;
    if (rows > a.tile_rows) rows = a.tile_rows;
    if (rows == 0u) return;
    const uint32_t tile_pairs = rows >> 1;              // even rows; one thread per FP16 wire pair
    const bool partial_f16 = (a.wire == kWireF16);
    const uint32_t pair_tid = slice * vjf::kThreads + tid;
    const uint32_t pair_step = a.splits * vjf::kThreads;

    // Descriptor consumed by ops/kernels/vj_bar0_direct_push.hiph. `rows`/`tile_rows` are the spatial dim
    // tile (so ar_tiles(d) == tiles <= 40 and `tile` is the spatial flag slot); `reserved[1]` carries the
    // flattened per-card row stride n*dim so multi-token calls keep token m in rows [m*dim, (m+1)*dim).
    // Kept in LDS (not a local) so the 128 B descriptor never becomes a private-segment/scratch spill.
    __shared__ vegajet::vmar::ArTileDesc s_ard;
    if (tid == 0u) {
        s_ard.partial = a.partial;
        s_ard.out = 0u;
        s_ard.peer_rx[0] = a.peer_rx[0];
        s_ard.peer_flag[0] = a.peer_flag[0];
        s_ard.peer_rx[1] = a.peer_rx[nranks > 1u ? 1u : 0u];
        s_ard.peer_flag[1] = a.peer_flag[nranks > 1u ? 1u : 0u];
        s_ard.peer_rx[2] = a.peer_rx[nranks > 2u ? 2u : 0u];
        s_ard.peer_flag[2] = a.peer_flag[nranks > 2u ? 2u : 0u];
        s_ard.rx = a.rx;
        s_ard.flag = a.flag;
        s_ard.me = me;
        s_ard.n = nranks;
        s_ard.rows = dim;
        s_ard.tile_rows = a.tile_rows;
        s_ard.epoch = epoch;
        s_ard.reserved[0] = vegajet::vmar::kArFlagFp16Wire;
        s_ard.reserved[1] = nv * dim;
        s_ard.reserved[2] = 0u;
        s_ard.reserved[3] = 0u;
    }
    __syncthreads();
    const vegajet::vmar::ArTileDesc& ard = s_ard;

    using U2 = uint32_t __attribute__((ext_vector_type(2)));
    const bool partial_v2 = (a.partial & 7ull) == 0ull;
    const bool partial_u32 = (a.partial & 3ull) == 0ull;

    // --- 1. push this workgroup's share of the tile for every token (slot = me, bank = epoch & 1) ----------
    // One thread per adjacent row pair: lane k writes word k of the 32-lane warp (4 B stride), so every
    // warp store to BAR0 is a fully coalesced 128 B line instead of the old 8-row-per-thread strided scatter.
    for (uint32_t m = 0u; m < nv; ++m) {
        const uint64_t elem_base = static_cast<uint64_t>(m) * dim + r0;
        for (uint32_t lp = pair_tid; lp < tile_pairs; lp += pair_step) {
            const uint64_t elem = elem_base + (static_cast<uint64_t>(lp) << 1);
            float v0, v1;
            if (partial_f16 && partial_u32) {
                // Packed FP16 pair: one 4 B glc/slc word (adjacent lanes read adjacent words).
                const uint32_t w = vjf::ld_u32<true>(vjgc<uint32_t>(a.partial) + (elem >> 1));
                v0 = vjf::h2f(static_cast<uint16_t>(w & 0xffffu));
                v1 = vjf::h2f(static_cast<uint16_t>(w >> 16));
            } else if (partial_f16) {
                const VJGC<uint16_t> src = vjgc<uint16_t>(a.partial);
                v0 = vjf::h2f(src[elem]);
                v1 = vjf::h2f(src[elem + 1u]);
            } else if (partial_v2) {
                // FP32 image: one coalesced 8 B non-temporal load per lane.
                const U2 u = __builtin_nontemporal_load(vjgc<U2>(a.partial + 4ull * elem));
                v0 = vjf::as_f32(u[0]);
                v1 = vjf::as_f32(u[1]);
            } else {
                const VJGC<float> src = vjgc<float>(a.partial);
                v0 = vjf::ld_f32<true>(src + elem);
                v1 = vjf::ld_f32<true>(src + elem + 1u);
            }
            vegajet::bar0::push_pair_3(ard, static_cast<uint32_t>(elem), v0, v1);
        }
    }

    // --- 2. all-wave drain -> barrier -> one publisher fence/publish (R1 of the direct-push header) ------------
    vegajet::bar0::drain_own_stores();
    __syncthreads();

    __shared__ uint32_t s_ok;
    if (tid == 0u) {
        if (a.splits > 1u) {
            VJG<unsigned> ctr = vjg<unsigned>(a.counters) + tile;
            if (atomicInc(ctr, a.splits - 1u) != a.splits - 1u) {
                // Another slice of this tile already published; all slices still wait before reducing.
            } else {
                vegajet::bar0::leader_publish(ard, tile);
            }
        } else {
            vegajet::bar0::leader_publish(ard, tile);
        }
        const bool ok = vegajet::bar0::leader_wait<true>(ard, tile,
            reinterpret_cast<uint32_t*>(status), /*report=*/false);
        s_ok = ok ? 1u : 0u;
        if (!ok && a.status) atomicOr(status, kStatusTimeout);
    }
    __syncthreads();
    if (!s_ok) return;

    // --- 3. reduce in fixed card order 0,1,2 and apply hc_post in registers -----------------------------------
    const uint32_t row_stride = nv * dim;
    const uint32_t pairs_row = row_stride >> 1;
    const uint64_t bank_words = static_cast<uint64_t>(epoch & 1u) * nranks * pairs_row;
    const VJGC<uint32_t> rxw = vjgc<uint32_t>(a.rx);
    const VJGC<float> post = vjgc<float>(a.post);
    const VJGC<float> comb = vjgc<float>(a.comb);
    const uint64_t dst_va = a.dst ? a.dst : a.res;
    const bool res_v2 = ((a.res | dst_va) & 7ull) == 0ull;

    for (uint32_t m = 0u; m < nv; ++m) {
        const uint64_t m_elem = static_cast<uint64_t>(m) * dim + r0;
        const VJGC<float> po = post + static_cast<uint64_t>(m) * 4u;
        const VJGC<float> co = comb + static_cast<uint64_t>(m) * 16u;
        const uint64_t tile_byte = 4ull * r0;
        const uint64_t res_m = a.res + 4ull * (static_cast<uint64_t>(m) * 4ull * dim) + tile_byte;
        const uint64_t dst_m = dst_va + 4ull * (static_cast<uint64_t>(m) * 4ull * dim) + tile_byte;
        for (uint32_t lp = pair_tid; lp < tile_pairs; lp += pair_step) {
            const uint64_t elem = m_elem + (static_cast<uint64_t>(lp) << 1);
            const uint64_t p = elem >> 1;
            const uint64_t off0 = bank_words + p;
            float f0 = 0.0f, f1 = 0.0f;
            if (nranks == 3u) {
                // Issue all three card words together (the compiler can overlap the three non-temporal loads).
                const uint32_t w0 = vjf::ld_u32<true>(rxw + off0);
                const uint32_t w1 = vjf::ld_u32<true>(rxw + off0 + pairs_row);
                const uint32_t w2 = vjf::ld_u32<true>(rxw + off0 + 2ull * pairs_row);
                f0 += vjf::h2f(static_cast<uint16_t>(w0 & 0xffffu));
                f1 += vjf::h2f(static_cast<uint16_t>(w0 >> 16));
                f0 += vjf::h2f(static_cast<uint16_t>(w1 & 0xffffu));
                f1 += vjf::h2f(static_cast<uint16_t>(w1 >> 16));
                f0 += vjf::h2f(static_cast<uint16_t>(w2 & 0xffffu));
                f1 += vjf::h2f(static_cast<uint16_t>(w2 >> 16));
            } else {
                for (uint32_t c = 0u; c < nranks; ++c) {
                    const uint32_t w = vjf::ld_u32<true>(rxw + off0 + static_cast<uint64_t>(c) * pairs_row);
                    f0 += vjf::h2f(static_cast<uint16_t>(w & 0xffffu));
                    f1 += vjf::h2f(static_cast<uint16_t>(w >> 16));
                }
            }
            if (a.out) {
                VJG<float> out = vjg<float>(a.out);
                out[elem] = f0;
                out[elem + 1u] = f1;
            }
            // Load all four residual streams for this pair before writing any output row (aliasing contract).
            const uint64_t roff = 4ull * (static_cast<uint64_t>(lp) << 1);
            float q0[4], q1[4];
            if (res_v2) {
#pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) {
                    const U2 u = __builtin_nontemporal_load(
                        vjgc<U2>(res_m + 4ull * static_cast<uint64_t>(j) * dim + roff));
                    q0[j] = vjf::as_f32(u[0]);
                    q1[j] = vjf::as_f32(u[1]);
                }
            } else {
                const VJGC<float> rbase = vjgc<float>(res_m) + roff;
#pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) {
                    q0[j] = vjf::ld_f32<true>(rbase + static_cast<uint64_t>(j) * dim);
                    q1[j] = vjf::ld_f32<true>(rbase + static_cast<uint64_t>(j) * dim + 1u);
                }
            }
#pragma unroll 1
            for (uint32_t k = 0u; k < 4u; ++k) {
                float a0 = 0.0f, a1 = 0.0f;
#pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) {
                    const float c = vjf::ld_f32<false>(co + j * 4u + k);
                    a0 += c * q0[j];
                    a1 += c * q1[j];
                }
                const float pk = vjf::ld_f32<false>(po + k);
                const float y0 = pk * f0 + a0;
                const float y1 = pk * f1 + a1;
                const uint64_t daddr = dst_m + 4ull * static_cast<uint64_t>(k) * dim + roff;
                if (res_v2) {
                    U2 u;
                    u[0] = vjf::as_u32(y0);
                    u[1] = vjf::as_u32(y1);
                    *vjg<U2>(daddr) = u;
                } else {
                    VJG<float> dk = vjg<float>(daddr);
                    dk[0] = y0;
                    dk[1] = y1;
                }
            }
        }
    }
}

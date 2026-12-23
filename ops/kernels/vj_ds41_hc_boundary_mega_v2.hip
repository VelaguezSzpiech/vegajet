// SPDX-License-Identifier: AGPL-3.0-only
// vj_ds41_hc_boundary_mega_v2 -- opt-in (VJ_DS41_HC_MEGA_V2=1, default OFF) tile-resident Attn->FFN mHC boundary.
//
// Same 256 B vjds41spec::HcBoundaryArgs ABI and BAR0 direct-push tile geometry as
// vj_ds41_hc_boundary_mega (20 spatial tiles of 256 rows x 4 streams, TP=3, FP16 pair wire, epoch bank),
// but a different schedule:
//   * grid = 20 tile workgroups of 256 threads (no extra mix/collapse workgroups, no grid barrier).
//   * each tile group pushes its partial to all TP=3 BAR0 peer banks, drains its own stores, publishes its
//     tile flag with the mandatory `s_waitcnt vmcnt(0); __threadfence_system()` release and waits for every
//     sender with `leader_wait` (wrap-safe poll + acquire `__threadfence_system()` + glc/slc payload loads).
//   * while the four updated H streams are still in registers it writes H back in place, stages the tile in
//     LDS, computes the raw FFN hc_pre collapse row y[d] = sum_k pre_in[k] * H[k][d] and emits it to scratch.
//   * all 256 threads then compute the 24 mix-row dot partials and the HcNorm x^2 partial from the staged
//     tile in one pass (weights read coalesced from hc_fn; H never re-read from HBM/L2).
//   * every tile drains stores and arrives on one self-resetting scratch counter (offset 2048, disjoint from
//     dot/x2/y and never IoBlock.status), including tiles whose BAR0 wait timed out: a failed tile sets the
//     sticky status error, skips payload/output writes, and still participates in the arrival count. The
//     last arriving tile always resets the counter to zero (even on error), so no later launch sharing this
//     scratch can observe a stale arrival count; only a status-clean last arrival reduces the 20 tile
//     partials in fixed order, runs the Sinkhorn-20 gather path, writes pre/post/comb, then runs the EXACT
//     legacy collapse RMSNorm + fp32/bf16/Q8/Q8_1 output image over the staged raw y (same per-thread float4
//     chain and warp/block reduction order as vj_ds41_hc_boundary_mega).
#include <hip/hip_runtime.h>
#include <stdint.h>

#include "vj_ds41_fused_math.hpp"
#include "vj_ds41_hc_math.hpp"
#include "ops/kernels/vj_bar0_direct_push.hiph"
#include "ops/kernels/vj_ds41_spec_abi.hpp"
#include "ops/kernels/vj_ds41_hc_mega.hpp"
#include "ops/kernels/vj_ds41_hc_mega_v2.hpp"

namespace {

enum : uint32_t { kStatusTimeout = 2u, kStatusBadArgs = 1u, kMaxRanks = 3u };
namespace mg = vjhcmega;
namespace mgv2 = vjhcmegav2;

__device__ __forceinline__ float warp32_sum(float x) {
    for (uint32_t s = 16u; s >= 1u; s >>= 1u) x += __shfl_xor(x, static_cast<int>(s), 32);
    return x;
}

__device__ __forceinline__ float warp32_max(float x) {
    x = fmaxf(x, __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(x), 0x401F)));
    x = fmaxf(x, __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(x), 0x201F)));
    x = fmaxf(x, __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(x), 0x101F)));
    x = fmaxf(x, __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(x), 0x081F)));
    return fmaxf(x, __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(x), 0x041F)));
}

template <bool kGlc>
__device__ __forceinline__ float4 ld_f4(VJGC<float> p) {
    using U4 = uint32_t __attribute__((ext_vector_type(4)));
    if (kGlc) {
        const U4 w = __builtin_nontemporal_load(reinterpret_cast<VJGC<U4>>(reinterpret_cast<uint64_t>(p)));
        return __builtin_bit_cast(float4, w);
    }
    const U4 w = *reinterpret_cast<VJGC<U4>>(p);
    return __builtin_bit_cast(float4, w);
}

// Same exact finite/subnormal/NaN widening as vj_ds41_hc_boundary_mega.
__device__ __forceinline__ float wire_h2f(uint16_t h) {
    const uint32_t bits = h;
    if ((bits & 0x7fffu) > 0x7c00u)
        return vjf::as_f32(((bits & 0x8000u) << 16u) | 0x7f800000u | ((bits & 0x3ffu) << 13u));
    return __half2float(__ushort_as_half(h));
}

template <bool Row, uint32_t J>
__device__ __forceinline__ float gather(float v) {
    return __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), mg::kGather<Row, J>));
}

template <bool Row>
__device__ __forceinline__ float gather_sum(float v) {
    float r = gather<Row, 0>(v) + gather<Row, 1>(v);
    r += gather<Row, 2>(v);
    r += gather<Row, 3>(v);
    return r;
}

}  // namespace

extern "C" __global__ __launch_bounds__(mgv2::kThreads) void vj_ds41_hc_boundary_mega_v2(
    const vjds41spec::HcBoundaryArgs a) {
    const uint32_t tid = threadIdx.x, lane = tid & 31u, wave = tid >> 5;
    const uint32_t wg = blockIdx.x, nwg = gridDim.x;
    const uint32_t dim = mgv2::kDim, tile_rows = mgv2::kTile, tiles = mgv2::kTiles;
    const bool wrong_shape = a.dim != dim || a.tile_rows != tile_rows || a.iters != mgv2::kIters ||
                             a.nranks != mgv2::kTp || nwg != mgv2::kBlocks || !a.status ||
                             (a.scratch & 15u) || (a.flags & vjds41spec::kHcBoundaryWireF16);
    const uint32_t out_flags = a.flags & (vjds41spec::kHcBoundaryOutF32 | vjds41spec::kHcBoundaryOutBf16 |
                                          vjds41spec::kHcBoundaryOutQ8 | vjds41spec::kHcBoundaryOutQ8_1);
    const uint32_t known_flags = out_flags | vjds41spec::kHcBoundaryWireF16;
    bool bad = (wrong_shape || dim == 0u || dim > 5120u || (dim & 31u) != 0u || tile_rows == 0u ||
                (tile_rows & 1u) != 0u || tiles == 0u || tiles > 40u ||
                a.nranks < 1u || a.nranks > kMaxRanks || a.me >= a.nranks || a.epoch == 0u ||
                a.iters == 0u || a.scratch == 0u || uint32_t(gridDim.x) < tiles ||
                (a.flags & ~known_flags) != 0u ||
                a.partial == 0u || a.rx == 0u || a.flag == 0u || a.ar_post == 0u || a.ar_comb == 0u ||
                a.hc == 0u || a.hc_fn == 0u || a.hc_scale == 0u || a.hc_base == 0u || a.pre_in == 0u ||
                a.pre_out == 0u || a.post_out == 0u || a.comb_out == 0u);
    for (uint32_t c = 0u; !bad && c < a.nranks; ++c)
        if (a.peer_rx[c] == 0u || a.peer_flag[c] == 0u) bad = true;
    if ((out_flags & vjds41spec::kHcBoundaryOutF32) && a.y == 0u) bad = true;
    if ((out_flags & vjds41spec::kHcBoundaryOutBf16) && a.ybf16 == 0u) bad = true;
    if ((out_flags & vjds41spec::kHcBoundaryOutQ8) && (a.yq8 == 0u || a.yq8s == 0u)) bad = true;
    if ((out_flags & vjds41spec::kHcBoundaryOutQ8_1) && a.yq1 == 0u) bad = true;
    if (bad) {
        if (tid == 0u && a.status) atomicOr(vjg<uint32_t>(a.status), kStatusBadArgs);
        return;
    }

    __shared__ __attribute__((aligned(16))) float s_y[5120];
    __shared__ __attribute__((aligned(16))) float s_h[4][256];
    __shared__ __attribute__((aligned(16))) float s_dot[24 * 8];
    __shared__ float s_mix[24];
    __shared__ float s_pre[4];
    __shared__ float s_post[4];
    __shared__ float s_comb[16];
    __shared__ float s_red[8];
    __shared__ float s_x2red[8];
    __shared__ float s_inv[1];
    __shared__ uint32_t s_ok;
    __shared__ uint32_t s_won;
    __shared__ vegajet::vmar::ArTileDesc s_ard;

    const uint32_t r0 = wg * tile_rows;
    const uint32_t tile_pairs = tile_rows >> 1;
    if (tid == 0u) {
        s_ard.partial = a.partial;
        s_ard.out = 0u;
        s_ard.peer_rx[0] = a.peer_rx[0];
        s_ard.peer_flag[0] = a.peer_flag[0];
        s_ard.peer_rx[1] = a.peer_rx[a.nranks > 1u ? 1u : 0u];
        s_ard.peer_flag[1] = a.peer_flag[a.nranks > 1u ? 1u : 0u];
        s_ard.peer_rx[2] = a.peer_rx[a.nranks > 2u ? 2u : 0u];
        s_ard.peer_flag[2] = a.peer_flag[a.nranks > 2u ? 2u : 0u];
        s_ard.rx = a.rx;
        s_ard.flag = a.flag;
        s_ard.me = a.me;
        s_ard.n = a.nranks;
        s_ard.rows = dim;
        s_ard.tile_rows = tile_rows;
        s_ard.epoch = a.epoch;
        s_ard.reserved[0] = vegajet::vmar::kArFlagFp16Wire;
        s_ard.reserved[1] = dim;
        s_ard.reserved[2] = 0u;
        s_ard.reserved[3] = 0u;
    }
    __syncthreads();
    const vegajet::vmar::ArTileDesc& ard = s_ard;

    // ---- 1. push this tile's partial pair words into every peer's (epoch & 1) BAR0 bank ------------------------
    using U2 = uint32_t __attribute__((ext_vector_type(2)));
    const bool partial_v2 = (a.partial & 7ull) == 0ull;
    for (uint32_t lp = tid; lp < tile_pairs; lp += mgv2::kThreads) {
        const uint64_t elem = static_cast<uint64_t>(r0) + (static_cast<uint64_t>(lp) << 1);
        float v0, v1;
        if (partial_v2) {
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
    // Mandatory BAR0 release discipline: every wave drains its own payload stores, then one barrier, then
    // thread 0 publishes with leader_publish (s_waitcnt vmcnt(0) + __threadfence_system() + glc/slc flag store)
    // and acquires with leader_wait (glc/slc poll + __threadfence_system() before any payload load).
    vegajet::bar0::drain_own_stores();
    __syncthreads();
    if (tid == 0u) {
        vegajet::bar0::leader_publish(ard, wg);
        // Derive the pointer from AS(1) so ar_note_site/ar_spin_abort lower to global_* (no flat atomics).
        const bool ok = vegajet::bar0::leader_wait<true>(ard, wg,
            reinterpret_cast<uint32_t*>(vjg<uint32_t>(a.status)));
        s_ok = ok ? 1u : 0u;
        if (!ok) atomicOr(vjg<uint32_t>(a.status), kStatusTimeout);
        // A timeout elsewhere in this launch is sticky in status: skip payload/output writes here too.
        if (s_ok && (vjf::ld_u32<true>(vjgc<uint32_t>(a.status)) & 3u) != 0u) s_ok = 0u;
    }
    __syncthreads();
    if (s_ok) {

    // ---- 2. reduce peers in fixed card order 0,1,2, apply Attn hc_post in place, stage H in LDS, emit raw y ----
    const uint32_t pairs_row = dim >> 1;
    const uint64_t bank_words = static_cast<uint64_t>(a.epoch & 1u) * a.nranks * pairs_row;
    const VJGC<uint32_t> rxw = vjgc<uint32_t>(a.rx);
    const VJGC<float> post = vjgc<float>(a.ar_post);
    const VJGC<float> comb = vjgc<float>(a.ar_comb);
    const uint64_t hc_tile = a.hc + 4ull * r0;
    const bool hc_v2 = (a.hc & 7ull) == 0ull;
    const float4 pin = ld_f4<true>(vjgc<float>(a.pre_in));
    VJG<float> ystage = vjg<float>(a.scratch + mgv2::kYOff);
    if (tid < tile_pairs) {
        const uint32_t lp = tid;
        const uint64_t elem = static_cast<uint64_t>(r0) + (static_cast<uint64_t>(lp) << 1);
        const uint64_t p = elem >> 1;
        const uint64_t off0 = bank_words + p;
        float f0 = 0.0f, f1 = 0.0f;
        {
            const uint32_t w0 = vjf::ld_u32<true>(rxw + off0);
            const uint32_t w1 = vjf::ld_u32<true>(rxw + off0 + pairs_row);
            const uint32_t w2 = vjf::ld_u32<true>(rxw + off0 + 2ull * pairs_row);
            f0 += wire_h2f(static_cast<uint16_t>(w0 & 0xffffu));
            f1 += wire_h2f(static_cast<uint16_t>(w0 >> 16));
            f0 += wire_h2f(static_cast<uint16_t>(w1 & 0xffffu));
            f1 += wire_h2f(static_cast<uint16_t>(w1 >> 16));
            f0 += wire_h2f(static_cast<uint16_t>(w2 & 0xffffu));
            f1 += wire_h2f(static_cast<uint16_t>(w2 >> 16));
        }
        const uint64_t roff = 4ull * (static_cast<uint64_t>(lp) << 1);
        float q0[4], q1[4];
        if (hc_v2) {
#pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                const U2 u = __builtin_nontemporal_load(
                    vjgc<U2>(hc_tile + 4ull * static_cast<uint64_t>(j) * dim + roff));
                q0[j] = vjf::as_f32(u[0]);
                q1[j] = vjf::as_f32(u[1]);
            }
        } else {
            const VJGC<float> rbase = vjgc<float>(hc_tile) + (lp << 1);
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
                const float c = vjf::ld_f32<false>(comb + j * 4u + k);
                a0 += c * q0[j];
                a1 += c * q1[j];
            }
            const float pk = vjf::ld_f32<false>(post + k);
            const float y0 = pk * f0 + a0;
            const float y1 = pk * f1 + a1;
            s_h[k][2u * lp] = y0;
            s_h[k][2u * lp + 1u] = y1;
            if (hc_v2) {
                const uint64_t daddr = hc_tile + 4ull * static_cast<uint64_t>(k) * dim + roff;
                U2 u;
                u[0] = vjf::as_u32(y0);
                u[1] = vjf::as_u32(y1);
                *vjg<U2>(daddr) = u;
            } else {
                const VJG<float> dk = vjg<float>(hc_tile) + (lp << 1) + static_cast<uint64_t>(k) * dim;
                dk[0] = y0;
                dk[1] = y1;
            }
        }
        // Raw FFN hc_pre collapse row for this pair, exact legacy expression/order.
        const float h00 = s_h[0][2u * lp], h01 = s_h[0][2u * lp + 1u];
        const float h10 = s_h[1][2u * lp], h11 = s_h[1][2u * lp + 1u];
        const float h20 = s_h[2][2u * lp], h21 = s_h[2][2u * lp + 1u];
        const float h30 = s_h[3][2u * lp], h31 = s_h[3][2u * lp + 1u];
        const float yy0 = (pin.x * h00 + pin.y * h10) + (pin.z * h20 + pin.w * h30);
        const float yy1 = (pin.x * h01 + pin.y * h11) + (pin.z * h21 + pin.w * h31);
        ystage[elem] = yy0;
        ystage[elem + 1u] = yy1;
    }
    __syncthreads();

    // ---- 3. tile-resident mix dot partials (24 rows) + HcNorm x^2 partial, all 256 threads ---------------
    const float h0 = s_h[0][tid], h1 = s_h[1][tid], h2 = s_h[2][tid], h3 = s_h[3][tid];
    {
        const float x2 = (h0 * h0 + h1 * h1) + (h2 * h2 + h3 * h3);
        const float x2w = warp32_sum(x2);
        if (lane == 0u) s_x2red[wave] = x2w;
    }
    VJGC<float> wr = vjgc<float>(a.hc_fn) + static_cast<uint64_t>(r0) + tid;
#pragma unroll 2
    for (uint32_t row = 0u; row < mgv2::kMix; ++row) {
        float acc = h0 * vjf::ld_f32<false>(wr);
        acc += h1 * vjf::ld_f32<false>(wr + dim);
        acc += h2 * vjf::ld_f32<false>(wr + 2ull * dim);
        acc += h3 * vjf::ld_f32<false>(wr + 3ull * dim);
        const float part = warp32_sum(acc);
        if (lane == 0u) s_dot[row * 8u + wave] = part;
        wr += 4ull * dim;
    }
    __syncthreads();
    if (tid < mgv2::kMix) {
        float s = s_dot[tid * 8u];
        s += s_dot[tid * 8u + 1u];
        s += s_dot[tid * 8u + 2u];
        s += s_dot[tid * 8u + 3u];
        s += s_dot[tid * 8u + 4u];
        s += s_dot[tid * 8u + 5u];
        s += s_dot[tid * 8u + 6u];
        s += s_dot[tid * 8u + 7u];
        vjg<float>(a.scratch + mgv2::kDotOff)[mgv2::dot_word(tid, wg)] = s;
    }
    if (tid == mgv2::kMix) {
        float s = s_x2red[0];
        s += s_x2red[1];
        s += s_x2red[2];
        s += s_x2red[3];
        s += s_x2red[4];
        s += s_x2red[5];
        s += s_x2red[6];
        s += s_x2red[7];
        vjg<float>(a.scratch + mgv2::kX2Off)[mgv2::x2_word(wg)] = s;
    }
    }
    // Drain every wave's H / scratch stores before the release arrival; one self-resetting counter.
    // Failed tiles do not return early: they still arrive so the last arrival can reset the counter.
    vegajet::bar0::drain_own_stores();
    __syncthreads();
    if (tid == 0u) {
        __threadfence();
        const uint32_t old = atomicAdd(vjg<uint32_t>(a.scratch + mgv2::kCounterOff), 1u);
        s_won = (old == mgv2::kBlocks - 1u) ? 1u : 0u;
    }
    __syncthreads();
    if (!s_won) return;
    // Acquire the winning workgroup, then read the 20 tile partials through glc/slc only when status is clean.
    __threadfence();
    if (tid == 0u && (vjf::ld_u32<true>(vjgc<uint32_t>(a.status)) & 3u) != 0u) s_ok = 0u;
    __syncthreads();
    if (s_ok) {
    if (tid < mgv2::kMix) {
        const VJGC<float> dp = vjgc<float>(a.scratch + mgv2::kDotOff) + tid * mgv2::kTiles;
        float dot = 0.0f;
#pragma unroll
        for (uint32_t t = 0u; t < mgv2::kTiles; t += 4u) {
            const float4 d4 = ld_f4<true>(dp + t);
            dot += d4.x; dot += d4.y; dot += d4.z; dot += d4.w;
        }
        s_mix[tid] = dot;
    }
    if (tid == mgv2::kMix) {
        const VJGC<float> xp = vjgc<float>(a.scratch + mgv2::kX2Off);
        float qt = 0.0f;
#pragma unroll
        for (uint32_t t = 0u; t < mgv2::kTiles; t += 4u) {
            const float4 q4 = ld_f4<true>(xp + t);
            qt += q4.x; qt += q4.y; qt += q4.z; qt += q4.w;
        }
        s_inv[0] = 1.0f / sqrtf(qt / static_cast<float>(dim * mgv2::kHc) + a.norm_eps);
    }
    __syncthreads();
    if (tid < mgv2::kMix) s_mix[tid] *= s_inv[0];
    __syncthreads();

    // ---- 4. Sinkhorn-20 gather path (same arithmetic as vj_ds41_hc_boundary_mega) -----------------------
    if (wave == 0u) {
        const VJGC<float> scale = vjgc<float>(a.hc_scale);
        const VJGC<float> base = vjgc<float>(a.hc_base);
        const uint32_t idx16 = lane & 15u;
        if (lane < 8u) {
            if (lane < 4u) s_pre[lane] = vj_ds41::sigmoidf(s_mix[lane] * scale[0] + base[lane]) + a.hc_eps;
            else {
                const uint32_t j = lane - 4u;
                s_post[j] = 2.0f * vj_ds41::sigmoidf(s_mix[j + 4u] * scale[1] + base[j + 4u]);
            }
        }
        float c = s_mix[8u + idx16] * scale[2] + base[8u + idx16];
        const float m0 = gather<true, 0>(c), m1 = gather<true, 1>(c);
        const float m2 = gather<true, 2>(c), m3 = gather<true, 3>(c);
        float m = m1 > m0 ? m1 : m0;
        m = m2 > m ? m2 : m;
        m = m3 > m ? m3 : m;
        const float e = expf(c - m);
        c = e / gather_sum<true>(e) + a.hc_eps;
        c = c / (gather_sum<false>(c) + a.hc_eps);
#pragma nounroll
        for (uint32_t it = 1u; it < mgv2::kIters; ++it) {
            c = c / (gather_sum<true>(c) + a.hc_eps);
            c = c / (gather_sum<false>(c) + a.hc_eps);
        }
        if (lane < 16u) s_comb[idx16] = c;
    }
    __syncthreads();
    if (tid < 4u) {
        vjg<float>(a.pre_out)[tid] = s_pre[tid];
        vjg<float>(a.post_out)[tid] = s_post[tid];
    }
    if (tid < 16u) vjg<float>(a.comb_out)[tid] = s_comb[tid];

    // ---- 5. exact legacy collapse RMSNorm + activation image over the staged raw y -----------------------
    const uint32_t dim4 = dim >> 2;
    const VJGC<float> ysrc = vjgc<float>(a.scratch + mgv2::kYOff);
    float4* sy4 = reinterpret_cast<float4*>(s_y);
    float y0 = 0.0f, y1 = 0.0f, y2 = 0.0f, y3 = 0.0f;
    for (uint32_t idx = tid; idx < dim4; idx += mgv2::kThreads) {
        const size_t off = static_cast<size_t>(idx) * 4u;
        const float4 yv = ld_f4<true>(ysrc + off);
        sy4[idx] = yv;
        y0 = fmaf(yv.x, yv.x, y0);
        y1 = fmaf(yv.y, yv.y, y1);
        y2 = fmaf(yv.z, yv.z, y2);
        y3 = fmaf(yv.w, yv.w, y3);
    }
    const float ssy = warp32_sum((y0 + y1) + (y2 + y3));
    if (lane == 0u) s_red[wave] = ssy;
    __syncthreads();
    if (tid == 0u) {
        float tot = s_red[0] + s_red[1];
        tot += s_red[2];
        tot += s_red[3];
        tot += s_red[4];
        tot += s_red[5];
        tot += s_red[6];
        tot += s_red[7];
        s_inv[0] = 1.0f / sqrtf(tot / static_cast<float>(dim) + a.norm_eps);
    }
    __syncthreads();
    const float rsqrt2 = s_inv[0];
    const bool has_gamma = (a.norm_w != 0ull);
    if (has_gamma) {
        const VJGC<float> nw = vjgc<float>(a.norm_w);
        for (uint32_t idx = tid; idx < dim4; idx += mgv2::kThreads) {
            float4 yv = sy4[idx];
            const float4 gv = ld_f4<false>(nw + static_cast<size_t>(idx) * 4u);
            yv.x = (yv.x * rsqrt2) * gv.x;
            yv.y = (yv.y * rsqrt2) * gv.y;
            yv.z = (yv.z * rsqrt2) * gv.z;
            yv.w = (yv.w * rsqrt2) * gv.w;
            sy4[idx] = yv;
        }
        __syncthreads();
    }
    const uint32_t nb = dim >> 5;
    if (out_flags) {
        struct Q8_1Block { int8_t qs[32]; uint16_t d; uint16_t s; };
        VJG<int8_t> yq = vjg<int8_t>(a.yq8);
        VJG<uint16_t> yb = vjg<uint16_t>(a.ybf16);
        VJG<float> yf = vjg<float>(a.y);
        VJG<float> ys = vjg<float>(a.yq8s);
        VJG<Q8_1Block> y1p = vjg<Q8_1Block>(a.yq1);
        for (uint32_t b = wave; b < nb; b += 8u) {
            const uint32_t c = b * 32u + lane;
            const float raw = s_y[c];
            const float v = has_gamma ? raw : raw * rsqrt2;
            if (a.y) yf[c] = v;
            if (a.ybf16) yb[c] = vjf::f2bf(v);
            if (a.yq8 || a.yq8s || a.yq1) {
                const float amax = warp32_max(fabsf(raw));
                const float d0 = vjf::q8_scale(amax);
                const float d = has_gamma ? d0 : d0 * rsqrt2;
                const int8_t code = vjf::q8_code(raw, amax);
                if (a.yq8) yq[c] = code;
                if (a.yq8s) ys[b] = d;
                if (a.yq1) {
                    Q8_1Block* blk = y1p + b;
                    blk->qs[lane] = code;
                    int32_t sum = static_cast<int32_t>(code);
                    for (uint32_t s = 16u; s >= 1u; s >>= 1u)
                        sum += __shfl_xor(sum, static_cast<int>(s), 32);
                    if (lane == 0u) {
                        blk->d = vjf::f2h(d);
                        blk->s = vjf::f2h(d * static_cast<float>(sum));
                    }
                }
            }
        }
    }
    }
    // The last arrival always resets the counter, error or not, so a queued launch can never see a stale count.
    __syncthreads();
    if (tid == 0u) {
        __threadfence();
        atomicExch(vjg<uint32_t>(a.scratch + mgv2::kCounterOff), 0u);
    }
}

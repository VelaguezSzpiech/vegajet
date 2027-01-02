// SPDX-License-Identifier: AGPL-3.0-only
// Switch @trips (core/hy41_trips_step.hpp): one-row kernels of the live step with fewer trips to memory one after the other. Same arguments,
// groups, operations and order of operations as the kernel without _t, so the same bits; no group waits for another one.
//   close_t            the exchange before an Engram layer: same cells, tags, time limit and status word; without the mixing whose result is thrown away
//   (lin_qk with its k_b asked for early was no faster in the simulator and is not here)
//   q8s_val_t          the gate row is asked for with the weights, all arguments in one trip
//   lin_in4_t          the factors D of q_a are asked for with the weights, all arguments in one trip
//   argmax_t           16 and 8 rows of the logits a trip instead of one
//   engram_parallel_t  two trips instead of seventeen; engram_rows_t one instead of nine
// Compile with -ffp-contract=off.
#ifndef VJ_TRIPS_ROWS                       // vj_hy41_rkt.hip includes this file for one row of several: the kernels are functions there
#define TRIPS_SAME(v) (v)
#define TRIPS_K(threads, vgpr) extern "C" __global__ __launch_bounds__(threads, 1) __attribute__((amdgpu_num_vgpr(vgpr))) void
#define VJ_HY_NO_ENTRY
#endif
#include "ops/kernels/hy41/vj_hy41_lin.hip"
#include "ops/kernels/hy41/vj_hy41_q8s_attn_abi.hpp"
#include "ops/kernels/hy41/vj_hy41_cells.hiph"
namespace {
#ifdef HY41_EMU
template <class... T> inline void asked(T...) {}
#else
// The values lie in registers here: every load that makes them has been sent before.
template <class T> __device__ __forceinline__ void asked1(T v) { asm volatile("" : : "s"(v)); }
template <class... T> __device__ __forceinline__ void asked(T... v) { (asked1(v), ...); }
#endif
__device__ __forceinline__ float lane_load(uint64_t base) {      // base in scalar registers, one load of the whole wave
    float v;
    __builtin_memcpy(&v, gp<const uint8_t>(base) + ((threadIdx.x & 63u) << 2), 4);
    return v;
}
}  // namespace
TRIPS_K(256, 48) vj_hy41_q8s_val_t(ValuesKA in) {
    const ValuesKA a = in;
    asked(a.lat, a.v_b, a.gate, a.o, a.nh);
    __shared__ float part[256];
    const uint32_t g = q8s::uniform(blockIdx.x), h = g >> 2;
    if (h >= a.nh) return;
    const uint32_t lane = threadIdx.x & 63u, wave = q8s::uniform(threadIdx.x >> 6);
    const float gate = lane_load(a.gate + uint64_t(g) * 256u);
    __builtin_amdgcn_sched_barrier(0);
    part[wave * 64u + lane] = q8s::rows64_flat<2u>(a.v_b + (uint64_t(g) * 8u + wave * 2u) * kQ8sRec, a.lat + (uint64_t(h) * 512u + wave * 128u) * 4u);
    __syncthreads();
    if (wave != 0u) return;
    const float s = part[lane] + part[64u + lane] + part[128u + lane] + part[192u + lane];
    gp<float>(a.o)[g * 64u + lane] = s * (1.0f / (1.0f + simd::expf1(-gate)));
}
TRIPS_K(256, 48) vj_hy41_lin_in4_t(LinInKA in) {
    const LinInKA k = in;
    const Q8sInKA& a = k.in;
    asked(a.x, k.d, k.qd, a.nseg, a.w[0], a.w[1], a.w[2], a.y[0], a.y[1], a.y[2], a.wg_end[0], a.wg_end[1], a.wg_end[2]);
    __shared__ float part[256];
    const uint32_t g = q8s::uniform(blockIdx.x);
    const uint32_t seg = (g >= a.wg_end[0] ? 1u : 0u) + (g >= a.wg_end[1] ? 1u : 0u) + (g >= a.wg_end[2] ? 1u : 0u);
    if (seg >= a.nseg || g >= a.wg_end[seg]) return;
    const uint32_t t = g - (seg == 0u ? 0u : a.wg_end[seg - 1u]);
    const uint32_t lane = threadIdx.x & 63u, wave = q8s::uniform(threadIdx.x >> 6), first = wave * 12u;
    const float d = lane_load(seg == 0u ? k.d + uint64_t(t) * 256u : a.x);      // other segments: a repeat, unused
    __builtin_amdgcn_sched_barrier(0);
    part[wave * 64u + lane] = q8s::rows64(a.w[seg] + (uint64_t(t) * 48u + first) * kQ8sRec, a.x + uint64_t(first * 64u) * 4u, 12u);
    __syncthreads();
    if (wave != 0u) return;
    float s = part[lane];
    UN for (uint32_t j = 1u; j < 4u; ++j) s += part[j * 64u + lane];
    gp<float>(a.y[seg])[t * 64u + lane] = s;
    if (seg != 0u) return;
    gp<float>(k.qd)[t * 64u + lane] = s * d;
    const float ss = wsum(s * s);
    if (lane == 0u) gp<float>(k.qd)[kQRank + t] = ss;
}
TRIPS_K(1024, 64) vj_hy41_argmax_t(ArgmaxKA a) {
    __shared__ float v[16];
    __shared__ uint32_t id[16];
    const uint32_t t = threadIdx.x, lane = t & 63u, wave = q8s::uniform(t >> 6);
    const uint64_t x = a.logits + (uint64_t(q8s::uniform(blockIdx.y)) * a.n + wave * 64u) * 4u;
    float best = -__builtin_inff();
    uint32_t at = 0xFFFFFFFFu, i = 0u;
#pragma nounroll
    for (; i + 16u * 1024u <= a.n; i += 16u * 1024u) {
        float y[16];
        UN for (uint32_t b = 0; b < 16u; ++b) y[b] = lane_load(x + uint64_t(i + b * 1024u) * 4u);
        __builtin_amdgcn_sched_barrier(0);
        UN for (uint32_t b = 0; b < 16u; ++b) if (y[b] > best) best = y[b], at = i + b * 1024u + t;
    }
    const auto all = gp<const float>(a.logits) + uint64_t(blockIdx.y) * a.n;
#pragma nounroll
    for (; i < a.n; i += 8u * 1024u) {           // the rest: beyond the end the last value is read and not looked at
        float y[8];
        UN for (uint32_t b = 0; b < 8u; ++b) { const uint32_t e = i + b * 1024u + t; y[b] = all[e < a.n ? e : a.n - 1u]; }
        __builtin_amdgcn_sched_barrier(0);
        UN for (uint32_t b = 0; b < 8u; ++b) { const uint32_t e = i + b * 1024u + t; if (e < a.n && y[b] > best) best = y[b], at = e; }
    }
    UN for (uint32_t s = 1; s < 64u; s <<= 1) {
        const float o = __shfl_xor(best, int(s), 64);
        const uint32_t p = __shfl_xor(at, int(s), 64);
        if (o > best || (o == best && p < at)) best = o, at = p;
    }
    if (lane == 0u) v[wave] = best, id[wave] = at;
    __syncthreads();
    if (t) return;
    for (uint32_t w = 1; w < 16u; ++w) if (v[w] > best || (v[w] == best && id[w] < at)) best = v[w], at = id[w];
    gp<float>(a.best)[blockIdx.y * 2u] = best;
    gp<uint32_t>(a.best)[blockIdx.y * 2u + 1u] = at + a.first;
}
// Engram, one token. Sixteen waves and 64 registers a wave fill the unit: first the 48 values of the twelve sums, then the value row, gamma and the scales.
TRIPS_K(1024, 64) vj_hy41_engram_parallel_t(EngramKA in) {
    const EngramKA a = in;
    asked(a.kv, a.kv_b, a.gate, a.scale, a.gamma, a.streams);
    __shared__ float part[16][13], total[13];
    const uint32_t t = threadIdx.x, w = q8s::uniform(t >> 6);
    const uint64_t own = uint64_t(w) * 256u;
    const auto at = [&](uint64_t base, uint32_t c, uint32_t i) { return lane_load(base + own + uint64_t(c * kDim + i * 1024u) * 4u); };
    float k[5][3], b[5][3], x[4][3], gw[4][3];
    UN for (uint32_t c = 0; c < 4u; ++c) UN for (uint32_t i = 0; i < 3u; ++i) k[c][i] = at(a.kv, c, i);
    UN for (uint32_t c = 0; c < 4u; ++c) UN for (uint32_t i = 0; i < 3u; ++i) b[c][i] = at(a.kv_b, c, i);
    UN for (uint32_t c = 0; c < 4u; ++c) UN for (uint32_t i = 0; i < 3u; ++i) x[c][i] = at(a.streams, c, i);
    UN for (uint32_t c = 0; c < 4u; ++c) UN for (uint32_t i = 0; i < 3u; ++i) gw[c][i] = at(a.gate, c, i);
    __builtin_amdgcn_sched_barrier(0);
    const auto sum = [](float v) { UN for (int d = 1; d < 64; d *= 2) v += __shfl_xor(v, d, 64); return v; };
    UN for (uint32_t c = 0; c < 4u; ++c) {
        float sk = 0, sx = 0, dot = 0;
        UN for (uint32_t i = 0; i < 3u; ++i) {
            const float q = k[c][i] + b[c][i], v = x[c][i];
            sk += q * q; sx += v * v; dot += v * q * gw[c][i];
        }
        sk = sum(sk); sx = sum(sx); dot = sum(dot);
        if (!(t & 63u)) part[w][3u * c] = sk, part[w][3u * c + 1u] = sx, part[w][3u * c + 2u] = dot;
    }
    __builtin_amdgcn_sched_barrier(0);
    float gm[3], sc[4][3], val[3], sv = 0;
    UN for (uint32_t i = 0; i < 3u; ++i) k[4][i] = at(a.kv, 4u, i), b[4][i] = at(a.kv_b, 4u, i);
    UN for (uint32_t i = 0; i < 3u; ++i) gm[i] = at(a.gamma, 0u, i);
    UN for (uint32_t c = 0; c < 4u; ++c) UN for (uint32_t i = 0; i < 3u; ++i) sc[c][i] = at(a.scale, c, i);
    __builtin_amdgcn_sched_barrier(0);
    UN for (uint32_t i = 0; i < 3u; ++i) val[i] = k[4][i] + b[4][i], sv += val[i] * val[i];
    sv = sum(sv);
    if (!(t & 63u)) part[w][12] = sv;
    __syncthreads();
    if (t < 13u) {
        float s = 0;
        UN for (uint32_t i = 0; i < 16u; ++i) s += part[i][t];
        total[t] = s;
    }
    __syncthreads();
    const float inv = rsqrtf(total[12] / float(kDim) + kEngramEps);
    float g[4];
    UN for (uint32_t c = 0; c < 4u; ++c) {
        const float ik = rsqrtf(total[3u * c] / float(kDim) + kEngramEps);
        const float d = total[3u * c + 2u] * ik * rsqrtf(total[3u * c + 1u] / float(kDim) + kEngramEps) * rsqrtf(float(kDim));
        const float r = sqrtf(fmaxf(fabsf(d), 1e-6f));
        g[c] = 1.f / (1.f + expf(d < 0.f ? r : -r));
    }
    const auto y = gp<float>(a.streams);
    UN for (uint32_t i = 0; i < 3u; ++i) {
        const float s = val[i] * inv * gm[i];
        UN for (uint32_t c = 0; c < 4u; ++c) y[c * kDim + i * 1024u + t] = x[c][i] + s * (g[c] + sc[c][i]);
    }
}
TRIPS_K(256, 128) vj_hy41_engram_rows_t(EngramKA in) {
    const EngramKA a = in;
    asked(a.rows, a.norm, a.rn);
    const uint32_t i = blockIdx.x * 256u + threadIdx.x, m = blockIdx.y, r = i / 96u, c = i % 96u;
    const auto row = gp<const float>(a.rows) + uint64_t(m) * 1536u + r * 96u;
    float v[96];
    UN for (uint32_t k = 0; k < 96u; ++k) v[k] = row[k];
    const float own = row[c], norm = gp<const float>(a.norm)[i];
    __builtin_amdgcn_sched_barrier(0);
    float s = 0.0f;
    UN for (uint32_t k = 0; k < 96u; ++k) s += v[k] * v[k];
    gp<float>(a.rn)[uint64_t(m) * 1536u + i] = own * rsqrtf(s / 96.0f + kEngramEps) * norm;
}
// vj_hy41_hc_site with mixes 0 (the close before an Engram layer), without what nobody reads: the site behind the Engram mixing writes `out` again before
// anyone looks at it (trips_patch checks that in the list). Exchange, norm and streams are the same, to the bit.
TRIPS_K(1024, 64) vj_hy41_close_t(HcSiteKA in) {
    const HcSiteKA a = in;
    const ExchangeKA& e = a.ex;
    asked(e.tx[0], e.tx[1], e.tx[2], e.rx[0], e.rx[1], e.rx[2], e.status, e.card, e.tag);
    asked(a.partial, a.streams, a.post_norm, a.post);
    __shared__ float part[16], tot;
    __shared__ uint32_t failed;
    const uint32_t t = threadIdx.x, lane = t & 63u, wave = q8s::uniform(t >> 6);
    const uint64_t own = uint64_t(wave) * 256u;
    const auto at = [&](uint64_t base, uint32_t i) { return lane_load(base + own + uint64_t(i * 1024u) * 4u); };
    const auto wave_sum = [](float v) { UN for (int d = 1; d < 64; d *= 2) v += __shfl_xor(v, d, 64); return v; };
    float x[4][3], y[3], g[3], post[4];
    const uint32_t before = *tp<const volatile uint32_t>(e.status);
    UN for (uint32_t i = 0; i < 3u; ++i) y[i] = at(a.partial, i);
    UN for (uint32_t c = 0; c < 4u; ++c) UN for (uint32_t i = 0; i < 3u; ++i) x[c][i] = at(a.streams, c * 3u + i);
    UN for (uint32_t i = 0; i < 3u; ++i) g[i] = at(a.post_norm, i);
    UN for (uint32_t c = 0; c < 4u; ++c) post[c] = tp<const float>(a.post)[c];
    __builtin_amdgcn_sched_barrier(0);
    if (t == 0u) failed = before;                // an earlier exchange failed: do not wait again
    __syncthreads();
    if (TRIPS_SAME(failed)) return;
    __syncthreads();
    const uint32_t me = e.card;
    const uint64_t cell = uint64_t(t) * 16u;
    const uint64_t tx0 = me == 0u ? e.tx[1] : e.tx[0], tx1 = me == 2u ? e.tx[1] : e.tx[2], rx0 = me == 0u ? e.rx[1] : e.rx[0], rx1 = me == 2u ? e.rx[1] : e.rx[2];
    U4 u, v;
    {
        const U4 mine = make_cell(y[0], y[1], y[2], e.tag);
        put_cell(tx0 + cell, mine);
        put_cell(tx1 + cell, mine);
    }
    if (!take_cells(rx0 + cell, rx1 + cell, e.tag, u, v)) failed = 1u;
    __syncthreads();
    if (TRIPS_SAME(failed)) { if (t == 0u) *tp<uint32_t>(e.status) = 1u; return; }
    const float o0[3] = {cell_float(u.x), cell_float(u.y), cell_float(u.z)}, o1[3] = {cell_float(v.x), cell_float(v.y), cell_float(v.z)};
    UN for (uint32_t i = 0; i < 3u; ++i)         // card order, so all cards get the same bits
        y[i] = me == 0u ? (y[i] + o0[i]) + o1[i] : me == 1u ? (o0[i] + y[i]) + o1[i] : (o0[i] + o1[i]) + y[i];
    const float ss = wave_sum(y[0] * y[0] + y[1] * y[1] + y[2] * y[2]);
    if (lane == 0u) part[wave] = ss;
    __syncthreads();
    if (t == 0u) { float s = 0.0f; UN for (uint32_t w = 0; w < 16u; ++w) s += part[w]; tot = s; }
    __syncthreads();
    {
        const float inv = rsqrtf(tot / float(kDim) + kRmsEps);
        UN for (uint32_t i = 0; i < 3u; ++i) y[i] = y[i] * inv * g[i];
    }
    UN for (uint32_t c = 0; c < 4u; ++c) UN for (uint32_t i = 0; i < 3u; ++i) gp<float>(a.streams)[c * kDim + i * 1024u + t] = x[c][i] + y[i] * post[c];
}

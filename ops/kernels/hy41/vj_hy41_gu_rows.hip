// SPDX-License-Identifier: AGPL-3.0-only
// Routed experts, gate/up with SwiGLU for the k rows of a verify step (gfx906), bit for bit vj_hy41_gu_row1_* / gu_unit_* followed by the split of
// vj_hy41_down_row1_*. Form and arguments: vj_hy41_gu_rows_abi.hpp. Decoder, tables and lane order are those of the one-row kernel itself.
// VJ_HY_FMT 23, 21, 22 (with VJ_HY_IQ2_DICT), 18, 16; VJ_HY_NAME.
#define VJ_HY_EXP_ROLE gu_role
#define VJ_HY_DOWN 0
#include "ops/kernels/hy41/vj_hy41_exp_row1.hip"
#include "ops/kernels/hy41/vj_hy41_gu_rows_abi.hpp"
#define UN _Pragma("unroll")
#define FENCE __builtin_amdgcn_sched_barrier(0);
#ifndef VJ_GR_VGPR
#define VJ_GR_VGPR 64
#endif
namespace {
using namespace gu_role;
__device__ __forceinline__ uint32_t uni(uint32_t v) { return __builtin_amdgcn_readfirstlane(v); }
constexpr uint32_t kSum = kGrMaxRows * kGrTile * kGuBlocks;
struct alignas(16) Mem { uint32_t tab[kTabWords]; uint32_t list[kDrMaxExperts][2]; float part[kSum]; float val[kGrMaxRows * kGrTile]; };
static_assert(sizeof(Mem) <= 65536u && kGrMaxRows * kGrTile <= kGrThreads);
__device__ __forceinline__ uint32_t lane_id() { uint32_t m = ~0u; asm volatile("" : "+s"(m)); return __builtin_amdgcn_mbcnt_hi(~0u, __builtin_amdgcn_mbcnt_lo(m, 0u)); }      // made anew where needed: cheaper than a register held over the products
// Offsets hidden from the compiler: every load is scalar base + 32-bit lane offset, no 64-bit address in vector registers.
__device__ __forceinline__ void hide(Lane& o) {
#if VJ_HY_FMT == 23
    asm volatile("" : "+v"(o.a), "+v"(o.h));
#elif VJ_HY_FMT == 21
    asm volatile("" : "+v"(o.a), "+v"(o.h));
#elif VJ_HY_FMT == 16
    asm volatile("" : "+v"(o.a), "+v"(o.d));
#else
    asm volatile("" : "+v"(o.a), "+v"(o.b), "+v"(o.d));
#endif
}
__device__ __forceinline__ Row ask(Lane& o, G<const uint8_t> w, uint32_t l) {
    hide(o);                                                                 // every time: else the compiler makes 64-bit sums before the loop
#if VJ_HY_FMT == 21
    // B part and d follow from the other two offsets (exp_off), made when needed instead of held
    o.b = (o.a >> 1) + kGuBlocks * 64u, o.d = o.h - (l >> 2) * 3u + 12u;
    asm volatile("" : "+v"(o.b), "+v"(o.d));
#endif
    return o.fetch(w);
}
// split2 of the one-row kernel with the instruction it is built with there: a - half(hi) in one step (as conversion + v_sub it is the same value, but the check of
// the rounding compares instructions, and it is one instruction less).
__device__ __forceinline__ void part2(float a, float b, uint32_t& hi, uint32_t& lo) {
    hi = pkrtz(a, b);
    float x, y;
    asm("v_fma_mix_f32 %0, %1, 1.0, -%2 op_sel_hi:[0,0,1]" : "=v"(x) : "v"(a), "v"(hi));
    asm("v_fma_mix_f32 %0, %1, 1.0, -%2 op_sel:[0,0,1] op_sel_hi:[0,0,1]" : "=v"(y) : "v"(b), "v"(hi));
    lo = pkrtz(x * 1024.f, y * 1024.f);
}
template <uint32_t N> struct Num { static constexpr uint32_t value = N; };

// byte J << sh, the shift in a scalar register
template <unsigned J> __device__ __forceinline__ uint32_t shl(uint32_t w, uint32_t sh) {
    uint32_t y;
    if constexpr (J == 0u) asm("v_lshlrev_b32_sdwa %0, %1, %2 dst_sel:DWORD src0_sel:DWORD src1_sel:BYTE_0" : "=v"(y) : "s"(sh), "v"(w));
    if constexpr (J == 1u) asm("v_lshlrev_b32_sdwa %0, %1, %2 dst_sel:DWORD src0_sel:DWORD src1_sel:BYTE_1" : "=v"(y) : "s"(sh), "v"(w));
    if constexpr (J == 2u) asm("v_lshlrev_b32_sdwa %0, %1, %2 dst_sel:DWORD src0_sel:DWORD src1_sel:BYTE_2" : "=v"(y) : "s"(sh), "v"(w));
    if constexpr (J == 3u) asm("v_lshlrev_b32_sdwa %0, %1, %2 dst_sel:DWORD src0_sel:DWORD src1_sel:BYTE_3" : "=v"(y) : "s"(sh), "v"(w));
    return y;
}
// Lane::eval of the one-row kernel cut in two: the eight pairs of weights and the scale of a unit, once for all rows ..
__device__ __forceinline__ float decode(const Row& r, uint32_t l, Lds tab, uint32_t (&t)[8]) {
#if VJ_HY_FMT == 23
    const uint32_t two = 2u, e = l >> 1;
    t[0] = lds_at<uint32_t>(tab, shl<0>(r.q.x, two)), t[1] = lds_at<uint32_t>(tab, shl<1>(r.q.x, two)), t[2] = lds_at<uint32_t>(tab, shl<2>(r.q.x, two)), t[3] = lds_at<uint32_t>(tab, shl<3>(r.q.x, two));
    t[4] = lds_at<uint32_t>(tab, shl<0>(r.q.y, two)), t[5] = lds_at<uint32_t>(tab, shl<1>(r.q.y, two)), t[6] = lds_at<uint32_t>(tab, shl<2>(r.q.y, two)), t[7] = lds_at<uint32_t>(tab, shl<3>(r.q.y, two));
    const uint32_t ls = ubfe(r.h.y, e << 2, 4u) | ubfe(r.h.x, 16u + (e << 1), 2u) << 4;
    return half(r.h.x) * static_cast<float>(static_cast<int>(ls) - 32);
#elif VJ_HY_FMT == 21
    const uint32_t three = 3u, n = r.h >> (4u * (l & 3u)), B = r.B, at[4] = {shl<0>(r.A, three) | ((n << 11) & 0x800u), shl<2>(r.A, three) | ((n << 10) & 0x800u), shl<0>(B, three) | ((n << 9) & 0x800u), shl<1>(B, three) | ((n << 8) & 0x800u)};
    UN for (uint32_t i = 0; i < 4u; ++i) { const uint64_t v = lds_at<uint64_t>(tab, at[i]); t[2u * i] = uint32_t(v), t[2u * i + 1u] = uint32_t(v >> 32); }
    const float dl = half(r.d) * static_cast<float>(2u * ubfe(r.h, 16u + 4u * ((l >> 1) & 1u), 4u) + 1u);
    UN for (uint32_t i = 0; i < 8u; ++i) t[i] = (t[i] & 0x7fff7fffu) | ((r.A << i) & 0x80008000u);
    return dl;
#else
    uint32_t signs, scale, q = r.a;
    if constexpr (xxs) {
        const uint32_t shift = 16u * (l & 1u);
        if constexpr (!iq3) q = shift ? r.b : r.a;
        const uint32_t code = iq3 ? r.b >> shift : q >> 16;
        scale = iq3 ? ((r.b >> 14) & 3u) | ((r.b >> 30) << 2) : (r.a >> 30) | ((r.b >> 30) << 2);
        const auto sg = [&](uint32_t c) { return lds_at<uint32_t>(tab, 4u * (grids * pairs + (c & 127u))); };
        signs = sg(code) | (sg(code >> 7) >> 4);
    } else {
        signs = ((r.a >> 8) & 0xff00u) | (r.a & 0xff000000u);
        scale = r.b >> 4;
    }
    UN for (uint32_t i = 0; i < 8u / pairs; ++i) {
        uint32_t idx = (q >> (8u * i)) & 255u;
        if constexpr (!xxs) idx |= ((r.b >> (2u * i)) & 3u) << 8;
#ifdef VJ_HY_IQ2_DICT
        const uint32_t ids = lds_at<uint16_t>(tab, 2u * idx);
#endif
        UN for (uint32_t j = 0; j < pairs; j += 2u) {
#ifdef VJ_HY_IQ2_DICT
            const uint64_t v = lds_at<uint64_t>(tab, 2048u + 8u * ((ids >> (4u * j)) & 255u));
#else
            const uint64_t v = lds_at<uint64_t>(tab, 4u * (pairs * idx + j));
#endif
            t[i * pairs + j] = uint32_t(v), t[i * pairs + j + 1u] = uint32_t(v >> 32);
        }
    }
    UN for (uint32_t i = 0; i < 8u; ++i) t[i] |= (signs << i) & 0x80008000u;
    return half(r.d) * ((scale + .5f) * (iq3 ? .5f : .25f));
#endif
}
// .. and the products of one row.
__device__ __forceinline__ float products(const uint32_t (&t)[8], float dl, const uint32_t* xh, const uint32_t* xr) {
    float hi = 0.f, lo = 0.f;
    UN for (uint32_t i = 0; i < 8u; ++i) dot2(t[i], xh[i], xr[i], hi, lo);
    return dl * fmaf(lo, 1.f / 1024.f, hi);
}
// n units of one expert for P rows, from unit `first`; block sums go to part[at + row], part[at + P + row], ... (in steps of 12)
template <uint32_t P> __device__ __forceinline__ void units(const GuRowsKA& k, uint32_t id, uint32_t place, uint32_t first, uint32_t n, uint32_t at, uint32_t blk0, Mem& m) {
    const uint32_t lane = lane_id(), l = lane & 15u, blk = blk0 + (lane >> 4);
    uint64_t w = k.w + uint64_t(id) * k.stride + first * kUb;                 // walks along; the lanes' offsets stay
    Lane o(kGuBlocks, blk, l, 0u);
    uint32_t xh[P][8], xr[P][8]; float restore[P];
    {
        float x[P][16];
        UN for (uint32_t j = 0; j < P; ++j) { uint32_t o4 = ((blk < 6u ? blk : blk - 6u) << 10) + (l << 6); asm volatile("" : "+v"(o4)); __builtin_memcpy(x[j], gp<const uint8_t>(k.u + uint64_t(((place >> (8u * j + 4u)) & 3u) * k.u_step) * 4u) + o4, 64); }
        UN for (uint32_t j = 0; j < P; ++j) {
            float peak = 0;
            UN for (uint32_t i = 0; i < 16u; ++i) peak = fmaxf(peak, __builtin_fabsf(x[j][i]));
            const float boost = peak < .5f ? 65536.f : 1.f;
            restore[j] = peak < .5f ? 1.f / 65536.f : 1.f;
            UN for (uint32_t i = 0; i < 8u; ++i) { part2(x[j][2u * i] * boost, x[j][2u * i + 1u] * boost, xh[j][i], xr[j][i]); FENCE }
        }
    }
    const Lds tab = lds_ptr(m.tab);
    uint32_t slot = at * kGuBlocks + blk;
    Row r = ask(o, gp<const uint8_t>(w), l);
#pragma nounroll
    for (uint32_t left = n;;) {
        FENCE
        uint32_t t[8];
        const float dl = decode(r, l, tab, t);
        FENCE
        w += left > 1u ? kUb : 0u;                                            // the raw bytes are used up: the next unit comes into their registers during the products
        r = ask(o, gp<const uint8_t>(w), l);
        FENCE
        UN for (uint32_t j = 0; j < P; ++j) {
            const float s = sum16(products(t, dl, xh[j], xr[j]) * restore[j]);
            if (l == 15u) m.part[slot + j * kGuBlocks] = s;
            FENCE
        }
        slot += P * kGuBlocks;
        if (--left == 0u) break;
    }
}
}  // namespace

extern "C" __global__ __launch_bounds__(kGrThreads, 1) __attribute__((amdgpu_num_vgpr(VJ_GR_VGPR)))
void VJ_HY_NAME(GuRowsKA k) {
#pragma clang fp contract(off)
    __shared__ Mem m;
    const uint32_t tid = threadIdx.x, wave = uni(tid >> 6), g = uni(blockIdx.x), team = uni(wave / 3u), blk0 = (wave - team * 3u) * 4u;
    const uint32_t counts = uni(gp<const uint32_t>(k.list)[0]), Dn = counts & 255u, n2 = (counts >> 8) & 255u, n3 = (counts >> 16) & 255u, n4 = counts >> 24;
    // one scalar number for the whole group, before the first barrier
    const uint32_t bad = uint32_t(k.abi != kGuRowsAbi) | uint32_t(k.rows - 1u >= kDrMaxRows) | uint32_t(Dn - 1u >= kDrMaxExperts) | uint32_t(n2 > Dn) | uint32_t(n3 > n2) | uint32_t(n4 > n3)
                       | uint32_t(g >= kGrGroups);
    uint32_t leave;
    asm volatile("v_readfirstlane_b32 %0, %1" : "=s"(leave) : "v"(bad));
    if (leave != 0u) return;
    const GrPlan pl = gr_plan(counts);
    const uint32_t A = uni(gr_tile(pl, g)), B0 = uni(gr_tile(pl, g + 1u)), ptiles = pl.pairs * kGrTiles;
    const uint32_t pt = uni(A >= ptiles ? 0u : B0 < ptiles ? B0 - A : ptiles - A);
    const uint32_t cap = pt + (kGrMaxRows - 2u * pt), B = uni(B0 - A > cap ? A + cap : B0);     // the host proves that B0 always fits (gr_prove)
    const uint32_t pu = pt * kGrTile, all = (B - A) * kGrTile;
    if (tid < kTabWords / 4u) { uint4 v; __builtin_memcpy(&v, gp<const uint32_t>(reinterpret_cast<uint64_t>(kTab.w)) + 4u * tid, 16); __builtin_memcpy(m.tab + 4u * tid, &v, 16); }
    if (tid < Dn) { uint2 v; __builtin_memcpy(&v, gp<const uint32_t>(k.list) + 2u + 2u * tid, 8); m.list[tid][0] = v.x & 511u, m.list[tid][1] = v.y & 0x3f3f3f3fu; }
    __syncthreads();
    {
        const uint32_t cost = pu * kGrPair + (all - pu) * kGrOne;
        uint32_t n = uni(gr_at(pu, cost * team / kGrTeams));
        const uint32_t end = uni(gr_at(pu, cost * (team + 1u) / kGrTeams));
        // runs of units of one entry: first the pairs, then the singles, so that both forms share their registers
        const auto run = [&](auto rows) {
            constexpr uint32_t P = decltype(rows)::value;
            const uint32_t stop = P == 2u ? (end < pu ? end : pu) : end;
#pragma nounroll
            while (n < stop) {
                const uint32_t global = A * kGrTile + n, i = global / kGuUnits, first = global - i * kGuUnits, room = kGuUnits - first, count = stop - n < room ? stop - n : room;
                const GrEntry e = gr_entry(counts, i, pl.pairs);
                const uint32_t id = uni(m.list[e.at][0]), place = uni(m.list[e.at][1] >> e.shift);
                units<P>(k, id, place, first, count, P == 2u ? 2u * n : n + pu, blk0, m);
                n += count;
            }
        };
        run(Num<2>{});
        run(Num<1>{});
    }
    __syncthreads();
    // Tile rows: two for each tile of a pair, then one for each single; 16 lanes each.
    const uint32_t id2 = wave * 64u + lane_id(), l = id2 & 15u, tr = id2 >> 4, pair = tr < 2u * pt ? 1u : 0u, t = pair ? tr >> 1 : tr - pt, j = pair ? tr & 1u : 0u;
    const bool on = t < B - A;
    uint32_t pos = 0u, col = 0u;
    if (on) {
        const uint32_t global = A + t, i = global / kGrTiles;
        const GrEntry e = gr_entry(counts, i, pl.pairs);
        pos = (m.list[e.at][1] >> (e.shift + 8u * j)) & 63u, col = global - i * kGrTiles;
        const float wt = gp<const float>(k.wt)[pos];
        const uint32_t n = t * kGrTile + l;
        const float* q = m.part + (pair ? 2u * n + j : n + pu) * kGuBlocks;
        float gate = 0.f, v = 0.f;
        UN for (uint32_t b = 0; b < 6u; ++b) gate += q[b], v += q[6u + b];
        gate = fminf(gate, k.clamp);
        v = fminf(fmaxf(v, -k.clamp), k.clamp);
        const float a = gate / (1.f + expf1(-gate)) * v;
        m.val[id2] = a * wt;
    }
    __syncthreads();
    if (on && l < 8u) {
        const float* q = m.val + tr * kGrTile;
        float peak = 0.f;
        UN for (uint32_t i = 0; i < 16u; ++i) peak = fmaxf(peak, __builtin_fabsf(q[i]));
        const bool up = peak < .5f;
        const float boost = up ? 65536.f : 1.f;
        uint32_t hi, lo;
        part2(q[2u * l] * boost, q[2u * l + 1u] * boost, hi, lo);
        const auto out = gp<uint32_t>(k.x) + (pos * 32u + col) * 16u + l;
        out[0] = hi, out[8] = lo;
        if (l == 0u) { const auto b = gp<uint32_t>(k.boost) + pos; if (up) __atomic_fetch_or(b, 1u << col, __ATOMIC_RELAXED); else __atomic_fetch_and(b, ~(1u << col), __ATOMIC_RELAXED); }
    }
}

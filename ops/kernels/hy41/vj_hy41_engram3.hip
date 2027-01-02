// SPDX-License-Identifier: AGPL-3.0-only
// engram3: vj_hy41_close_t, vj_hy41_engram_parallel_g and vj_hy41_site of an Engram layer in ONE launch, bit for bit. The product comes from vj_hy41_site_en_kv.
// Every addition stands in the order of those three kernels, so nothing can be expanded as in vj_hy41_site_engram: |y|^2 decides the closed streams, those the gates,
// the gates the mixed streams, those the sums of the site. The groups meet three times, each time over cells in this card's memory with the limit of 0.2 s.
// vj_hy41_site is compiled with contraction, the other two without: here all is without, and what the compiler fuses there stands as fmaf (read from its code:
// sums over fn: one chain; a x b over three planes: fma(2, fma(0, 1 * 1))). tools/hy41_en3_pair.py compares the bits.
// Groups 0..7: two waves of 64 columns, everything of a column in one lane. Groups 8..15 only send this card's partial. Not for the emulator.
#define VJ_HY_EN2_HELPERS
#include "ops/kernels/hy41/vj_hy41_engram2.hip"
#include "ops/kernels/hy41/vj_hy41_core_tile.hiph"
#define ALL _Pragma("unroll")
#ifdef VJ_HY_EN3_ROWS                       // vj_hy41_engram3_rows.hip: the same body for row blockIdx.y of several
#include "core/hy41_engram3_rows_abi.hpp"
#define EN3_NAME vj_hy41_site_engram_rows_x
#define EN3_KA En3RowsKA
#define EN3_TAG LATE(s.s.ex.tag)
#define EN3_WHO (unit >> 1)
#define EN3_LINES kSiteRowsLineAt
#define EN3_ROW(bytes) uint64_t(en3_row() * uint32_t(bytes))             // from row 0 to this one; worked out again at every place, else the products stay in scalar registers
static __device__ __forceinline__ uint32_t en3_row() { uint32_t r; asm volatile("s_mov_b32 %0, %1" : "=s"(r) : "s"(blockIdx.y)); return r; }
#else
#define EN3_NAME vj_hy41_site_engram_x
#define EN3_KA En3SiteKA
#define EN3_TAG tag
#define EN3_WHO who
#define EN3_LINES kSiteLineAt
#define EN3_ROW(bytes) uint64_t(0)
#endif
namespace {
typedef uint32_t S16 __attribute__((ext_vector_type(16)));
typedef uint32_t S8 __attribute__((ext_vector_type(8)));
__device__ __forceinline__ EN3_KA en3_args() {
    static_assert(sizeof(EN3_KA) == 224u);
    struct { uint64_t a; S16 b; S8 d; } v;                          // the boxes and 0x80 to 0xbf are read late
    asm volatile("s_load_dwordx2 %0, %3, 0x38\n\ts_load_dwordx16 %1, %3, 0x40\n\ts_load_dwordx8 %2, %3, 0xc0\n\ts_waitcnt lgkmcnt(0)"
                 : "=&s"(v.a), "=&s"(v.b), "=&s"(v.d) : "s"(__builtin_amdgcn_kernarg_segment_ptr()));
    EN3_KA k;
    __builtin_memcpy(reinterpret_cast<char*>(&k) + 56, &v.a, 8); __builtin_memcpy(reinterpret_cast<char*>(&k) + 64, &v.b, 64); __builtin_memcpy(reinterpret_cast<char*>(&k) + 192, &v.d, 32);
    return k;
}
// Read again where it is needed: the whole block does not fit into the scalar registers beside the work.
#define LATE(field) (((const volatile __attribute__((address_space(4))) EN3_KA*)__builtin_amdgcn_kernarg_segment_ptr())->field)
// v / N, correctly rounded as the long division of the compiler: see vj_hy41_site_duo.hip and tests/test_hy41_div_const.cpp.
template <uint32_t N> __device__ __forceinline__ float over(float v) {
    constexpr float R = 1.0f / float(N);
    const float q = v * R;
    return fmaf(fmaf(-q, float(N), v), R, q);
}
// One cell per lane, the wave together: it reads again until every lane has a valid cell, or gives up after 0.2 s. The same answer in all lanes.
__device__ __forceinline__ bool meet(uint64_t at, uint32_t tag, U4& u) {
    const uint64_t start = __builtin_amdgcn_s_memrealtime();
    for (;;) {
        asm volatile("global_load_dwordx4 %0, %1, off glc slc\n\ts_waitcnt vmcnt(0)" : "=&v"(u) : "v"(at) : "memory");
        if (whole_wave(cell_valid(u, tag))) return true;
        if (__builtin_amdgcn_s_memrealtime() - start > 5000000ull) return false;
    }
}
__device__ __forceinline__ float sq3(const float* a) { return a[0] * a[0] + a[1] * a[1] + a[2] * a[2]; }
}  // namespace

extern "C" __global__ __launch_bounds__(kSiteThreads, 1) HY_REGS(252) void EN3_NAME(const EN3_KA) {
    EN3_KA ka = en3_args();
    ka.s.s.partial += EN3_ROW(kDim * 4u), ka.s.s.streams += EN3_ROW(kWide * 4u), ka.s.s.post += EN3_ROW(16u);
    const SiteKA& k = ka.s;
    const HcSiteKA& a = k.s;
    __shared__ float tab[2][192], part[kSiteThreads][kEn3Sums], sum[4][32];
    __shared__ uint32_t bad[2];
    const uint32_t who = HY_SAME(blockIdx.x), me = a.ex.card, tag = a.ex.tag, t = threadIdx.x, lane = t & 63u, wave = HY_SAME(t >> 6);
    const uint32_t first = (who & (kSiteGroups - 1u)) * kSiteThreads + wave * 64u, unit = first / 64u, quarter = lane & 3u, e = (lane >> 2) * 3u + quarter;    // first column of the wave
    const bool lines = lane < kSiteLineLanes;
    const uint64_t line = EN3_LINES + uint64_t(unit) * (kSiteWaveLines * kLineBytes);
#ifndef VJ_HY_EN3_ROWS
    if (who >= kSiteGroups) {
        const uint64_t tx0 = me == 0u ? LATE(s.s.ex.tx[1]) : LATE(s.s.ex.tx[0]), tx1 = me == 2u ? LATE(s.s.ex.tx[1]) : LATE(s.s.ex.tx[2]);
        const bool more = lines && quarter < 3u && e < kSiteLineRest;
        float v[4];
        ALL for (uint32_t i = 0; i < 3u; ++i) v[i] = tp<const float>(a.partial + (i * kCells + first) * 4ull)[lane];
        v[3] = tp<const float>(a.partial)[more ? e % 3u * kCells + first + kSiteLineLanes + e / 3u : 0u];
        const U4 mine = make_quarter(quarter, v[0], v[1], v[2], more ? v[3] : 0.0f, tag);
        if (lines) put_cell(tx0 + line + lane * 16ull, mine), put_cell(tx1 + line + lane * 16ull, mine);
        return;
    }
#endif
    const auto one = [&](uint64_t base, uint32_t c, uint32_t i) { return tp<const float>(base + (c * kDim + i * kCells + first) * 4ull)[lane]; };
    float y[3], g[3], nn[3], x[4][3], b[5][3], gm[3], gw[4][3], sc[4][3], post[4];
    simd::WideQ f[8][3];
    // Everything of the card itself, asked for at once. Kept in this order: all addresses at the same time do not fit into the scalar registers.
    ALL for (uint32_t i = 0; i < 3u; ++i) y[i] = one(a.partial, 0u, i);
    __builtin_amdgcn_sched_barrier(0);
    ALL for (uint32_t c = 0; c < 5u; ++c) ALL for (uint32_t i = 0; i < 3u; ++i) b[c][i] = one(ka.kv_b, c, i);
    __builtin_amdgcn_sched_barrier(0);
    ALL for (uint32_t c = 0; c < 4u; ++c) post[c] = GP(const float, a.post)[c];
    __builtin_amdgcn_sched_barrier(0);
    ALL for (uint32_t c = 0; c < 4u; ++c) ALL for (uint32_t i = 0; i < 3u; ++i) x[c][i] = one(a.streams, c, i);
    __builtin_amdgcn_sched_barrier(0);
    ALL for (uint32_t i = 0; i < 3u; ++i) g[i] = one(a.post_norm, 0u, i), gm[i] = one(ka.gamma, 0u, i), nn[i] = one(a.next_norm, 0u, i);
    __builtin_amdgcn_sched_barrier(0);
    ALL for (uint32_t c = 0; c < 4u; ++c) ALL for (uint32_t i = 0; i < 3u; ++i) gw[c][i] = one(ka.gate, c, i), sc[c][i] = one(ka.scale, c, i);
    __builtin_amdgcn_sched_barrier(0);
    ALL for (uint32_t m = 0; m < 8u; ++m) ALL for (uint32_t i = 0; i < 3u; ++i) f[m][i] = tp<const simd::WideQ>(a.fn + (m * kDim + i * kCells + first) * 16ull)[lane];
    const float own_base = tp<const float>(a.base)[lane & 7u], own_scale = tp<const float>(a.scale)[lane >> 2 & 1u];
#ifdef VJ_HY_EN3_ROWS                         // the product of all rows lies in this card's memory; asked for last, when the scalar registers are free
    __builtin_amdgcn_sched_barrier(0);
    float k3[5][3];
    const uint64_t kv = LATE(kv) + EN3_ROW(LATE(kv_step));
    ALL for (uint32_t c = 0; c < 5u; ++c) ALL for (uint32_t i = 0; i < 3u; ++i) k3[c][i] = one(kv, c, i);
#endif
    const uint32_t before = *tp<const volatile uint32_t>(LATE(s.s.ex.status));          // an earlier exchange failed: do not wait again
    __builtin_amdgcn_sched_barrier(0);
    uint32_t wrong = HY_SAME(before);
    const uint32_t old = wrong;
    float* mine = tab[wave];
    float q[4][3], val[3], own[6];
    {
#ifdef VJ_HY_EN3_ROWS
        const auto made = [&](uint32_t c, uint32_t i) { return k3[c][i]; };
#else
        U4 u[5];
        ALL for (uint32_t c = 0; c < 5u; ++c) u[c].x = u[c].y = u[c].z = u[c].w = 0u;
        const uint32_t owner = en2_owner(unit);
        if (!wrong) wrong = !whole_wave(take5(owner == 0u ? LATE(box[0]) : owner == 1u ? LATE(box[1]) : LATE(box[2]), first + lane, tag, u));
        const auto made = [&](uint32_t c, uint32_t i) { return cell_float(i == 0u ? u[c].x : i == 1u ? u[c].y : u[c].z); };
#endif
        ALL for (uint32_t c = 0; c < 4u; ++c) {
            const float kv[3] = {made(c, 0u), made(c, 1u), made(c, 2u)};
            float s = 0.f;
            ALL for (uint32_t i = 0; i < 3u; ++i) q[c][i] = kv[i] + b[c][i], s += q[c][i] * q[c][i];
            own[1u + c] = s;
        }
        const float kv[3] = {made(4u, 0u), made(4u, 1u), made(4u, 2u)};
        float s = 0.f;
        ALL for (uint32_t i = 0; i < 3u; ++i) val[i] = kv[i] + b[4][i], s += val[i] * val[i];
        own[5] = s;
        ALL for (uint32_t n = 1u; n < 6u; ++n) own[n] = wsum(own[n]);
    }
    {
        U4 u, v;
        u.x = u.y = u.z = u.w = v.x = v.y = v.z = v.w = 0u;
        const uint64_t at = EN3_ROW(kCells * sizeof(Cell)) + line + lane % kSiteLineLanes * 16ull;
        const uint32_t card = LATE(s.s.ex.card);
        if (!wrong) wrong = !take_lines((card == 0u ? LATE(s.s.ex.rx[1]) : LATE(s.s.ex.rx[0])) + at, (card == 2u ? LATE(s.s.ex.rx[1]) : LATE(s.s.ex.rx[2])) + at, quarter, EN3_TAG, lines, u, v);
        float o0[3] = {cell_float(u.x), cell_float(u.y), cell_float(u.z)}, o1[3] = {cell_float(v.x), cell_float(v.y), cell_float(v.z)};
        if (lines && quarter < 3u && e < kSiteLineRest) mine[e] = cell_float(u.w), mine[kSiteLineRest + e] = cell_float(v.w);
        wave_wrote();
        ALL for (uint32_t i = 0; i < 3u; ++i) if (!lines) o0[i] = mine[(lane - kSiteLineLanes) * 3u + i], o1[i] = mine[kSiteLineRest + (lane - kSiteLineLanes) * 3u + i];
        ALL for (uint32_t i = 0; i < 3u; ++i)        // card order, so all cards get the same bits
            y[i] = card == 0u ? (y[i] + o0[i]) + o1[i] : card == 1u ? (o0[i] + y[i]) + o1[i] : (o0[i] + o1[i]) + y[i];
        own[0] = wsum(sq3(y));
    }
    const uint32_t stag = LATE(s.tag);
    const uint64_t sync = LATE(s.sync) + EN3_ROW(kEn2SyncBytes), second = sync + kEn3First * 16ull, third = second + kEn3Second * 16ull;
    float inv, iv, ik[4], h[4];
    {   // first meeting: lengths of y, the keys and the value. Sums of the waves of all groups in their order, as the single groups of the base arm add them.
        const uint32_t n = lane & 1u;
        const U4 cell = n ? make_cell(own[3], own[4], own[5], stag) : make_cell(own[0], own[1], own[2], stag);
        if (!wrong && lane < 2u) put_cell(sync + (unit * 2u + n) * 16ull, cell);
        U4 u;
        u.x = u.y = u.z = u.w = 0u;
        const uint32_t from = lane & 31u;
        if (!wrong) wrong = !meet(sync + from * 16ull, stag, u);
        mine[from * 3u] = cell_float(u.x), mine[from * 3u + 1u] = cell_float(u.y), mine[from * 3u + 2u] = cell_float(u.z);
        wave_wrote();
        const uint32_t v = lane < 6u ? lane : 0u;
        float s = 0.0f;
        ALL for (uint32_t w = 0; w < 16u; ++w) s += mine[w * 6u + v];
        const float r = rsqrtf(over<kDim>(s) + (v == 0u ? kRmsEps : kEngramEps));
        inv = from_lane(r, 0u), iv = from_lane(r, 5u);
        ALL for (uint32_t c = 0; c < 4u; ++c) ik[c] = from_lane(r, 1u + c);
    }
    ALL for (uint32_t i = 0; i < 3u; ++i) {
        const float z = y[i] * inv * g[i];
        ALL for (uint32_t c = 0; c < 4u; ++c) x[c][i] = x[c][i] + z * post[c];
    }
    {   // second meeting: lengths of the closed streams and their products with the keys
        float sx[4], dot[4];
        ALL for (uint32_t c = 0; c < 4u; ++c) {
            float s = 0.f, d = 0.f;
            ALL for (uint32_t i = 0; i < 3u; ++i) s += x[c][i] * x[c][i], d += x[c][i] * q[c][i] * gw[c][i];
            sx[c] = wsum(s), dot[c] = wsum(d);
        }
        const uint32_t n = lane < 3u ? lane : 0u;
        const U4 cell = make_cell(n == 0u ? sx[0] : n == 1u ? sx[3] : dot[2], n == 0u ? sx[1] : n == 1u ? dot[0] : dot[3], n == 0u ? sx[2] : n == 1u ? dot[1] : 0.f, stag);
        if (!wrong && lane < 3u) put_cell(second + (unit * 3u + n) * 16ull, cell);
        U4 u;
        u.x = u.y = u.z = u.w = 0u;
        const uint32_t from = lane < kEn3Second ? lane : lane - kEn3Second;
        if (!wrong) wrong = !meet(second + from * 16ull, stag, u);
        mine[from * 3u] = cell_float(u.x), mine[from * 3u + 1u] = cell_float(u.y), mine[from * 3u + 2u] = cell_float(u.z);
        wave_wrote();
        const uint32_t c = lane & 3u;
        float s = 0.f, d = 0.f;
        ALL for (uint32_t w = 0; w < 16u; ++w) s += mine[w * 9u + c], d += mine[w * 9u + 4u + c];
        const float own_ik = c == 0u ? ik[0] : c == 1u ? ik[1] : c == 2u ? ik[2] : ik[3];
        d = d * own_ik * rsqrtf(over<kDim>(s) + kEngramEps) * rsqrtf(float(kDim));
        const float r = sqrtf(fmaxf(fabsf(d), 1e-6f)), o = 1.f / (1.f + expf(d < 0.f ? r : -r));
        ALL for (uint32_t i = 0; i < 4u; ++i) h[i] = from_lane(o, i);
    }
    ALL for (uint32_t i = 0; i < 3u; ++i) {
        const float s = val[i] * iv * gm[i];
        ALL for (uint32_t c = 0; c < 4u; ++c) x[c][i] = x[c][i] + s * (h[c] + sc[c][i]);
    }
    // Third meeting: the sums of vj_hy41_site that are not zero without a partial: eight rows of fn and ten products of streams.
    ALL for (uint32_t m = 0; m < 8u; ++m) {
        float s = 0.0f;
        ALL for (uint32_t i = 0; i < 3u; ++i) {
            const float v[4] = {simd::flt(f[m][i].x), simd::flt(f[m][i].y), simd::flt(f[m][i].z), simd::flt(f[m][i].w)};
            ALL for (uint32_t c = 0; c < 4u; ++c) s = fmaf(v[c], x[c][i], s);
        }
        part[t][m] = s;
    }
    {
        uint32_t n = 8u;
        ALL for (uint32_t c = 0; c < 4u; ++c) ALL for (uint32_t d = c; d < 4u; ++d) part[t][n++] = fmaf(x[c][2], x[d][2], fmaf(x[c][0], x[d][0], x[c][1] * x[d][1]));
        wave_wrote();
        const uint32_t v = (lane & 31u) < kEn3Sums ? lane & 31u : 0u, half = lane >> 5;
        const float* from = &part[(wave * 2u + half) * 32u][v];
        float s = 0.0f;
        ALL for (uint32_t i = 0; i < 32u; ++i) s += from[i * kEn3Sums];
        sum[wave * 2u + half][lane & 31u] = s;
    }
    if (lane == 0u) bad[wave] = wrong;
    __syncthreads();
    if (HY_SAME(bad[0] | bad[1])) { if (t == 0u && !old) *GP(uint32_t, LATE(s.s.ex.status)) = 1u; return; }
    float G[4][4], pre[4];
    {
        const uint32_t n = lane < 6u ? lane : 0u;
        float s[3];
        ALL for (uint32_t i = 0; i < 3u; ++i) s[i] = ((sum[0][n * 3u + i] + sum[1][n * 3u + i]) + sum[2][n * 3u + i]) + sum[3][n * 3u + i];
        const U4 cell = make_cell(s[0], s[1], s[2], stag);
        if (t < 6u) put_cell(third + (EN3_WHO * 6u + n) * 16ull, cell);
        U4 u;
        const uint32_t from = lane < kEn3Third ? lane : lane - kEn3Third;
        if (!meet(third + from * 16ull, stag, u)) { if (lane == 0u) *GP(uint32_t, LATE(s.s.ex.status)) = 1u; return; }
        mine[from * 3u] = cell_float(u.x), mine[from * 3u + 1u] = cell_float(u.y), mine[from * 3u + 2u] = cell_float(u.z);
        wave_wrote();
        const uint32_t v = lane < kEn3Sums ? lane : lane & 7u;
        float z = 0.0f;
        ALL for (uint32_t w = 0; w < kSiteGroups; ++w) z += mine[w * kEn3Sums + v];
        uint32_t m = 8u;
        ALL for (uint32_t c = 0; c < 4u; ++c) ALL for (uint32_t d = c; d < 4u; ++d) G[c][d] = from_lane(z, m++);
        float ss = 0.0f;
        ALL for (uint32_t c = 0; c < 4u; ++c) ss += G[c][c];
        const float ninv = rsqrtf(over<kWide>(ss) + kRmsEps);
        const float sg = sigm(fmaf(own_scale, z * ninv, own_base));               // lanes 0..7: pre, then post of the next site
        if (EN3_WHO == 0u && t >= 4u && t < 8u) tp<float>(LATE(s.s.post) + EN3_ROW(16u))[t - 4u] = fmaf(kHcMagnitude, sg, kHcEps);
        const float p = sg + kHcEps;
        ALL for (uint32_t c = 0; c < 4u; ++c) pre[c] = from_lane(p, c);
    }
    float ss = 0.0f;
    ALL for (uint32_t c = 0; c < 4u; ++c) ALL for (uint32_t d = c; d < 4u; ++d) ss = fmaf((d == c ? 1.0f : 2.0f) * pre[c] * pre[d], G[c][d], ss);
    const float inv2 = rsqrtf(over<kDim>(ss) + kRmsEps);
    const uint64_t streams = LATE(s.s.streams) + EN3_ROW(kWide * 4u), out = LATE(s.s.out) + EN3_ROW(kDim * 4u);
    ALL for (uint32_t i = 0; i < 3u; ++i) {
        const uint64_t at = (i * kCells + first) * 4ull;
        float cur = 0.0f;
        ALL for (uint32_t c = 0; c < 4u; ++c) {
            tp<float>(streams + c * kDim * 4ull + at)[lane] = x[c][i];
            cur = fmaf(x[c][i], pre[c], cur);
        }
        tp<float>(out + at)[lane] = cur * inv2 * nn[i];
    }
}

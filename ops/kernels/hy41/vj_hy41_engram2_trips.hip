// SPDX-License-Identifier: AGPL-3.0-only
// engram2 with fewer trips to memory one after the other: vj_hy41_site_en_mix_t and vj_hy41_site_engram_t do what vj_hy41_site_en_mix and vj_hy41_site_engram
// (vj_hy41_engram2.hip) do, same groups, arguments, operations and order of operations, so the same bits.
//   All arguments with one trip. All own values, the status word included, asked for at once in front of the first look at the peers' cells; the matrices are not read in
//   rounds behind them any more. A failure is a word per wave that all waves look at behind a barrier: no wave leaves before the last barrier it shares with others.
// No wait is new: product cells of three cards in the mix, the peers' lines and the sums of the 8 groups in the site, each with the limit of 0.2 s.
// Compile with -ffp-contract=off. Not for the emulator.
#define VJ_HY_EN2_HELPERS
#include "ops/kernels/hy41/vj_hy41_engram2.hip"
#define ALL _Pragma("unroll")
namespace {
typedef uint32_t S16 __attribute__((ext_vector_type(16)));
typedef uint32_t S8 __attribute__((ext_vector_type(8)));
typedef uint32_t S4 __attribute__((ext_vector_type(4)));
__device__ __forceinline__ En2MixKA mix_args() {
    static_assert(sizeof(En2MixKA) == 88u);
    struct { S16 a; S4 b; uint64_t c; } v;
    asm volatile("s_load_dwordx16 %0, %3, 0x0\n\ts_load_dwordx4 %1, %3, 0x40\n\ts_load_dwordx2 %2, %3, 0x50\n\ts_waitcnt lgkmcnt(0)"
                 : "=&s"(v.a), "=&s"(v.b), "=&s"(v.c) : "s"(__builtin_amdgcn_kernarg_segment_ptr()));
    En2MixKA k;
    __builtin_memcpy(&k, &v.a, 64); __builtin_memcpy(reinterpret_cast<char*>(&k) + 64, &v.b, 16); __builtin_memcpy(reinterpret_cast<char*>(&k) + 80, &v.c, 8);
    return k;
}
__device__ __forceinline__ En2SiteKA site_args() {
    static_assert(sizeof(En2SiteKA) == 176u);
    struct { S16 a, b; S8 c; S4 d; } v;
    asm volatile("s_load_dwordx16 %0, %4, 0x0\n\ts_load_dwordx16 %1, %4, 0x40\n\ts_load_dwordx8 %2, %4, 0x80\n\ts_load_dwordx4 %3, %4, 0xa0\n\ts_waitcnt lgkmcnt(0)"
                 : "=&s"(v.a), "=&s"(v.b), "=&s"(v.c), "=&s"(v.d) : "s"(__builtin_amdgcn_kernarg_segment_ptr()));
    En2SiteKA k;
    __builtin_memcpy(&k, &v.a, 64); __builtin_memcpy(reinterpret_cast<char*>(&k) + 64, &v.b, 64); __builtin_memcpy(reinterpret_cast<char*>(&k) + 128, &v.c, 32); __builtin_memcpy(reinterpret_cast<char*>(&k) + 160, &v.d, 16);
    return k;
}
// v / N, correctly rounded as the long division of the compiler: see vj_hy41_site_duo.hip and tests/test_hy41_div_const.cpp.
template <uint32_t N> __device__ __forceinline__ float over(float v) {
    constexpr float R = 1.0f / float(N);
    const float q = v * R;
    return fmaf(fmaf(-q, float(N), v), R, q);
}
}  // namespace

extern "C" __global__ __launch_bounds__(kSiteThreads, 1) HY_REGS(200) void vj_hy41_site_en_mix_t(const En2MixKA) {
    const En2MixKA a = mix_args();
    __shared__ float part[kSiteThreads][kEn2MixSums], half[2][64];
    __shared__ uint32_t bad[2];
    const uint32_t t = threadIdx.x, wave = HY_SAME(t >> 6), first = HY_SAME(blockIdx.x) * kSiteThreads, j = first + t;
    const uint32_t owner = en2_owner(HY_SAME(j >> 6));                       // the same for the wave
    const auto one = [&](uint64_t base, uint32_t c, uint32_t i) { return tp<const float>(base + (c * kDim + i * kEn2Cols + first) * 4ull)[t]; };
    float b[5][3], gm[3], gw[4][3], sc[4][3];
    simd::WideQ f[8][3];
    ALL for (uint32_t c = 0; c < 5u; ++c) ALL for (uint32_t i = 0; i < 3u; ++i) b[c][i] = one(a.kv_b, c, i);
    ALL for (uint32_t i = 0; i < 3u; ++i) gm[i] = one(a.gamma, 0u, i);
    ALL for (uint32_t c = 0; c < 4u; ++c) ALL for (uint32_t i = 0; i < 3u; ++i) gw[c][i] = one(a.gate, c, i), sc[c][i] = one(a.scale, c, i);
    ALL for (uint32_t m = 0; m < 8u; ++m) ALL for (uint32_t i = 0; i < 3u; ++i) f[m][i] = tp<const simd::WideQ>(a.fn + (m * kDim + i * kEn2Cols + first) * 16ull)[t];
    const uint32_t before = *tp<const volatile uint32_t>(a.status);          // an earlier exchange failed: do not wait again
    __builtin_amdgcn_sched_barrier(0);
    uint32_t wrong = HY_SAME(before);
    U4 u[5];
    ALL for (uint32_t c = 0; c < 5u; ++c) u[c].x = u[c].y = u[c].z = u[c].w = 0u;
    if (!wrong) wrong = __builtin_amdgcn_ballot_w64(!take5(owner == 0u ? a.box[0] : owner == 1u ? a.box[1] : a.box[2], j, a.tag, u)) != 0ull;
    if ((t & 63u) == 0u) bad[wave] = wrong;
    if (!wrong) {
        float K[4][3], T[4][3], s[3], own[kEn2H];
        float vv = 0.f;
        const float kv4[3] = {cell_float(u[4].x), cell_float(u[4].y), cell_float(u[4].z)};
        ALL for (uint32_t i = 0; i < 3u; ++i) {
            const float v = kv4[i] + b[4][i];
            vv += v * v;
            s[i] = v * gm[i];
        }
        own[kEn2VV] = vv;
        ALL for (uint32_t c = 0; c < 4u; ++c) {
            const float kv[3] = {cell_float(u[c].x), cell_float(u[c].y), cell_float(u[c].z)};
            float kk = 0.f;
            ALL for (uint32_t i = 0; i < 3u; ++i) {
                const float k = kv[i] + b[c][i];
                kk += k * k;
                K[c][i] = k * gw[c][i];
                T[c][i] = s[i] * sc[c][i];
            }
            own[kEn2KK + c] = kk;
            own[kEn2ST + c] = dot3(s, T[c]);
        }
        own[kEn2SS] = dot3(s, s);
        uint32_t n = kEn2TT;
        ALL for (uint32_t c = 0; c < 4u; ++c) ALL for (uint32_t d = c; d < 4u; ++d) own[n++] = dot3(T[c], T[d]);
        // Planes for the site: K' 0..11, t' 12..23, s' 24..26. Sent first, so that they arrive while the sums are made.
        ALL for (uint32_t p = 0; p < kEn2Planes; ++p) {
            float v[4];
            ALL for (uint32_t k = 0; k < 4u; ++k) {
                const uint32_t q = p * 4u + k;
                v[k] = q < 12u ? K[q / 3u % 4u][q % 3u] : q < 24u ? T[(q - 12u) / 3u % 4u][q % 3u] : q < 27u ? s[q % 3u] : 0.f;
            }
            const simd::WideQ q = {simd::bits(v[0]), simd::bits(v[1]), simd::bits(v[2]), simd::bits(v[3])};
            tp<simd::WideQ>(a.mix + (uint64_t(p) * kEn2Cols + first) * 16ull)[t] = q;
        }
        ALL for (uint32_t q = 0; q < kEn2H; ++q) part[t][q] = own[q];
        ALL for (uint32_t m = 0; m < 8u; ++m) {
            float F[4] = {0.f, 0.f, 0.f, 0.f}, H = 0.f;
            ALL for (uint32_t i = 0; i < 3u; ++i) {
                const float v[4] = {simd::flt(f[m][i].x), simd::flt(f[m][i].y), simd::flt(f[m][i].z), simd::flt(f[m][i].w)};
                ALL for (uint32_t c = 0; c < 4u; ++c) F[c] += v[c] * s[i], H += v[c] * T[c][i];
            }
            part[t][kEn2H + m] = H;
            ALL for (uint32_t c = 0; c < 4u; ++c) part[t][kEn2F + m * 4u + c] = F[c];
        }
        wave_wrote();                                        // a wave adds up its own 64 rows: no barrier
        const uint32_t v = t & 63u;
        float sum = 0.f;
        if (v < kEn2MixSums) {
#pragma unroll 8
            for (uint32_t i = 0; i < 64u; ++i) sum += part[wave * 64u + i][v];
        }
        half[wave][v] = sum;
    }
    __syncthreads();
    if (HY_SAME(bad[0] | bad[1])) { if (t == 0u) *GP(uint32_t, a.status) = 1u; return; }
    if (t < kEn2MixSums) tp<float>(a.mix + kEn2SumsAt + uint64_t(HY_SAME(blockIdx.x)) * kEn2MixSums * 4u)[t] = half[0][t] + half[1][t];
}

// Groups 0..7 mix, 8..11 only send this card's partial. Team 1 loads half of the matrices and the sums of the mix.
extern "C" __global__ __launch_bounds__(2u * kSiteThreads, 1) HY_REGS(160) void vj_hy41_site_engram_t(const En2SiteKA) {
    const En2SiteKA ka = site_args();
    const SiteKA& k = ka.s;
    const HcSiteKA& a = k.s;
    __shared__ float part[kSiteThreads][kEn2MixSums], sum[4][64], all[kSiteGroups][kEn2SiteCells * 3u], tot[64], mix[64];
    __shared__ float fold[24][kSiteThreads], ng[3][kSiteThreads], set[10], post_of[4];
    __shared__ uint32_t bad[4];
    // The boxes, picked field by field: an index into the arguments would put them on the stack.
    const uint32_t who = HY_SAME(blockIdx.x), me = a.ex.card, tag = a.ex.tag;
    const uint64_t tx0 = me == 0u ? a.ex.tx[1] : a.ex.tx[0], tx1 = me == 2u ? a.ex.tx[1] : a.ex.tx[2], rx0 = me == 0u ? a.ex.rx[1] : a.ex.rx[0], rx1 = me == 2u ? a.ex.rx[1] : a.ex.rx[2];
    if (who >= kSiteGroups) {
        const uint32_t from = (who - kSiteGroups) * 2u * kSiteThreads;
        const uint32_t lane = threadIdx.x & 63u, column = from + (threadIdx.x & ~63u), quarter = lane & 3u, n = (lane >> 2) * 3u + quarter;
        const bool sends = lane < kSiteLineLanes, more = sends && quarter < 3u && n < kSiteLineRest;
        float v[4];
#pragma unroll
        for (uint32_t i = 0; i < 3u; ++i) v[i] = tp<const float>(a.partial + (i * kCells + column) * 4ull)[lane];
        v[3] = tp<const float>(a.partial)[more ? n % 3u * kCells + column + kSiteLineLanes + n / 3u : 0u];
        const U4 mine = make_quarter(quarter, v[0], v[1], v[2], more ? v[3] : 0.0f, tag);
        if (sends) {
            const uint64_t at = kSiteLineAt + uint64_t(column / 64u * kSiteWaveLines) * kLineBytes + lane * 16ull;
            put_cell(tx0 + at, mine);
            put_cell(tx1 + at, mine);
        }
        return;
    }
    const uint32_t t = threadIdx.x % kSiteThreads, wave = HY_SAME(threadIdx.x >> 6), team = wave >> 1, first = who * kSiteThreads;
    float x[4][3], y[3] = {0.f, 0.f, 0.f}, g[3] = {0.f, 0.f, 0.f}, nn[3], post[4], K[4][3], T[4][3], s[3], own_scale = 0.0f, own_base = 0.0f, sums[kEn2MixGroups];
    simd::WideQ f[4][3], w[kEn2Planes];
    // Everything of the card itself, asked for at once.
    ALL for (uint32_t c = 0; c < 4u; ++c) post[c] = GP(const float, a.post)[c];
    ALL for (uint32_t i = 0; i < 3u; ++i) ALL for (uint32_t c = 0; c < 4u; ++c) x[c][i] = tp<const float>(a.streams + (c * kDim + i * kCells + first) * 4ull)[t];
    const uint64_t fn = a.fn + (team * 4u * kDim + first) * 16ull;
    ALL for (uint32_t m = 0; m < 4u; ++m) ALL for (uint32_t i = 0; i < 3u; ++i) f[m][i] = tp<const simd::WideQ>(fn + (m * kDim + i * kCells) * 16ull)[t];
    const uint32_t before = *tp<const volatile uint32_t>(a.ex.status);        // an earlier exchange failed: do not wait again
    if (team == 0u) {
        ALL for (uint32_t i = 0; i < 3u; ++i) {
            const uint64_t at = (i * kCells + first) * 4ull;
            y[i] = tp<const float>(a.partial + at)[t];
            g[i] = tp<const float>(a.post_norm + at)[t];
            nn[i] = tp<const float>(a.next_norm + at)[t];
        }
        ALL for (uint32_t p = 0; p < kEn2Planes; ++p) w[p] = tp<const simd::WideQ>(ka.mix + (uint64_t(p) * kEn2Cols + first) * 16ull)[t];
        own_scale = tp<const float>(a.scale)[t & 1u], own_base = tp<const float>(a.base)[(t - 2u) & 7u];   // two loads, no branch over the lanes
    } else {                                                 // the mix has ended: plain numbers
        const auto p = tp<const float>(ka.mix + kEn2SumsAt);
        ALL for (uint32_t q = 0; q < kEn2MixGroups; ++q) sums[q] = p[q * kEn2MixSums + (t < kEn2MixSums ? t : 0u)];
    }
    __builtin_amdgcn_sched_barrier(0);
    float* own = part[t];
    ALL for (uint32_t r = 0; r < 4u; ++r) {
        const uint32_t m = team * 4u + r;
        float sa = 0.0f;
        ALL for (uint32_t i = 0; i < 3u; ++i) {
            const float v[4] = {simd::flt(f[r][i].x), simd::flt(f[r][i].y), simd::flt(f[r][i].z), simd::flt(f[r][i].w)};
            float q = 0.0f;
            ALL for (uint32_t c = 0; c < 4u; ++c) sa += v[c] * x[c][i], q += v[c] * post[c];
            fold[m * 3u + i][t] = q;
        }
        own[m] = sa;
    }
    if (team == 0u) {
        ALL for (uint32_t i = 0; i < 3u; ++i) ng[i][t] = nn[i];
        const auto at = [&](uint32_t n) { const simd::WideQ& q = w[n / 4u]; const uint32_t e = n % 4u; return simd::flt(e == 0u ? q.x : e == 1u ? q.y : e == 2u ? q.z : q.w); };
        ALL for (uint32_t i = 0; i < 3u; ++i) {
            s[i] = at(24u + i);
            ALL for (uint32_t c = 0; c < 4u; ++c) K[c][i] = at(3u * c + i), T[c][i] = at(12u + 3u * c + i);
        }
        uint32_t n = 16u, e = 40u;
        ALL for (uint32_t c = 0; c < 4u; ++c) {
            own[32u + c] = dot3(x[c], K[c]);
            own[36u + c] = dot3(x[c], s);
            ALL for (uint32_t d = c; d < 4u; ++d) {
                own[n++] = dot3(x[c], x[d]);
                own[e++] = c == d ? dot3(x[c], T[c]) : dot3(x[c], T[d]) + dot3(x[d], T[c]);
            }
        }
        own[59] = 0.0f;
        if (t < 4u) post_of[t] = post[t & 3u];
        if (t < 10u) set[t] = t < 2u ? own_scale : own_base;
    } else if (t < kEn2MixSums) {
        float z = 0.0f;
        ALL for (uint32_t q = 0; q < kEn2MixGroups; ++q) z += sums[q];
        mix[t] = z;
    }
    uint32_t wrong = HY_SAME(before);
    if ((t & 63u) == 0u) bad[wave] = wrong;
    __syncthreads();                                         // team 0 needs the folds of team 1
    if (HY_SAME(bad[0] | bad[1] | bad[2] | bad[3])) return;
    __syncthreads();
    if (team == 0u) {
        U4 u, v;
        const uint32_t lane = t & 63u, quarter = lane & 3u;
        const bool want = lane < kSiteLineLanes;
        const uint64_t line = kSiteLineAt + uint64_t(first / 64u + (t >> 6)) * (kSiteWaveLines * kLineBytes) + lane % kSiteLineLanes * 16ull;
        if (!take_lines(rx0 + line, rx1 + line, quarter, tag, want, u, v)) bad[wave] = 1u;
        float o0[3] = {cell_float(u.x), cell_float(u.y), cell_float(u.z)}, o1[3] = {cell_float(v.x), cell_float(v.y), cell_float(v.z)};
        const uint32_t e = (lane >> 2) * 3u + quarter;
        float* rest = &all[0][0] + (t >> 6) * 2u * kSiteLineRest;
        if (want && quarter < 3u && e < kSiteLineRest) rest[e] = cell_float(u.w), rest[kSiteLineRest + e] = cell_float(v.w);
        wave_wrote();
#pragma unroll
        for (uint32_t i = 0; i < 3u; ++i) if (!want) o0[i] = rest[(lane - kSiteLineLanes) * 3u + i], o1[i] = rest[kSiteLineRest + (lane - kSiteLineLanes) * 3u + i];
#pragma unroll
        for (uint32_t i = 0; i < 3u; ++i)        // card order, so all cards get the same bits
            y[i] = me == 0u ? (y[i] + o0[i]) + o1[i] : me == 1u ? (o0[i] + y[i]) + o1[i] : (o0[i] + o1[i]) + y[i];
        float yg[3];
#pragma unroll
        for (uint32_t i = 0; i < 3u; ++i) yg[i] = y[i] * g[i];
#pragma unroll
        for (uint32_t m = 0; m < 8u; ++m) own[8u + m] = fold[m * 3u][t] * yg[0] + fold[m * 3u + 1u][t] * yg[1] + fold[m * 3u + 2u][t] * yg[2];
#pragma unroll
        for (uint32_t c = 0; c < 4u; ++c) own[26u + c] = dot3(x[c], yg), own[50u + c] = dot3(yg, K[c]), own[54u + c] = dot3(yg, T[c]);
        own[30] = dot3(yg, yg);
        own[31] = dot3(y, y);
        own[58] = dot3(yg, s);
    }
    __syncthreads();
    if (HY_SAME(bad[0] | bad[1] | bad[2] | bad[3])) { if (threadIdx.x == 0u) *GP(uint32_t, a.ex.status) = 1u; return; }
    {
        const uint32_t v = threadIdx.x & 63u, q = threadIdx.x >> 6;
        float z = 0.0f;
        if (v < kEn2MixSums) {
#pragma unroll 8
            for (uint32_t i = 0; i < 32u; ++i) z += part[q * 32u + i][v];
        }
        sum[q][v] = z;
    }
    __syncthreads();
    if (threadIdx.x < kEn2SiteCells) {
        float z[3];
#pragma unroll
        for (uint32_t i = 0; i < 3u; ++i) z[i] = ((sum[0][t * 3u + i] + sum[1][t * 3u + i]) + sum[2][t * 3u + i]) + sum[3][t * 3u + i];
        put_cell(k.sync + (uint64_t(who) * kEn2SiteCells + t) * 16u, make_cell(z[0], z[1], z[2], k.tag));
    }
    if (threadIdx.x < kSiteGroups * kEn2SiteCells) {
        U4 u, v;
        const uint64_t at = k.sync + threadIdx.x * 16ull;
        if (!take_cells(at, at, k.tag, u, v)) bad[wave] = 1u;
        float* o = &all[0][0] + threadIdx.x * 3u;
        o[0] = cell_float(u.x), o[1] = cell_float(u.y), o[2] = cell_float(u.z);
    }
    __syncthreads();
    if (HY_SAME(bad[0] | bad[1] | bad[2] | bad[3])) { if (threadIdx.x == 0u) *GP(uint32_t, a.ex.status) = 1u; return; }
    if (threadIdx.x < 60u) {
        float z = 0.0f;
#pragma unroll
        for (uint32_t q = 0; q < kSiteGroups; ++q) z += all[q][threadIdx.x];
        tot[threadIdx.x] = z;
    }
    __syncthreads();
    if (team != 0u) return;
    const float *scale = set, *base = set + 2;
    const float inv = rsqrtf(over<kDim>(tot[31]) + kRmsEps), iv = rsqrtf(over<kDim>(mix[kEn2VV]) + kEngramEps), Y = tot[30], Ys = tot[58];
    const uint32_t lane = t & 63u;
    float h[4], G[4][4], pre[4], ss = 0.0f;
    {   // gates of the Engram update, one per lane
        const uint32_t c = lane & 3u;
        const uint32_t cc = c == 0u ? 16u : c == 1u ? 20u : c == 2u ? 23u : 25u;           // <x_c, x_c>
        const float w = inv * post_of[c];
        const float sx = tot[cc] + 2.0f * w * tot[26u + c] + w * w * Y, dk = tot[32u + c] + w * tot[50u + c];
        const float ik = rsqrtf(over<kDim>(mix[kEn2KK + c]) + kEngramEps);
        const float d = dk * ik * rsqrtf(over<kDim>(sx) + kEngramEps) * rsqrtf(float(kDim));
        const float r = sqrtf(fmaxf(fabsf(d), 1e-6f));
        const float one = iv * (1.f / (1.f + expf(d < 0.f ? r : -r)));
#pragma unroll
        for (uint32_t i = 0; i < 4u; ++i) h[i] = from_lane(one, i);
    }
    {   // <x''_c, x''_d>: lane 0..9 = 00 01 02 03 11 12 13 22 23 33, others repeat them
        const uint32_t p = lane & 15u, n = p < 10u ? p : 0u, c = p < 10u ? 0x3221110000ull >> (4u * p) & 3u : 0u, d = p < 10u ? 0x3323213210ull >> (4u * p) & 3u : 0u;
        const float wc = inv * post_of[c], wd = inv * post_of[d];
        const float hc = c == 0u ? h[0] : c == 1u ? h[1] : c == 2u ? h[2] : h[3], hd = d == 0u ? h[0] : d == 1u ? h[1] : d == 2u ? h[2] : h[3];
        const float close = tot[16u + n] + (wd * tot[26u + c] + wc * tot[26u + d]) + wc * wd * Y;
        const float xt = (c == d ? 2.0f : 1.0f) * tot[40u + n];                              // <x_c, t'_d> + <x_d, t'_c>
        const float cross = (hd * tot[36u + c] + hc * tot[36u + d]) + iv * xt + (wc * hd + wd * hc) * Ys + iv * (wc * tot[54u + d] + wd * tot[54u + c]);
        const float engram = hc * hd * mix[kEn2SS] + iv * (hc * mix[kEn2ST + d] + hd * mix[kEn2ST + c]) + iv * iv * mix[kEn2TT + n];
        const float one = close + (cross + engram);
        uint32_t m = 0u;
#pragma unroll
        for (uint32_t i = 0; i < 4u; ++i)
#pragma unroll
            for (uint32_t j = i; j < 4u; ++j) G[i][j] = from_lane(one, m++);
    }
#pragma unroll
    for (uint32_t c = 0; c < 4u; ++c) ss += G[c][c];
    const float ninv = rsqrtf(over<kWide>(ss) + kRmsEps);
    ss = 0.0f;
    {
        const uint32_t q = t & 7u, n = q >> 2;
        float f = tot[q] + inv * tot[8u + q];
        f += ((h[0] * mix[kEn2F + q * 4u] + h[1] * mix[kEn2F + q * 4u + 1u]) + h[2] * mix[kEn2F + q * 4u + 2u]) + h[3] * mix[kEn2F + q * 4u + 3u] + iv * mix[kEn2H + q];
        const float sg = sigm(f * ninv * scale[n] + base[q]);
        if (who == 0u && t >= 4u && t < 8u) tp<float>(a.post)[t - 4u] = sg * kHcMagnitude + kHcEps;
        const float one = sg + kHcEps;
#pragma unroll
        for (uint32_t c = 0; c < 4u; ++c) pre[c] = from_lane(one, c);
    }
#pragma unroll
    for (uint32_t c = 0; c < 4u; ++c)
#pragma unroll
        for (uint32_t d = c; d < 4u; ++d) ss += (d == c ? 1.0f : 2.0f) * pre[c] * pre[d] * G[c][d];
    const float inv2 = rsqrtf(over<kDim>(ss) + kRmsEps);
#pragma unroll
    for (uint32_t i = 0; i < 3u; ++i) {
        const uint64_t at = (i * kCells + first) * 4ull;
        const float z = y[i] * inv * g[i];
        float cur = 0.0f;
#pragma unroll
        for (uint32_t c = 0; c < 4u; ++c) {
            const float v = (x[c][i] + z * post[c]) + (s[i] * h[c] + iv * T[c][i]);
            tp<float>(a.streams + c * kDim * 4ull + at)[t] = v;
            cur += v * pre[c];
        }
        tp<float>(a.out + at)[t] = cur * inv2 * ng[i][t];
        __builtin_amdgcn_sched_barrier(0);
    }
}

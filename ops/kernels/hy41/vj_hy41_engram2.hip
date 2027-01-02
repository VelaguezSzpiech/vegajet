// SPDX-License-Identifier: AGPL-3.0-only
// The Engram layers in three launches, see core/hy41_engram2_abi.hpp. Build with -ffp-contract=off.
//
// With yg = y * post_norm, w_c = inv * post_c, K'_c = (kv_c + b_c) * gate_c, s' = (kv_4 + b_4) * gamma, t'_c = s' * scale_c, iv = 1 / rms(kv_4 + b_4):
//   x'_c  = x_c + w_c yg                         (close)
//   g_c   = gate of <x'_c, K'_c> / (rms k_c, rms x'_c)
//   x''_c = x'_c + h_c s' + iv t'_c, h_c = iv g_c   (engram)
//   out   = norm(sum_c pre_c x''_c), pre and post from fn . x''   (attention site)
// Everything in front of the last line follows from sums over x, yg, K', s', t', so the groups meet once.
#include "ops/kernels/hy41/vj_hy41_q8s_loop.hiph"
#ifdef HY41_EMU
#include "tests/hy41_emu_amd.hpp"
#define GP(T, v) reinterpret_cast<T*>(v)
#define HY_SAME(v) (v)
#define HY_REGS(n)
#else
#include "ops/kernels/vj_global_ptr.hiph"
#define GP(T, v) VJ_GLOBAL_PTR(T, v)
#define HY_SAME(v) __builtin_amdgcn_readfirstlane(v)
#define HY_REGS(n) __attribute__((amdgpu_num_vgpr(n)))
#endif
#include "core/hy41_engram2_abi.hpp"
#include "ops/kernels/hy41/vj_hy41_lines.hiph"
using namespace vegajet::hy41;

namespace {
// q8s::record with the place of the next activations given: the records of one wave are not neighbours here.
template <class F>
__device__ __forceinline__ float en2_record(const q8s::Rec& r, q8s::X32& x, q8s::C<float> xp, q8s::C<float> xn, float v, F next) {
    const uint4 q0 = r.q[0], q1 = r.q[1], q2 = r.q[2], q3 = r.q[3];
    const uint32_t s = r.s;
    float d = q8s::dot16(q0, x.a, 0.f);
    __builtin_amdgcn_sched_barrier(0);
    q8s::X32 y = q8s::load_x32(xp + 32);
    next(0u);
    __builtin_amdgcn_sched_barrier(0);
    d = q8s::dot16(q1, x.b, d);
    v = q8s::scaled(d, s, 0u, v);
    __builtin_amdgcn_sched_barrier(0);
    next(1u);
    __builtin_amdgcn_sched_barrier(0);
    d = q8s::dot16(q2, y.a, 0.f);
    __builtin_amdgcn_sched_barrier(0);
    x = q8s::load_x32(xn);
    next(2u);
    __builtin_amdgcn_sched_barrier(0);
    d = q8s::dot16(q3, y.b, d);
    v = q8s::scaled(d, s, 1u, v);
    __builtin_amdgcn_sched_barrier(0);
    next(3u);
    next(4u);
    __builtin_amdgcn_sched_barrier(0);
    return v;
}
#ifdef HY41_EMU
__device__ __forceinline__ float from_lane(float v, uint32_t lane) { return __shfl_xor(v, (threadIdx.x & 63u) ^ lane, 64); }
#else
__device__ __forceinline__ float from_lane(float v, uint32_t lane) { return __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, v), int(lane))); }
#endif
__device__ __forceinline__ float sigm(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float dot3(const float* a, const float* b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
// Five cells of one lane, asked for together; as take_cells.
__device__ __forceinline__ bool take5(uint64_t box, uint32_t j, uint32_t tag, U4* u) {
#ifdef HY41_EMU
    bool ok = true;
    for (uint32_t c = 0; c < 5u; ++c) u[c] = reinterpret_cast<const U4*>(box)[c * kEn2Cols + j], ok = ok && cell_valid(u[c], tag);
    return ok;
#else
    const uint64_t start = __builtin_amdgcn_s_memrealtime();
    uint64_t at[5];
#pragma unroll
    for (uint32_t c = 0; c < 5u; ++c) at[c] = box + (c * kEn2Cols + j) * 16ull;
    for (;;) {
        asm volatile("global_load_dwordx4 %0, %5, off glc slc\n\tglobal_load_dwordx4 %1, %6, off glc slc\n\tglobal_load_dwordx4 %2, %7, off glc slc\n\t"
                     "global_load_dwordx4 %3, %8, off glc slc\n\tglobal_load_dwordx4 %4, %9, off glc slc\n\ts_waitcnt vmcnt(0)"
                     : "=&v"(u[0]), "=&v"(u[1]), "=&v"(u[2]), "=&v"(u[3]), "=&v"(u[4]) : "v"(at[0]), "v"(at[1]), "v"(at[2]), "v"(at[3]), "v"(at[4]) : "memory");
        bool ok = true;
#pragma unroll
        for (uint32_t c = 0; c < 5u; ++c) ok = ok & cell_valid(u[c], tag);
        if (ok) return true;
        if (__builtin_amdgcn_s_memrealtime() - start > 5000000ull) return false;
    }
#endif
}
}  // namespace

#ifndef VJ_HY_EN2_HELPERS                          // vj_hy41_engram2_trips.hip takes only what stands above
// Group (unit u, cell plane c): matrix tiles 16 (3 c + i) + u, i = 0..2. Wave p sums the records 3 p .. 3 p + 2 of each, as vj_hy41_q8s_one_l8 does: same bits.
extern "C" __global__ __launch_bounds__(kEn2Waves * 64u) HY_REGS(84) void vj_hy41_site_en_kv(const En2KvKA a) {
    __shared__ float part[3][kEn2Waves * 64u];
    const uint32_t g = q8s::uniform(blockIdx.x), c = g % 5u, unit = en2_first(a.card) + g / 5u;
    const uint32_t lane = threadIdx.x & 63u, wave = q8s::uniform(threadIdx.x >> 6);
    constexpr uint32_t kOwn = kEn2Recs / kEn2Waves;
    static_assert(kOwn == 3u);
    constexpr uint64_t kTile = uint64_t(kEn2Recs) * kQ8sRec;
    constexpr uint64_t kNext = uint64_t(kEn2Units) * kTile;                                 // the same record of tile i + 1
    uint64_t w = a.w + (3u * c * kEn2Units + unit) * kTile + wave * kOwn * kQ8sRec;
    q8s::C<float> x0 = q8s::cp(a.x + wave * kOwn * 256ull);
    q8s::X32 xs = q8s::load_x32(x0);
    __builtin_amdgcn_sched_barrier(0);
    q8s::Rec r[kOwn];
#pragma unroll
    for (uint32_t k = 0; k < kOwn; ++k) r[k] = q8s::load_rec(w + k * kQ8sRec);
    __builtin_amdgcn_sched_barrier(0);
    // Three records on their way at a time; a record's registers take the same record of the next tile. The last tile has code of its own: no load for nothing.
    uint32_t i = 0;
#pragma nounroll
    for (; i < 2u; ++i) {
        float v = 0.f;
        w += kNext;
#pragma unroll
        for (uint32_t k = 0; k < kOwn; ++k)
            v = en2_record(r[k], xs, x0 + 64u * k, x0 + 64u * ((k + 1u) % kOwn), v, [&](uint32_t p) { q8s::refill(r[k], w + k * kQ8sRec, p); });
        part[i][threadIdx.x] = v;
    }
    {
        float v = 0.f;
#pragma unroll
        for (uint32_t k = 0; k < kOwn; ++k) v = en2_record(r[k], xs, x0 + 64u * k, x0 + 64u * ((k + 1u) % kOwn), v, [](uint32_t) {});
        part[2][threadIdx.x] = v;
    }
    __syncthreads();
    if (wave != 0u) return;
    float s[3];
#pragma unroll
    for (uint32_t i = 0; i < 3u; ++i) {
        s[i] = part[i][lane];
#pragma unroll
        for (uint32_t j = 1u; j < kEn2Waves; ++j) s[i] += part[i][j * 64u + lane];
    }
    const U4 cell = make_cell(s[0], s[1], s[2], a.tag);
    const uint64_t at = (c * kEn2Cols + unit * 64u + lane) * 16ull;
    const uint32_t p0 = a.card == 0u ? 1u : 0u, p1 = a.card == 2u ? 1u : 2u;
    put_cell(a.own + at, cell);
    put_cell(a.tx[p0] + at, cell);
    put_cell(a.tx[p1] + at, cell);
}

extern "C" __global__ __launch_bounds__(kSiteThreads) HY_REGS(84) void vj_hy41_site_en_mix(const En2MixKA a) {
    __shared__ float part[kSiteThreads][kEn2MixSums], half[2][64];
    __shared__ uint32_t failed;
    const uint32_t t = threadIdx.x, first = blockIdx.x * kSiteThreads, j = first + t;
    const uint32_t owner = en2_owner(HY_SAME(j >> 6));                       // the same for the wave
    if (t == 0u) failed = *tp<const volatile uint32_t>(a.status);
    __syncthreads();
    if (HY_SAME(failed)) return;                                           // an earlier exchange failed: do not wait again
    __syncthreads();
    U4 u[5];
    if (!take5(a.box[owner], j, a.tag, u)) failed = 1u;
    float K[4][3], T[4][3], s[3], own[kEn2H];
    float vv = 0.f;
    const float kv4[3] = {cell_float(u[4].x), cell_float(u[4].y), cell_float(u[4].z)};
#pragma unroll
    for (uint32_t i = 0; i < 3u; ++i) {
        const uint64_t at = (i * kEn2Cols + first) * 4ull;
        const float v = kv4[i] + tp<const float>(a.kv_b + 4ull * kDim * 4u + at)[t];
        vv += v * v;
        s[i] = v * tp<const float>(a.gamma + at)[t];
    }
    own[kEn2VV] = vv;
#pragma unroll
    for (uint32_t c = 0; c < 4u; ++c) {
        const float kv[3] = {cell_float(u[c].x), cell_float(u[c].y), cell_float(u[c].z)};
        float kk = 0.f;
#pragma unroll
        for (uint32_t i = 0; i < 3u; ++i) {
            const uint64_t at = (c * kDim + i * kEn2Cols + first) * 4ull;
            const float k = kv[i] + tp<const float>(a.kv_b + at)[t];
            kk += k * k;
            K[c][i] = k * tp<const float>(a.gate + at)[t];
            T[c][i] = s[i] * tp<const float>(a.scale + at)[t];
        }
        own[kEn2KK + c] = kk;
        own[kEn2ST + c] = dot3(s, T[c]);
    }
    own[kEn2SS] = dot3(s, s);
    uint32_t n = kEn2TT;
#pragma unroll
    for (uint32_t c = 0; c < 4u; ++c)
#pragma unroll
        for (uint32_t d = c; d < 4u; ++d) own[n++] = dot3(T[c], T[d]);
#pragma unroll
    for (uint32_t f = 0; f < kEn2H; ++f) part[t][f] = own[f];
    // Planes for the site: K' 0..11, t' 12..23, s' 24..26.
#pragma unroll
    for (uint32_t p = 0; p < kEn2Planes; ++p) {
        float v[4];
#pragma unroll
        for (uint32_t k = 0; k < 4u; ++k) {
            const uint32_t f = p * 4u + k;
            v[k] = f < 12u ? K[f / 3u % 4u][f % 3u] : f < 24u ? T[(f - 12u) / 3u % 4u][f % 3u] : f < 27u ? s[f % 3u] : 0.f;
        }
        const simd::WideQ q = {simd::bits(v[0]), simd::bits(v[1]), simd::bits(v[2]), simd::bits(v[3])};
        tp<simd::WideQ>(a.mix + (uint64_t(p) * kEn2Cols + first) * 16ull)[t] = q;
    }
#pragma nounroll
    for (uint32_t m = 0; m < 8u; m += 2u) {
        simd::WideQ f[2][3];
        const auto fn = tp<const simd::WideQ>(a.fn + (m * kDim + first) * 16ull);
#pragma unroll
        for (uint32_t r = 0; r < 2u; ++r)
#pragma unroll
            for (uint32_t i = 0; i < 3u; ++i) f[r][i] = fn[r * kDim + i * kEn2Cols + t];
#pragma unroll
        for (uint32_t r = 0; r < 2u; ++r) {
            float F[4] = {0.f, 0.f, 0.f, 0.f}, H = 0.f;
#pragma unroll
            for (uint32_t i = 0; i < 3u; ++i) {
                const float v[4] = {simd::flt(f[r][i].x), simd::flt(f[r][i].y), simd::flt(f[r][i].z), simd::flt(f[r][i].w)};
#pragma unroll
                for (uint32_t c = 0; c < 4u; ++c) F[c] += v[c] * s[i], H += v[c] * T[c][i];
            }
            part[t][kEn2H + m + r] = H;
#pragma unroll
            for (uint32_t c = 0; c < 4u; ++c) part[t][kEn2F + (m + r) * 4u + c] = F[c];
        }
    }
    __syncthreads();
    if (HY_SAME(failed)) { if (t == 0u) *GP(uint32_t, a.status) = 1u; return; }
    const uint32_t v = t & 63u, q = t >> 6;
    float sum = 0.f;
    if (v < kEn2MixSums) {
#pragma unroll 8
        for (uint32_t i = 0; i < 64u; ++i) sum += part[q * 64u + i][v];
    }
    half[q][v] = sum;
    __syncthreads();
    if (t < kEn2MixSums) tp<float>(a.mix + kEn2SumsAt + uint64_t(blockIdx.x) * kEn2MixSums * 4u)[t] = half[0][t] + half[1][t];
}

// Groups 0..7 mix, 8..11 only send this card's partial (see vj_hy41_site.hip for why they are apart). Team 1 loads half of the matrices and the sums of the mix.
extern "C" __global__ __launch_bounds__(2u * kSiteThreads) HY_REGS(84) void vj_hy41_site_engram(const En2SiteKA ka) {
    const SiteKA& k = ka.s;
    const HcSiteKA& a = k.s;
    __shared__ float part[kSiteThreads][kEn2MixSums], sum[4][64], all[kSiteGroups][kEn2SiteCells * 3u], tot[64], mix[64];
    __shared__ float fold[24][kSiteThreads], ng[3][kSiteThreads], set[10], post_of[4];
    __shared__ uint32_t failed;
    const uint32_t who = blockIdx.x, me = a.ex.card, p0 = me == 0u ? 1u : 0u, p1 = me == 2u ? 1u : 2u, tag = a.ex.tag;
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
            put_cell(a.ex.tx[p0] + at, mine);
            put_cell(a.ex.tx[p1] + at, mine);
        }
        return;
    }
    const uint32_t t = threadIdx.x % kSiteThreads, team = HY_SAME(threadIdx.x / kSiteThreads), first = who * kSiteThreads;
    float x[4][3], y[3] = {0.f, 0.f, 0.f}, g[3] = {0.f, 0.f, 0.f}, post[4], K[4][3], T[4][3], s[3];
    if (team == 0u) {
#pragma unroll
        for (uint32_t i = 0; i < 3u; ++i) y[i] = tp<const float>(a.partial + (i * kCells + first) * 4ull)[t];
    }
#pragma unroll
    for (uint32_t i = 0; i < 3u; ++i)
#pragma unroll
        for (uint32_t c = 0; c < 4u; ++c) x[c][i] = tp<const float>(a.streams + (c * kDim + i * kCells + first) * 4ull)[t];
#pragma unroll
    for (uint32_t c = 0; c < 4u; ++c) post[c] = GP(const float, a.post)[c];
    float* own = part[t];
#pragma nounroll
    for (uint32_t m = team * 4u, end = m + 4u; m < end; m += 2u) {
        const auto f = tp<const simd::WideQ>(a.fn + (m * kDim + first) * 16ull);
        simd::WideQ v[2][3];
#pragma unroll
        for (uint32_t r = 0; r < 2u; ++r)
#pragma unroll
            for (uint32_t i = 0; i < 3u; ++i) v[r][i] = f[r * kDim + i * kCells + t];
#pragma unroll
        for (uint32_t r = 0; r < 2u; ++r) {
            float sa = 0.0f;
#pragma unroll
            for (uint32_t i = 0; i < 3u; ++i) {
                const float w[4] = {simd::flt(v[r][i].x), simd::flt(v[r][i].y), simd::flt(v[r][i].z), simd::flt(v[r][i].w)};
                float q = 0.0f;
#pragma unroll
                for (uint32_t c = 0; c < 4u; ++c) sa += w[c] * x[c][i], q += w[c] * post[c];
                fold[(m + r) * 3u + i][t] = q;
            }
            own[m + r] = sa;
        }
    }
    if (team == 0u) {
#pragma unroll
        for (uint32_t i = 0; i < 3u; ++i) {
            const uint64_t at = (i * kCells + first) * 4ull;
            g[i] = tp<const float>(a.post_norm + at)[t];
            ng[i][t] = tp<const float>(a.next_norm + at)[t];
        }
        simd::WideQ w[kEn2Planes];
#pragma unroll
        for (uint32_t p = 0; p < kEn2Planes; ++p) w[p] = tp<const simd::WideQ>(ka.mix + (uint64_t(p) * kEn2Cols + first) * 16ull)[t];
        const auto at = [&](uint32_t f) { const simd::WideQ& q = w[f / 4u]; const uint32_t n = f % 4u; return simd::flt(n == 0u ? q.x : n == 1u ? q.y : n == 2u ? q.z : q.w); };
#pragma unroll
        for (uint32_t i = 0; i < 3u; ++i) {
            s[i] = at(24u + i);
#pragma unroll
            for (uint32_t c = 0; c < 4u; ++c) K[c][i] = at(3u * c + i), T[c][i] = at(12u + 3u * c + i);
        }
        uint32_t n = 16u, e = 40u;
#pragma unroll
        for (uint32_t c = 0; c < 4u; ++c) {
            own[32u + c] = dot3(x[c], K[c]);
            own[36u + c] = dot3(x[c], s);
#pragma unroll
            for (uint32_t d = c; d < 4u; ++d) {
                own[n++] = dot3(x[c], x[d]);
                own[e++] = c == d ? dot3(x[c], T[c]) : dot3(x[c], T[d]) + dot3(x[d], T[c]);
            }
        }
        own[59] = 0.0f;
        if (t < 4u) post_of[t] = post[t & 3u];
        if (t < 10u) set[t] = *tp<const float>(t < 2u ? a.scale + t * 4ull : a.base + (t - 2u) * 4ull);
    } else if (t < kEn2MixSums) {                                         // the mix has ended: plain numbers
        const auto p = tp<const float>(ka.mix + kEn2SumsAt);
        float v[kEn2MixGroups], z = 0.0f;
#pragma unroll
        for (uint32_t q = 0; q < kEn2MixGroups; ++q) v[q] = p[q * kEn2MixSums + t];
#pragma unroll
        for (uint32_t q = 0; q < kEn2MixGroups; ++q) z += v[q];
        mix[t] = z;
    }
    if (threadIdx.x == 0u) failed = *tp<const volatile uint32_t>(a.ex.status);
    __syncthreads();
    if (HY_SAME(failed)) return;                          // an earlier exchange failed: do not wait again
    __syncthreads();
    if (team == 0u) {
        U4 u, v;
        const uint32_t lane = t & 63u, quarter = lane & 3u;
        const bool want = lane < kSiteLineLanes;
        const uint64_t line = kSiteLineAt + uint64_t(first / 64u + (t >> 6)) * (kSiteWaveLines * kLineBytes) + lane % kSiteLineLanes * 16ull;
        if (!take_lines(a.ex.rx[p0] + line, a.ex.rx[p1] + line, quarter, tag, want, u, v)) failed = 1u;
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
    if (HY_SAME(failed)) { if (threadIdx.x == 0u) *GP(uint32_t, a.ex.status) = 1u; return; }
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
#ifdef HY41_EMU
    __syncthreads();             // the emulator looks once instead of polling: this group's own cells first
#endif
    if (threadIdx.x < kSiteGroups * kEn2SiteCells) {
        U4 u, v;
        const uint64_t at = k.sync + threadIdx.x * 16ull;
        if (!take_cells(at, at, k.tag, u, v)) failed = 1u;
        float* o = &all[0][0] + threadIdx.x * 3u;
        o[0] = cell_float(u.x), o[1] = cell_float(u.y), o[2] = cell_float(u.z);
    }
    __syncthreads();
    if (HY_SAME(failed)) { if (threadIdx.x == 0u) *GP(uint32_t, a.ex.status) = 1u; return; }
    if (threadIdx.x < 60u) {
        float z = 0.0f;
#pragma unroll
        for (uint32_t q = 0; q < kSiteGroups; ++q) z += all[q][threadIdx.x];
        tot[threadIdx.x] = z;
    }
    __syncthreads();
    if (team != 0u) return;
    const float *scale = set, *base = set + 2;
    const float inv = rsqrtf(tot[31] / float(kDim) + kRmsEps), iv = rsqrtf(mix[kEn2VV] / float(kDim) + kEngramEps), Y = tot[30], Ys = tot[58];
    const uint32_t lane = t & 63u;
    float h[4], G[4][4], pre[4], ss = 0.0f;
    {   // gates of the Engram update, one per lane
        const uint32_t c = lane & 3u;
        const uint32_t cc = c == 0u ? 16u : c == 1u ? 20u : c == 2u ? 23u : 25u;           // <x_c, x_c>
        const float w = inv * post_of[c];
        const float sx = tot[cc] + 2.0f * w * tot[26u + c] + w * w * Y, dk = tot[32u + c] + w * tot[50u + c];
        const float ik = rsqrtf(mix[kEn2KK + c] / float(kDim) + kEngramEps);
        const float d = dk * ik * rsqrtf(sx / float(kDim) + kEngramEps) * rsqrtf(float(kDim));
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
    const float ninv = rsqrtf(ss / float(kWide) + kRmsEps);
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
    const float inv2 = rsqrtf(ss / float(kDim) + kRmsEps);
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
#endif

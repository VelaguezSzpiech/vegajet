// SPDX-License-Identifier: AGPL-3.0-only
// Routed experts, down product for the k rows of a verify step (gfx906), bit for bit vj_hy41_down_row1_*. Form and arguments: vj_hy41_down_rows_abi.hpp.
// VJ_HY_FMT 23 IQ4_XS, 21 IQ3_S, 18 IQ3_XXS; VJ_HY_NAME.
#include "ops/kernels/hy41/vj_hy41_simd.hiph"
#include "core/ggml_iq_tables.hpp"
#include "ops/kernels/hy41/vj_hy41_down_rows_abi.hpp"
using namespace vegajet::hy41;
using namespace vegajet::hy41::simd;
#ifndef VJ_DR_PAIRS
#define VJ_DR_PAIRS 0      // 2 = vj_hy41_down_rows_iq4xs_p; simulator 47.1 -> 37.5 us at k = 4, no gain for the 3-bit formats
#endif
#ifndef VJ_DR_VGPR
#define VJ_DR_VGPR 64
#endif
#define UN _Pragma("unroll")
#define FENCE __builtin_amdgcn_sched_barrier(0);
namespace {
template <class T> using CP = const T __attribute__((address_space(4)))*;
template <class T> __device__ __forceinline__ CP<T> cp(uint64_t p) { return reinterpret_cast<CP<T>>(p); }
__device__ __forceinline__ uint32_t uni(uint32_t v) { return __builtin_amdgcn_readfirstlane(v); }
__device__ __forceinline__ uint32_t lane_of(uint32_t v, uint32_t l) { return __builtin_amdgcn_readlane(v, l); }
constexpr uint32_t f16_of(int v) {  // small integers, exact (as in vj_hy41_exp_row1.hip)
    if (v == 0) return 0u;
    const uint32_t s = v < 0 ? 0x8000u : 0u;
    uint32_t m = v < 0 ? uint32_t(-v) : uint32_t(v), e = 0u;
    while ((m >> e) > 1u) ++e;
    return s | (e + 15u) << 10 | ((m << (10u - e)) & 0x3ffu);
}
constexpr uint32_t kUb = kDownBlocks * exp_block_bytes(VJ_HY_FMT);
constexpr uint32_t kTabWords = VJ_HY_FMT == 23 ? 256u : VJ_HY_FMT == 18 ? 640u : 1024u;
struct Tab { uint32_t w[kTabWords]; };
constexpr Tab make_tab() {
    Tab t{};
#if VJ_HY_FMT == 23
    for (uint32_t i = 0; i < 256u; ++i) t.w[i] = f16_of(vegajet::ggml_tables::kvalues_iq4nl[i & 15u]) | f16_of(vegajet::ggml_tables::kvalues_iq4nl[i >> 4]) << 16;
#elif VJ_HY_FMT == 18
    for (uint32_t i = 0; i < 256u; ++i) {
        const uint32_t g = vegajet::ggml_tables::iq3xxs_grid[i];
        t.w[2u * i] = f16_of(int(g & 255u)) | f16_of(int((g >> 8) & 255u)) << 16;
        t.w[2u * i + 1u] = f16_of(int((g >> 16) & 255u)) | f16_of(int(g >> 24)) << 16;
    }
    for (uint32_t i = 0; i < 128u; ++i) for (uint32_t j = 0; j < 8u; ++j) t.w[512u + i] |= ((uint32_t(vegajet::ggml_tables::ksigns_iq2xs[i]) >> j) & 1u) << (15u + 16u * (j % 2u) - j / 2u);
#else
    for (uint32_t i = 0; i < 512u; ++i) {
        const uint32_t g = vegajet::ggml_tables::iq3s_grid[i];
        t.w[2u * i] = f16_of(int(g & 255u)) | f16_of(int((g >> 8) & 255u)) << 16;
        t.w[2u * i + 1u] = f16_of(int((g >> 16) & 255u)) | f16_of(int(g >> 24)) << 16;
    }
#endif
    return t;
}
alignas(16) __constant__ constexpr Tab kTab = make_tab();
// The offset is hidden: address = scalar base + 32-bit lane offset stands in the load itself, no 64-bit address in vector registers.
template <class T> __device__ __forceinline__ T rd(G<const uint8_t> w, uint32_t o) { asm volatile("" : "+v"(o)); T v; __builtin_memcpy(&v, w + o, sizeof v); return v; }
__device__ __forceinline__ uint32_t word(const uint4& v, uint32_t i) { return i == 0u ? v.x : i == 1u ? v.y : i == 2u ? v.z : v.w; }

// byte J << sh, the shift in a scalar register (byte_shl of vj_hy41_simd.hiph holds it in a vector register for the whole kernel)
template <unsigned J> __device__ __forceinline__ uint32_t shl(uint32_t w, uint32_t sh) {
    uint32_t y;
    if constexpr (J == 0u) asm("v_lshlrev_b32_sdwa %0, %1, %2 dst_sel:DWORD src0_sel:DWORD src1_sel:BYTE_0" : "=v"(y) : "s"(sh), "v"(w));
    if constexpr (J == 1u) asm("v_lshlrev_b32_sdwa %0, %1, %2 dst_sel:DWORD src0_sel:DWORD src1_sel:BYTE_1" : "=v"(y) : "s"(sh), "v"(w));
    if constexpr (J == 2u) asm("v_lshlrev_b32_sdwa %0, %1, %2 dst_sel:DWORD src0_sel:DWORD src1_sel:BYTE_2" : "=v"(y) : "s"(sh), "v"(w));
    if constexpr (J == 3u) asm("v_lshlrev_b32_sdwa %0, %1, %2 dst_sel:DWORD src0_sel:DWORD src1_sel:BYTE_3" : "=v"(y) : "s"(sh), "v"(w));
    return y;
}
#ifdef VJ_DR_DEAL
#include "ops/kernels/hy41/vj_hy41_down_deal.hiph"
#else
// The bytes of one task for this lane's output row: 128 columns, step c (0..7) = 16 columns = lane 8 * half + c of the one-row kernel.
#if VJ_HY_FMT == 23
struct Raw { uint4 q[4]; uint2 h, nh; };                                     // nh: header of the next task, asked for first because it is needed first
__device__ __forceinline__ void take(Raw& r) { r.h = r.nh; }
// Piece i of the next task may be asked for as soon as step 2 i + 1 of this one is done: its registers are free then.
__device__ __forceinline__ void fetch(Raw& r, G<const uint8_t> w, uint32_t at, uint32_t task, uint32_t i) {
    const uint32_t blk = task >> 1, half = task & 1u;
#if VJ_DR_PAIRS == 2                                                          // all four behind the last step
    if (i == 3u) UN for (uint32_t j = 0; j < 4u; ++j) r.q[j] = rd<uint4>(w + blk * 128u + half * 64u + 16u * j, at);
#elif VJ_DR_PAIRS
    // The four pieces of a lane lie in one cache line, and with 1024 lanes on a unit the line has left level 1 before the next piece: one read of level 2 for each. Two at a time: half of them.
    if (i & 1u) r.q[i - 1u] = rd<uint4>(w + blk * 128u + half * 64u + 16u * (i - 1u), at), r.q[i] = rd<uint4>(w + blk * 128u + half * 64u + 16u * i, at);
#else
    if (i < 4u) r.q[i] = rd<uint4>(w + blk * 128u + half * 64u + 16u * i, at);
#endif
    if (i == 0u) r.nh = rd<uint2>(w + 256u + blk * 8u, at);
}
__device__ __forceinline__ void decode(const Raw& r, uint32_t c, Lds tab, uint32_t (&t)[8]) {
    const uint32_t a = word(r.q[c >> 1], 2u * (c & 1u)), b = word(r.q[c >> 1], 2u * (c & 1u) + 1u), two = 2u;
    t[0] = lds_at<uint32_t>(tab, shl<0>(a, two)), t[1] = lds_at<uint32_t>(tab, shl<1>(a, two));
    t[2] = lds_at<uint32_t>(tab, shl<2>(a, two)), t[3] = lds_at<uint32_t>(tab, shl<3>(a, two));
    t[4] = lds_at<uint32_t>(tab, shl<0>(b, two)), t[5] = lds_at<uint32_t>(tab, shl<1>(b, two));
    t[6] = lds_at<uint32_t>(tab, shl<2>(b, two)), t[7] = lds_at<uint32_t>(tab, shl<3>(b, two));
}
__device__ __forceinline__ float scale(const Raw& r, uint32_t c, uint32_t half) {
    const uint32_t s = half * 4u + (c >> 1);
    const uint32_t ls = ubfe(r.h.y, 4u * s, 4u) | ubfe(r.h.x, 16u + 2u * s, 2u) << 4;
    return simd::half(r.h.x) * static_cast<float>(static_cast<int>(ls) - 32);
}
#elif VJ_HY_FMT == 18
struct Raw { uint4 a[2]; uint4 b, nb; uint32_t d, nd; };                       // n..: of the next task, asked for first because they are needed first
__device__ __forceinline__ void take(Raw& r) { r.b = r.nb, r.d = r.nd; }
__device__ __forceinline__ void fetch(Raw& r, G<const uint8_t> w, uint32_t at, uint32_t task, uint32_t i) {   // piece i after step 2 i + 1
    const uint32_t blk = task >> 1, half = task & 1u;
    if (i == (VJ_DR_PAIRS ? 3u : 1u)) r.a[0] = rd<uint4>(w + blk * 64u + half * 32u, at);   // VJ_DR_PAIRS: both behind the last step, one cache line
    if (i == 3u) r.a[1] = rd<uint4>(w + blk * 64u + half * 32u + 16, at);
    if (i != 0u) return;
    r.nb = rd<uint4>(w + 128u + blk * 32u + half * 16u, at);
    r.nd = rd<uint16_t>(w + 192u + blk * 2u, at);
}
__device__ __forceinline__ void decode(const Raw& r, uint32_t c, Lds tab, uint32_t (&t)[8]) {
    const uint32_t A = word(r.a[c >> 2], c & 3u), code = word(r.b, c >> 1) >> (16u * (c & 1u)), three = 3u;
    const uint32_t s0 = lds_at<uint32_t>(tab, 2048u + 4u * (code & 127u)), s1 = lds_at<uint32_t>(tab, 2048u + 4u * ((code >> 7) & 127u));
    const uint32_t o[4] = {shl<0>(A, three), shl<1>(A, three), shl<2>(A, three), shl<3>(A, three)};
    uint64_t v[4];
    UN for (uint32_t i = 0; i < 4u; ++i) v[i] = lds_at<uint64_t>(tab, o[i]);
    const uint32_t signs = s0 | s1 >> 4;
    UN for (uint32_t i = 0; i < 8u; ++i) t[i] = uint32_t(v[i >> 1] >> (32u * (i & 1u))) | ((signs << i) & 0x80008000u);
}
__device__ __forceinline__ float scale(const Raw& r, uint32_t c, uint32_t) {
    const uint32_t b = word(r.b, c >> 1), e = ((b >> 14) & 3u) | (b >> 30) << 2;
    return simd::half(r.d) * ((e + .5f) * .5f);
}
#else
struct Raw { uint4 a[2]; uint4 b, nb; uint2 h, nh; uint32_t d, nd; };         // n..: of the next task, asked for first because they are needed first
__device__ __forceinline__ void take(Raw& r) { r.b = r.nb, r.h = r.nh, r.d = r.nd; }
__device__ __forceinline__ void fetch(Raw& r, G<const uint8_t> w, uint32_t at, uint32_t task, uint32_t i) {   // piece i after step 2 i + 1
    const uint32_t blk = task >> 1, half = task & 1u;
    if (i == (VJ_DR_PAIRS ? 3u : 1u)) r.a[0] = rd<uint4>(w + blk * 64u + half * 32u, at);   // VJ_DR_PAIRS: both behind the last step, one cache line
    if (i == 3u) r.a[1] = rd<uint4>(w + blk * 64u + half * 32u + 16, at);
    if (i != 0u) return;
    r.nb = rd<uint4>(w + 128u + blk * 32u + half * 16u, at);
    r.nh = rd<uint2>(w + 192u + blk * 14u + half * 6u, at);
    r.nd = rd<uint16_t>(w + 192u + blk * 14u + 12u, at);
}
__device__ __forceinline__ uint32_t head(const Raw& r, uint32_t c) { return c < 4u ? r.h.x : r.h.x >> 24 | r.h.y << 8; }
__device__ __forceinline__ void decode(const Raw& r, uint32_t c, Lds tab, uint32_t (&t)[8]) {
    const uint32_t A = word(r.a[c >> 2], c & 3u), B2 = word(r.b, c >> 1), n = head(r, c) >> (4u * (c & 3u)), three = 3u;
    const uint32_t o[4] = {shl<0>(A, three) | ((n << 11) & 0x800u), shl<2>(A, three) | ((n << 10) & 0x800u),
                           (c & 1u ? shl<2>(B2, three) : shl<0>(B2, three)) | ((n << 9) & 0x800u),
                           (c & 1u ? shl<3>(B2, three) : shl<1>(B2, three)) | ((n << 8) & 0x800u)};
    constexpr uint32_t m = 0x7fff7fffu;
    UN for (uint32_t i = 0; i < 4u; ++i) {
        const uint64_t v = lds_at<uint64_t>(tab, o[i]);
        t[2u * i] = (uint32_t(v) & m) | ((A << (2u * i)) & ~m);
        t[2u * i + 1u] = (uint32_t(v >> 32) & m) | ((A << (2u * i + 1u)) & ~m);
    }
}
__device__ __forceinline__ float scale(const Raw& r, uint32_t c, uint32_t) {
    return simd::half(r.d) * static_cast<float>(2u * ubfe(head(r, c), 16u + 4u * ((c >> 1) & 1u), 4u) + 1u);
}
#endif

typedef uint32_t X16 __attribute__((ext_vector_type(16), aligned(4)));
__device__ __forceinline__ X16 askx(uint64_t p) { return *reinterpret_cast<const volatile __attribute__((address_space(4))) X16*>(p); }   // volatile: stays where it stands
__device__ __forceinline__ void dot2s(uint32_t w, uint32_t xh, uint32_t xr, float& h, float& r) {
    asm("v_dot2_f32_f16 %0, %1, %2, %0" : "+v"(h) : "v"(w), "s"(xh));
    asm("v_dot2_f32_f16 %0, %1, %2, %0" : "+v"(r) : "v"(w), "s"(xr));
}
template <uint32_t N> struct Num { static constexpr uint32_t value = N; };
struct Task { uint32_t strip, half, p, id, pos; };
__device__ __forceinline__ uint64_t xat(uint64_t x, uint32_t pos, uint32_t j, uint32_t col) {   // hidden: made again at every use instead of kept in scalar registers
    asm volatile("" : "+s"(pos));
    return x + (((pos >> (8u * j)) & 63u) * 2048u + col * 64u);
}
// One task for P served rows. cur holds the activations of the first row and step; behind the last step stands what `after` points to (the next task).
using Late = volatile __attribute__((address_space(4))) DownRowsKA;                 // arguments used once a task are read there
template <uint32_t P, class F> __device__ __forceinline__ void work(Raw& raw, const Task& t, uint64_t x, const Late* ka, uint64_t after, X16& cur, Lds tab, F ahead) {
    float acc[3][P], sum[P];
    uint32_t bo[P];
    const uint64_t boost = ka->boost;
    UN for (uint32_t j = 0; j < P; ++j) bo[j] = *reinterpret_cast<const volatile __attribute__((address_space(4))) uint32_t*>(boost + ((t.pos >> (8u * j)) & 63u) * 4u);
    const uint32_t h = t.half & 1u;
    // Scalar loads and local memory share one wait counter, and with both under way a wait is for all of them. So the activations and the decoded weights of
    // the next step are asked for together, right after the wait for this step's, and the products of this step cover both.
    uint32_t w[8], nw[8];
    decode(raw, 0u, tab, w);
    UN for (uint32_t c = 0; c < 8u; ++c) {
        const float dl = scale(raw, c, h);
        FENCE
        UN for (uint32_t j = 0; j < P; ++j) {
            asm volatile("" : "+s"(cur));                                    // the wait stands here
            if (j == 0u) UN for (uint32_t i = 0; i < 8u; ++i) asm volatile("" : "+v"(w[i]));
            const X16 u = cur;
            FENCE
            if (j + 1u == P && c < 7u) decode(raw, c + 1u, tab, nw);
            cur = askx(j + 1u < P ? xat(x, t.pos, j + 1u, t.half * 8u + c) : c < 7u ? xat(x, t.pos, 0u, t.half * 8u + c + 1u) : after);
            if (j == 0u && (c & 1u)) ahead(c >> 1);
            FENCE
            float hi = 0.f, lo = 0.f;
            UN for (uint32_t i = 0; i < 8u; ++i) dot2s(w[i], u[i], u[8u + i], hi, lo);
            float v = dl * fmaf(lo, 1.f / 1024.f, hi);
            uint32_t re = 0x3f800000u - (((bo[j] >> (t.half * 8u + c)) & 1u) << 27);   // 1 or 2^-16, in a scalar register
            asm("" : "+s"(re));
            v *= flt(re);
            asm volatile("" : "+v"(v));                                      // the arithmetic of this step ends here, else hi and lo of all steps stay in registers
            if (c & 1u) { v += acc[0][j]; if (c & 2u) { v += acc[1][j]; if (c & 4u) sum[j] = v + acc[2][j]; else acc[2][j] = v; } else acc[1][j] = v; } else acc[0][j] = v;
            FENCE
        }
        UN for (uint32_t i = 0; i < 8u; ++i) w[i] = nw[i];
    }
    take(raw);
    UN for (uint32_t j = 0; j < P; ++j)
    {
        uint32_t o = __builtin_amdgcn_mbcnt_hi(~0u, __builtin_amdgcn_mbcnt_lo(~0u, 0u)) * 4u;
        asm volatile("" : "+v"(o));
        *reinterpret_cast<G<float>>(gp<uint8_t>(ka->part + ((t.strip * 64u + ((t.pos >> (8u * j)) & 63u)) * 4u + t.half) * 256u) + o) = sum[j];
    }
}
}  // namespace

extern "C" __global__ __launch_bounds__(64 * kDrWaves, 1) __attribute__((amdgpu_num_vgpr(VJ_DR_VGPR)))
void VJ_HY_NAME(DownRowsKA k) {
    const uint32_t counts = cp<uint32_t>(k.list)[0], D = counts & 255u, n2 = (counts >> 8) & 255u, n3 = (counts >> 16) & 255u, n4 = counts >> 24;
    // equal for all waves of a group, before the first barrier
    // one scalar word for the whole group
    const uint32_t bad = uint32_t(k.abi != kDownRowsAbi) | uint32_t(k.rows - 1u >= kDrMaxRows) | uint32_t(D - 1u >= kDrMaxExperts) | uint32_t(n2 > D) | uint32_t(n3 > n2)
                       | uint32_t(n4 > n3) | uint32_t(blockIdx.x >= kDrGroups);
    uint32_t leave;                                                          // the compiler folds its own first-lane read away; this one stays a scalar number
    asm volatile("v_readfirstlane_b32 %0, %1" : "=s"(leave) : "v"(bad));
    if (leave != 0u) return;
    __shared__ struct { uint32_t tab[kTabWords]; float half[2][4][64]; uint32_t last[2]; } m;
    const uint32_t tid = threadIdx.x, lane = tid & 63u, wave = uni(tid >> 6), g = uni(blockIdx.x);
    uint2 ent = {0u, 0u};
    if (lane < D) ent = rd<uint2>(gp<const uint8_t>(k.list + 8u), lane * 8u);
    if (tid < kTabWords / 4u) {
        const uint4 v = rd<uint4>(gp<const uint8_t>(reinterpret_cast<uint64_t>(kTab.w)), tid * 16u);
        __builtin_memcpy(m.tab + 4u * tid, &v, 16);
    }
    __syncthreads();                                                         // the table is complete. Before the first weights are asked for: a barrier waits for every load under way
    const uint32_t N = D, quarter = wave & 3u;
    uint32_t at, end, strip, in;                                              // walk along with the tasks
    {
        const DrPlan pl = dr_plan(counts, VJ_HY_FMT);
        const uint32_t share = g * kDrTeams + (wave >> 2);
        const DrAt a = dr_at(pl, share);
        strip = uni(a.strip), in = uni(a.in), at = strip * N + in, end = uni(dr_first(pl, share + 1u));
    }
    const auto task = [&] {
        Task t;
        t.strip = strip;
        const uint32_t e = in;
        t.half = quarter, t.p = e < n4 ? 4u : e < n3 ? 3u : e < n2 ? 2u : 1u;
        t.id = lane_of(ent.x, e) & (512u - 1u), t.pos = lane_of(ent.y, e) & 0x3f3f3f3fu;
        if (++in == N) in = 0u, ++strip;
        return t;
    };
    const uint32_t row = lane * kUb;
    const auto weights = [&](const Task& t) { return gp<const uint8_t>(k.w + uint64_t(t.id) * k.stride + t.strip * (64u * kUb)); };
    const auto first = [&](const Task& t) { return k.x + uint64_t(t.pos & 63u) * 2048u + t.half * 512u; };
    Raw raw{};
    X16 cur{};
    Task t{};
    if (at < end) { t = task(); UN for (uint32_t i = 0; i < 4u; ++i) fetch(raw, weights(t), row, t.half, i); take(raw); cur = askx(first(t)); }
    const Lds tab = lds_ptr(m.tab);
    // Two forms, for one and for two served rows; an expert with three or four rows takes two passes (few do, and four forms were 31 KB of code).
    // Tasks are sorted by the rows they serve: each form runs as long as it can, one behind the other, so that both share the same registers.
    const auto run = [&](auto rows) {
        constexpr uint32_t P = decltype(rows)::value;
#pragma nounroll
        while (at < end && (P == 2u ? t.p >= 2u : t.p == 1u)) {
            Task u = t;
            uint32_t span = ~0u;
            u.p -= P, u.pos >>= 16;                                          // second pass: the same weights again, from level 2
            if (u.p == 0u) { u.pos = t.pos; ++at; if (at < end) u = task(); else span = 0u; }   // behind the last task all lanes read one place that is in level 2
            const uint64_t after = first(u), from = reinterpret_cast<uint64_t>(weights(u));
            FENCE
            work<P>(raw, t, k.x, (Late*)__builtin_amdgcn_kernarg_segment_ptr(), after, cur, tab, [&](uint32_t i) { fetch(raw, gp<const uint8_t>(from), row & span, u.half, i); });
            t = u;
            asm volatile("" : "+s"(t.p), "+s"(at));
        }
    };
#pragma nounroll
    while (at < end) { run(Num<2>{}); run(Num<1>{}); }
    // The group's partial sums are in level 2 before it counts itself; the group that completes a strip adds it up. Nobody waits for another group.
    __atomic_thread_fence(__ATOMIC_RELEASE);
    __syncthreads();
    // Read again: kept over the products they cost scalar registers that the activations need.
    const uint32_t lane2 = __builtin_amdgcn_mbcnt_hi(~0u, __builtin_amdgcn_mbcnt_lo(~0u, 0u));      // made again as well
    const auto* ka = (const volatile __attribute__((address_space(4))) DownRowsKA*)__builtin_amdgcn_kernarg_segment_ptr();
    const DrPlan pl = dr_plan(*(const volatile __attribute__((address_space(4))) uint32_t*)ka->list, VJ_HY_FMT);
    const DrAt a0 = dr_at(pl, g * kDrTeams);
    const uint32_t s0 = uni(a0.strip), A = uni(s0 * N + a0.in), B = uni(dr_first(pl, (g + 1u) * kDrTeams));   // at most two strips: 24 strips on 60 groups
    if (wave == 0u && lane2 < 2u) {
        const uint32_t s = s0 + lane2, lo = s * N, from = A > lo ? A : lo, to = B < lo + N ? B : lo + N, mine = to > from ? to - from : 0u;
        uint32_t last = 0u;
        if (mine != 0u && s < kDrStrips) {
            const auto d = gp<uint32_t>(ka->done) + s;
            last = __atomic_fetch_add(d, mine, __ATOMIC_RELAXED) + mine == N ? 1u : 0u;
            if (last) __atomic_store_n(d, 0u, __ATOMIC_RELAXED);
        }
        m.last[lane2] = last;
    }
    __syncthreads();
    __atomic_thread_fence(__ATOMIC_ACQUIRE);
    const uint32_t r = (wave >> 1) & 3u, upper = wave & 1u;
#ifdef VJ_DR_SMALL
#pragma nounroll
    for (uint32_t side = 0; side < 2u; ++side) {                            // eight waves add up one strip after the other; almost no group has two
#else
    {
        const uint32_t side = wave >> 3;
#endif
        const uint32_t s = s0 + side;
        const bool on = uni(m.last[side]) != 0u && r < ka->rows;
        float v = 0.f;
        if (on) {
            float q[32], f[4];
            const auto p = gp<const float>(ka->part) + ((s * 64u + r * 16u + upper * 8u) * 4u) * 64u + lane2;
            UN for (uint32_t i = 0; i < 32u; ++i) q[i] = p[i * 64u];
            UN for (uint32_t i = 0; i < 4u; ++i) {
                const float* z = q + 8u * i;
                f[i] = (((z[0] + z[1]) + (z[2] + z[3])) + (z[4] + z[5])) + (z[6] + z[7]);
            }
            v = (f[0] + f[1]) + (f[2] + f[3]);
            if (upper) m.half[side][r][lane2] = v;
        }
        __syncthreads();
        if (on && !upper) gp<float>(ka->out)[r * ka->y_step + s * 64u + lane2] = v + m.half[side][r][lane2];
    }
}
#endif   // VJ_DR_DEAL

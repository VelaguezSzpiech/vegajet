// SPDX-License-Identifier: AGPL-3.0-only
// vj_woa_w4_verify_v4: bit-exact drop-in for vj_woa_w4_verify_v3 (M=2..6 verify wo_a, W4 x Q8).
//
// Same kernarg ABI (vjverify::v3::WoAArgs, 56 B) and the same Q8Block scratch written by the unchanged
// vj_woa_w4_verify_prep_v3. Only the launch shape changes: 512-thread WGs, grid = (G, groups) with
// G = vjverify::woa4::wgs_per_group(rows, groups) (40 for rows=1024, groups=3 -> 120 WGs = 2 per CU).
//
// Data movement (the v3 kernel re-read 6 tokens x 40 B of Q8 activation from L1/L2 for every 16 B
// weight block and kept ~1 HBM load in flight per lane):
//   * the group's whole Q8 activation (m x nb blocks) is staged ONCE per WG into a struct-of-arrays
//     LDS image (qlo uint4 | qhi uint4 | {scale,sum} uint2, 30,720 B at m=6, nb=128) behind exactly
//     one barrier; the first row pair's weights are issued BEFORE the staging loads so the HBM latency
//     overlaps the staging round trip (the barrier drains vmcnt anyway);
//   * each wave owns whole row PAIRS (rows 2p, 2p+1) and register-blocks them so every LDS activation
//     read feeds both rows; the next pair's weights are prefetched half by half while the current
//     pair is computed (barrier-free main loop).
//
// Bit-exactness: lane l still owns K blocks {l, l+64} of a row, so every (row, token) output is
//   acc = fmaf(float(d(l) - sum), sc(l) * xs(l), 0.0f); acc = fmaf(float(d(l+64) - sum), ..., acc);
//   z = acc; z += __shfl_xor(z, 32, 64); z = sum32(z); lane 0 stores (fp32 if flags&2 else bf16 RNE)
// with the integer dot exactly as dot_q4_bias_lo/hi -- the identical FP op sequence and reduction tree
// as v3 (only the source of the activation bytes changes: LDS instead of global).
//
// CPU replay: compile with -DVJ_WOA_V4_CPU_EMU (g++ -O2 -ffp-contract=off). The per-thread math
// (row-pair partition, unit addressing, staging map, nibble prep, token FMA chain, store) is the same
// code as the device body; vjverify::woa4::cpu_launch() replays the thread->work mapping lane by lane and
// reduces with the sum32 xor tree (see tests/test_ds41_verify_woa_v4_cpu.cpp).

#include "vj_ds41_verify_woa_v4.hpp"
#if defined(VJ_WOA_V4_CPU_EMU)
#include <stdint.h>
#include <string.h>
#include <math.h>
#include "ops/kernels/vj_ds41_verify_gu_woa_v3.hpp"
#ifndef VJ_WOA_V4_HAVE_VEC_TYPES
struct alignas(16) uint4 { uint32_t x, y, z, w; };
struct alignas(8) uint2 { uint32_t x, y; };
#endif
#define VJ_W4_HD inline
#define VJ_W4_SCHED() ((void)0)
#else
#define VJ_VERIFY_HELPERS_ONLY
#include "ops/kernels/vj_ds41_verify_gu_woa_v3.hpp"
#define VJ_W4_HD __device__ __forceinline__
#define VJ_W4_SCHED() do { __builtin_amdgcn_sched_barrier(0); asm volatile("" ::: "memory"); } while (0)
#endif

namespace vjverify::woa4 {
using v3::WoAArgs;
using v3::WoABaseArgs;
using v3::Q8Block;

inline constexpr uint32_t kStageIters = (kPlane + kThreads - 1u) / kThreads;  // 2
static_assert(sizeof(WoAArgs) == kKernargBytes, "WoAArgs ABI");

// Balanced contiguous row-pair range of work-group x out of gx (pair p = rows 2p, 2p+1).
VJ_W4_HD void wg_pairs(uint32_t rows, uint32_t gx, uint32_t x, uint32_t* p0, uint32_t* p1) {
    const uint32_t pairs = (rows + 1u) / 2u;
    *p0 = static_cast<uint32_t>((uint64_t(pairs) * x) / gx);
    *p1 = static_cast<uint32_t>((uint64_t(pairs) * (x + 1u)) / gx);
}

// One "unit" = rows (2p, 2p+1) x one K block (half*64 + lane). Out-of-range rows/blocks are clamped to a
// valid address (their results are masked / not stored), so no load ever leaves the weight plane.
VJ_W4_HD void unit_blocks(uint32_t group, uint32_t rows, uint32_t nb, uint32_t pair, uint32_t half, uint32_t lane,
                          uint32_t* wb0, uint32_t* wb1) {
    const uint32_t r0 = 2u * pair, r1 = (r0 + 1u < rows) ? r0 + 1u : rows - 1u;
    const uint32_t b0 = half * 64u + lane, b = b0 < nb ? b0 : nb - 1u;
    *wb0 = v3::woa_weight_block(group, r0, b, rows, nb);
    *wb1 = v3::woa_weight_block(group, r1, b, rows, nb);
}

// Staging map: LDS slot j = t * kMaxNb + b  <-  Q8Block (group, t, b) of the prep scratch.
VJ_W4_HD bool stage_src(uint32_t j, uint32_t m, uint32_t nb, uint32_t* blk) {
    const uint32_t t = j / kMaxNb, b = j % kMaxNb;
    *blk = t * nb + b;  // relative to the group's scratch base (group * m * nb)
    return t < m && b < nb;
}

// dot_q4_bias_lo/hi with the XOR-8 nibble extraction hoisted per (row, block): identical int ops.
struct Prep {
    uint32_t n[2][8];
    float sc[2];
};
VJ_W4_HD void prep_row(const uint4 w, uint32_t n[8]) {
    const uint32_t F = 0x0F0F0F0Fu;
    const uint32_t x0 = w.x ^ 0x88888888u, x1 = w.y ^ 0x88888888u;
    const uint32_t x2 = w.z ^ 0x88888888u, x3 = w.w ^ 0x88888888u;
    n[0] = x0 & F; n[1] = (x0 >> 4) & F; n[2] = x1 & F; n[3] = (x1 >> 4) & F;
    n[4] = x2 & F; n[5] = (x2 >> 4) & F; n[6] = x3 & F; n[7] = (x3 >> 4) & F;
}

#if defined(VJ_WOA_V4_CPU_EMU)
VJ_W4_HD int32_t sdot4(uint32_t a, uint32_t b, int32_t c) {  // v_dot4_i32_i8, clamp=0 (wrapping)
    uint32_t d = static_cast<uint32_t>(c);
    for (uint32_t i = 0u; i < 4u; ++i)
        d += static_cast<uint32_t>(int32_t(int8_t((a >> (8u * i)) & 0xffu)) * int32_t(int8_t((b >> (8u * i)) & 0xffu)));
    return static_cast<int32_t>(d);
}
VJ_W4_HD float bits_f32(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
VJ_W4_HD uint32_t f32_bits(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
VJ_W4_HD float h2f(uint32_t h) { return vjverify::f16_to_f32(static_cast<uint16_t>(h & 0xFFFFu)); }
#else
using vjverify::dev::sdot4;
using vjverify::dev::h2f;
VJ_W4_HD float bits_f32(uint32_t u) { return __uint_as_float(u); }
VJ_W4_HD uint32_t f32_bits(float f) { return __float_as_uint(f); }
#endif

VJ_W4_HD int32_t dot_lo(const uint32_t n[8], const uint4 xa) {
    int32_t d = sdot4(n[0], xa.x, 0);
    d = sdot4(n[1], xa.y, d);
    d = sdot4(n[2], xa.z, d);
    d = sdot4(n[3], xa.w, d);
    return d;
}
VJ_W4_HD int32_t dot_hi(const uint32_t n[8], const uint4 xb, int32_t d) {
    d = sdot4(n[4], xb.x, d);
    d = sdot4(n[5], xb.y, d);
    d = sdot4(n[6], xb.z, d);
    d = sdot4(n[7], xb.w, d);
    return d;
}
VJ_W4_HD Prep prep(const uint4 w0, const uint4 w1, uint32_t s0, uint32_t s1) {
    Prep p;
    prep_row(w0, p.n[0]);
    prep_row(w1, p.n[1]);
    p.sc[0] = h2f(s0);
    p.sc[1] = h2f(s1);
    return p;
}

// One K block of the per-lane chain for both rows and all kMaxM token slots. kFirst: b = lane (acc starts
// at 0.0f exactly as v3's `float acc[kMaxM] = {}`), else b = lane + 64. `valid` = block < nb (v3's loop
// bound): an invalid lane leaves acc untouched, as v3 never enters the iteration. Token slots t >= m read
// zero-filled LDS and are never reduced into an output that is stored (branch-free code for every m).
template <bool kFirst, class Act>
VJ_W4_HD void unit_tokens(const Prep& p, bool valid, uint32_t slot, const Act& act, float acc[2][kMaxM]) {
#if !defined(VJ_WOA_V4_CPU_EMU)
#pragma unroll
#endif
    for (uint32_t t = 0; t < kMaxM; ++t) {
        const uint32_t s = t * kMaxNb + slot;
        const uint4 lo = act.lo(s);
        int32_t d0 = dot_lo(p.n[0], lo);
        int32_t d1 = dot_lo(p.n[1], lo);
        const uint4 hi = act.hi(s);
        d0 = dot_hi(p.n[0], hi, d0);
        d1 = dot_hi(p.n[1], hi, d1);
        const uint2 md = act.meta(s);
        const float xs = bits_f32(md.x);
        const int32_t sum = static_cast<int32_t>(md.y);
        const float a0 = kFirst ? 0.0f : acc[0][t];
        const float a1 = kFirst ? 0.0f : acc[1][t];
        const float f0 = fmaf(float(d0 - sum), p.sc[0] * xs, a0);
        const float f1 = fmaf(float(d1 - sum), p.sc[1] * xs, a1);
        acc[0][t] = valid ? f0 : a0;
        acc[1][t] = valid ? f1 : a1;
        VJ_W4_SCHED();
    }
}

// Output element of (token t, row r) -- identical to v3.
VJ_W4_HD uint64_t out_index(const WoABaseArgs& g, uint32_t group, uint32_t r, uint32_t t) {
    return uint64_t(t) * g.out_stride + group * g.rows + r;
}
VJ_W4_HD uint16_t bf16_rne(float z) {
    uint32_t u = f32_bits(z);
    u = (u & 0x7fffffffu) > 0x7f800000u ? u | 0x00400000u : u + 0x7fffu + ((u >> 16u) & 1u);
    return static_cast<uint16_t>(u >> 16u);
}

VJ_W4_HD bool args_ok(const WoAArgs& a) {
    const auto& g = a.base;
    return a.scratch && g.o && g.weights && g.out && shape_ok(g.m, g.rows, g.dg);
}

#if !defined(VJ_WOA_V4_CPU_EMU)
using namespace vjverify::dev;

struct alignas(16) Stage {
    uint4 qlo[kPlane];   // bytes  0..15 of Q8Block.q
    uint4 qhi[kPlane];   // bytes 16..31 of Q8Block.q
    uint2 meta[kPlane];  // {scale bits, sum}
};
static_assert(sizeof(Stage) == kLdsBytes, "LDS layout");

struct LdsAct {
    const Stage* st;
    VJ_W4_HD uint4 lo(uint32_t s) const { return st->qlo[s]; }
    VJ_W4_HD uint4 hi(uint32_t s) const { return st->qhi[s]; }
    VJ_W4_HD uint2 meta(uint32_t s) const { return st->meta[s]; }
};

struct Raw {
    uint4 w0, w1;
    uint32_t s0, s1;
};
VJ_W4_HD Raw load_unit(__amdgpu_buffer_rsrc_t w, __amdgpu_buffer_rsrc_t sc, uint32_t group, uint32_t rows,
                       uint32_t nb, uint32_t pair, uint32_t half, uint32_t lane) {
    uint32_t wb0, wb1;
    unit_blocks(group, rows, nb, pair, half, lane, &wb0, &wb1);
    Raw r;
    r.w0 = ld_b128<3>(w, wb0 * 16u);
    r.w1 = ld_b128<3>(w, wb1 * 16u);
    r.s0 = ld_b16<3>(sc, wb0 * 2u);
    r.s1 = ld_b16<3>(sc, wb1 * 2u);
    return r;
}

// make_srd() with a uniform on/off range: off => num_records 0, every load is out of range and returns 0
// without a memory access.
VJ_W4_HD __amdgpu_buffer_rsrc_t srd_n(uint64_t va, bool on) {
    return __builtin_amdgcn_make_buffer_rsrc(reinterpret_cast<void*>(va), static_cast<short>(0),
                                             on ? 0x7FFFFFFF : 0, 0x00027000);
}

// kFull: nb == kMaxNb (all lanes own both blocks); otherwise lanes past nb are masked exactly like v3's
// loop bound. Every m in 2..6 runs the same 6-slot code (no per-token branches, 54-58 VGPRs).
template <bool kFull>
VJ_W4_HD void body(const WoAArgs& a, Stage& st) {
    const auto& g = a.base;
    const uint32_t nb = kFull ? kMaxNb : (g.dg >> 5u), m = g.m, rows = g.rows, group = blockIdx.y;
    const uint32_t tid = threadIdx.x, lane = tid & 63u;
    const uint32_t wave = __builtin_amdgcn_readfirstlane(tid >> 6u);
    uint32_t pbeg, pend;
    wg_pairs(rows, gridDim.x, blockIdx.x, &pbeg, &pend);
    if (pbeg >= pend) return;  // whole work-group (uniform): no barrier participant left behind, no load issued
    uint32_t p = pbeg + wave;
    const bool have = p < pend;

    const uint64_t wva = uniform_u64(g.weights);
    const uint64_t sva = uniform_u64(g.weights + uint64_t(gridDim.y) * rows * (g.dg / 2u));
    const auto x = make_srd(a.scratch + uint64_t(group) * m * nb * sizeof(Q8Block));

    // 1) First row pair's weights go out first: they overlap the staging round trip below. A wave without
    //    a pair (or without a next pair, below) issues the same loads against a zero-range SRD: they return
    //    0 without touching memory, which keeps the prefetch unconditional (no phi copies / branches).
    Raw ua = load_unit(srd_n(wva, have), srd_n(sva, have), group, rows, nb, have ? p : pbeg, 0u, lane);
    Raw ub = load_unit(srd_n(wva, have), srd_n(sva, have), group, rows, nb, have ? p : pbeg, 1u, lane);
    __builtin_amdgcn_sched_barrier(0);

    // 2) Stage the group's Q8 activations into LDS (struct-of-arrays, conflict-free b128/b64 reads).
    //    Slots with t >= m or b >= nb are zero-filled.
    uint4 slo[kStageIters], shi[kStageIters];
    uint2 smd[kStageIters];
#pragma unroll
    for (uint32_t i = 0; i < kStageIters; ++i) {
        uint32_t blk;
        slo[i] = uint4{0u, 0u, 0u, 0u};
        shi[i] = uint4{0u, 0u, 0u, 0u};
        smd[i] = uint2{0u, 0u};
        if (stage_src(tid + i * kThreads, m, nb, &blk)) {
            const uint32_t q = __umul24(blk, static_cast<uint32_t>(sizeof(Q8Block)));  // blk < 768
            slo[i] = ld_b128<0>(x, q);
            shi[i] = ld_b128<0>(x, q + 16u);
            smd[i] = __builtin_bit_cast(uint2, __builtin_amdgcn_raw_buffer_load_b64(x, q + 32u, 0u, 0u));
        }
    }
    __builtin_amdgcn_sched_barrier(0);
#pragma unroll
    for (uint32_t i = 0; i < kStageIters; ++i) {
        const uint32_t j = tid + i * kThreads;
        if (j < kPlane) {
            st.qlo[j] = slo[i];
            st.qhi[j] = shi[i];
            st.meta[j] = smd[i];
        }
    }
    __syncthreads();  // the only barrier (drains vmcnt: pair-0 weights are resident afterwards)
    if (have) {
    const LdsAct act{&st};
    const bool va = kFull || lane < nb, vb = kFull || lane + 64u < nb;
    const bool f32 = (g.flags & 2u) != 0u;
#pragma unroll 1
    for (;;) {
        const uint32_t pn = p + kWaves;
        const bool next = pn < pend;
        const auto wq = srd_n(wva, next), sq = srd_n(sva, next);
        const uint32_t pq = next ? pn : p;
        float acc[2][kMaxM];
        {
            const Prep pa = prep(ua.w0, ua.w1, ua.s0, ua.s1);
            unit_tokens<true>(pa, va, lane, act, acc);
        }
        // Prefetch the next pair's block-`lane` half once its registers are free.
        ua = load_unit(wq, sq, group, rows, nb, pq, 0u, lane);
        __builtin_amdgcn_sched_barrier(0);
        {
            const Prep pb = prep(ub.w0, ub.w1, ub.s0, ub.s1);
            unit_tokens<false>(pb, vb, lane + 64u, act, acc);
        }
        ub = load_unit(wq, sq, group, rows, nb, pq, 1u, lane);
        __builtin_amdgcn_sched_barrier(0);
        // v3's reduction, verbatim, per (row, token slot).
#pragma unroll
        for (uint32_t r = 0; r < 2u; ++r)
#pragma unroll
            for (uint32_t t = 0; t < kMaxM; ++t) {
                float z = acc[r][t];
                z += __shfl_xor(z, 32, 64);
                acc[r][t] = sum32(z);
            }
        const uint32_t r0 = 2u * p;
        const uint32_t nr = r0 + 1u < rows ? 2u : 1u;
        if (lane == 0u) {
#pragma unroll
            for (uint32_t r = 0; r < 2u; ++r) {
                if (r >= nr) continue;
#pragma unroll
                for (uint32_t t = 0; t < kMaxM; ++t) {
                    if (t >= m) continue;
                    const uint64_t i = out_index(g, group, r0 + r, t);
                    if (f32) gptr<float>(g.out)[i] = acc[r][t];
                    else gptr<uint16_t>(g.out)[i] = bf16_rne(acc[r][t]);
                }
            }
        }
        if (!next) break;
        p = pn;
    }
    }
}

VJ_W4_HD void compute(const WoAArgs& a) {
    const auto& g = a.base;
    __shared__ Stage st;
    if (args_ok(a)) {
        if (g.dg == kMaxNb * 32u) body<true>(a, st);
        else body<false>(a, st);
    }
    // Every path (including the uniform early exits, which have no memory op in flight) ends here.
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
}
#else  // VJ_WOA_V4_CPU_EMU ------------------------------------------------------------------------------

struct CpuStage {
    uint4 qlo[kPlane];
    uint4 qhi[kPlane];
    uint2 meta[kPlane];
};
struct CpuAct {
    const CpuStage* st;
    uint4 lo(uint32_t s) const { return st->qlo[s]; }
    uint4 hi(uint32_t s) const { return st->qhi[s]; }
    uint2 meta(uint32_t s) const { return st->meta[s]; }
};
// Test hooks (negative controls only): 1 = run block lane+64 before lane, 2 = reduce xor 1..32.
inline int cpu_fault = 0;

// `z += shfl_xor(z, 32); z = sum32(z)`: each step v = v + partner, partner = lane ^ {32,16,8,4,2,1}.
inline float cpu_reduce(const float in[64]) {
    float a[64], b[64];
    memcpy(a, in, sizeof a);
    static const uint32_t kOrder[2][6] = {{32u, 16u, 8u, 4u, 2u, 1u}, {1u, 2u, 4u, 8u, 16u, 32u}};
    for (uint32_t k = 0; k < 6u; ++k) {
        const uint32_t mask = kOrder[cpu_fault == 2 ? 1 : 0][k];
        for (uint32_t l = 0; l < 64u; ++l) b[l] = a[l] + a[l ^ mask];
        memcpy(a, b, sizeof a);
    }
    return a[0];
}

// Replays grid (gx, gy) x kThreads with the device's thread -> work mapping.
inline void cpu_launch(const WoAArgs& a, uint32_t gx, uint32_t gy) {
    const auto& g = a.base;
    if (!args_ok(a)) return;
    const uint32_t nb = g.dg >> 5u, m = g.m, rows = g.rows;
    const uint8_t* wbase = reinterpret_cast<const uint8_t*>(uintptr_t(g.weights));
    const uint8_t* sbase = wbase + uint64_t(gy) * rows * (g.dg / 2u);
    static CpuStage st;
    for (uint32_t group = 0; group < gy; ++group) {
        const uint8_t* xg = reinterpret_cast<const uint8_t*>(uintptr_t(a.scratch)) + uint64_t(group) * m * nb * sizeof(Q8Block);
        for (uint32_t bx = 0; bx < gx; ++bx) {
            uint32_t pbeg, pend;
            wg_pairs(rows, gx, bx, &pbeg, &pend);
            if (pbeg >= pend) continue;
            memset(&st, 0xA5, sizeof st);  // stale LDS: every slot must be (re)written by the staging map
            for (uint32_t tid = 0; tid < kThreads; ++tid)
                for (uint32_t i = 0; i < kStageIters; ++i) {
                    uint32_t blk;
                    const uint32_t j = tid + i * kThreads;
                    if (j >= kPlane) continue;
                    if (!stage_src(j, m, nb, &blk)) {
                        memset(&st.qlo[j], 0, 16);
                        memset(&st.qhi[j], 0, 16);
                        memset(&st.meta[j], 0, 8);
                        continue;
                    }
                    const uint8_t* q = xg + uint64_t(blk) * sizeof(Q8Block);
                    memcpy(&st.qlo[j], q, 16);
                    memcpy(&st.qhi[j], q + 16, 16);
                    memcpy(&st.meta[j], q + 32, 8);
                }
            const CpuAct act{&st};
            for (uint32_t wave = 0; wave < kWaves; ++wave) {
                for (uint32_t p = pbeg + wave; p < pend; p += kWaves) {
                    float lanes[2][kMaxM][64];  // all 6 slots, as the device computes them
                    for (uint32_t lane = 0; lane < 64u; ++lane) {
                        float acc[2][kMaxM];
                        Prep pr[2];
                        for (uint32_t half = 0; half < 2u; ++half) {
                            uint32_t wb0, wb1;
                            unit_blocks(group, rows, nb, p, half, lane, &wb0, &wb1);
                            uint4 w0, w1;
                            uint16_t s0, s1;
                            memcpy(&w0, wbase + uint64_t(wb0) * 16u, 16);
                            memcpy(&w1, wbase + uint64_t(wb1) * 16u, 16);
                            memcpy(&s0, sbase + uint64_t(wb0) * 2u, 2);
                            memcpy(&s1, sbase + uint64_t(wb1) * 2u, 2);
                            pr[half] = prep(w0, w1, s0, s1);
                        }
                        const bool va = lane < nb, vb = lane + 64u < nb;
                        if (cpu_fault == 1) {
                            unit_tokens<true>(pr[1], vb, lane + 64u, act, acc);
                            unit_tokens<false>(pr[0], va, lane, act, acc);
                        } else {
                            unit_tokens<true>(pr[0], va, lane, act, acc);
                            unit_tokens<false>(pr[1], vb, lane + 64u, act, acc);
                        }
                        for (uint32_t r = 0; r < 2u; ++r)
                            for (uint32_t t = 0; t < kMaxM; ++t) lanes[r][t][lane] = acc[r][t];
                    }
                    for (uint32_t r = 0; r < 2u; ++r) {
                        if (2u * p + r >= rows) continue;
                        for (uint32_t t = 0; t < m; ++t) {
                            const float z = cpu_reduce(lanes[r][t]);
                            const uint64_t i = out_index(g, group, 2u * p + r, t);
                            if (g.flags & 2u) reinterpret_cast<float*>(uintptr_t(g.out))[i] = z;
                            else reinterpret_cast<uint16_t*>(uintptr_t(g.out))[i] = bf16_rne(z);
                        }
                    }
                }
            }
        }
    }
}
#endif
}  // namespace vjverify::woa4

#if !defined(VJ_WOA_V4_CPU_EMU)
extern "C" __global__ __launch_bounds__(512) __attribute__((amdgpu_num_vgpr(64)))
void vj_woa_w4_verify_v4(const vjverify::v3::WoAArgs a) { vjverify::woa4::compute(a); }
#endif

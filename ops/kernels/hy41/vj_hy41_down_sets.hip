// SPDX-License-Identifier: AGPL-3.0-only
// Hy4.1 Flash routed experts, down product with the weighted sum over 16 experts, one row, in sets (vj_hy41_down_sets_abi.hpp).
// Decoding, products and the order of every addition are those of vj_hy41_exp_row1.hip: same output bits.
// With VJ_HY_DOT4: weights as signed bytes, activations as three byte planes (vj_hy41_exp_dot4.hiph): not the same bits, same accuracy.
#define VJ_HY_EXP_ROLE hy41_down_dec
#include "ops/kernels/hy41/vj_hy41_exp_row1.hip"
#include "ops/kernels/hy41/vj_hy41_down_sets_abi.hpp"
#ifdef VJ_HY_DOT4
#include "ops/kernels/hy41/vj_hy41_exp_dot4.hiph"
#endif

namespace hy41_down_sets {
using namespace vegajet::hy41;
using namespace vegajet::hy41::simd;
#ifdef VJ_HY_DOT4
#if VJ_HY_FMT == 21
constexpr uint32_t kAbi = kDownSetSigns;
using Lane = hy41_dot4::LaneS;
using Row = Lane::Row;
constexpr uint32_t kTabWords = 512u + hy41_dot4::kSignWords;
alignas(16) __constant__ constexpr hy41_dot4::TabS kTab = hy41_dot4::make_tab_s();
#else
constexpr uint32_t kAbi = kDownSetAbi;
using Lane = hy41_dot4::LaneF<VJ_HY_FMT>;
using Row = Lane::Row;
constexpr uint32_t kTabWords = hy41_dot4::fmt_tab_words(VJ_HY_FMT);
alignas(16) __constant__ constexpr hy41_dot4::FmtTab<VJ_HY_FMT> kTab = hy41_dot4::make_fmt_tab<VJ_HY_FMT>();
#endif
#else
constexpr uint32_t kAbi = kDownSetAbi;
using namespace hy41_down_dec;
#endif
constexpr uint32_t kLanes = kSetExperts * 32u, kCols = kSetExperts * 2u, kRowUb = kDownBlocks * exp_block_bytes(VJ_HY_FMT);
constexpr uint32_t kGroup = kLanes * kSets;
static_assert(kGroup == 512u && kSetExperts == 4u);
struct alignas(16) Mem {
    uint32_t tab[kTabWords ? kTabWords : 4u];
    uint32_t x[kSetExperts * 512u];                    // four words per quad: two FP16 pairs high, two rest
    float restore[kLanes];
    float part[(kSetPart + kSets) * kCols];
    uint32_t late;
};
// Keeps the 32-bit offsets of a lane in the block of their load: only then is the address "scalar base + 32-bit offset" and costs no addition.
__device__ __forceinline__ void pin(Lane& o) {
#ifndef HY41_EMU
    asm("" : "+v"(o.a));
#if VJ_HY_FMT == 23 || VJ_HY_FMT == 21
    asm("" : "+v"(o.h));
#endif
#if VJ_HY_FMT != 23
    asm("" : "+v"(o.b));
    asm("" : "+v"(o.d));
#endif
#endif
}
// old value of the counter in every lane of the wave (lane 0 asks)
__device__ __forceinline__ uint32_t arrive(G<uint32_t> c, uint32_t lane) {
    uint32_t v = 0u;
#ifdef HY41_EMU
    if (lane == 0u) v = atomicAdd(c, 1u);
    return uint32_t(::emu::wave_exchange(v)[0]);
#else
    __atomic_thread_fence(__ATOMIC_RELEASE);           // the partial sums are in the second-level cache
    if (lane == 0u) v = __atomic_fetch_add(c, 1u, __ATOMIC_RELAXED);
    return __builtin_amdgcn_readfirstlane(v);
#endif
}
// Waits until need gate/up groups of a set have arrived; the last of its waiting groups clears both words. One lane.
__device__ __forceinline__ bool wait_set(G<uint32_t> c, uint32_t need, uint32_t groups) {
#ifdef HY41_EMU
    if (c[0] < need) return false;
    if (atomicAdd(c + 8, 1u) == groups - 1u) c[8] = 0u, c[0] = 0u;
#else
    for (uint32_t i = 0; __atomic_load_n(c, __ATOMIC_RELAXED) < need; ++i) {
        if (i == kReadyPolls) return false;
        __builtin_amdgcn_s_sleep(2);
    }
    __atomic_thread_fence(__ATOMIC_ACQUIRE);           // drops old lines of a from the first-level cache
    if (__atomic_fetch_add(c + 8, 1u, __ATOMIC_RELAXED) == groups - 1u) {
        __atomic_store_n(c + 8, 0u, __ATOMIC_RELAXED);
        __atomic_store_n(c, 0u, __ATOMIC_RELAXED);
    }
#endif
    return true;
}
__device__ __forceinline__ float peer(G<const float> p) {
#ifdef HY41_EMU
    return *p;
#else
    return flt(__atomic_load_n(reinterpret_cast<G<const uint32_t>>(p), __ATOMIC_RELAXED));   // past the first-level cache
#endif
}
__device__ __forceinline__ void run(const DownSetArgs& k, uint32_t group, uint32_t tid, Mem& m) {
    if (k.abi != kAbi) return;
    if (k.tiles == 0u) return;
    const uint32_t set = group / k.tiles, tile = group % k.tiles;
    if (set >= kSets) return;
    const Q8Span u = q8_units(tile, k.q, k.rem, kQ8Store);
    if (u.n == 0u || u.n * kSets > kSetPart) return;
    const uint32_t first = u.first * kSets, rows = u.n * kSets;
    // ---- table, activations and the first weights are asked for together
    const auto tw = gp<const uint32_t>(reinterpret_cast<uint64_t>(kTab.w));
    for (uint32_t i = tid; i < kTabWords / 4u; i += kGroup) {
        uint4 tv;
        __builtin_memcpy(&tv, tw + 4u * i, 16);
        __builtin_memcpy(m.tab + 4u * i, &tv, 16);
    }
    const uint32_t L = tid % kLanes, stream = tid / kLanes, l = L & 15u, col = L >> 4;
    // The rows of a group advance together: one scalar pointer. What differs between the lanes (expert, stream, block) stays in their offsets.
    auto w = gp<const uint8_t>(k.w) + first * kRowUb;
#ifndef HY41_EMU
    asm("" : "+s"(w));
#endif
    const uint32_t base = gp<const uint32_t>(k.ids)[set * kSetExperts + (L >> 5)] * k.stride + stream * kRowUb;
#ifdef VJ_HY_DOT4
    Lane o(exp_off(VJ_HY_FMT, kDownBlocks, col & 1u, l), l, base);
#else
    Lane o(kDownBlocks, col & 1u, l, base);
#endif
    const float wt = gp<const float>(k.wt)[set * kSetExperts + (tid >> 7)];
    constexpr uint32_t D = VJ_HY_AHEAD + 1u;
    uint32_t left = u.n - 1u, todo = u.n;
    const auto step = [&] {
        w += left ? kRowUb * kSets : 0u;
#ifndef HY41_EMU
        asm("" : "+s"(w));                              // one scalar base per load, lanes add 32-bit offsets
#endif
        left -= left ? 1u : 0u;
    };
    Row r[D];
#pragma unroll
    for (uint32_t p = 0u; p + 1u < D; ++p) {
        pin(o);
        r[p] = o.fetch(w);
        step();
    }
    __builtin_amdgcn_sched_barrier(0);
    if (k.ready) {
        if (tid == 0u) m.late = wait_set(gp<uint32_t>(k.ready) + set * 16u, k.need, k.tiles) ? 0u : 1u;
        __syncthreads();
        if (m.late) {
            if (tid == 0u) *gp<uint32_t>(k.status) = 1u;
            return;
        }
    }
    float f[4];
#if defined(VJ_HY_DOT4) && VJ_HY_FMT == 23
    {   // part k of a lane takes every second of eight activations
        float e0[4], e1[4];
        const auto x = gp<const float>(k.a) + set * kSetExperts * 512u + (tid & ~1u) * 4u;
        __builtin_memcpy(e0, x, 16);
        __builtin_memcpy(e1, x + 4, 16);
        const bool odd = tid & 1u;
        f[0] = odd ? e0[1] : e0[0], f[1] = odd ? e0[3] : e0[2], f[2] = odd ? e1[1] : e1[0], f[3] = odd ? e1[3] : e1[2];
    }
#else
    __builtin_memcpy(f, gp<const float>(k.a) + set * kSetExperts * 512u + tid * 4u, 16);
#endif
    const uint32_t to = tid >> 2, part4 = tid & 3u;    // lane it is for, which quarter
    const uint32_t at = 4u * ((to & ~63u) * 4u + part4 * 64u + (to & 63u)), from = 4u * ((L & ~63u) * 4u + (L & 63u));
#ifdef VJ_HY_DOT4
    uint4 s;
    hy41_dot4::quad_act<VJ_HY_FMT>(f, wt, s);
    __builtin_memcpy(m.x + at, &s, 16);
    __syncthreads();
    hy41_dot4::ActState st;
#pragma unroll
    for (uint32_t c = 0; c < 4u; ++c) {
        uint4 v;
        __builtin_memcpy(&v, m.x + from + 256u * c, 16);
        st.x0[c] = v.x, st.x1[c] = v.y, st.x2[c] = v.z;
        if (c == 3u) st.s0_eff = flt(v.w);
    }
#if VJ_HY_FMT == 21
    o.prepare(st);
#endif
#else
    // ---- a quad prepares the 16 activations of one lane: weight, exact power of two for tiny ones, split into two FP16 parts
    float peak = 0.f;
#pragma unroll
    for (uint32_t i = 0; i < 4u; ++i) {
        f[i] *= wt;
        peak = fmaxf(peak, __builtin_fabsf(f[i]));
    }
    peak = fmaxf(peak, dpp<0xb1>(peak));
    peak = fmaxf(peak, dpp<0x4e>(peak));
    const float boost = peak < .5f ? 65536.f : 1.f;
    uint4 s;
    split2(f[0] * boost, f[1] * boost, s.x, s.z);
    split2(f[2] * boost, f[3] * boost, s.y, s.w);
    __builtin_memcpy(m.x + at, &s, 16);
    if (part4 == 0u) m.restore[to] = peak < .5f ? 1.f / 65536.f : 1.f;
    __syncthreads();
    uint32_t xh[8], xr[8];
#pragma unroll
    for (uint32_t c = 0; c < 4u; ++c) {
        uint4 v;
        __builtin_memcpy(&v, m.x + from + 256u * c, 16);
        xh[2u * c] = v.x, xh[2u * c + 1u] = v.y, xr[2u * c] = v.z, xr[2u * c + 1u] = v.w;
    }
    const float restore = m.restore[L];
#endif
    const Lds tab = lds_ptr(m.tab);
    // ---- rows first + stream, + kSets, ...
    uint32_t slotp = stream * kCols + col;
    float prev = 0.f;
    const auto put = [&](float v) {
        if (l == 15u) m.part[slotp] = v;
        slotp += kSets * kCols;
    };
#pragma nounroll
    for (;;) {
        bool done = false;
#pragma unroll
        for (uint32_t p = 0u; p < D; ++p) {
            pin(o);
            r[(p + D - 1u) % D] = o.fetch(w);
            step();
            __builtin_amdgcn_sched_barrier(0);
#ifdef VJ_HY_DOT4
            const float v = o.eval(r[p], st, tab);
#else
            const float v = o.eval(r[p], xh, xr, tab) * restore;
#endif
            put(sum16(prev));
            prev = v;
            if (--todo == 0u) {
                done = true;
                break;
            }
        }
        if (done) break;
    }
    put(sum16(prev));
    __syncthreads();
    // ---- sum of the set, then of all sets by the last group of these rows
    if (tid >= rows) return;
    const float* q = m.part + kSets * kCols + tid * kCols;
    const float mine = (((q[0] + q[1]) + q[2]) + q[3]) + (((q[4] + q[5]) + q[6]) + q[7]);
    const auto mid = gp<float>(k.mid);
    const uint32_t row = first + tid;
    mid[set * kDownUnits + row] = mine;
    if (arrive(gp<uint32_t>(k.cnt) + tile * (kSetPart / 64u) + (tid >> 6), tid & 63u) % kSets != kSets - 1u) return;
    float all[kSets];
#pragma unroll
    for (uint32_t i = 0; i < kSets; ++i) all[i] = peer(mid + i * kDownUnits + row);
    gp<float>(k.out)[row] = (all[0] + all[1]) + (all[2] + all[3]);
}
}  // namespace hy41_down_sets

extern "C" __global__ __launch_bounds__(512, 1) __attribute__((amdgpu_num_vgpr(VJ_HY_VGPR)))
void VJ_HY_NAME(vegajet::hy41::DownSetArgs k) {
    __shared__ hy41_down_sets::Mem scratch;
    hy41_down_sets::run(k, blockIdx.x, threadIdx.x, scratch);
}

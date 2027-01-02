// SPDX-License-Identifier: AGPL-3.0-only
// Launches of draft slots 1 and 2 that end at once when the slot is not needed, and the launch that decides it (core/hy41_draft_skip.hpp).
// The bodies are those of vj_hy41_draft_hs_bound, _hs_pick, _conf, _ar_cell, _pick_cell and _q8w16_1, word for word, with the group number as an argument.
#include "ops/kernels/hy41/vj_hy41_rows_q8s.hiph"
#include "core/hy41_draft.hpp"
#include "core/hy41_draft_screen.hpp"
#include "core/hy41_draft_skip.hpp"
#ifdef HY41_EMU
#define __expf expf
#endif
using namespace vegajet::hy41::draft;
namespace {
__device__ __forceinline__ uint64_t hs_mask(bool b) {
#ifdef HY41_EMU
    uint64_t m = 0; const uint64_t* e = ::emu::wave_exchange(b); for (int i = 0; i < 64; ++i) m |= e[i] << i; return m;
#else
    return __builtin_amdgcn_ballot_w64(b);
#endif
}
__device__ __forceinline__ float hs_max64(float v) { UN for (int d = 1; d < 64; d *= 2) v = fmaxf(v, __shfl_xor(v, d, 64)); return v; }
__device__ __forceinline__ float sum256(float v, float* lds) {   // all lanes of a 256-lane group get the sum
    lds[threadIdx.x] = v;
    __syncthreads();
    for (uint32_t s = 128; s > 0; s >>= 1) {
        if (threadIdx.x < s) lds[threadIdx.x] += lds[threadIdx.x + s];
        __syncthreads();
    }
    return lds[0];
}
__device__ __forceinline__ void bound(const HsBoundKA& a, uint32_t block) {
    __shared__ float red[4];
    const uint32_t lane = threadIdx.x & 63u, wave = threadIdx.x >> 6, grp = lane >> 4u, seg = lane & 15u;
    float n = 0.f;                                                       // |h|, rounded up
    UN for (uint32_t j = 0; j < 3u; ++j) {
        float f[4];
        __builtin_memcpy(f, gp<const float>(a.x) + (j * 256u + threadIdx.x) * 4u, 16);
        UN for (uint32_t i = 0; i < 4u; ++i) n = fmaf(f[i], f[i], n);
    }
    UN for (int d = 1; d < 64; d *= 2) n += __shfl_xor(n, d, 64);
    if (lane == 0u) red[wave] = n;
    __syncthreads();
    n = sqrtf(red[0] + red[1] + red[2] + red[3]) * kHeadNormUp;
    __syncthreads();
    const bool safe = n >= 1.e-10f && n <= 1.e10f;
    float l[8];
    __builtin_memcpy(l, gp<const float>(a.low) + seg * 8u, 32);
    float best = -INFINITY;
    for (uint32_t j = 0; j < 16u; ++j) {
        const uint32_t v = block * kHsRowsPerGroup + wave * 64u + j * 4u + grp;
        if (v >= a.rows) continue;                                       // rows is a multiple of 64: the same for the whole wave
        uint32_t q[4];
        __builtin_memcpy(q, gp<const uint32_t>(a.out) + (uint64_t(v) * 16u + seg) * 4u, 16);
        float s = 0.f;                                                   // order of vj_hy41_draft_headp
        UN for (uint32_t i = 0; i < 4u; ++i) {
            s = fmaf(simd::flt(q[i] << 16), l[2u * i], s);
            s = fmaf(simd::flt(q[i] & 0xffff0000u), l[2u * i + 1u], s);
        }
        UN for (int d = 1; d < 16; d *= 2) s += __shfl_xor(s, d, 64);
        if (seg == 0u) {
            const float b = gp<const float>(a.a)[v], e = gp<const float>(a.q + uint64_t(v / 64u) * kHeadTile + uint64_t(kHeadRecs) * kHeadRec + 256u)[v % 64u];
            // the sum with c rounds in S, in b + s and in the bounds: four roundings of at most |b| + |s| + width
            const float wide = safe ? n * e : INFINITY, d = wide + (fabsf(b) + fabsf(s) + wide) * 4.8e-7f, m = b + s;
            gp<float>(a.c)[v] = s;
            gp<float>(a.hi)[v] = m + d;
            best = fmaxf(best, m - d);
        }
    }
    best = hs_max64(best);
    if (lane == 0u) red[wave] = best;
    __syncthreads();
    if (threadIdx.x == 0u) gp<float>(a.thr)[block] = fmaxf(fmaxf(red[0], red[1]), fmaxf(red[2], red[3]));
}
__device__ __forceinline__ void pick_rows(const HsPickKA& a, uint32_t block) {
    typedef float F4 __attribute__((vector_size(16)));
    __shared__ draft::Best red[4];
    __shared__ F4 h[kDim / 4u];                                          // the hidden row: one trip to memory for all rows, on its way with the bounds
    UN for (uint32_t j = 0; j < 3u; ++j) h[j * 256u + threadIdx.x] = gp<const F4>(a.x)[j * 256u + threadIdx.x];
    const uint32_t lane = threadIdx.x & 63u, wave = threadIdx.x >> 6, sub = lane >> 4u, seg = lane & 15u;
    const uint32_t tiles = a.rows / 64u, groups = (a.rows + kHsRowsPerGroup - 1u) / kHsRowsPerGroup;
    float thr = -INFINITY;
    for (uint32_t i = lane; i < groups; i += 64u) thr = fmaxf(thr, gp<const float>(a.thr)[i]);
    thr = hs_max64(thr);
    __syncthreads();
    float value = -INFINITY;
    uint32_t id = 0xffffffffu;
    for (uint32_t t = block * 4u + wave; t < tiles; t += kHsPickGroups * 4u) {
        uint64_t m = hs_mask(!(gp<const float>(a.hi)[t * 64u + lane] < thr));       // a NaN stays in
        while (m) {
            uint32_t r[4]; uint32_t have = 0u;                           // up to four rows at once, 16 lanes each
            UN for (uint32_t i = 0; i < 4u; ++i) { r[i] = t * 64u; if (m) { r[i] += uint32_t(__builtin_ctzll(m)); m &= m - 1u; have = i + 1u; } }
            const uint32_t v = sub == 0u ? r[0] : sub == 1u ? r[1] : sub == 2u ? r[2] : r[3];
            const auto w = gp<const uint32_t>(a.w) + uint64_t(v) * (kDim / 2u);
            float s = 0.f;                                               // order of vj_hy41_draft_shlds2
#pragma nounroll
            for (uint32_t c0 = 0; c0 < kDim; c0 += 1536u) {
                uint32_t p[12][4];
                UN for (uint32_t k = 0; k < 12u; ++k) __builtin_memcpy(p[k], w + (c0 + k * 128u) / 2u + seg * 4u, 16);
                UN for (uint32_t k = 0; k < 12u; ++k) {
                    const uint32_t at = (c0 + k * 128u + seg * 8u) / 4u;
                    const F4 x0 = h[at], x1 = h[at + 1u];
                    const float x[8] = {x0[0], x0[1], x0[2], x0[3], x1[0], x1[1], x1[2], x1[3]};
                    UN for (uint32_t i = 0; i < 4u; ++i) {
                        s = fmaf(simd::flt(p[k][i] << 16), x[2u * i], s);
                        s = fmaf(simd::flt(p[k][i] & 0xffff0000u), x[2u * i + 1u], s);
                    }
                }
            }
            UN for (int d = 1; d < 16; d *= 2) s += __shfl_xor(s, d, 64);
            if (seg == 0u && sub < have) {
                const float y = s + gp<const float>(a.c)[v];
                if (y > value || (y == value && v + a.first < id)) value = y, id = v + a.first;
            }
        }
    }
    UN for (int d = 16; d < 64; d *= 2) {                                // best of the four lanes that hold one
        const float y = __shfl_xor(value, d, 64); const uint32_t i = __shfl_xor(id, d, 64);
        if (y > value || (y == value && i < id)) value = y, id = i;
    }
    if (lane == 0u) red[wave].value = value, red[wave].id = id;
    __syncthreads();
    if (threadIdx.x) return;
    draft::Best b = red[0];
    UN for (uint32_t i = 1; i < 4u; ++i) if (red[i].value > b.value || (red[i].value == b.value && red[i].id < b.id)) b = red[i];
    gp<draft::Best>(a.part)[block] = b;
}
__device__ __forceinline__ void conf(const ConfKA& a, uint32_t block) {
    __shared__ float lds[256];
    float s = 0.0f;
    for (uint32_t i = threadIdx.x; i < kDim + kLcRank; i += 256) {
        const float x = i < kDim ? gp<const float>(a.h)[i] : gp<const float>(a.low)[i - kDim];
        s = fmaf(gp<const float>(a.w)[i], x, s);
    }
    const float c = sum256(s, lds) + gp<const float>(a.b)[0];
    if (threadIdx.x == 0) gp<float>(a.c)[0] = 1.0f / (1.0f + __expf(-c));
}
}  // namespace
namespace slot_cells {                                                  // of vj_hy41_draft_ex.hip
using vegajet::hy41::draft::Best;
typedef uint32_t U4 __attribute__((vector_size(16)));
#ifdef HY41_EMU
static __device__ __forceinline__ U4 nt_load(uint64_t p) { U4 u; __builtin_memcpy(&u, reinterpret_cast<const void*>(p), 16); return u; }
static __device__ __forceinline__ void nt_store(uint64_t p, U4 u) { __builtin_memcpy(reinterpret_cast<void*>(p), &u, 16); }
static __device__ __forceinline__ uint32_t nt_load_u32(uint64_t p) { uint32_t v; __builtin_memcpy(&v, reinterpret_cast<const void*>(p), 4); return v; }
static __device__ __forceinline__ void nt_store_u32(uint64_t p, uint32_t v) { __builtin_memcpy(reinterpret_cast<void*>(p), &v, 4); }
#else
using G4 = U4 __attribute__((address_space(1)))*;
static __device__ __forceinline__ U4 nt_load(uint64_t p) { return __builtin_nontemporal_load(reinterpret_cast<G4>(p)); }
static __device__ __forceinline__ void nt_store(uint64_t p, U4 u) { __builtin_nontemporal_store(u, reinterpret_cast<G4>(p)); }
static __device__ __forceinline__ uint32_t nt_load_u32(uint64_t p) { return __builtin_nontemporal_load(reinterpret_cast<G<uint32_t>>(p)); }
static __device__ __forceinline__ void nt_store_u32(uint64_t p, uint32_t v) { __builtin_nontemporal_store(v, reinterpret_cast<G<uint32_t>>(p)); }
#endif
static __device__ __forceinline__ bool failed(uint64_t status) { return status && nt_load_u32(status) != 0u; }
static __device__ __forceinline__ uint32_t fbits(float f) { return __builtin_bit_cast(uint32_t, f); }
static __device__ __forceinline__ float bitsf(uint32_t u) { return __builtin_bit_cast(float, u); }
static __device__ __forceinline__ bool cell_valid(const U4& c, uint32_t tag) { return c[3] == cell_check(c[0], c[1], c[2], tag); }
static __device__ __forceinline__ U4 make_cell(uint32_t a, uint32_t b, uint32_t c, uint32_t tag) {
    U4 u; u[0] = a, u[1] = b, u[2] = c, u[3] = cell_check(a, b, c, tag); return u;
}
__device__ __forceinline__ void ar_cell(const DraftSumKA& a, uint32_t block) {
    const uint32_t cell = block * 256u + threadIdx.x, cells = (a.n + 2u) / 3u;
    if (cell >= cells) return;
    const uint32_t i0 = cell * 3u;
    if (failed(a.status)) {
        if (i0 < a.n) gp<float>(a.values)[i0] = 0.0f;
        if (i0 + 1u < a.n) gp<float>(a.values)[i0 + 1u] = 0.0f;
        if (i0 + 2u < a.n) gp<float>(a.values)[i0 + 2u] = 0.0f;
        return;
    }
    const uint32_t me = a.card, p0 = me == 0u ? 1u : 0u, p1 = me == 2u ? 1u : 2u;
    const float own0 = i0 < a.n ? gp<const float>(a.values)[i0] : 0.0f;
    const float own1 = i0 + 1u < a.n ? gp<const float>(a.values)[i0 + 1u] : 0.0f;
    const float own2 = i0 + 2u < a.n ? gp<const float>(a.values)[i0 + 2u] : 0.0f;
    const U4 cello = make_cell(fbits(own0), fbits(own1), fbits(own2), a.tag);
    if (a.tx[p0]) nt_store(a.tx[p0] + uint64_t(cell) * 16u, cello);
    if (a.tx[p1]) nt_store(a.tx[p1] + uint64_t(cell) * 16u, cello);
    U4 u, w;
#ifdef HY41_EMU
    u = nt_load(a.rx[p0] + uint64_t(cell) * 16u);
    w = nt_load(a.rx[p1] + uint64_t(cell) * 16u);
    if (!cell_valid(u, a.tag) || !cell_valid(w, a.tag)) {
        if (a.status) nt_store_u32(a.status, 1u);
        if (i0 < a.n) gp<float>(a.values)[i0] = 0.0f;
        if (i0 + 1u < a.n) gp<float>(a.values)[i0 + 1u] = 0.0f;
        if (i0 + 2u < a.n) gp<float>(a.values)[i0 + 2u] = 0.0f;
        return;
    }
#else
    const uint64_t start = __builtin_amdgcn_s_memrealtime();
    for (;;) {
        u = nt_load(a.rx[p0] + uint64_t(cell) * 16u);
        w = nt_load(a.rx[p1] + uint64_t(cell) * 16u);
        if (cell_valid(u, a.tag) && cell_valid(w, a.tag)) break;
        if (__builtin_amdgcn_s_memrealtime() - start > 5000000ull) {
            if (a.status) nt_store_u32(a.status, 1u);
            if (i0 < a.n) gp<float>(a.values)[i0] = 0.0f;
            if (i0 + 1u < a.n) gp<float>(a.values)[i0 + 1u] = 0.0f;
            if (i0 + 2u < a.n) gp<float>(a.values)[i0 + 2u] = 0.0f;
            return;
        }
    }
#endif
    const auto add3 = [&](float own, uint32_t ub, uint32_t wb) -> float {
        if (me == 0u) return (own + bitsf(ub)) + bitsf(wb);
        if (me == 1u) return (bitsf(ub) + own) + bitsf(wb);
        return (bitsf(ub) + bitsf(wb)) + own;
    };
    const float s0 = add3(own0, u[0], w[0]), s1 = add3(own1, u[1], w[1]), s2 = add3(own2, u[2], w[2]);
    float sc = 1.0f;
    if (a.scale) sc = gp<const float>(a.scale)[0];
    if (i0 < a.n) gp<float>(a.values)[i0] = s0 * sc;
    if (i0 + 1u < a.n) gp<float>(a.values)[i0 + 1u] = s1 * sc;
    if (i0 + 2u < a.n) gp<float>(a.values)[i0 + 2u] = s2 * sc;
}
__device__ __forceinline__ void pick_cell(const DraftPickKA& a, uint32_t block) {
    if (threadIdx.x != 0u) return;
    if (failed(a.status)) { gp<uint32_t>(a.picked)[a.slot] = 0u; return; }
    Best best{-INFINITY, kVocab};
    for (uint32_t i = 0; i < a.count; ++i) {
        const Best v = gp<const Best>(a.parts)[i];
        if (v.value > best.value || (v.value == best.value && v.id < best.id)) best = v;
    }
    const uint32_t me = a.card, p0 = me == 0u ? 1u : 0u, p1 = me == 2u ? 1u : 2u;
    const U4 own = make_cell(fbits(best.value), best.id, 0u, a.tag);
    if (a.tx[p0]) nt_store(a.tx[p0], own);
    if (a.tx[p1]) nt_store(a.tx[p1], own);
    U4 u, w;
#ifdef HY41_EMU
    u = nt_load(a.rx[p0]);
    w = nt_load(a.rx[p1]);
    if (!cell_valid(u, a.tag) || !cell_valid(w, a.tag)) {
        if (a.status) nt_store_u32(a.status, 1u);
        gp<uint32_t>(a.picked)[a.slot] = 0u;
        return;
    }
#else
    const uint64_t start = __builtin_amdgcn_s_memrealtime();
    for (;;) {
        u = nt_load(a.rx[p0]);
        w = nt_load(a.rx[p1]);
        if (cell_valid(u, a.tag) && cell_valid(w, a.tag)) break;
        if (__builtin_amdgcn_s_memrealtime() - start > 5000000ull) {
            if (a.status) nt_store_u32(a.status, 1u);
            gp<uint32_t>(a.picked)[a.slot] = 0u;
            return;
        }
    }
#endif
    for (uint32_t p = 0; p < 2u; ++p) {
        const U4& c = p ? w : u;
        const Best v{bitsf(c[0]), c[1]};
        if (v.value > best.value || (v.value == best.value && v.id < best.id)) best = v;
    }
    gp<uint32_t>(a.picked)[a.slot] = best.id;
}
}  // namespace slot_cells
namespace {
// The bounds with four loads a wave under way instead of one: the same groups, the same 16 lanes and order of sums a row, the same |h|.
// The plain form waits for each of its 16 loads of 1 KB: 330 GB/s MEASURED of 842.
__device__ __forceinline__ void bound_wide(const HsBoundKA& a, uint32_t block) {
    constexpr uint32_t A = 4u;
    __shared__ float red[4];
    const uint32_t lane = threadIdx.x & 63u, wave = threadIdx.x >> 6, grp = lane >> 4u, seg = lane & 15u;
    const uint32_t v0 = block * kHsRowsPerGroup + wave * 64u + grp;
    const bool some = v0 - grp < a.rows;                                 // rows is a multiple of 64: the same for the whole wave
    uint32_t q[A][4]; float bb[A], ee[A];
    const uint32_t turn = q8s::uniform(block * 4u + wave) * 4u;            // neighbours start at other places of their 16 KB, so they do not all ask the same memory channels at once
    const auto ask = [&](uint32_t j) {
        const uint32_t v = v0 + ((j + turn) & 15u) * 4u;
        __builtin_memcpy(q[j % A], gp<const uint32_t>(a.out) + (uint64_t(v) * 16u + seg) * 4u, 16);
        bb[j % A] = gp<const float>(a.a)[v], ee[j % A] = gp<const float>(a.q + uint64_t(v / 64u) * kHeadTile + uint64_t(kHeadRecs) * kHeadRec + 256u)[v % 64u];
    };
#ifdef HY41_EMU
#define HS_KEEP
#else
#define HS_KEEP __builtin_amdgcn_sched_barrier(0);
#endif
    if (some) UN for (uint32_t j = 0; j < A; ++j) ask(j);
    HS_KEEP
    float n = 0.f;                                                       // |h|, rounded up
    UN for (uint32_t j = 0; j < 3u; ++j) {
        float f[4];
        __builtin_memcpy(f, gp<const float>(a.x) + (j * 256u + threadIdx.x) * 4u, 16);
        UN for (uint32_t i = 0; i < 4u; ++i) n = fmaf(f[i], f[i], n);
    }
    UN for (int d = 1; d < 64; d *= 2) n += __shfl_xor(n, d, 64);
    if (lane == 0u) red[wave] = n;
    __syncthreads();
    n = sqrtf(red[0] + red[1] + red[2] + red[3]) * kHeadNormUp;
    __syncthreads();
    const bool safe = n >= 1.e-10f && n <= 1.e10f;
    float best = -INFINITY;
    if (some) {
        float l[8];
        __builtin_memcpy(l, gp<const float>(a.low) + seg * 8u, 32);
        UN for (uint32_t j = 0; j < 16u; ++j) {
            const uint32_t k = j % A, v = v0 + ((j + turn) & 15u) * 4u;
            float s = 0.f;                                               // order of vj_hy41_draft_headp
            UN for (uint32_t i = 0; i < 4u; ++i) {
                s = fmaf(simd::flt(q[k][i] << 16), l[2u * i], s);
                s = fmaf(simd::flt(q[k][i] & 0xffff0000u), l[2u * i + 1u], s);
            }
            const float b = bb[k], e = ee[k];
            HS_KEEP
            if (j + A < 16u) ask(j + A);
            HS_KEEP
            UN for (int d = 1; d < 16; d *= 2) s += __shfl_xor(s, d, 64);
            const float wide = safe ? n * e : INFINITY, d = wide + (fabsf(b) + fabsf(s) + wide) * 4.8e-7f, m = b + s;
            if (seg == 0u) {
                gp<float>(a.c)[v] = s;
                gp<float>(a.hi)[v] = m + d;
                best = fmaxf(best, m - d);
            }
        }
    }
    best = hs_max64(best);
    if (lane == 0u) red[wave] = best;
    __syncthreads();
    if (threadIdx.x == 0u) gp<float>(a.thr)[block] = fmaxf(fmaxf(red[0], red[1]), fmaxf(red[2], red[3]));
}
// The same answer for all groups of a launch: the word was written by a launch before it.
__device__ __forceinline__ bool idle(uint64_t stop, uint32_t slot) { return *gp<const volatile uint32_t>(stop) <= slot; }
}  // namespace

template <bool W> __device__ __forceinline__ void bound_stop(const DraftStopKA& k) {
    if (k.slot && idle(k.stop, k.slot)) return;
    const uint32_t groups = (k.a.b.rows + kHsRowsPerGroup - 1u) / kHsRowsPerGroup;
    if (blockIdx.x < groups) { if constexpr (W) bound_wide(k.a.b, blockIdx.x); else bound(k.a.b, blockIdx.x); return; }
    conf(k.a.c, 0u);
    if (threadIdx.x) return;                                             // thread 0 has written the confidence itself
    const auto c = gp<volatile float>(k.a.c.c - uint64_t(k.slot) * 4u);
    float p = 1.0f;
    for (uint32_t m = 0; m <= k.slot; ++m) p *= c[m];
    const bool enough = !(p >= k.limit);
    if (enough) for (uint32_t m = k.slot + 1u; m < kDraftSlots; ++m) { c[m] = 0.0f; gp<uint32_t>(k.picked)[m] = kDraftSkipped; }
    if (enough || !k.slot) *gp<volatile uint32_t>(k.stop) = enough ? k.slot + 1u : kDraftSlots;
}
extern "C" __global__ __launch_bounds__(256) void vj_hy41_draft_bound_stop(DraftStopKA k) { bound_stop<false>(k); }
extern "C" __global__ __launch_bounds__(256) void vj_hy41_draft_bound_wide(DraftStopKA k) { bound_stop<true>(k); }
extern "C" __global__ __launch_bounds__(1024, 1) __attribute__((amdgpu_num_vgpr(64))) void vj_hy41_draft_q8w16_s(DraftGatedKA<RowsQ8sKA> g) { if (!idle(g.stop, g.slot)) rows_q8s<1u, 16u, 3072u>(g.a); }
extern "C" __global__ __launch_bounds__(256) void vj_hy41_draft_hs_pick_s(DraftGatedKA<HsPickKA> g) { if (!idle(g.stop, g.slot)) pick_rows(g.a, blockIdx.x); }
extern "C" __global__ __launch_bounds__(256) void vj_hy41_draft_ar_cell_s(DraftGatedKA<DraftSumKA> g) { if (!idle(g.stop, g.slot)) slot_cells::ar_cell(g.a, blockIdx.x); }
extern "C" __global__ __launch_bounds__(64) void vj_hy41_draft_pick_cell_s(DraftGatedKA<DraftPickKA> g) { if (!idle(g.stop, g.slot)) slot_cells::pick_cell(g.a, blockIdx.x); }

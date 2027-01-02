// SPDX-License-Identifier: AGPL-3.0-only
// Head of the draft step by the int8 screen of the output matrix (core/hy41_draft_screen.hpp has the bound and the arguments).
//   hs_rows3  one group per tile of 64 rows, 8 waves of 6 records, three activation vectors in one pass over the int8 weights
//   hs_bound  256 rows a group: correction c, upper bound of every row, largest lower bound of the group
//   hs_pick   60 groups: rows at or above the threshold exactly, best of each group
#include "ops/kernels/hy41/vj_hy41_rows_q8s.hiph"
#include "core/hy41_draft.hpp"
#include "core/hy41_draft_screen.hpp"

namespace {
constexpr uint32_t HW = 8u, HN = kHeadRecs / HW;
static_assert(HN * HW == kHeadRecs);
__device__ __forceinline__ uint4 hs_step(uint64_t w, uint32_t p) {
    uint4 v;
    __builtin_memcpy(&v, simd::gp<const uint8_t>(w) + ((threadIdx.x & 63u) << 4) + p * 1024u, 16);
    return v;
}
__device__ __forceinline__ uint64_t hs_mask(bool b) {
#ifdef HY41_EMU
    uint64_t m = 0; const uint64_t* e = ::emu::wave_exchange(b); for (int i = 0; i < 64; ++i) m |= e[i] << i; return m;
#else
    return __builtin_amdgcn_ballot_w64(b);
#endif
}
__device__ __forceinline__ float hs_max64(float v) { UN for (int d = 1; d < 64; d *= 2) v = fmaxf(v, __shfl_xor(v, d, 64)); return v; }
}  // namespace

extern "C" __global__ __launch_bounds__(HW * 64, 1) __attribute__((amdgpu_num_vgpr(40))) void vj_hy41_draft_hs_rows3(HsRowsKA a) {
    constexpr uint32_t K = 3u, C = 8u;
    __shared__ float part[HW * 64u * K];
    const uint32_t t = q8s::uniform(blockIdx.x), lane = threadIdx.x & 63u, wave = q8s::uniform(threadIdx.x >> 6);
    if (t >= a.rows / 64u) return;
    const uint64_t tile = a.q + uint64_t(t) * kHeadTile;
    uint64_t w = tile + uint64_t(wave * HN) * kHeadRec;
    auto xp = q8s::cp(a.x + uint64_t(wave * HN * 64u) * 4u);
    Two<K, C> xs;
    xs.b[0] = ask<K, C, kDim>(xp);
    __builtin_amdgcn_sched_barrier(0);
    uint4 q[4];
    UN for (uint32_t p = 0; p < 4u; ++p) q[p] = hs_step(w, p);
    float v[K] = {0.f, 0.f, 0.f};
#pragma nounroll
    for (uint32_t n = HN; n; --n) {
        const bool more = n > 1u;
        UN for (uint32_t c = 0; c < 64u / C; ++c) {
            const uint32_t col = c * C, p = col / 16u;
            auto& cur = xs.b[c & 1u];
            settle(cur.r);
            const Buf<K, C> use = cur;
            xs.b[(c & 1u) ^ 1u] = ask<K, C, kDim>(c + 1u < 64u / C || more ? xp + col + C : xp);
            __builtin_amdgcn_sched_barrier(0);
            UN for (uint32_t i = 0; i < C; i += 4u) {
                const uint32_t ws[4] = {q[p].x, q[p].y, q[p].z, q[p].w};
                float f[K][4];
                UN for (uint32_t r = 0; r < K; ++r) UN for (uint32_t j = 0; j < 4u; ++j) f[r][j] = use.r[r][i + j];
                dot4k<true, K>(ws[(col + i) % 16u / 4u], f, v);
            }
            __builtin_amdgcn_sched_barrier(0);
            if ((col + C) % 16u == 0u) q[p] = hs_step(more ? w + kHeadRec : w, p);     // step p of the next record; at the end a repeat
            __builtin_amdgcn_sched_barrier(0);
        }
        w += kHeadRec;
        xp += 64;
    }
    UN for (uint32_t r = 0; r < K; ++r) part[(r * HW + wave) * 64u + lane] = v[r];
    __syncthreads();
    if (wave >= K) return;
    const uint32_t at = wave * HW * 64u + lane;
    float s = part[at];
    UN for (uint32_t j = 1u; j < HW; ++j) s += part[at + j * 64u];
    gp<float>(a.y)[wave * a.rows + t * 64u + lane] = s * gp<const float>(tile + uint64_t(kHeadRecs) * kHeadRec)[lane];
}

extern "C" __global__ __launch_bounds__(256) void vj_hy41_draft_hs_bound(HsBoundKA a) {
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
        const uint32_t v = blockIdx.x * kHsRowsPerGroup + wave * 64u + j * 4u + grp;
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
    if (threadIdx.x == 0u) gp<float>(a.thr)[blockIdx.x] = fmaxf(fmaxf(red[0], red[1]), fmaxf(red[2], red[3]));
}

extern "C" __global__ __launch_bounds__(256) void vj_hy41_draft_hs_pick(HsPickKA a) {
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
    for (uint32_t t = blockIdx.x * 4u + wave; t < tiles; t += kHsPickGroups * 4u) {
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
    gp<draft::Best>(a.part)[blockIdx.x] = b;
}

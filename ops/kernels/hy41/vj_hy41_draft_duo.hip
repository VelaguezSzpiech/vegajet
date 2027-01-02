// SPDX-License-Identifier: AGPL-3.0-only
// Two or more small jobs of the draft step in one launch (core/hy41_draft_duo.hpp). The bodies are those of vj_hy41_draft_normv, _append, _hs_bound, _conf and _copy,
// word for word, with the group number as an argument; tests/test_hy41_draft_duo.cpp compares them with the originals.
#include "ops/kernels/hy41/vj_hy41_draft_common.hiph"
#include "core/hy41_draft_duo.hpp"
using namespace vegajet::hy41;
using namespace vegajet::hy41::draft;
namespace {
typedef float FV4 __attribute__((vector_size(16)));
__device__ __forceinline__ float turned(float own, float other, float co, float si, uint32_t odd) { return odd ? own * co + other * si : own * co - other * si; }
__device__ __forceinline__ float wave_sum64v(float q) {
UNROLL
    for (uint32_t d = 32u; d; d >>= 1) q += __shfl_xor(q, d);
    return q;
}
__device__ __forceinline__ float sum256v(float q, float* lds) {
    q = wave_sum64v(q);
    if ((threadIdx.x & 63u) == 0u) lds[threadIdx.x >> 6] = q;
    __syncthreads();
    return (lds[0] + lds[1]) + (lds[2] + lds[3]);
}

__device__ __forceinline__ float sum256(float v, float* lds) {   // all lanes of a 256-lane group get the sum
    lds[threadIdx.x] = v;
    __syncthreads();
    for (uint32_t s = 128; s > 0; s >>= 1) {
        if (threadIdx.x < s) lds[threadIdx.x] += lds[threadIdx.x + s];
        __syncthreads();
    }
    return lds[0];
}
__device__ __forceinline__ float hs_max64(float v) { UNROLL for (int d = 1; d < 64; d *= 2) v = fmaxf(v, __shfl_xor(v, d, 64)); return v; }
__device__ __forceinline__ void normv(const NormKA& a, uint32_t block) {
    __shared__ float wsum[4];
    const uint32_t m = block, lane = threadIdx.x;
    if (m >= a.M || (a.n & 3u)) return;
    const uint32_t n4 = a.n / 4u;
    const uint64_t base4 = uint64_t(m) * n4;
    const bool has_add = a.add != 0, has_sum = a.sum_out != 0;
    const G<const FV4> x4 = gp<const FV4>(a.x) + base4;
    const G<const FV4> a4 = gp<const FV4>(has_add ? a.add : a.x) + base4;
    G<FV4> o4 = gp<FV4>(a.out) + base4;
    G<FV4> s4 = gp<FV4>(has_sum ? a.sum_out : a.out) + base4;
    float q = 0.0f;
    for (uint32_t j = lane; j < n4; j += 256u) {
        const FV4 xv = x4[j];
        if (has_add) {
            const FV4 av = a4[j];
            const float v0 = xv[0] + av[0], v1 = xv[1] + av[1], v2 = xv[2] + av[2], v3 = xv[3] + av[3];
            q = fmaf(v0, v0, q); q = fmaf(v1, v1, q); q = fmaf(v2, v2, q); q = fmaf(v3, v3, q);
        } else {
            q = fmaf(xv[0], xv[0], q); q = fmaf(xv[1], xv[1], q); q = fmaf(xv[2], xv[2], q); q = fmaf(xv[3], xv[3], q);
        }
    }
    const float scale = rsqrtf(sum256v(q, wsum) / float(a.n) + kRmsEps);
    const G<const FV4> w4 = gp<const FV4>(a.w);
    for (uint32_t j = lane; j < n4; j += 256u) {
        const FV4 xv = x4[j];
        float v0 = xv[0], v1 = xv[1], v2 = xv[2], v3 = xv[3];
        if (has_add) { const FV4 av = a4[j]; v0 += av[0]; v1 += av[1]; v2 += av[2]; v3 += av[3]; }
        if (has_sum) { FV4 sv; sv[0] = v0; sv[1] = v1; sv[2] = v2; sv[3] = v3; s4[j] = sv; }
        const FV4 wv = w4[j];
        FV4 ov;
        ov[0] = (v0 * scale) * wv[0]; ov[1] = (v1 * scale) * wv[1];
        ov[2] = (v2 * scale) * wv[2]; ov[3] = (v3 * scale) * wv[3];
        o4[j] = ov;
    }
}
__device__ __forceinline__ void append(const AppendKA& a, uint32_t block) {
    __shared__ float lds[256];
    const uint32_t m = block, lane = threadIdx.x, pos = a.anchor + m;
    if (m >= a.M) return;
    G<const float> kv = gp<const float>(a.kv) + uint64_t(m) * kKvRow;
    const float x0 = kv[2 * lane], x1 = kv[2 * lane + 1];
    lds[lane] = x0 * x0 + x1 * x1;
    __syncthreads();
    for (uint32_t s = 128; s > 0; s >>= 1) {
        if (lane < s) lds[lane] += lds[lane + s];
        __syncthreads();
    }
    const float scale = rsqrtf(lds[0] * (1.0f / kKvRank) + kRmsEps);
    G<_Float16> c = gp<_Float16>(a.cache);
    G<const float> g = gp<const float>(a.kv_norm);
    c[sparse_at(pos, 2 * lane)] = _Float16(x0 * scale * g[2 * lane]);
    c[sparse_at(pos, 2 * lane + 1)] = _Float16(x1 * scale * g[2 * lane + 1]);
    if (lane < kRot) {
        const uint32_t pair = lane >> 1, odd = lane & 1;
        G<const float> r = gp<const float>(a.rope) + uint64_t(m) * 64;
        c[sparse_at(pos, kKvRank + lane)] = _Float16(turned(kv[kKvRank + lane], kv[kKvRank + (lane ^ 1)], r[2 * pair], r[2 * pair + 1], odd));
    }
}
__device__ __forceinline__ void bound(const HsBoundKA& a, uint32_t block) {
    __shared__ float red[4];
    const uint32_t lane = threadIdx.x & 63u, wave = threadIdx.x >> 6, grp = lane >> 4u, seg = lane & 15u;
    float n = 0.f;                                                       // |h|, rounded up
    UNROLL for (uint32_t j = 0; j < 3u; ++j) {
        float f[4];
        __builtin_memcpy(f, gp<const float>(a.x) + (j * 256u + threadIdx.x) * 4u, 16);
        UNROLL for (uint32_t i = 0; i < 4u; ++i) n = fmaf(f[i], f[i], n);
    }
    UNROLL for (int d = 1; d < 64; d *= 2) n += __shfl_xor(n, d, 64);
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
        UNROLL for (uint32_t i = 0; i < 4u; ++i) {
            s = fmaf(__uint_as_float(q[i] << 16), l[2u * i], s);
            s = fmaf(__uint_as_float(q[i] & 0xffff0000u), l[2u * i + 1u], s);
        }
        UNROLL for (int d = 1; d < 16; d *= 2) s += __shfl_xor(s, d, 64);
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
__device__ __forceinline__ void copy(const DraftCopyKA& a, uint32_t block) {
    const uint32_t i = block * 256u + threadIdx.x;
    if (i < a.words) gp<uint32_t>(a.dst)[i] = gp<uint32_t>(a.src)[i];
}
}  // namespace

extern "C" __global__ __launch_bounds__(256) void vj_hy41_draft_start(DraftStartKA a) {
    const uint32_t g = blockIdx.x, copies = (a.copy.words + 255u) / 256u;
    if (g < copies) { copy(a.copy, g); return; }
    if (g - copies >= 3u) return;
    const NormKA k = g == copies ? a.n[0] : g == copies + 1u ? a.n[1] : a.n[2];
    normv(k, 0u);
}
extern "C" __global__ __launch_bounds__(256) void vj_hy41_draft_qa_append(DraftQaAppendKA a) {
    if (blockIdx.x < a.n.M) normv(a.n, blockIdx.x); else append(a.a, blockIdx.x - a.n.M);
}
extern "C" __global__ __launch_bounds__(256) void vj_hy41_draft_bound_conf(DraftBoundConfKA a) {
    const uint32_t groups = (a.b.rows + kHsRowsPerGroup - 1u) / kHsRowsPerGroup;
    if (blockIdx.x < groups) bound(a.b, blockIdx.x); else conf(a.c, 0u);
}
extern "C" __global__ __launch_bounds__(256) void vj_hy41_draft_results(DraftResultsKA a) {
    const DraftCopyKA k = blockIdx.x == 0u ? a.c[0] : blockIdx.x == 1u ? a.c[1] : a.c[2];
    if (blockIdx.x < 3u) copy(k, 0u);
}

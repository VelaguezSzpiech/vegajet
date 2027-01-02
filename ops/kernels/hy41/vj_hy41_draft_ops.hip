// SPDX-License-Identifier: AGPL-3.0-only
// DFly2.1: norms with residual add, SwiGLU product, block fusion, low-rank head correction with local argmax, confidence.
#include "ops/kernels/hy41/vj_hy41_draft_common.hiph"
#include "core/hy41_draft.hpp"

using namespace vegajet::hy41;
using namespace vegajet::hy41::draft;

__device__ __forceinline__ float sum256(float v, float* lds) {   // all lanes of a 256-lane group get the sum
    lds[threadIdx.x] = v;
    __syncthreads();
    for (uint32_t s = 128; s > 0; s >>= 1) {
        if (threadIdx.x < s) lds[threadIdx.x] += lds[threadIdx.x + s];
        __syncthreads();
    }
    return lds[0];
}
__device__ __forceinline__ float silu(float x) { return x / (1.0f + __expf(-x)); }

extern "C" __global__ void __launch_bounds__(256) vj_hy41_draft_norm(NormKA a) {
    __shared__ float lds[256];
    const uint32_t m = blockIdx.x, lane = threadIdx.x;
    if (m >= a.M) return;
    // two passes over the row (at most 24 KB): holding it in registers would need scratch
    const uint64_t base = uint64_t(m) * a.n;
    auto value = [&](uint32_t i) {
        float v = gp<const float>(a.x)[base + i];
        if (a.add) v += gp<const float>(a.add)[base + i];
        return v;
    };
    float q = 0.0f;
    for (uint32_t i = lane; i < a.n; i += 256) { const float v = value(i); q = fmaf(v, v, q); }
    const float scale = rsqrtf(sum256(q, lds) / float(a.n) + kRmsEps);
    for (uint32_t i = lane; i < a.n; i += 256) {
        const float v = value(i);                                 // sum_out may be x or add itself: read, then write
        if (a.sum_out) gp<float>(a.sum_out)[base + i] = v;
        gp<float>(a.out)[base + i] = v * scale * gp<const float>(a.w)[i];
    }
}

extern "C" __global__ void __launch_bounds__(256) vj_hy41_draft_silu(SiluKA a) {
    const uint32_t i = blockIdx.x * 256u + threadIdx.x;
    if (i >= a.n) return;
    gp<float>(a.a)[i] = silu(gp<const float>(a.g)[i]) * gp<const float>(a.u)[i];
}

extern "C" __global__ void __launch_bounds__(256) vj_hy41_draft_fuse(FuseKA a) {
    const uint32_t i = blockIdx.x * 256u + threadIdx.x;          // 3 * kDim = 36 * 256
    const uint32_t m = i / kDim, c = i % kDim;
    if (m >= 3u || m >= a.M) return;
    const uint64_t gate = m == 0u ? a.gate0 : m == 1u ? a.gate1 : a.gate2;
    gp<float>(a.e)[i] += gp<const float>(gate)[c] * gp<const float>(a.f)[c];
}

extern "C" __global__ void __launch_bounds__(256) vj_hy41_draft_head(HeadKA a) {
    __shared__ float low[kLcRank];
    __shared__ float val[kHeadGroup];
    __shared__ uint32_t idx[kHeadGroup];
    const uint32_t lane = threadIdx.x, v = blockIdx.x * kHeadGroup + lane;
    if (lane < kLcRank) low[lane] = gp<const float>(a.low)[lane];
    __syncthreads();
    float s = -INFINITY;
    if (v < a.nvocab) {
        G<const uint32_t> w = gp<const uint32_t>(a.out) + uint64_t(v) * (kLcRank / 2u);
        s = gp<const float>(a.base)[v];
        for (uint32_t k = 0; k < kLcRank / 2u; ++k) {
            const uint32_t q = w[k];
            s = fmaf(__uint_as_float(q << 16), low[2u * k], s);
            s = fmaf(__uint_as_float(q & 0xFFFF0000u), low[2u * k + 1u], s);
        }
    }
    val[lane] = s, idx[lane] = v;
    __syncthreads();
    for (uint32_t st = kHeadGroup / 2u; st > 0; st >>= 1) {
        // The left subtree contains interleaved ids, not necessarily smaller ones.
        if (lane < st && (val[lane + st] > val[lane] ||
            (val[lane + st] == val[lane] && idx[lane + st] < idx[lane]))) {
            val[lane] = val[lane + st];
            idx[lane] = idx[lane + st];
        }
        __syncthreads();
    }
    if (lane == 0) {
        G<Best> out = gp<Best>(a.part) + blockIdx.x;
        out->value = val[0];
        out->id = idx[0] + a.first;
    }
}

extern "C" __global__ void __launch_bounds__(256) vj_hy41_draft_conf(ConfKA a) {
    __shared__ float lds[256];
    float s = 0.0f;
    for (uint32_t i = threadIdx.x; i < kDim + kLcRank; i += 256) {
        const float x = i < kDim ? gp<const float>(a.h)[i] : gp<const float>(a.low)[i - kDim];
        s = fmaf(gp<const float>(a.w)[i], x, s);
    }
    const float c = sum256(s, lds) + gp<const float>(a.b)[0];
    if (threadIdx.x == 0) gp<float>(a.c)[0] = 1.0f / (1.0f + __expf(-c));
}

// Coalesced head: one wave (64 lanes) computes one vocabulary row (64 uint32 = 128 BF16 = 256 B
// contiguous per wave, one 4-byte load per lane), reduces the dot with wave shuffles, and keeps the
// best of 16 rows per wave; four waves per workgroup cover 64 rows, so 4x more blocks (more waves
// in flight) than the row-per-thread head. Same outputs: one Best per block, smallest id on ties.
extern "C" __global__ __launch_bounds__(256) void vj_hy41_draft_head2(HeadKA a) {
    __shared__ float wval[4];
    __shared__ uint32_t wid[4];
    const uint32_t tid = threadIdx.x, lane = tid & 63u, wave = tid >> 6;
    const float l0 = gp<const float>(a.low)[2u * lane];
    const float l1 = gp<const float>(a.low)[2u * lane + 1u];
    float bestv = -INFINITY;
    uint32_t bestid = 0xffffffffu;
    const uint32_t row0 = blockIdx.x * 64u + wave * 16u;
    for (uint32_t j = 0; j < 16u; ++j) {
        const uint32_t v = row0 + j;
        if (v >= a.nvocab) break;
        const G<const uint32_t> w = gp<const uint32_t>(a.out) + uint64_t(v) * (kLcRank / 2u);
        const uint32_t q = w[lane];
        float s = 0.0f;
        s = fmaf(__uint_as_float(q << 16), l0, s);
        s = fmaf(__uint_as_float(q & 0xFFFF0000u), l1, s);
        UNROLL for (uint32_t d = 32u; d; d >>= 1) s += __shfl_xor(s, d);
        if (lane == 0u) {
            const float val = gp<const float>(a.base)[v] + s;
            if (val > bestv) { bestv = val; bestid = v + a.first; }
        }
    }
    if (lane == 0u) { wval[wave] = bestv; wid[wave] = bestid; }
    __syncthreads();
    if (tid == 0u) {
        float bv = wval[0]; uint32_t bi = wid[0];
        UNROLL for (uint32_t w = 1; w < 4u; ++w) {
            if (wval[w] > bv) { bv = wval[w]; bi = wid[w]; }
        }
        G<Best> out = gp<Best>(a.part) + blockIdx.x;
        out->value = bv; out->id = bi;
    }
}

// Vector-load twin of head: the same per-row FMA order over k = 0..63 (so bit-identical),
// but each step loads four uint32 (16 B, 8 BF16) from the 256-byte row instead of one.
extern "C" __global__ __launch_bounds__(256) void vj_hy41_draft_head3(HeadKA a) {
    __shared__ float low[kLcRank];
    __shared__ float val[kHeadGroup];
    __shared__ uint32_t idx[kHeadGroup];
    const uint32_t lane = threadIdx.x, v = blockIdx.x * kHeadGroup + lane;
    for (uint32_t i = lane; i < kLcRank; i += 256u) low[i] = gp<const float>(a.low)[i];
    __syncthreads();
    float s = -INFINITY;
    if (v < a.nvocab) {
        G<const uint32_t> w = gp<const uint32_t>(a.out) + uint64_t(v) * (kLcRank / 2u);
        s = gp<const float>(a.base)[v];
        for (uint32_t kb = 0; kb < kLcRank / 8u; ++kb) {
            const uint32_t q[4] = {w[4u * kb], w[4u * kb + 1u], w[4u * kb + 2u], w[4u * kb + 3u]};
UNROLL
            for (uint32_t j = 0; j < 4u; ++j) {
                s = fmaf(__uint_as_float(q[j] << 16), low[8u * kb + 2u * j], s);
                s = fmaf(__uint_as_float(q[j] & 0xFFFF0000u), low[8u * kb + 2u * j + 1u], s);
            }
        }
    }
    val[lane] = s, idx[lane] = v;
    __syncthreads();
    for (uint32_t st = kHeadGroup / 2u; st > 0; st >>= 1) {
        if (lane < st && (val[lane + st] > val[lane] ||
            (val[lane + st] == val[lane] && idx[lane + st] < idx[lane]))) {
            val[lane] = val[lane + st];
            idx[lane] = idx[lane + st];
        }
        __syncthreads();
    }
    if (lane == 0) {
        G<Best> out = gp<Best>(a.part) + blockIdx.x;
        out->value = val[0];
        out->id = idx[0] + a.first;
    }
}

// Strided row norm: out[m*out_stride + i] = x[m*n+i] * rsqrt(mean(x^2)+eps) * w[i].
extern "C" __global__ __launch_bounds__(256) void vj_hy41_draft_normS(NormSKA a) {
    __shared__ float lds[256];
    const uint32_t m = blockIdx.x, lane = threadIdx.x;
    if (m >= a.M) return;
    const uint64_t base = uint64_t(m) * a.n;
    float q = 0.0f;
    for (uint32_t i = lane; i < a.n; i += 256u) { const float v = gp<const float>(a.x)[base + i]; q = fmaf(v, v, q); }
    const float scale = rsqrtf(sum256(q, lds) / float(a.n) + kRmsEps);
    const uint64_t obase = uint64_t(m) * a.out_stride;
    for (uint32_t i = lane; i < a.n; i += 256u)
        gp<float>(a.out)[obase + i] = gp<const float>(a.x)[base + i] * scale * gp<const float>(a.w)[i];
}

// Fused post-attn norm and mlp norm in one launch (same per-row arithmetic and FMA order as two
// consecutive vj_hy41_draft_norm calls):
//   post: x = x * rsqrt(mean(x^2)+eps) * w_post
//   mlp : residual = x + residual_in; out = residual * rsqrt(mean(residual^2)+eps) * w_mlp
// One workgroup of 256 per row. Barriers after both sum reductions keep the shared sum buffer
// from being reused before every lane has read its result.
extern "C" __global__ __launch_bounds__(256) void vj_hy41_draft_normF(NormFKA a) {
    __shared__ float lds[256];
    const uint32_t m = blockIdx.x, lane = threadIdx.x;
    if (m >= a.M) return;
    const uint64_t base = uint64_t(m) * a.n;
    const G<const float> xin = gp<const float>(a.x);
    const G<const float> wp = gp<const float>(a.w_post);
    const G<const float> wm = gp<const float>(a.w_mlp);
    G<float> x = gp<float>(a.x);
    G<float> res = gp<float>(a.residual);
    G<float> out = gp<float>(a.out);
    float q = 0.0f;
    for (uint32_t i = lane; i < a.n; i += 256u) { const float v = xin[base + i]; q = fmaf(v, v, q); }
    const float s1 = rsqrtf(sum256(q, lds) / float(a.n) + kRmsEps);
    __syncthreads();
    float q2 = 0.0f;
    for (uint32_t i = lane; i < a.n; i += 256u) {
        const float v = xin[base + i] * s1 * wp[i];
        x[base + i] = v;
        const float u = v + res[base + i];
        res[base + i] = u;
        q2 = fmaf(u, u, q2);
    }
    const float s2 = rsqrtf(sum256(q2, lds) / float(a.n) + kRmsEps);
    __syncthreads();
    for (uint32_t i = lane; i < a.n; i += 256u) {
        const float u = res[base + i];
        out[base + i] = u * s2 * wm[i];
    }
}

// Vectorised twins of norm/normF: float4 loads/stores and one shared-memory barrier per
// reduction (64-lane wave shuffle over each of the 4 waves, then the four wave sums in fixed
// order 0..3). Same per-element arithmetic and FMA order as norm/normF; only the order of the
// reduction sum differs (deterministic), so outputs match to relL2 <= 1e-6 vs double and
// normFv is bit-identical to normv followed by normv. Requires n % 4 == 0 and 16-byte aligned
// buffers (checked by the host address check before the launch).
typedef float FV4 __attribute__((vector_size(16)));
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

extern "C" __global__ __launch_bounds__(256) void vj_hy41_draft_normv(NormKA a) {
    __shared__ float wsum[4];
    const uint32_t m = blockIdx.x, lane = threadIdx.x;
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

// Strided twin of normv for the lc hidden norms: out[m*out_stride + i] = x[m*n+i] * rms(x) * w[i]
// with the same float4 loop and wave-shuffle reduction order as normv (bit-identical to normv on
// contiguous rows); requires n % 4 == 0, out_stride % 4 == 0 and 16-byte aligned buffers.
extern "C" __global__ __launch_bounds__(256) void vj_hy41_draft_normSv(NormSKA a) {
    __shared__ float wsum[4];
    const uint32_t m = blockIdx.x, lane = threadIdx.x;
    if (m >= a.M || (a.n & 3u) || (a.out_stride & 3u)) return;
    const uint32_t n4 = a.n / 4u;
    const uint64_t base4 = uint64_t(m) * n4;
    const G<const FV4> x4 = gp<const FV4>(a.x) + base4;
    const G<const FV4> w4 = gp<const FV4>(a.w);
    G<FV4> o4 = gp<FV4>(a.out) + uint64_t(m) * (a.out_stride / 4u);
    float q = 0.0f;
    for (uint32_t j = lane; j < n4; j += 256u) {
        const FV4 v = x4[j];
        q = fmaf(v[0], v[0], q); q = fmaf(v[1], v[1], q); q = fmaf(v[2], v[2], q); q = fmaf(v[3], v[3], q);
    }
    const float scale = rsqrtf(sum256v(q, wsum) / float(a.n) + kRmsEps);
    for (uint32_t j = lane; j < n4; j += 256u) {
        const FV4 v = x4[j], w = w4[j];
        FV4 o;
        o[0] = (v[0] * scale) * w[0]; o[1] = (v[1] * scale) * w[1];
        o[2] = (v[2] * scale) * w[2]; o[3] = (v[3] * scale) * w[3];
        o4[j] = o;
    }
}

extern "C" __global__ __launch_bounds__(256) void vj_hy41_draft_normFv(NormFKA a) {
    __shared__ float ws1[4], ws2[4];
    const uint32_t m = blockIdx.x, lane = threadIdx.x;
    if (m >= a.M || (a.n & 3u)) return;
    const uint32_t n4 = a.n / 4u;
    const uint64_t base4 = uint64_t(m) * n4;
    const G<const FV4> x4 = gp<const FV4>(a.x) + base4;
    G<FV4> xo4 = gp<FV4>(a.x) + base4;
    G<FV4> r4 = gp<FV4>(a.residual) + base4;
    G<FV4> o4 = gp<FV4>(a.out) + base4;
    const G<const FV4> wp4 = gp<const FV4>(a.w_post);
    const G<const FV4> wm4 = gp<const FV4>(a.w_mlp);
    float q = 0.0f;
    for (uint32_t j = lane; j < n4; j += 256u) {
        const FV4 v = x4[j];
        q = fmaf(v[0], v[0], q); q = fmaf(v[1], v[1], q); q = fmaf(v[2], v[2], q); q = fmaf(v[3], v[3], q);
    }
    const float s1 = rsqrtf(sum256v(q, ws1) / float(a.n) + kRmsEps);
    float q2 = 0.0f;
    for (uint32_t j = lane; j < n4; j += 256u) {
        const FV4 v = x4[j], wp = wp4[j], rv = r4[j];
        FV4 p, u;
        p[0] = (v[0] * s1) * wp[0]; p[1] = (v[1] * s1) * wp[1]; p[2] = (v[2] * s1) * wp[2]; p[3] = (v[3] * s1) * wp[3];
        xo4[j] = p;
        u[0] = p[0] + rv[0]; u[1] = p[1] + rv[1]; u[2] = p[2] + rv[2]; u[3] = p[3] + rv[3];
        r4[j] = u;
        q2 = fmaf(u[0], u[0], q2); q2 = fmaf(u[1], u[1], q2); q2 = fmaf(u[2], u[2], q2); q2 = fmaf(u[3], u[3], q2);
    }
    const float s2 = rsqrtf(sum256v(q2, ws2) / float(a.n) + kRmsEps);
    for (uint32_t j = lane; j < n4; j += 256u) {
        const FV4 u = r4[j], wm = wm4[j];
        FV4 ov;
        ov[0] = (u[0] * s2) * wm[0]; ov[1] = (u[1] * s2) * wm[1];
        ov[2] = (u[2] * s2) * wm[2]; ov[3] = (u[3] * s2) * wm[3];
        o4[j] = ov;
    }
}

// Coalesced head: 16 lanes per vocabulary row (own 8 of the 128 low-rank columns each), four rows
// per wave in parallel, low weights kept in registers across the 16 row iterations; one 16-byte
// vector weight load per lane per row. Each lane reduces its 8 terms in k order, then a 16-lane
// xor tree gives the row dot (sum order differs from head: relL2 <= 1e-6 vs double where sums
// differ); 16 block Best values reduce by thread 0 (max value, lowest id) into one part entry.
typedef uint32_t UI4 __attribute__((vector_size(16)));
extern "C" __global__ __launch_bounds__(256) void vj_hy41_draft_headp(HeadKA a) {
    __shared__ Best red[16];
    const uint32_t tid = threadIdx.x, lane = tid & 63u, wave = tid >> 6, grp = lane >> 4u, seg = lane & 15u;
    const G<const float> lowp = gp<const float>(a.low) + seg * 8u;
    const float l0 = lowp[0], l1 = lowp[1], l2 = lowp[2], l3 = lowp[3];
    const float l4 = lowp[4], l5 = lowp[5], l6 = lowp[6], l7 = lowp[7];
    const G<const UI4> out4 = gp<const UI4>(a.out);
    const G<const float> basep = gp<const float>(a.base);
    float bestv = -INFINITY;
    uint32_t bestid = 0xffffffffu;
    for (uint32_t j = 0; j < 16u; ++j) {
        const uint32_t v = blockIdx.x * 256u + wave * 64u + j * 4u + grp;
        float s = 0.0f;
        if (v < a.nvocab) {
            const UI4 q = out4[uint64_t(v) * 16u + seg];
            s = fmaf(__uint_as_float(q[0] << 16), l0, s);
            s = fmaf(__uint_as_float(q[0] & 0xFFFF0000u), l1, s);
            s = fmaf(__uint_as_float(q[1] << 16), l2, s);
            s = fmaf(__uint_as_float(q[1] & 0xFFFF0000u), l3, s);
            s = fmaf(__uint_as_float(q[2] << 16), l4, s);
            s = fmaf(__uint_as_float(q[2] & 0xFFFF0000u), l5, s);
            s = fmaf(__uint_as_float(q[3] << 16), l6, s);
            s = fmaf(__uint_as_float(q[3] & 0xFFFF0000u), l7, s);
        }
UNROLL
        for (uint32_t d = 1u; d < 16u; d <<= 1) s += __shfl_xor(s, d);
        if (seg == 0u && v < a.nvocab) {
            const float val = basep[v] + s;
            if (val > bestv) { bestv = val; bestid = v + a.first; }
        }
    }
    if (seg == 0u) { Best b; b.value = bestv; b.id = bestid; red[wave * 4u + grp] = b; }
    __syncthreads();
    if (tid == 0u) {
        Best b = red[0];
UNROLL
        for (uint32_t i = 1u; i < 16u; ++i) {
            if (red[i].value > b.value || (red[i].value == b.value && red[i].id < b.id)) b = red[i];
        }
        gp<Best>(a.part)[blockIdx.x] = b;
    }
}

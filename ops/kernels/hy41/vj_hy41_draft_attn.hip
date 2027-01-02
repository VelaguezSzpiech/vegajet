// SPDX-License-Identifier: AGPL-3.0-only
// DFly2.1 attention, plain and correct: M <= 7 rows of one draft layer against the cache of its target layer (tiled by pool).
// Addresses: sparse_at() of hy41_layout.hpp for the cache, mm_w_elem() for the tiled BF16 weights.
#include "ops/kernels/hy41/vj_hy41_draft_common.hiph"
#include "core/hy41_draft.hpp"

using namespace vegajet::hy41;
using namespace vegajet::hy41::draft;


__device__ __forceinline__ float turned(float own, float other, float co, float si, uint32_t odd) { return odd ? own * co + other * si : own * co - other * si; }
__device__ __forceinline__ void bf16x8(G<const uint32_t> p, float* v) {
    UNROLL for (uint32_t i = 0; i < 4; ++i) {
        const uint32_t q = p[i];
        v[2 * i] = __uint_as_float(q << 16), v[2 * i + 1] = __uint_as_float(q & 0xFFFF0000u);
    }
}

extern "C" __global__ void __launch_bounds__(256) vj_hy41_draft_append(AppendKA a) {
    __shared__ float lds[256];
    const uint32_t m = blockIdx.x, lane = threadIdx.x, pos = a.anchor + m;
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

#ifndef HY41_DRAFT_APPEND_ONLY
template <uint32_t M>
__device__ __forceinline__ void attn_body(const AttnDKA& a) {
    __shared__ float lds[kDraftCols];
    __shared__ float red[kMaxDrafts][256];
    const uint32_t h = blockIdx.x, lane = threadIdx.x;
    if (h >= a.nh || a.M != M || a.n_pools > kSelWidth) return;
    const uint32_t T = a.n_pools * kPool;
    float* q = lds;                                   // [m][576]: absorbed query | rotated query, both / 16
    // ---- absorbed query: lane = latent j and j + 256, k_b tiles [h*512 + j][192]
    {
        float acc[2][kMaxDrafts] = {};
        for (uint32_t cc = 0; cc < kNope / kTileCols; ++cc) {
            float w[2][8];
            UNROLL for (uint32_t t = 0; t < 2; ++t)
                bf16x8(gp<const uint32_t>(a.k_b) + mm_w_elem(h * kKvRank + lane + 256 * t, kNope, cc * kTileCols) / 2, w[t]);
            UNROLL for (uint32_t m = 0; m < M; ++m) {
                G<const float> qv = gp<const float>(a.q) + uint64_t(m) * a.nh * kHeadDim + h * kHeadDim + cc * kTileCols;
                UNROLL for (uint32_t k = 0; k < 8; ++k) {
                    const float x = qv[k];
                    acc[0][m] = fmaf(w[0][k], x, acc[0][m]), acc[1][m] = fmaf(w[1][k], x, acc[1][m]);
                }
            }
        }
        UNROLL for (uint32_t m = 0; m < M; ++m) {
            q[m * kKvRow + lane] = acc[0][m] * 0.0625f, q[m * kKvRow + lane + 256] = acc[1][m] * 0.0625f;
            if (lane < kRot) {
                G<const float> qv = gp<const float>(a.q) + uint64_t(m) * a.nh * kHeadDim + h * kHeadDim + kNope;
                G<const float> r = gp<const float>(a.rope) + uint64_t(m) * 64 + (lane & ~1u);
                q[m * kKvRow + kKvRank + lane] = turned(qv[lane], qv[lane ^ 1], r[0], r[1], lane & 1) * 0.0625f;
            }
        }
    }
    __syncthreads();
    // ---- scores: lane = pool; 576 dimensions, 4 positions per 8-byte load
    G<float> S = gp<float>(a.scores) + uint64_t(h) * M * T;
    G<const uint32_t> pools = gp<const uint32_t>(a.pools);
    for (uint32_t e = lane; e < a.n_pools; e += 256) {
        const uint32_t pool = pools[e];
        G<const half4> row = reinterpret_cast<G<const half4>>(gp<const _Float16>(a.cache) + sparse_at(pool * kPool, 0));
        float s[kMaxDrafts][4] = {};
        for (uint32_t d = 0; d < kKvRow; ++d) {
            const half4 k4 = row[d];
            const float k0 = k4[0], k1 = k4[1], k2 = k4[2], k3 = k4[3];
            UNROLL for (uint32_t m = 0; m < M; ++m) {
                const float x = q[m * kKvRow + d];
                s[m][0] = fmaf(x, k0, s[m][0]), s[m][1] = fmaf(x, k1, s[m][1]);
                s[m][2] = fmaf(x, k2, s[m][2]), s[m][3] = fmaf(x, k3, s[m][3]);
            }
        }
        UNROLL for (uint32_t m = 0; m < M; ++m)
            UNROLL for (uint32_t k = 0; k < kPool; ++k)
                S[uint64_t(m) * T + e * kPool + k] = pool * kPool + k <= a.anchor + m ? s[m][k] : -INFINITY;
    }
    __syncthreads();
    // ---- softmax with the sink: maximum, then the sum, per row
    UNROLL for (uint32_t m = 0; m < M; ++m) {
        float mx = gp<const float>(a.sinks)[h];
        for (uint32_t t = lane; t < T; t += 256) mx = fmaxf(mx, S[uint64_t(m) * T + t]);
        red[m][lane] = mx;
    }
    __syncthreads();
    float top[kMaxDrafts], sum[kMaxDrafts];
    UNROLL for (uint32_t m = 0; m < M; ++m) {
        float mx = red[m][0];
        for (uint32_t i = 1; i < 256; ++i) mx = fmaxf(mx, red[m][i]);
        top[m] = mx;
    }
    __syncthreads();
    float* p = lds;                                   // the queries are not needed any more
    UNROLL for (uint32_t m = 0; m < M; ++m) {
        float part = 0.0f;
        for (uint32_t t = lane; t < T; t += 256) {
            const float e = __expf(S[uint64_t(m) * T + t] - top[m]);
            p[m * T + t] = e;
            part += e;
        }
        red[m][lane] = part;
    }
    __syncthreads();
    UNROLL for (uint32_t m = 0; m < M; ++m) {
        float s = __expf(gp<const float>(a.sinks)[h] - top[m]);
        for (uint32_t i = 0; i < 256; ++i) s += red[m][i];
        sum[m] = s;
    }
    // ---- z = sum p * latent: lane = dimensions 2 lane, 2 lane + 1
    float z[kMaxDrafts][2] = {};
    for (uint32_t e = 0; e < a.n_pools; ++e) {
        const uint32_t first = pools[e] * kPool;
        G<const half4> row = reinterpret_cast<G<const half4>>(gp<const _Float16>(a.cache) + sparse_at(first, 0));
        const half4 x0 = row[2 * lane], x1 = row[2 * lane + 1];
        UNROLL for (uint32_t k = 0; k < kPool; ++k) {
            if (first + k >= a.anchor + M) continue;       // not written by this block: may hold anything
            const float v0 = x0[k], v1 = x1[k];
            UNROLL for (uint32_t m = 0; m < M; ++m) {
                const float w = p[m * T + e * kPool + k];
                z[m][0] = fmaf(w, v0, z[m][0]), z[m][1] = fmaf(w, v1, z[m][1]);
            }
        }
    }
    __syncthreads();
    float* zz = lds;                                  // [m][512]
    UNROLL for (uint32_t m = 0; m < M; ++m) zz[m * kKvRank + 2 * lane] = z[m][0] / sum[m], zz[m * kKvRank + 2 * lane + 1] = z[m][1] / sum[m];
    __syncthreads();
    // ---- o = v_b . z, gated: lane = value row
    float o[kMaxDrafts] = {};
    for (uint32_t cc = 0; cc < kKvRank / kTileCols; ++cc) {
        float w[8];
        bf16x8(gp<const uint32_t>(a.v_b) + mm_w_elem(h * kHeadDim + lane, kKvRank, cc * kTileCols) / 2, w);
        UNROLL for (uint32_t m = 0; m < M; ++m)
            UNROLL for (uint32_t k = 0; k < 8; ++k) o[m] = fmaf(w[k], zz[m * kKvRank + cc * kTileCols + k], o[m]);
    }
    UNROLL for (uint32_t m = 0; m < M; ++m) {
        const uint64_t at = uint64_t(m) * a.nh * kHeadDim + h * kHeadDim + lane;
        gp<float>(a.o)[at] = o[m] / (1.0f + __expf(-gp<const float>(a.gate)[at]));
    }
}
extern "C" __global__ void __launch_bounds__(256) vj_hy41_draft_attn1(AttnDKA a) { attn_body<1>(a); }
#ifndef HY41_EMU
#define DFLY_REG_LIMIT __attribute__((amdgpu_num_vgpr(64)))
#else
#define DFLY_REG_LIMIT
#endif
extern "C" __global__ __launch_bounds__(256) DFLY_REG_LIMIT void vj_hy41_draft_attn7(AttnDKA a) { attn_body<7>(a); }
#undef DFLY_REG_LIMIT
#endif

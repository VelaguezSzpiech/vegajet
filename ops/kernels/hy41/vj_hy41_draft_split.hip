// SPDX-License-Identifier: AGPL-3.0-only
// DFly M=7, 256 threads. Launch in order q, score, softmax, sum, value.
// scores allocation: [nh*7][4*n_pools] then [nh*7][576] (query reused for latent).
#include "ops/kernels/hy41/vj_hy41_draft_common.hiph"
#include "core/hy41_draft.hpp"
#if !defined(HY41_EMU) && !defined(HY41_DRAFT_SEPARATE_APPEND)
#define HY41_DRAFT_APPEND_ONLY
#include "ops/kernels/hy41/vj_hy41_draft_attn.hip"
#undef HY41_DRAFT_APPEND_ONLY
#endif
using namespace vegajet::hy41;
using namespace vegajet::hy41::draft;

__device__ __forceinline__ G<float> latent(const AttnDKA& a) {
    return gp<float>(a.scores) + a.nh*a.M*a.n_pools*4;
}

// 16 rows per group, 16 column fragments per row. q: nh*32 groups, value: nh*16.
template<bool Q, unsigned MR=7>
__device__ __forceinline__ void project(const AttnDKA& a) {
    constexpr unsigned cols = Q ? 192 : 512, rows = Q ? 512 : 256;
    const unsigned t=threadIdx.x, row=blockIdx.x*16+t%16, h=row/rows, j=row%rows;
    if (h>=a.nh || a.M!=MR) return;
    __shared__ float part[MR][256];
    float acc[MR]={};
    for (unsigned c=t/16;c<cols/8;c+=16) {
        auto p=gp<const uint32_t>(Q?a.k_b:a.v_b)+mm_w_elem(row,cols,c*8)/2;
        float v[8];
        UNROLL for (unsigned k=0;k<4;k++) {
            unsigned u=p[k];
            v[2*k]=__uint_as_float(u<<16);
            v[2*k+1]=__uint_as_float(u&0xffff0000u);
        }
        UNROLL for (unsigned m=0;m<MR;m++) {
            auto x=Q ? gp<const float>(a.q)+(m*a.nh+h)*256+c*8 : latent(a)+(h*MR+m)*576+c*8;
            UNROLL for (unsigned k=0;k<8;k++) acc[m]=fmaf(v[k],x[k],acc[m]);
        }
    }
    UNROLL for (unsigned m=0;m<MR;m++) part[m][t]=acc[m];
    for (unsigned s=128;s>=16;s/=2) {
        __syncthreads();
        if (t<s) {
            UNROLL for (unsigned m=0;m<MR;m++) part[m][t]+=part[m][t+s];
        }
    }
    if (t>=16) return;
    for (unsigned m=0;m<MR;m++) {
        const unsigned at=(m*a.nh+h)*256;
        if constexpr (Q) {
            auto dst=latent(a)+(h*MR+m)*576;
            dst[j]=part[m][t]*0.0625f;
            if (j<64) {
                auto x=gp<const float>(a.q)+at+192;
                auto r=gp<const float>(a.rope)+m*64+(j&~1u);
                dst[512+j]=(x[j]*r[0]+(j&1?x[j^1]:-x[j^1])*r[1])*0.0625f;
            }
        } else gp<float>(a.o)[at+j]=part[m][t]/(1.0f+__expf(-gp<const float>(a.gate)[at+j]));
    }
}
extern "C" __global__ void __launch_bounds__(256) vj_hy41_draft_q(AttnDKA a) { project<true>(a); }
extern "C" __global__ void __launch_bounds__(256) vj_hy41_draft_value(AttnDKA a) { project<false>(a); }
extern "C" __global__ void __launch_bounds__(256) vj_hy41_draft_q_r2(AttnDKA a) { project<true,2>(a); }
extern "C" __global__ void __launch_bounds__(256) vj_hy41_draft_q_r3(AttnDKA a) { project<true,3>(a); }
extern "C" __global__ void __launch_bounds__(256) vj_hy41_draft_q_r4(AttnDKA a) { project<true,4>(a); }
extern "C" __global__ void __launch_bounds__(256) vj_hy41_draft_value_r2(AttnDKA a) { project<false,2>(a); }
extern "C" __global__ void __launch_bounds__(256) vj_hy41_draft_value_r3(AttnDKA a) { project<false,3>(a); }
extern "C" __global__ void __launch_bounds__(256) vj_hy41_draft_value_r4(AttnDKA a) { project<false,4>(a); }

// ceil(n_pools/4) groups per head. One wave evaluates all 4 positions of a pool.
template <unsigned MR>
__device__ __forceinline__ void score_rows(const AttnDKA& a) {
    unsigned n=(a.n_pools+3)/4, h=blockIdx.x/n, e=blockIdx.x%n*4+threadIdx.x/64, l=threadIdx.x%64;
    if (e>=a.n_pools || h>=a.nh || a.M!=MR) return;
    unsigned pos=gp<const unsigned>(a.pools)[e]*4;
    auto cache=reinterpret_cast<G<const half4>>(gp<const _Float16>(a.cache)+sparse_at(pos,0));
    half4 keys[9];
    UNROLL for (unsigned i=0;i<9;i++) keys[i]=cache[i*64+l];
    for (unsigned m=0;m<MR;m++) {
        float s[4]={};
        auto q=latent(a)+(MR*h+m)*576;
        UNROLL for (unsigned i=0;i<9;i++) {
            float x=q[i*64+l];
            UNROLL for (unsigned k=0;k<4;k++) s[k]=fmaf(x,float(keys[i][k]),s[k]);
        }
        UNROLL for (unsigned d=32;d;d/=2) {
            UNROLL for (unsigned k=0;k<4;k++) s[k]+=__shfl_xor(s[k],d);
        }
        if (!l) {
            UNROLL for (unsigned k=0;k<4;k++) gp<float>(a.scores)[((MR*h+m)*a.n_pools+e)*4+k]=pos+k<=a.anchor+m?s[k]:-INFINITY;
        }
    }
}
extern "C" __global__ void __launch_bounds__(256) vj_hy41_draft_score(AttnDKA a) { score_rows<7u>(a); }
extern "C" __global__ void __launch_bounds__(256) vj_hy41_draft_score_r2(AttnDKA a) { score_rows<2u>(a); }
extern "C" __global__ void __launch_bounds__(256) vj_hy41_draft_score_r3(AttnDKA a) { score_rows<3u>(a); }
extern "C" __global__ void __launch_bounds__(256) vj_hy41_draft_score_r4(AttnDKA a) { score_rows<4u>(a); }

// nh*7 groups; the sink contributes only to the denominator.
template <unsigned MR>
__device__ __forceinline__ void softmax_rows(const AttnDKA& a) {
    unsigned b=blockIdx.x, t=threadIdx.x, n=a.n_pools*4;
    if (b>=MR*a.nh || a.M!=MR) return;
    auto s=gp<float>(a.scores)+b*n;
    __shared__ float red[256];
    float sink=gp<const float>(a.sinks)[b/MR], mx=sink;
    for (unsigned i=t;i<n;i+=256) mx=fmaxf(mx,s[i]);
    red[t]=mx;
    for (unsigned d=128;d;d/=2) {
        __syncthreads();
        if (t<d) red[t]=fmaxf(red[t],red[t+d]);
    }
    __syncthreads();
    mx=red[0];
    __syncthreads();
    float den=t?0.f:__expf(sink-mx);
    for (unsigned i=t;i<n;i+=256) {
        float p=__expf(s[i]-mx);
        s[i]=p;
        den+=p;
    }
    red[t]=den;
    for (unsigned d=128;d;d/=2) {
        __syncthreads();
        if (t<d) red[t]+=red[t+d];
    }
    __syncthreads();
    for (unsigned i=t;i<n;i+=256) s[i]/=red[0];
}
extern "C" __global__ void __launch_bounds__(256) vj_hy41_draft_softmax(AttnDKA a) { softmax_rows<7u>(a); }
extern "C" __global__ void __launch_bounds__(256) vj_hy41_draft_softmax_r2(AttnDKA a) { softmax_rows<2u>(a); }
extern "C" __global__ void __launch_bounds__(256) vj_hy41_draft_softmax_r3(AttnDKA a) { softmax_rows<3u>(a); }
extern "C" __global__ void __launch_bounds__(256) vj_hy41_draft_softmax_r4(AttnDKA a) { softmax_rows<4u>(a); }

// nh*7*16 groups. Eight disjoint pool stripes per latent channel.
extern "C" __global__ void __launch_bounds__(256) vj_hy41_draft_sum(AttnDKA a) {
    const unsigned t=threadIdx.x, b=blockIdx.x/16, j=blockIdx.x%16*32+t%32;
    if (b>=7*a.nh || a.M!=7) return;
    auto s=gp<const float>(a.scores)+b*a.n_pools*4;
    float acc=0;
    for (unsigned e=t/32;e<a.n_pools;e+=8) {
        unsigned pos=gp<const unsigned>(a.pools)[e]*4;
        auto cache=reinterpret_cast<G<const half4>>(gp<const _Float16>(a.cache)+sparse_at(pos,0));
        half4 v=cache[j];
        UNROLL for (unsigned k=0;k<4;k++) if (pos+k<=a.anchor+b%7) acc=fmaf(float(v[k]),s[4*e+k],acc);
    }
    __shared__ float red[256];
    red[t]=acc;
    for (unsigned d=128;d>=32;d/=2) {
        __syncthreads();
        if (t<d) red[t]+=red[t+d];
    }
    if (t<32) latent(a)[b*576+j]=red[t];
}

// ---- split attention with q staged in LDS (score2) and cache values shared across all 7 queries (sum2) ----
typedef float DF4 __attribute__((vector_size(16)));

// nh * ceil(n_pools/32) groups of 256. q of the head (7 x 576 floats) is loaded to LDS once per group;
// each wave walks every 4th pool of the 32-pool chunk. Same dot and shuffle order as vj_hy41_draft_score.
extern "C" __global__ __launch_bounds__(256) void vj_hy41_draft_score2(AttnDKA a) {
    __shared__ float qs[7u * 576u];
    if (a.M != 7 || !a.nh) return;
    const unsigned chunks = (a.n_pools + 31u) / 32u, h = blockIdx.x / chunks, chunk = blockIdx.x % chunks, t = threadIdx.x;
    if (h >= a.nh || !a.n_pools) return;
    const G<const float> qb = latent(a) + uint64_t(h) * 7u * 576u;
    for (unsigned i = t; i < 7u * 576u; i += 256u) qs[i] = qb[i];
    __syncthreads();
    const unsigned wave = t >> 6, l = t & 63u;
    const unsigned e0 = chunk * 32u, e1 = e0 + 32u < a.n_pools ? e0 + 32u : a.n_pools;
    const G<const unsigned> pl = gp<const unsigned>(a.pools);
    for (unsigned e = e0 + wave; e < e1; e += 4u) {
        const unsigned pos = pl[e] * 4u;
        const G<const half4> cache = reinterpret_cast<G<const half4>>(gp<const _Float16>(a.cache) + sparse_at(pos, 0));
        half4 keys[9];
        UNROLL for (unsigned i = 0; i < 9u; ++i) keys[i] = cache[i * 64u + l];
        for (unsigned m = 0; m < 7u; ++m) {
            float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
            UNROLL for (unsigned i = 0; i < 9u; ++i) {
                const float x = qs[m * 576u + i * 64u + l];
                s0 = fmaf(x, float(keys[i][0]), s0);
                s1 = fmaf(x, float(keys[i][1]), s1);
                s2 = fmaf(x, float(keys[i][2]), s2);
                s3 = fmaf(x, float(keys[i][3]), s3);
            }
            UNROLL for (unsigned d = 32u; d; d >>= 1) {
                s0 += __shfl_xor(s0, d);
                s1 += __shfl_xor(s1, d);
                s2 += __shfl_xor(s2, d);
                s3 += __shfl_xor(s3, d);
            }
            if (!l) {
                const uint64_t at = (uint64_t(7u * h + m) * a.n_pools + e) * 4u;
                gp<float>(a.scores)[at] = pos <= a.anchor + m ? s0 : -INFINITY;
                gp<float>(a.scores)[at + 1u] = pos + 1u <= a.anchor + m ? s1 : -INFINITY;
                gp<float>(a.scores)[at + 2u] = pos + 2u <= a.anchor + m ? s2 : -INFINITY;
                gp<float>(a.scores)[at + 3u] = pos + 3u <= a.anchor + m ? s3 : -INFINITY;
            }
        }
    }
}

// nh*16 groups of 256: group (h, stripe) owns 32 latent dims; thread = (pool stripe 0..7, dim 0..31).
// One cache latent value serves all 7 queries. After an 8-stripe LDS sum, z is written to latent().
extern "C" __global__ __launch_bounds__(256) void vj_hy41_draft_sum2(AttnDKA a) {
    __shared__ float red[7][8][32];
    const unsigned t = threadIdx.x, h = blockIdx.x / 16u, stripe = blockIdx.x % 16u, jloc = t & 31u, est = t >> 5;
    if (h >= a.nh || a.M != 7 || !a.n_pools) return;
    const unsigned j = stripe * 32u + jloc, n = a.n_pools, pstride = n * 4u;
    const G<const float> sc = gp<const float>(a.scores);
    const G<const unsigned> pl = gp<const unsigned>(a.pools);
    float acc[7] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const uint32_t last_all = a.anchor + a.M - 1u;
    for (unsigned e = est; e < n; e += 8u) {
        const unsigned pos = pl[e] * 4u;
        const G<const half4> row = reinterpret_cast<G<const half4>>(gp<const _Float16>(a.cache) + sparse_at(pos, 0));
        const half4 vh = row[j];
        float v0 = float(vh[0]), v1 = float(vh[1]), v2 = float(vh[2]), v3 = float(vh[3]);
        if (pos + 3u > last_all) {
            if (pos > last_all) v0 = 0.f;
            if (pos + 1u > last_all) v1 = 0.f;
            if (pos + 2u > last_all) v2 = 0.f;
            if (pos + 3u > last_all) v3 = 0.f;
        }
        DF4 pv[7];
        UNROLL for (unsigned m = 0; m < 7u; ++m)
            pv[m] = *reinterpret_cast<G<const DF4>>(sc + uint64_t(7u * h + m) * pstride + uint64_t(e) * 4u);
        UNROLL for (unsigned m = 0; m < 7u; ++m) {
            acc[m] = fmaf(pv[m][0], v0, acc[m]);
            acc[m] = fmaf(pv[m][1], v1, acc[m]);
            acc[m] = fmaf(pv[m][2], v2, acc[m]);
            acc[m] = fmaf(pv[m][3], v3, acc[m]);
        }
    }
    UNROLL for (unsigned m = 0; m < 7u; ++m) red[m][est][jloc] = acc[m];
    __syncthreads();
    if (t < 224u) {
        const unsigned m = t >> 5, jj = t & 31u;
        float s = 0.f;
        UNROLL for (unsigned q = 0; q < 8u; ++q) s += red[m][q][jj];
        latent(a)[uint64_t(7u * h + m) * 576u + stripe * 32u + jj] = s;
    }
}

// Parameterized sum with J latent dims per workgroup (256 threads = J jloc x (256/J) pool stripes):
// more workgroups shorten the serial pool loop and raise wave occupancy. Same per-thread accumulation
// and fixed-order LDS reduction as sum2; J=32 would be sum2. Only J divides 512 and 256.
template <unsigned J, unsigned MR = 7u>
__device__ __forceinline__ void sum_multi(AttnDKA a) {
    static_assert(J == 8u || J == 16u || J == 32u);
    constexpr unsigned EST = 256u / J, STRIPES = 512u / J;
    __shared__ float red[MR][EST][J];
    const unsigned t = threadIdx.x, h = blockIdx.x / STRIPES, stripe = blockIdx.x % STRIPES;
    const unsigned jloc = t % J, est = t / J;
    if (h >= a.nh || a.M != MR || !a.n_pools) return;
    const unsigned j = stripe * J + jloc, n = a.n_pools, pstride = n * 4u;
    const G<const float> sc = gp<const float>(a.scores);
    const G<const unsigned> pl = gp<const unsigned>(a.pools);
    float acc[MR] = {};
    const uint32_t last_all = a.anchor + a.M - 1u;
    for (unsigned e = est; e < n; e += EST) {
        const unsigned pos = pl[e] * 4u;
        const G<const half4> row = reinterpret_cast<G<const half4>>(gp<const _Float16>(a.cache) + sparse_at(pos, 0));
        const half4 vh = row[j];
        float v0 = float(vh[0]), v1 = float(vh[1]), v2 = float(vh[2]), v3 = float(vh[3]);
        if (pos + 3u > last_all) {
            if (pos > last_all) v0 = 0.f;
            if (pos + 1u > last_all) v1 = 0.f;
            if (pos + 2u > last_all) v2 = 0.f;
            if (pos + 3u > last_all) v3 = 0.f;
        }
        DF4 pv[MR];
        UNROLL for (unsigned m = 0; m < MR; ++m)
            pv[m] = *reinterpret_cast<G<const DF4>>(sc + uint64_t(MR * h + m) * pstride + uint64_t(e) * 4u);
        UNROLL for (unsigned m = 0; m < MR; ++m) {
            acc[m] = fmaf(pv[m][0], v0, acc[m]);
            acc[m] = fmaf(pv[m][1], v1, acc[m]);
            acc[m] = fmaf(pv[m][2], v2, acc[m]);
            acc[m] = fmaf(pv[m][3], v3, acc[m]);
        }
    }
    UNROLL for (unsigned m = 0; m < MR; ++m) red[m][est][jloc] = acc[m];
    __syncthreads();
    if (t < MR * J) {
        const unsigned m = t / J, jj = t % J;
        float s = 0.f;
        UNROLL for (unsigned q = 0; q < EST; ++q) s += red[m][q][jj];
        latent(a)[uint64_t(MR * h + m) * 576u + stripe * J + jj] = s;
    }
}
extern "C" __global__ __launch_bounds__(256) void vj_hy41_draft_sum3(AttnDKA a) { sum_multi<8>(a); }
extern "C" __global__ __launch_bounds__(256) void vj_hy41_draft_sum4(AttnDKA a) { sum_multi<16>(a); }
extern "C" __global__ __launch_bounds__(256) void vj_hy41_draft_sum4_r2(AttnDKA a) { sum_multi<16, 2u>(a); }
extern "C" __global__ __launch_bounds__(256) void vj_hy41_draft_sum4_r3(AttnDKA a) { sum_multi<16, 3u>(a); }
extern "C" __global__ __launch_bounds__(256) void vj_hy41_draft_sum4_r4(AttnDKA a) { sum_multi<16, 4u>(a); }

// Long-context head sharing in value aggregation: one group computes kDraftAttnH heads over the same
// cache values (each value is read once instead of once per head), with the same per-head accumulation
// and LDS reduction order as sum_multi<16> so every output is bit-identical. Shared reduction buffer is
// reused for the next head behind a barrier.
template <uint32_t H, unsigned MR = 7u>
__device__ __forceinline__ void sum_multi_h(AttnDKA a) {
    constexpr unsigned J = 16u, EST = 256u / J, STRIPES = 512u / J;
    __shared__ float red[MR][EST][J];
    const uint32_t t = threadIdx.x, hg = (a.nh + H - 1u) / H;
    const uint32_t hb = blockIdx.x / STRIPES, stripe = blockIdx.x % STRIPES;
    if (hb >= hg || a.M != MR || !a.n_pools) return;
    const unsigned jloc = t % J, est = t / J, j = stripe * J + jloc, n = a.n_pools, pstride = n * 4u;
    const G<const float> sc = gp<const float>(a.scores);
    const G<const unsigned> pl = gp<const unsigned>(a.pools);
    float acc[H][MR];
UNROLL
    for (uint32_t hh = 0; hh < H; ++hh) UNROLL for (uint32_t m = 0; m < MR; ++m) acc[hh][m] = 0.f;
    const uint32_t last_all = a.anchor + a.M - 1u;
    for (unsigned e = est; e < n; e += EST) {
        const unsigned pos = pl[e] * 4u;
        const G<const half4> row = reinterpret_cast<G<const half4>>(gp<const _Float16>(a.cache) + sparse_at(pos, 0));
        const half4 vh = row[j];
        float v0 = float(vh[0]), v1 = float(vh[1]), v2 = float(vh[2]), v3 = float(vh[3]);
        if (pos + 3u > last_all) {
            if (pos > last_all) v0 = 0.f;
            if (pos + 1u > last_all) v1 = 0.f;
            if (pos + 2u > last_all) v2 = 0.f;
            if (pos + 3u > last_all) v3 = 0.f;
        }
UNROLL
        for (uint32_t hh = 0; hh < H; ++hh) {
            const uint32_t h = hb * H + hh;
            if (h >= a.nh) continue;
            DF4 pv[MR];
UNROLL
            for (unsigned m = 0; m < MR; ++m)
                pv[m] = *reinterpret_cast<G<const DF4>>(sc + uint64_t(MR * h + m) * pstride + uint64_t(e) * 4u);
UNROLL
            for (unsigned m = 0; m < MR; ++m) {
                acc[hh][m] = fmaf(pv[m][0], v0, acc[hh][m]);
                acc[hh][m] = fmaf(pv[m][1], v1, acc[hh][m]);
                acc[hh][m] = fmaf(pv[m][2], v2, acc[hh][m]);
                acc[hh][m] = fmaf(pv[m][3], v3, acc[hh][m]);
            }
        }
    }
UNROLL
    for (uint32_t hh = 0; hh < H; ++hh) {
        const uint32_t h = hb * H + hh;
        if (h >= a.nh) continue;
UNROLL
        for (unsigned m = 0; m < MR; ++m) red[m][est][jloc] = acc[hh][m];
        __syncthreads();
        if (t < MR * J) {
            const unsigned m = t / J, jj = t % J;
            float s = 0.f;
UNROLL
            for (unsigned q = 0; q < EST; ++q) s += red[m][q][jj];
            latent(a)[uint64_t(MR * h + m) * 576u + stripe * J + jj] = s;
        }
        __syncthreads();
    }
}
extern "C" __global__ __launch_bounds__(256) void vj_hy41_draft_sum4H(AttnDKA a) { sum_multi_h<kDraftAttnHSum>(a); }
extern "C" __global__ __launch_bounds__(256) void vj_hy41_draft_sum4H_r2(AttnDKA a) { sum_multi_h<draft_hsum(2u), 2u>(a); }
extern "C" __global__ __launch_bounds__(256) void vj_hy41_draft_sum4H_r3(AttnDKA a) { sum_multi_h<draft_hsum(3u), 3u>(a); }
extern "C" __global__ __launch_bounds__(256) void vj_hy41_draft_sum4H_r4(AttnDKA a) { sum_multi_h<draft_hsum(4u), 4u>(a); }

// Long-context head sharing in scores: one group loads the cache keys of its 4 pools once and computes
// kDraftAttnH heads with the same FMA/shuffle/store order as vj_hy41_draft_score (bit-identical).
template <unsigned MR>
__device__ __forceinline__ void scoreH_rows(const AttnDKA& a) {
    const uint32_t qb = (a.n_pools + 3u) / 4u, hg = (a.nh + kDraftAttnHScore - 1u) / kDraftAttnHScore;
    const uint32_t hb = blockIdx.x / qb, b = blockIdx.x % qb, t = threadIdx.x;
    const uint32_t wave = t >> 6, l = t & 63u, e = b * 4u + wave;
    if (a.M != MR || !a.nh || !a.n_pools || hb >= hg || e >= a.n_pools) return;
    const unsigned pos = gp<const unsigned>(a.pools)[e] * 4u;
    const G<const half4> cache = reinterpret_cast<G<const half4>>(gp<const _Float16>(a.cache) + sparse_at(pos, 0));
    half4 keys[9];
UNROLL
    for (unsigned i = 0; i < 9u; ++i) keys[i] = cache[i * 64u + l];
#pragma nounroll
    for (uint32_t hh = 0; hh < kDraftAttnHScore; ++hh) {
        const uint32_t h = hb * kDraftAttnHScore + hh;
        if (h >= a.nh) continue;
        for (uint32_t m = 0; m < MR; ++m) {
            float s[4] = {0.f, 0.f, 0.f, 0.f};
            const G<const float> q = latent(a) + (MR * h + m) * 576u;
UNROLL
            for (unsigned i = 0; i < 9u; ++i) {
                const float x = q[i * 64u + l];
UNROLL
                for (unsigned k = 0; k < 4u; ++k) s[k] = fmaf(x, float(keys[i][k]), s[k]);
            }
UNROLL
            for (unsigned d = 32; d; d /= 2) {
UNROLL
                for (unsigned k = 0; k < 4u; ++k) s[k] += __shfl_xor(s[k], d);
            }
            if (!l) {
UNROLL
                for (unsigned k = 0; k < 4u; ++k)
                    gp<float>(a.scores)[((MR * h + m) * a.n_pools + e) * 4u + k] = pos + k <= a.anchor + m ? s[k] : -INFINITY;
            }
        }
    }
}
extern "C" __global__ void __launch_bounds__(256) vj_hy41_draft_scoreH(AttnDKA a) { scoreH_rows<7u>(a); }
extern "C" __global__ void __launch_bounds__(256) vj_hy41_draft_scoreH_r2(AttnDKA a) { scoreH_rows<2u>(a); }
extern "C" __global__ void __launch_bounds__(256) vj_hy41_draft_scoreH_r3(AttnDKA a) { scoreH_rows<3u>(a); }
extern "C" __global__ void __launch_bounds__(256) vj_hy41_draft_scoreH_r4(AttnDKA a) { scoreH_rows<4u>(a); }

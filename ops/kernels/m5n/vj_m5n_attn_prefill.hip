// SPDX-License-Identifier: AGPL-3.0-only
// High-throughput prefill sparse-attention, batched indexer, and GPU MTP-append kernels for gfx906 (MI50):
//   1. vj_m5n_idx_score_batch : 64-key LDS tile shared across all M queries (32x less ikey HBM traffic, 6 waves/SIMD)
//   2. vj_m5n_attn_chunk_fast : 1-wave-per-head (block 384, nh<=6), 8.5 KB LDS (down from 30 KB), 6 waves/SIMD
//   3. vj_m5n_attn_merge_q8   : fused chunk merge + Q8 quant directly into s.mixq/s.mixs (deletes quant launch!)
//   4. vj_m5n_mtp_prep_q8     : 100% GPU embed + enorm + hnorm + Q8 quant for MTP eh_proj (zero CPU/PCIe round-trip!)
//   5. vj_m5n_mtp_norm_q8     : fused RMSNorm + Q8 quant for MTP attn_norm + updates GPU prev_h[D]
//   6. vj_m5n_sattn_prep_kvik : 5-wave/token K/V/ikey append from contiguous [M][640] kvik output (MTP cache append)
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>

#include "ops/kernels/m5n/m5n_dev.hiph"
#include "ops/kernels/m5n/vj_m5n_attn_prefill_abi.hpp"
#include "ops/kernels/m5n/vj_m5n_gemm_q8_abi.hpp"

namespace vegajet::m5n {

#define ATTN_DEV __device__ __forceinline__

namespace {

ATTN_DEV __amdgpu_buffer_rsrc_t mk_rsrc(const void* ptr) {
    return __builtin_amdgcn_make_buffer_rsrc(const_cast<void*>(ptr), static_cast<short>(0), 0x7fffffff, 0x00027000);
}

template <int AUX>
ATTN_DEV uint4 rld128(__amdgpu_buffer_rsrc_t r, uint32_t off) {
    return __builtin_bit_cast(uint4, __builtin_amdgcn_raw_buffer_load_b128(r, off, 0, AUX));
}
template <int AUX>
ATTN_DEV uint32_t rld32(__amdgpu_buffer_rsrc_t r, uint32_t off) {
    return __builtin_amdgcn_raw_buffer_load_b32(r, off, 0, AUX);
}
template <int AUX>
ATTN_DEV uint32_t rld16(__amdgpu_buffer_rsrc_t r, uint32_t off) {
    return __builtin_amdgcn_raw_buffer_load_b16(r, off, 0, AUX);
}
template <int AUX>
ATTN_DEV uint32_t rld8(__amdgpu_buffer_rsrc_t r, uint32_t off) {
    return __builtin_amdgcn_raw_buffer_load_b8(r, off, 0, AUX);
}
ATTN_DEV void rst128(__amdgpu_buffer_rsrc_t r, uint32_t off, uint4 v) {
    __builtin_amdgcn_raw_buffer_store_b128(__builtin_bit_cast(int __attribute__((ext_vector_type(4))), v), r, off, 0, 0);
}
ATTN_DEV void rst32(__amdgpu_buffer_rsrc_t r, uint32_t off, uint32_t v) {
    __builtin_amdgcn_raw_buffer_store_b32(v, r, off, 0, 0);
}

ATTN_DEV float wave_add64(float v) {
#pragma unroll
    for (int o = 32; o > 0; o >>= 1) v += __shfl_xor(v, o, 64);
    return v;
}

ATTN_DEV float quant128_local(float v0, float v1, uint8_t* dst) {
    const uint32_t l = threadIdx.x & 63u;
    float amax = fmaxf(fabsf(v0), fabsf(v1));
#pragma unroll
    for (uint32_t o = 32u; o; o >>= 1) amax = fmaxf(amax, __shfl_xor(amax, o, 64));
    const float sc = amax * (1.0f / 127.0f), inv = amax > 0.0f ? (127.0f / amax) : 0.0f;
    uint32_t w0 = static_cast<uint32_t>(static_cast<int>(rintf(v0 * inv))) & 255u;
    uint32_t w1 = static_cast<uint32_t>(static_cast<int>(rintf(v1 * inv))) & 255u;
    w0 |= __shfl_xor(w0 << 8, 1, 64);
    w1 |= __shfl_xor(w1 << 8, 1, 64);
    w0 |= __shfl_xor(w0 << 16, 2, 64);
    w1 |= __shfl_xor(w1 << 16, 2, 64);
    if ((l & 3u) == 0u) {
        reinterpret_cast<uint32_t*>(dst)[l >> 2] = w0;
        reinterpret_cast<uint32_t*>(dst)[16u + (l >> 2)] = w1;
    }
    return sc;
}

ATTN_DEV void quant_store_3x1024(const float (&v)[3], uint32_t tid, int8_t* out_q, float* out_s,
                                 uint32_t row_idx, uint32_t row_stride_q, uint32_t col_off) {
    const uint32_t lane32 = tid & 31u;
    const uint32_t blk_base = tid >> 5;
#pragma unroll
    for (uint32_t e = 0u; e < 3u; ++e) {
        const float val = v[e];
        const float amax = ::m5n::wave32_max(fabsf(val));
        const float sc = amax * (1.0f / 127.0f);
        const float inv = amax > 0.0f ? (127.0f / amax) : 0.0f;
        uint32_t w = static_cast<uint32_t>(static_cast<int>(rintf(val * inv))) & 255u;
        w |= __shfl_xor(w << 8, 1, 64);
        w |= __shfl_xor(w << 16, 2, 64);
        const uint32_t col = col_off + e * 1024u + tid;
        if ((lane32 & 3u) == 0u)
            *reinterpret_cast<uint32_t*>(out_q + size_t(row_idx) * row_stride_q + col) = w;
        if (lane32 == 0u)
            out_s[size_t(row_idx) * (row_stride_q >> 5) + (col_off >> 5) + e * 32u + blk_base] = sc;
    }
}

}  // namespace

// 1. Batched indexer score: loads 64 keys ONCE into transposed zero-bank-conflict LDS, scores all M queries (4 waves)!
// Grid: ceil(min(pos+M, nmax) / 64), block: 256.
extern "C" __global__ __launch_bounds__(256, 6)
void vj_m5n_idx_score_batch(const ::m5n::IdxScoreArgs a, const uint32_t M) {
    __shared__ uint32_t lk_q[32][64];  // transposed: lane l reads lk_q[j][l] -> 0 bank conflicts!
    __shared__ float lk_s[64];
    __shared__ uint4 lq[4][::m5n::kIdxHeads][8];
    __shared__ float lqs[4][::m5n::kIdxHeads];
    __shared__ float lw[4][::m5n::kIdxHeads];

    const uint32_t tid = threadIdx.x, wv = tid >> 6, l = tid & 63u;
    const uint32_t n_vis = (a.pos + M < a.nmax) ? (a.pos + M) : a.nmax;
    const uint32_t key_base = blockIdx.x * 64u;
    if (key_base >= n_vis) return;
    const uint32_t k_cnt = (n_vis - key_base < 64u) ? (n_vis - key_base) : 64u;

    // Step 1: 100% coalesced load of k_cnt * 33 uint32s from ikey cache.
    const __amdgpu_buffer_rsrc_t rik = mk_rsrc(a.ikey + size_t(key_base) * ::m5n::kIkeyRow);
    const uint32_t total_u32 = k_cnt * 33u;
    for (uint32_t i = tid; i < total_u32; i += 256u) {
        const uint32_t val = rld32<0>(rik, i * 4u);
        const uint32_t k = i / 33u;
        const uint32_t w = i - k * 33u;
        if (w < 32u) lk_q[w][k] = val;
        else lk_s[k] = __uint_as_float(val);
    }
    __syncthreads();

    const __amdgpu_buffer_rsrc_t riq = mk_rsrc(a.iq);
    const __amdgpu_buffer_rsrc_t riw = mk_rsrc(a.iw);
    const __amdgpu_buffer_rsrc_t rsc = mk_rsrc(a.score);
    const uint32_t s = key_base + l;

    // Step 2: 4 waves score 4 queries in parallel per iteration over the same 64 keys in LDS.
    for (uint32_t t0 = 0u; t0 < M; t0 += 4u) {
        const uint32_t t = t0 + wv;
        const bool active = (t < M) && (key_base <= a.pos + t);
        if (active) {
            if (l < 32u) {
                const uint32_t h = l >> 3, j = l & 7u;
                lq[wv][h][j] = rld128<0>(riq, (t * ::m5n::kIdxHeads + h) * ::m5n::kIkeyRow + j * 16u);
            }
            if (l < ::m5n::kIdxHeads) {
                lqs[wv][l] = __uint_as_float(rld32<0>(riq, (t * ::m5n::kIdxHeads + l) * ::m5n::kIkeyRow + 128u));
                lw[wv][l] = __uint_as_float(rld32<0>(riw, (t * ::m5n::kIdxHeads + l) * 4u));
            }
        }
        __syncthreads();
        if (active && l < k_cnt && s <= a.pos + t) {
            int dot[4] = {0, 0, 0, 0};
#pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                const uint32_t k0 = lk_q[4u * j + 0u][l];
                const uint32_t k1 = lk_q[4u * j + 1u][l];
                const uint32_t k2 = lk_q[4u * j + 2u][l];
                const uint32_t k3 = lk_q[4u * j + 3u][l];
#pragma unroll
                for (uint32_t h = 0u; h < 4u; ++h) {
                    const uint4 q = lq[wv][h][j];
                    dot[h] = ::m5n::sdot4(k3, q.w, ::m5n::sdot4(k2, q.z, ::m5n::sdot4(k1, q.y, ::m5n::sdot4(k0, q.x, dot[h]))));
                }
            }
            const float ks = lk_s[l];
            float score = 0.0f;
#pragma unroll
            for (uint32_t h = 0u; h < 4u; ++h) {
                score += fmaxf(static_cast<float>(dot[h]) * (lqs[wv][h] * ks), 0.0f) * lw[wv][h];
            }
            rst32(rsc, (t * a.nmax + s) * 4u, __float_as_uint(score));
        }
        __syncthreads();
    }
}

// 2. 6-wave 1-wave-per-head sparse/dense attention chunk (8.5 KB LDS, 6 waves/SIMD, 0 cross-wave reduction!).
// Grid: (M, nchunk), block: 384 (6 waves: wave w owns head w < nh). chunk_keys = 128 or 256 (multiple of 16).
extern "C" __global__ __launch_bounds__(384, 4)
void vj_m5n_attn_chunk_fast(const ::m5n::AttnChunkArgs a, const uint32_t chunk_keys) {
    __shared__ uint32_t lk[16][64];
    __shared__ uint32_t lv[16][64];
    __shared__ uint32_t lq[6][64];
    __shared__ float lks[16][2];
    __shared__ float lvs[16][2];
    __shared__ uint32_t lpos[16];

    const uint32_t t = blockIdx.x, c = blockIdx.y;
    const uint32_t tid = threadIdx.x, wv = tid >> 6, l = tid & 63u;
    const uint32_t vis = a.pos + t + 1u, nsel = (vis < a.topk) ? vis : a.topk;
    const bool dense = (vis <= a.topk);
    const uint32_t first = c * chunk_keys;
    const uint32_t cnt = (nsel > first) ? ((nsel - first < chunk_keys) ? (nsel - first) : chunk_keys) : 0u;
    if (!cnt) return;

    const uint32_t nh = a.nh;
    const uint32_t k_idx = l >> 2, seg = l & 3u, vhalf = l >> 5;
    float qs = 0.0f;
    const __amdgpu_buffer_rsrc_t rq = mk_rsrc(a.q);
    if (wv < nh) {
        const uint32_t q_off = (t * nh + wv) * ::m5n::kQRow;
        lq[wv][l] = rld32<0>(rq, q_off + l * 4u);
        qs = __uint_as_float(rld32<0>(rq, q_off + 256u + (seg >> 1) * 4u));
    }
    __syncthreads();

    float m = -3.4e38f, lsum = 0.0f;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    const __amdgpu_buffer_rsrc_t rkv = mk_rsrc(a.kv);
    const uint32_t* sel_row = a.sel + size_t(t) * ::m5n::kAttnTopk + first;

#pragma unroll 1
    for (uint32_t sub = 0u; sub < cnt; sub += 16u) {
        const uint32_t tcnt = (cnt - sub < 16u) ? (cnt - sub) : 16u;
        if (tid < tcnt) lpos[tid] = dense ? (first + sub + tid) : sel_row[sub + tid];
        __syncthreads();

        // Cooperative 128-bit MUBUF load of tcnt KV rows (256 threads load K & V, threads 256..271 load scales).
        if (tid < tcnt * 16u) {
            const uint32_t k = tid >> 4, j = tid & 15u;
            const uint32_t row_off = lpos[k] * ::m5n::kKvRow;
            const uint4 kv_k = rld128<0>(rkv, row_off + j * 16u);
            const uint4 kv_v = rld128<0>(rkv, row_off + 256u + j * 16u);
            lk[k][j * 4u + 0u] = kv_k.x; lk[k][j * 4u + 1u] = kv_k.y;
            lk[k][j * 4u + 2u] = kv_k.z; lk[k][j * 4u + 3u] = kv_k.w;
            lv[k][j * 4u + 0u] = kv_v.x; lv[k][j * 4u + 1u] = kv_v.y;
            lv[k][j * 4u + 2u] = kv_v.z; lv[k][j * 4u + 3u] = kv_v.w;
        } else if (tid >= 256u && tid < 256u + tcnt) {
            const uint32_t k = tid - 256u;
            const uint4 sc = rld128<0>(rkv, lpos[k] * ::m5n::kKvRow + 512u);
            lks[k][0] = __uint_as_float(sc.x); lks[k][1] = __uint_as_float(sc.y);
            lvs[k][0] = __uint_as_float(sc.z); lvs[k][1] = __uint_as_float(sc.w);
        }
        __syncthreads();

        if (wv < nh) {
            float score = -3.4e38f;
            if (k_idx < tcnt) {
                int d = 0;
                const uint32_t* kp = lk[k_idx] + seg * 16u;
                const uint32_t* qp = lq[wv] + seg * 16u;
#pragma unroll
                for (uint32_t i = 0u; i < 16u; i += 4u) {
                    d = ::m5n::sdot4(kp[i + 0u], qp[i + 0u], d);
                    d = ::m5n::sdot4(kp[i + 1u], qp[i + 1u], d);
                    d = ::m5n::sdot4(kp[i + 2u], qp[i + 2u], d);
                    d = ::m5n::sdot4(kp[i + 3u], qp[i + 3u], d);
                    __builtin_amdgcn_sched_barrier(0);
                }
                const int d_half = d + __shfl_xor(d, 1, 64);
                const float f_half = static_cast<float>(d_half) * (qs * lks[k_idx][seg >> 1]);
                score = (f_half + __shfl_xor(f_half, 2, 64)) * 0.0625f;
            }
            float mt = score;
            mt = fmaxf(mt, __shfl_xor(mt, 32, 64));
            mt = fmaxf(mt, __shfl_xor(mt, 16, 64));
            mt = fmaxf(mt, __shfl_xor(mt, 8, 64));
            mt = fmaxf(mt, __shfl_xor(mt, 4, 64));
            const float m_new = (sub > 0u) ? fmaxf(m, mt) : mt;
            const float alpha = (sub > 0u) ? expf(m - m_new) : 0.0f;
            const float p_mine = (k_idx < tcnt) ? expf(score - m_new) : 0.0f;
            float ps_tile = p_mine;
            ps_tile += __shfl_xor(ps_tile, 32, 64);
            ps_tile += __shfl_xor(ps_tile, 16, 64);
            ps_tile += __shfl_xor(ps_tile, 8, 64);
            ps_tile += __shfl_xor(ps_tile, 4, 64);
            lsum = lsum * alpha + ps_tile;
            m = m_new;
            acc0 *= alpha; acc1 *= alpha; acc2 *= alpha; acc3 *= alpha;

#pragma unroll 1
            for (uint32_t j = 0u; j < tcnt; ++j) {
                const float pj = __shfl(p_mine, static_cast<int>(j * 4u), 64) * lvs[j][vhalf];
                const uint32_t v4 = lv[j][l];
                acc0 += pj * static_cast<float>(static_cast<int8_t>(v4));
                acc1 += pj * static_cast<float>(static_cast<int8_t>(v4 >> 8));
                acc2 += pj * static_cast<float>(static_cast<int8_t>(v4 >> 16));
                acc3 += pj * static_cast<float>(static_cast<int8_t>(v4 >> 24));
            }
        }
        __syncthreads();
    }

    if (wv < nh) {
        const __amdgpu_buffer_rsrc_t rpart = mk_rsrc(a.part);
        const uint32_t poff = (((t * a.nchunk + c) * nh + wv) * ::m5n::kHeadDim + l * 4u) * 4u;
        rst128(rpart, poff, make_uint4(__float_as_uint(acc0), __float_as_uint(acc1),
                                       __float_as_uint(acc2), __float_as_uint(acc3)));
        if (l == 0u) {
            float* st = a.stat + ((size_t(t) * a.nchunk + c) * nh + wv) * 2u;
            st[0] = m;
            st[1] = lsum;
        }
    }
}

// 3. Fused attention chunk merge + Q8 quant directly into out_q[M][nh*256], out_s[M][nh*8]!
// Grid: (nh, M), block: 256 (32-lane half-waves align with 32-element Q8 blocks).
extern "C" __global__ __launch_bounds__(256, 6)
void vj_m5n_attn_merge_q8(const ::m5n::AttnMergeArgs a, const uint32_t chunk_keys,
                          int8_t* out_q, float* out_s) {
    const uint32_t h = blockIdx.x, t = blockIdx.y, d = threadIdx.x;
    const uint32_t vis = a.pos + t + 1u, nsel = (vis < a.topk) ? vis : a.topk;
    const uint32_t nc = (nsel + chunk_keys - 1u) / chunk_keys;
    const __amdgpu_buffer_rsrc_t rpart = mk_rsrc(a.part);
    const __amdgpu_buffer_rsrc_t rstat = mk_rsrc(a.stat);

    float m = -3.4e38f;
    for (uint32_t c = 0u; c < nc; ++c) {
        const float sm = __uint_as_float(rld32<0>(rstat, (((t * a.nchunk + c) * a.nh + h) * 2u) * 4u));
        m = fmaxf(m, sm);
    }
    float num = 0.0f, den = 0.0f;
    for (uint32_t c = 0u; c < nc; ++c) {
        const uint32_t soff = (((t * a.nchunk + c) * a.nh + h) * 2u) * 4u;
        const float sm = __uint_as_float(rld32<0>(rstat, soff));
        const float sl = __uint_as_float(rld32<0>(rstat, soff + 4u));
        const float f = expf(sm - m);
        const float pv = __uint_as_float(rld32<0>(rpart, (((t * a.nchunk + c) * a.nh + h) * 256u + d) * 4u));
        num += f * pv;
        den += f * sl;
    }
    const float val = num / den;
    const uint32_t lane32 = d & 31u, blk = d >> 5;
    const float amax = ::m5n::wave32_max(fabsf(val));
    const float sc = amax * (1.0f / 127.0f), inv = amax > 0.0f ? (127.0f / amax) : 0.0f;
    uint32_t w = static_cast<uint32_t>(static_cast<int>(rintf(val * inv))) & 255u;
    w |= __shfl_xor(w << 8, 1, 64);
    w |= __shfl_xor(w << 16, 2, 64);
    if ((lane32 & 3u) == 0u)
        *reinterpret_cast<uint32_t*>(out_q + (size_t(t) * a.nh + h) * 256u + d) = w;
    if (lane32 == 0u)
        out_s[(size_t(t) * a.nh + h) * 8u + blk] = sc;
}

// 4. 100% GPU MTP prep: dequant embed[toks[t]], RMSNorm * enorm, RMSNorm(prev_h) * hnorm -> Q8 [M][6144]!
// Grid: M, block: 1024. Zero CPU embed_row, zero PCIe copy, zero extra flush!
extern "C" __global__ __launch_bounds__(1024)
void vj_m5n_mtp_prep_q8(const MtpPrepQ8KA a) {
    __shared__ float red[2][16];
    const uint32_t t = blockIdx.x, tid = threadIdx.x, lane = tid & 63u, wave = tid >> 6;
    const uint32_t tok = a.toks[t];
    const int8_t* eq = a.embd_q + size_t(tok) * 3072u;
    const uint16_t* ed = a.embd_d + size_t(tok) * 96u;
    const float* hp = (t == 0u) ? a.prev_h : (a.h_cur + size_t(t - 1u) * 3072u);

    float ve[3], vh[3];
    float sq_e = 0.0f, sq_h = 0.0f;
#pragma unroll
    for (uint32_t e = 0u; e < 3u; ++e) {
        const uint32_t i = e * 1024u + tid;
        const float d = __half2float(__ushort_as_half(ed[i >> 5]));
        ve[e] = static_cast<float>(eq[i]) * d;
        vh[e] = hp[i];
        sq_e += ve[e] * ve[e];
        sq_h += vh[e] * vh[e];
    }
    sq_e = wave_add64(sq_e);
    sq_h = wave_add64(sq_h);
    if (lane == 0u) { red[0][wave] = sq_e; red[1][wave] = sq_h; }
    __syncthreads();
    float te = 0.0f, th = 0.0f;
#pragma unroll
    for (uint32_t w = 0u; w < 16u; ++w) { te += red[0][w]; th += red[1][w]; }
    const float inv_e = rsqrtf(te * (1.0f / 3072.0f) + 1e-5f);
    const float inv_h = rsqrtf(th * (1.0f / 3072.0f) + 1e-5f);

    float oe[3], oh[3];
#pragma unroll
    for (uint32_t e = 0u; e < 3u; ++e) {
        const uint32_t i = e * 1024u + tid;
        oe[e] = ve[e] * inv_e * a.enorm[i];
        oh[e] = vh[e] * inv_h * a.hnorm[i];
    }
    quant_store_3x1024(oe, tid, a.out_q, a.out_s, t, 6144u, 0u);
    quant_store_3x1024(oh, tid, a.out_q, a.out_s, t, 6144u, 3072u);
}

// 5. Fused MTP attn_norm + Q8 quant + GPU prev_h update (copies h_cur[M-1] -> prev_h).
// Grid: M, block: 1024.
extern "C" __global__ __launch_bounds__(1024)
void vj_m5n_mtp_norm_q8(const MtpNormQ8KA a) {
    __shared__ float red[16];
    const uint32_t t = blockIdx.x, tid = threadIdx.x, lane = tid & 63u, wave = tid >> 6;
    const float* x = a.x + size_t(t) * 3072u;
    float v[3], sq = 0.0f;
#pragma unroll
    for (uint32_t e = 0u; e < 3u; ++e) {
        const uint32_t i = e * 1024u + tid;
        v[e] = x[i];
        sq += v[e] * v[e];
    }
    sq = wave_add64(sq);
    if (lane == 0u) red[wave] = sq;
    __syncthreads();
    float tot = 0.0f;
#pragma unroll
    for (uint32_t w = 0u; w < 16u; ++w) tot += red[w];
    const float inv = rsqrtf(tot * (1.0f / 3072.0f) + 1e-5f);
    float o[3];
#pragma unroll
    for (uint32_t e = 0u; e < 3u; ++e) {
        const uint32_t i = e * 1024u + tid;
        o[e] = v[e] * inv * a.gamma[i];
        if (t + 1u == a.M) a.prev_h[i] = a.h_cur[size_t(t) * 3072u + i];
    }
    quant_store_3x1024(o, tid, a.out_q, a.out_s, t, 3072u, 0u);
}

// 6. Key-only K/V/ikey cache append from contiguous kvik [M][640] (for GPU MTP append).
// Grid: (5, M), block: 64.
extern "C" __global__ __launch_bounds__(64)
void vj_m5n_sattn_prep_kvik(const float* kvik, const float* kn_w, const float* kn_b,
                            uint8_t* kv, uint8_t* ikey, uint32_t pos) {
    const uint32_t l = threadIdx.x & 63u, b = blockIdx.x, t = blockIdx.y;
    const float* row = kvik + size_t(t) * 640u;
    if (b < 4u) {
        const float* src = row + b * 128u;
        uint8_t* dst = kv + size_t(pos + t) * ::m5n::kKvRow;
        const float sc = quant128_local(src[l], src[l + 64u], dst + b * 128u);
        if (l == 0u) reinterpret_cast<float*>(dst + 512u)[b] = sc;
    } else {
        const float* src = row + 512u;
        const float v0 = src[l], v1 = src[l + 64u];
        const float mean = wave_add64(v0 + v1) * (1.0f / 128.0f);
        const float d0 = v0 - mean, d1 = v1 - mean;
        const float inv = rsqrtf(wave_add64(d0 * d0 + d1 * d1) * (1.0f / 128.0f) + 1e-6f);
        uint8_t* dst = ikey + size_t(pos + t) * ::m5n::kIkeyRow;
        const float sc = quant128_local(d0 * inv * kn_w[l] + kn_b[l], d1 * inv * kn_w[l + 64u] + kn_b[l + 64u], dst);
        if (l == 0u) reinterpret_cast<float*>(dst + 128u)[0] = sc;
    }
}

}  // namespace vegajet::m5n

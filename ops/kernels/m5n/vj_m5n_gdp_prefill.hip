// SPDX-License-Identifier: AGPL-3.0-only
// High-throughput prefill kernels for Gated DeltaProduct (GDP) on gfx906 (MI50):
//   1. vj_m5n_gdp_gates_batch : reads w_decay/w_beta (32x3072 Q8) ONCE into registers for all M tokens (exact FP32 x)
//   2. vj_m5n_gdp_prep_fast   : MUBUF conv1d + SiLU + L2 norm + conv_ring update (0 flat ops, <=32 VGPR)
//   3. vj_m5n_gdp_recur8      : 8-WG/head parallel recurrence (grid (nh, 8) = 64 WGs on 60 CUs, 8 rows/WG,
//                               32 lanes/row, 4 state floats/thread -> <=32 VGPR, 8.6 KB LDS, 0 flat ops)
//   4. vj_m5n_gdp_finish_q8   : 1-wave (64 threads) per (head, token) gate + RMSNorm + fused Q8 quant (0 LDS, 0 barriers)
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>

#include "ops/kernels/vj_m5n_gdp_abi.hpp"
#include "ops/kernels/vj_wave_reduce.hiph"
#include "ops/kernels/m5n/m5n_dev.hiph"

namespace vegajet::m5n {

#define GDP_DEV __device__ __forceinline__

namespace {

constexpr uint32_t kGdpConv = 704u, kGdpState = 64u * 128u;

GDP_DEV __amdgpu_buffer_rsrc_t mk_rsrc(uint64_t ptr) {
    return __builtin_amdgcn_make_buffer_rsrc(reinterpret_cast<void*>(ptr), static_cast<short>(0), 0x7fffffff, 0x00027000);
}
GDP_DEV __amdgpu_buffer_rsrc_t mk_rsrc_p(const void* ptr) {
    return __builtin_amdgcn_make_buffer_rsrc(const_cast<void*>(ptr), static_cast<short>(0), 0x7fffffff, 0x00027000);
}

template <int AUX>
GDP_DEV uint4 rld128(__amdgpu_buffer_rsrc_t r, uint32_t off) {
    return __builtin_bit_cast(uint4, __builtin_amdgcn_raw_buffer_load_b128(r, off, 0, AUX));
}
template <int AUX>
GDP_DEV uint32_t rld32(__amdgpu_buffer_rsrc_t r, uint32_t off) {
    return __builtin_amdgcn_raw_buffer_load_b32(r, off, 0, AUX);
}
template <int AUX>
GDP_DEV uint32_t rld16(__amdgpu_buffer_rsrc_t r, uint32_t off) {
    return __builtin_amdgcn_raw_buffer_load_b16(r, off, 0, AUX);
}
template <int AUX>
GDP_DEV uint32_t rld8(__amdgpu_buffer_rsrc_t r, uint32_t off) {
    return __builtin_amdgcn_raw_buffer_load_b8(r, off, 0, AUX);
}
GDP_DEV void rst128(__amdgpu_buffer_rsrc_t r, uint32_t off, uint4 v) {
    __builtin_amdgcn_raw_buffer_store_b128(__builtin_bit_cast(int __attribute__((ext_vector_type(4))), v), r, off, 0, 0);
}
GDP_DEV void rst32(__amdgpu_buffer_rsrc_t r, uint32_t off, uint32_t v) {
    __builtin_amdgcn_raw_buffer_store_b32(v, r, off, 0, 0);
}

GDP_DEV float f16f(uint16_t bits) { return __half2float(__ushort_as_half(bits)); }
GDP_DEV float sigm(float v) { return 1.0f / (1.0f + __expf(-v)); }

GDP_DEV float wave_sum64(float v) { return vjred::sum64_dpp(v); }

GDP_DEV float halfwave_sum32(float v) { return vjred::sum32_dpp(v); }

// 16-lane butterfly all-reduce in 4 single-instruction DPP moves (0 ds_bpermute, 0 LDS!).
// All 16 lanes in each 16-lane row [0..15], [16..31], [32..47], [48..63] receive the row sum.
GDP_DEV float row16_sum_dpp(float v) {
    v += vjred::dpp<0xB1>(v);   // quad_perm:[1,0,3,2]
    v += vjred::dpp<0x4E>(v);   // quad_perm:[2,3,0,1]
    // Mirrors, not rotations: partners swap, so every lane rounds the same sums and the row shares one exact value.
    v += vjred::dpp<0x141>(v);  // row_half_mirror: quads 0<->1, 2<->3
    v += vjred::dpp<0x140>(v);  // row_mirror: the two halves
    return v;
}

GDP_DEV uint32_t gdp_channel(uint32_t nh, uint32_t h, uint32_t i) {
    if (i < 128u) return h * 128u + i;
    if (i < 512u) {
        const uint32_t m = i - 128u;
        return nh * 128u + ((m >> 7) * nh + h) * 128u + (m & 127u);
    }
    const uint32_t m = i - 512u;
    return nh * 512u + ((m >> 6) * nh + h) * 64u + (m & 63u);
}

}  // namespace

// 1. Batched gate logits: reads each of the 4*nh Q8 rows ONCE into registers, dots against all M exact FP32 x rows.
// Grid: (nh, 4), block: 256. ab_out: f32 [M][nh][4] where [0] = g (decay), [1..3] = beta0..2.
extern "C" __global__ __launch_bounds__(256, 6)
void vj_m5n_gdp_gates_batch(const GdpKA a, float* ab_out) {
    __shared__ float ss[4];
    const uint32_t h = blockIdx.x, r = blockIdx.y, tid = threadIdx.x;
    const uint32_t wave = tid >> 6, lane = tid & 63u;
    const uint32_t row = (r == 0u) ? h : ((r - 1u) * a.nh + h);

    const __amdgpu_buffer_rsrc_t rw = mk_rsrc(r == 0u ? a.w_decay : a.w_beta);
    const __amdgpu_buffer_rsrc_t rd = mk_rsrc(r == 0u ? a.w_decay_d : a.w_beta_d);
    const __amdgpu_buffer_rsrc_t rx = mk_rsrc(a.x);
    const __amdgpu_buffer_rsrc_t rab = mk_rsrc_p(ab_out);

    // dim == 3072 -> 256 threads x 12 elements/thread = 3072 exact!
    // Load 3 groups of 4 consecutive bytes (uint32) per thread? Even better: thread t owns 3 blocks of 4 elements
    // (12 consecutive elements per thread? No: 256 threads x 4 = 1024 -> 3 passes of 1024 -> uint32 q + 1 f16 scale per pass!).
    // Each pass covers 1024 consecutive elements = 32 Q8 blocks -> thread tid owns 4 elements at pass*1024 + tid*4 (aligned to 4, inside ONE 32-block!).
    float w[12];
    const uint32_t w_row_off = row * a.dim;
    const uint32_t d_row_off = row * (a.dim >> 5) * 2u;
#pragma unroll
    for (uint32_t p = 0u; p < 3u; ++p) {
        const uint32_t col = p * 1024u + tid * 4u;
        const uint32_t q4 = rld32<3>(rw, w_row_off + col);
        const float d = f16f(static_cast<uint16_t>(rld16<3>(rd, d_row_off + (col >> 5) * 2u)));
        w[p * 4u + 0u] = static_cast<float>(static_cast<int8_t>(q4)) * d;
        w[p * 4u + 1u] = static_cast<float>(static_cast<int8_t>(q4 >> 8)) * d;
        w[p * 4u + 2u] = static_cast<float>(static_cast<int8_t>(q4 >> 16)) * d;
        w[p * 4u + 3u] = static_cast<float>(static_cast<int8_t>(q4 >> 24)) * d;
    }

    const float dt_b = (r == 0u) ? __uint_as_float(rld32<0>(mk_rsrc(a.dt_bias), h * 4u)) : 0.0f;
    const float neg_a = (r == 0u) ? __uint_as_float(rld32<0>(mk_rsrc(a.neg_exp_a), h * 4u)) : 0.0f;

#pragma unroll 1
    for (uint32_t t = 0u; t < a.m; ++t) {
        const uint32_t xbase = (t * a.x_stride + tid * 4u) * 4u;
        const uint4 x0 = rld128<0>(rx, xbase);
        const uint4 x1 = rld128<0>(rx, xbase + 1024u * 4u);
        const uint4 x2 = rld128<0>(rx, xbase + 2048u * 4u);
        float acc = 0.0f;
        acc = fmaf(w[0], __uint_as_float(x0.x), acc);
        acc = fmaf(w[1], __uint_as_float(x0.y), acc);
        acc = fmaf(w[2], __uint_as_float(x0.z), acc);
        acc = fmaf(w[3], __uint_as_float(x0.w), acc);
        acc = fmaf(w[4], __uint_as_float(x1.x), acc);
        acc = fmaf(w[5], __uint_as_float(x1.y), acc);
        acc = fmaf(w[6], __uint_as_float(x1.z), acc);
        acc = fmaf(w[7], __uint_as_float(x1.w), acc);
        acc = fmaf(w[8], __uint_as_float(x2.x), acc);
        acc = fmaf(w[9], __uint_as_float(x2.y), acc);
        acc = fmaf(w[10], __uint_as_float(x2.z), acc);
        acc = fmaf(w[11], __uint_as_float(x2.w), acc);
        acc = wave_sum64(acc);
        if (lane == 0u) ss[wave] = acc;
        __syncthreads();
        if (tid == 0u) {
            const float logit = (ss[0] + ss[1]) + (ss[2] + ss[3]);
            float val;
            if (r == 0u) {
                const float z = logit + dt_b;
                const float sp = z > 20.0f ? z : log1pf(__expf(z));
                val = __expf(neg_a * sp);
            } else {
                val = sigm(logit);
            }
            rst32(rab, ((t * a.nh + h) * 4u + r) * 4u, __float_as_uint(val));
        }
        __syncthreads();
    }
}

// 2. Fast MUBUF conv1d + SiLU + L2 norm + conv_ring update (reads precomputed gates from ab_in).
// Grid: (nh, m), block: 256.
extern "C" __global__ __launch_bounds__(256, 6)
void vj_m5n_gdp_prep_fast(const GdpKA a, const float* ab_in) {
    __shared__ float y[kGdpConv];
    __shared__ float ss[8];
    const uint32_t h = blockIdx.x, t = blockIdx.y, tid = threadIdx.x;
    const uint32_t ch = a.nh * kGdpConv, pos = a.pos + t;
    constexpr uint32_t OOB = 0x7fffffffu;

    const __amdgpu_buffer_rsrc_t rproj = mk_rsrc(a.proj);
    const __amdgpu_buffer_rsrc_t rring = mk_rsrc(a.conv_ring);
    const __amdgpu_buffer_rsrc_t rcw = mk_rsrc(a.conv_w);
    const __amdgpu_buffer_rsrc_t rrec = mk_rsrc(a.rec);
    const __amdgpu_buffer_rsrc_t rab = mk_rsrc_p(ab_in);

    auto past_off = [&](uint32_t d, uint32_t c, bool& from_proj) -> uint32_t {
        if (t >= d) {
            from_proj = true;
            return ((t - d) * a.proj_stride + c) * 4u;
        }
        from_proj = false;
        return pos >= d ? ((((pos - d) & 7u) * ch + c) * 4u) : OOB;
    };

    // 3 channels per thread: tid, tid+256, tid+512 (< 704).
    for (uint32_t g = 0u; g < 3u; ++g) {
        const uint32_t i = tid + g * 256u;
        if (i >= kGdpConv) continue;
        const uint32_t c = gdp_channel(a.nh, h, i);
        const uint4 wc_u = rld128<0>(rcw, c * 16u);
        const float now = __uint_as_float(rld32<0>(rproj, (t * a.proj_stride + c) * 4u));
        bool fp1, fp2, fp3;
        const uint32_t o1 = past_off(1u, c, fp1);
        const uint32_t o2 = past_off(2u, c, fp2);
        const uint32_t o3 = past_off(3u, c, fp3);
        const float h1 = (o1 == OOB) ? 0.0f : __uint_as_float(rld32<0>(fp1 ? rproj : rring, o1));
        const float h2 = (o2 == OOB) ? 0.0f : __uint_as_float(rld32<0>(fp2 ? rproj : rring, o2));
        const float h3 = (o3 == OOB) ? 0.0f : __uint_as_float(rld32<0>(fp3 ? rproj : rring, o3));
        float acc = __uint_as_float(wc_u.w) * now;
        acc = fmaf(__uint_as_float(wc_u.z), h1, acc);
        acc = fmaf(__uint_as_float(wc_u.y), h2, acc);
        acc = fmaf(__uint_as_float(wc_u.x), h3, acc);
        y[i] = acc * sigm(acc);
        // Last 8 tokens own distinct ring slots (note: written only AFTER reads of t-1..t-3 from conv_ring
        // only touch positions < a.pos; since m >= 8 or distinct slots, wait: if m < 8, a.pos + t could alias
        // (a.pos + t' - d) & 7 for another token t' in the same launch! So only write conv_ring in finish!).
    }
    __syncthreads();

    // L2 norm of q and k0..k2 (first 512 elements of y).
    const uint32_t wave = tid >> 6;
#pragma unroll
    for (uint32_t p = 0u; p < 2u; ++p) {
        const float v = y[p * 256u + tid];
        const float s = wave_sum64(v * v);
        if ((tid & 63u) == 0u) ss[p * 4u + wave] = s;
    }
    __syncthreads();
#pragma unroll
    for (uint32_t p = 0u; p < 2u; ++p) {
        const uint32_t i = p * 256u + tid, b = i >> 7;
        float inv = rsqrtf(ss[2u * b] + ss[2u * b + 1u] + 1e-6f);
        if (b == 0u) inv *= 0.08838834764831845f;
        y[i] *= inv;
    }
    __syncthreads();

    const uint32_t rec_base = ((t * a.nh + h) * kGdpRecElems) * 4u;
#pragma unroll
    for (uint32_t g = 0u; g < 3u; ++g) {
        const uint32_t i = tid + g * 256u;
        if (i < kGdpConv) rst32(rrec, rec_base + i * 4u, __float_as_uint(y[i]));
    }
    if (tid < 4u) {
        const uint32_t v = rld32<0>(rab, ((t * a.nh + h) * 4u + tid) * 4u);
        rst32(rrec, rec_base + (704u + tid) * 4u, v);
    }
}

// 3. 8-WG/head parallel GDP recurrence!
// Grid: (nh, 8) = 64 WGs on 60 CUs, block: 256 threads (8 rows/WG, 32 threads/row, 4 state floats/thread).
// Tiles 4 tokens at a time in 8,640 B LDS (<12 KB -> 6 waves/SIMD!). 0 flat ops, <= 36 VGPR!
extern "C" __global__ __launch_bounds__(256, 6)
void vj_m5n_gdp_recur8(const GdpKA a) {
    constexpr uint32_t kTile = 4u;
    constexpr uint32_t kElemPerTok = 540u;  // 512 (q,k0..2) + 24 (v0..2 for 8 rows) + 4 (g,b0..2)
    __shared__ float tile[kTile * kElemPerTok];  // 8,640 B!

    const uint32_t h = blockIdx.x, q = blockIdx.y, tid = threadIdx.x;
    const uint32_t row_loc = tid >> 5;           // 0..7
    const uint32_t lane32 = tid & 31u;           // 0..31 -> columns 4*lane32 .. 4*lane32+3
    const uint32_t r = q * 8u + row_loc;         // 0..63
    const uint32_t c0 = lane32 * 4u;             // 0..124

    const __amdgpu_buffer_rsrc_t rsring = mk_rsrc(a.s_ring);
    const __amdgpu_buffer_rsrc_t rrec = mk_rsrc(a.rec);
    const __amdgpu_buffer_rsrc_t rout = mk_rsrc(a.out);

    // Load 4 state floats for (h, r, c0..c0+3) via coalesced b128.
    const uint32_t s_elem = r * 128u + c0;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    if (a.pos != 0u) {
        const uint32_t s_off = (((a.pos & 7u) * a.nh + h) * kGdpState + s_elem) * 4u;
        const uint4 sv = rld128<0>(rsring, s_off);
        s0 = __uint_as_float(sv.x);
        s1 = __uint_as_float(sv.y);
        s2 = __uint_as_float(sv.z);
        s3 = __uint_as_float(sv.w);
    }

#pragma unroll 1
    for (uint32_t base = 0u; base < a.m; base += kTile) {
        const uint32_t n = (a.m - base < kTile) ? (a.m - base) : kTile;
        // Cooperatively load n tokens into LDS (each token: 128 uint4 for q/k, plus 24 v floats + 4 gates).
        // 256 threads load 2 tokens' q/k (128 uint4 each = 256 uint4) per pass -> 2 passes for 4 tokens!
        for (uint32_t t = 0u; t < n; ++t) {
            const uint32_t rec_base = ((base + t) * a.nh + h) * kGdpRecElems;
            float* dst = tile + t * kElemPerTok;
            if (tid < 128u) {
                const uint4 qkv = rld128<0>(rrec, (rec_base + tid * 4u) * 4u);
                float4* d4 = reinterpret_cast<float4*>(dst);
                d4[tid] = make_float4(__uint_as_float(qkv.x), __uint_as_float(qkv.y),
                                      __uint_as_float(qkv.z), __uint_as_float(qkv.w));
            } else if (tid < 128u + 24u) {
                const uint32_t vi = tid - 128u;
                const uint32_t j = vi >> 3, rr = q * 8u + (vi & 7u);
                dst[512u + vi] = __uint_as_float(rld32<0>(rrec, (rec_base + 512u + j * 64u + rr) * 4u));
            } else if (tid < 128u + 28u) {
                const uint32_t gi = tid - 152u;
                dst[536u + gi] = __uint_as_float(rld32<0>(rrec, (rec_base + 704u + gi) * 4u));
            }
        }
        __syncthreads();

        for (uint32_t t = 0u; t < n; ++t) {
            const float* rc = tile + t * kElemPerTok;
            const float g = rc[536u];
            const float b0 = rc[537u], b1 = rc[538u], b2 = rc[539u];
#pragma unroll
            for (uint32_t j = 0u; j < 3u; ++j) {
                const float4 kk = *reinterpret_cast<const float4*>(rc + 128u + j * 128u + c0);
                float pred = fmaf(s0, kk.x, fmaf(s1, kk.y, fmaf(s2, kk.z, s3 * kk.w)));
                pred = halfwave_sum32(pred);
                const float gj = (j == 0u) ? g : 1.0f;
                const float beta = (j == 0u) ? b0 : ((j == 1u) ? b1 : b2);
                const float v_r = rc[512u + j * 8u + row_loc];
                const float dv = beta * (v_r - gj * pred);
                s0 = fmaf(dv, kk.x, gj * s0);
                s1 = fmaf(dv, kk.y, gj * s1);
                s2 = fmaf(dv, kk.z, gj * s2);
                s3 = fmaf(dv, kk.w, gj * s3);
            }
            const float4 qq = *reinterpret_cast<const float4*>(rc + c0);
            float o = fmaf(s0, qq.x, fmaf(s1, qq.y, fmaf(s2, qq.z, s3 * qq.w)));
            o = halfwave_sum32(o);
            if (lane32 == 0u)
                rst32(rout, ((base + t) * a.out_stride + h * 64u + r) * 4u, __float_as_uint(o));
            if (a.m <= kGdpStepMaxM) {
                const uint32_t d_off = ((((a.pos + base + t + 1u) & 7u) * a.nh + h) * kGdpState + s_elem) * 4u;
                rst128(rsring, d_off, make_uint4(__float_as_uint(s0), __float_as_uint(s1),
                                                 __float_as_uint(s2), __float_as_uint(s3)));
            }
        }
        __syncthreads();
    }

    if (a.m > kGdpStepMaxM) {
        const uint32_t d_off = ((((a.pos + a.m) & 7u) * a.nh + h) * kGdpState + s_elem) * 4u;
        rst128(rsring, d_off, make_uint4(__float_as_uint(s0), __float_as_uint(s1),
                                         __float_as_uint(s2), __float_as_uint(s3)));
    }
}

// 1b. Wave 4 Zero-barrier 2-deep software-pipelined 1-wave/WG gate logits (2 tokens/WG -> 512 WGs @ M=32!).
// Grid: (nh, 4, ceil(m / 2)), block: 64. Overlaps pass p+1 HBM/L2 loads with pass p FMAs, 0 LDS, 0 barriers!
extern "C" __global__ __launch_bounds__(64, 6)
void vj_m5n_gdp_gates_v2(const GdpKA a, float* ab_out) {
    const uint32_t h = blockIdx.x, r = blockIdx.y, t0 = blockIdx.z * 2u, l = threadIdx.x;
    if (t0 >= a.m) return;
    const uint32_t row = (r == 0u) ? h : ((r - 1u) * a.nh + h);
    const __amdgpu_buffer_rsrc_t rw = mk_rsrc(r == 0u ? a.w_decay : a.w_beta);
    const __amdgpu_buffer_rsrc_t rd = mk_rsrc(r == 0u ? a.w_decay_d : a.w_beta_d);
    const __amdgpu_buffer_rsrc_t rx = mk_rsrc(a.x);
    const __amdgpu_buffer_rsrc_t rab = mk_rsrc_p(ab_out);
    constexpr uint32_t OOB = 0x80000000u;

    const uint32_t w_base = row * a.dim + l * 4u;
    const uint32_t d_base = row * (a.dim >> 5) * 2u + ((l * 4u) >> 5) * 2u;
    const uint32_t xb0 = ((t0 + 0u) < a.m) ? ((t0 + 0u) * a.x_stride + l * 4u) * 4u : OOB;
    const uint32_t xb1 = ((t0 + 1u) < a.m) ? ((t0 + 1u) * a.x_stride + l * 4u) * 4u : OOB;

    auto rld128s = [](__amdgpu_buffer_rsrc_t rs, uint32_t voff, uint32_t soff) {
        return __builtin_bit_cast(uint4, __builtin_amdgcn_raw_buffer_load_b128(rs, voff, soff, 0));
    };
    auto rld32s = [](__amdgpu_buffer_rsrc_t rs, uint32_t voff, uint32_t soff) {
        return __builtin_amdgcn_raw_buffer_load_b32(rs, voff, soff, 0);
    };
    auto rld16s = [](__amdgpu_buffer_rsrc_t rs, uint32_t voff, uint32_t soff) {
        return __builtin_amdgcn_raw_buffer_load_b16(rs, voff, soff, 0);
    };

    float acc[2] = {0.0f, 0.0f};
    auto fma_pass = [&](uint32_t q4, uint32_t d16, const uint4& xa, const uint4& xb) {
        const float d = f16f(static_cast<uint16_t>(d16));
        const float w0 = static_cast<float>(static_cast<int8_t>(q4)) * d;
        const float w1 = static_cast<float>(static_cast<int8_t>(q4 >> 8)) * d;
        const float w2 = static_cast<float>(static_cast<int8_t>(q4 >> 16)) * d;
        const float w3 = static_cast<float>(static_cast<int8_t>(q4 >> 24)) * d;
        acc[0] = fmaf(w0, __uint_as_float(xa.x), fmaf(w1, __uint_as_float(xa.y), fmaf(w2, __uint_as_float(xa.z), fmaf(w3, __uint_as_float(xa.w), acc[0]))));
        acc[1] = fmaf(w0, __uint_as_float(xb.x), fmaf(w1, __uint_as_float(xb.y), fmaf(w2, __uint_as_float(xb.z), fmaf(w3, __uint_as_float(xb.w), acc[1]))));
    };

    // Prologue: load pass 0 into bank A.
    uint32_t qA = rld32s(rw, w_base, 0u);
    uint32_t dA = rld16s(rd, d_base, 0u);
    uint4 xA0 = rld128s(rx, xb0, 0u);
    uint4 xA1 = rld128s(rx, xb1, 0u);

    // dim = 3072 -> 6 ping-pong pairs (12 passes of 256 elements, true vmcnt(4) 2-deep overlap!).
#pragma unroll 1
    for (uint32_t p = 0u; p < 12u; p += 2u) {
        const uint32_t p1 = p + 1u;
        const uint32_t qB = rld32s(rw, w_base, p1 * 256u);
        const uint32_t dB = rld16s(rd, d_base, p1 * 16u);
        const uint4 xB0 = rld128s(rx, xb0, p1 * 1024u);
        const uint4 xB1 = rld128s(rx, xb1, p1 * 1024u);
        __builtin_amdgcn_sched_barrier(0);
        fma_pass(qA, dA, xA0, xA1);
        __builtin_amdgcn_sched_barrier(0);
        if (p + 2u < 12u) {
            const uint32_t p2 = p + 2u;
            qA = rld32s(rw, w_base, p2 * 256u);
            dA = rld16s(rd, d_base, p2 * 16u);
            xA0 = rld128s(rx, xb0, p2 * 1024u);
            xA1 = rld128s(rx, xb1, p2 * 1024u);
            __builtin_amdgcn_sched_barrier(0);
        }
        fma_pass(qB, dB, xB0, xB1);
        __builtin_amdgcn_sched_barrier(0);
    }

    vjred::sum<2u>(acc, 64u, l);
    if (l < 2u && (t0 + l) < a.m) {
        const float logit = acc[0];
        float val;
        if (r == 0u) {
            const float dt_b = __uint_as_float(rld32<0>(mk_rsrc(a.dt_bias), h * 4u));
            const float neg_a = __uint_as_float(rld32<0>(mk_rsrc(a.neg_exp_a), h * 4u));
            const float z = logit + dt_b;
            const float sp = z > 20.0f ? z : log1pf(__expf(z));
            val = __expf(neg_a * sp);
        } else {
            val = sigm(logit);
        }
        rst32(rab, (((t0 + l) * a.nh + h) * 4u + r) * 4u, __float_as_uint(val));
    }
}

// 3b. 56-WG single-wave GDP recurrence (grid (nh, 7) = 56 WGs <= 60 CUs; 16-byte-aligned stride 548).
extern "C" __global__ __launch_bounds__(320, 4)
void vj_m5n_gdp_recur7(const GdpKA a) {
    constexpr uint32_t kTile = 4u;
    constexpr uint32_t kMaxRows = 10u;
    constexpr uint32_t kElemPerTok = (512u + 3u * kMaxRows + 4u + 3u) & ~3u;  // 548 floats: float4 reads stay 16-byte aligned; 8,768 B LDS
    __shared__ float tile[kTile * kElemPerTok];

    const uint32_t h = blockIdx.x, q = blockIdx.y, tid = threadIdx.x;
    const uint32_t r_base = (q < 6u) ? (q * 9u) : 54u;
    const uint32_t n_rows = (q < 6u) ? 9u : 10u;
    const uint32_t row_loc = tid >> 5;           // 0..9
    const uint32_t lane32 = tid & 31u;           // 0..31 -> columns 4*lane32 .. 4*lane32+3
    const bool row_ok = row_loc < n_rows;
    const uint32_t r = r_base + row_loc;         // 0..63 when row_ok
    const uint32_t c0 = lane32 * 4u;             // 0..124

    const __amdgpu_buffer_rsrc_t rsring = mk_rsrc(a.s_ring);
    const __amdgpu_buffer_rsrc_t rrec = mk_rsrc(a.rec);
    const __amdgpu_buffer_rsrc_t rout = mk_rsrc(a.out);

    const uint32_t s_elem = r * 128u + c0;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    if (row_ok && a.pos != 0u) {
        const uint32_t s_off = (((a.pos & 7u) * a.nh + h) * kGdpState + s_elem) * 4u;
        const uint4 sv = rld128<0>(rsring, s_off);
        s0 = __uint_as_float(sv.x);
        s1 = __uint_as_float(sv.y);
        s2 = __uint_as_float(sv.z);
        s3 = __uint_as_float(sv.w);
    }

#pragma unroll 1
    for (uint32_t base = 0u; base < a.m; base += kTile) {
        const uint32_t n = (a.m - base < kTile) ? (a.m - base) : kTile;
        for (uint32_t t = 0u; t < n; ++t) {
            const uint32_t rec_base = ((base + t) * a.nh + h) * kGdpRecElems;
            float* dst = tile + t * kElemPerTok;
            if (tid < 128u) {
                const uint4 qkv = rld128<0>(rrec, (rec_base + tid * 4u) * 4u);
                float4* d4 = reinterpret_cast<float4*>(dst);
                d4[tid] = make_float4(__uint_as_float(qkv.x), __uint_as_float(qkv.y),
                                      __uint_as_float(qkv.z), __uint_as_float(qkv.w));
            } else if (tid < 128u + 3u * kMaxRows) {
                const uint32_t vi = tid - 128u;
                const uint32_t j = vi / kMaxRows, rl = vi - j * kMaxRows;
                dst[512u + vi] = (rl < n_rows)
                    ? __uint_as_float(rld32<0>(rrec, (rec_base + 512u + j * 64u + r_base + rl) * 4u))
                    : 0.0f;
            } else if (tid < 128u + 3u * kMaxRows + 4u) {
                const uint32_t gi = tid - (128u + 3u * kMaxRows);
                dst[512u + 3u * kMaxRows + gi] = __uint_as_float(rld32<0>(rrec, (rec_base + 704u + gi) * 4u));
            }
        }
        __syncthreads();

        if (row_ok) {
            for (uint32_t t = 0u; t < n; ++t) {
                const float* rc = tile + t * kElemPerTok;
                const float g = rc[512u + 3u * kMaxRows + 0u];
                const float b0 = rc[512u + 3u * kMaxRows + 1u];
                const float b1 = rc[512u + 3u * kMaxRows + 2u];
                const float b2 = rc[512u + 3u * kMaxRows + 3u];
#pragma unroll
                for (uint32_t j = 0u; j < 3u; ++j) {
                    const float4 kk = *reinterpret_cast<const float4*>(rc + 128u + j * 128u + c0);
                    float pred = fmaf(s0, kk.x, fmaf(s1, kk.y, fmaf(s2, kk.z, s3 * kk.w)));
                    pred = halfwave_sum32(pred);
                    const float gj = (j == 0u) ? g : 1.0f;
                    const float beta = (j == 0u) ? b0 : ((j == 1u) ? b1 : b2);
                    const float v_r = rc[512u + j * kMaxRows + row_loc];
                    const float dv = beta * (v_r - gj * pred);
                    s0 = fmaf(dv, kk.x, gj * s0);
                    s1 = fmaf(dv, kk.y, gj * s1);
                    s2 = fmaf(dv, kk.z, gj * s2);
                    s3 = fmaf(dv, kk.w, gj * s3);
                }
                const float4 qq = *reinterpret_cast<const float4*>(rc + c0);
                float o = fmaf(s0, qq.x, fmaf(s1, qq.y, fmaf(s2, qq.z, s3 * qq.w)));
                o = halfwave_sum32(o);
                if (lane32 == 0u)
                    rst32(rout, ((base + t) * a.out_stride + h * 64u + r) * 4u, __float_as_uint(o));
                if (a.m <= kGdpStepMaxM) {
                    const uint32_t d_off = ((((a.pos + base + t + 1u) & 7u) * a.nh + h) * kGdpState + s_elem) * 4u;
                    rst128(rsring, d_off, make_uint4(__float_as_uint(s0), __float_as_uint(s1),
                                                     __float_as_uint(s2), __float_as_uint(s3)));
                }
            }
        }
        __syncthreads();
    }

    if (row_ok && a.m > kGdpStepMaxM) {
        const uint32_t d_off = ((((a.pos + a.m) & 7u) * a.nh + h) * kGdpState + s_elem) * 4u;
        rst128(rsring, d_off, make_uint4(__float_as_uint(s0), __float_as_uint(s1),
                                         __float_as_uint(s2), __float_as_uint(s3)));
    }
}

// 3c. Wave 4 1-Wave/WG 16-Lane DPP GDP Recurrence!
// Grid: (nh, 16) = 128 WGs (128 waves <= 240 SIMDs -> EVERY WG gets its OWN dedicated SIMD!), block: 64 (1 wave!).
// 4 rows/WG (100% symmetric, 0 row_ok branch), 16 lanes/row, 8 state floats/lane (2x b128).
// 16-lane butterfly DPP in 4 instructions (0 ds_bpermute!), 4,224 B 16-byte-aligned LDS (kElemPerTok = 528)!
extern "C" __global__ __launch_bounds__(64, 5)
void vj_m5n_gdp_recur16(const GdpKA a) {
    constexpr uint32_t kTile = 2u;
    constexpr uint32_t kElemPerTok = 528u;  // 512 (q,k0..2) + 12 (v0..2 for 4 rows) + 4 (g,b0..2), 16-byte aligned!
    __shared__ float tile[kTile * kElemPerTok];  // 4,224 B

    const uint32_t h = blockIdx.x, q = blockIdx.y, tid = threadIdx.x;
    const uint32_t row_loc = tid >> 4;           // 0..3
    const uint32_t lane16 = tid & 15u;           // 0..15 -> columns 8*lane16 .. 8*lane16+7
    const uint32_t r_base = q * 4u;              // 0, 4, ..., 60
    const uint32_t r = r_base + row_loc;         // 0..63
    const uint32_t c0 = lane16 * 8u;             // 0, 8, ..., 120

    const __amdgpu_buffer_rsrc_t rsring = mk_rsrc(a.s_ring);
    const __amdgpu_buffer_rsrc_t rrec = mk_rsrc(a.rec);
    const __amdgpu_buffer_rsrc_t rout = mk_rsrc(a.out);

    const uint32_t s_elem = r * 128u + c0;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
    if (a.pos != 0u) {
        const uint32_t s_off = (((a.pos & 7u) * a.nh + h) * kGdpState + s_elem) * 4u;
        const uint4 sv0 = rld128<0>(rsring, s_off);
        const uint4 sv1 = rld128<0>(rsring, s_off + 16u);
        s0 = __uint_as_float(sv0.x); s1 = __uint_as_float(sv0.y);
        s2 = __uint_as_float(sv0.z); s3 = __uint_as_float(sv0.w);
        s4 = __uint_as_float(sv1.x); s5 = __uint_as_float(sv1.y);
        s6 = __uint_as_float(sv1.z); s7 = __uint_as_float(sv1.w);
    }

#pragma unroll 1
    for (uint32_t base = 0u; base < a.m; base += kTile) {
        const uint32_t n = (a.m - base < kTile) ? (a.m - base) : kTile;
        // Load n <= 2 tokens into LDS (64 threads x 2 uint4s = 512 floats/token).
        for (uint32_t t = 0u; t < n; ++t) {
            const uint32_t rec_base = ((base + t) * a.nh + h) * kGdpRecElems;
            float* dst = tile + t * kElemPerTok;
            const uint4 qa = rld128<0>(rrec, (rec_base + tid * 4u) * 4u);
            const uint4 qb = rld128<0>(rrec, (rec_base + (tid + 64u) * 4u) * 4u);
            uint32_t vg = 0u;
            if (tid < 12u) {
                const uint32_t j = tid >> 2, rl = tid & 3u;
                vg = rld32<0>(rrec, (rec_base + 512u + j * 64u + r_base + rl) * 4u);
            } else if (tid < 16u) {
                vg = rld32<0>(rrec, (rec_base + 704u + (tid - 12u)) * 4u);
            }
            float4* d4 = reinterpret_cast<float4*>(dst);
            d4[tid] = make_float4(__uint_as_float(qa.x), __uint_as_float(qa.y),
                                  __uint_as_float(qa.z), __uint_as_float(qa.w));
            d4[tid + 64u] = make_float4(__uint_as_float(qb.x), __uint_as_float(qb.y),
                                        __uint_as_float(qb.z), __uint_as_float(qb.w));
            if (tid < 16u) dst[512u + tid] = __uint_as_float(vg);
        }
        __syncthreads();

        for (uint32_t t = 0u; t < n; ++t) {
            const float* rc = tile + t * kElemPerTok;
            const float g = rc[524u], b0 = rc[525u], b1 = rc[526u], b2 = rc[527u];
#pragma unroll
            for (uint32_t j = 0u; j < 3u; ++j) {
                const float4 k0 = *reinterpret_cast<const float4*>(rc + 128u + j * 128u + c0);
                const float4 k1 = *reinterpret_cast<const float4*>(rc + 128u + j * 128u + c0 + 4u);
                float pred = fmaf(s0, k0.x, fmaf(s1, k0.y, fmaf(s2, k0.z, fmaf(s3, k0.w,
                             fmaf(s4, k1.x, fmaf(s5, k1.y, fmaf(s6, k1.z, s7 * k1.w)))))));
                pred = row16_sum_dpp(pred);
                const float gj = (j == 0u) ? g : 1.0f;
                const float beta = (j == 0u) ? b0 : ((j == 1u) ? b1 : b2);
                const float v_r = rc[512u + j * 4u + row_loc];
                const float dv = beta * (v_r - gj * pred);
                s0 = fmaf(dv, k0.x, gj * s0); s1 = fmaf(dv, k0.y, gj * s1);
                s2 = fmaf(dv, k0.z, gj * s2); s3 = fmaf(dv, k0.w, gj * s3);
                s4 = fmaf(dv, k1.x, gj * s4); s5 = fmaf(dv, k1.y, gj * s5);
                s6 = fmaf(dv, k1.z, gj * s6); s7 = fmaf(dv, k1.w, gj * s7);
                __builtin_amdgcn_sched_barrier(0);
            }
            const float4 q0 = *reinterpret_cast<const float4*>(rc + c0);
            const float4 q1 = *reinterpret_cast<const float4*>(rc + c0 + 4u);
            float o = fmaf(s0, q0.x, fmaf(s1, q0.y, fmaf(s2, q0.z, fmaf(s3, q0.w,
                      fmaf(s4, q1.x, fmaf(s5, q1.y, fmaf(s6, q1.z, s7 * q1.w)))))));
            o = row16_sum_dpp(o);
            if (lane16 == 0u)
                rst32(rout, ((base + t) * a.out_stride + h * 64u + r) * 4u, __float_as_uint(o));
            if (a.m <= kGdpStepMaxM) {
                const uint32_t d_off = ((((a.pos + base + t + 1u) & 7u) * a.nh + h) * kGdpState + s_elem) * 4u;
                rst128(rsring, d_off, make_uint4(__float_as_uint(s0), __float_as_uint(s1),
                                                 __float_as_uint(s2), __float_as_uint(s3)));
                rst128(rsring, d_off + 16u, make_uint4(__float_as_uint(s4), __float_as_uint(s5),
                                                       __float_as_uint(s6), __float_as_uint(s7)));
            }
            __builtin_amdgcn_sched_barrier(0);
        }
        __syncthreads();
    }

    if (a.m > kGdpStepMaxM) {
        const uint32_t d_off = ((((a.pos + a.m) & 7u) * a.nh + h) * kGdpState + s_elem) * 4u;
        rst128(rsring, d_off, make_uint4(__float_as_uint(s0), __float_as_uint(s1),
                                         __float_as_uint(s2), __float_as_uint(s3)));
        rst128(rsring, d_off + 16u, make_uint4(__float_as_uint(s4), __float_as_uint(s5),
                                               __float_as_uint(s6), __float_as_uint(s7)));
    }
}

// 4. 1-wave GDP finish: o*silu(z) -> per-head RMSNorm * o_norm -> fused Q8 quant (and conv_ring update for last 8 tokens).
// Grid: (nh, m), block: 64 (1 wave!). 0 LDS, 0 barriers, 0 flat ops!
extern "C" __global__ __launch_bounds__(64, 6)
void vj_m5n_gdp_finish_q8(const GdpKA a, int8_t* xq, float* xs) {
    const uint32_t h = blockIdx.x, t = blockIdx.y, l = threadIdx.x;  // l in 0..63 = row within head h
    const __amdgpu_buffer_rsrc_t rout = mk_rsrc(a.out);
    const __amdgpu_buffer_rsrc_t rproj = mk_rsrc(a.proj);
    const __amdgpu_buffer_rsrc_t ron = mk_rsrc(a.o_norm);

    const float o = __uint_as_float(rld32<0>(rout, (t * a.out_stride + h * 64u + l) * 4u));
    const float z = __uint_as_float(rld32<0>(rproj, (t * a.proj_stride + a.nh * kGdpConv + h * 64u + l) * 4u));
    const float onorm = __uint_as_float(rld32<0>(ron, (h * 64u + l) * 4u));

    const float v = o * (z * sigm(z));
    const float ss = wave_sum64(v * v);
    const float inv = rsqrtf(ss * (1.0f / 64.0f) + 1e-5f);
    const float y = v * inv * onorm;

    // Quantize 64 rows = two 32-element Q8 blocks directly via half-wave shuffle!
    const float amax = ::m5n::wave32_max(fabsf(y));
    const float sc = amax * (1.0f / 127.0f);
    const float qinv = amax > 0.0f ? (127.0f / amax) : 0.0f;
    uint32_t w = static_cast<uint32_t>(static_cast<int>(rintf(y * qinv))) & 255u;
    w |= __shfl_xor(w << 8, 1, 64);
    w |= __shfl_xor(w << 16, 2, 64);
    if ((l & 3u) == 0u)
        rst32(mk_rsrc_p(xq), t * a.out_stride + h * 64u + l, w);
    if ((l & 31u) == 0u)
        rst32(mk_rsrc_p(xs), (t * (a.out_stride >> 5) + h * 2u + (l >> 5)) * 4u, __float_as_uint(sc));

    // Update conv_ring for the last 8 tokens (distinct ring slots, safe across workgroups).
    if (t + 8u >= a.m) {
        const uint32_t ch = a.nh * kGdpConv;
        const __amdgpu_buffer_rsrc_t rring = mk_rsrc(a.conv_ring);
        const uint32_t ring_row = ((a.pos + t) & 7u) * ch;
        for (uint32_t i = l; i < kGdpConv; i += 64u) {
            const uint32_t c = gdp_channel(a.nh, h, i);
            const uint32_t u = rld32<0>(rproj, (t * a.proj_stride + c) * 4u);
            rst32(rring, (ring_row + c) * 4u, u);
        }
    }
}

}  // namespace vegajet::m5n

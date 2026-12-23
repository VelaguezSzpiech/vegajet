// SPDX-License-Identifier: AGPL-3.0-only
// Draft head over the whole vocabulary, see vj_m5n_draft_head_abi.hpp.
#include "ops/kernels/m5n/vj_m5n_draft_head_abi.hpp"
#include "ops/kernels/m5n/vj_m5n_gemv_m_body.hiph"

using namespace vegajet::m5n;
using namespace vegajet::m5n::fastm;

namespace {

__device__ __forceinline__ int clamp7(int v) { return v < -7 ? -7 : v > 7 ? 7 : v; }

__device__ __forceinline__ int sum32i(int v) {
    v += __builtin_amdgcn_mov_dpp(v, 0xB1, 0xF, 0xF, false);
    v += __builtin_amdgcn_mov_dpp(v, 0x4E, 0xF, 0xF, false);
    v += __builtin_amdgcn_mov_dpp(__builtin_amdgcn_mov_dpp(v, 0x141, 0xF, 0xF, false), 0x1B, 0xF, 0xF, false);
    v += __builtin_amdgcn_mov_dpp(__builtin_amdgcn_mov_dpp(v, 0x140, 0xF, 0xF, false), 0x141, 0xF, 0xF, false);
    v += __shfl_xor(v, 16, 64);
    return v;
}

__device__ __forceinline__ void wave_best(float& v, uint32_t& id) {
    for (int o = 32; o > 0; o >>= 1) {
        const float ov = __shfl_xor(v, o, 64);
        const uint32_t oi = __shfl_xor(id, o, 64);
        if (ov > v || (ov == v && oi < id)) { v = ov; id = oi; }
    }
}

// x as 24 chunks of 128 values in -7..7, four bit planes each: q = -8 b3 + 4 b2 + 2 b1 + b0. Bit order of the pack kernel:
// thread sub (b = sub & 7) of a chunk holds bits b, 8 + b, 16 + b, 24 + b of word sub >> 3.
__device__ __forceinline__ void quant_x_bitplanes(const float* x, uint32_t (*xb)[4][4], float* xscale, float* xsum) {
    const uint32_t tid = threadIdx.x, sub = tid & 31u, grp = tid >> 5;
    const uint32_t b = sub & 7u, w = sub >> 3;
#pragma unroll
    for (uint32_t p = 0; p < 3u; ++p) {
        const uint32_t c = p * 8u + grp;
        const float4 f = *reinterpret_cast<const float4*>(x + c * 128u + sub * 4u);
        const float amax = vjred::max32_dpp(fmaxf(fmaxf(fabsf(f.x), fabsf(f.y)), fmaxf(fabsf(f.z), fabsf(f.w))));
        const float d = amax * (1.0f / 7.0f);
        const float inv = d != 0.0f ? 1.0f / d : 0.0f;
        const int q0 = clamp7(static_cast<int>(roundf(f.x * inv)));
        const int q1 = clamp7(static_cast<int>(roundf(f.y * inv)));
        const int q2 = clamp7(static_cast<int>(roundf(f.z * inv)));
        const int q3 = clamp7(static_cast<int>(roundf(f.w * inv)));
#pragma unroll
        for (uint32_t k = 0; k < 4u; ++k) {
            uint32_t my = (((static_cast<uint32_t>(q0) >> k) & 1u) << b)
                        | (((static_cast<uint32_t>(q1) >> k) & 1u) << (8u + b))
                        | (((static_cast<uint32_t>(q2) >> k) & 1u) << (16u + b))
                        | (((static_cast<uint32_t>(q3) >> k) & 1u) << (24u + b));
            my |= __shfl_xor(my, 1, 64);
            my |= __shfl_xor(my, 2, 64);
            my |= __shfl_xor(my, 4, 64);
            if (b == 0u) xb[c][k][w] = my;
        }
        const int s128 = sum32i(q0 + q1 + q2 + q3);
        if (sub == 0u) {
            xscale[c] = d;
            xsum[c] = static_cast<float>(s128);
        }
    }
}

__device__ __forceinline__ int32_t popdot128_1bit(uint4 w, const uint32_t (*xb)[4]) {
    int32_t tot = 0;
#pragma unroll
    for (uint32_t k = 0; k < 4u; ++k) {
        const uint4 x = *reinterpret_cast<const uint4*>(xb[k]);
        VJ_SCHED_BARRIER();
        uint32_t p = __popc(w.x & x.x);
        p += __popc(w.y & x.y);
        p += __popc(w.z & x.z);
        p += __popc(w.w & x.w);
        if (k == 3u) tot -= int32_t(p << 3);
        else tot += int32_t(p << k);
        VJ_SCHED_BARRIER();
    }
    return tot;
}

}  // namespace

// The two best rows by estimated logit of every 96th block of 32 rows.
extern "C" __global__ __launch_bounds__(256, 6) void vj_m5n_draft_1bit_screen(const DraftScreenKA a) {
    __shared__ __attribute__((aligned(16))) uint32_t xb[24][4][4];
    __shared__ float xscale[24];
    __shared__ float xsum[24];
    __shared__ float sbest[64];
    __shared__ uint32_t sidx[64];

    const uint32_t tid = threadIdx.x, lane = tid & 63u, wave = tid >> 6;
    quant_x_bitplanes(a.x, xb, xscale, xsum);
    __syncthreads();

    const Srd srd_b = make_srd(a.wbits, a.rows * 384u);
    const Srd srd_s = make_srd(a.wscale, a.rows * 48u);
    const uint32_t lr = lane & 7u;
    const uint32_t row_in_wg = tid >> 3;
    const uint32_t stride_rows = kDraftScreenWgs * 32u;

    float b0 = -INFINITY, b1 = -INFINITY;
    uint32_t i0 = 0xFFFFFFFFu, i1 = 0xFFFFFFFFu;

    uint32_t r = (blockIdx.x << 5) + row_in_wg;
    uint32_t boff = (r << 8) + (r << 7) + (lr << 4);
    uint32_t soff = (r << 5) + (r << 4) + (lr << 1);
    const uint32_t bstep = (stride_rows << 8) + (stride_rows << 7);
    const uint32_t sstep = (stride_rows << 5) + (stride_rows << 4);

    for (; r < a.rows; r += stride_rows, boff += bstep, soff += sstep) {
        float acc = 0.0f;
#pragma unroll 1
        for (uint32_t p = 0; p < 3u; ++p) {
            const uint32_t c = p * 8u + lr;
            const uint4 w = buf<uint4, 3>(srd_b, boff + (p << 7));
            const uint16_t sc = buf<uint16_t, 3>(srd_s, soff + (p << 4));
            VJ_SCHED_BARRIER();
            acc = fmaf(static_cast<float>(popdot128_1bit(w, xb[c]) << 1) - xsum[c], xscale[c] * half(sc), acc);
        }
        acc = vjred::sum8_dpp(acc);
        if (lr == 0u) {
            if (acc > b0) { b1 = b0; i1 = i0; b0 = acc; i0 = r; }
            else if (acc > b1) { b1 = acc; i1 = r; }
        }
    }

    if (lr == 0u) {
        sbest[row_in_wg] = b0; sidx[row_in_wg] = i0;
        sbest[32u + row_in_wg] = b1; sidx[32u + row_in_wg] = i1;
    }
    __syncthreads();

    if (wave == 0u) {
        float v = sbest[lane]; uint32_t id = sidx[lane];
        float m0 = v; uint32_t id0 = id;
        wave_best(m0, id0);
        if (id == id0) { v = -INFINITY; id = 0xFFFFFFFFu; }
        float m1 = v; uint32_t id1 = id;
        wave_best(m1, id1);
        if (lane == 0u) {
            uint32_t* out = a.cand_ids + blockIdx.x * 2u;
            out[0] = id0; out[1] = id1;
        }
    }
}

// Logits of the candidates, one per wave: quantization, order of the sums and bits of gemv_q8_body with one input row.
extern "C" __global__ __launch_bounds__(256, 6) void vj_m5n_draft_rerank_q8(const DraftRerankKA a) {
    __shared__ __attribute__((aligned(16))) uint32_t sq[768];
    __shared__ float sd[96];
    const uint32_t tid = threadIdx.x, lane = tid & 63u, c = blockIdx.x * 4u + (tid >> 6);
#pragma unroll
    for (uint32_t e = 0; e < 3u; ++e) {
        const uint32_t i = e * 256u + tid;
        const float4 f = reinterpret_cast<const float4*>(a.x)[i];
        float amax = fmaxf(fmaxf(fabsf(f.x), fabsf(f.y)), fmaxf(fabsf(f.z), fabsf(f.w)));
        amax = fmaxf(amax, vjred::lane_xor<4u>(amax));
        amax = fmaxf(amax, vjred::lane_xor<2u>(amax));
        amax = fmaxf(amax, vjred::lane_xor<1u>(amax));
        const float dd = amax / 127.0f, id = dd != 0.0f ? 1.0f / dd : 0.0f;
        sq[i] = q8(f.x, id) | (q8(f.y, id) << 8) | (q8(f.z, id) << 16) | (q8(f.w, id) << 24);
        if ((i & 7u) == 0u) sd[i >> 3] = static_cast<float>(static_cast<_Float16>(dd));
    }
    __syncthreads();
    const uint32_t row = a.cand_ids[c];
    float acc = 0.0f;
    if (row != 0xFFFFFFFFu) {
        const uint4* wq = reinterpret_cast<const uint4*>(a.wq + uint64_t(row) * 3072u);
        const uint16_t* wd = a.wd + uint64_t(row) * 96u;
        uint4 w[3];
        uint16_t d[3];
#pragma unroll
        for (uint32_t e = 0; e < 3u; ++e) w[e] = wq[e * 64u + lane], d[e] = wd[(e * 64u + lane) >> 1];
#pragma unroll
        for (uint32_t e = 0; e < 3u; ++e) {
            const uint32_t i = e * 64u + lane;
            acc = fmaf(half(d[e]) * sd[i >> 1], dot16(w[e], reinterpret_cast<const uint4*>(sq)[i]), acc);
        }
    }
    vjred::sum<1>(&acc, 64u, lane);
    if (lane == 0u) a.cand_logits[c] = row != 0xFFFFFFFFu ? acc : -INFINITY;
}

extern "C" __global__ __launch_bounds__(64, 6) void vj_m5n_draft_cand_top2(const DraftTop2KA a) {
    const uint32_t t = threadIdx.x;
    float v[3];
    uint32_t id[3];
#pragma unroll
    for (uint32_t j = 0; j < 3u; ++j) {
        v[j] = a.cand_logits[j * 64u + t];
        id[j] = a.cand_ids[j * 64u + t];
        if (id[j] != 0xFFFFFFFFu && !(v[j] < 3.0e38f)) v[j] = 3.4e38f;  // NaN or infinite: must win, the host then stops
    }
#pragma unroll
    for (uint32_t k = 0; k < 2u; ++k) {
        float best = -INFINITY;
        uint32_t at = 0xFFFFFFFFu;
#pragma unroll
        for (uint32_t j = 0; j < 3u; ++j)
            if (v[j] > best || (v[j] == best && id[j] < at)) best = v[j], at = id[j];
        wave_best(best, at);
        if (t == 0u) a.out[2u * k] = __float_as_uint(best), a.out[2u * k + 1u] = at == 0xFFFFFFFFu ? at : a.base + at;
#pragma unroll
        for (uint32_t j = 0; j < 3u; ++j)
            if (id[j] == at) v[j] = -INFINITY, id[j] = 0xFFFFFFFFu;
    }
}

// Sign bits and mean magnitude per 128 columns of the Q8 rows.
extern "C" __global__ __launch_bounds__(256, 6) void vj_m5n_draft_pack_1bit(const DraftPackKA a) {
    const uint32_t row = blockIdx.x;
    if (row >= a.rows) return;
    const uint32_t tid = threadIdx.x, sub = tid & 31u, grp = tid >> 5;
    const int8_t* wq = a.wq + uint64_t(row) * 3072u;
    const uint16_t* wd = a.wd + uint64_t(row) * 96u;
    uint32_t* wbits = a.wbits + uint64_t(row) * 96u;
    uint16_t* wscale = a.wscale + uint64_t(row) * 24u;
#pragma unroll 1
    for (uint32_t p = 0; p < 3u; ++p) {
        const uint32_t c = p * 8u + grp;
        const uint32_t elem = c * 128u + sub * 4u;
        const uint32_t q4 = *reinterpret_cast<const uint32_t*>(wq + elem);
        const float d = half(wd[elem >> 5]);
        const int8_t q0 = static_cast<int8_t>(q4);
        const int8_t q1 = static_cast<int8_t>(q4 >> 8);
        const int8_t q2 = static_cast<int8_t>(q4 >> 16);
        const int8_t q3 = static_cast<int8_t>(q4 >> 24);
        float abs_sum = (fabsf(float(q0)) + fabsf(float(q1)) + fabsf(float(q2)) + fabsf(float(q3))) * d;
        abs_sum += vjred::lane_xor<1u>(abs_sum);
        abs_sum += vjred::lane_xor<2u>(abs_sum);
        abs_sum += vjred::lane_xor<4u>(abs_sum);
        abs_sum += vjred::lane_xor<8u>(abs_sum);
        abs_sum += __shfl_xor(abs_sum, 16, 64);
        if (sub == 0u) {
            const _Float16 h = static_cast<_Float16>(abs_sum * (1.0f / 128.0f));
            uint16_t hb;
            __builtin_memcpy(&hb, &h, 2);
            wscale[c] = hb;
        }
        const uint32_t b = sub & 7u;
        uint32_t my = ((q0 >= 0 ? 1u : 0u) << b)
                    | ((q1 >= 0 ? 1u : 0u) << (8u + b))
                    | ((q2 >= 0 ? 1u : 0u) << (16u + b))
                    | ((q3 >= 0 ? 1u : 0u) << (24u + b));
        my |= __shfl_xor(my, 1, 64);
        my |= __shfl_xor(my, 2, 64);
        my |= __shfl_xor(my, 4, 64);
        if (b == 0u) wbits[c * 4u + (sub >> 3)] = my;
    }
}

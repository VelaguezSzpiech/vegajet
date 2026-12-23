// SPDX-License-Identifier: AGPL-3.0-only
#ifndef VJ_CPU_EMU
#define VJ_MLA_PART 7
#include "vj_mla_olora_sliding_delta.hip"
#else
#define VJ_DS41_HEAD_CPU_EMU
#endif
#define VJ_DS41_HEAD_NO_KERNEL
#include "vj_ds41_head.hip"
#include "vj_dspark_ultra_v2.hpp"

namespace vjdsparkv2 {
using namespace vjdelta;
using namespace vjdsparkstraight;
#ifdef VJ_CPU_EMU
template<class T> using Global = T*;
struct float2 { float x, y; };
inline int dot8(unsigned w, unsigned x, int d) {
    for (unsigned j = 0; j < 32; j += 4)
        d += (int(((w >> j) & 15)^8)-8)*(int(((x >> j) & 15)^8)-8);
    return d;
}
#define V2_DEV inline
#define V2_ENTRY extern "C" __global__
#else
template<class T> using Global = T __attribute__((address_space(1)))*;
#define V2_DEV __device__ __forceinline__
V2_DEV int dot8(unsigned w, unsigned x, int d) { return __builtin_amdgcn_sdot8(w, x, d, false); }
#define V2_ENTRY extern "C" __global__ __launch_bounds__(256, 6)
#endif
template<class T> V2_DEV Global<T> at(uint64_t a) { return reinterpret_cast<Global<T>>(a); }
struct Meta { float scale; int sum; };
static_assert(sizeof(Meta) + 2*sizeof(uint4) == kBlockBytes);

// Keep activation bases in scalar descriptors rather than live VGPR pairs.
V2_DEV uint4 vector_at(uint64_t va, unsigned i) {
#ifdef VJ_CPU_EMU
    return at<const uint4>(va)[i];
#else
    const auto src = vj_w4_make_src(reinterpret_cast<const uint8_t*>(va));
    return __builtin_bit_cast(uint4, __builtin_amdgcn_raw_buffer_load_b128(src, 16*i, 0u, 0u));
#endif
}
V2_DEV Meta meta_at(uint64_t va, unsigned i) {
#ifdef VJ_CPU_EMU
    return at<const Meta>(va)[i];
#else
    const auto src = vj_w4_make_src(reinterpret_cast<const uint8_t*>(va));
    return __builtin_bit_cast(Meta, __builtin_amdgcn_raw_buffer_load_b64(src, 8*i, 0u, 0u));
#endif
}

// One pass per input, rather than one requantization per four output rows.
// Each flow-owned row is SoA: lo[groups*nb], hi[groups*nb], meta[groups*nb].
V2_ENTRY void vj_dspark_woa_prep_v2(VjDsparkWoa a) {
    __shared__ uint32_t q[8*8];
    __shared__ float xs[8];
    __shared__ int sums[8];
    const unsigned nb = a.dg / 32, chunks = (nb+7)/8, t = blockIdx.x / chunks;
    const unsigned first = blockIdx.x % chunks * 8, n = nb-first < 8 ? nb-first : 8;
    const unsigned tid = threadIdx.x, b = blockIdx.y * nb + first;
    w4_stage<8>(at<const float>(a.x[t]), b*32, n, q, xs, sums);
    __syncthreads();
    if (tid < n) {
        const unsigned stride = gridDim.y * nb;
        auto dst = at<uint4>(a.y[t]);
        dst[b+tid] = {q[tid], q[8+tid], q[16+tid], q[24+tid]};
        dst[stride+b+tid] = {q[32+tid], q[40+tid], q[48+tid], q[56+tid]};
        at<Meta>(a.y[t] + 32ull*stride)[b+tid] = {xs[tid], sums[tid]};
    }
    w4_drain_all();
}

V2_DEV float sum32(float z) {
    z += w4_xor_f<16>(z); z += w4_xor_f<8>(z); z += w4_xor_f<4>(z);
    z += w4_xor_f<2>(z); z += w4_xor_f<1>(z);
    return z;
}
V2_ENTRY void vj_dspark_woa_w4_v2(VjDsparkWoa a) {
    const unsigned lane = threadIdx.x & 63, r = blockIdx.x*4 + threadIdx.x/64;
    if (r >= a.rows) return;
    const unsigned nb = a.dg/32, stride = gridDim.y*nb, row = blockIdx.y*a.rows+r;
    const auto codes = vj_w4_make_src(reinterpret_cast<const uint8_t*>(a.weights));
    const auto scales = vj_w4_make_src(reinterpret_cast<const uint8_t*>(a.weights + 16ull*stride*a.rows));
    float acc[5] = {};
#pragma unroll 1
    for (unsigned b = lane; b < nb; b += 64) {
        const unsigned i = blockIdx.y*nb+b, wb = row*nb+b;
        const uint4 w = vj_w4_load_b128(codes, wb*16);
        const float sc = w4_f16_to_f32(vj_w4_load_b16(scales, wb*2));
#pragma unroll
        for (unsigned t = 0; t < 5; ++t) if (t < a.queries) {
            const auto x = at<const uint4>(a.x[t]);
            const uint4 lo = x[i], hi = x[stride+i];
            const Meta m = at<const Meta>(a.x[t]+32ull*stride)[i];
            int d = w4_dot_word(w.x, lo.x, lo.y, 0);
            d = w4_dot_word(w.y, lo.z, lo.w, d);
            d = w4_dot_word(w.z, hi.x, hi.y, d);
            d = w4_dot_word(w.w, hi.z, hi.w, d);
            acc[t] = fmaf(float(d-m.sum), sc*m.scale, acc[t]);
            w4_sched_fence();
        }
    }
#pragma unroll
    for (unsigned t = 0; t < 5; ++t) if (t < a.queries) {
        const float z = sum32(acc[t] + __shfl_xor(acc[t], 32, 64));
        if (!lane) at<float>(a.y[t])[row] = z;
    }
    w4_drain_all();
}

// Unlike verify_dense_v4's octets, preserve the draft's 32-lane reduction.
// Stage 96 blocks (one stage for K <= 3072) once per eight output rows.
struct Tile { uint4 x[5][96]; float xs[5][96]; };
template<unsigned M> V2_DEV void tile(DenseArgs a, Tile& s) {
    const unsigned tid = threadIdx.x, sub = tid/32, lane = tid%32;
    const unsigned row = blockIdx.x*8+sub, nb = a.cols/32;
    const auto w = vj_w4_make_src(reinterpret_cast<const uint8_t*>(a.w));
    const auto ws = vj_w4_make_src(reinterpret_cast<const uint8_t*>(a.ws));
    float acc[M] = {};
#pragma unroll 1
    for (unsigned base = 0; base < nb; base += 96) {
        if (base) __syncthreads();
        if (tid < 96 && base+tid < nb) {
#pragma unroll
            for (unsigned first = 0; first < M; first += 3) {
                uint4 v[3]; float sc[3];
#pragma unroll
                for (unsigned j = 0; j < 3 && first+j < M; ++j) {
                    const auto in = a.row[first+j].x ? a.row[first+j] : a.row[0];
                    v[j] = vector_at(in.x,base+tid);
                    sc[j] = meta_at(in.xs,base+tid).scale;
                }
                w4_sched_fence();
#pragma unroll
                for (unsigned j = 0; j < 3 && first+j < M; ++j) {
                    s.x[first+j][tid] = v[j]; s.xs[first+j][tid] = sc[j];
                }
                w4_sched_fence();
            }
        }
        __syncthreads();
        if (row >= a.rows) continue;
        uint4 wt[3]; unsigned scale[3];
#pragma unroll
        for (unsigned h = 0; h < 3; ++h) {
            const unsigned j = base+lane+32*h;
            const unsigned b = j < nb ? row*nb+j : 0;
            wt[h] = vj_w4_load_b128(w, 16*b);
            scale[h] = vj_w4_load_b16(ws, 2*b);
        }
        w4_sched_fence();
#pragma unroll
        for (unsigned h = 0; h < 3; ++h) {
            const unsigned j = lane+32*h;
            if (base+j >= nb) continue;
            const uint4 u = wt[h];
            const float d = w4_f16_to_f32(scale[h]);
#pragma unroll
            for (unsigned t = 0; t < M; ++t) {
                const uint4 v = s.x[t][j];
                int p = dot8(u.x, v.x, 0);
                p = dot8(u.y, v.y, p);
                p = dot8(u.z, v.z, p);
                p = dot8(u.w, v.w, p);
                acc[t] = fmaf(float(p), d*s.xs[t][j], acc[t]);
                w4_sched_fence();
            }
        }
    }
#pragma unroll
    for (unsigned t = 0; t < M; ++t) if (t < a.m) {
        const float z = sum32(acc[t]);
        if (!lane && row < a.rows) at<float>(a.row[t].y)[row] = z;
    }
    w4_drain_all();
}

V2_ENTRY void vj_dspark_tile_w4a4_v2(DenseArgs a) {
    __shared__ Tile s;
    if (a.m <= 3) tile<3>(a,s);
    else tile<5>(a,s);
}

V2_DEV float decode(int8_t q, float s) { return q == -128 ? -0.f : float(q)*s; }
// Wave64 baseline owns consecutive pairs, *not* the router BF16 octets.
V2_ENTRY void vj_dspark_markov_v2(F32Args a) {
    const unsigned r = blockIdx.x*4 + threadIdx.x/64, lane = threadIdx.x%64;
    if (r >= a.rows) return;
    float z = 0;
#pragma unroll 2
    for (unsigned j = lane; j < a.cols/2; j += 64) {
        const unsigned i = r*(a.cols/2)+j;
        const auto x = at<const float2>(a.x)[j];
        float2 w;
        if (a.format == BF16) {
            const unsigned u = at<const unsigned>(a.w)[i];
            w = {vjds41head::as_f32(u<<16), vjds41head::as_f32(u & 0xffff0000u)};
        } else if (a.format == kQ8Exact) {
            const unsigned q = at<const uint16_t>(a.w)[i];
            const float sc = at<const float>(a.w+uint64_t(a.rows)*a.cols)[i/16];
            w = {decode(q, sc), decode(q>>8, sc)};
        } else w = at<const float2>(a.w)[i];
        z = fmaf(w.y, x.y, fmaf(w.x, x.x, z));
    }
    z = sum32(z + __shfl_xor(z, 32, 64));
    if (!lane) at<float>(a.y)[r] = z;
    w4_drain_all();
}

using namespace vjds41head;
V2_DEV void wave_best(float& v, unsigned& id) {
#pragma unroll
    for (unsigned s = 32; s; s >>= 1) {
        const float other = __shfl_xor(v, s, 64);
        const unsigned token = as_u32(__shfl_xor(as_f32(id), s, 64));
        head_merge(v, id, other, token);
    }
}
V2_ENTRY void vj_dspark_argpart_v2(vjds41spec::HeadArgs a) {
    __shared__ float values[4];
    __shared__ unsigned ids[4];
    const unsigned i = threadIdx.x;
    float v = -INFINITY;
    unsigned id = ~0u;
    for (unsigned j = blockIdx.x*256+i; j < a.rows; j += kParts*256)
        head_merge(v, id, at<const float>(a.x)[j]+at<const float>(a.w)[j], a.ws ? at<const unsigned>(a.ws)[j] : a.row0+j);
    wave_best(v, id);
    if (!(i%64)) { values[i/64] = v; ids[i/64] = id; }
    __syncthreads();
    if (!i) {
#pragma unroll
        for (unsigned j = 1; j < 4; ++j) head_merge(v, id, values[j], ids[j]);
        at<float>(a.part)[blockIdx.x] = v;
        at<unsigned>(a.part)[kParts+blockIdx.x] = id;
    }
    w4_drain_all();
}
// Queue boundary supplies local visibility. Only this wave ever sees peer VAs.
V2_ENTRY void vj_dspark_argmax_v2(vjds41spec::HeadArgs a) {
    const unsigned i = threadIdx.x;
    if (i >= kParts) return;
    float v = at<const float>(a.part)[i];
    unsigned id = at<const unsigned>(a.part)[kParts+i];
    wave_best(v, id);
    if (!i) {
#ifdef VJ_CPU_EMU
        *at<unsigned>(a.out_next) = id;
#else
        if (a.tp_n > 1) {
            publish_pair(a, v, id);
        }
        if (a.tp_n <= 1 || wait_and_fold(a, v, id)) vegajet::bar0::store_nt4(a.out_next, id);
#endif
    }
    w4_drain_all();
}
} // namespace vjdsparkv2

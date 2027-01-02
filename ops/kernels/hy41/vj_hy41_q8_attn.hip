// SPDX-License-Identifier: AGPL-3.0-only
// Native-layout one-token Q8_0 kernels for the Hy4.1 Flash attention-matrix stream:
//   Stage A: vj_hy41_q8_attn_in_{16,32,p2_16,p2_32}  even-work 1..4 segments (q_a+kv_a+gate+index_k), bit-exact vs nb12
//   Stage B: vj_hy41_q8_k_exact_{32,64}             coalesced LDS 6-block k_b + rope, bit-exact vs vj_hy41_absorb
//            vj_hy41_q8_ks16_{32,64}                stationary-q 16-lane k_b + rope, <=1e-6 vs double
//            vj_hy41_q8_qk_p{256,512}               fused q_b + pipelined L=16 k_b + rope in one launch
//   Stage D1: vj_hy41_q8_v_exact_{16,32}            stationary-lat 64-lane values*sigmoid, bit-exact vs vj_hy41_values
//             vj_hy41_q8_v_fast_{16,32}             stationary-lat 32-lane dwordx4 values*sigmoid, <=1e-6 vs double
//   Stage D2: vj_hy41_q8_out_{w8,w12,w16,s8,s16}    even-row fixed-tile attn_output, bit-exact vs nb24/nb12
// Compile with -ffp-contract=off. Zero repacking, zero extra VRAM.
#include "ops/kernels/hy41/vj_hy41_simd.hiph"
#include "ops/kernels/hy41/vj_hy41_q8_abi.hpp"
#include "ops/kernels/hy41/vj_hy41_q8_qk.hiph"
#include "core/hy41_step_abi.hpp"

namespace {
using namespace vegajet::hy41;
using namespace vegajet::hy41::simd;

struct Q8Tile { uint32_t q[4]; uint16_t scale; };

__device__ __forceinline__ Q8Tile load_q8_tile(G<const uint8_t> row, unsigned qo, unsigned so) {
    Q8Tile r;
    __builtin_memcpy(r.q, row + qo, 16);
    __builtin_memcpy(&r.scale, row + so, 2);
    return r;
}
__device__ __forceinline__ void load_f4(float* dst, G<const float> src) { __builtin_memcpy(dst, src, 16); }
__device__ __forceinline__ void load_f16(float* dst, G<const float> src) { __builtin_memcpy(dst, src, 64); }

__device__ __forceinline__ float wsum_xor(float v) {
    v += __shfl_xor(v, 1, 64);
    v += __shfl_xor(v, 2, 64);
    v += __shfl_xor(v, 4, 64);
    v += __shfl_xor(v, 8, 64);
    v += __shfl_xor(v, 16, 64);
    v += __shfl_xor(v, 32, 64);
    return v;
}

// ------------------------------------------------------------------ Stage A: q_a + kv_a + gate (+ index_k)
// Up to 4 Q8_0 segments of cols=3072 (nb=12), each segment's rows divisible by P*D.
// Q8Args::s[i].wg_end = cumulative workgroup count; each group owns exact P*D rows (zero remainder).
template <unsigned P, unsigned D>
__device__ __forceinline__ void attn_in_impl(const Q8Args& a) {
    static_assert(P == 1u || P == 2u);
    constexpr unsigned NB = 12u, WIDTH = NB * 256u, STRIDE = NB * 272u, R = P * D;
    if (a.abi != kQ8Abi) return;
    const unsigned g = blockIdx.x;
    unsigned wg0 = 0u;
    Q8Seg s = a.s[0];
#pragma unroll
    for (unsigned i = 1u; i < 4u; ++i) {
        if (i < a.nseg && g >= a.s[i - 1u].wg_end) {
            wg0 = a.s[i - 1u].wg_end;
            s = a.s[i];
        }
    }
    const unsigned tid = threadIdx.x;
    const unsigned p = P == 1u ? 0u : (tid / 192u);
    const unsigned lt = P == 1u ? tid : (tid - p * 192u);
    const unsigned blk = lt >> 4, lane = lt & 15u;
    const unsigned row0 = (g - wg0) * R;
    const unsigned qo = blk * 256u + lane * 16u;
    const unsigned so = WIDTH + blk * 16u + 2u * (lane >> 1);

    float x[16];
    load_f16(x, gp<const float>(s.x) + qo);

    __shared__ float part[R * NB];
    auto w = gp<const uint8_t>(s.w) + uint64_t(row0 + p) * STRIDE;
    Q8Tile cur = load_q8_tile(w, qo, so);
#pragma nounroll
    for (unsigned j = 0u; j < D; ++j) {
        auto next_w = w + (j + 1u < D ? uint64_t(P) * STRIDE : 0ull);
        Q8Tile nxt = load_q8_tile(next_w, qo, so);
        __builtin_amdgcn_sched_barrier(0);
        float dot = 0.f;
#pragma unroll
        for (unsigned k = 0u; k < 4u; ++k) dot = dot4(cur.q[k], x + 4u * k, dot);
        const float v = sum16(q8_scaled_dot(dot, cur.scale));
        if (lane == 15u) part[(j * P + p) * NB + blk] = v;
        cur = nxt;
        w = next_w;
    }
    __syncthreads();
    if (tid < R) {
        float y = 0.f;
#pragma unroll
        for (unsigned b = 0u; b < NB; ++b) y += part[tid * NB + b];
        gp<float>(s.y)[row0 + tid] = y;
    }
}

// ------------------------------------------------------------------ Stage B1: Bit-exact k_b + rope
// Coalesced 256-thread LDS load of 32 rows (32 * 204 B = 6528 B = 1632 u32), then 192 threads
// evaluate all 32x6 Q8 blocks in exact vj_hy41_absorb arithmetic order, then 32 threads sum b=0..5.
// B = batches of 32 rows per group (B=1 -> 32 rows, nh*16 groups; B=2 -> 64 rows, nh*8 groups).
template <unsigned B>
__device__ __forceinline__ void k_exact_impl(const AbsorbKA& a) {
    static_assert(B == 1u || B == 2u);
    constexpr unsigned GPH = 16u / B;
    const unsigned t = threadIdx.x;
    const unsigned h = blockIdx.x / GPH;
    const unsigned r0 = (blockIdx.x % GPH) * (32u * B);

    __shared__ float qs[256];
    __shared__ uint32_t raw[1632];
    __shared__ float blk_sum[192];

    qs[t] = gp<const float>(a.q)[uint64_t(h) * 256u + t];
    __syncthreads();

    auto out = gp<float>(a.qh) + uint64_t(h) * 576u;
    if (r0 == 0u && t < 32u) {
        auto cs = gp<const float>(a.rope) + 2u * t;
        const float x = qs[192u + 2u * t], y = qs[192u + 2u * t + 1u];
        out[512u + 2u * t] = x * cs[0] - y * cs[1];
        out[512u + 2u * t + 1u] = y * cs[0] + x * cs[1];
    }

    for (unsigned batch = 0u; batch < B; ++batch) {
        const unsigned rb = r0 + batch * 32u;
        auto src = gp<const uint32_t>(a.k_b + (uint64_t(h) * 512u + rb) * 204u);
#pragma unroll
        for (unsigned k = 0u; k < 7u; ++k) {
            const unsigned idx = k * 256u + t;
            if (idx < 1632u) raw[idx] = src[idx];
        }
        __syncthreads();
        if (t < 192u) {
            const unsigned lr = t / 6u, b = t % 6u;
            const unsigned rbase = lr * 51u;
            const uint32_t sw = raw[rbase + 48u + (b >> 1)];
            const uint16_t su = static_cast<uint16_t>((b & 1u) ? (sw >> 16) : (sw & 0xffffu));
            const float d = half(su);
            float v = 0.0f;
            const unsigned qbase = rbase + b * 8u;
            const unsigned cbase = b * 32u;
#pragma unroll
            for (unsigned i = 0u; i < 8u; ++i) {
                const uint32_t q = raw[qbase + i];
                const unsigned c = cbase + i * 4u;
                v += float(int8_t(q)) * qs[c]
                   + float(int8_t(q >> 8)) * qs[c + 1u]
                   + float(int8_t(q >> 16)) * qs[c + 2u]
                   + float(int8_t(q >> 24)) * qs[c + 3u];
            }
            blk_sum[t] = d * v;
        }
        __syncthreads();
        if (t < 32u) {
            float s = 0.0f;
#pragma unroll
            for (unsigned b = 0u; b < 6u; ++b) s += blk_sum[t * 6u + b];
            out[rb + t] = s;
        }
        if (batch + 1u < B) __syncthreads();
    }
}

// ------------------------------------------------------------------ Stage B2: Stationary-q 16-lane k_b + rope
// 256 threads = 16 parallel rows x 16 lanes/row. Each lane holds 12 floats of q[h] stationary
// (3 chunks x 4 floats at j*64 + lane*4). AHEAD=1 pipelining over D rows/slot -> 16*D rows/WG.
struct K16Rec { uint32_t q[3]; uint16_t sc[3]; };
__device__ __forceinline__ K16Rec load_k16(G<const uint8_t> row, unsigned l) {
    K16Rec r;
#pragma unroll
    for (unsigned j = 0u; j < 3u; ++j) {
        __builtin_memcpy(&r.q[j], row + j * 64u + l * 4u, 4);
        __builtin_memcpy(&r.sc[j], row + 192u + 2u * (j * 2u + (l >> 3)), 2);
    }
    return r;
}

template <unsigned D>
__device__ __forceinline__ void ks16_impl(const AbsorbKA& a) {
    static_assert(D == 2u || D == 4u);
    constexpr unsigned TILE = 16u * D, GPH = 512u / TILE;
    const unsigned t = threadIdx.x, p = t >> 4, l = t & 15u;
    const unsigned h = blockIdx.x / GPH;
    const unsigned r0 = (blockIdx.x % GPH) * TILE;

    auto qh = gp<const float>(a.q) + uint64_t(h) * 256u;
    float ax[3][4];
#pragma unroll
    for (unsigned j = 0u; j < 3u; ++j) load_f4(ax[j], qh + j * 64u + l * 4u);

    auto out = gp<float>(a.qh) + uint64_t(h) * 576u;
    if (r0 == 0u && t < 32u) {
        auto cs = gp<const float>(a.rope) + 2u * t;
        const float u = qh[192u + 2u * t], v = qh[192u + 2u * t + 1u];
        out[512u + 2u * t] = u * cs[0] - v * cs[1];
        out[512u + 2u * t + 1u] = v * cs[0] + u * cs[1];
    }

    auto w = gp<const uint8_t>(a.k_b) + (uint64_t(h) * 512u + r0 + p) * 204u;
    K16Rec cur = load_k16(w, l);
#pragma unroll
    for (unsigned j = 0u; j < D; ++j) {
        auto next_w = w + (j + 1u < D ? 16u * 204u : 0u);
        K16Rec nxt = load_k16(next_w, l);
        __builtin_amdgcn_sched_barrier(0);
        float s = 0.f;
#pragma unroll
        for (unsigned c = 0u; c < 3u; ++c) {
            const float d = dot4(cur.q[c], ax[c], 0.f);
            s += q8_scaled_dot(d, cur.sc[c]);
        }
        s = sum16(s);
        if (l == 15u) out[r0 + j * 16u + p] = s;
        cur = nxt;
        w = next_w;
    }
}

// ------------------------------------------------------------------ Stage B3: Pipelined fused Q+K (L=16 AHEAD=1 in K phase)
template <unsigned T>
__device__ __forceinline__ void qk_pipe_impl(const q8role::QKArgs& a, unsigned h, float* lds) {
    static_assert(T == 256u || T == 512u);
    constexpr unsigned waves = T / 64u;
    const unsigned t = threadIdx.x, b = (t / 16u) % 4u, lane = t % 16u;
#ifdef HY41_EMU
    const unsigned wave = t / 64u;
#else
    const unsigned wave = __builtin_amdgcn_readfirstlane(t / 64u);
#endif
    const auto w = gp<const uint8_t>(a.q_b) + uint64_t(h) * 256u * 1088u;
    float x[16];
#pragma unroll
    for (unsigned j = 0u; j < 4u; ++j) q8role::load_x4(x + 4u * j, gp<const float>(a.qr) + 256u * b + 16u * lane + 4u * j);
    q8role::Block cur = q8role::load_block(w + wave * 1088u, b, lane, 4u);
#pragma nounroll
    for (unsigned row = wave; row < 256u; row += waves) {
        const unsigned next = row + waves < 256u ? row + waves : row;
        q8role::Block r = q8role::load_block(w + next * 1088u, b, lane, 4u);
        __builtin_amdgcn_sched_barrier(0);
        float dot = 0.f;
#pragma unroll
        for (unsigned j = 0u; j < 4u; ++j) dot = dot4(cur.q[j], x + 4u * j, dot);
        const float v = sum16(q8_scaled_dot(dot, cur.scale));
        if (lane == 15u) lds[4u * row + b] = v;
        cur = r;
    }
    __syncthreads();
    float* q = lds + 1024u;
    if (t < 256u) {
        float v = 0.f;
#pragma unroll
        for (unsigned j = 0u; j < 4u; ++j) v += lds[4u * t + j];
        q[t] = v;
        gp<float>(a.q)[uint64_t(h) * 256u + t] = v;
    }
    __syncthreads();

    auto out = gp<float>(a.qh) + uint64_t(h) * 576u;
    if (t < 32u) {
        auto cs = gp<const float>(a.rope) + 2u * t;
        const float u = q[192u + 2u * t], v = q[192u + 2u * t + 1u];
        out[512u + 2u * t] = u * cs[0] - v * cs[1];
        out[512u + 2u * t + 1u] = v * cs[0] + u * cs[1];
    }

    constexpr unsigned P = T / 16u;
    const unsigned p = t >> 4, l = t & 15u;
    float ax[3][4];
#pragma unroll
    for (unsigned j = 0u; j < 3u; ++j)
#pragma unroll
        for (unsigned k = 0u; k < 4u; ++k) ax[j][k] = q[j * 64u + l * 4u + k];

    auto kw = gp<const uint8_t>(a.k_b) + (uint64_t(h) * 512u + p) * 204u;
    K16Rec kc = load_k16(kw, l);
#pragma nounroll
    for (unsigned row = p; row < 512u; row += P) {
        auto knw = kw + (row + P < 512u ? P * 204u : 0u);
        K16Rec kn = load_k16(knw, l);
        __builtin_amdgcn_sched_barrier(0);
        float s = 0.f;
#pragma unroll
        for (unsigned c = 0u; c < 3u; ++c) {
            const float d = dot4(kc.q[c], ax[c], 0.f);
            s += q8_scaled_dot(d, kc.sc[c]);
        }
        s = sum16(s);
        if (l == 15u) out[row] = s;
        kc = kn;
        kw = knw;
    }
}

// ------------------------------------------------------------------ Stage D1a: Bit-exact stationary-lat values
// 256 threads = 4 waves x 64 lanes/row. Holds z[0..511] (8 floats/lane) stationary in registers.
// Loops D rows/wave (4*D rows/WG) with AHEAD=1 prefetch. Exact vj_hy41_values math + wsum_xor + expf.
struct V64Rec { uint32_t q0, q1; uint16_t d0, d1; float gate; };
__device__ __forceinline__ V64Rec load_v64(G<const uint8_t> row, G<const float> gate_p, unsigned lane) {
    V64Rec r;
    const unsigned i0 = lane * 4u, i1 = 256u + lane * 4u;
    __builtin_memcpy(&r.q0, row + i0, 4);
    __builtin_memcpy(&r.d0, row + 512u + (i0 >> 5) * 2u, 2);
    __builtin_memcpy(&r.q1, row + i1, 4);
    __builtin_memcpy(&r.d1, row + 512u + (i1 >> 5) * 2u, 2);
    r.gate = *gate_p;
    return r;
}

template <unsigned D>
__device__ __forceinline__ void v_exact_impl(const ValuesKA& a) {
    static_assert(D == 4u || D == 8u);
    constexpr unsigned TILE = 4u * D, GPH = 256u / TILE;
    const unsigned t = threadIdx.x, lane = t & 63u, wave = t >> 6;
    const unsigned h = blockIdx.x / GPH;
    const unsigned r0 = (blockIdx.x % GPH) * TILE;

    auto z = gp<const float>(a.lat) + uint64_t(h) * 512u;
    float z0[4], z1[4];
    load_f4(z0, z + lane * 4u);
    load_f4(z1, z + 256u + lane * 4u);

    const unsigned base_c = h * 256u + r0 + wave;
    auto w = gp<const uint8_t>(a.v_b) + uint64_t(base_c) * 544u;
    auto gp_in = gp<const float>(a.gate) + base_c;
    auto o = gp<float>(a.o) + base_c;

    V64Rec cur = load_v64(w, gp_in, lane);
#pragma nounroll
    for (unsigned j = 0u; j < D; ++j) {
        auto nw = w + (j + 1u < D ? 4u * 544u : 0u);
        auto ng = gp_in + (j + 1u < D ? 4u : 0u);
        V64Rec nxt = load_v64(nw, ng, lane);
        __builtin_amdgcn_sched_barrier(0);
        float s = 0.0f;
        s += half(cur.d0) * (float(int8_t(cur.q0)) * z0[0] + float(int8_t(cur.q0 >> 8)) * z0[1]
                           + float(int8_t(cur.q0 >> 16)) * z0[2] + float(int8_t(cur.q0 >> 24)) * z0[3]);
        s += half(cur.d1) * (float(int8_t(cur.q1)) * z1[0] + float(int8_t(cur.q1 >> 8)) * z1[1]
                           + float(int8_t(cur.q1 >> 16)) * z1[2] + float(int8_t(cur.q1 >> 24)) * z1[3]);
        s = wsum_xor(s);
        if (lane == 0u) o[j * 4u] = s * (1.0f / (1.0f + expf(-cur.gate)));
        cur = nxt;
        w = nw;
        gp_in = ng;
    }
}

// ------------------------------------------------------------------ Stage D1b: Fast stationary-lat values (B=2, dwordx4)
// 256 threads = 8 parallel rows x 32 lanes/row (B=2 chunks of 16 lanes). 16B coalesced loads.
template <unsigned D>
__device__ __forceinline__ void v_fast_impl(const ValuesKA& a) {
    static_assert(D == 2u || D == 4u);
    constexpr unsigned P = 8u, TILE = P * D, GPH = 256u / TILE;
    const unsigned t = threadIdx.x, p = t >> 5, b = (t >> 4) & 1u, lane = t & 15u;
    const unsigned h = blockIdx.x / GPH;
    const unsigned r0 = (blockIdx.x % GPH) * TILE;
    const unsigned qo = b * 256u + lane * 16u;
    const unsigned so = 512u + b * 16u + 2u * (lane >> 1);

    float x[16];
    load_f16(x, gp<const float>(a.lat) + uint64_t(h) * 512u + qo);

    __shared__ float part[TILE * 2u];
    auto w = gp<const uint8_t>(a.v_b) + uint64_t(h * 256u + r0 + p) * 544u;
    Q8Tile cur = load_q8_tile(w, qo, so);
#pragma unroll
    for (unsigned j = 0u; j < D; ++j) {
        auto nw = w + (j + 1u < D ? P * 544u : 0u);
        Q8Tile nxt = load_q8_tile(nw, qo, so);
        __builtin_amdgcn_sched_barrier(0);
        float dot = 0.f;
#pragma unroll
        for (unsigned k = 0u; k < 4u; ++k) dot = dot4(cur.q[k], x + 4u * k, dot);
        const float v = sum16(q8_scaled_dot(dot, cur.scale));
        if (lane == 15u) part[(j * P + p) * 2u + b] = v;
        cur = nxt;
        w = nw;
    }
    __syncthreads();
    if (t < TILE) {
        const unsigned at = h * 256u + r0 + t;
        const float s = part[t * 2u] + part[t * 2u + 1u];
        gp<float>(a.o)[at] = s * (1.0f / (1.0f + expf1(-gp<const float>(a.gate)[at])));
    }
}

// ------------------------------------------------------------------ Stage D2: Even-row fixed-tile attn_output
// Exact D rows per workgroup (zero remainder), bit-exact vs vj_hy41_q8_row1_nb24 / nb12.
// ROOM = 24 (block=384, nb in 1..24) or ROOM = 12 (block=192, nb in 1..12).
template <unsigned ROOM, unsigned D>
__device__ __forceinline__ void out_impl(const Q8Args& a) {
    static_assert((ROOM == 24u || ROOM == 12u) && D * ROOM <= 1024u);
    if (a.abi != kQ8Abi) return;
    const Q8Seg s = a.s[0];
    const unsigned nb = s.shape & 255u;
    const unsigned tid = threadIdx.x, blk = tid >> 4, lane = tid & 15u;
    const unsigned row0 = blockIdx.x * D;
    const unsigned width = nb * 256u, stride = nb * 272u;
    __shared__ float part[D * ROOM];

    if (blk < nb) {
        const unsigned qo = blk * 256u + lane * 16u;
        const unsigned so = width + blk * 16u + 2u * (lane >> 1);
        float x[16];
        load_f16(x, gp<const float>(s.x) + qo);
        auto w = gp<const uint8_t>(s.w) + uint64_t(row0) * stride;
        Q8Tile cur = load_q8_tile(w, qo, so);
#pragma nounroll
        for (unsigned j = 0u; j < D; ++j) {
            auto nw = w + (j + 1u < D ? stride : 0u);
            Q8Tile nxt = load_q8_tile(nw, qo, so);
            __builtin_amdgcn_sched_barrier(0);
            float dot = 0.f;
#pragma unroll
            for (unsigned k = 0u; k < 4u; ++k) dot = dot4(cur.q[k], x + 4u * k, dot);
            const float v = sum16(q8_scaled_dot(dot, cur.scale));
            if (lane == 15u) part[j * nb + blk] = v;
            cur = nxt;
            w = nw;
        }
    }
    __syncthreads();
    if (tid < D) {
        float y = 0.f;
        for (unsigned b = 0u; b < nb; ++b) y += part[tid * nb + b];
        gp<float>(s.y)[row0 + tid] = y;
    }
}

}  // namespace

#define HY_K(name, threads, vgpr, sig, ...) \
extern "C" __global__ __launch_bounds__(threads, 1) __attribute__((amdgpu_num_vgpr(vgpr))) \
void name sig { __VA_ARGS__; }

HY_K(vj_hy41_q8_attn_in_16,    192, 40, (Q8Args a), attn_in_impl<1u, 16u>(a))
HY_K(vj_hy41_q8_attn_in_32,    192, 40, (Q8Args a), attn_in_impl<1u, 32u>(a))
HY_K(vj_hy41_q8_attn_in_p2_16, 384, 40, (Q8Args a), attn_in_impl<2u,  8u>(a))
HY_K(vj_hy41_q8_attn_in_p2_32, 384, 40, (Q8Args a), attn_in_impl<2u, 16u>(a))

HY_K(vj_hy41_q8_k_exact_32,    256, 40, (AbsorbKA a), k_exact_impl<1u>(a))
HY_K(vj_hy41_q8_k_exact_64,    256, 40, (AbsorbKA a), k_exact_impl<2u>(a))
HY_K(vj_hy41_q8_ks16_32,       256, 40, (AbsorbKA a), ks16_impl<2u>(a))
HY_K(vj_hy41_q8_ks16_64,       256, 40, (AbsorbKA a), ks16_impl<4u>(a))

HY_K(vj_hy41_q8_qk_p256,       256, 40, (q8role::QKArgs a), __shared__ float lds[q8role::qk_floats]; qk_pipe_impl<256u>(a, blockIdx.x, lds))
HY_K(vj_hy41_q8_qk_p512,       512, 40, (q8role::QKArgs a), __shared__ float lds[q8role::qk_floats]; qk_pipe_impl<512u>(a, blockIdx.x, lds))

HY_K(vj_hy41_q8_v_exact_16,    256, 40, (ValuesKA a), v_exact_impl<4u>(a))
HY_K(vj_hy41_q8_v_exact_32,    256, 40, (ValuesKA a), v_exact_impl<8u>(a))
HY_K(vj_hy41_q8_v_fast_16,     256, 40, (ValuesKA a), v_fast_impl<2u>(a))
HY_K(vj_hy41_q8_v_fast_32,     256, 40, (ValuesKA a), v_fast_impl<4u>(a))

HY_K(vj_hy41_q8_out_w8,        384, 40, (Q8Args a), out_impl<24u,  8u>(a))
HY_K(vj_hy41_q8_out_w12,       384, 40, (Q8Args a), out_impl<24u, 12u>(a))
HY_K(vj_hy41_q8_out_w16,       384, 40, (Q8Args a), out_impl<24u, 16u>(a))
HY_K(vj_hy41_q8_out_s8,        192, 40, (Q8Args a), out_impl<12u,  8u>(a))
HY_K(vj_hy41_q8_out_s16,       192, 40, (Q8Args a), out_impl<12u, 16u>(a))
#undef HY_K

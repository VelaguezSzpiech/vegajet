// SPDX-License-Identifier: AGPL-3.0-only
// Zero-extra-VRAM q8s attention-matrix, Engram, layer-0 dense, and GPU repack kernels (gfx906).
// All argument structs are <= 96 B (fit directly in Launch::ka[256]). Zero spin-waits: K-split
// forms use wait-free atomic completion counting with deterministic fixed-order reduction 0..S-1.
// Compile with -ffp-contract=off.
#include "ops/kernels/hy41/vj_hy41_q8s_loop.hiph"
#include "ops/kernels/hy41/vj_hy41_q8s_attn_abi.hpp"

namespace {
using namespace vegajet::hy41;

// ---------------------------------------------------------------- 1. Stage A: 1..4 segments sharing x (cols=3072=48 recs)
template <uint32_t WAVES>
__device__ __forceinline__ void q8s_in_impl(const Q8sInKA& a) {
    static_assert(48u % WAVES == 0u && WAVES >= 2u);
    constexpr uint32_t NREC = 48u / WAVES;
    const uint32_t g = q8s::uniform(blockIdx.x);
    const uint32_t seg = (g >= a.wg_end[0] ? 1u : 0u) + (g >= a.wg_end[1] ? 1u : 0u) + (g >= a.wg_end[2] ? 1u : 0u);
    if (seg >= a.nseg || g >= a.wg_end[seg]) return;
    const uint32_t t = g - (seg == 0u ? 0u : a.wg_end[seg - 1u]);
    const uint32_t lane = threadIdx.x & 63u;
    const uint32_t wave = q8s::uniform(threadIdx.x >> 6);
    const uint32_t first = wave * NREC;
    const uint64_t w = a.w[seg] + (uint64_t(t) * 48u + first) * kQ8sRec;
    const uint64_t x = a.x + uint64_t(first * 64u) * 4u;
    const float v = q8s::rows64(w, x, NREC);

    __shared__ float part[WAVES * 64u];
    part[wave * 64u + lane] = v;
    __syncthreads();
    if (wave != 0u) return;
    float s = part[lane];
#pragma unroll
    for (uint32_t j = 1u; j < WAVES; ++j) s += part[j * 64u + lane];
    simd::gp<float>(a.y[seg])[t * 64u + lane] = s;
}

// ---------------------------------------------------------------- 2. Single q8s matrix (optional wait-free K-split & SwiGLU)
template <uint32_t WAVES, uint32_t FLAT, uint32_t SPLIT>
__device__ __forceinline__ void q8s_one_impl(const Q8sOneKA& a) {
    static_assert(WAVES >= 2u && SPLIT >= 1u && SPLIT <= kQ8sMaxSplit);
    const uint32_t g = q8s::uniform(blockIdx.x);
    const uint32_t t = g / SPLIT, part_of = g % SPLIT;
    const uint32_t recs = a.cols >> 6;
    if ((t << 6) >= a.rows || recs == 0u) return;

    constexpr uint32_t TOTW = WAVES * SPLIT;
    const uint32_t q = recs / TOTW, rem = recs % TOTW;
    const uint32_t lane = threadIdx.x & 63u;
    const uint32_t wave = q8s::uniform(threadIdx.x >> 6);
    const uint32_t j0 = part_of * WAVES + wave;
    const uint32_t first = q8s_first(j0, q, rem), n = q8s_count(j0, q, rem);
    const uint64_t w = a.w + (uint64_t(t) * recs + first) * kQ8sRec;
    const uint64_t x = a.x + uint64_t(first * 64u) * 4u;

    float v;
    if constexpr (FLAT > 0u) {
        if (n != FLAT) return;
        v = q8s::rows64_flat<FLAT>(w, x);
    } else {
        v = q8s::rows64(w, x, n);
    }

    __shared__ float part[WAVES * 64u];
    part[wave * 64u + lane] = v;
    __syncthreads();
    if (wave != 0u) return;

    const bool pair = a.mode == kQ8sSwiGlu;
    const uint32_t outs = pair ? 32u : 64u;
    const uint32_t at = pair ? ((2u * lane) & 63u) : lane;
    float up = 0.f;

    if constexpr (SPLIT > 1u) {
        v = part[lane];
#pragma unroll
        for (uint32_t j = 1u; j < WAVES; ++j) v += part[j * 64u + lane];
        const uint64_t tmp = a.tmp + uint64_t(t) * kQ8sTmp;
        *simd::gp<float>(tmp + q8s_tmp_part(part_of, lane)) = v;
        uint32_t others = 0u;
        __atomic_thread_fence(__ATOMIC_RELEASE);
        const auto done = simd::gp<uint32_t>(tmp);
        if (lane == 0u) others = __atomic_fetch_add(done, 1u, __ATOMIC_RELAXED);
        others = q8s::first_lane(others);
        if (others != SPLIT - 1u) return;
        __atomic_thread_fence(__ATOMIC_ACQUIRE);
        if (lane == 0u) *done = 0u;
        const auto sum_parts = [&](uint32_t l) {
            float p[SPLIT];
#pragma unroll
            for (uint32_t k = 0u; k < SPLIT; ++k) p[k] = *simd::gp<const float>(tmp + q8s_tmp_part(k, l));
#pragma unroll
            for (uint32_t k = 1u; k < SPLIT; ++k) p[0] += p[k];
            return p[0];
        };
        v = sum_parts(at);
        if (pair) {
            up = sum_parts(at + 1u);
            v = v / (1.0f + simd::expf1(-v)) * up;
        }
    } else {
        v = part[at];
#pragma unroll
        for (uint32_t j = 1u; j < WAVES; ++j) v += part[j * 64u + at];
        if (pair) {
#pragma unroll
            for (uint32_t j = 0u; j < WAVES; ++j) up += part[j * 64u + at + 1u];
            v = v / (1.0f + simd::expf1(-v)) * up;
        }
    }
    if (lane >= outs) return;
    const auto y = simd::gp<float>(a.y) + t * outs + lane;
    if (a.mode == kQ8sAdd) v += *y;
    *y = v;
}

// ---------------------------------------------------------------- 3. Drop-in AbsorbKA: k_b (512x192) + RoPE
// Grid = nh * 8, block = 64 (1 wave = 64 rows, 3 records = 192 cols). Tile 0 lanes 0..31 apply RoPE to q[h][192..255].
template <bool FLAT>
__device__ __forceinline__ void q8s_kb_impl(const AbsorbKA& a) {
    const uint32_t g = q8s::uniform(blockIdx.x);
    const uint32_t h = g >> 3, tile = g & 7u;
    if (h >= a.nh) return;
    const uint32_t lane = threadIdx.x & 63u;
    const uint64_t w = a.k_b + (uint64_t(h) * 8u + tile) * 3u * kQ8sRec;
    const uint64_t qh_in = a.q + uint64_t(h) * 256u * 4u;
    const float v = FLAT ? q8s::rows64_flat<3u>(w, qh_in) : q8s::rows64(w, qh_in, 3u);
    auto out = simd::gp<float>(a.qh) + uint64_t(h) * 576u;
    out[tile * 64u + lane] = v;
    if (tile == 0u && lane < 32u) {
        auto qp = simd::gp<const float>(qh_in) + 192u;
        auto cs = simd::gp<const float>(a.rope) + 2u * lane;
        const float x = qp[2u * lane], y = qp[2u * lane + 1u];
        out[512u + 2u * lane] = x * cs[0] - y * cs[1];
        out[512u + 2u * lane + 1u] = y * cs[0] + x * cs[1];
    }
}

// ---------------------------------------------------------------- 4. Drop-in ValuesKA: v_b (256x512) * sigmoid(gate)
// Grid = nh * 4, block = 256 (4 waves x 2 records = 8 records = 512 cols).
__device__ __forceinline__ void q8s_val_impl(const ValuesKA& a) {
    const uint32_t g = q8s::uniform(blockIdx.x);
    const uint32_t h = g >> 2, tile = g & 3u;
    if (h >= a.nh) return;
    const uint32_t lane = threadIdx.x & 63u;
    const uint32_t wave = q8s::uniform(threadIdx.x >> 6);
    const uint64_t w = a.v_b + ((uint64_t(h) * 4u + tile) * 8u + wave * 2u) * kQ8sRec;
    const uint64_t x = a.lat + (uint64_t(h) * 512u + wave * 128u) * 4u;
    const float v = q8s::rows64_flat<2u>(w, x);

    __shared__ float part[256];
    part[wave * 64u + lane] = v;
    __syncthreads();
    if (wave != 0u) return;
    const float s = part[lane] + part[64u + lane] + part[128u + lane] + part[192u + lane];
    const uint32_t at = h * 256u + tile * 64u + lane;
    const float gate = simd::gp<const float>(a.gate)[at];
    simd::gp<float>(a.o)[at] = s * (1.0f / (1.0f + simd::expf1(-gate)));
}

// Wait-free 2-way K-split ValuesKA: grid = nh * 8 (88 groups on sparse -> fills all 60 CUs!), block = 128 (2 waves).
__device__ __forceinline__ void q8s_val_s2_impl(const Q8sValSplitKA& a) {
    const uint32_t g = q8s::uniform(blockIdx.x);
    const uint32_t t = g >> 1, part_of = g & 1u;
    const uint32_t h = t >> 2, tile = t & 3u;
    if (h >= a.v.nh) return;
    const uint32_t lane = threadIdx.x & 63u;
    const uint32_t wave = q8s::uniform(threadIdx.x >> 6);
    const uint32_t j0 = part_of * 2u + wave;
    const uint64_t w = a.v.v_b + (uint64_t(t) * 8u + j0 * 2u) * kQ8sRec;
    const uint64_t x = a.v.lat + (uint64_t(h) * 512u + j0 * 128u) * 4u;
    float v = q8s::rows64_flat<2u>(w, x);

    __shared__ float part[128];
    part[wave * 64u + lane] = v;
    __syncthreads();
    if (wave != 0u) return;
    v = part[lane] + part[64u + lane];
    const uint64_t tmp = a.tmp + uint64_t(t) * kQ8sTmp;
    *simd::gp<float>(tmp + q8s_tmp_part(part_of, lane)) = v;
    uint32_t others = 0u;
    __atomic_thread_fence(__ATOMIC_RELEASE);
    const auto done = simd::gp<uint32_t>(tmp);
    if (lane == 0u) others = __atomic_fetch_add(done, 1u, __ATOMIC_RELAXED);
    others = q8s::first_lane(others);
    if (others != 1u) return;
    __atomic_thread_fence(__ATOMIC_ACQUIRE);
    if (lane == 0u) *done = 0u;
    const float s = *simd::gp<const float>(tmp + q8s_tmp_part(0u, lane))
                  + *simd::gp<const float>(tmp + q8s_tmp_part(1u, lane));
    const uint32_t at = h * 256u + tile * 64u + lane;
    const float gate = simd::gp<const float>(a.v.gate)[at];
    simd::gp<float>(a.v.o)[at] = s * (1.0f / (1.0f + simd::expf1(-gate)));
}

// ---------------------------------------------------------------- 5. Zero-extra-VRAM GPU repackers (native -> q8s)
// Grid = (rows/64) * (cols/64), block = 256 (4 chunks p=0..3 x 64 rows r=0..63).
__device__ __forceinline__ void q8_to_q8s_impl(const Q8RepackKA& a) {
    const uint32_t recs = a.cols >> 6;
    const uint32_t tiles = a.rows >> 6;
    const uint32_t g = q8s::uniform(blockIdx.x);
    if (recs == 0u || g >= tiles * recs) return;
    const uint32_t tile = g / recs, rec = g % recs;
    const uint32_t t = threadIdx.x, p = t >> 6, r = t & 63u;
    const uint64_t stride = uint64_t(a.cols) + uint64_t(a.cols >> 4);
    const auto srow = simd::gp<const uint8_t>(a.src) + uint64_t(tile * 64u + r) * stride;
    const auto drec = simd::gp<uint8_t>(a.dst) + uint64_t(g) * kQ8sRec;

    uint32_t q[4];
    __builtin_memcpy(q, srow + rec * 64u + p * 16u, 16);
    __builtin_memcpy(drec + 256u + p * 1024u + r * 16u, q, 16);
    if (p == 0u) {
        uint32_t sc;
        __builtin_memcpy(&sc, srow + a.cols + rec * 4u, 4);
        __builtin_memcpy(drec + r * 4u, &sc, 4);
    }
}

// Interleaves gate (out_rows x cols) and up (out_rows x cols) -> q8s kQ8sSwiGlu (2*out_rows x cols).
// Grid = (out_rows/32) * (cols/64), block = 256.
__device__ __forceinline__ void q8_to_q8s_swiglu_impl(const Q8RepackSwiGluKA& a) {
    const uint32_t recs = a.cols >> 6;
    const uint32_t tiles = a.out_rows >> 5;
    const uint32_t g = q8s::uniform(blockIdx.x);
    if (recs == 0u || g >= tiles * recs) return;
    const uint32_t tile = g / recs, rec = g % recs;
    const uint32_t t = threadIdx.x, p = t >> 6, r = t & 63u;
    const uint64_t stride = uint64_t(a.cols) + uint64_t(a.cols >> 4);
    const uint32_t src_row = tile * 32u + (r >> 1);
    const uint64_t base = (r & 1u) ? a.src_up : a.src_gate;
    const auto srow = simd::gp<const uint8_t>(base) + uint64_t(src_row) * stride;
    const auto drec = simd::gp<uint8_t>(a.dst) + uint64_t(g) * kQ8sRec;

    uint32_t q[4];
    __builtin_memcpy(q, srow + rec * 64u + p * 16u, 16);
    __builtin_memcpy(drec + 256u + p * 1024u + r * 16u, q, 16);
    if (p == 0u) {
        uint32_t sc;
        __builtin_memcpy(&sc, srow + a.cols + rec * 4u, 4);
        __builtin_memcpy(drec + r * 4u, &sc, 4);
    }
}

}  // namespace

#ifndef VJ_HY_NO_ENTRY
#define HY_Q8S_K(name, threads, vgpr, sig, ...) \
extern "C" __global__ __launch_bounds__(threads, 1) __attribute__((amdgpu_num_vgpr(vgpr))) \
void name sig { __VA_ARGS__; }

HY_Q8S_K(vj_hy41_q8s_in4,           256, 48, (Q8sInKA a),          q8s_in_impl<4u>(a))
HY_Q8S_K(vj_hy41_q8s_in8,           512, 48, (Q8sInKA a),          q8s_in_impl<8u>(a))
HY_Q8S_K(vj_hy41_q8s_kb_flat,        64, 64, (AbsorbKA a),         q8s_kb_impl<true>(a))
HY_Q8S_K(vj_hy41_q8s_kb_loop,        64, 48, (AbsorbKA a),         q8s_kb_impl<false>(a))
HY_Q8S_K(vj_hy41_q8s_val,           256, 48, (ValuesKA a),         q8s_val_impl(a))
HY_Q8S_K(vj_hy41_q8s_val_s2,        128, 48, (Q8sValSplitKA a),    q8s_val_s2_impl(a))
HY_Q8S_K(vj_hy41_q8s_one_l4,        256, 48, (Q8sOneKA a),         q8s_one_impl<4u,  0u, 1u>(a))
HY_Q8S_K(vj_hy41_q8s_one_l8,        512, 48, (Q8sOneKA a),         q8s_one_impl<8u,  0u, 1u>(a))
HY_Q8S_K(vj_hy41_q8s_one_l16,      1024, 48, (Q8sOneKA a),         q8s_one_impl<16u, 0u, 1u>(a))
HY_Q8S_K(vj_hy41_q8s_one_l8_s2,     512, 48, (Q8sOneKA a),         q8s_one_impl<8u,  0u, 2u>(a))
HY_Q8S_K(vj_hy41_q8s_one_l4_s3,     256, 48, (Q8sOneKA a),         q8s_one_impl<4u,  0u, 3u>(a))
HY_Q8S_K(vj_hy41_q8s_one_l4_s5,     256, 48, (Q8sOneKA a),         q8s_one_impl<4u,  0u, 5u>(a))
HY_Q8S_K(vj_hy41_q8s_one_f8x2,      512, 48, (Q8sOneKA a),         q8s_one_impl<8u,  2u, 1u>(a))
HY_Q8S_K(vj_hy41_q8s_one_f4x2_s2,   256, 48, (Q8sOneKA a),         q8s_one_impl<4u,  2u, 2u>(a))
HY_Q8S_K(vj_hy41_q8s_one_f2x2_s4,   128, 48, (Q8sOneKA a),         q8s_one_impl<2u,  2u, 4u>(a))
HY_Q8S_K(vj_hy41_q8s_one_f4x2_s3,   256, 48, (Q8sOneKA a),         q8s_one_impl<4u,  2u, 3u>(a))
HY_Q8S_K(vj_hy41_q8s_one_f8x3,      512, 64, (Q8sOneKA a),         q8s_one_impl<8u,  3u, 1u>(a))
HY_Q8S_K(vj_hy41_q8_to_q8s,         256, 40, (Q8RepackKA a),       q8_to_q8s_impl(a))
HY_Q8S_K(vj_hy41_q8_to_q8s_swiglu,  256, 40, (Q8RepackSwiGluKA a), q8_to_q8s_swiglu_impl(a))
#undef HY_Q8S_K
#endif

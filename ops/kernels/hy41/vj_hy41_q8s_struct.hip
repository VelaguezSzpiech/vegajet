// SPDX-License-Identifier: AGPL-3.0-only
// Cycle 5 structural wait-free attention fusion kernels (gfx906, -ffp-contract=off):
//   1. vj_hy41_q8s_qnorm_qb_kb   : 1 launch replacing query_norm + q_b + k_b (-84 launches/step)
//   2. vj_hy41_q8s_val_out_s{2,3,4,6} : 1 launch replacing values + out (-42 launches/step)
// Zero spin-waits (wait-free last-man-standing atomic counters, self-resetting to 0),
// zero extra weight VRAM (standard q8s weights), explicit L2-coherent glc stores/loads.
#include "ops/kernels/hy41/vj_hy41_q8s_loop.hiph"
#include "ops/kernels/hy41/vj_hy41_q8s_struct_abi.hpp"

namespace {
using namespace vegajet::hy41;
using namespace vegajet::hy41::simd;

#ifdef HY41_EMU
static inline float rsqrt_exact(float x) { return 1.0f / sqrtf(x); }
inline uint32_t s_uni(uint32_t v) { return v; }
inline void store_f32_glc(uint64_t addr, float v) { *reinterpret_cast<float*>(addr) = v; }
inline float load_f32_glc(uint64_t addr) { return *reinterpret_cast<const float*>(addr); }
#else
__device__ __forceinline__ float rsqrt_exact(float x) { return rsqrtf(x); }
__device__ __forceinline__ uint32_t s_uni(uint32_t v) { return __builtin_amdgcn_readfirstlane(v); }
__device__ __forceinline__ void store_f32_glc(uint64_t addr, float v) {
    __atomic_store_n(gp<uint32_t>(addr), __builtin_bit_cast(uint32_t, v), __ATOMIC_RELAXED);
}
__device__ __forceinline__ float load_f32_glc(uint64_t addr) {
    return __builtin_bit_cast(float, __atomic_load_n(gp<const uint32_t>(addr), __ATOMIC_RELAXED));
}
#endif

__device__ __forceinline__ float wsum64(float v) {
    v += __shfl_xor(v, 1, 64); v += __shfl_xor(v, 2, 64); v += __shfl_xor(v, 4, 64);
    v += __shfl_xor(v, 8, 64); v += __shfl_xor(v, 16, 64); v += __shfl_xor(v, 32, 64);
    return v;
}
__device__ __forceinline__ uint16_t f2h_exact(float v) {
#ifndef HY41_EMU
    asm("" : "+v"(v));
#endif
    const _Float16 h = _Float16(v);
    uint16_t b;
    __builtin_memcpy(&b, &h, 2);
    return b;
}
__device__ __forceinline__ uint64_t cell_at(uint32_t pos, uint32_t d, uint32_t sparse) {
    return sparse ? sparse_at(pos, d) : uint64_t(pos % kWindowRing) * kKvRow + d;
}

// 4-at-a-time LDS scalar broadcast dot (keeps <= 46 VGPR, 0 spills, 0 v_fma_mix).
__device__ __forceinline__ float lds_s(const float* xp, uint32_t i) {
#ifdef HY41_EMU
    return xp[i];
#else
    return __builtin_bit_cast(float, __builtin_amdgcn_readfirstlane(__builtin_bit_cast(int, xp[i])));
#endif
}
__device__ __forceinline__ float dot4_lds(uint32_t qw, const float* xp, float d) {
    const float a = lds_s(xp, 0), b = lds_s(xp, 1), c = lds_s(xp, 2), e = lds_s(xp, 3);
    __builtin_amdgcn_sched_barrier(0);
    return q8s::dot4s(qw, a, b, c, e, d);
}
__device__ __forceinline__ float dot16_lds(const uint4& q, const float* xp, float d) {
    d = dot4_lds(q.x, xp,      d);
    d = dot4_lds(q.y, xp + 4,  d);
    d = dot4_lds(q.z, xp + 8,  d);
    return dot4_lds(q.w, xp + 12, d);
}
template <class F>
__device__ __forceinline__ float record_lds(const q8s::Rec& r, const float* xp, float v, F next) {
    const uint4 q0 = r.q[0], q1 = r.q[1], q2 = r.q[2], q3 = r.q[3];
    const uint32_t s = r.s;
    float d = dot16_lds(q0, xp, 0.f);
    __builtin_amdgcn_sched_barrier(0);
    d = dot16_lds(q1, xp + 16, d);
    v = q8s::scaled(d, s, 0u, v);
    next();
    __builtin_amdgcn_sched_barrier(0);
    d = dot16_lds(q2, xp + 32, 0.f);
    __builtin_amdgcn_sched_barrier(0);
    d = dot16_lds(q3, xp + 48, d);
    return q8s::scaled(d, s, 1u, v);
}
__device__ __forceinline__ float rows64_lds(uint64_t w, const float* x_lds, uint32_t n) {
    if (!n) return 0.f;
    q8s::Rec r0 = q8s::load_rec(w), r1{};
    float v = 0.f;
    uint32_t i = 0u;
#pragma nounroll
    for (; i + 1u < n; i += 2u) {
        const float* x0 = x_lds + i * 64u;
        const float* x1 = x0 + 64u;
        v = record_lds(r0, x0, v, [&] { r1 = q8s::load_rec(w + uint64_t(i + 1u) * kQ8sRec); });
        v = record_lds(r1, x1, v, [&] {
            if (i + 2u < n) r0 = q8s::load_rec(w + uint64_t(i + 2u) * kQ8sRec);
        });
    }
    if (i < n) v = record_lds(r0, x_lds + i * 64u, v, [] {});
    return v;
}

// ================================================================
// 1. Wait-free fused query_norm + q_b + k_b (1 launch, gx = nh * 4, block = 512)
// ================================================================
__device__ __forceinline__ void q8s_qnorm_qb_kb_impl(const Q8sQnormQbKbKA& a) {
    __shared__ float lds[1024];  // Phase 1: qr[1024]; Phase 2: part[512]; Phase 3: q_head[192]
    __shared__ float qpart[16];
    __shared__ uint32_t s_others;

    const uint32_t g = s_uni(blockIdx.x);
    if (g >= a.nh * 4u) return;

    // Order WGs so all tile in {0,1,2} run first (g < nh*3) and tile==3 (RoPE) runs last (g >= nh*3).
    const bool is_rope_tile = g >= a.nh * 3u;
    const uint32_t h = is_rope_tile ? (g - a.nh * 3u) : (g / 3u);
    const uint32_t tile = is_rope_tile ? 3u : (g % 3u);

    const uint32_t t = threadIdx.x, lane = t & 63u, wave = s_uni(t >> 6);

    // Phase 1: bit-exact query_norm into lds[0..1023] (+ g==0 writes qr and FP16 cache[pos])
    {
        const auto qa_p = gp<const float>(a.qn.qa);
        const auto qn_p = gp<const float>(a.qn.qa_norm);
#pragma unroll
        for (uint32_t j = 0u; j < 2u; ++j) {
            const uint32_t w = j * 8u + wave;
            const uint32_t idx = w * 64u + lane;
            const float qv = qa_p[idx];
            const float s0 = wsum64(qv * qv);
            if (lane == 0u) qpart[w] = s0;
            lds[idx] = qv;
        }
        __syncthreads();
        if (t == 0u) {
            float tot0 = 0.0f;
#pragma unroll
            for (uint32_t w = 0u; w < 16u; ++w) tot0 += qpart[w];
            qpart[0] = rsqrt_exact(tot0 / float(kQRank) + kRmsEps);
        }
        __syncthreads();
        const float inv_q = qpart[0];
        const bool is_g0 = (g == 0u);
        const auto qr_out = gp<float>(a.qn.qr);
#pragma unroll
        for (uint32_t j = 0u; j < 2u; ++j) {
            const uint32_t idx = (j * 8u + wave) * 64u + lane;
            const float v = lds[idx] * inv_q * qn_p[idx];
            lds[idx] = v;
            if (is_g0) qr_out[idx] = v;
        }
        if (is_g0 && a.qn.cache) {   // striped: only the pool owner appends, but every card needs qr
            __syncthreads();
            const auto kv_p = gp<const float>(a.qn.kv);
            const auto kn_p = gp<const float>(a.qn.kv_norm);
            const auto cache = gp<uint16_t>(a.qn.cache);
            const float lv = kv_p[wave * 64u + lane];
            const float s1 = wsum64(lv * lv);
            if (lane == 0u) qpart[wave] = s1;
            __syncthreads();
            if (t == 0u) {
                float tot1 = 0.0f;
#pragma unroll
                for (uint32_t w = 0u; w < 8u; ++w) tot1 += qpart[w];
                qpart[0] = rsqrt_exact(tot1 / float(kKvRank) + kRmsEps);
            }
            __syncthreads();
            const float inv_k = qpart[0];
            cache[cell_at(a.qn.pos, wave * 64u + lane, a.qn.sparse)] = f2h_exact(lv * inv_k * kn_p[wave * 64u + lane]);
            if (t < kRot / 2u) {
                const auto cs = gp<const float>(a.qn.rope) + 2u * t;
                const float x = kv_p[kKvRank + 2u * t], y = kv_p[kKvRank + 2u * t + 1u];
                cache[cell_at(a.qn.pos, kKvRank + 2u * t, a.qn.sparse)] = f2h_exact(x * cs[0] - y * cs[1]);
                cache[cell_at(a.qn.pos, kKvRank + 2u * t + 1u, a.qn.sparse)] = f2h_exact(y * cs[0] + x * cs[1]);
            }
        }
        __syncthreads();
    }

    // Phase 2: q_b tile (h*4 + tile), 8 waves x 2 records = 16 records = 1024 cols
    const uint64_t wq = a.w_qb + (uint64_t(h * 4u + tile) * 16u + wave * 2u) * kQ8sRec;
    const float qpart_v = rows64_lds(wq, lds + wave * 128u, 2u);
    __syncthreads();
    lds[wave * 64u + lane] = qpart_v;
    __syncthreads();

    if (is_rope_tile) {
        if (wave != 0u) return;
        float s = lds[lane];
#pragma unroll
        for (uint32_t j = 1u; j < 8u; ++j) s += lds[j * 64u + lane];
        const uint64_t q_dst = a.q + (uint64_t(h) * 256u + 192u + lane) * 4u;
        *gp<float>(q_dst) = s;
        // Apply RoPE directly from wave 0 registers via lane shuffle (lane^1) -> qh[h][512..575]!
        const float partner = __shfl_xor(s, 1, 64);
        const bool is_odd = (lane & 1u) != 0u;
        const float x = is_odd ? partner : s;
        const float y = is_odd ? s : partner;
        const auto cs = gp<const float>(a.qn.rope) + (lane & ~1u);
        const float rot = is_odd ? (y * cs[0] + x * cs[1]) : (x * cs[0] - y * cs[1]);
        gp<float>(a.qh)[uint64_t(h) * 576u + 512u + lane] = rot;
        return;
    }

    // tile in {0, 1, 2}: wave 0 writes q[h][tile*64 + lane] with glc (L2-coherent) and increments done[h].
    if (wave == 0u) {
        float s = lds[lane];
#pragma unroll
        for (uint32_t j = 1u; j < 8u; ++j) s += lds[j * 64u + lane];
        const uint64_t q_dst = a.q + (uint64_t(h) * 256u + tile * 64u + lane) * 4u;
        store_f32_glc(q_dst, s);
        __atomic_thread_fence(__ATOMIC_RELEASE);
        if (lane == 0u) {
            const auto done_p = gp<uint32_t>(a.done) + h;
            s_others = __atomic_fetch_add(done_p, 1u, __ATOMIC_RELAXED);
        }
    }
    __syncthreads();
    if (s_others != 2u) return;  // Wait-free: non-last WGs exit immediately!

    // Phase 3 (Last-man-standing WG of head h): acquire, reset done[h]=0, glc-load q[h][0..191] -> lds[0..191],
    // and compute ALL 8 tiles of k_b[h] (512 x 192) across all 8 waves simultaneously!
    __atomic_thread_fence(__ATOMIC_ACQUIRE);
    if (t == 0u) gp<uint32_t>(a.done)[h] = 0u;
    if (t < 192u) lds[t] = load_f32_glc(a.q + (uint64_t(h) * 256u + t) * 4u);
    __syncthreads();

    const uint64_t wk = a.w_kb + (uint64_t(h) * 8u + wave) * 3u * kQ8sRec;
    const float kv = rows64_lds(wk, lds, 3u);
    gp<float>(a.qh)[uint64_t(h) * 576u + wave * 64u + lane] = kv;
}

// ================================================================
// 2. Wait-free head-decomposed values + out (1 launch, gx = nh * S, block = 256)
// ================================================================
template <uint32_t S>
__device__ __forceinline__ void q8s_val_out_impl(const Q8sValOutKA& a) {
    static_assert(48u % S == 0u && (48u / S) % 4u == 0u);
    constexpr uint32_t TILES_PER_SLICE = 48u / S;
    constexpr uint32_t TILES_PER_WAVE = TILES_PER_SLICE / 4u;
    constexpr uint32_t ROWS_PER_THREAD = (TILES_PER_SLICE * 64u) / 256u;

    __shared__ float lds_o[256];
    __shared__ uint32_t s_others;

    const uint32_t g = s_uni(blockIdx.x);
    if (g >= a.nh * S) return;
    // Adjacent WGs share head h so v_b[h] (139 KB) hits L2 concurrently across all S slices!
    const uint32_t h = g / S;
    const uint32_t sl = g % S;
    const uint32_t t = threadIdx.x, lane = t & 63u, wave = s_uni(t >> 6);

    // Phase 1: 4 waves compute 4 tiles of v_b[h] (256 x 512) * sigmoid(gate[h]) -> lds_o[0..255]
    {
        const uint64_t wv = a.v_b + (uint64_t(h) * 4u + wave) * 8u * kQ8sRec;
        const uint64_t xl = a.lat + uint64_t(h) * 512u * 4u;
        const float sv = q8s::rows64(wv, xl, 8u);
        const uint32_t at = h * 256u + wave * 64u + lane;
        const float gt = gp<const float>(a.gate)[at];
        lds_o[wave * 64u + lane] = sv * (1.0f / (1.0f + simd::expf1(-gt)));
    }
    __syncthreads();

    // Phase 2: 4 waves compute TILES_PER_SLICE output tiles of out_w[:, h*256..h*256+255] @ lds_o[0..255]
    const uint32_t out_recs = a.nh * 4u;
    const uint32_t t_base = sl * TILES_PER_SLICE + wave * TILES_PER_WAVE;
#pragma nounroll
    for (uint32_t k = 0u; k < TILES_PER_WAVE; ++k) {
        const uint32_t tile = t_base + k;
        const uint64_t wo = a.w_out + (uint64_t(tile) * out_recs + uint64_t(h) * 4u) * kQ8sRec;
        const float acc = rows64_lds(wo, lds_o, 4u);
        const uint64_t dst = a.tmp + (uint64_t(h) * kDim + uint64_t(tile) * 64u + lane) * 4u;
        store_f32_glc(dst, acc);
    }

    __syncthreads();
    __atomic_thread_fence(__ATOMIC_RELEASE);
    if (t == 0u) {
        const auto done_p = gp<uint32_t>(a.done) + sl;
        s_others = __atomic_fetch_add(done_p, 1u, __ATOMIC_RELAXED);
    }
    __syncthreads();
    if (s_others != a.nh - 1u) return;  // Wait-free: non-last heads exit immediately!

    // Phase 3 (Last-man-standing head for slice sl): deterministic fixed-order sum h = 0 .. nh-1
    __atomic_thread_fence(__ATOMIC_ACQUIRE);
    if (t == 0u) gp<uint32_t>(a.done)[sl] = 0u;

    const uint32_t row_base = sl * TILES_PER_SLICE * 64u;
#pragma unroll
    for (uint32_t r = 0u; r < ROWS_PER_THREAD; ++r) {
        const uint32_t row = row_base + r * 256u + t;
        float sum = 0.0f;
#pragma nounroll
        for (uint32_t hh = 0u; hh < a.nh; ++hh)
            sum += load_f32_glc(a.tmp + (uint64_t(hh) * kDim + row) * 4u);
        gp<float>(a.partial)[row] = sum;
    }
}

}  // namespace

#define HY_Q8S_S(name, threads, vgpr, sig, ...) \
extern "C" __global__ __launch_bounds__(threads, 1) __attribute__((amdgpu_num_vgpr(vgpr))) \
void name sig { __VA_ARGS__; }

HY_Q8S_S(vj_hy41_q8s_qnorm_qb_kb, 512, 48, (Q8sQnormQbKbKA a), q8s_qnorm_qb_kb_impl(a))
HY_Q8S_S(vj_hy41_q8s_val_out_s2,  256, 48, (Q8sValOutKA a),    q8s_val_out_impl<2u>(a))
HY_Q8S_S(vj_hy41_q8s_val_out_s3,  256, 48, (Q8sValOutKA a),    q8s_val_out_impl<3u>(a))
HY_Q8S_S(vj_hy41_q8s_val_out_s4,  256, 48, (Q8sValOutKA a),    q8s_val_out_impl<4u>(a))
HY_Q8S_S(vj_hy41_q8s_val_out_s6,  256, 48, (Q8sValOutKA a),    q8s_val_out_impl<6u>(a))
#undef HY_Q8S_S

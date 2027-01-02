// SPDX-License-Identifier: AGPL-3.0-only
// Compact 1-read-per-weight k-row attention Q/K/norm kernel (replaces vj_hy41_rm_qk):
//   - Grid: (rmq_groups(rm_k, K), 1, 1), block = 512 (8 waves), <= 40 VGPR, 0 spill, <= 9216 B LDS (3.0 groups/CU = 180 slots!).
//   - Reads q_b and k_b ONCE for all K rows; when K == 4 and 3*nh > 60 (L30: 66 pairs), splits the 6 overflow pairs into
//     12 K=2 groups so zero CUs run 2 heavy K=4 groups (max CU work drops 8 -> 6 row-work!).
//   - LDS reduction done once per row (waves 0..K-1), broadcast via float2 ds_read_b64 + dot1k (0 v_readlane_b32!).
//   - Every row produces the EXACT bits of one-row vj_hy41_lin_qk.
// Compile with -ffp-contract=off -mllvm -disable-machine-licm.
#define VJ_HY_NO_ENTRY
#include "ops/kernels/hy41/vj_hy41_simd.hiph"
#include "ops/kernels/hy41/vj_hy41_q8s_loop.hiph"
#include "core/hy41_rm.hpp"
#include "ops/kernels/hy41/vj_hy41_lin.hip"
#include "ops/kernels/hy41/vj_hy41_rows_q8s.hiph"

namespace {
using namespace vegajet::hy41;
using simd::gp;

#ifdef HY41_EMU
#define RMQ_ARGS(T, a) const T& rm_k = a
#else
#define RMQ_ARGS(T, a) const auto& rm_k = *reinterpret_cast<const T*>(__builtin_amdgcn_kernarg_segment_ptr())
#endif

template <uint32_t K, uint32_t C>
__device__ __forceinline__ Buf<K, C> ask_ptrs(const q8s::C<float> (&xp)[K], uint32_t off) {
    Buf<K, C> b;
    UN for (uint32_t r = 0; r < K; ++r) b.r[r] = ask1<C>(xp[r] + off);
    return b;
}

template <uint32_t K, uint32_t C, class F>
__device__ __forceinline__ void rmq_record(const q8s::Rec& rec, Two<K, C>& x, const q8s::C<float> (&xp)[K], uint32_t xoff, bool more, float (&v)[K], F next) {
    constexpr uint32_t N = 64u / C;
    const uint4 q[4] = {rec.q[0], rec.q[1], rec.q[2], rec.q[3]};
    const uint32_t s = rec.s;
    float d[K];
    UN for (uint32_t c = 0; c < N; ++c) {
        const uint32_t col = c * C, p = col / 16u;
        auto& cur = x.b[c & 1u];
        settle(cur.r);
        const Buf<K, C> use = cur;
        x.b[(c & 1u) ^ 1u] = ask_ptrs<K, C>(xp, c + 1u < N || more ? xoff + col + C : xoff);
        __builtin_amdgcn_sched_barrier(0);
        if (col % 32u == 0u) UN for (uint32_t r = 0; r < K; ++r) d[r] = 0.f;
        UN for (uint32_t i = 0; i < C; i += 4u) {
            const uint32_t w[4] = {q[p].x, q[p].y, q[p].z, q[p].w};
            float a[K][4];
            UN for (uint32_t r = 0; r < K; ++r) UN for (uint32_t j = 0; j < 4u; ++j) a[r][j] = use.r[r][i + j];
            dot4k<true, K>(w[(col + i) % 16u / 4u], a, d);
        }
        const uint32_t end = col + C;
        if (end % 32u == 0u) {
            const uint32_t half = end / 32u - 1u;
            UN for (uint32_t r = 0; r < K; ++r) v[r] = q8s::scaled(d[r], s, half, v[r]);
        }
        __builtin_amdgcn_sched_barrier(0);
        if (end % 16u == 0u) next(end / 16u - 1u);
        if (end == 64u) next(4u);
        __builtin_amdgcn_sched_barrier(0);
    }
}

#ifdef HY41_EMU
template <uint32_t K, uint32_t B> inline void dot1k(uint32_t w, const float (&a)[K], float (&d)[K]) {
    const float fw = float(int8_t(w >> (8u * B)));
    for (uint32_t r = 0; r < K; ++r) d[r] = fmaf(fw, a[r], d[r]);
}
#else
#define DOT1_ASM(b) \
    if constexpr (K == 2u) asm("v_cvt_f32_i32_sdwa %[t], sext(%[w]) src0_sel:BYTE_" #b "\n\tv_fmac_f32_e32 %[d0], %[a0], %[t]\n\tv_fmac_f32_e32 %[d1], %[a1], %[t]\n\t" \
        : [d0] "+&v"(d[0]), [d1] "+&v"(d[1]), [t] "=&v"(t) : [w] "v"(w), [a0] "v"(a[0]), [a1] "v"(a[1])); \
    if constexpr (K == 3u) asm("v_cvt_f32_i32_sdwa %[t], sext(%[w]) src0_sel:BYTE_" #b "\n\tv_fmac_f32_e32 %[d0], %[a0], %[t]\n\tv_fmac_f32_e32 %[d1], %[a1], %[t]\n\tv_fmac_f32_e32 %[d2], %[a2], %[t]\n\t" \
        : [d0] "+&v"(d[0]), [d1] "+&v"(d[1]), [d2] "+&v"(d[2]), [t] "=&v"(t) : [w] "v"(w), [a0] "v"(a[0]), [a1] "v"(a[1]), [a2] "v"(a[2])); \
    if constexpr (K == 4u) asm("v_cvt_f32_i32_sdwa %[t], sext(%[w]) src0_sel:BYTE_" #b "\n\tv_fmac_f32_e32 %[d0], %[a0], %[t]\n\tv_fmac_f32_e32 %[d1], %[a1], %[t]\n\tv_fmac_f32_e32 %[d2], %[a2], %[t]\n\tv_fmac_f32_e32 %[d3], %[a3], %[t]\n\t" \
        : [d0] "+&v"(d[0]), [d1] "+&v"(d[1]), [d2] "+&v"(d[2]), [d3] "+&v"(d[3]), [t] "=&v"(t) : [w] "v"(w), [a0] "v"(a[0]), [a1] "v"(a[1]), [a2] "v"(a[2]), [a3] "v"(a[3]));
template <uint32_t K, uint32_t B> __device__ __forceinline__ void dot1k(uint32_t w, const float (&a)[K], float (&d)[K]) {
    float t;
    if constexpr (B == 0u) { DOT1_ASM(0) }
    else if constexpr (B == 1u) { DOT1_ASM(1) }
    else if constexpr (B == 2u) { DOT1_ASM(2) }
    else { DOT1_ASM(3) }
}
#endif

template <uint32_t K, bool MAY_T3 = true>
__device__ __forceinline__ void rmq_product(const RmQkKA& rm_k, uint32_t h, uint32_t t, float* part) {
    constexpr uint32_t C = K <= 2u ? 16u : 8u;
    const LinQkKA& a = rm_k.a;
    const uint32_t lane = threadIdx.x & 63u, wave = q8s::uniform(threadIdx.x >> 6);
    const uint64_t w0 = a.q_b + ((uint64_t(h) * 4u + t) * 16u + wave * 2u) * kQ8sRec;
    const uint64_t kw = a.k_b + ((uint64_t(h) * 8u + wave) * 3u + ((!MAY_T3 || t < 3u) ? t : 0u)) * kQ8sRec;
    q8s::C<float> xp[K];
    UN for (uint32_t r = 0; r < K; ++r) xp[r] = q8s::cp(a.qd + uint64_t(rm_k.qd) * r * 64u + uint64_t(wave) * 512u);

    Two<K, C> xs;
    xs.b[0] = ask_ptrs<K, C>(xp, 0u);
    __builtin_amdgcn_sched_barrier(0);
    q8s::Rec r0 = q8s::load_rec(w0);
    __builtin_amdgcn_sched_barrier(0);

    float v[K];
    UN for (uint32_t r = 0; r < K; ++r) v[r] = 0.f;
    rmq_record<K, C>(r0, xs, xp, 0u, true, v, [&](uint32_t p) { q8s::refill(r0, w0 + kQ8sRec, p); });
    rmq_record<K, C>(r0, xs, xp, 64u, false, v, [&](uint32_t p) { if (!MAY_T3 || t < 3u) q8s::refill(r0, kw, p); });

    UN for (uint32_t r = 0; r < K; ++r) part[(r * 8u + wave) * 64u + lane] = v[r];
    __syncthreads();

    float* const q_lds = part + K * 512u;
    if (wave < K) {
        const uint32_t at = wave * 512u + lane;
        float q = part[at];
        UN for (uint32_t j = 1u; j < 8u; ++j) q += part[at + j * 64u];
        q *= lin_scale(a.qd + uint64_t(rm_k.qd) * wave * 64u);
        if (MAY_T3 && t == 3u) {
            const auto cs = gp<const float>(a.rope + uint64_t(rm_k.rope) * wave * 64u) + (lane & ~1u);
            const float o = flip<1>(q);
            gp<float>(a.part + uint64_t(rm_k.part) * wave * 64u)[uint64_t(h) * kLinRow + 3u * kKvRank + lane] =
                lane & 1u ? q * cs[0] + o * cs[1] : q * cs[0] - o * cs[1];
        } else {
            q_lds[wave * 64u + lane] = q;
        }
    }
    if (MAY_T3 && t == 3u) return;
    __syncthreads();

    // k_b * q: broadcast float2 chunks from q_lds via ds_read_b64 (half LDS ops, 0 v_readlane_b32!).
    const float2* const q2 = reinterpret_cast<const float2*>(q_lds);
    UN for (uint32_t r = 0; r < K; ++r) v[r] = 0.f;
    UN for (uint32_t half = 0; half < 2u; ++half) {
        float d[K];
        UN for (uint32_t r = 0; r < K; ++r) d[r] = 0.f;
        UN for (uint32_t p = half * 2u; p < half * 2u + 2u; ++p) {
            const uint32_t b[4] = {r0.q[p].x, r0.q[p].y, r0.q[p].z, r0.q[p].w};
            UN for (uint32_t i = 0; i < 4u; ++i) {
                const uint32_t idx2 = p * 8u + i * 2u;
                float a0[K], a1[K];
                UN for (uint32_t r = 0; r < K; ++r) { const float2 v2 = q2[r * 32u + idx2]; a0[r] = v2.x; a1[r] = v2.y; }
                __builtin_amdgcn_sched_barrier(0);
                dot1k<K, 0u>(b[i], a0, d);
                dot1k<K, 1u>(b[i], a1, d);
                __builtin_amdgcn_sched_barrier(0);
                UN for (uint32_t r = 0; r < K; ++r) { const float2 v2 = q2[r * 32u + idx2 + 1u]; a0[r] = v2.x; a1[r] = v2.y; }
                __builtin_amdgcn_sched_barrier(0);
                dot1k<K, 2u>(b[i], a0, d);
                dot1k<K, 3u>(b[i], a1, d);
                __builtin_amdgcn_sched_barrier(0);
            }
        }
        UN for (uint32_t r = 0; r < K; ++r) v[r] = q8s::scaled(d[r], r0.s, half, v[r]);
    }
    UN for (uint32_t r = 0; r < K; ++r)
        gp<float>(a.part + uint64_t(rm_k.part) * r * 64u)[uint64_t(h) * kLinRow + t * kKvRank + wave * 64u + lane] = v[r];
}
}  // namespace

#define RMQ_K(K) \
    extern "C" __global__ __launch_bounds__(512, 3) __attribute__((amdgpu_num_vgpr(40))) void vj_hy41_rmq_k##K(RmQkKA args) { \
        RMQ_ARGS(RmQkKA, args); \
        __shared__ float part[K * 576u]; \
        const uint32_t g = q8s::uniform(blockIdx.x), nh = rm_k.a.nh, heavy = 3u * nh; \
        const uint32_t split = (K == 4u && heavy > 60u) ? (heavy - 60u) : 0u; \
        if constexpr (K == 4u) { \
            if (split && g >= 60u && g < 60u + 2u * split) { \
                const uint32_t s = g - 60u, pair = 60u + (s >> 1), r0 = (s & 1u) * 2u; \
                RmQkKA sub = rm_k; sub.a = rm_row(rm_k, r0); \
                rmq_product<2u, false>(sub, pair / 3u, pair % 3u, part); \
                return; \
            } \
        } \
        const uint32_t base_t3 = heavy + split; \
        if (g < base_t3 + nh) { \
            const bool is_t3 = g >= base_t3; \
            const uint32_t h = q8s::uniform(is_t3 ? (g - base_t3) : (g / 3u)); \
            const uint32_t t = q8s::uniform(is_t3 ? 3u : (g % 3u)); \
            rmq_product<K, true>(rm_k, h, t, part); \
        } else if (g < base_t3 + nh + K) { \
            lin_row(rm_row(rm_k, g - base_t3 - nh), part); \
        } \
    }
RMQ_K(2)
RMQ_K(3)
RMQ_K(4)

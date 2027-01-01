// SPDX-License-Identifier: AGPL-3.0-only
// Qwen4-35B-A3B Full Attention + QSA Block-Sparse Indexer kernels for gfx906:
//   1. vj_q4_full_prep: Q/K RMSNorm + partial NeoX RoPE (64 dims, theta=1e7) + fp16 KV store + Indexer Q norm/RoPE + K_raw store.
//   2. vj_q4_idx_pool:  Pool newly completed 4-token blocks (mean -> RMSNorm -> RoPE(4*b) -> fp16 idx_k_pool).
//   3. vj_q4_qsa_score: Score pooled blocks with 4 ReLU-rectified indexer heads & select top-512 blocks when pos+1 > budget+3.
//   4. vj_q4_full_attn: Online Flash-style GQA (dense causal or sparse over top_blocks + tail) + sigmoid(gate) + Q8/xs quantize.
#include "ops/kernels/q4/q4_dev.hiph"

using namespace vegajet::q4;
#ifdef VJ_Q4_LONG_QSA
#include "ops/kernels/q4/q4_long_select.hiph"
#endif

namespace {

// Apply partial NeoX RoPE in-place on first 64 elements (pairs (i, i+32) for i=0..31) held in LDS.
__device__ __forceinline__ void rope64_lds(float* v, uint32_t tid, uint32_t pos) {
    if (tid < 32u) {
        // freq = theta^(-2*i / 64) = exp(-log(1e7) * i / 32)
        constexpr float kNegLogThetaOver32 = -16.11809565095832f / 32.0f; // -ln(1e7) / 32
        const float freq = expf(kNegLogThetaOver32 * static_cast<float>(tid));
        const float ang = static_cast<float>(pos) * freq;
        float s, c;
        sincosf(ang, &s, &c);
        const float x0 = v[tid];
        const float x1 = v[tid + 32u];
        v[tid]       = fmaf(x0, c, -x1 * s);
        v[tid + 32u] = fmaf(x0, s,  x1 * c);
    }
}

// QUALITY TEST ONLY: what a compressed cache would hand back, written into the fp16 cache. Keys and index keys: one fp16 scale per
// vector, 8 bits. Values: 8 bits the same way, or 4 bits with one fp16 scale per 32 (its largest value maps to -8).
// v is in LDS and complete (barrier before). Slow on purpose: every lane looks for the largest value itself.
template <uint32_t Bits>
__device__ __forceinline__ float cache_round(const float* v, uint32_t tid, uint32_t dim) {
    const uint32_t n = Bits == 4u ? 32u : dim, first = tid / n * n;
    float top = 0.0f;
#pragma unroll 1
    for (uint32_t i = 0; i < n; ++i) if (fabsf(v[first + i]) > fabsf(top)) top = v[first + i];
    const float scale = f16_bits_to_f32(f32_to_f16_bits(Bits == 4u ? top * -0.125f : fabsf(top) * (1.0f / 127.0f)));
    if (scale == 0.0f) return 0.0f;
    const float lo = Bits == 4u ? -8.0f : -127.0f, hi = Bits == 4u ? 7.0f : 127.0f;
    return fminf(fmaxf(rintf(v[tid] / scale), lo), hi) * scale;
}

}  // namespace

// 1. Prep Q, K, V, Indexer Q, Indexer K_raw.
// Grid: (q_heads + 2 + 5, M), block: 256 threads:
//   bx in [0, q_heads)           : Q head h (dim 256) RMSNorm + RoPE in-place inside q_gate
//   bx in [q_heads, q_heads+2)   : KV head hkv (dim 256) K RMSNorm + RoPE -> fp16 k_cache, V -> fp16 v_cache
//   bx in [q_heads+2, q_heads+6) : Indexer Q head h (dim 128) RMSNorm + RoPE in-place inside idx_qk
//   bx == q_heads + 6            : Indexer K_raw (dim 128) -> fp16 idx_k_raw cache
// ValueBits: 0 = fp16 cache as always, 8 or 4 = cache_round.
template <bool FusePool, uint32_t ValueBits = 0>
__device__ __forceinline__ void full_prep_impl(const FullPrepKA& a) {
    __shared__ float s_v[256];
    __shared__ float s_w[4];
    const uint32_t tid = threadIdx.x;
    const uint32_t bx = blockIdx.x;
    const uint32_t m = blockIdx.y;
    if (m >= a.M) return;

    const uint32_t sid = VJ_GLOBAL_PTR(const uint32_t, a.seq_ids)[m];
    const uint32_t pos = VJ_GLOBAL_PTR(const uint32_t, a.positions)[m];

    if (bx < a.q_heads) {
        // Q head (dim 256): interleaved [Q(256) | gate(256)] per head
        float* qptr = VJ_GLOBAL_PTR(float, a.q_gate) + (uint64_t(m) * a.q_heads + bx) * 512u;
        const float* nw = VJ_GLOBAL_PTR(const float, a.q_norm);
        const float v = qptr[tid];
        float ss = vjred::sum64_dpp(v * v);
        if ((tid & 63u) == 0u) s_w[tid >> 6] = ss;
        __syncthreads();
        const float inv = rsqrtf((s_w[0] + s_w[1] + s_w[2] + s_w[3]) * (1.0f / 256.0f) + a.eps);
        s_v[tid] = v * inv * nw[tid];
        __syncthreads();
        rope64_lds(s_v, tid, pos);
        __syncthreads();
        qptr[tid] = s_v[tid];
        return;
    }

    if (bx < a.q_heads + kFullKVHeads) {
        const uint32_t hkv = bx - a.q_heads;
        const float* kptr = VJ_GLOBAL_PTR(const float, a.k_in) + uint64_t(m) * 512u + hkv * 256u;
        const float* vptr = VJ_GLOBAL_PTR(const float, a.v_in) + uint64_t(m) * 512u + hkv * 256u;
        const float* nw = VJ_GLOBAL_PTR(const float, a.k_norm);
        const float kv = kptr[tid];
        float ss = vjred::sum64_dpp(kv * kv);
        if ((tid & 63u) == 0u) s_w[tid >> 6] = ss;
        __syncthreads();
        const float inv = rsqrtf((s_w[0] + s_w[1] + s_w[2] + s_w[3]) * (1.0f / 256.0f) + a.eps);
        s_v[tid] = kv * inv * nw[tid];
        __syncthreads();
        rope64_lds(s_v, tid, pos);
        __syncthreads();
        const uint64_t c_off = ((uint64_t(sid) * a.max_seq + pos) * kFullKVHeads + hkv) * 256u;
        if constexpr (ValueBits != 0u) {
            VJ_GLOBAL_PTR(uint16_t, a.k_cache)[c_off + tid] = f32_to_f16_bits(cache_round<8>(s_v, tid, 256u));
            __syncthreads();
            s_v[tid] = vptr[tid];
            __syncthreads();
            VJ_GLOBAL_PTR(uint16_t, a.v_cache)[c_off + tid] = f32_to_f16_bits(cache_round<ValueBits>(s_v, tid, 256u));
            return;
        }
        VJ_GLOBAL_PTR(uint16_t, a.k_cache)[c_off + tid] = f32_to_f16_bits(s_v[tid]);
        VJ_GLOBAL_PTR(uint16_t, a.v_cache)[c_off + tid] = f32_to_f16_bits(vptr[tid]);
        return;
    }

    const uint32_t idx_slot = bx - (a.q_heads + kFullKVHeads);
    if (idx_slot < kIdxQHeads) {
        // Indexer Q head (dim 128)
        float* iqptr = VJ_GLOBAL_PTR(float, a.idx_qk) + uint64_t(m) * 640u + idx_slot * 128u;
        const float* nw = VJ_GLOBAL_PTR(const float, a.idx_q_norm);
        const float v = tid < 128u ? iqptr[tid] : 0.0f;
        const float ss = vjred::sum64_dpp(v * v);
        if ((tid & 63u) == 0u) s_w[tid >> 6] = ss;
        __syncthreads();
        if (tid < 128u) {
            const float inv = rsqrtf((s_w[0] + s_w[1]) * (1.0f / 128.0f) + a.eps);
            s_v[tid] = v * inv * nw[tid];
        }
        __syncthreads();
        rope64_lds(s_v, tid, pos);
        __syncthreads();
        if (tid < 128u) iqptr[tid] = s_v[tid];
        return;
    }

    if (idx_slot == kIdxQHeads && tid < 128u) {
        // Indexer K_raw -> fp16 idx_k_raw cache
        const float* kr = VJ_GLOBAL_PTR(const float, a.idx_qk) + uint64_t(m) * 640u + 512u;
        const float kv = kr[tid];
        const uint64_t r_off = (uint64_t(sid) * a.max_seq + pos) * 128u;
        VJ_GLOBAL_PTR(uint16_t, a.idx_k_raw)[r_off + tid] = f32_to_f16_bits(kv);
        if constexpr (FusePool) {
            if (((pos + 1u) & 3u) == 0u) {
                const uint32_t b = pos >> 2;
                const uint32_t p0 = b << 2;
                const uint16_t* raw_base = VJ_GLOBAL_PTR(const uint16_t, a.idx_k_raw) + (uint64_t(sid) * a.max_seq + p0) * 128u;
                const float mean = 0.25f * (f16_bits_to_f32(raw_base[0u * 128u + tid]) +
                                            f16_bits_to_f32(raw_base[1u * 128u + tid]) +
                                            f16_bits_to_f32(raw_base[2u * 128u + tid]) +
                                            f16_bits_to_f32(f32_to_f16_bits(kv)));
                const float ss = vjred::sum64_dpp(mean * mean);
                if ((tid & 63u) == 0u) s_w[tid >> 6] = ss;
                __syncthreads();
                const float inv = rsqrtf((s_w[0] + s_w[1]) * (1.0f / 128.0f) + a.eps);
                const float* nw = VJ_GLOBAL_PTR(const float, a.idx_k_norm);
                s_v[tid] = mean * inv * nw[tid];
                __syncthreads();
                rope64_lds(s_v, tid, p0);
                __syncthreads();
                const uint64_t p_off = (uint64_t(sid) * (a.max_seq >> 2) + b) * 128u;
                VJ_GLOBAL_PTR(uint16_t, a.idx_k_pool)[p_off + tid] = f32_to_f16_bits(ValueBits != 0u ? cache_round<8>(s_v, tid, 128u) : s_v[tid]);
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(256) void vj_q4_full_prep(const FullPrepKA a) { full_prep_impl<false>(a); }
extern "C" __global__ __launch_bounds__(256) void vj_q4_full_prep_fused(const FullPrepKA a) { full_prep_impl<true>(a); }
extern "C" __global__ __launch_bounds__(256) void vj_q4_full_prep_k8v8(const FullPrepKA a) { full_prep_impl<false, 8>(a); }
extern "C" __global__ __launch_bounds__(256) void vj_q4_full_prep_fused_k8v8(const FullPrepKA a) { full_prep_impl<true, 8>(a); }
extern "C" __global__ __launch_bounds__(256) void vj_q4_full_prep_k8v4(const FullPrepKA a) { full_prep_impl<false, 4>(a); }
extern "C" __global__ __launch_bounds__(256) void vj_q4_full_prep_fused_k8v4(const FullPrepKA a) { full_prep_impl<true, 4>(a); }

// 2. Pool newly completed 4-token blocks (runs after full_prep barrier so raw K writes in same chunk are visible).
// Grid: (M), block: 128 threads. Only active when (pos + 1) % 4 == 0.
template <bool Round>
__device__ __forceinline__ void idx_pool_impl(const FullPrepKA& a) {
    __shared__ float s_v[128];
    __shared__ float s_w[2];
    const uint32_t tid = threadIdx.x;
    const uint32_t m = blockIdx.x;
    if (m >= a.M) return;

    const uint32_t pos = VJ_GLOBAL_PTR(const uint32_t, a.positions)[m];
    if (((pos + 1u) & 3u) != 0u) return;

    const uint32_t sid = VJ_GLOBAL_PTR(const uint32_t, a.seq_ids)[m];
    const uint32_t b = pos >> 2;
    const uint32_t p0 = b << 2;
    const uint16_t* raw_base = VJ_GLOBAL_PTR(const uint16_t, a.idx_k_raw) + (uint64_t(sid) * a.max_seq + p0) * 128u;
    const float mean = 0.25f * (f16_bits_to_f32(raw_base[0u * 128u + tid]) +
                                f16_bits_to_f32(raw_base[1u * 128u + tid]) +
                                f16_bits_to_f32(raw_base[2u * 128u + tid]) +
                                f16_bits_to_f32(raw_base[3u * 128u + tid]));
    const float ss = vjred::sum64_dpp(mean * mean);
    if ((tid & 63u) == 0u) s_w[tid >> 6] = ss;
    __syncthreads();
    const float inv = rsqrtf((s_w[0] + s_w[1]) * (1.0f / 128.0f) + a.eps);
    const float* nw = VJ_GLOBAL_PTR(const float, a.idx_k_norm);
    s_v[tid] = mean * inv * nw[tid];
    __syncthreads();
    rope64_lds(s_v, tid, p0);
    __syncthreads();
    const uint64_t p_off = (uint64_t(sid) * (a.max_seq >> 2) + b) * 128u;
    VJ_GLOBAL_PTR(uint16_t, a.idx_k_pool)[p_off + tid] = f32_to_f16_bits(Round ? cache_round<8>(s_v, tid, 128u) : s_v[tid]);
}
extern "C" __global__ __launch_bounds__(128) void vj_q4_idx_pool(const FullPrepKA a) { idx_pool_impl<false>(a); }
extern "C" __global__ __launch_bounds__(128) void vj_q4_idx_pool_k8(const FullPrepKA a) { idx_pool_impl<true>(a); }

// 3. QSA block scoring + top-K selection (only needed for rows where n_blocks > max_blocks).
// Grid: (M), block: 256 threads. Threshold search over at most kQsaMaxBlocks blocks; ties go to the smaller block.
// The blocks are written in ascending order, so the attention adds in the same order every time.
extern "C" __global__ __launch_bounds__(256) void vj_q4_qsa_score(const FullAttnKA a) {
    __shared__ float s_iq[512];        // 4 heads x 128 = 2 KB
    __shared__ float s_scores[kQsaLdsBlocks];
    __shared__ uint32_t s_sel[kQsaLdsBlocks / 32u];  // one bit per chosen block, one word per thread
    __shared__ uint32_t s_cnt;

    const uint32_t tid = threadIdx.x;
    const uint32_t m = blockIdx.x;
    if (m >= a.M) return;

    const uint32_t pos = VJ_GLOBAL_PTR(const uint32_t, a.positions)[m];
    const uint32_t n_blocks = (pos + 1u) >> 2;
    const uint32_t max_blocks = a.idx_budget >> 2;
    if (n_blocks <= max_blocks) return; // dense causal path, no selection needed

    const uint32_t sid = VJ_GLOBAL_PTR(const uint32_t, a.seq_ids)[m];
    const float* iq = VJ_GLOBAL_PTR(const float, a.idx_qk) + uint64_t(m) * 640u;
    s_iq[tid] = iq[tid];
    s_iq[tid + 256u] = iq[tid + 256u];
    __syncthreads();

    const uint16_t* pool_base = VJ_GLOBAL_PTR(const uint16_t, a.idx_k_pool) + uint64_t(sid) * (a.max_seq >> 2) * 128u;
    const uint32_t nb = n_blocks < kQsaLdsBlocks ? n_blocks : kQsaLdsBlocks;  // the host refuses longer contexts
    constexpr float kIdxScale = 0.0883883476f; // 1 / sqrt(128)

    float hi_val = -3.40282347e+38f;
    float lo_val = 3.40282347e+38f;
    for (uint32_t b = tid; b < nb; b += 256u) {
        const uint16_t* pk = pool_base + uint64_t(b) * 128u;
        float sc = 0.0f;
#pragma unroll
        for (uint32_t h = 0u; h < 4u; ++h) {
            float dot = 0.0f;
            for (uint32_t i = 0u; i < 128u; ++i) dot = fmaf(s_iq[h * 128u + i], f16_bits_to_f32(pk[i]), dot);
            if (dot > 0.0f) sc += dot;
        }
        sc *= kIdxScale;
        s_scores[b] = sc;
        if (sc > hi_val) hi_val = sc;
        if (sc < lo_val) lo_val = sc;
    }
    // Binary search for exact threshold tau such that count(score > tau) <= max_blocks <= count(score >= tau)
    // Wait for all threads to finish reading s_iq before reusing s_iq[0..7] as scratch!
    __syncthreads();
    hi_val = vjred::max32_dpp(hi_val);
    hi_val = fmaxf(hi_val, __shfl_xor(hi_val, 32, 64));
    float neg_lo = vjred::max32_dpp(-lo_val);
    neg_lo = fmaxf(neg_lo, __shfl_xor(neg_lo, 32, 64));
    if ((tid & 63u) == 0u) {
        s_iq[tid >> 6] = hi_val;
        s_iq[4u + (tid >> 6)] = -neg_lo;
    }
    __syncthreads();
    float hi = fmaxf(fmaxf(s_iq[0], s_iq[1]), fmaxf(s_iq[2], s_iq[3]));
    float lo = fminf(fminf(s_iq[4], s_iq[5]), fminf(s_iq[6], s_iq[7]));

    // 24 iterations of binary search -> float32 ULP precision on threshold!
    for (uint32_t it = 0u; it < 24u; ++it) {
        const float mid = 0.5f * (lo + hi);
        if (tid == 0u) s_cnt = 0u;
        __syncthreads();
        uint32_t local_c = 0u;
        for (uint32_t b = tid; b < nb; b += 256u) {
            if (s_scores[b] > mid) ++local_c;
        }
        if (local_c) atomicAdd(&s_cnt, local_c);
        __syncthreads();
        const uint32_t cnt = s_cnt;
        __syncthreads();
        if (cnt > max_blocks) lo = mid;
        else hi = mid;
    }

    // Mark the blocks above hi, then fill up with ties (score >= lo), smallest block first.
    s_sel[tid] = 0u;
    __syncthreads();
    for (uint32_t b = tid; b < nb; b += 256u) {
        if (s_scores[b] > hi) atomicAdd(&s_sel[b >> 5], 1u << (b & 31u));
    }
    __syncthreads();
    if (tid == 0u) {
        uint32_t n = 0u;
        for (uint32_t w = 0u; w < kQsaLdsBlocks / 32u; ++w) n += __builtin_popcount(s_sel[w]);
        for (uint32_t b = 0u; b < nb && n < max_blocks; ++b) {
            if (s_scores[b] <= hi && s_scores[b] >= lo - 1e-6f) { s_sel[b >> 5] |= 1u << (b & 31u); ++n; }
        }
        // Fallback if numerical rounding left any slots short
        for (uint32_t b = 0u; b < nb && n < max_blocks; ++b) {
            if (s_scores[b] < lo - 1e-6f) { s_sel[b >> 5] |= 1u << (b & 31u); ++n; }
        }
    }
    __syncthreads();
    uint32_t* dst = VJ_GLOBAL_PTR(uint32_t, a.top_blocks) + uint64_t(m) * max_blocks;
    uint32_t at = 0u;
    for (uint32_t w = 0u; w < tid; ++w) at += __builtin_popcount(s_sel[w]);
    for (uint32_t bits = s_sel[tid]; bits; bits &= bits - 1u) dst[at++] = tid * 32u + __builtin_ctz(bits);
}

// One wave per 16 blocks, one lane per (head, block). Transpose the pool
// in padded LDS so each lane keeps the original 128 ordered FMAs. The
// attention partial buffer is idle until after selection (8192 floats/row).
template<uint32_t Waves>
__device__ __forceinline__ void qsa_blocks_impl(const AttnSplitKA& ka) {
    __shared__ uint32_t keys[16*Waves][17];
    __shared__ float query[128], dots[64*Waves];
    const auto& a = ka.attn;
    const uint32_t m = blockIdx.y, first = blockIdx.x * (16u*Waves), t = threadIdx.x & 63u;
    const uint32_t wave = threadIdx.x >> 6;
    const uint32_t nb = (VJ_GLOBAL_PTR(const uint32_t, a.positions)[m] + 1u) >> 2;
    if (nb <= (a.idx_budget >> 2) || first >= nb) return;
    const uint32_t sid = VJ_GLOBAL_PTR(const uint32_t, a.seq_ids)[m];
    const auto* pool = VJ_GLOBAL_PTR(const uint32_t, a.idx_k_pool) + (uint64_t(sid) * (a.max_seq >> 2) + first) * 64u;
    const float* iq = VJ_GLOBAL_PTR(const float, a.idx_qk) + m * 640u;
    float d = 0.f;
#pragma unroll 1
    for (uint32_t step = 0; step < 64; step += 16) {
        __syncthreads();
        const uint32_t off = (t >> 4)*128 + 2*step + (t & 15);
        if (!wave) { query[t] = iq[off]; query[t+64] = iq[off+16]; }
#pragma unroll
        for (uint32_t j = 0; j < 4; ++j) {
            const uint32_t r = wave*16 + j*4 + (t>>4);
            keys[r][t&15] = first+r < nb ? pool[r*64+step+(t&15)] : 0u;
        }
        __syncthreads();
#pragma unroll 4
        for (uint32_t i = 0; i < 16; ++i) {
            const uint32_t k = keys[wave*16 + (t & 15u)][i], q = (t & 48u) + (i>>3)*64 + 2*(i&7);
            d = fmaf(query[q], f16_bits_to_f32(k & 65535u), d);
            d = fmaf(query[q+1], f16_bits_to_f32(k >> 16), d);
        }
    }
    const uint32_t lane = threadIdx.x, b = first + wave*16 + t;
    dots[lane] = d > 0.f ? d : 0.f;
    __syncthreads();
    if (t < 16u && b < nb) {
        const float sc = dots[lane] + dots[lane+16] + dots[lane+32] + dots[lane+48];
        VJ_GLOBAL_PTR(float, ka.partial)[m*kQsaMaxBlocks + b] = sc * 0.0883883476f;
    }
}
extern "C" __global__ __launch_bounds__(64) Q4_SIX_WAVES void vj_q4_qsa_blocks(const AttnSplitKA ka) { qsa_blocks_impl<1>(ka); }
// In prefill share each query between four waves and issue 1/4 as many groups.
extern "C" __global__ __launch_bounds__(256) Q4_SIX_WAVES void vj_q4_qsa_prefill(const AttnSplitKA ka) { qsa_blocks_impl<4>(ka); }

// Exclusive scan of 256 counts. The caller supplies distinct wave totals
// for each scan, so no trailing barrier is necessary.
__device__ __forceinline__ uint32_t qsa_scan(uint32_t count, uint32_t* waves) {
    const uint32_t t = threadIdx.x;
    uint32_t before = 0;
#pragma unroll
    for (uint32_t bit = 1; bit < 64; bit <<= 1) {
        const uint32_t peer = __shfl_xor(count, bit, 64);
        if (t & bit) before += peer;
        count += peer;
    }
    if (!(t & 63u)) waves[t>>6] = count;
    __syncthreads();
#pragma unroll
    for (uint32_t w = 0; w < 3; ++w) if ((t>>6) > w) before += waves[w];
    return before;
}

// Nonnegative float scores sort by unsigned bits. Four descending radix
// digits locate the exact cutoff and the number of equal scores to take.
extern "C" __global__ __launch_bounds__(256) Q4_SIX_WAVES void VJ_Q4_QSA_SYMBOL(vj_q4_qsa_select)(const AttnSplitKA ka) {
    __shared__ uint32_t hist[4][256], waves[6][4], cut[4], left[4];
    const auto& a = ka.attn;
    const uint32_t m = blockIdx.x, t = threadIdx.x, k = a.idx_budget >> 2;
    const uint32_t nb = (VJ_GLOBAL_PTR(const uint32_t, a.positions)[m] + 1u) >> 2;
    if (nb <= k || !k) return;
    const float* sc = VJ_GLOBAL_PTR(const float, ka.partial) + m*kQsaMaxBlocks;
    uint32_t prefix = 0, rank = k, mask = 0;
#pragma unroll 1
    for (uint32_t pass = 0; pass < 4; ++pass) {
        const uint32_t shift = 24u - pass*8u;
        hist[pass][t] = 0;
        __syncthreads();
        for (uint32_t b = t; b < nb; b += 256u) {
            const uint32_t v = __builtin_bit_cast(uint32_t, sc[b]);
            if ((v & mask) == prefix) atomicAdd(&hist[pass][255u - ((v >> shift) & 255u)], 1u);
        }
        __syncthreads();
        const uint32_t count = hist[pass][t], before = qsa_scan(count, waves[pass]);
        if (before < rank && rank <= before + count) {
            cut[pass] = prefix | ((255u-t) << shift);
            left[pass] = rank - before;
        }
        __syncthreads();
        prefix = cut[pass]; rank = left[pass]; mask |= 255u << shift;
    }
    // Each thread owns kWords*32 neighbouring blocks, so the output stays ascending.
#ifdef VJ_Q4_LONG_QSA
    if (nb > 32768u) {
        q4_long_emit<256>(sc, nb, prefix, rank, VJ_GLOBAL_PTR(uint32_t, a.top_blocks) + m*k,
                          waves[4], waves[5], [](uint32_t n, uint32_t* w) { return qsa_scan(n, w); });
        return;
    }
#endif
    constexpr uint32_t kWords = 32768u / (256u*32u);
    uint32_t greater[kWords], equal[kWords], ties = 0, chosen = 0;
#pragma unroll
    for (uint32_t w = 0; w < kWords; ++w) {
        const uint32_t from = (t*kWords + w)*32u;
        uint32_t g = 0, e = 0;
        for (uint32_t i = 0; i < 32 && from+i < nb; ++i) {
            const uint32_t v = __builtin_bit_cast(uint32_t, sc[from+i]);
            if (v > prefix) g |= 1u << i;
            if (v == prefix) e |= 1u << i;
        }
        greater[w] = g; equal[w] = e; ties += __builtin_popcount(e);
    }
    uint32_t skip = qsa_scan(ties, waves[4]);
#pragma unroll
    for (uint32_t w = 0; w < kWords; ++w) {
        for (uint32_t e = equal[w]; e && skip < rank; ++skip, e &= e-1u) greater[w] |= e & -e;
        chosen += __builtin_popcount(greater[w]);
    }
    uint32_t at = qsa_scan(chosen, waves[5]);
    uint32_t* dst = VJ_GLOBAL_PTR(uint32_t, a.top_blocks) + m*k;
#pragma unroll
    for (uint32_t w = 0; w < kWords; ++w)
        for (uint32_t g = greater[w]; g; g &= g-1u) dst[at++] = (t*kWords + w)*32u + __builtin_ctz(g);
}

// The same exact selection for long contexts: 16 waves, four scores per load, three digits of 11, 10 and 10 bits (bit 31 is 0).
// Every thread owns 32 neighbouring blocks at the end, so the output is ascending as before.
__device__ __forceinline__ uint32_t qsa_scan16(uint32_t count, uint32_t* waves) {
    const uint32_t t = threadIdx.x, w = Q4_UNIFORM(t >> 6);
    uint32_t before = 0;
#pragma unroll
    for (uint32_t bit = 1; bit < 64; bit <<= 1) {
        const uint32_t peer = __shfl_xor(count, bit, 64);
        if (t & bit) before += peer;
        count += peer;
    }
    if (!(t & 63u)) waves[w] = count;
    __syncthreads();
#pragma unroll 1
    for (uint32_t i = 0; i < w; ++i) before += waves[i];
    return before;
}
extern "C" __global__ __launch_bounds__(1024) void vj_q4_qsa_select_wide(const AttnSplitKA ka) {
    static_assert(kQsaMaxBlocks <= kFullQHeads * kAttnParts * 256u);
    __shared__ uint32_t hist[2048], waves[5][16], cut[3], left[3];
    const auto& a = ka.attn;
    const uint32_t m = blockIdx.x, t = threadIdx.x, k = a.idx_budget >> 2;
    const uint32_t nb = (VJ_GLOBAL_PTR(const uint32_t, a.positions)[m] + 1u) >> 2;
    if (nb <= k || !k) return;
    const float* sc = VJ_GLOBAL_PTR(const float, ka.partial) + m*kQsaMaxBlocks;
    uint32_t prefix = 0, rank = k, mask = 0;
#pragma unroll 1
    for (uint32_t pass = 0; pass < 3; ++pass) {
        const uint32_t bits = pass ? 10u : 11u, shift = 20u - pass*10u, last = (1u << bits) - 1u;
        hist[t] = 0; hist[1024u + t] = 0;
        __syncthreads();
#pragma unroll 1
        for (uint32_t b = t*4u; b < nb; b += 8192u) {
            const uint4 x = *reinterpret_cast<const uint4*>(sc + b);  // the row has kQsaMaxBlocks places, a multiple of 4
            uint4 y{};
            if (b + 4096u < nb) y = *reinterpret_cast<const uint4*>(sc + b + 4096u);
            const uint32_t v[8] = {x.x, x.y, x.z, x.w, y.x, y.y, y.z, y.w};
#pragma unroll
            for (uint32_t i = 0; i < 8; ++i) {
                const uint32_t at = b + (i & 3u) + (i >> 2)*4096u;
                if (at < nb && (v[i] & mask) == prefix) atomicAdd(&hist[last - ((v[i] >> shift) & last)], 1u);
            }
        }
        __syncthreads();
        const uint32_t c0 = hist[2u*t], c1 = hist[2u*t + 1u], before = qsa_scan16(c0 + c1, waves[pass]);
        if (before < rank && rank <= before + c0 + c1) {
            const uint32_t second = rank > before + c0;
            cut[pass] = prefix | ((last - 2u*t - second) << shift);
            left[pass] = rank - before - (second ? c0 : 0u);
        }
        __syncthreads();
        prefix = cut[pass]; rank = left[pass]; mask |= last << shift;
    }
#ifdef VJ_Q4_LONG_QSA
    if (nb > 32768u) {
        q4_long_emit<1024>(sc, nb, prefix, rank, VJ_GLOBAL_PTR(uint32_t, a.top_blocks) + m*k,
                           waves[3], waves[4], [](uint32_t n, uint32_t* w) { return qsa_scan16(n, w); });
        return;
    }
#endif
    uint32_t greater = 0, equal = 0;
#pragma unroll
    for (uint32_t i = 0; i < 32; i += 16) {
        if (t*32u + i >= nb) break;
        uint4 q[4];
#pragma unroll
        for (uint32_t j = 0; j < 4; ++j) q[j] = reinterpret_cast<const uint4*>(sc + t*32u + i)[j];
#pragma unroll
        for (uint32_t j = 0; j < 4; ++j) {
            const uint32_t v[4] = {q[j].x, q[j].y, q[j].z, q[j].w};
#pragma unroll
            for (uint32_t u = 0; u < 4; ++u) {
                const uint32_t bit = i + j*4u + u;
                if (t*32u + bit >= nb) continue;
                greater |= uint32_t(v[u] > prefix) << bit;
                equal |= uint32_t(v[u] == prefix) << bit;
            }
        }
    }
    uint32_t skip = qsa_scan16(__builtin_popcount(equal), waves[3]);
    for (uint32_t e = equal; e && skip < rank; ++skip, e &= e-1u) greater |= e & -e;
    uint32_t at = qsa_scan16(__builtin_popcount(greater), waves[4]);
    uint32_t* dst = VJ_GLOBAL_PTR(uint32_t, a.top_blocks) + m*k;
    for (uint32_t g = greater; g; g &= g-1u) dst[at++] = t*32u + __builtin_ctz(g);
}

// 4. Online Flash-style GQA Attention + Sigmoid(gate) + Q8/xs Quantize!
// Grid: (q_heads_local, M), block: 256 threads (1 thread per head_dim element j = 0..255!).
// Wait: 256 threads = 4 waves of 64 lanes. To compute Q.K dot product across 256 dims:
//   Each thread j loads q[j] into register ONCE!
//   Loop over visible tokens t:
//     load k[t, j] (coalesced 256 fp16 = 512 B burst!), dot = sum_256(q[j] * k[t, j]) via DPP + 4-float LDS!
//     online softmax update: m_new = max(m_cur, score), alpha = exp(m_cur - m_new), p = exp(score - m_new)
//     acc_j = acc_j * alpha + p * v[t, j]  (1 VGPR per thread! ZERO extra registers!)
//   After loop: o_j = (acc_j / l_sum) * sigmoid(gate[j]) -> quant32_halfwave (8 groups of 32 = 8 half-waves)!
// Check VGPRs: ~22 VGPRs -> 6 waves/SIMD! Check LDS: 16 bytes (`s_part[4]`)!
// Wait: to hide HBM latency of K/V loads, process 4 tokens per inner loop step? Even simpler:
// each thread loads 1 fp16 K and 1 fp16 V per token -> 256 threads = 512 B = 8 full 64B cache lines!
// Let's batch 4 tokens of K dot products before V loads so we overlap memory latency cleanly!
extern "C" __global__ __launch_bounds__(256) void vj_q4_full_attn(const FullAttnKA a) {
    __shared__ float s_dot[4][4]; // 4 batched tokens x 4 waves
    const uint32_t tid = threadIdx.x; // 0..255 = head dim j
    const uint32_t h_local = blockIdx.x;
    const uint32_t m = blockIdx.y;
    if (h_local >= a.q_heads || m >= a.M) return;

    const uint32_t sid = VJ_GLOBAL_PTR(const uint32_t, a.seq_ids)[m];
    const uint32_t pos = VJ_GLOBAL_PTR(const uint32_t, a.positions)[m];
    const uint32_t h_global = a.q_head0 + h_local;
    const uint32_t hkv = h_global >> 3; // 8 Q heads per KV head

    const float* qg = VJ_GLOBAL_PTR(const float, a.q_gate) + (uint64_t(m) * a.q_heads + h_local) * 512u;
    const float qv = qg[tid];
    const float gv = qg[256u + tid];

    const uint16_t* k_base = VJ_GLOBAL_PTR(const uint16_t, a.k_cache) + uint64_t(sid) * a.max_seq * 512u + hkv * 256u;
    const uint16_t* v_base = VJ_GLOBAL_PTR(const uint16_t, a.v_cache) + uint64_t(sid) * a.max_seq * 512u + hkv * 256u;

    const uint32_t n_blocks = (pos + 1u) >> 2;
    const uint32_t max_blocks = a.idx_budget >> 2;
    const bool sparse = n_blocks > max_blocks;
    const uint32_t* top_b = sparse ? (VJ_GLOBAL_PTR(const uint32_t, a.top_blocks) + uint64_t(m) * max_blocks) : nullptr;
    const uint32_t n_tail = (pos + 1u) - (n_blocks << 2);
    const uint32_t n_total = sparse ? ((max_blocks << 2) + n_tail) : (pos + 1u);

    constexpr float kScale = 0.0625f; // 1 / sqrt(256)
    const uint32_t wave = tid >> 6;
    const uint32_t lane = tid & 63u;

    float m_max = -3.40282347e+38f;
    float l_sum = 0.0f;
    float acc = 0.0f;

    auto token_pos = [&](uint32_t i) -> uint32_t {
        if (!sparse) return i;
        if (i < (max_blocks << 2)) return (top_b[i >> 2] << 2) + (i & 3u);
        return (n_blocks << 2) + (i - (max_blocks << 2));
    };

    // Process 4 tokens at a time to batch K/V loads and amortize __syncthreads() by 4x!
    uint32_t i = 0u;
    for (; i + 4u <= n_total; i += 4u) {
        const uint32_t p0 = token_pos(i);
        const uint32_t p1 = token_pos(i + 1u);
        const uint32_t p2 = token_pos(i + 2u);
        const uint32_t p3 = token_pos(i + 3u);

        const float k0 = f16_bits_to_f32(k_base[uint64_t(p0) * 512u + tid]);
        const float k1 = f16_bits_to_f32(k_base[uint64_t(p1) * 512u + tid]);
        const float k2 = f16_bits_to_f32(k_base[uint64_t(p2) * 512u + tid]);
        const float k3 = f16_bits_to_f32(k_base[uint64_t(p3) * 512u + tid]);

        const float d0 = vjred::sum64_dpp(qv * k0);
        const float d1 = vjred::sum64_dpp(qv * k1);
        const float d2 = vjred::sum64_dpp(qv * k2);
        const float d3 = vjred::sum64_dpp(qv * k3);

        if (lane == 0u) {
            s_dot[0][wave] = d0;
            s_dot[1][wave] = d1;
            s_dot[2][wave] = d2;
            s_dot[3][wave] = d3;
        }
        __syncthreads();

        const float sc0 = (s_dot[0][0] + s_dot[0][1] + s_dot[0][2] + s_dot[0][3]) * kScale;
        const float sc1 = (s_dot[1][0] + s_dot[1][1] + s_dot[1][2] + s_dot[1][3]) * kScale;
        const float sc2 = (s_dot[2][0] + s_dot[2][1] + s_dot[2][2] + s_dot[2][3]) * kScale;
        const float sc3 = (s_dot[3][0] + s_dot[3][1] + s_dot[3][2] + s_dot[3][3]) * kScale;

        const float v0 = f16_bits_to_f32(v_base[uint64_t(p0) * 512u + tid]);
        const float v1 = f16_bits_to_f32(v_base[uint64_t(p1) * 512u + tid]);
        const float v2 = f16_bits_to_f32(v_base[uint64_t(p2) * 512u + tid]);
        const float v3 = f16_bits_to_f32(v_base[uint64_t(p3) * 512u + tid]);

        const float b_max = fmaxf(fmaxf(sc0, sc1), fmaxf(sc2, sc3));
        const float m_new = fmaxf(m_max, b_max);
        const float alpha = expf(m_max - m_new);
        const float e0 = expf(sc0 - m_new);
        const float e1 = expf(sc1 - m_new);
        const float e2 = expf(sc2 - m_new);
        const float e3 = expf(sc3 - m_new);

        l_sum = fmaf(l_sum, alpha, e0 + e1 + e2 + e3);
        acc = fmaf(acc, alpha, fmaf(e0, v0, fmaf(e1, v1, fmaf(e2, v2, e3 * v3))));
        m_max = m_new;
        __syncthreads();
    }

    // Remainder 0..3 tokens
    for (; i < n_total; ++i) {
        const uint32_t pt = token_pos(i);
        const float kt = f16_bits_to_f32(k_base[uint64_t(pt) * 512u + tid]);
        const float dt = vjred::sum64_dpp(qv * kt);
        if (lane == 0u) s_dot[0][wave] = dt;
        __syncthreads();
        const float sc = (s_dot[0][0] + s_dot[0][1] + s_dot[0][2] + s_dot[0][3]) * kScale;
        const float vt = f16_bits_to_f32(v_base[uint64_t(pt) * 512u + tid]);
        const float m_new = fmaxf(m_max, sc);
        const float alpha = expf(m_max - m_new);
        const float e = expf(sc - m_new);
        l_sum = fmaf(l_sum, alpha, e);
        acc = fmaf(acc, alpha, e * vt);
        m_max = m_new;
        __syncthreads();
    }

    const float out_v = (acc / l_sum) * sigmoid_dev(gv);
    const uint32_t qdim = a.q_heads * 256u;
    const uint64_t out_off = uint64_t(m) * qdim + h_local * 256u;
    const uint64_t grp_off = out_off >> 5;
    const uint32_t hwave = tid >> 5;
    const uint32_t hlane = tid & 31u;
    quant32_halfwave(out_v,
                     VJ_GLOBAL_PTR(int8_t, a.out_xq) + out_off + tid,
                     hlane == 0u ? (VJ_GLOBAL_PTR(float, a.out_xd) + grp_off + hwave) : nullptr,
                     hlane == 0u ? (VJ_GLOBAL_PTR(int32_t, a.out_xs) + grp_off + hwave) : nullptr);
}

// Dense verify: distribute keys, not softmax partial sums. Each score
// keeps the four independent 64-element trees and the ordered final adds.
extern "C" __global__ __launch_bounds__(256) void vj_q4_dense_scores(const DenseAttnKA ka) {
    const auto& a = ka.attn;
    const uint32_t m = blockIdx.y, h = blockIdx.x, row = m*a.q_heads + h;
    const uint32_t n = VJ_GLOBAL_PTR(const uint32_t, a.positions)[m] + 1u;
    const uint32_t first = blockIdx.z*8u + Q4_UNIFORM(threadIdx.x >> 6)*2u;
    if (first >= n) return;
    const uint32_t sid = VJ_GLOBAL_PTR(const uint32_t, a.seq_ids)[m];
    const uint32_t lane = threadIdx.x & 63u, kv = (a.q_head0+h) >> 3;
    const float* q = VJ_GLOBAL_PTR(const float, a.q_gate) + row*512u + lane;
    const uint16_t* keys = VJ_GLOBAL_PTR(const uint16_t, a.k_cache) + uint64_t(sid)*a.max_seq*512u + kv*256u + lane;
    float* scores = VJ_GLOBAL_PTR(float, ka.scores) + row*kDenseScoreStride;
    float query[4];
#pragma unroll
    for (uint32_t j = 0; j < 4; ++j) query[j] = q[j*64u];
#pragma unroll 1
    for (uint32_t i = first; i < n; i += kDenseScoreGroups*8u) {
        float dot[2][4];
#pragma unroll
        for (uint32_t u = 0; u < 2; ++u) {
            const uint32_t p = i+u < n ? i+u : i;
#pragma unroll
            for (uint32_t j = 0; j < 4; ++j)
                dot[u][j] = query[j] * f16_bits_to_f32(keys[p*512u + j*64u]);
        }
#pragma unroll
        for (uint32_t u = 0; u < 2; ++u) {
            vjred::sum<4>(dot[u], 64u, lane);
            const float v0 = dot[u][0], v1 = vjred::lane_xor<1>(v0);
            const float v2 = vjred::lane_xor<2>(v0), v3 = vjred::lane_xor<2>(v1);
            if (!lane && i+u < n) scores[i+u] = (v0+v1+v2+v3) * .0625f;
        }
    }
}

// One wave per 64 channels. Keep the four-key online update and scalar
// tail of full_attn verbatim; no workgroup barriers in the context loop.
extern "C" __global__ __launch_bounds__(64) void vj_q4_dense_values(const DenseAttnKA ka) {
    const auto& a = ka.attn;
    const uint32_t m = blockIdx.y, h = blockIdx.x >> 2, row = m*a.q_heads + h;
    const uint32_t c = (blockIdx.x & 3u)*64u + threadIdx.x;
    const uint32_t n = VJ_GLOBAL_PTR(const uint32_t, a.positions)[m] + 1u;
    const uint32_t sid = VJ_GLOBAL_PTR(const uint32_t, a.seq_ids)[m];
    const uint32_t kv = (a.q_head0+h) >> 3;
    const uint16_t* values = VJ_GLOBAL_PTR(const uint16_t, a.v_cache) + uint64_t(sid)*a.max_seq*512u + kv*256u + c;
    const float* scores = VJ_GLOBAL_PTR(const float, ka.scores) + row*kDenseScoreStride;
    const float gate = VJ_GLOBAL_PTR(const float, a.q_gate)[row*512u + 256u + c];
    float mx = -3.40282347e+38f, sum = 0.f, acc = 0.f;
    uint32_t i = 0;
#pragma unroll 4
    for (; i+4u <= n; i += 4u) {
        const float s0 = scores[i], s1 = scores[i+1], s2 = scores[i+2], s3 = scores[i+3];
        const float v0 = f16_bits_to_f32(values[i*512u]), v1 = f16_bits_to_f32(values[(i+1)*512u]);
        const float v2 = f16_bits_to_f32(values[(i+2)*512u]), v3 = f16_bits_to_f32(values[(i+3)*512u]);
        const float next = fmaxf(mx, fmaxf(fmaxf(s0,s1), fmaxf(s2,s3)));
        const float alpha = expf(mx-next);
        const float e0 = expf(s0-next), e1 = expf(s1-next), e2 = expf(s2-next), e3 = expf(s3-next);
        sum = fmaf(sum, alpha, e0+e1+e2+e3);
        acc = fmaf(acc, alpha, fmaf(e0,v0,fmaf(e1,v1,fmaf(e2,v2,e3*v3))));
        mx = next;
    }
    for (; i < n; ++i) {
        const float sc = scores[i], v = f16_bits_to_f32(values[i*512u]);
        const float next = fmaxf(mx, sc), alpha = expf(mx-next), e = expf(sc-next);
        sum = fmaf(sum, alpha, e);
        acc = fmaf(acc, alpha, e*v);
        mx = next;
    }
    const uint32_t out = row*256u+c;
    quant32_halfwave((acc/sum)*sigmoid_dev(gate), VJ_GLOBAL_PTR(int8_t, a.out_xq)+out,
                     (c & 31u) ? nullptr : VJ_GLOBAL_PTR(float, a.out_xd)+(out>>5),
                     (c & 31u) ? nullptr : VJ_GLOBAL_PTR(int32_t, a.out_xs)+(out>>5));
}

// ---------------------------------------------------------------------------
// Attention for any number of rows, dense and sparse, without a serial pass over the context.
// ---------------------------------------------------------------------------
struct AttnRow {
    uint32_t n, n_blocks, max_blocks;
    bool sparse;
    const uint32_t* top;
    __device__ __forceinline__ uint32_t token(uint32_t i) const {
        if (!sparse) return i;
        if (i < (max_blocks << 2)) return (top[i >> 2] << 2) + (i & 3u);
        return (n_blocks << 2) + (i - (max_blocks << 2));
    }
};
__device__ __forceinline__ AttnRow attn_row(const FullAttnKA& a, uint32_t m) {
    const uint32_t pos = VJ_GLOBAL_PTR(const uint32_t, a.positions)[m];
    AttnRow r;
    r.n_blocks = (pos + 1u) >> 2;
    r.max_blocks = a.idx_budget >> 2;
    r.sparse = r.n_blocks > r.max_blocks;
    r.top = VJ_GLOBAL_PTR(const uint32_t, a.top_blocks) + uint64_t(m) * r.max_blocks;
    r.n = r.sparse ? (r.max_blocks << 2) + (pos + 1u) - (r.n_blocks << 2) : pos + 1u;
    return r;
}

// Sparse waves own a complete block, including a possible short tail.
template<uint32_t Width = 2>
__device__ __forceinline__ void attn_scores_impl(const AttnSplitKA& ka) {
    const auto& a = ka.attn;
    const uint32_t m = blockIdx.y, h = blockIdx.x, row = m * a.q_heads + h;
    const uint32_t first = (blockIdx.z * 4u + Q4_UNIFORM(threadIdx.x >> 6)) * Width;
    const AttnRow R = attn_row(a, m);
    const uint32_t n = R.n;
    if (first >= n) return;
    const uint32_t sid = VJ_GLOBAL_PTR(const uint32_t, a.seq_ids)[m];
    const uint32_t lane = threadIdx.x & 63u, kv = (a.q_head0 + h) >> 3;
    const float* q = VJ_GLOBAL_PTR(const float, a.q_gate) + row * 512u + lane;
    const uint16_t* keys = VJ_GLOBAL_PTR(const uint16_t, a.k_cache) + uint64_t(sid) * a.max_seq * 512u + kv * 256u + lane;
    float* scores = VJ_GLOBAL_PTR(float, ka.scores) + row * kDenseScoreStride;
    float query[4];
#pragma unroll
    for (uint32_t j = 0; j < 4; ++j) query[j] = q[j * 64u];
#pragma unroll 1
    for (uint32_t i = first; i < n; i += kDenseScoreGroups * 4u * Width) {
        float dot[Width][4];
        const uint32_t block = Width == 4 ? R.token(i) : 0u;
#pragma unroll
        for (uint32_t u = 0; u < Width; ++u) {
            const uint32_t p = Width == 4 ? block + (i + u < n ? u : 0u) : R.token(i + u < n ? i + u : i);
#pragma unroll
            for (uint32_t j = 0; j < 4; ++j) dot[u][j] = query[j] * f16_bits_to_f32(keys[p * 512u + j * 64u]);
        }
#pragma unroll
        for (uint32_t u = 0; u < Width; ++u) {
            vjred::sum<4>(dot[u], 64u, lane);
            const float v0 = dot[u][0], v1 = vjred::lane_xor<1>(v0);
            const float v2 = vjred::lane_xor<2>(v0), v3 = vjred::lane_xor<2>(v1);
            if (!lane && i + u < n) scores[i + u] = (v0 + v1 + v2 + v3) * .0625f;
        }
    }
}
extern "C" __global__ __launch_bounds__(256) void vj_q4_attn_scores(const AttnSplitKA ka) { attn_scores_impl(ka); }
extern "C" __global__ __launch_bounds__(256) Q4_SIX_WAVES void vj_q4_scores_six(const AttnSplitKA ka) { attn_scores_impl(ka); }

extern "C" __global__ __launch_bounds__(256) Q4_SIX_WAVES void vj_q4_sparse_scores(const AttnSplitKA ka) { attn_scores_impl<4>(ka); }

// Each group processes P adjacent logical parts per channel, sharing the
// score maximum and completion atomic. Keep the 32 separate partials and
// their original FMA order even when fewer groups are launched.
template<uint32_t P, bool Ahead = false, bool Pairs = false, bool Strided = false>
__device__ __forceinline__ void attn_values_impl(const AttnSplitKA& ka) {
    __shared__ float s_w[4];
    __shared__ uint32_t s_last;
    const auto& a = ka.attn;
    const uint32_t tid = threadIdx.x, m = blockIdx.y, h = blockIdx.x, z = blockIdx.z, row = m * a.q_heads + h;
    const AttnRow R = attn_row(a, m);
    const uint32_t n = R.n;
    if (z * P * 4u >= n) return;
    const uint32_t need = (n + 3u) >> 2, parts = need < kAttnParts ? need : kAttnParts;
    const float* scores = VJ_GLOBAL_PTR(const float, ka.scores) + row * kDenseScoreStride;
    const uint32_t sid = VJ_GLOBAL_PTR(const uint32_t, a.seq_ids)[m];
    const uint16_t* values = VJ_GLOBAL_PTR(const uint16_t, a.v_cache) + uint64_t(sid) * a.max_seq * 512u + ((a.q_head0 + h) >> 3) * 256u + tid;
    // The first four values and their scores do not depend on the maximum.
    float sv[4], vv[4];
    if constexpr (Ahead) {
        static_assert(P == 1);
#pragma unroll
        for (uint32_t u = 0; u < 4; ++u) {
            const uint32_t i = z * 4u, k = i + u < n ? i + u : i;
            sv[u] = scores[k];
            vv[u] = f16_bits_to_f32(values[R.token(k) * 512u]);
        }
        Q4_SCHED_BARRIER();
    }
    float mx = -3.40282347e+38f;
#pragma unroll 1
    for (uint32_t i = tid; i < n; i += 256u) mx = fmaxf(mx, scores[i]);
    mx = vjred::max32_dpp(mx);
    mx = fmaxf(mx, __shfl_xor(mx, 32, 64));
    if ((tid & 63u) == 0u) s_w[tid >> 6] = mx;
    __syncthreads();
    mx = fmaxf(fmaxf(s_w[0], s_w[1]), fmaxf(s_w[2], s_w[3]));

    float accum[P] = {};
    if constexpr (Ahead) {
#pragma unroll
        for (uint32_t u = 0; u < 4; ++u)
            accum[0] = fmaf(z*4u + u < n ? expf(sv[u] - mx) : 0.f, vv[u], accum[0]);
    }
#pragma unroll 1
    for (uint32_t base = z * P * 4u + (Ahead ? 4u * kAttnParts : 0u); base < n; base += 4u * kAttnParts) {
      if constexpr (Strided) {
        // For one to three rows keep all 32 groups. Pair two visits of
        // the same part instead of halving the grid. Preserve FMA order.
        static_assert(P == 1 && !Ahead);
        constexpr uint32_t stride = 4u*kAttnParts;
        if (base + stride + 4u <= n) {
            float s[8], v[8];
#pragma unroll
            for (uint32_t j = 0; j < 2; ++j) {
                const uint32_t i = base + j*stride, token = R.token(i);
#pragma unroll
                for (uint32_t u = 0; u < 4; ++u) {
                    s[j*4+u] = scores[i+u];
                    v[j*4+u] = f16_bits_to_f32(values[(token+u)*512u]);
                }
            }
            Q4_SCHED_BARRIER();
#pragma unroll
            for (uint32_t u = 0; u < 8; ++u)
                accum[0] = fmaf(expf(s[u]-mx), v[u], accum[0]);
            base += stride;
            continue;
        }
      }
      if constexpr (Pairs) {
        static_assert(P % 2 == 0);
        // A complete aligned quartet always maps to contiguous cache rows,
        // even in sparse attention. Request two quartets before consuming either.
        if (base + P*4u <= n) {
#pragma unroll
            for (uint32_t p = 0; p < P; p += 2) {
                float s[8], v[8];
#pragma unroll
                for (uint32_t j = 0; j < 2; ++j) {
                    const uint32_t i = base + (p+j)*4u, token = R.token(i);
#pragma unroll
                    for (uint32_t u = 0; u < 4; ++u) {
                        s[j*4+u] = scores[i+u];
                        v[j*4+u] = f16_bits_to_f32(values[(token+u)*512u]);
                    }
                }
                Q4_SCHED_BARRIER();
#pragma unroll
                for (uint32_t u = 0; u < 8; ++u)
                    accum[p+u/4] = fmaf(expf(s[u]-mx), v[u], accum[p+u/4]);
            }
            continue;
        }
      }
#pragma unroll
      for (uint32_t p = 0; p < P; ++p) {
        const uint32_t i = base + p * 4u;
        if (P > 1 && i >= n) break;
        float s[4], v[4];
#pragma unroll
        for (uint32_t u = 0; u < 4u; ++u) {
            const uint32_t k = i + u < n ? i + u : i;
            s[u] = scores[k];
            v[u] = f16_bits_to_f32(values[R.token(k) * 512u]);
        }
#pragma unroll
        for (uint32_t u = 0; u < 4u; ++u) accum[p] = fmaf(i + u < n ? expf(s[u] - mx) : 0.0f, v[u], accum[p]);
      }
    }
    float* part = VJ_GLOBAL_PTR(float, ka.partial) + uint64_t(row) * kAttnParts * 256u + tid;
#pragma unroll
    for (uint32_t p = 0; p < P; ++p) part[(z * P + p) * 256u] = accum[p];
    __threadfence();
    __syncthreads();
    if (tid == 0u) {
        uint32_t* cnt = VJ_GLOBAL_PTR(uint32_t, ka.done) + row;
        const uint32_t done = __atomic_fetch_add(cnt, 1u, __ATOMIC_ACQ_REL) + 1u;
        s_last = done == (parts + P - 1u) / P ? 1u : 0u;
        if (s_last) *cnt = 0u;
    }
    __syncthreads();
    if (!s_last) return;

    float sum = 0.0f;
#pragma unroll 1
    for (uint32_t i = tid; i < n; i += 256u) sum += expf(scores[i] - mx);
    sum = vjred::sum64_dpp(sum);
    if ((tid & 63u) == 0u) s_w[tid >> 6] = sum;
    __syncthreads();
    sum = s_w[0] + s_w[1] + s_w[2] + s_w[3];
    float acc = 0.0f;
#pragma unroll 4
    for (uint32_t p = 0; p < parts; ++p) {
#ifdef Q4_EMU
        acc += part[p * 256u];
#else
        acc += __builtin_bit_cast(float, __atomic_load_n(reinterpret_cast<const uint32_t*>(part + p * 256u), __ATOMIC_RELAXED));  // written by other groups: past the L1 cache
#endif
    }
    const float gate = VJ_GLOBAL_PTR(const float, a.q_gate)[row * 512u + 256u + tid];
    const uint32_t out = row * 256u + tid;
    quant32_halfwave((acc / sum) * sigmoid_dev(gate), VJ_GLOBAL_PTR(int8_t, a.out_xq) + out,
                     (tid & 31u) ? nullptr : VJ_GLOBAL_PTR(float, a.out_xd) + (out >> 5),
                     (tid & 31u) ? nullptr : VJ_GLOBAL_PTR(int32_t, a.out_xs) + (out >> 5));
}

extern "C" __global__ __launch_bounds__(256) Q4_SIX_WAVES void vj_q4_sparse_values(const AttnSplitKA ka) { attn_values_impl<1, false, false, true>(ka); }

// Double the four-row grid without changing any of the 32 ordered sums.
extern "C" __global__ __launch_bounds__(256) void vj_q4_values_check(const AttnSplitKA ka) { attn_values_impl<2, false, true>(ka); }
extern "C" __global__ __launch_bounds__(256) void vj_q4_values_pairs(const AttnSplitKA ka) { attn_values_impl<4, false, true>(ka); }
extern "C" __global__ __launch_bounds__(256) void vj_q4_values_first(const AttnSplitKA ka) { attn_values_impl<1, true>(ka); }
extern "C" __global__ __launch_bounds__(256) Q4_SIX_WAVES void vj_q4_values_six(const AttnSplitKA ka) {
    if (ka.attn.M >= 4u) attn_values_impl<4>(ka);
    else attn_values_impl<1>(ka);
}
extern "C" __global__ __launch_bounds__(256) void vj_q4_attn_values(const AttnSplitKA ka) {
    if (ka.attn.M >= 4u) attn_values_impl<4>(ka);
    else attn_values_impl<1>(ka);
}

// ---------------------------------------------------------------------------
// Attention for many rows: query heads that share a K/V head also share every read of it.
// Three launches: scores, weights (maximum, exp, sum once per head), values. Every float operation keeps the order of
// attn_scores_impl / attn_values_impl, so the bits are the same.
// ---------------------------------------------------------------------------
struct HeadSet { uint32_t first, count; };
// Set s of up to H local query heads of one K/V head. Host side: q4_head_sets().
template<uint32_t H>
__device__ __forceinline__ HeadSet head_set(const FullAttnKA& a, uint32_t s) {
    const uint32_t room = 8u - (a.q_head0 & 7u), low = a.q_heads < room ? a.q_heads : room, sets = (low + H - 1u) / H;
    const uint32_t first = s < sets ? s * H : low + (s - sets) * H, end = s < sets ? low : a.q_heads;
    return {first, first >= end ? 0u : end - first < H ? end - first : H};
}

// Grid (sets, M, a.pad0). One wave takes 4 neighbouring keys and all 256 channels.
template<uint32_t H>
__device__ __forceinline__ void shared_scores_impl(const AttnSplitKA& ka) {
    const auto& a = ka.attn;
    const uint32_t m = blockIdx.y, lane = threadIdx.x & 63u;
    const HeadSet hs = head_set<H>(a, blockIdx.x);
    const AttnRow R = attn_row(a, m);
    const uint32_t n = R.n, first = (blockIdx.z * 4u + Q4_UNIFORM(threadIdx.x >> 6)) * 4u;
    if (first >= n || !hs.count) return;
    const uint32_t row = m * a.q_heads + hs.first, sid = VJ_GLOBAL_PTR(const uint32_t, a.seq_ids)[m];
    const float* q = VJ_GLOBAL_PTR(const float, a.q_gate) + row * 512u + lane;
    const uint16_t* keys = VJ_GLOBAL_PTR(const uint16_t, a.k_cache) + uint64_t(sid) * a.max_seq * 512u + ((a.q_head0 + hs.first) >> 3) * 256u + lane;
    float* scores = VJ_GLOBAL_PTR(float, ka.scores) + row * kDenseScoreStride;
    float query[H][4];
#pragma unroll
    for (uint32_t h = 0; h < H; ++h)
#pragma unroll
        for (uint32_t j = 0; j < 4; ++j) query[h][j] = h < hs.count ? q[h * 512u + j * 64u] : 0.f;
#pragma unroll 1
    for (uint32_t i = first; i < n; i += a.pad0 * 16u) {
        const uint32_t block = R.token(i);
        uint16_t k[4][4];
#pragma unroll
        for (uint32_t u = 0; u < 4; ++u)
#pragma unroll
            for (uint32_t j = 0; j < 4; ++j) k[u][j] = keys[(block + (i + u < n ? u : 0u)) * 512u + j * 64u];
        Q4_SCHED_BARRIER();
#pragma unroll
        for (uint32_t h = 0; h < H; ++h) {
            if (h >= hs.count) break;
#pragma unroll
            for (uint32_t u = 0; u < 4; u += 2) {
                float dot[8];
#pragma unroll
                for (uint32_t j = 0; j < 8; ++j) dot[j] = query[h][j & 3u] * f16_bits_to_f32(k[u + (j >> 2)][j & 3u]);
                vjred::sum<8>(dot, 64u, lane);
                const float v0 = dot[0], v1 = vjred::lane_xor<1>(v0);
                const float v2 = vjred::lane_xor<2>(v0), v3 = vjred::lane_xor<2>(v1);
                const uint32_t t = i + u + (lane >> 2);
                if (!(lane & ~4u) && t < n) scores[h * kDenseScoreStride + t] = (v0 + v1 + v2 + v3) * .0625f;
            }
        }
    }
}
extern "C" __global__ __launch_bounds__(256) void vj_q4_shared_scores(const AttnSplitKA ka) { shared_scores_impl<3>(ka); }
extern "C" __global__ __launch_bounds__(256) void vj_q4_shared_scores2(const AttnSplitKA ka) { shared_scores_impl<2>(ka); }

// Grid (q_heads, M). scores[i] becomes exp(scores[i] - max), 0 behind the end; the sum goes to ka.partial[row].
extern "C" __global__ __launch_bounds__(256) void vj_q4_attn_weights(const AttnSplitKA ka) {
    __shared__ float s_w[4];
    const uint32_t tid = threadIdx.x, m = blockIdx.y, row = m * ka.attn.q_heads + blockIdx.x;
    const uint32_t n = attn_row(ka.attn, m).n;
    float* scores = VJ_GLOBAL_PTR(float, ka.scores) + row * kDenseScoreStride;
    float mx = -3.40282347e+38f;
#pragma unroll 4
    for (uint32_t i = tid; i < n; i += 256u) mx = fmaxf(mx, scores[i]);
    mx = vjred::max32_dpp(mx);
    mx = fmaxf(mx, __shfl_xor(mx, 32, 64));
    if ((tid & 63u) == 0u) s_w[tid >> 6] = mx;
    __syncthreads();
    mx = fmaxf(fmaxf(s_w[0], s_w[1]), fmaxf(s_w[2], s_w[3]));
    __syncthreads();
    float sum = 0.f;
#pragma unroll 4
    for (uint32_t i = tid; i < n; i += 256u) {
        const float e = expf(scores[i] - mx);
        scores[i] = e;
        sum += e;
    }
    if (tid >= (n & 255u) && tid < ((n + 3u) & ~3u) - (n & ~255u)) scores[(n & ~255u) + tid] = 0.f;  // up to 3 unused places of the last four
    sum = vjred::sum64_dpp(sum);
    if ((tid & 63u) == 0u) s_w[tid >> 6] = sum;
    __syncthreads();
    if (tid == 0u) VJ_GLOBAL_PTR(float, ka.partial)[row] = s_w[0] + s_w[1] + s_w[2] + s_w[3];
}

// ---------------------------------------------------------------------------
// Compressed cache: 8-bit keys and index keys, 4-bit values (layout: kPackKey, kPackValue, kPackIdx). One set of kernels for all row counts.
// ---------------------------------------------------------------------------
__device__ __forceinline__ int32_t pack_code(float v, float scale, float lo, float hi) {
    return scale == 0.0f ? 0 : static_cast<int32_t>(fminf(fmaxf(rintf(v / scale), lo), hi));
}
// Stores 64 * waves channels as int8 with one scale. s_w: one word per wave.
__device__ __forceinline__ void pack_key(uint8_t* dst, float v, float* s_w, uint32_t waves, uint32_t tid) {
    float top = vjred::max32_dpp(fabsf(v));
    top = fmaxf(top, __shfl_xor(top, 32, 64));
    __syncthreads();
    if (!(tid & 63u)) s_w[tid >> 6] = top;
    __syncthreads();
    top = 0.0f;
#pragma unroll 1
    for (uint32_t w = 0; w < waves; ++w) top = fmaxf(top, s_w[w]);
    const uint16_t bits = f32_to_f16_bits(top * (1.0f / 127.0f));
    reinterpret_cast<int8_t*>(dst)[tid] = int8_t(pack_code(v, f16_bits_to_f32(bits), -127.0f, 127.0f));
    if (!tid) *reinterpret_cast<uint16_t*>(dst + 64u * waves) = bits;
}
__device__ __forceinline__ void pack_value(uint8_t* dst, float v, uint32_t tid) {
    const float up = vjred::max32_dpp(v), down = vjred::max32_dpp(-v);
    const uint16_t bits = f32_to_f16_bits((up >= down ? up : -down) * -0.125f);  // the largest value becomes -8
    const uint32_t code = uint32_t(pack_code(v, f16_bits_to_f32(bits), -8.0f, 7.0f)) & 15u;
    const uint32_t odd = uint32_t(__shfl_xor(int(code), 1, 64));
    if (!(tid & 1u)) dst[tid >> 1] = uint8_t(code | odd << 4);
    if (!(tid & 31u)) reinterpret_cast<uint16_t*>(dst + 128u)[tid >> 5] = bits;
}
// Closes a block of 4 positions, after vj_q4_query_packed has stored the raw keys. Grid (M).
extern "C" __global__ __launch_bounds__(128) void vj_q4_pool_packed(const FullPrepKA a) {
    __shared__ float s_v[128], s_w[4];
    const uint32_t m = blockIdx.x, tid = threadIdx.x;
    if (m >= a.M) return;
    const uint32_t sid = VJ_GLOBAL_PTR(const uint32_t, a.seq_ids)[m], pos = VJ_GLOBAL_PTR(const uint32_t, a.positions)[m];
    if (((pos + 1u) & 3u) != 0u) return;
    const uint32_t b = pos >> 2, p0 = b << 2;
    const uint16_t* raw = VJ_GLOBAL_PTR(const uint16_t, a.idx_k_raw) + (sid * kRawRing + (p0 & (kRawRing - 1u))) * 128u;
    const float mean = 0.25f * (f16_bits_to_f32(raw[tid]) + f16_bits_to_f32(raw[128u + tid]) + f16_bits_to_f32(raw[256u + tid]) + f16_bits_to_f32(raw[384u + tid]));
    const float ss = vjred::sum64_dpp(mean * mean);
    if ((tid & 63u) == 0u) s_w[tid >> 6] = ss;
    __syncthreads();
    s_v[tid] = mean * rsqrtf((s_w[0] + s_w[1]) * (1.0f / 128.0f) + a.eps) * VJ_GLOBAL_PTR(const float, a.idx_k_norm)[tid];
    __syncthreads();
    rope64_lds(s_v, tid, p0);
    __syncthreads();
    pack_key(VJ_GLOBAL_PTR(uint8_t, a.idx_k_pool) + (uint64_t(sid) * (a.max_seq >> 2) + b) * kPackIdx, s_v[tid], s_w, 2u, tid);
}
// Keys and values. Grid (kv_n, M).
extern "C" __global__ __launch_bounds__(256) void vj_q4_kv_packed(const FullPrepKA a) {
    __shared__ float s_v[256], s_w[4];
    const uint32_t tid = threadIdx.x, hkv = blockIdx.x, m = blockIdx.y;
    if (m >= a.M) return;
    const uint32_t sid = VJ_GLOBAL_PTR(const uint32_t, a.seq_ids)[m], pos = VJ_GLOBAL_PTR(const uint32_t, a.positions)[m];
    const uint32_t in = (m * a.kv_n + hkv) * 256u + tid;
    const float k = VJ_GLOBAL_PTR(const float, a.k_in)[in], v = VJ_GLOBAL_PTR(const float, a.v_in)[in];
    // Keep RoPE at the absolute position: only the consumer storage address wraps.
    const uint32_t ring = a.pad0;
    const uint32_t slot = ring && pos>=1024u ? 1024u+(pos-1024u)%ring : pos;
    const uint64_t at = (uint64_t(sid) * (ring?1024u+ring:a.max_seq) + slot) * a.kv_n + hkv;
    pack_value(VJ_GLOBAL_PTR(uint8_t, a.v_cache) + at * kPackValue, v, tid);
    const float ss = vjred::sum64_dpp(k * k);
    if ((tid & 63u) == 0u) s_w[tid >> 6] = ss;
    __syncthreads();
    s_v[tid] = k * rsqrtf((s_w[0] + s_w[1] + s_w[2] + s_w[3]) * (1.0f / 256.0f) + a.eps) * VJ_GLOBAL_PTR(const float, a.k_norm)[tid];
    __syncthreads();
    rope64_lds(s_v, tid, pos);
    __syncthreads();
    pack_key(VJ_GLOBAL_PTR(uint8_t, a.k_cache) + at * kPackKey, s_v[tid], s_w, 4u, tid);
}
// Q, index Q and the raw index key. Grid (q_heads + 5, M).
extern "C" __global__ __launch_bounds__(256) void vj_q4_query_packed(const FullPrepKA a) {
    __shared__ float s_v[256], s_w[4];
    const uint32_t tid = threadIdx.x, bx = blockIdx.x, m = blockIdx.y;
    if (m >= a.M) return;
    const uint32_t sid = VJ_GLOBAL_PTR(const uint32_t, a.seq_ids)[m], pos = VJ_GLOBAL_PTR(const uint32_t, a.positions)[m];
    if (bx == a.q_heads + kIdxQHeads) {
        if (tid >= 128u) return;
        const float raw = (VJ_GLOBAL_PTR(const float, a.idx_qk) + m * 640u + 512u)[tid];
        VJ_GLOBAL_PTR(uint16_t, a.idx_k_raw)[(sid * kRawRing + (pos & (kRawRing - 1u))) * 128u + tid] = f32_to_f16_bits(raw);
        return;
    }
    const bool full = bx < a.q_heads;
    const uint32_t dim = full ? 256u : 128u;
    float* q = full ? VJ_GLOBAL_PTR(float, a.q_gate) + (m * a.q_heads + bx) * 512u : VJ_GLOBAL_PTR(float, a.idx_qk) + m * 640u + (bx - a.q_heads) * 128u;
    const float* norm = full ? VJ_GLOBAL_PTR(const float, a.q_norm) : VJ_GLOBAL_PTR(const float, a.idx_q_norm);
    const float v = tid < dim ? q[tid] : 0.0f;
    const float ss = vjred::sum64_dpp(v * v);
    if ((tid & 63u) == 0u) s_w[tid >> 6] = ss;
    __syncthreads();
    const float sum = full ? s_w[0] + s_w[1] + s_w[2] + s_w[3] : s_w[0] + s_w[1];
    if (tid < dim) s_v[tid] = v * rsqrtf(sum * (full ? 1.0f / 256.0f : 1.0f / 128.0f) + a.eps) * norm[tid];
    __syncthreads();
    rope64_lds(s_v, tid, pos);
    __syncthreads();
    if (tid < dim) q[tid] = s_v[tid];
}

// Index scan: scores of all closed blocks. A half wave takes one block, 4 neighbouring channels per lane.
// Grid (blocks / 64, M), four waves with 16 blocks each.
extern "C" __global__ __launch_bounds__(256) Q4_SIX_WAVES void vj_q4_blocks_packed(const AttnSplitKA ka) {
    constexpr uint32_t U = 4;  // blocks per half wave and round
    const auto& a = ka.attn;
    const uint32_t m = blockIdx.y, lane = threadIdx.x & 63u, w = lane & 31u;
    const uint32_t nb = (VJ_GLOBAL_PTR(const uint32_t, a.positions)[m] + 1u) >> 2, first = blockIdx.x * 64u + Q4_UNIFORM(threadIdx.x >> 6) * 16u;
    if (nb <= (a.idx_budget >> 2) || first >= nb) return;
    const uint32_t sid = VJ_GLOBAL_PTR(const uint32_t, a.seq_ids)[m];
    const uint32_t* pool = VJ_GLOBAL_PTR(const uint32_t, a.idx_k_pool) + (uint64_t(sid) * (a.max_seq >> 2)) * (kPackIdx / 4u);
    const float* iq = VJ_GLOBAL_PTR(const float, a.idx_qk) + m * 640u + w * 4u;
    float* out = VJ_GLOBAL_PTR(float, ka.partial) + m * kQsaMaxBlocks;
    float q[4][4];
#pragma unroll
    for (uint32_t h = 0; h < 4; ++h)
#pragma unroll
        for (uint32_t j = 0; j < 4; ++j) q[h][j] = iq[h * 128u + j];
#pragma unroll 1
    for (uint32_t i = 0; i < 16u; i += 2u * U) {
        const uint32_t b = first + i + (lane >> 5) * U;
        uint32_t k[U];
#pragma unroll
        for (uint32_t u = 0; u < U; ++u) k[u] = b + u < nb ? pool[(b + u) * (kPackIdx / 4u) + w] : 0u;
        Q4_SCHED_BARRIER();
        float dot[16];
#pragma unroll
        for (uint32_t u = 0; u < U; ++u)
#pragma unroll
            for (uint32_t h = 0; h < 4; ++h) {
                float d = q[h][0] * float(int8_t(k[u]));
                d = fmaf(q[h][1], float(int8_t(k[u] >> 8)), d);
                d = fmaf(q[h][2], float(int8_t(k[u] >> 16)), d);
                dot[u * 4u + h] = fmaf(q[h][3], float(int32_t(k[u]) >> 24), d);
            }
        vjred::sum<16>(dot, 32u, lane);
        const float v0 = fmaxf(dot[0], 0.0f), v1 = vjred::lane_xor<1>(v0), v2 = vjred::lane_xor<2>(v0), v3 = vjred::lane_xor<2>(v1);
        const uint32_t at = b + ((lane & 15u) >> 2);
        if (!(lane & 19u) && at < nb) out[at] = (v0 + v1 + v2 + v3) * (f16_bits_to_f32(uint16_t(pool[at * (kPackIdx / 4u) + 32u])) * 0.0883883476f);
    }
}

// As shared_scores_impl: one wave takes 4 neighbouring keys, here 4 neighbouring channels per lane.
template<uint32_t H>
__device__ __forceinline__ void packed_scores_impl(const AttnSplitKA& ka) {
    const auto& a = ka.attn;
    const uint32_t m = blockIdx.y, lane = threadIdx.x & 63u;
    const HeadSet hs = head_set<H>(a, blockIdx.x);
    const AttnRow R = attn_row(a, m);
    const uint32_t n = R.n, first = (blockIdx.z * 4u + Q4_UNIFORM(threadIdx.x >> 6)) * 4u;
    if (first >= n || !hs.count) return;
    const uint32_t stride = a.kv_n * (kPackKey / 4u);
    const uint32_t row = m * a.q_heads + hs.first, sid = VJ_GLOBAL_PTR(const uint32_t, a.seq_ids)[m];
    const float* q = VJ_GLOBAL_PTR(const float, a.q_gate) + row * 512u + lane * 4u;
    const uint32_t* keys = VJ_GLOBAL_PTR(const uint32_t, a.k_cache) + uint64_t(sid) * a.max_seq * stride + (((a.q_head0 + hs.first) >> 3) - a.kv0) * (kPackKey / 4u);
    float* scores = VJ_GLOBAL_PTR(float, ka.scores) + row * kDenseScoreStride;
    float query[H][4];
#pragma unroll
    for (uint32_t h = 0; h < H; ++h)
#pragma unroll
        for (uint32_t j = 0; j < 4; ++j) query[h][j] = h < hs.count ? q[h * 512u + j] : 0.f;
#pragma unroll 1
    for (uint32_t i = first; i < n; i += a.pad0 * 16u) {
        const uint32_t block = R.token(i), mine = i + (lane & 3u) < n ? lane & 3u : 0u;
        uint32_t k[4];
#pragma unroll
        for (uint32_t u = 0; u < 4; ++u) k[u] = keys[(block + (i + u < n ? u : 0u)) * stride + lane];
        const uint32_t scale = keys[(block + mine) * stride + 64u];
        Q4_SCHED_BARRIER();
#pragma unroll
        for (uint32_t h = 0; h < H; ++h) {
            if (h >= hs.count) break;
            float dot[4];
#pragma unroll
            for (uint32_t u = 0; u < 4; ++u) {
                float d = query[h][0] * float(int8_t(k[u]));
                d = fmaf(query[h][1], float(int8_t(k[u] >> 8)), d);
                d = fmaf(query[h][2], float(int8_t(k[u] >> 16)), d);
                dot[u] = fmaf(query[h][3], float(int32_t(k[u]) >> 24), d);
            }
            vjred::sum<4>(dot, 64u, lane);
            if (lane < 4u && i + lane < n) scores[h * kDenseScoreStride + i + lane] = dot[0] * (f16_bits_to_f32(uint16_t(scale)) * .0625f);
        }
    }
}
extern "C" __global__ __launch_bounds__(256) void vj_q4_scores_packed(const AttnSplitKA ka) { packed_scores_impl<3>(ka); }

// Grid (4 * sets, M). G waves own the same 64 channels and P = kAttnParts / G partial sums each; the running total passes
// from wave to wave in local memory, in the order of the parts.
template<uint32_t H, uint32_t G, bool Packed = false>
__device__ __forceinline__ void shared_values_impl(const AttnSplitKA& ka) {
    constexpr uint32_t P = kAttnParts / G, stride = 4u * kAttnParts;
    __shared__ float s_total[H][64];
    const auto& a = ka.attn;
    const uint32_t m = blockIdx.y, lane = threadIdx.x & 63u, w = Q4_UNIFORM(threadIdx.x >> 6), c = (blockIdx.x & 3u) * 64u + lane;
    const HeadSet hs = head_set<H>(a, blockIdx.x >> 2);
    if (!hs.count) return;
    const AttnRow R = attn_row(a, m);
    const uint32_t n = R.n, row = m * a.q_heads + hs.first, sid = VJ_GLOBAL_PTR(const uint32_t, a.seq_ids)[m];
    const uint16_t* values = VJ_GLOBAL_PTR(const uint16_t, a.v_cache) + uint64_t(sid) * a.max_seq * 512u + ((a.q_head0 + hs.first) >> 3) * 256u + c;
    const uint8_t* packed = VJ_GLOBAL_PTR(const uint8_t, a.v_cache) + (uint64_t(sid) * a.max_seq * a.kv_n + ((a.q_head0 + hs.first) >> 3) - a.kv0) * kPackValue;
    // Value of channel c at a position, from either cache.
    const auto load = [&](uint32_t t) -> uint32_t {
        if constexpr (!Packed) return values[t * 512u];
        const uint8_t* p = packed + t * a.kv_n * kPackValue;
        return uint32_t(p[c >> 1]) << 16 | reinterpret_cast<const uint16_t*>(p + 128u)[c >> 5];
    };
    const auto value = [&](uint32_t v) -> float {
        if constexpr (!Packed) return f16_bits_to_f32(uint16_t(v));
        return float(int32_t(v << (c & 1u ? 8u : 12u)) >> 28) * f16_bits_to_f32(uint16_t(v));
    };
    const float* weights = VJ_GLOBAL_PTR(const float, ka.scores) + row * kDenseScoreStride;
    float part[P][H];
#pragma unroll
    for (uint32_t p = 0; p < P; ++p) {
#pragma unroll
        for (uint32_t h = 0; h < H; ++h) part[p][h] = 0.f;
#pragma unroll 1
        for (uint32_t i = (w * P + p) * 4u; i < n; i += 2u * stride) {
            const bool two = i + stride < n;
            const uint32_t t0 = R.token(i), t1 = two ? R.token(i + stride) : t0;
            const uint32_t left0 = n - i, left1 = two ? n - i - stride : 0u;
            uint32_t v[8];
#pragma unroll
            for (uint32_t u = 0; u < 4; ++u) {
                v[u] = load(t0 + (u < left0 ? u : 0u));
                v[4u + u] = load(t1 + (u < left1 ? u : 0u));
            }
#pragma unroll
            for (uint32_t h = 0; h < H; ++h) {
                if (h >= hs.count) break;
                const float* e = weights + h * kDenseScoreStride + i;
                const float e0 = e[0], e1 = e[1], e2 = e[2], e3 = e[3];
                float x = part[p][h];
                x = fmaf(e0, value(v[0]), x);
                x = fmaf(e1, value(v[1]), x);
                x = fmaf(e2, value(v[2]), x);
                x = fmaf(e3, value(v[3]), x);
                if (two) {
                    const float f0 = e[stride], f1 = e[stride + 1u], f2 = e[stride + 2u], f3 = e[stride + 3u];
                    x = fmaf(f0, value(v[4]), x);
                    x = fmaf(f1, value(v[5]), x);
                    x = fmaf(f2, value(v[6]), x);
                    x = fmaf(f3, value(v[7]), x);
                }
                part[p][h] = x;
            }
        }
    }
#pragma unroll 1
    for (uint32_t g = 0; g < G; ++g) {
        if (w == g) {
#pragma unroll
            for (uint32_t h = 0; h < H; ++h) {
                float x = g ? s_total[h][lane] : 0.f;
#pragma unroll
                for (uint32_t p = 0; p < P; ++p) x += part[p][h];
                s_total[h][lane] = x;
            }
        }
        __syncthreads();
    }
    if (w >= H || w >= hs.count) return;  // G >= H: every head gets its own wave for the last part
    const uint32_t r = row + w, out = r * 256u + c;
    const float gate = VJ_GLOBAL_PTR(const float, a.q_gate)[r * 512u + 256u + c];
    quant32_halfwave((s_total[w][lane] / VJ_GLOBAL_PTR(const float, ka.partial)[r]) * sigmoid_dev(gate), VJ_GLOBAL_PTR(int8_t, a.out_xq) + out,
                     (lane & 31u) ? nullptr : VJ_GLOBAL_PTR(float, a.out_xd) + (out >> 5),
                     (lane & 31u) ? nullptr : VJ_GLOBAL_PTR(int32_t, a.out_xs) + (out >> 5));
}
extern "C" __global__ __launch_bounds__(512) void vj_q4_shared_values3(const AttnSplitKA ka) { shared_values_impl<3, 8>(ka); }
extern "C" __global__ __launch_bounds__(1024) void vj_q4_shared_values8(const AttnSplitKA ka) { shared_values_impl<8, 16>(ka); }
extern "C" __global__ __launch_bounds__(1024) void vj_q4_values_packed(const AttnSplitKA ka) { shared_values_impl<8, 16, true>(ka); }

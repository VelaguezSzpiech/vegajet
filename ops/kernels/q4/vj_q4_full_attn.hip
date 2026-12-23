// SPDX-License-Identifier: AGPL-3.0-only
// Qwen4-35B-A3B Full Attention + QSA Block-Sparse Indexer kernels for gfx906:
//   1. vj_q4_full_prep: Q/K RMSNorm + partial NeoX RoPE (64 dims, theta=1e7) + fp16 KV store + Indexer Q norm/RoPE + K_raw store.
//   2. vj_q4_idx_pool:  Pool newly completed 4-token blocks (mean -> RMSNorm -> RoPE(4*b) -> fp16 idx_k_pool).
//   3. vj_q4_qsa_score: Score pooled blocks with 4 ReLU-rectified indexer heads & select top-512 blocks when pos+1 > budget+3.
//   4. vj_q4_full_attn: Online Flash-style GQA (dense causal or sparse over top_blocks + tail) + sigmoid(gate) + Q8/xs quantize.
#include "ops/kernels/q4/q4_dev.hiph"

using namespace vegajet::q4;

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

}  // namespace

// 1. Prep Q, K, V, Indexer Q, Indexer K_raw.
// Grid: (q_heads + 2 + 5, M), block: 256 threads:
//   bx in [0, q_heads)           : Q head h (dim 256) RMSNorm + RoPE in-place inside q_gate
//   bx in [q_heads, q_heads+2)   : KV head hkv (dim 256) K RMSNorm + RoPE -> fp16 k_cache, V -> fp16 v_cache
//   bx in [q_heads+2, q_heads+6) : Indexer Q head h (dim 128) RMSNorm + RoPE in-place inside idx_qk
//   bx == q_heads + 6            : Indexer K_raw (dim 128) -> fp16 idx_k_raw cache
template <bool FusePool>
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
                VJ_GLOBAL_PTR(uint16_t, a.idx_k_pool)[p_off + tid] = f32_to_f16_bits(s_v[tid]);
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(256) void vj_q4_full_prep(const FullPrepKA a) { full_prep_impl<false>(a); }
extern "C" __global__ __launch_bounds__(256) void vj_q4_full_prep_fused(const FullPrepKA a) { full_prep_impl<true>(a); }

// 2. Pool newly completed 4-token blocks (runs after full_prep barrier so raw K writes in same chunk are visible).
// Grid: (M), block: 128 threads. Only active when (pos + 1) % 4 == 0.
extern "C" __global__ __launch_bounds__(128) void vj_q4_idx_pool(const FullPrepKA a) {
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
    VJ_GLOBAL_PTR(uint16_t, a.idx_k_pool)[p_off + tid] = f32_to_f16_bits(s_v[tid]);
}

// 3. QSA block scoring + top-K selection (only needed for rows where n_blocks > max_blocks).
// Grid: (M), block: 256 threads. Threshold search over at most kQsaMaxBlocks blocks; ties go to the smaller block.
// The blocks are written in ascending order, so the attention adds in the same order every time.
extern "C" __global__ __launch_bounds__(256) void vj_q4_qsa_score(const FullAttnKA a) {
    __shared__ float s_iq[512];        // 4 heads x 128 = 2 KB
    __shared__ float s_scores[kQsaMaxBlocks];
    __shared__ uint32_t s_sel[kQsaMaxBlocks / 32u];  // one bit per chosen block, one word per thread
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
    const uint32_t nb = n_blocks < kQsaMaxBlocks ? n_blocks : kQsaMaxBlocks;  // the host refuses longer contexts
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
        for (uint32_t w = 0u; w < kQsaMaxBlocks / 32u; ++w) n += __builtin_popcount(s_sel[w]);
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
extern "C" __global__ __launch_bounds__(256) Q4_SIX_WAVES void vj_q4_qsa_select(const AttnSplitKA ka) {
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
    uint32_t greater = 0, equal = 0;
    for (uint32_t i = 0; i < 32 && t*32+i < nb; ++i) {
        const uint32_t v = __builtin_bit_cast(uint32_t, sc[t*32+i]);
        if (v > prefix) greater |= 1u << i;
        if (v == prefix) equal |= 1u << i;
    }
    uint32_t skip = qsa_scan(__builtin_popcount(equal), waves[4]);
    for (; equal && skip < rank; ++skip, equal &= equal-1u) greater |= equal & -equal;
    uint32_t at = qsa_scan(__builtin_popcount(greater), waves[5]);
    uint32_t* dst = VJ_GLOBAL_PTR(uint32_t, a.top_blocks) + m*k;
    for (; greater; greater &= greater-1u) dst[at++] = t*32u + __builtin_ctz(greater);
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

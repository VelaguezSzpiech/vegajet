// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

#include "vj_ds41_csa_common.hpp"
#include "vj_ds41_spec_abi.hpp"

#if defined(VJ_DS41_CSA_CPU_EMU)
#define VJ_CHAIN_INLINE inline
#else
#define VJ_CHAIN_INLINE __device__ __forceinline__
#endif

namespace vj_csa {
// Single-token D=512, window=128, FP8 specialization. The CPU replay calls
// the same per-lane load/rotate and encode/store; only the shuffle is emulated.
template<bool WriteBack = true>
VJ_CHAIN_INLINE float rope_ring_load(uint64_t row, uint64_t table, uint32_t pos, uint32_t tid, float (&x)[4]) {
    const uint32_t d = tid * 4u;
    csa_gf32* src = reinterpret_cast<csa_gf32*>(row);
#if defined(VJ_VERIFY_TREE) && !defined(VJ_DS41_CSA_CPU_EMU)
    tree_load_pairs(src + d, x);
#else
#pragma unroll
    for (uint32_t j = 0; j < 4u; ++j) x[j] = src[d + j];
#endif
    if (d >= 448u) {
        csa_gcf32* tab = reinterpret_cast<csa_gcf32*>(table);
#pragma unroll
        for (uint32_t j = 0; j < 4u; j += 2u) {
            float s, c;
            sincosf_local(static_cast<float>(pos) * tab[(d + j - 448u) >> 1u], &s, &c);
            rope_pair(x[j], x[j + 1u], c, s, 1, &x[j], &x[j + 1u]);
            if constexpr (WriteBack) {
                src[d + j] = x[j];
                src[d + j + 1u] = x[j + 1u];
            }
        }
    }
    float amax = 0.0f;
#pragma unroll
    for (uint32_t j = 0; j < 4u; ++j) {
        x[j] = bf16_round(x[j]);
        const float m = absf(x[j]);
        amax = m > amax ? m : amax;
    }
    return amax;
}

VJ_CHAIN_INLINE void rope_ring_store(uint64_t row, uint32_t tid, const float (&x)[4], float amax) {
    amax = amax > 1e-4f ? amax : 1e-4f;
    const uint32_t sb = f2u(amax * (1.0f / 448.0f));
    const int ce = int((sb >> 23) & 0xffu) - 127 + ((sb & 0x7fffffu) != 0u ? 1 : 0);
    const float inv = pow2i(-ce);
    uint32_t packed = 0;
#pragma unroll
    for (uint32_t j = 0; j < 4u; ++j) {
        float v = x[j] * inv;
        v = v > 448.0f ? 448.0f : (v < -448.0f ? -448.0f : v);
        packed |= uint32_t(e4m3_code_ring(e4m3_rne_ring(v))) << (8u * j);
    }
    csa_gu8* out = reinterpret_cast<csa_gu8*>(row);
    const uint32_t d = tid * 4u;
#if defined(VJ_DS41_CSA_CPU_EMU)
    // The test buffer is byte storage; don't type-pun a uint32_t into it.
    __builtin_memcpy(out + d, &packed, sizeof(packed));
#else
    *reinterpret_cast<csa_gu32*>(out + d) = packed;
#endif
    if ((tid & 7u) == 0u) out[512u + (tid >> 3u)] = uint8_t(ce + 127);
}

VJ_CHAIN_INLINE float attn_chain_ring_load(const vjds41spec::RopeRingFusedArgs& a, uint32_t tid, float (&x)[4]) {
    return rope_ring_load(a.rope.x[a.ring_task], a.rope.table[a.ring_task], a.start_pos, tid, x);
}

VJ_CHAIN_INLINE void attn_chain_ring_store(const vjds41spec::RopeRingFusedArgs& a, uint32_t tid, const float (&x)[4],
                                           float amax) {
    rope_ring_store(a.ring_dst + uint64_t(a.start_pos & 127u) * 528u, tid, x, amax);
}

VJ_CHAIN_INLINE void attn_chain_side_pair(const vjds41spec::RopeRingFusedArgs& a, uint32_t pair_index) {
    for (uint32_t t = 0; t < a.rope.n; ++t) {
        if (t == a.ring_task) continue;
        const uint32_t count = a.rope.rows[t] * 32u;
        if (pair_index >= count) { pair_index -= count; continue; }
        const uint32_t dim = a.rope.dim[t], pair = pair_index & 31u;
        csa_gf32* x = reinterpret_cast<csa_gf32*>(a.rope.x[t]) + size_t(pair_index >> 5) * dim + dim - 64u + 2u * pair;
        csa_gcf32* tab = reinterpret_cast<csa_gcf32*>(a.rope.table[t]);
        float s, c, even, odd;
        sincosf_local(static_cast<float>(a.rope.pos[t]) * tab[pair], &s, &c);
        rope_pair(x[0], x[1], c, s, a.rope.sign[t], &even, &odd);
        x[0] = even;
        x[1] = odd;
        return;
    }
}

#if defined(VJ_DS41_CSA_CPU_EMU)
inline void attn_chain_rope_ring(const vjds41spec::RopeRingFusedArgs& a) {
    uint32_t side_pairs = 0;
    for (uint32_t t = 0; t < a.rope.n; ++t)
        if (t != a.ring_task) side_pairs += a.rope.rows[t] * 32u;
    for (uint32_t i = 0; i < side_pairs; ++i) attn_chain_side_pair(a, i);
    for (uint32_t base = 0; base < 128u; base += 8u) {
        float x[8][4], amax[8], prev[8];
        for (uint32_t lane = 0; lane < 8u; ++lane) amax[lane] = attn_chain_ring_load(a, base + lane, x[lane]);
        for (uint32_t mask = 1; mask < 8u; mask <<= 1) {
            for (uint32_t lane = 0; lane < 8u; ++lane) prev[lane] = amax[lane];
            for (uint32_t lane = 0; lane < 8u; ++lane)
                if (prev[lane ^ mask] > prev[lane]) amax[lane] = prev[lane ^ mask];
        }
        for (uint32_t lane = 0; lane < 8u; ++lane) attn_chain_ring_store(a, base + lane, x[lane], amax[lane]);
    }
}
#else
// This partition shares no data with the projection WGs; no grid barrier.
VJ_CHAIN_INLINE void attn_chain_rope_ring(const vjds41spec::RopeRingFusedArgs& a, uint32_t wg, uint32_t wgs) {
    const uint32_t tid = threadIdx.x;
    if (wg + 1u != wgs) {
        attn_chain_side_pair(a, wg * blockDim.x + tid);
        return;
    }
    if (tid >= 128u) return;
    float x[4];
    float amax = attn_chain_ring_load(a, tid, x);
#pragma unroll
    for (uint32_t mask = 1; mask < 8u; mask <<= 1) {
        const float m = __shfl_xor(amax, mask, 64);
        amax = m > amax ? m : amax;
    }
    attn_chain_ring_store(a, tid, x, amax);
}
#endif
}  // namespace vj_csa

#undef VJ_CHAIN_INLINE

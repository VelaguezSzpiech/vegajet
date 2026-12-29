// SPDX-License-Identifier: AGPL-3.0-only
// Wave 3: Persistent Scalar-SRD Multi-Tile MUBUF MXFP4 MoE prefill kernels on gfx906 (MI50):
//   - Zero v_readfirstlane waterfall loops (expert, ntok, slot_base promoted to wave-uniform SGPRs)
//   - Zero empty WGs (fixed persistent grid: 240-360 WGs vs 40,076 WGs!)
//   - Multi-tile ActTile reuse (11x fewer LDS loads in moe_up, 6x fewer in moe_down!)
//   - DPP lane-move reductions (vj_wave_reduce.hiph, 0 ds_bpermute in 8-lane row sum!)
//   - Overlapped u_mix FP16 uint4 BAR0 push inside moe_up_p (hides 62 us PCIe push completely!)
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>

#include "ops/kernels/vj_wave_reduce.hiph"
#include "ops/kernels/m5n/m5n_dev.hiph"
#include "ops/kernels/m5n/vj_m5n_moe_prefill_abi.hpp"

namespace vegajet::m5n {

#define MOE_DEV __device__ __forceinline__

namespace {

using u32x4 = uint32_t __attribute__((ext_vector_type(4)));

MOE_DEV __amdgpu_buffer_rsrc_t mk_rsrc(const void* ptr) {
    return __builtin_amdgcn_make_buffer_rsrc(const_cast<void*>(ptr), static_cast<short>(0), 0x7fffffff, 0x00027000);
}

template <int AUX>
MOE_DEV uint4 rld128(__amdgpu_buffer_rsrc_t r, uint32_t off) {
    return __builtin_bit_cast(uint4, __builtin_amdgcn_raw_buffer_load_b128(r, off, 0, AUX));
}
template <int AUX>
MOE_DEV uint32_t rld32(__amdgpu_buffer_rsrc_t r, uint32_t off) {
    return __builtin_amdgcn_raw_buffer_load_b32(r, off, 0, AUX);
}
template <int AUX>
MOE_DEV uint32_t rld8(__amdgpu_buffer_rsrc_t r, uint32_t off) {
    return __builtin_amdgcn_raw_buffer_load_b8(r, off, 0, AUX);
}
MOE_DEV void rst32(__amdgpu_buffer_rsrc_t r, uint32_t off, uint32_t v) {
    __builtin_amdgcn_raw_buffer_store_b32(v, r, off, 0, 0);
}

MOE_DEV float expert_scale(uint32_t e) {
    return __builtin_bit_cast(float, e ? (e - 1u) << 23 : 0u);
}

MOE_DEV float clamp_f16(float x) { return fmaxf(fminf(x, 65504.0f), -65504.0f); }
MOE_DEV uint32_t pack_h2(float a, float b) {
    return __builtin_bit_cast(uint32_t, __float22half2_rn(make_float2(clamp_f16(a), clamp_f16(b))));
}

MOE_DEV u32x4 pack_u4_f16(const float* p) {
    const float4 v0 = *reinterpret_cast<const float4*>(p);
    const float4 v1 = *reinterpret_cast<const float4*>(p + 4u);
    return u32x4{pack_h2(v0.x, v0.y), pack_h2(v0.z, v0.w), pack_h2(v1.x, v1.y), pack_h2(v1.z, v1.w)};
}

MOE_DEV uint32_t scan256_excl(uint32_t v, uint32_t* wsums, uint32_t& total) {
    const uint32_t tid = threadIdx.x, lane = tid & 63u, wave = tid >> 6;
    uint32_t x = v;
#pragma unroll
    for (uint32_t d = 1u; d < 64u; d <<= 1) {
        const uint32_t up = __shfl_up(x, d, 64);
        if (lane >= d) x += up;
    }
    if (lane == 63u) wsums[wave] = x;
    __syncthreads();
    const uint32_t s0 = wsums[0], s1 = wsums[1], s2 = wsums[2], s3 = wsums[3];
    total = s0 + s1 + s2 + s3;
    const uint32_t base = (wave == 0u) ? 0u : (wave == 1u ? s0 : (wave == 2u ? s0 + s1 : s0 + s1 + s2));
    __syncthreads();
    return base + x - v;
}

template <uint32_t MAX_NT, uint32_t MAX_NB>
struct ActTile {
    uint2 q[MAX_NB][4u * MAX_NT + 1u];
    float s[MAX_NB][MAX_NT];
};

template <uint32_t MAX_NT, uint32_t MAX_NB, bool USE_TOK>
MOE_DEV void load_act_tile_s(ActTile<MAX_NT, MAX_NB>& L, const PrefillItem& s_it, uint32_t ntok, uint32_t sbase,
                             uint32_t nb, uint32_t stride_q, const int8_t* aq, const float* as) {
    const __amdgpu_buffer_rsrc_t rq = mk_rsrc(aq);
    const __amdgpu_buffer_rsrc_t rs = mk_rsrc(as);
    const uint32_t wv = threadIdx.x >> 6, l = threadIdx.x & 63u;
#pragma unroll 1
    for (uint32_t t0 = 0u; t0 < ntok; t0 += 4u) {
        const uint32_t t = t0 + wv;
        if (t < ntok && l < nb) {
            const uint32_t r = USE_TOK ? s_it.tok[t] : (sbase + t);
            const uint32_t q_off = __umul24(r, stride_q) + (l << 5);
            const uint4 v0 = rld128<0>(rq, q_off);
            const uint4 v1 = rld128<0>(rq, q_off + 16u);
            L.q[l][0u * MAX_NT + t] = make_uint2(v0.x, v0.y);
            L.q[l][1u * MAX_NT + t] = make_uint2(v0.z, v0.w);
            L.q[l][2u * MAX_NT + t] = make_uint2(v1.x, v1.y);
            L.q[l][3u * MAX_NT + t] = make_uint2(v1.z, v1.w);
            L.s[l][t] = __uint_as_float(rld32<0>(rs, (__umul24(r, nb) + l) * 4u));
        }
    }
    __syncthreads();
}

template <uint32_t NT, uint32_t MAX_NT, uint32_t MAX_NB>
MOE_DEV void block_dot8(uint4 wq, float d, uint32_t b, const ActTile<MAX_NT, MAX_NB>& L, float (&acc)[NT]) {
    const uint32_t w[4] = {wq.x, wq.y, wq.z, wq.w};
    const uint2* qb = L.q[b & 63u];
    const float* sb = L.s[b & 63u];
    if constexpr (NT <= 4u) {
        int s[NT];
#pragma unroll
        for (uint32_t t = 0u; t < NT; ++t) s[t] = 0;
#pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            const uint32_t lo = ::m5n::e2m1_i8(w[j] & 0x0F0F0F0Fu);
            const uint32_t hi = ::m5n::e2m1_i8((w[j] >> 4) & 0x0F0F0F0Fu);
#pragma unroll
            for (uint32_t t = 0u; t < NT; ++t) {
                const uint2 av = qb[j * MAX_NT + t];
                s[t] = ::m5n::sdot4(hi, av.y, ::m5n::sdot4(lo, av.x, s[t]));
            }
            __builtin_amdgcn_sched_barrier(0);
        }
#pragma unroll
        for (uint32_t t = 0u; t < NT; ++t) acc[t] += static_cast<float>(s[t]) * (d * sb[t]);
    } else {
        // NT = 8: 4 pairs of 2 tokens (s0, s1) -> constant-indexed acc[0..7], 0 spills, 2x fewer decodes!
#pragma unroll
        for (uint32_t pair = 0u; pair < 4u; ++pair) {
            const uint32_t tb = pair * 2u;
            int s0 = 0, s1 = 0;
#pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                const uint32_t lo = ::m5n::e2m1_i8(w[j] & 0x0F0F0F0Fu);
                const uint32_t hi = ::m5n::e2m1_i8((w[j] >> 4) & 0x0F0F0F0Fu);
                const uint2* qp = qb + j * MAX_NT + tb;
                uint2 a0 = qp[0]; s0 = ::m5n::sdot4(hi, a0.y, ::m5n::sdot4(lo, a0.x, s0));
                a0 = qp[1]; s1 = ::m5n::sdot4(hi, a0.y, ::m5n::sdot4(lo, a0.x, s1));
                __builtin_amdgcn_sched_barrier(0);
            }
            acc[tb + 0u] = fmaf(static_cast<float>(s0), d * sb[tb + 0u], acc[tb + 0u]);
            acc[tb + 1u] = fmaf(static_cast<float>(s1), d * sb[tb + 1u], acc[tb + 1u]);
            __builtin_amdgcn_sched_barrier(0);
        }
    }
    __builtin_amdgcn_sched_barrier(0);
}

template <uint32_t NT, uint32_t MAX_NT, uint32_t MAX_NB>
MOE_DEV void expert_row_up24(__amdgpu_buffer_rsrc_t rw, uint32_t row, uint32_t d_base_bytes,
                             const ActTile<MAX_NT, MAX_NB>& L, float (&acc)[NT]) {
    const uint32_t seg = threadIdx.x & 7u;
    const uint32_t q_row = (row << 8) + (row << 7);        // row * 384 (0 mul32)
    const uint32_t d_row = d_base_bytes + (row << 4) + (row << 3);  // row * 24 (0 mul32)

    if constexpr (NT == 1u) {
        const uint4 w0 = rld128<3>(rw, q_row + (seg + 0u) * 16u);
        const uint4 w1 = rld128<3>(rw, q_row + (seg + 8u) * 16u);
        const uint4 w2 = rld128<3>(rw, q_row + (seg + 16u) * 16u);
        const float d0 = expert_scale(rld8<3>(rw, d_row + seg + 0u));
        const float d1 = expert_scale(rld8<3>(rw, d_row + seg + 8u));
        const float d2 = expert_scale(rld8<3>(rw, d_row + seg + 16u));
        __builtin_amdgcn_sched_barrier(0);
        block_dot8<1u>(w0, d0, seg + 0u, L, acc);
        block_dot8<1u>(w1, d1, seg + 8u, L, acc);
        block_dot8<1u>(w2, d2, seg + 16u, L, acc);
    } else if constexpr (NT <= 4u) {
        uint4 w0 = rld128<3>(rw, q_row + seg * 16u);
        float d0 = expert_scale(rld8<3>(rw, d_row + seg));
        uint4 w1 = rld128<3>(rw, q_row + (seg + 8u) * 16u);
        float d1 = expert_scale(rld8<3>(rw, d_row + seg + 8u));
        __builtin_amdgcn_sched_barrier(0);
        block_dot8<NT>(w0, d0, seg, L, acc);
        w0 = rld128<3>(rw, q_row + (seg + 16u) * 16u);
        d0 = expert_scale(rld8<3>(rw, d_row + seg + 16u));
        __builtin_amdgcn_sched_barrier(0);
        block_dot8<NT>(w1, d1, seg + 8u, L, acc);
        block_dot8<NT>(w0, d0, seg + 16u, L, acc);
    } else {
        // NT = 8: 1-deep loop (64 sdot4s per 16B load -> compute-bound, <= 46 VGPR, 0 spills!)
#pragma unroll 1
        for (uint32_t b = 0u; b < 24u; b += 8u) {
            const uint4 w0 = rld128<3>(rw, q_row + (b + seg) * 16u);
            const float d0 = expert_scale(rld8<3>(rw, d_row + b + seg));
            __builtin_amdgcn_sched_barrier(0);
            block_dot8<NT>(w0, d0, b + seg, L, acc);
        }
    }
    if constexpr (NT == 8u) {
#pragma unroll 1
        for (uint32_t t = 0u; t < NT; ++t) acc[t] = vjred::sum8_dpp(acc[t]);
    } else {
#pragma unroll
        for (uint32_t t = 0u; t < NT; ++t) acc[t] = vjred::sum8_dpp(acc[t]);
    }
}

template <uint32_t NT, uint32_t MAX_NT, uint32_t MAX_NB>
MOE_DEV void expert_row_down(__amdgpu_buffer_rsrc_t rw, uint32_t row, uint32_t nb, uint32_t d_base_bytes,
                             const ActTile<MAX_NT, MAX_NB>& L, float (&acc)[NT]) {
    const uint32_t seg = threadIdx.x & 7u;
    const uint32_t q_row = __umul24(row, nb) * 16u;
    const uint32_t d_row = d_base_bytes + __umul24(row, nb);
    const uint32_t nb_full = nb & ~7u;

    if constexpr (NT <= 4u) {
        // 2-deep prefetch across K blocks (scalar SRD -> 0 waterfall loops, full MLP!).
        uint4 w_cur = rld128<3>(rw, q_row + seg * 16u);
        float d_cur = expert_scale(rld8<3>(rw, d_row + seg));
        __builtin_amdgcn_sched_barrier(0);
#pragma unroll 1
        for (uint32_t b = 0u; b < nb_full; b += 8u) {
            const uint32_t bn = b + 8u + seg;
            uint4 w_nxt{};
            float d_nxt = 0.0f;
            if (bn < nb) {
                w_nxt = rld128<3>(rw, q_row + bn * 16u);
                d_nxt = expert_scale(rld8<3>(rw, d_row + bn));
            }
            __builtin_amdgcn_sched_barrier(0);
            block_dot8<NT>(w_cur, d_cur, b + seg, L, acc);
            w_cur = w_nxt;
            d_cur = d_nxt;
        }
        if (nb_full + seg < nb) block_dot8<NT>(w_cur, d_cur, nb_full + seg, L, acc);
    } else {
        // NT = 8: 1-deep loop (64 sdot4s per 16B load -> compute-bound, <= 46 VGPR, 0 spills!)
#pragma unroll 1
        for (uint32_t b = 0u; b < nb_full; b += 8u) {
            const uint4 w0 = rld128<3>(rw, q_row + (b + seg) * 16u);
            const float d0 = expert_scale(rld8<3>(rw, d_row + b + seg));
            __builtin_amdgcn_sched_barrier(0);
            block_dot8<NT>(w0, d0, b + seg, L, acc);
        }
        if (nb_full + seg < nb) {
            const uint4 w0 = rld128<3>(rw, q_row + (nb_full + seg) * 16u);
            const float d0 = expert_scale(rld8<3>(rw, d_row + nb_full + seg));
            __builtin_amdgcn_sched_barrier(0);
            block_dot8<NT>(w0, d0, nb_full + seg, L, acc);
        }
    }
#pragma unroll
    for (uint32_t t = 0u; t < NT; ++t) acc[t] = vjred::sum8_dpp(acc[t]);
}

MOE_DEV void load_item_lds(PrefillItem& s_it, const PrefillItem* items, uint32_t idx) {
    if (threadIdx.x < 12u) {
        reinterpret_cast<uint32_t*>(&s_it)[threadIdx.x] =
            reinterpret_cast<const uint32_t*>(items + idx)[threadIdx.x];
    }
    __syncthreads();
}

template <uint32_t NT, uint32_t MAX_NT>
MOE_DEV void moe_up_tile_exec(const MoeUpPrefillKA& a, __amdgpu_buffer_rsrc_t rw,
                              const ActTile<MAX_NT, 24u>& L, float (&row_acc)[MAX_NT][32u],
                              const PrefillItem& s_it, uint32_t tile, uint32_t ntiles) {
    const uint32_t tid = threadIdx.x, r = tid >> 3, seg = tid & 7u;
    float acc[NT];
#pragma unroll
    for (uint32_t t = 0u; t < NT; ++t) acc[t] = 0.0f;
    expert_row_up24<NT>(rw, tile * 32u + r, a.hs * (::m5n::kLatent >> 1), L, acc);
    if (seg == 0u) {
#pragma unroll
        for (uint32_t t = 0u; t < NT; ++t) row_acc[t][r] = acc[t];
    }
    __syncthreads();
    const uint32_t hw = tid >> 5, l32 = tid & 31u;
    if (hw < s_it.ntok) {
        const float raw = row_acc[hw][::m5n::split_src(l32)];
        float v = 0.0f;
        if (raw > 0.0f) {
            const float z = fminf(raw * 0.0625f, 20.0f);
            const float e = __expf(-2.0f * z);
            const float c = 16.0f * ((1.0f - e) / (1.0f + e));
            v = c * c;
        }
        const float amax = vjred::max32_dpp(fabsf(v));
        const float sc = amax * (1.0f / 127.0f), inv = amax > 0.0f ? (127.0f / amax) : 0.0f;
        uint32_t pk = static_cast<uint32_t>(static_cast<int>(rintf(v * inv))) & 255u;
        pk |= __shfl_xor(pk << 8, 1, 64);
        pk |= __shfl_xor(pk << 16, 2, 64);
        const uint32_t slot = s_it.slot_base + hw;
        const __amdgpu_buffer_rsrc_t rh = mk_rsrc(a.h);
        const __amdgpu_buffer_rsrc_t rhsc = mk_rsrc(a.hsc);
        if ((l32 & 3u) == 0u) rst32(rh, __umul24(slot, a.hs) + tile * 32u + l32, pk);
        if (l32 == 0u) rst32(rhsc, (__umul24(slot, ntiles) + tile) * 4u, __float_as_uint(sc));
    }
    __syncthreads();
}

// Tile-level persistent bucketed MoeUp: TPS tiles per work unit (TPS=2 for b0/b1 -> ~2400 work units,
// TPS=1 for b2 -> ~645 work units) so all 60 CUs stay 100% saturated with zero tail-wave starvation!
template <uint32_t NT, uint32_t BKT, uint32_t TPS>
MOE_DEV void moe_up_persist_bkt(const MoeUpPrefillKA& a, uint32_t wg, uint32_t nwg) {
    const uint32_t n_bkt = __builtin_amdgcn_readfirstlane(a.meta[BKT]);
    if (!n_bkt) return;
    __shared__ ActTile<NT, 24u> L;
    __shared__ float row_acc[NT][32u];
    __shared__ PrefillItem s_it;

    const uint32_t off_bkt = __builtin_amdgcn_readfirstlane(a.meta[3u + BKT]);
    const uint32_t ntiles = a.hs >> 5;
    const uint32_t sp_per_item = (ntiles + TPS - 1u) / TPS;
    const uint32_t total_work = n_bkt * sp_per_item;

    uint32_t loaded_item = 0xffffffffu;
#pragma unroll 1
    for (uint32_t work = wg; work < total_work; work += nwg) {
        const uint32_t item_off = __builtin_amdgcn_readfirstlane(work / sp_per_item);
        const uint32_t sp = __builtin_amdgcn_readfirstlane(work - __umul24(item_off, sp_per_item));
        const uint32_t item_idx = off_bkt + item_off;

        if (item_idx != loaded_item) {
            load_item_lds(s_it, a.items, item_idx);
            const uint32_t ntok = __builtin_amdgcn_readfirstlane(a.items[item_idx].ntok);
            const uint32_t sbase = __builtin_amdgcn_readfirstlane(a.items[item_idx].slot_base);
            load_act_tile_s<NT, 24u, true>(L, s_it, ntok, sbase, 24u, ::m5n::kLatent, a.z, a.zs);
            loaded_item = item_idx;
        }
        const uint32_t expert = __builtin_amdgcn_readfirstlane(a.items[item_idx].expert);
        const __amdgpu_buffer_rsrc_t rw = mk_rsrc(a.w1 + uint64_t(expert) * a.w1_stride);
        if constexpr (TPS == 1u) {
            moe_up_tile_exec<NT, NT>(a, rw, L, row_acc, s_it, sp, ntiles);
        } else {
            const uint32_t t0 = sp * TPS;
            const uint32_t t1 = (t0 + TPS < ntiles) ? (t0 + TPS) : ntiles;
#pragma unroll 1
            for (uint32_t tile = t0; tile < t1; ++tile) {
                moe_up_tile_exec<NT, NT>(a, rw, L, row_acc, s_it, tile, ntiles);
            }
        }
    }
}

// Tile-level persistent bucketed MoeDown: TPS tiles per work unit (TPS=2 for b0/b1 -> ~1320 work units,
// TPS=1 for b2 -> ~360 work units), full 60-CU saturation, zero waterfall loops!
template <uint32_t NT, uint32_t BKT, uint32_t TPS>
MOE_DEV void moe_down_persist_bkt(const MoeDownPrefillKA& a, uint32_t wg, uint32_t nwg) {
    const uint32_t n_bkt = __builtin_amdgcn_readfirstlane(a.meta[BKT]);
    if (!n_bkt) return;
    __shared__ ActTile<NT, 44u> L;
    __shared__ PrefillItem s_it;

    const uint32_t off_bkt = __builtin_amdgcn_readfirstlane(a.meta[3u + BKT]);
    const uint32_t nb = a.hs >> 5;
    const uint32_t tid = threadIdx.x, r = tid >> 3, seg = tid & 7u;
    const uint32_t d_base = ::m5n::kLatent * (a.hs >> 1);
    constexpr uint32_t kDownTiles = ::m5n::kLatent >> 5;  // 24
    constexpr uint32_t kSp = kDownTiles / TPS;           // 12 (TPS=2) or 24 (TPS=1)
    const uint32_t total_work = n_bkt * kSp;
    const __amdgpu_buffer_rsrc_t rp = mk_rsrc(a.part);

    uint32_t loaded_item = 0xffffffffu;
    uint32_t ntok = 0u, sbase = 0u, expert = 0u;
#pragma unroll 1
    for (uint32_t work = wg; work < total_work; work += nwg) {
        const uint32_t item_off = work / kSp;
        const uint32_t sp = work - __umul24(item_off, kSp);
        const uint32_t item_idx = off_bkt + item_off;
        const uint32_t t0 = sp * TPS;

        if (item_idx != loaded_item) {
            load_item_lds(s_it, a.items, item_idx);
            expert = __builtin_amdgcn_readfirstlane(a.items[item_idx].expert);
            ntok = __builtin_amdgcn_readfirstlane(a.items[item_idx].ntok);
            sbase = __builtin_amdgcn_readfirstlane(a.items[item_idx].slot_base);
            load_act_tile_s<NT, 44u, false>(L, s_it, ntok, sbase, nb, a.hs, a.h, a.hsc);
            loaded_item = item_idx;
        }

        const __amdgpu_buffer_rsrc_t rw = mk_rsrc(a.w2 + uint64_t(expert) * a.w2_stride);
#pragma unroll 1
        for (uint32_t dt = 0u; dt < TPS; ++dt) {
            const uint32_t row = (t0 + dt) * 32u + r;
            float acc[NT];
#pragma unroll
            for (uint32_t t = 0u; t < NT; ++t) acc[t] = 0.0f;
            expert_row_down<NT>(rw, row, nb, d_base, L, acc);
            if (seg == 0u) {
#pragma unroll
                for (uint32_t t = 0u; t < NT; ++t)
                    if (t < ntok) rst32(rp, (__umul24(sbase+t, ::m5n::kLatent) + row) * 4u, __float_as_uint(acc[t]));
            }
        }
        __syncthreads();
    }
}

MOE_DEV void ar_push_tile_256(const ArPrefillKA& a, uint32_t M, uint32_t c, uint32_t npush) {
    const uint32_t tid = threadIdx.x, bank = a.seq & 3u;
    const uint32_t row_u4 = 3072u >> 3;  // 384
    const uint32_t p0 = (a.me == 0u) ? 1u : 0u;
    const uint32_t p1 = (a.me == 2u) ? 1u : 2u;
    u32x4* dst0 = static_cast<u32x4*>(a.inbox[p0]) + size_t(bank * kPArRanks + a.me) * kPArCapU4;
    u32x4* dst1 = static_cast<u32x4*>(a.inbox[p1]) + size_t(bank * kPArRanks + a.me) * kPArCapU4;

    for (uint32_t t = c; t < M; t += npush) {
        const float* src = a.x + size_t(t) * 3072u;
        const size_t base = size_t(t) * row_u4;
        for (uint32_t j = tid; j < row_u4; j += 256u) {
            const u32x4 pk = pack_u4_f16(src + j * 8u);
            __builtin_nontemporal_store(pk, dst0 + base + j);
            __builtin_nontemporal_store(pk, dst1 + base + j);
        }
    }
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    __syncthreads();
    if (tid == 0u) {
        __threadfence_system();
        // Publish per-token flag slot (t & 31) so ar_recv_writemix_q8 works identically for any npush <= 32!
        for (uint32_t t = c; t < M && t < kPArMaxTiles; t += npush) {
            uint32_t* f0 = a.flags[p0] + ((size_t(bank) * kPArRanks + a.me) * kPArMaxTiles + t) * 16u;
            uint32_t* f1 = a.flags[p1] + ((size_t(bank) * kPArRanks + a.me) * kPArMaxTiles + t) * 16u;
            __hip_atomic_store(f0, a.seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            __hip_atomic_store(f1, a.seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        }
    }
}

}  // namespace

#ifndef M5N_EX8
// 1. Parallel prefix-sum router plan (descending layout: [b2 (5..8) | b1 (2..4) | b0 (1)]).
extern "C" __global__ __launch_bounds__(256, 5)
void vj_m5n_router_plan_fast(const PlanPrefillKA a) {
    __shared__ uint32_t cnt[::m5n::kExperts];
    __shared__ uint32_t fill[::m5n::kExperts];
    __shared__ uint32_t exp_b0[::m5n::kExperts];
    __shared__ uint32_t exp_b1[::m5n::kExperts];
    __shared__ uint32_t exp_b2[::m5n::kExperts];
    __shared__ uint32_t exp_slot[::m5n::kExperts];
    __shared__ uint32_t wsums[4];

    const uint32_t tid = threadIdx.x;
    const uint32_t n = a.M * ::m5n::kTopK;
    const uint32_t e0 = 2u * tid, e1 = e0 + 1u;

    cnt[e0] = 0u; cnt[e1] = 0u;
    fill[e0] = 0u; fill[e1] = 0u;
    __syncthreads();

    for (uint32_t i = tid; i < n; i += 256u) {
        atomicAdd(&cnt[static_cast<uint32_t>(a.ids[i])], 1u);
    }
    __syncthreads();

    uint32_t tot0 = 0u, tot1 = 0u, tot2 = 0u, tot_slot = 0u;
    {
        const uint32_t c0 = cnt[e0], c1 = cnt[e1];
        const uint32_t n2_0 = (c0 >> 3) + ((c0 & 7u) >= 5u ? 1u : 0u);
        const uint32_t n2_1 = (c1 >> 3) + ((c1 & 7u) >= 5u ? 1u : 0u);
        const uint32_t o2 = scan256_excl(n2_0 + n2_1, wsums, tot2);
        exp_b2[e0] = o2;
        exp_b2[e1] = o2 + n2_0;
    }
    {
        const uint32_t r0 = cnt[e0] & 7u, r1 = cnt[e1] & 7u;
        const uint32_t n1_0 = (r0 >= 2u && r0 <= 4u) ? 1u : 0u;
        const uint32_t n1_1 = (r1 >= 2u && r1 <= 4u) ? 1u : 0u;
        const uint32_t o1 = scan256_excl(n1_0 + n1_1, wsums, tot1);
        exp_b1[e0] = tot2 + o1;
        exp_b1[e1] = tot2 + o1 + n1_0;
    }
    {
        const uint32_t c0 = cnt[e0], c1 = cnt[e1];
        const uint32_t n0_0 = ((c0 & 7u) == 1u) ? 1u : 0u;
        const uint32_t n0_1 = ((c1 & 7u) == 1u) ? 1u : 0u;
        const uint32_t o0 = scan256_excl(n0_0 + n0_1, wsums, tot0);
        const uint32_t off0 = tot2 + tot1;
        exp_b0[e0] = off0 + o0;
        exp_b0[e1] = off0 + o0 + n0_0;
    }
    {
        const uint32_t c0 = cnt[e0], c1 = cnt[e1];
        const uint32_t oslot = scan256_excl(c0 + c1, wsums, tot_slot);
        exp_slot[e0] = oslot;
        exp_slot[e1] = oslot + c0;
    }

    if (tid == 0u) {
        a.meta[0] = tot0; a.meta[1] = tot1; a.meta[2] = tot2;
        a.meta[3] = tot2 + tot1; a.meta[4] = tot2; a.meta[5] = 0u;
        a.meta[6] = tot0 + tot1 + tot2;
        a.meta[7] = tot_slot;
    }
    __syncthreads();

#pragma unroll 1
    for (uint32_t e = tid; e < ::m5n::kExperts; e += 256u) {
        const uint32_t c = cnt[e];
        if (!c) continue;
        const uint32_t nf = c >> 3, rm = c & 7u;
        const uint32_t n2 = nf + (rm >= 5u ? 1u : 0u);
        const uint32_t bslot = exp_slot[e];
        for (uint32_t k = 0u; k < n2; ++k) {
            PrefillItem& it = a.items[exp_b2[e] + k];
            it.expert = e;
            it.ntok = (k < nf) ? kPItemTok : rm;
            it.slot_base = bslot + k * kPItemTok;
            it.pad = 0u;
        }
        if (rm >= 2u && rm <= 4u) {
            PrefillItem& it = a.items[exp_b1[e]];
            it.expert = e;
            it.ntok = rm;
            it.slot_base = bslot + nf * kPItemTok;
            it.pad = 0u;
        } else if (rm == 1u) {
            PrefillItem& it = a.items[exp_b0[e]];
            it.expert = e;
            it.ntok = 1u;
            it.slot_base = bslot + nf * kPItemTok;
            it.pad = 0u;
        }
    }
    __syncthreads();

    for (uint32_t i = tid; i < n; i += 256u) {
        const uint32_t e = static_cast<uint32_t>(a.ids[i]);
        const uint32_t c = cnt[e];
        const uint32_t p = atomicAdd(&fill[e], 1u);
        const uint32_t k = p >> 3, s = p & 7u;
        const uint32_t nf = c >> 3, rm = c & 7u;
        const uint32_t idx = (k < nf || rm >= 5u) ? (exp_b2[e] + k)
                           : (rm >= 2u ? exp_b1[e] : exp_b0[e]);
        a.items[idx].tok[s] = i / ::m5n::kTopK;
        a.tokref[i] = exp_slot[e] + p;
    }
}

#endif
#if !defined(M5N_EX8) || defined(M5N_EX8_UP)
// 2. Persistent MoE Up with optional overlapped BAR0 push of u_mix!
// Single launch covering ALL 3 buckets (b2 -> b1 -> b0) OR specialized per-bucket persistent launches.
// Grid = (push_tiles + 240, 1, 1), block = 256 -> 0 empty WGs, 0 waterfall loops, 100% hidden PCIe push!
extern "C" __global__ __launch_bounds__(256, 5)
void vj_m5n_moe_up_p01_push(const MoeUpPushKA ka) {
    if (blockIdx.x < ka.push_tiles) {
        ar_push_tile_256(ka.ar, ka.M, blockIdx.x, ka.push_tiles);
        return;
    }
    const uint32_t wg = blockIdx.x - ka.push_tiles;
    const uint32_t nwg = gridDim.x - ka.push_tiles;
    moe_up_persist_bkt<4u, 1u, 2u>(ka.up, wg, nwg);
    moe_up_persist_bkt<1u, 0u, 2u>(ka.up, wg, nwg);
}

// 3. Tile-level persistent MoE Up for b2 (ntok=5..8), 1 tile/work-unit -> ~645 work units, 5 waves/SIMD!
extern "C" __global__ __launch_bounds__(256, 5)
void vj_m5n_moe_up_b2(const MoeUpPrefillKA a) {
    moe_up_persist_bkt<8u, 2u, 1u>(a, blockIdx.x, gridDim.x);
}

#endif
#ifndef M5N_EX8
// 4. Persistent MoE Up for b0 & b1 (standalone symbols).
extern "C" __global__ __launch_bounds__(256, 5)
void vj_m5n_moe_up_b0(const MoeUpPrefillKA a) {
    moe_up_persist_bkt<1u, 0u, 2u>(a, blockIdx.x, gridDim.x);
}

extern "C" __global__ __launch_bounds__(256, 5)
void vj_m5n_moe_up_b1(const MoeUpPrefillKA a) {
    moe_up_persist_bkt<4u, 1u, 2u>(a, blockIdx.x, gridDim.x);
}

#endif
#if !defined(M5N_EX8) || !defined(M5N_EX8_UP)
// 5. Tile-level persistent MoE Down for b0 + b1 (2 tiles/work-unit -> ~1320 work units, 5 waves/SIMD!).
extern "C" __global__ __launch_bounds__(256, 5)
void vj_m5n_moe_down_p01(const MoeDownPrefillKA a) {
    moe_down_persist_bkt<4u, 1u, 2u>(a, blockIdx.x, gridDim.x);
    moe_down_persist_bkt<1u, 0u, 2u>(a, blockIdx.x, gridDim.x);
}

// 6. Tile-level persistent MoE Down for b2 (1 tile/work-unit -> ~360 work units, 5 waves/SIMD!).
extern "C" __global__ __launch_bounds__(256, 5)
void vj_m5n_moe_down_b2(const MoeDownPrefillKA a) {
    moe_down_persist_bkt<8u, 2u, 1u>(a, blockIdx.x, gridDim.x);
}

#endif
#ifndef M5N_EX8
// 7-8. Standalone b0/b1 down symbols kept for ABI compatibility.
extern "C" __global__ __launch_bounds__(256, 6)
void vj_m5n_moe_down_b0(const MoeDownPrefillKA a) {
    moe_down_persist_bkt<1u, 0u, 2u>(a, blockIdx.x, gridDim.x);
}

extern "C" __global__ __launch_bounds__(256, 5)
void vj_m5n_moe_down_b1(const MoeDownPrefillKA a) {
    moe_down_persist_bkt<4u, 1u, 2u>(a, blockIdx.x, gridDim.x);
}

// 9. Fused top-10 weighted reduction (nchunk=1) + non-blocking FP16 BAR0 push of u_lat[M][768].
extern "C" __global__ __launch_bounds__(256, 6)
void vj_m5n_moe_reduce_push_f16(const MoeReducePushKA ka) {
    __shared__ float smem[768];
    __shared__ uint32_t sref[10];
    __shared__ float sw[10];
    const uint32_t tid = threadIdx.x, c = blockIdx.x, bank = ka.ar.seq & 3u;
    const uint32_t p0 = (ka.ar.me == 0u) ? 1u : 0u;
    const uint32_t p1 = (ka.ar.me == 2u) ? 1u : 2u;
    u32x4* dst0 = static_cast<u32x4*>(ka.ar.inbox[p0]) + size_t(bank * kPArRanks + ka.ar.me) * kPArCapU4;
    u32x4* dst1 = static_cast<u32x4*>(ka.ar.inbox[p1]) + size_t(bank * kPArRanks + ka.ar.me) * kPArCapU4;
    const __amdgpu_buffer_rsrc_t rp = mk_rsrc(ka.part);
    const __amdgpu_buffer_rsrc_t rx = mk_rsrc(ka.ar.x);

    for (uint32_t t = c; t < ka.M; t += kPArMaxTiles) {
        if (tid < 10u) {
            sref[tid] = ka.tokref[t * 10u + tid];
            sw[tid] = ka.rw[t * 10u + tid];
        }
        __syncthreads();
        float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f;
#pragma unroll
        for (uint32_t k = 0u; k < 10u; ++k) {
            const uint32_t base = sref[k] * 768u + tid;
            const float w = sw[k];
            v0 += w * __uint_as_float(rld32<0>(rp, base * 4u));
            v1 += w * __uint_as_float(rld32<0>(rp, (base + 256u) * 4u));
            v2 += w * __uint_as_float(rld32<0>(rp, (base + 512u) * 4u));
        }
        const uint32_t xbase = t * 768u + tid;
        rst32(rx, xbase * 4u, __float_as_uint(v0));
        rst32(rx, (xbase + 256u) * 4u, __float_as_uint(v1));
        rst32(rx, (xbase + 512u) * 4u, __float_as_uint(v2));
        smem[tid] = v0;
        smem[tid + 256u] = v1;
        smem[tid + 512u] = v2;
        __syncthreads();
        if (tid < 96u) {
            const float* p = smem + tid * 8u;
            const u32x4 pk{pack_h2(p[0], p[1]), pack_h2(p[2], p[3]), pack_h2(p[4], p[5]), pack_h2(p[6], p[7])};
            const size_t off = size_t(t) * 96u + tid;
            __builtin_nontemporal_store(pk, dst0 + off);
            __builtin_nontemporal_store(pk, dst1 + off);
        }
        __syncthreads();
    }
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    __syncthreads();
    if (tid == 0u) {
        __threadfence_system();
        uint32_t* f0 = ka.ar.flags[p0] + ((size_t(bank) * kPArRanks + ka.ar.me) * kPArMaxTiles + c) * 16u;
        uint32_t* f1 = ka.ar.flags[p1] + ((size_t(bank) * kPArRanks + ka.ar.me) * kPArMaxTiles + c) * 16u;
        __hip_atomic_store(f0, ka.ar.seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        __hip_atomic_store(f1, ka.ar.seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    }
}

#endif
}  // namespace vegajet::m5n

// SPDX-License-Identifier: AGPL-3.0-only
#define VJ_VERIFY_HELPERS_ONLY
#include "ops/kernels/vj_ds41_verify_gu_v6.hpp"
#include "ops/kernels/vj_ds41_verify_gu_prep.hiph"

namespace vjverify::v6 {
using namespace vjverify::dev;
using v3::kGuBlocks;
// One half-wave per row, not per owner. Keep per-owner partials across
// the five K tiles; each staged block feeds all 32 rows of this phase.
struct Tile {
    uint4 lo[VJ_VERIFY_MAXM][32], hi[VJ_VERIFY_MAXM][32];
    uint4 ss[VJ_VERIFY_MAXM][32];
};
struct Weight { uint4 q; uint32_t meta; };

template<bool Shared>
VJ_V_DEV Weight load(__amdgpu_buffer_rsrc_t w, uint32_t r, uint32_t b) {
    const uint32_t base = r * kGuBlocks * (Shared ? 18 : 14);
    if constexpr (Shared)
        return {ld_b128<3>(w, base + 16*b), ld_b16<3>(w, base + 16*kGuBlocks + 2*b)};
    else {
        const auto q = ld_b96<3>(w, base + 12*b);
        return {{q.x, q.y, q.z, 0}, ld_b32<3>(w, base + 12*kGuBlocks + 4*(b >> 1))};
    }
}

template<bool Shared, unsigned M>
VJ_V_DEV void consume(Weight w, const Tile& x, uint32_t own, float (&acc)[M]) {
    const uint32_t lane = threadIdx.x & 31;
    uint32_t q[8];
    if constexpr (!Shared) q3_lanes(w.q.x, w.q.y, w.q.z, q);
#pragma unroll
    for (unsigned m = 0; m < M; ++m) if (own & (1u << m)) {
        const uint4 a = x.lo[m][lane], b = x.hi[m][lane];
        const uint4 ss = x.ss[m][lane];
        const float sc = h2f(w.meta) * __uint_as_float(ss.x);
        if constexpr (Shared) {
            int d = dot_q4_bias_hi(w.q, b, dot_q4_bias_lo(w.q, a));
            acc[m] = fmaf(sc, float(d - 8 * int(ss.y)), acc[m]);
        } else {
            int d = sdot4(q[0], a.x, 0);
            d = sdot4(q[1], a.y, d);
            d = sdot4(q[2], a.z, d);
            d = sdot4(q[3], a.w, d);
            d = sdot4(q[4], b.x, d);
            d = sdot4(q[5], b.y, d);
            d = sdot4(q[6], b.z, d);
            d = sdot4(q[7], b.w, d);
            acc[m] = fmaf(sc, fmaf(-h2f(w.meta >> 16), float(int(ss.y)), float(d)), acc[m]);
        }
        __builtin_amdgcn_sched_barrier(0);
    }
}

template<bool Shared, unsigned M>
VJ_V_DEV void phases(const GuArgs& a, uint64_t gate, uint64_t up, uint32_t own, uint32_t oblk,
                     Tile& tile, float* results) {
    const uint32_t tid = threadIdx.x, lane = tid & 31, token = tid >> 5;
    const auto x = make_srd(a.scratch + offsetof(v3::GuScratch, x) + (Shared ? sizeof(v3::GuScratch::x[0]) : 0));
#pragma unroll 2
    for (unsigned ph = 0; ph < 2; ++ph) {
        auto w = make_srd(ph ? up : gate);
        float acc[M]{};
#pragma unroll 1
        for (unsigned t = 0; t < kGuBlocks / 32; ++t) {
            const auto b = block(tid, t);
            __syncthreads(); // previous tile's readers are finished
            // Gather two 16-block stripes per loader, issuing both before
            // publishing either. Each Q8Block occupies three aligned vectors.
            const auto weight = load<Shared>(w, oblk*32 + row(tid), b);
            if (lane < 16 && (own & (1u << token))) {
                uint4 a0, a1, as, b0, b1, bs;
                uint32_t v;
                asm("v_mul_u32_u24 %0, 48, %1" : "=v"(v) : "v"(token*kGuBlocks + b));
                constexpr uint32_t delta = 16 * sizeof(v3::Q8Block);
                a0 = ld_b128<0>(x, v);
                a1 = ld_b128<0>(x, v + 16);
                as = ld_b128<0>(x, v + 32);
                b0 = ld_b128<0>(x, v + delta);
                b1 = ld_b128<0>(x, v + delta + 16);
                bs = ld_b128<0>(x, v + delta + 32);
                __builtin_amdgcn_sched_barrier(0);
                tile.lo[token][lane] = a0;
                tile.hi[token][lane] = a1;
                tile.ss[token][lane] = as;
                tile.lo[token][lane + 16] = b0;
                tile.hi[token][lane + 16] = b1;
                tile.ss[token][lane + 16] = bs;
            }
            __syncthreads();
            consume<Shared>(weight, tile, own, acc);
        }
#pragma unroll
        for (unsigned m = 0; m < M; ++m) if (own & (1u << m)) {
            const float val = sum32(acc[m]);
            if (!lane) results[(ph*M + m)*32 + row(tid)] = val;
        }
    }
}

template<unsigned M>
VJ_V_DEV void compute(const GuArgs& a) {
    const auto& g = a.gu;
    const uint32_t tid = threadIdx.x;
    if (!v3::gu_valid<false>(a) || (M == 6 && g.M <= 4) || blockDim.x != kThreads ||
        gridDim.x != verify_gu_grid(g.M) || blockDim.y != 1 || blockDim.z != 1 || gridDim.y != 1 || gridDim.z != 1) {
        if (!tid && !blockIdx.x) v3::mark_status_sticky(g.status);
        return;
    }
    const uint32_t us = blockIdx.x / kVerifyOutBlocks, oblk = blockIdx.x % kVerifyOutBlocks;
    const auto* entry = &gptr<const v3::GuScratch>(a.scratch)->slots[us];
    const int e = __builtin_amdgcn_readfirstlane(entry->expert);
    if (uint32_t(e) >= g.experts) return;
    const bool shared = us == g.M * kVerifyRouted;
    const v3::Slot slot{e, {uint32_t(__builtin_amdgcn_readfirstlane(entry->pairs[0])),
                            uint32_t(__builtin_amdgcn_readfirstlane(entry->pairs[1]))}, 0};
    const uint32_t own = v5::owner_bits<M>(slot, shared, g.M);
    if (!own) return;
    __shared__ Tile tile;
    __shared__ float results[2*M*32];
    if (shared) phases<true,M>(a, g.sh_gate_img, g.sh_up_img, own, oblk, tile, results);
    else {
        const uint64_t off = uint64_t(e) * g.expert_stride;
        phases<false,M>(a, g.gate_img + off, g.up_img + off, own, oblk, tile, results);
    }
    __syncthreads();
    const uint32_t m = tid >> 5, lane = tid & 31;
    if (!(own & (1u << m))) return;
    const float v = vswiglu(results[tid], results[M*32 + tid], g.swiglu_limit);
    const float mx = max32(fabsf(v));
    const int code = q8_round(v, q8_inv(mx)), sum = sum32_i32(code);
    uint32_t base;
    asm("v_mul_u32_u24 %0, %1, %2" : "=v"(base) : "s"(kVerifySlots*kVerifyOutBlocks), "v"(m));
    const auto store = [&](unsigned s, unsigned p, bool zero) {
        const auto q = base + s*kVerifyOutBlocks + oblk;
        gptr<int8_t>(g.eaq)[q*32 + p] = zero ? 0 : code;
        if (!lane) {
            gptr<float>(g.eas)[q] = zero ? 0 : q8_scale(mx);
            gptr<int32_t>(g.easum)[q] = zero ? 0 : sum;
        }
    };
    if (shared) store(kVerifyRouted, perm_nibble(lane), false);
    const auto mask = (m < 3 ? slot.pairs[0] : slot.pairs[1]) >> (6*(m % 3));
    for (unsigned s = 0; s < kVerifyRouted; ++s)
        if (mask & (1u << s)) store(s, perm_stripe(lane), shared);
}
} // namespace vjverify::v6

#if VJ_VERIFY_MAXM == 4
#define VJ_GU_ENTRY vj_verify_gu_m4_v6
#elif VJ_VERIFY_MAXM == 6
#define VJ_GU_ENTRY vj_verify_gu_m6_v6
#else
#error "Define VJ_VERIFY_MAXM=4 or 6"
#endif
extern "C" __global__ __launch_bounds__(1024, 1) __attribute__((amdgpu_num_vgpr(48)))
void VJ_GU_ENTRY(const vjverify::v6::GuArgs a) {
    vjverify::v6::compute<VJ_VERIFY_MAXM>(a);
    asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0) expcnt(0)" ::: "memory");
}

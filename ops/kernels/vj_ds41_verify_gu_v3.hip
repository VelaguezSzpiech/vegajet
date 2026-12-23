// SPDX-License-Identifier: AGPL-3.0-only
#define VJ_VERIFY_HELPERS_ONLY
#include "ops/kernels/vj_ds41_verify_gu_prep.hiph"

namespace vjverify::v3 {
using namespace vjverify::dev;

// Four rows per half-wave, one row and one weight stream live at a time.
// Preserve five FP32 FMAs per lane in increasing K order, then raw's sum32.
template <bool Shared, uint32_t MAXM>
VJ_V_DEV void gu_rows(const GuArgs& a, const Slot& slot, uint32_t oblk, float* results) {
    const auto& g = a.gu;
    const uint32_t tid = threadIdx.x, lane = tid & 31u;
    const uint32_t half = __builtin_amdgcn_readfirstlane(tid >> 6u) * 2u + ((tid >> 5u) & 1u);
    const uint64_t eoff = Shared ? 0u : static_cast<uint64_t>(static_cast<uint32_t>(slot.expert)) * g.expert_stride;
    const auto x = make_srd(a.scratch + offsetof(GuScratch, x) + (Shared ? sizeof(GuScratch::x[0]) : 0u));
#pragma unroll 1
    for (uint32_t phase = 0; phase < 2; ++phase) {
        const auto w = make_srd(eoff + (Shared ? (phase ? g.sh_up_img : g.sh_gate_img) : (phase ? g.up_img : g.gate_img)));
#pragma unroll 1
        for (uint32_t row = half; row < 32u; row += 8u) {
            const uint32_t off = (oblk * 32u + row) * (Shared ? kGuBlocks * 18u : kGuBlocks * 14u);
            float acc[MAXM] = {};
#pragma unroll 1
            for (uint32_t b = lane; b < kGuBlocks; b += 32u) {
                // Q3 is exactly 12 B on disk: the raw k7 b96 load avoids an
                // overlapping b128 read of the next block. W4 uses b128.
                u32x3 q3;
                uint4 w4;
                float scale, zero;
                if constexpr (Shared) {
                    w4 = ld_b128<3u>(w, off + b * 16u);
                    scale = h2f(ld_b16<3u>(w, off + kGuBlocks * 16u + b * 2u));
                } else {
                    q3 = ld_b96<3u>(w, off + b * 12u);
                    const uint32_t meta = ld_b32<3u>(w, off + kGuBlocks * 12u + (b >> 1u) * 4u);
                    scale = h2f(meta);
                    zero = h2f(meta >> 16);
                }
#pragma unroll
                for (uint32_t m = 0; m < MAXM; ++m) {
                    if (Shared ? m < g.M : slot.mask(m) != 0u) {
                        const uint32_t q = (m * kGuBlocks + b) * sizeof(Q8Block);
                        const uint4 lo = ld_b128<0>(x, q);
                        int32_t dot;
                        if constexpr (Shared) dot = dot_q4_bias_lo(w4, lo);
                        else dot = dot_q3_lo(q3.x, q3.z, lo);
                        asm volatile("" ::: "memory");
                        const uint4 hi = ld_b128<0>(x, q + 16u);
                        if constexpr (Shared) dot = dot_q4_bias_hi(w4, hi, dot);
                        else dot = dot_q3_hi(q3.y, q3.z, hi, dot);
                        const uint32_t xs = ld_b32<0>(x, q + 32u);
                        const int32_t sum = static_cast<int32_t>(ld_b32<0>(x, q + 36u));
                        if constexpr (Shared) acc[m] = fmaf(scale * __uint_as_float(xs), float(dot - 8 * sum), acc[m]);
                        else acc[m] = fmaf(scale * __uint_as_float(xs), float(dot) - zero * float(sum), acc[m]);
                        asm volatile("" ::: "memory");
                    }
                }
            }
#pragma unroll
            for (uint32_t m = 0; m < MAXM; ++m) {
                if (Shared ? m < g.M : slot.mask(m) != 0u) {
                    const float sum = sum32(acc[m]);
                    if (lane == 0u) results[(phase * MAXM + m) * 32u + row] = sum;
                }
            }
        }
    }
}

template <uint32_t MAXM>
VJ_V_DEV void compute_gu(const GuArgs& a) {
    const auto& g = a.gu;
    const uint32_t tid = threadIdx.x;
    if (!gu_valid<false>(a) || blockDim.x != kThreads || gridDim.x != verify_gu_grid(g.M)) {
        if (tid == 0u && blockIdx.x == 0u) mark_status_sticky(g.status);
        return;
    }
    const uint32_t us = blockIdx.x / kVerifyOutBlocks, oblk = blockIdx.x % kVerifyOutBlocks;
    const bool shared = us == g.M * kVerifyRouted;
    const auto entry = &gptr<const GuScratch>(a.scratch)->slots[us];
    const Slot slot{__builtin_amdgcn_readfirstlane(entry->expert),
                    {static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(entry->pairs[0])),
                     static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(entry->pairs[1]))}, 0};
    if (slot.expert < 0 || (!shared && static_cast<uint32_t>(slot.expert) >= g.experts)) return;
    __shared__ float results[2 * MAXM * 32];
    if (shared) gu_rows<true, MAXM>(a, slot, oblk, results);
    else gu_rows<false, MAXM>(a, slot, oblk, results);
    __syncthreads();

    const uint32_t m = tid >> 5, lane = tid & 31u;
    if (m >= g.M || (!shared && !slot.mask(m))) return;
    const float v = vswiglu(results[tid], results[MAXM * 32u + tid], g.swiglu_limit);
    const float mx = max32(fabsf(v));
    const int32_t code = q8_round(v, q8_inv(mx)), sum = sum32_i32(code);
    const auto store = [&](uint32_t s, uint32_t p, int32_t c, float scale, int32_t isum) {
        const uint32_t q = (m * kVerifySlots + s) * kVerifyOutBlocks + oblk;
        gptr<int8_t>(g.eaq)[q * 32u + p] = static_cast<int8_t>(c);
        if (lane == 0u) {
            gptr<float>(g.eas)[q] = scale;
            gptr<int32_t>(g.easum)[q] = isum;
        }
    };
    if (shared) store(6, perm_nibble(lane), code, q8_scale(mx), sum);
    const uint32_t mask = slot.mask(m);
    for (uint32_t s = 0; s < kVerifyRouted; ++s) {
        if (mask & (1u << s)) store(s, perm_stripe(lane), shared ? 0 : code, shared ? 0.0f : q8_scale(mx), shared ? 0 : sum);
    }
}

// Include status/invalid-slot exits in the terminal drain. The dispatch's
// agent release fence orders the scratch/output stores for its consumer.
VJ_V_DEV void drain_gu() { asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0) expcnt(0)" ::: "memory"); }
} // namespace vjverify::v3

#if VJ_VERIFY_MAXM == 4
#define VJ_GU_ENTRY vj_verify_gu_m4_v3
#define VJ_PREP_ENTRY vj_verify_gu_prep_m4_v3
#define VJ_VGPRS 40
#elif VJ_VERIFY_MAXM == 6
#define VJ_GU_ENTRY vj_verify_gu_m6_v3
#define VJ_PREP_ENTRY vj_verify_gu_prep_m6_v3
#define VJ_VGPRS 48
#else
#error "Define VJ_VERIFY_MAXM=4 or 6"
#endif
extern "C" __global__ __launch_bounds__(256) __attribute__((amdgpu_num_vgpr(VJ_VGPRS)))
void VJ_GU_ENTRY(const vjverify::v3::GuArgs a) {
    vjverify::v3::compute_gu<VJ_VERIFY_MAXM>(a);
    vjverify::v3::drain_gu();
}
extern "C" __global__ __launch_bounds__(256)
void VJ_PREP_ENTRY(const vjverify::v3::GuArgs a) {
    vjverify::v3::prep_gu(a);
    vjverify::v3::drain_gu();
}

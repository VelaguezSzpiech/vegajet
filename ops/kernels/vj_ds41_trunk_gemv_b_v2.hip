// SPDX-License-Identifier: AGPL-3.0-only
// W4A4 only. Each Wave64 owns two rows (one 32-lane butterfly per row).
// Both halves read the same activation addresses from LDS; independent uint4
// weights stream from the two rows. Slabs only bound LDS, not the FP32 sum:
// every lane's FMA chain carries across slabs before the original butterfly.
#include "vj_ds41_trunk_gemv_b_v2.hpp"
#if !defined(VJ_DS41_TRUNK_GEMV_B_CPU_EMU)
#define VJ_DS41_ATTN_CHAIN_ONLY
#include "vj_ds41_trunk_gemv_b.hip"
#undef VJ_DS41_ATTN_CHAIN_ONLY
#else
#include "vj_ds41_trunk_gemv_b.hip"
#endif

namespace vjtrunkv2 {
using namespace vjds41trunk_b;
static_assert(sizeof(TrunkGemvBArgs) == kKernargBytes);
static_assert(kStageBlocks % kLanesPerRow == 0);

struct Stage {
    uint4 x[kStageBlocks];
    float sc[kStageBlocks];
};
static_assert(sizeof(Stage) <= 4096);

VJ_TB_DEV bool valid(const TrunkGemvBArgs& a) {
    return a.rows && a.cols && a.cols <= kMaxCols && !(a.cols & 31u) &&
           a.format == kW4A4 && !(a.flags & ~kFlagFuseQ);
}

VJ_TB_DEV float dot(TrunkBlock w, const Stage& s, uint32_t b, float acc) {
    return tb_accumulate<kW4A4>(w, s.x, nullptr, s.sc, nullptr, b, acc);
}

template <int Count>
VJ_TB_DEV float burst(TrunkSrd w, TrunkSrd ws, const Stage& s, uint32_t wo, uint32_t so,
                      uint32_t b, float acc) {
    TrunkBlock weight[Count];
#pragma unroll
    for (int i = 0; i < Count; ++i) weight[i] = tb_fetch<kW4A4>(w, ws, wo, so, b + 32u * i);
#if !VJ_TB_CPU
    // Group the compiler's VMEM dependencies; no inline load or hand-written
    // wait instruction. Stage the current K block and two lookahead blocks.
    using Reg4 = uint32_t __attribute__((ext_vector_type(4)));
    if constexpr (Count == 3) {
        asm volatile("" : "+v"(weight[0].scale), "+v"(weight[1].scale), "+v"(weight[2].scale)
            : "v"(__builtin_bit_cast(Reg4, weight[0].lo)), "v"(__builtin_bit_cast(Reg4, weight[1].lo)),
              "v"(__builtin_bit_cast(Reg4, weight[2].lo)));
    } else if constexpr (Count == 2) {
        asm volatile("" : "+v"(weight[0].scale), "+v"(weight[1].scale)
            : "v"(__builtin_bit_cast(Reg4, weight[0].lo)), "v"(__builtin_bit_cast(Reg4, weight[1].lo)));
    }
#endif
#pragma unroll
    for (int i = 0; i < Count; ++i) acc = dot(weight[i], s, b + 32u * i, acc);
    return acc;
}

VJ_TB_DEV float slab(TrunkSrd w, TrunkSrd ws, const Stage& s, uint32_t wo, uint32_t so,
                     uint32_t lane, uint32_t blocks, float acc) {
    uint32_t base = 0;
#pragma unroll 1
    for (; base + 96u <= blocks; base += 96u) acc = burst<3>(w, ws, s, wo, so, base + lane, acc);
    if (base + 64u <= blocks) {
        acc = burst<2>(w, ws, s, wo, so, base + lane, acc);
        base += 64;
    }
#pragma unroll 1
    for (uint32_t b = base + lane; b < blocks; b += 32u) acc = burst<1>(w, ws, s, wo, so, b, acc);
    return acc;
}

#if !VJ_TB_CPU
VJ_TB_DEV void stage(Stage& s, TrunkSrd x, TrunkSrd xs, uint32_t flags,
                     uint32_t start, uint32_t blocks, uint32_t tid) {
    // Keep prologue-only lane addresses out of the weight burst's live set.
    asm volatile("" : "+v"(tid));
    if (flags & kFlagFuseQ) {
        const uint32_t lane = tid & 31u;
        // Same per-32 quant as design B; only the LDS destination is tiled.
#pragma unroll 1
        for (uint32_t b = tid >> 5; b < blocks; b += kRowsPerWg) {
            const float v = tb_u2f(tb_ld32_cached(x, (((start + b) << 5) + lane) << 2));
            const float mx = tb_max32(tb_absf(v));
            const float id = mx > 0.0f ? 7.0f / mx : 0.0f;
            const int32_t q = tb_rne(v * id);
            const uint32_t nib = static_cast<uint32_t>(q > 7 ? 7 : (q < -8 ? -8 : q)) & 0xFu;
            const uint32_t odd = __shfl_down(nib, 1, 32);
            if (!(lane & 1u)) reinterpret_cast<uint8_t*>(s.x + b)[lane >> 1] = static_cast<uint8_t>(nib | (odd << 4));
            if (!lane) s.sc[b] = mx * (1.0f / 7.0f);
        }
    } else if (tid < blocks) {
        s.x[tid] = tb_ld128_cached(x, (start + tid) << 4);
        s.sc[tid] = tb_u2f(tb_ld32_cached(xs, (start + tid) << 3));
    }
}

extern "C" __global__ __launch_bounds__(kThreads, 6)
void vj_ds41_trunk_gemv_b_v2(const TrunkGemvBArgs a) {
    if (!valid(a)) return;
    __shared__ Stage s;
    const uint32_t tid = threadIdx.x, lane = tid & 31u;
    const uint32_t row = blockIdx.x * kRowsPerWg + (tid >> 5);
    const uint32_t nb = a.cols >> 5;
    const auto w = tb_make_srd(a.w), ws = tb_make_srd(a.ws);
    const auto x = tb_make_srd(a.x), xs = tb_make_srd(a.xs);
    const uint32_t wrow = row * (a.cols >> 1), srow = wrow >> 3;
    float acc = 0.0f;
#pragma unroll 1
    for (uint32_t start = 0; start < nb; start += kStageBlocks) {
        const uint32_t blocks = min(nb - start, kStageBlocks);
        stage(s, x, xs, a.flags, start, blocks, tid);
        __syncthreads();
        if (row < a.rows) acc = slab(w, ws, s, wrow + (start << 4), srow + (start << 1), lane, blocks, acc);
        // No overwrite until the other waves have consumed the old slab.
        if (start + kStageBlocks < nb) __syncthreads();
    }
    if (row < a.rows) {
        acc = tb_half_sum(acc);
        if (!lane) tb_store_f32(a.y, row, acc);
    }
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
}
#else
inline void cpu_run(const TrunkGemvBArgs& a) {
    if (!valid(a)) return;
    const uint32_t nb = a.cols >> 5;
    const auto w = tb_make_srd(a.w), ws = tb_make_srd(a.ws);
    const auto x = tb_make_srd(a.x), xs = tb_make_srd(a.xs);
    for (uint32_t wg = 0; wg < grid(a.rows); ++wg) {
        float accum[kRowsPerWg][kLanesPerRow] = {};
        for (uint32_t start = 0; start < nb; start += kStageBlocks) {
            const uint32_t blocks = nb - start < kStageBlocks ? nb - start : kStageBlocks;
            Stage s;
            if (a.flags & kFlagFuseQ) {
                auto tile = a;
                tile.x += start * 32u * sizeof(float);
                tb_stage_fused_cpu(tile, s.x, nullptr, s.sc, nullptr, blocks * 32u, kW4A4);
            } else {
                for (uint32_t b = 0; b < blocks; ++b) {
                    s.x[b] = tb_ld128_cached(x, (start + b) << 4);
                    s.sc[b] = tb_u2f(tb_ld32_cached(xs, (start + b) << 3));
                }
            }
            for (uint32_t hw = 0; hw < kRowsPerWg; ++hw) {
                const uint32_t row = wg * kRowsPerWg + hw;
                if (row >= a.rows) break;
                const uint32_t wrow = row * (a.cols >> 1), srow = wrow >> 3;
                for (uint32_t lane = 0; lane < kLanesPerRow; ++lane)
                    accum[hw][lane] = slab(w, ws, s, wrow + (start << 4), srow + (start << 1), lane, blocks, accum[hw][lane]);
            }
        }
        for (uint32_t hw = 0; hw < kRowsPerWg; ++hw) {
            const uint32_t row = wg * kRowsPerWg + hw;
            if (row >= a.rows) break;
            float* v = accum[hw];
            for (uint32_t d = 16; d; d >>= 1)
                for (uint32_t lane = 0; lane < d; ++lane) v[lane] += v[lane ^ d];
            tb_store_f32(a.y, row, v[0]);
        }
    }
}
#endif
}  // namespace vjtrunkv2

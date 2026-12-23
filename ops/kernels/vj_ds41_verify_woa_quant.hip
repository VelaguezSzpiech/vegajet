// SPDX-License-Identifier: AGPL-3.0-only
// VJ_DS41_VERIFY_MEGA_FUSE=1: vj_woa_w4_verify_v3 + vj_verify_dense_v5_quant in one dispatch.
// ABI, ownership map and the scratch-relocation contract: vj_ds41_verify_woa_quant.hpp.
// The standalone v3 / dense_v5 objects are untouched; this object only adds vj_woa_w4_verify_v3_q.
#define VJ_VERIFY_HELPERS_ONLY
#define VJ_WOA_V3_BODY_ONLY
#include "vj_ds41_verify_woa_v3.hip"
#undef VJ_WOA_V3_BODY_ONLY
#define VJ_DENSE_V5_BODY_ONLY
#include "vj_ds41_verify_dense_v5.hip"
#undef VJ_DENSE_V5_BODY_ONLY
#include "vj_ds41_verify_woa_quant.hpp"

#if !VJ_TB_CPU
namespace vjmega {
using namespace vjsol;
using namespace vjdensev3;

// vjverify::v3::compute_woa_lds (the standalone vj_woa_w4_verify_v3 body) on a virtual (vbx, vwave)
// slot with an explicit group / group count, expression for expression: rows {vbx*8 + vwave, +4},
// lane l owns K blocks {l, l+64, ...}, kWoAStageTok tokens x 64 blocks staged in LDS, the same fmaf
// chain per (row, token) from 0.0f, the same xor32 + sum32 reduction and the same FP32/BF16 store.
// All 8 waves of the WG share each staged tile (16 rows per tile instead of 8) and reach every barrier.
__device__ __forceinline__ void woa_lds_slot(const vjverify::v3::WoAArgs& a, uint8_t* s_x, float* out, uint32_t vbx, uint32_t vwave,
                                             uint32_t group, uint32_t groups) {
    using namespace vjverify::v3;
    using namespace vjverify::dev;
    const auto& g = a.base;
    const uint32_t nb = g.dg / 32u, tid = threadIdx.x, lane = tid & 63u;
    const uint32_t row = vbx * kWoARowsPerWG + vwave;
    const uint32_t rows = g.rows, last = rows - 1u;
    const uint32_t r0 = row < rows ? row : last, r1 = row + 4u < rows ? row + 4u : last;
    const auto w = make_srd(g.weights);
    const auto scales = make_srd(g.weights + uint64_t(groups) * rows * (g.dg / 2u));
    const auto x = make_srd(a.scratch + uint64_t(group) * g.m * nb * sizeof(Q8Block));
    const uint32_t wrow0 = woa_weight_block(group, r0, 0, rows, nb);
    const uint32_t wrow1 = woa_weight_block(group, r1, 0, rows, nb);
#pragma unroll 1
    for (uint32_t t0 = 0; t0 < g.m; t0 += kWoAStageTok) {
        const uint32_t tc = (g.m - t0) < kWoAStageTok ? (g.m - t0) : kWoAStageTok;
        float acc0[kWoAStageTok] = {}, acc1[kWoAStageTok] = {};
#pragma unroll 1
        for (uint32_t b0 = 0; b0 < nb; b0 += kWoAStageBlk) {
            const uint32_t cnt = (nb - b0) < kWoAStageBlk ? (nb - b0) : kWoAStageBlk;
            const bool valid = lane < cnt;
            const uint32_t b = valid ? b0 + lane : nb - 1u;
            const uint32_t wb0 = wrow0 + b, wb1 = wrow1 + b;
            const uint4 wt0 = ld_b128<3>(w, wb0 * 16u);
            const float sc0 = h2f(ld_b16<3>(scales, wb0 * 2u));
            // Two 256-thread halves each stage one v3 token. Only three waves
            // per half need a load, and no lane carries two live uint4s.
            const uint32_t tok = tid >> 8, j = tid & 255u;
            const bool copy = tok < tc && j < cnt * 3u;
            uint4 st{};
            if (copy) st = ld_b128<0>(x, ((t0 + tok) * nb + b0) * sizeof(Q8Block) + j * 16u);
            __syncthreads();
            if (copy) *reinterpret_cast<uint4*>(s_x + tok * (kWoAStageBlk * sizeof(Q8Block)) + j * 16u) = st;
            __syncthreads();
            const uint4 wt1 = ld_b128<3>(w, wb1 * 16u);
            const float sc1 = h2f(ld_b16<3>(scales, wb1 * 2u));
#pragma unroll
            for (uint32_t rr = 0; rr < 2u; ++rr) {
                const uint4 wt = rr ? wt1 : wt0;
                const float sc = rr ? sc1 : sc0;
#pragma unroll
                for (uint32_t tt = 0; tt < kWoAStageTok; ++tt) {
                    const uint8_t* q = s_x + (tt * kWoAStageBlk + (valid ? lane : 0u)) * sizeof(Q8Block);
                    int32_t d = dot_q4_bias_lo(wt, *reinterpret_cast<const uint4*>(q));
                    asm volatile("" ::: "memory");
                    d = dot_q4_bias_hi(wt, *reinterpret_cast<const uint4*>(q + 16u), d);
                    const uint2 md = *reinterpret_cast<const uint2*>(q + 32u);
                    const float xs = __uint_as_float(md.x);
                    const int32_t sum = static_cast<int32_t>(md.y);
                    float& ac = rr ? acc1[tt] : acc0[tt];
                    const float n = fmaf(float(d - sum), sc * xs, ac);
                    ac = valid ? n : ac;
                    __builtin_amdgcn_sched_barrier(0);
                    asm volatile("" ::: "memory");
                }
            }
        }
#pragma unroll
        for (uint32_t tt = 0; tt < kWoAStageTok; ++tt) {
            if (tt >= tc) continue;
            const uint32_t t = t0 + tt;
#pragma unroll
            for (uint32_t rr = 0; rr < 2u; ++rr) {
                const uint32_t r = rr ? row + 4u : row;
                float z = rr ? acc1[tt] : acc0[tt];
                z += __shfl_xor(z, 32, 64);
                z = sum32(z);
                if (lane == 0u && r < rows) {
                    const uint64_t i = uint64_t(t) * g.out_stride + group * rows + r;
                    // supported() guarantees FP32 and complete 32-row blocks.
                    gptr<float>(g.out)[i] = z;
                    out[t * kRows + r % kRows] = z;
                }
            }
        }
    }
}

// One octet per (token, block): lane = 8 * m + sub. The block's 32 FP32 inputs are this WG's own rows.
// Expression for expression the per-block body of vjsol::quant<Four> (vj_verify_dense_v5_quant):
// same 16-byte load offset, max_abs4, swizzle-max chain (xor 4/2/1 inside the octet), pack_codes,
// W4A4 nibble pairing through swizzle 0x041F, and scale store. Octets never cross a 32-lane half.
template <bool Four> __device__ __forceinline__ void quant_tail(const Quant& a, const float* out, uint32_t b, uint32_t lane) {
    using U = unsigned __attribute__((address_space(1)))*;
    const uint32_t m = lane / 8u, sub = lane % 8u;
    const bool live = m < a.M;
    // Dead octets load token zero, outside every live octet.
    const uint4 v = reinterpret_cast<const uint4*>(out)[(live ? m : 0u) * 8u + sub];
    float mx = max_abs4(v);
    mx = fmaxf(mx, tb_swz32<0x101F>(mx));
    mx = fmaxf(mx, tb_swz32<0x081F>(mx));
    mx = fmaxf(mx, tb_swz32<0x041F>(mx));
    constexpr auto format = Four ? vjdensev3::kW4A4 : vjdensev3::kQ8;
    const unsigned q = pack_codes<format>(v, mx);
    const unsigned block = m * (a.cols / 32u) + b;
    if constexpr (Four) {
        const unsigned next = __builtin_amdgcn_ds_swizzle(q, 0x041F);
        if (live && !(sub & 1u)) reinterpret_cast<U>(a.q)[block * 4u + sub / 2u] = q | (next << 16);
    } else if (live) {
        reinterpret_cast<U>(a.q)[block * 8u + sub] = q;
    }
    if (live && !sub) tb_store_f32(a.scale, block * (Four ? 2u : 1u), Four ? mx * (1.f / 7.f) : mx / 127.f);
}
} // namespace vjmega

extern "C" __global__ __launch_bounds__(vjmega::kThreads) __attribute__((amdgpu_num_vgpr(40)))
void vj_woa_w4_verify_v3_q(const vjmega::Args a) {
    const uint32_t groups = gridDim.y, bx = blockIdx.x, group = blockIdx.y;
    // Uniform launch-shape check: a rejected launch is a no-op (no partial writes).
    if (vjmega::supported(a, groups) && gridDim.x == vjmega::grid_x(a)) {
        __shared__ alignas(16) float out[6 * vjmega::kRows];
        __shared__ alignas(16) uint8_t s_x[vjverify::v3::kWoAStageBytes];
        const uint32_t wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6u);
#pragma unroll
        for (uint32_t j = 0; j < vjmega::kSlots; ++j) {
            const vjmega::Slot s = vjmega::slot(bx, wave, j);
            vjmega::woa_lds_slot(a.woa, s_x, out, s.vbx, s.vwave, group, groups);
        }
        // Only LDS crosses waves; the global FP32 image is not consumed here.
        __syncthreads();
        if (wave == 0u) {
            const uint32_t b = (group * a.woa.base.rows + bx * vjmega::kRows) / 32u, lane = threadIdx.x & 63u;
            if (vjmega::four(a.q))
                vjmega::quant_tail<true>(a.q, out, b, lane);
            else
                vjmega::quant_tail<false>(a.q, out, b, lane);
        }
    }
    __builtin_amdgcn_s_waitcnt(0);
}
#endif

// SPDX-License-Identifier: AGPL-3.0-only
#define VJ_VERIFY_HELPERS_ONLY
#include "ops/kernels/vj_ds41_verify_gu_woa_v3.hpp"

namespace vjverify::v3 {
using namespace vjverify::dev;
#ifdef VJ_VERIFY_M12
#define kMaxM 12
#define vj_woa_w4_verify_prep_v3 vj_woa_w4_verify_prep_v3_m12
#define vj_woa_w4_verify_v3 vj_woa_w4_verify_v3_m12
#endif

// Host validates the group slice, scratch extent, and 32-bit MUBUF offsets.
VJ_V_DEV bool woa_valid(const WoAArgs& a) {
    return a.scratch && a.base.o && a.base.weights && a.base.out && a.base.m >= 1u && a.base.m <= kMaxM &&
           a.base.rows && a.base.dg && !(a.base.dg & 31u);
}

VJ_V_DEV void prep_woa(const WoAArgs& a) {
    const auto& g = a.base;
    if (!woa_valid(a)) return;
    const uint32_t nb = g.dg / 32u, tid = threadIdx.x;
    const uint32_t i = blockIdx.x * 8u + (tid >> 5u), lane = tid & 31u;
    if (i >= g.m * nb) return;
    const uint32_t t = i / nb, b = i % nb, group = blockIdx.y;
    const auto o = gptr<const uint16_t>(g.o);
    const float v = __uint_as_float(uint32_t(o[uint64_t(t) * g.o_stride + uint64_t(group) * g.dg + b * 32u + lane]) << 16);
    const float mx = max32(fabsf(v));
    const int32_t code = q8_round(v, q8_inv(mx)), sum = sum32_i32(code);
    const auto dst = gptr<Q8Block>(a.scratch) + woa_block(group, t, b, g.m, nb);
    dst->q[perm_nibble(lane)] = static_cast<uint8_t>(code);
    if (lane == 0u) {
        dst->scale = q8_scale(mx);
        dst->sum = sum * 8;
    }
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
}

// Each Wave64 of a WG owns rows {bx*8 + wave, bx*8 + wave + 4} of `group`; waves share no
// LDS and no barrier, so a caller may place the (bx, group, wave) triples on any wave.
// `groups` is the launch's group count (gridDim.y), which locates the scale plane.
// Virtual=false is the standalone kernel, expression for expression.
template <bool Virtual>
VJ_V_DEV void compute_woa_impl(const WoAArgs& a, uint32_t vbx, uint32_t vgroup, uint32_t vgroups, uint32_t vwave) {
    const auto& g = a.base;
    if (!woa_valid(a)) return;
    const uint32_t nb = g.dg / 32u, group = Virtual ? vgroup : blockIdx.y, tid = threadIdx.x, lane = tid & 63u;
    const uint32_t row = (Virtual ? vbx : blockIdx.x) * kWoARowsPerWG +
                         (Virtual ? vwave : __builtin_amdgcn_readfirstlane(tid >> 6u));
    if (row >= g.rows) return;
    const auto w = make_srd(g.weights);
    const auto scales = make_srd(g.weights + uint64_t(Virtual ? vgroups : gridDim.y) * g.rows * (g.dg / 2u));
    const auto x = make_srd(a.scratch + uint64_t(group) * g.m * nb * sizeof(Q8Block));
    // A wave owns two rows but streams them separately to bound live VGPRs.
    // Unlike the raw ultra's LDS tile, this tile was packed once per layer.
#pragma unroll 1
    for (uint32_t r = row; r < g.rows && r < row + 8u; r += 4u) {
        const uint32_t wbase = woa_weight_block(group, r, 0, g.rows, nb);
        float acc[kMaxM] = {};
        // Same lane-to-K mapping and FMA order as the raw ultra.
#pragma unroll 1
        for (uint32_t b = lane; b < nb; b += 64u) {
            const uint32_t wb = wbase + b;
            const uint4 wt = ld_b128<3>(w, wb * 16u);
            const float sc = h2f(ld_b16<3>(scales, wb * 2u));
#pragma unroll
            for (uint32_t t = 0; t < kMaxM; ++t) {
                if (t >= g.m) continue;
                const uint32_t q = (t * nb + b) * sizeof(Q8Block);
                int32_t d = dot_q4_bias_lo(wt, ld_b128<0>(x, q));
                asm volatile("" ::: "memory");
                d = dot_q4_bias_hi(wt, ld_b128<0>(x, q + 16u), d);
                const float xs = __uint_as_float(ld_b32<0>(x, q + 32u));
                const int32_t sum = static_cast<int32_t>(ld_b32<0>(x, q + 36u));
                acc[t] = fmaf(float(d - sum), sc * xs, acc[t]);
                __builtin_amdgcn_sched_barrier(0);
                asm volatile("" ::: "memory");
            }
        }
#pragma unroll
        for (uint32_t t = 0; t < kMaxM; ++t) {
            if (t >= g.m) continue;
            float z = acc[t];
            z += __shfl_xor(z, 32, 64);
            z = sum32(z);
            if (lane == 0u) {
                const uint64_t i = uint64_t(t) * g.out_stride + group * g.rows + r;
                if (g.flags & 2u) {
                    gptr<float>(g.out)[i] = z;
                } else {
                    uint32_t u = __float_as_uint(z);
                    u = (u & 0x7fffffffu) > 0x7f800000u ? u | 0x00400000u : u + 0x7fffu + ((u >> 16u) & 1u);
                    gptr<uint16_t>(g.out)[i] = static_cast<uint16_t>(u >> 16u);
                }
            }
        }
    }
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
}

VJ_V_DEV void compute_woa(const WoAArgs& a) { compute_woa_impl<false>(a, 0u, 0u, 0u, 0u); }
VJ_V_DEV void compute_woa_at(const WoAArgs& a, uint32_t bx, uint32_t group, uint32_t groups, uint32_t wave) {
    compute_woa_impl<true>(a, bx, group, groups, wave);
}

// ---------------------------------------------------------------------------------------------
// Standalone vj_woa_w4_verify_v3: LDS-staged activations.
//
// The WG's 4 waves (8 rows) all consume the same Q8 activation of `group`. Instead of every
// (row, token, block) re-reading its 48 B Q8Block from L2, the WG cooperatively copies a tile of
// kWoAStageTok tokens x kWoAStageBlk blocks (6 or 12 KiB) into LDS with coalesced dwordx4 loads, then each
// wave reads its lane's block from LDS (stride 48 B = 12 dwords: conflict-free for ds_read_b128).
// Still one weight row at a time per wave -> acc[2 rows][kWoAStageTok] only, no extra live weights.
//
// Bit-exactness: lane l still owns K blocks {l, l+64, ...} of every row in ascending order, every
// (row, token) accumulator sees the identical fmaf chain starting from 0.0f, and the dot / reduction
// code is the unchanged v3 code. Tokens are independent, so chunking tokens cannot change any result.
// All waves reach every barrier (no early return after woa_valid, which depends only on kernargs).
#ifdef VJ_VERIFY_M12
inline constexpr uint32_t kWoAStageTok = 4;
#else
inline constexpr uint32_t kWoAStageTok = 2;
#endif
inline constexpr uint32_t kWoAStageBlk = 64;   // == wave size: lane l <-> block b0 + l
inline constexpr uint32_t kWoAStageBytes = kWoAStageTok * kWoAStageBlk * sizeof(Q8Block);
static_assert(kWoAStageBytes <= 12288 && kWoAStageBlk == 64);

VJ_V_DEV void compute_woa_lds(const WoAArgs& a) {
    __shared__ alignas(16) uint8_t s_x[kWoAStageBytes];
    const auto& g = a.base;
    if (!woa_valid(a)) return;
    const uint32_t nb = g.dg / 32u, group = blockIdx.y, tid = threadIdx.x, lane = tid & 63u;
    const uint32_t row = blockIdx.x * kWoARowsPerWG + __builtin_amdgcn_readfirstlane(tid >> 6u);
    const uint32_t rows = g.rows, last = rows - 1u;
    // Rows {row, row+4}; clamped copies only feed loads, stores are predicated on the real row.
    const uint32_t r0 = row < rows ? row : last, r1 = row + 4u < rows ? row + 4u : last;
    const auto w = make_srd(g.weights);
    const auto scales = make_srd(g.weights + uint64_t(gridDim.y) * rows * (g.dg / 2u));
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
            const bool valid = lane < cnt;                 // v3: `for (b = lane; b < nb; b += 64)`
            const uint32_t b = valid ? b0 + lane : nb - 1u;
            // Weights first so their latency overlaps the staging round trip.
            const uint32_t wb0 = wrow0 + b, wb1 = wrow1 + b;
            const uint4 wt0 = ld_b128<3>(w, wb0 * 16u);
            const float sc0 = h2f(ld_b16<3>(scales, wb0 * 2u));
            // Stage: token tt occupies LDS [tt*3072, tt*3072 + cnt*48), a straight copy of the scratch.
#ifdef VJ_VERIFY_M12
            // One Wave64 per token, three contiguous 1 KiB stripes. Replicate
            // token zero of the panel for an incomplete final group.
            const unsigned tt = tid / 64u;
            const unsigned src = ((t0 + (tt < tc ? tt : 0u)) * nb + b0) * sizeof(Q8Block);
            uint4 st[3]{};
#pragma unroll
            for (unsigned j = 0; j < 3; ++j)
                if (lane + 64u * j < cnt * 3u) st[j] = ld_b128<0>(x, src + (lane + 64u * j) * 16u);
            __syncthreads();
#pragma unroll
            for (unsigned j = 0; j < 3; ++j)
                reinterpret_cast<uint4*>(s_x)[tt * 192u + lane + 64u * j] = st[j];
#else
            uint4 st[kWoAStageTok] = {};
#pragma unroll
            for (uint32_t tt = 0; tt < kWoAStageTok; ++tt) {
                const uint32_t j = tid;                    // 16 B unit within the token's tile
                if (tt < tc && j < cnt * 3u) st[tt] = ld_b128<0>(x, ((t0 + tt) * nb + b0) * sizeof(Q8Block) + j * 16u);
            }
            __syncthreads();                               // previous tile fully consumed
#pragma unroll
            for (uint32_t tt = 0; tt < kWoAStageTok; ++tt) {
                const uint32_t j = tid;
                if (tt < tc && j < cnt * 3u)
                    *reinterpret_cast<uint4*>(s_x + tt * (kWoAStageBlk * sizeof(Q8Block)) + j * 16u) = st[tt];
            }
#endif
            __syncthreads();                               // tile visible
            // Second row's weights: issued here (not before staging) to keep <= 40 VGPR with no spills.
            const uint4 wt1 = ld_b128<3>(w, wb1 * 16u);
            const float sc1 = h2f(ld_b16<3>(scales, wb1 * 2u));
            // One weight row at a time (the LDS tile is read twice, which is cheap); keeps VGPRs <= 40.
#pragma unroll
            for (uint32_t rr = 0; rr < 2u; ++rr) {
                const uint4 wt = rr ? wt1 : wt0;
                const float sc = rr ? sc1 : sc0;
#pragma unroll
                for (uint32_t tt = 0; tt < kWoAStageTok; ++tt) {   // tt >= tc: stale tile bytes, never stored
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
                    if (g.flags & 2u) {
                        gptr<float>(g.out)[i] = z;
                    } else {
                        uint32_t u = __float_as_uint(z);
                        u = (u & 0x7fffffffu) > 0x7f800000u ? u | 0x00400000u : u + 0x7fffu + ((u >> 16u) & 1u);
                        gptr<uint16_t>(g.out)[i] = static_cast<uint16_t>(u >> 16u);
                    }
                }
            }
        }
    }
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
}
} // namespace vjverify::v3

#ifndef VJ_WOA_V3_BODY_ONLY
extern "C" __global__ __launch_bounds__(256)
void vj_woa_w4_verify_prep_v3(const vjverify::v3::WoAArgs a) { vjverify::v3::prep_woa(a); }
extern "C" __global__ __launch_bounds__(256) __attribute__((amdgpu_num_vgpr(40)))
void vj_woa_w4_verify_v3(const vjverify::v3::WoAArgs a) { vjverify::v3::compute_woa_lds(a); }
#endif

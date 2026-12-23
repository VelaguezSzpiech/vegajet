// SPDX-License-Identifier: AGPL-3.0-only
#define VJ_VERIFY_HELPERS_ONLY
#include "ops/kernels/vj_ds41_verify_gu_v4.hpp"
#include "ops/kernels/vj_ds41_verify_gu_prep.hiph"

namespace vjverify::v4 {
using namespace vjverify::dev;
using u32x2 = uint32_t __attribute__((ext_vector_type(2)));

template <uint32_t MAXM> struct Tile {
    uint4 lo[MAXM * kSlabBlocks], hi[MAXM * kSlabBlocks];
    u32x2 meta[MAXM * kSlabBlocks];
    float partial[2][MAXM][2][32]; // low bit, compact owner, gate/up, row
    uint8_t owners[MAXM];
    uint32_t n;
};

// Rematerialize a physical lane without holding a workitem ID across all
// four slab loops. mbcnt counts the literal all-lanes mask, not EXEC.
VJ_V_DEV uint32_t lane64() {
    uint32_t lane;
    asm volatile("v_mbcnt_lo_u32_b32 %0, -1, 0\n\tv_mbcnt_hi_u32_b32 %0, -1, %0" : "=v"(lane));
    return lane;
}

template <bool Shared> struct Weight;
template <> struct Weight<false> { u32x3 q; uint32_t meta; };
template <> struct Weight<true> { uint4 q; uint32_t meta; };

template <bool Shared>
VJ_V_DEV Weight<Shared> load_weight(__amdgpu_buffer_rsrc_t w, uint32_t row, uint32_t b) {
    constexpr uint32_t B = v3::kGuBlocks;
    if constexpr (Shared) {
        return {ld_b128<3>(w, row + b * 16u), ld_b16<3>(w, row + B * 16u + b * 2u)};
    } else {
        return {ld_b96<3>(w, row + b * 12u), ld_b32<3>(w, row + B * 12u + (b >> 1u) * 4u)};
    }
}

template <bool Shared, uint32_t N, uint32_t MAXM>
VJ_V_DEV void step_dot(const Tile<MAXM>& t, uint32_t k, uint32_t n, Weight<Shared> w, float (&acc)[N]) {
    const float scale = h2f(w.meta);
    const float zero = Shared ? 0.0f : h2f(w.meta >> 16);
#pragma unroll
    for (uint32_t m = 0; m < N; ++m) {
        // Fixed N=1/2 have no owner-dependent control. On the fallback
        // only the compact tail is tested; no routed slot masks in K.
        if (N > 2u && m >= (Shared ? 2u : 3u) && m >= n) break;
        const uint32_t ix = m * kSlabBlocks + k;
        const uint4 lo = t.lo[ix];
        int32_t dot;
        if constexpr (Shared) dot = dot_q4_bias_lo(w.q, lo);
        else dot = dot_q3_lo(w.q.x, w.q.z, lo);
        asm volatile("" ::: "memory");
        const uint4 hi = t.hi[ix];
        if constexpr (Shared) dot = dot_q4_bias_hi(w.q, hi, dot);
        else dot = dot_q3_hi(w.q.y, w.q.z, hi, dot);
        const u32x2 meta = t.meta[ix];
        const float xs = __uint_as_float(meta.x);
        const int32_t sum = static_cast<int32_t>(meta.y);
        if constexpr (Shared) acc[m] = fmaf(scale * xs, float(dot - 8 * sum), acc[m]);
        else acc[m] = fmaf(scale * xs, fmaf(-zero, float(sum), float(dot)), acc[m]);
        asm volatile("" ::: "memory");
    }
}

// One eight-lane group per row; the two sets of waves work on gate and up
// concurrently, with the same staged activation data and two rows per group.
// This reduces logical K lanes xor 16, 8, 4; the last two adds happen after
// reading the other slabs, in exactly the V3 order.
template <bool Shared, uint32_t N, uint32_t MAXM>
VJ_V_DEV void rows(Tile<MAXM>& t, __amdgpu_buffer_rsrc_t w, uint32_t slab, uint32_t n, uint32_t wave) {
    const uint32_t phase = wave >> 1u;
    constexpr uint32_t stride = v3::kGuBlocks * (Shared ? 18u : 14u);
#pragma unroll 1
    for (uint32_t r = 0; r < 2u; ++r) {
        const uint32_t lane = lane64(), k = lane % kHighLanes;
        const uint32_t row = lane / kHighLanes + 8u * (wave & 1u) + 16u * r;
        const uint32_t off = row * stride;
        float acc[N] = {};
        if constexpr (!Shared && N == 1u) {
            // Issue two exact b96 blocks before the first dot. The two
            // FMAs still advance this lane's accumulator in increasing K.
            const uint32_t b0 = k * kSlabs + slab;
#pragma unroll 1
            for (uint32_t j = 0; j + 1u < kRounds; j += 2u) {
                const uint32_t b = b0 + j * 32u, i = k + j * kHighLanes;
                const auto cur = load_weight<false>(w, off, b);
                const auto next = load_weight<false>(w, off, b + 32u);
                step_dot(t, i, n, cur, acc);
                step_dot(t, i + kHighLanes, n, next, acc);
            }
            static_assert(kRounds % 2u == 1u);
            step_dot(t, k + (kRounds - 1u) * kHighLanes, n,
                     load_weight<false>(w, off, b0 + (kRounds - 1u) * 32u), acc);
        } else if constexpr (!Shared && N == 2u) {
            // Carry the prefetched block into the next iteration.
            const uint32_t b0 = k * kSlabs + slab;
            auto cur = load_weight<false>(w, off, b0);
#pragma unroll 1
            for (uint32_t j = 0; j < kRounds - 1u; ++j) {
                const uint32_t i = k + j * kHighLanes;
                const auto next = load_weight<false>(w, off, b0 + (j + 1u) * 32u);
                step_dot(t, i, n, cur, acc);
                cur = next;
            }
            step_dot(t, k + (kRounds - 1u) * kHighLanes, n, cur, acc);
        } else {
#pragma unroll 1
            for (uint32_t j = 0; j < kRounds; ++j) {
                const uint32_t i = k + j * kHighLanes;
                step_dot(t, i, n, load_weight<Shared>(w, off, k * kSlabs + slab + j * 32u), acc);
            }
        }
#pragma unroll
        for (uint32_t m = 0; m < N; ++m) {
            if (N > 2u && m >= (Shared ? 2u : 3u) && m >= n) break;
            const float p = sum8(acc[m]);
            if (k == 0u) {
                auto& dst = t.partial[slab & 1u][m][phase][row];
                dst = slab < 2u ? p : dst + p;
            }
        }
    }
}

template <bool Shared, uint32_t N, uint32_t MAXM>
VJ_V_DEV void slabs(Tile<MAXM>& t, __amdgpu_buffer_rsrc_t x, __amdgpu_buffer_rsrc_t w, uint32_t n, uint32_t wave) {
#pragma unroll 1
    for (uint32_t s = 0; s < kSlabs; ++s) {
        // One workitem per owner/block, disjoint rows and phases consume
        // the same LDS vectors. Only 40 bytes of each 48-byte block carry data.
        const uint32_t copy = wave * 64u + lane64();
        if (copy < n * kSlabBlocks) {
            const uint32_t m = t.owners[copy / kSlabBlocks];
            const uint32_t b = block_in_k(s, copy % kSlabBlocks);
            const uint32_t q = (m * v3::kGuBlocks + b) * sizeof(v3::Q8Block);
            const auto lo = ld_b128<0>(x, q), hi = ld_b128<0>(x, q + 16u);
            const auto meta = __builtin_amdgcn_raw_buffer_load_b64(x, q + 32u, 0u, 0u);
            t.lo[copy] = lo;
            t.hi[copy] = hi;
            t.meta[copy] = meta;
        }
        __syncthreads();
        rows<Shared, N>(t, w, s, n, wave);
        __syncthreads();
    }
}

template <uint32_t MAXM>
VJ_V_DEV void compute(const GuArgs& a) {
    const auto& g = a.gu;
    const uint32_t wave = __builtin_amdgcn_readfirstlane(threadIdx.x) >> 6u;
    if (!v3::gu_valid<false>(a) || blockDim.x != v3::kThreads || gridDim.x != verify_gu_grid(g.M) ||
        blockDim.y != 1u || blockDim.z != 1u || gridDim.y != 1u || gridDim.z != 1u) {
        if (blockIdx.x == 0u && wave == 0u && lane64() == 0u) v3::mark_status_sticky(g.status);
        return;
    }
    const uint32_t us = blockIdx.x / kVerifyOutBlocks, oblk = blockIdx.x % kVerifyOutBlocks;
    const bool shared = us == g.M * kVerifyRouted;
    const auto entry = &gptr<const v3::GuScratch>(a.scratch)->slots[us];
    const int32_t expert = __builtin_amdgcn_readfirstlane(entry->expert);
    if (expert < 0) return; // duplicate/no-route: no activation or weight reads, no barriers
    if (static_cast<uint32_t>(expert) >= g.experts) {
        if (wave == 0u && lane64() == 0u) v3::mark_status_sticky(g.status);
        return;
    }
    __shared__ Tile<MAXM> t;
    if (wave == 0u && lane64() == 0u) t.n = collect_owners(entry->pairs[0], entry->pairs[1], shared, g.M, t.owners);
    __syncthreads();
    const uint32_t n = __builtin_amdgcn_readfirstlane(t.n);
    if (!n) return;

    const auto x = make_srd(a.scratch + offsetof(v3::GuScratch, x) + (shared ? sizeof(v3::GuScratch::x[0]) : 0u));
    const bool up = wave >= 2u;
    const uint64_t wbase = shared ? (up ? g.sh_up_img : g.sh_gate_img) :
                           (up ? g.up_img : g.gate_img) + static_cast<uint64_t>(expert) * g.expert_stride;
    const auto w = make_srd(wbase + oblk * 32u * v3::kGuBlocks * (shared ? 18u : 14u));
    if (shared) slabs<true, MAXM>(t, x, w, n, wave);
    else if (n == 1u) slabs<false, 1>(t, x, w, 1u, wave);
    else if (n == 2u) slabs<false, 2>(t, x, w, 2u, wave);
    else slabs<false, MAXM>(t, x, w, n, wave);

    const uint32_t l = lane64(), i = wave * 2u + (l >> 5), lane = l & 31u;
    if (i >= n) return;
    const uint32_t m = t.owners[i];
    const float gate = t.partial[0][i][0][lane] + t.partial[1][i][0][lane];
    const float upv = t.partial[0][i][1][lane] + t.partial[1][i][1][lane];
    const float v = vswiglu(gate, upv, g.swiglu_limit);
    const float mx = max32(fabsf(v));
    const int32_t code = q8_round(v, q8_inv(mx)), sum = sum32_i32(code);
    const auto store = [&](uint32_t j, uint32_t p, int32_t c, float scale, int32_t isum) {
        const uint32_t q = (m * kVerifySlots + j) * kVerifyOutBlocks + oblk;
        gptr<int8_t>(g.eaq)[q * 32u + p] = static_cast<int8_t>(c);
        if (lane == 0u) {
            gptr<float>(g.eas)[q] = scale;
            gptr<int32_t>(g.easum)[q] = isum;
        }
    };
    if (shared) store(kVerifyRouted, perm_nibble(lane), code, q8_scale(mx), sum);
    const uint32_t mask = owner_mask(entry->pairs[0], entry->pairs[1], m);
    for (uint32_t j = 0; j < kVerifyRouted; ++j) {
        if (mask & (1u << j)) store(j, perm_stripe(lane), shared ? 0 : code, shared ? 0.0f : q8_scale(mx), shared ? 0 : sum);
    }
}

VJ_V_DEV void drain() { asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0) expcnt(0)" ::: "memory"); }
} // namespace vjverify::v4

#if VJ_VERIFY_MAXM == 4
#define VJ_GU_ENTRY vj_verify_gu_m4_v4
#define VJ_PREP_ENTRY vj_verify_gu_prep_m4_v4
#define VJ_VGPRS 40
#elif VJ_VERIFY_MAXM == 6
#define VJ_GU_ENTRY vj_verify_gu_m6_v4
#define VJ_PREP_ENTRY vj_verify_gu_prep_m6_v4
#define VJ_VGPRS 48
#else
#error "Define VJ_VERIFY_MAXM=4 or 6"
#endif
extern "C" __global__ __launch_bounds__(256) __attribute__((amdgpu_num_vgpr(VJ_VGPRS)))
void VJ_GU_ENTRY(const vjverify::v4::GuArgs a) {
    vjverify::v4::compute<VJ_VERIFY_MAXM>(a);
    vjverify::v4::drain();
}
extern "C" __global__ __launch_bounds__(256)
void VJ_PREP_ENTRY(const vjverify::v4::GuArgs a) {
    vjverify::v3::prep_gu<true>(a);
    vjverify::v4::drain();
}

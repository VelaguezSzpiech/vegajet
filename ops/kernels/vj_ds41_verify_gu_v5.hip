// SPDX-License-Identifier: AGPL-3.0-only
#define VJ_VERIFY_HELPERS_ONLY
#include "ops/kernels/vj_ds41_verify_gu_v5.hpp"
#include "ops/kernels/vj_ds41_verify_gu_prep.hiph"

namespace vjverify::v5 {
using namespace vjverify::dev;
using v3::kGuBlocks;
// AcceptMoE (VJ_DS41_ACCEPTMOE=1) and CoPrune run in the paired prep kernel (vj_ds41_verify_gu_prep.hiph)
// over the shared Workspace: prep writes the per-slot expert/pair masks, so compute only consumes the slots
// and never repeats the selector (the token-0 anchor and Eq. 6 renormalized router weights are identical).

template <bool Shared> struct Weight;
template <> struct Weight<false> { u32x3 q; uint32_t meta; };
template <> struct Weight<true> { uint4 q; uint32_t meta; };

// Keep the uniform row/K offset in the scalar MUBUF operand so only
// the half-row and lane-dependent address costs VGPRs. Q3 is exactly 12 B.
template <bool Shared>
VJ_V_DEV Weight<Shared> load_weight(__amdgpu_buffer_rsrc_t w, uint32_t off, uint32_t k, uint32_t vq, uint32_t vm) {
    if constexpr (Shared)
        return {__builtin_bit_cast(uint4, __builtin_amdgcn_raw_buffer_load_b128(w, vq, off + k * 16u, 3)),
                __builtin_amdgcn_raw_buffer_load_b16(w, vm + kGuBlocks * 16u, off + k * 2u, 3)};
    else
        return {__builtin_bit_cast(u32x3, __builtin_amdgcn_raw_buffer_load_b96(w, vq, off + k * 12u, 3)),
                __builtin_amdgcn_raw_buffer_load_b32(w, vm + kGuBlocks * 12u, off + k * 2u, 3)};
}

template <uint32_t Delta>
VJ_V_DEV uint4 load_x(__amdgpu_buffer_rsrc_t x, uint32_t v, uint32_t s) {
    return __builtin_bit_cast(uint4, __builtin_amdgcn_raw_buffer_load_b128(x, v + Delta, s, 0));
}

template <uint32_t Delta>
VJ_V_DEV uint32_t load_xmeta(__amdgpu_buffer_rsrc_t x, uint32_t v, uint32_t s) {
    return __builtin_amdgcn_raw_buffer_load_b32(x, v + Delta, s, 0);
}

// Scheduling fences inside the dot only bound ALU live ranges. Both X
// vectors are issued before the dot, without a memory clobber between them.
template <bool Shared, bool Fused>
VJ_V_DEV void step(uint4 lo, uint4 hi, float xs, int32_t sum, Weight<Shared> w, Weight<false> u, float& a, float& b) {
    if constexpr (Shared) {
        int32_t d = dot_q4_bias_lo(w.q, lo);
        __builtin_amdgcn_sched_barrier(0);
        d = dot_q4_bias_hi(w.q, hi, d);
        a = fmaf(h2f(w.meta) * xs, float(d - 8 * sum), a);
    } else {
        int32_t d = dot_q3_lo(w.q.x, w.q.z, lo), du = 0;
        __builtin_amdgcn_sched_barrier(0);
        if constexpr (Fused) {
            du = dot_q3_lo(u.q.x, u.q.z, lo);
            __builtin_amdgcn_sched_barrier(0);
        }
        d = dot_q3_hi(w.q.y, w.q.z, hi, d);
        __builtin_amdgcn_sched_barrier(0);
        if constexpr (Fused) du = dot_q3_hi(u.q.y, u.q.z, hi, du);
        a = fmaf(h2f(w.meta) * xs, fmaf(-h2f(w.meta >> 16), float(sum), float(d)), a);
        if constexpr (Fused) b = fmaf(h2f(u.meta) * xs, fmaf(-h2f(u.meta >> 16), float(sum), float(du)), b);
    }
}

// Rematerialize a physical lane without holding derived owner addresses
// (one per accumulator) across the K or row backedges.
VJ_V_DEV uint32_t lane64() {
    uint32_t lane;
    asm volatile("v_mbcnt_lo_u32_b32 %0, -1, 0\n\tv_mbcnt_hi_u32_b32 %0, -1, %0" : "=v"(lane));
    return lane;
}

struct XBlock { uint4 lo, hi; float xs; int32_t sum; };
VJ_V_DEV uint32_t activation_addr(uint32_t pair) {
    const uint32_t lane = lane64();
    return (token_for_half(pair, lane) * kGuBlocks + (lane & 31u)) * sizeof(v3::Q8Block);
}

VJ_V_DEV XBlock load_activation(__amdgpu_buffer_rsrc_t x, uint32_t pair, uint32_t k) {
    const uint32_t addr = activation_addr(pair), s = k * sizeof(v3::Q8Block);
    return {load_x<0>(x, addr, s), load_x<16>(x, addr, s), __uint_as_float(load_xmeta<32>(x, addr, s)),
            static_cast<int32_t>(load_xmeta<36>(x, addr, s))};
}

template <bool Shared, bool Fused, uint32_t N>
VJ_V_DEV void consume(__amdgpu_buffer_rsrc_t x, const uint32_t (&addr)[N], uint32_t k, uint32_t n,
                      Weight<Shared> curr, Weight<false> cur_up, XBlock x0, float (&accum)[N], float& up) {
    float xs1 = 0;
    if constexpr (!Shared && !Fused) {
        // Routed fallback has a second owner pair. Keep its scale in flight
        // while consuming the first pair rather than draining VMEM between pairs.
        __builtin_amdgcn_sched_barrier(0);
        xs1 = __uint_as_float(load_xmeta<32>(x, activation_addr(addr[1]), k * sizeof(v3::Q8Block)));
        __builtin_amdgcn_sched_barrier(0);
    }
#pragma unroll
    for (uint32_t i = 0; i < N; ++i) {
        if (i == 0u || (!Shared && i == 1u) || 2u * i < n) {
            XBlock a;
            if (i == 0u) a = x0;
            else if (!Shared && !Fused && i == 1u) {
                const uint32_t v = activation_addr(addr[i]), s = k * sizeof(v3::Q8Block);
                a = {load_x<0>(x, v, s), load_x<16>(x, v, s), xs1,
                     static_cast<int32_t>(load_xmeta<36>(x, v, s))};
            } else a = load_activation(x, addr[i], k);
            step<Shared, Fused>(a.lo, a.hi, a.xs, a.sum, curr, cur_up, accum[i], up);
            __builtin_amdgcn_sched_barrier(0);
        }
    }
}

// A single owner uses both half-waves for different rows. Otherwise the two
// halves share a weight row and consume independent owners, retaining the
// original 32 K lanes and XOR reduction tree for each dot.
template <bool Shared, bool Fused, uint32_t MAXM>
VJ_V_DEV void rows(__amdgpu_buffer_rsrc_t x, __amdgpu_buffer_rsrc_t w, __amdgpu_buffer_rsrc_t u,
                   uint32_t own, uint32_t n, uint32_t oblk, float* results) {
    constexpr uint32_t N = Fused ? 1u : MAXM / 2u;
    const uint32_t tid = threadIdx.x, lane = tid & 31u;
    const uint32_t wave = __builtin_amdgcn_readfirstlane(tid >> 6u);
    const uint32_t h = (tid >> 5u) & 1u;
    const bool single = Fused && n == 1u;
    const uint32_t half_row = single ? h : 0u;
    constexpr uint32_t stride = kGuBlocks * (Shared ? 18u : 14u);
    const uint32_t vq = half_row * stride + lane * (Shared ? 16u : 12u);
    const uint32_t vm = half_row * stride + (Shared ? lane * 2u : (lane >> 1u) * 4u);
    uint32_t addr[N];
#pragma unroll
    for (uint32_t i = 0; i < N; ++i) addr[i] = pop_owner_pair<MAXM>(own);
    const uint32_t row_base = single ? wave * 2u : wave;
#pragma unroll 1
    for (uint32_t r = 0; r < 32u; r += single ? 8u : 4u) {
        const uint32_t row = row_base + half_row + r;
        const uint32_t off = (oblk * 32u + row_base + r) * stride;
        float accum[N] = {}, up = 0;
        // Two pairs followed by the fifth K block. The lookahead is issued
        // after the current activation burst but before either dot starts.
        // This lets LLVM wait on the current X without draining the next W.
#pragma unroll 1
        for (uint32_t k = 0; k < kGuBlocks - 32u; k += 64u) {
            const auto curr = load_weight<Shared>(w, off, k, vq, vm);
            const auto cur_up = Fused ? load_weight<false>(u, off, k, vq, vm) : Weight<false>{};
            const auto x0 = load_activation(x, addr[0], k);
            __builtin_amdgcn_sched_barrier(0);
            const auto next = load_weight<Shared>(w, off, k + 32u, vq, vm);
            const auto next_up = Fused ? load_weight<false>(u, off, k + 32u, vq, vm) : Weight<false>{};
            __builtin_amdgcn_sched_barrier(0);
            consume<Shared, Fused>(x, addr, k, n, curr, cur_up, x0, accum, up);
            consume<Shared, Fused>(x, addr, k + 32u, n, next, next_up, load_activation(x, addr[0], k + 32u), accum, up);
        }
        constexpr uint32_t tail = kGuBlocks - 32u;
        const auto curr = load_weight<Shared>(w, off, tail, vq, vm);
        const auto cur_up = Fused ? load_weight<false>(u, off, tail, vq, vm) : Weight<false>{};
        consume<Shared, Fused>(x, addr, tail, n, curr, cur_up, load_activation(x, addr[0], tail), accum, up);
#pragma unroll
        for (uint32_t i = 0; i < N; ++i) {
            if (i == 0u || 2u * i < n) {
                const float a = sum32(accum[i]);
                const float b = Fused ? sum32(up) : 0.0f;
                if (lane == 0u && (single || 2u * i + h < n)) {
                    const uint32_t m = token_for_half(addr[i], lane64());
                    results[m * 32u + row] = a;
                    if constexpr (Fused) results[(MAXM + m) * 32u + row] = b;
                }
            }
        }
    }
}

template <bool Shared, uint32_t MAXM>
VJ_V_DEV void phases(const GuArgs& a, uint64_t gate, uint64_t up, uint32_t own, uint32_t n,
                     uint32_t oblk, float* results) {
    const auto x = make_srd(a.scratch + offsetof(v3::GuScratch, x) + (Shared ? sizeof(v3::GuScratch::x[0]) : 0u));
    if (!Shared && n <= 2u)
        rows<false, true, MAXM>(x, make_srd(gate), make_srd(up), own, n, oblk, results);
    else {
#pragma unroll 1
        for (uint32_t phase = 0; phase < 2; ++phase) {
            const auto w = make_srd(phase ? up : gate);
            rows<Shared, false, MAXM>(x, w, w, own, n, oblk, results + phase * MAXM * 32u);
        }
    }
}

template <uint32_t MAXM>
VJ_V_DEV void compute(const GuArgs& a) {
    const auto& g = a.gu;
    const uint32_t tid = threadIdx.x;
    if (!v3::gu_valid<false>(a) || blockDim.x != v3::kThreads || gridDim.x != verify_gu_grid(g.M) ||
        blockDim.y != 1u || blockDim.z != 1u || gridDim.y != 1u || gridDim.z != 1u) {
        if (tid == 0u && blockIdx.x == 0u) v3::mark_status_sticky(g.status);
        return;
    }
    const uint32_t us = blockIdx.x / kVerifyOutBlocks, oblk = blockIdx.x % kVerifyOutBlocks;
    const bool shared = us == g.M * kVerifyRouted;
    const auto entry = &gptr<const v3::GuScratch>(a.scratch)->slots[us];
    const v3::Slot slot{__builtin_amdgcn_readfirstlane(entry->expert),
                        {static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(entry->pairs[0])),
                         static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(entry->pairs[1]))}, 0};
    if (slot.expert < 0 || (!shared && static_cast<uint32_t>(slot.expert) >= g.experts)) return;
    // Identical readfirstlane-broadcast slot in each wave: owner dispatch and
    // the barrier reachability are uniform across the workgroup.
    const uint32_t own = owner_bits<MAXM>(slot, shared, g.M), n = __popc(own);
    if (!n) return;
    __shared__ float results[2 * MAXM * 32];
    if (shared) phases<true, MAXM>(a, g.sh_gate_img, g.sh_up_img, own, n, oblk, results);
    else {
        const uint64_t eoff = static_cast<uint64_t>(static_cast<uint32_t>(slot.expert)) * g.expert_stride;
        phases<false, MAXM>(a, g.gate_img + eoff, g.up_img + eoff, own, n, oblk, results);
    }
    __syncthreads();

    const uint32_t m = tid >> 5u, lane = tid & 31u;
    if (!(own & (1u << m))) return;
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
    if (shared) store(kVerifyRouted, perm_nibble(lane), code, q8_scale(mx), sum);
    // A VGPR-indexed pairs[] spills the slot to an LDS alloca. Select between
    // the two broadcasts first, then extract the token's routed bits.
    const uint32_t mask = ((m < 3u ? slot.pairs[0] : slot.pairs[1]) >> (6u * (m % 3u))) & 63u;
    for (uint32_t s = 0; s < kVerifyRouted; ++s) {
        if (mask & (1u << s)) store(s, perm_stripe(lane), shared ? 0 : code, shared ? 0.0f : q8_scale(mx), shared ? 0 : sum);
    }
}
} // namespace vjverify::v5

#if VJ_VERIFY_MAXM == 4
#define VJ_GU_ENTRY vj_verify_gu_m4_v5
#elif VJ_VERIFY_MAXM == 6
#define VJ_GU_ENTRY vj_verify_gu_m6_v5
#else
#error "Define VJ_VERIFY_MAXM=4 or 6"
#endif
extern "C" __global__ __launch_bounds__(256, 6) __attribute__((amdgpu_num_vgpr(40)))
void VJ_GU_ENTRY(const vjverify::v5::GuArgs a) {
    vjverify::v5::compute<VJ_VERIFY_MAXM>(a);
    asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0) expcnt(0)" ::: "memory");
}

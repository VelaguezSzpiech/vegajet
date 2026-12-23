// SPDX-License-Identifier: AGPL-3.0-only
#define VJ_MOE_PREP_HELPERS
#include "vj_ds41_verify_macro_router.hip"

namespace vjmacro {
// One wave owns an entire ordered dot. Hold only two adjacent K slices;
// issue the next triplet before consuming the current one.
__device__ __forceinline__ float pipe_dot(const Router& a, unsigned m, unsigned e, unsigned lane) {
    using namespace vjds41verifyonepass::dev;
    auto w = gptr<const U4>(a.route.w) + e * 640u + lane;
    auto x = gptr<const F4>(a.route.x) + m * 1280u + lane * 2u;
    U4 cur = w[0];
    F4 lo = x[0], hi = x[1];
    float acc = 0;
#pragma unroll
    for (unsigned i = 1; i < 10; ++i) {
        __builtin_amdgcn_sched_barrier(0);
        U4 next = w[i * 64];
        F4 l = x[i * 128], h = x[i * 128 + 1];
        __builtin_amdgcn_sched_barrier(0);
        dot4(cur.x, cur.y, lo, acc);
        dot4(cur.z, cur.w, hi, acc);
        cur = next; lo = l; hi = h;
    }
    dot4(cur.x, cur.y, lo, acc);
    dot4(cur.z, cur.w, hi, acc);
#pragma unroll
    for (unsigned mask = 32; mask; mask >>= 1) acc += __shfl_xor(acc, mask, 64);
    return acc;
}

struct PipeShared {
    unsigned last;
    int ids[72];
    unsigned key[72];
    unsigned char mask[12][136];
};
// Top-6 has six distinct valid experts per token. Thus every byte has at
// most one writer, and the shared expert has no dropped slots to zero.
__device__ __forceinline__ void pipe_schedule(const Router& a, PipeShared& s) {
    const unsigned i = threadIdx.x, M = a.route.M, np = 6 * M;
    if (i < np) s.mask[i / 6][s.ids[i]] = 1u << (i % 6);
    __syncthreads();
    const unsigned e = i < np ? s.ids[i] : 0;
    unsigned owners = 0;
    if (i < 72) {
#pragma unroll
        for (unsigned j = 0; j < 12; ++j) owners |= unsigned(s.mask[j][e] != 0) << j;
        if (i >= np || (owners & ((1u << (i / 6)) - 1))) owners = 0;
        s.key[i] = owners ? (__popc(owners) << 7) + 127 - i : 0;
    }
    __syncthreads();
    if (!owners && i != np) return;
    const unsigned key = owners ? s.key[i] : 0;
    unsigned rank = 1;
#pragma unroll 8
    for (unsigned j = 0; j < 72; ++j) rank += s.key[j] > key;
    const unsigned dst = owners ? rank : 0;
    if (M > 6) {
        auto out = gptr<vjburst::Scratch>(a.scratch);
        if (!owners) out->count = rank;
        auto& g = out->groups[dst];
        g.expert = e;
        g.owners = owners ? owners : (1u << M) - 1;
#pragma unroll
        for (unsigned j = 0; j < 12; ++j) g.masks[j] = owners ? s.mask[j][e] : 0;
    } else {
        auto& g = gptr<GuScratch>(a.scratch)->slots[dst];
        g.expert = e;
        g.pad = owners ? owners : rank;
#pragma unroll
        for (unsigned j = 0; j < 6; j += 3)
            g.pairs[j / 3] = owners ? s.mask[j][e] | (s.mask[j+1][e] << 6) | (s.mask[j+2][e] << 12) : 0;
    }
}
} // namespace vjmacro

extern "C" __global__ __launch_bounds__(512, 3) __attribute__((amdgpu_num_vgpr(40)))
void vj_verify_macro_router_pipe(vjmacro::Router a) {
    using namespace vjmacro;
    using namespace vjverify::dev;
    __shared__ PipeShared s;
    const auto& r = a.route;
    const unsigned t = threadIdx.x, lane = t & 63, wave = __builtin_amdgcn_readfirstlane(t >> 6);
    if (r.M < 2 || r.M > 12 || r.n_experts != 136 || r.dim != 5120 || r.logits_stride != 384 ||
        r.slot_stride != 6 || !r.x || !r.w || !r.logits || !r.bias || !r.ids || !r.weights || !r.count ||
        !a.scratch || !(r.gate_temp > 0) || ((r.x | r.w) & 15) || (r.logits & 3) ||
        blockDim.x != 512 || gridDim.x != 17 * r.M) return;
    const unsigned m = blockIdx.x / 17, e = (blockIdx.x % 17) * 8 + wave;
    const float dot = pipe_dot(a, m, e, lane);
    if (!lane) {
        const auto p = gptr<float>(r.logits) + m * 384 + e;
        __builtin_nontemporal_store(dot, p);
        __builtin_nontemporal_store(vj_rtr::sqrtsoftplus(dot / r.gate_temp), p + 136);
    }
    // 16 of 17 CTAs per token, 10 half-waves each: exactly 160 Q8 blocks.
    if (t < 320) {
        const unsigned b = m * 160 + (blockIdx.x % 17) * 10 + t / 32;
        if (b < (m + 1) * 160) {
            const unsigned l = t & 31;
            const float v = gptr<const float>(r.x)[b * 32 + l];
            const float mx = max32(fabsf(v));
            const int q = q8_round(v, q8_inv(mx)), sum = sum32_i32(q);
            auto dst = gptr<Q8Block>(a.scratch + (r.M > 6 ? offsetof(vjburst::Scratch, x) : offsetof(GuScratch, x)));
            auto& x = dst[b]; auto& y = dst[b + (r.M > 6 ? 12 : 6) * 160];
            x.q[perm_stripe(l)] = y.q[perm_nibble(l)] = q;
            if (!l) { x.scale = y.scale = q8_scale(mx); x.sum = y.sum = sum; }
        }
    }
    __threadfence();
    __syncthreads();
    auto cnt = gptr<unsigned>(r.count);
    if (!t) s.last = __hip_atomic_fetch_add(cnt, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) == gridDim.x - 1;
    __syncthreads();
    if (!__builtin_amdgcn_readfirstlane(s.last)) return;
    __threadfence();
    for (unsigned j = t; j < 12 * 136; j += 512) s.mask[j / 136][j % 136] = 0;
    if (t / 32 < r.M) vjds41verifyonepass::dev::top6_halfwave<true>(r, t / 32, lane, s.ids);
    __syncthreads();
    pipe_schedule(a, s);
    if (!t) __hip_atomic_store(cnt, 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    __builtin_amdgcn_s_waitcnt(0);
}

// SPDX-License-Identifier: AGPL-3.0-only
#define VJ_MOE_PREP_HELPERS
#include "vj_ds41_verify_macro_router.hip"

namespace vjmacro {
// Four experts per WG, one token. Cache the first two collapse stripes in
// LDS, recompute the remaining three to bound register pressure. Four
// CTAs pack disjoint quarters of each stripe without rereading global y.
__device__ __forceinline__ void route_token(const HcRouter& a, RouterShared& sh, unsigned groups, unsigned task) {
    const auto& h = a.hc.hc;
    const auto& r = a.route.route;
    const unsigned tid = threadIdx.x, lane = tid % 64;
    const unsigned m = task / groups, g = task % groups;
    const unsigned row = g * 4 + tid / 64;
    const auto hp = vjgc<float>(h.hc) + m * H + tid * 4;
    const F4 p = load4(vjgc<float>(h.pre_in) + m * 4);
    auto buf = reinterpret_cast<F4*>(sh.sy);
    F4 q{};
#pragma nounroll
    for (unsigned k = 0; k < 5; ++k) {
        const F4 z = collapse4(p, hp + k * 1024);
        if (k < 2) buf[k * 256 + tid] = z;
#pragma unroll
        for (int j = 0; j < 4; ++j) q[j] = fmaf(z[j], z[j], q[j]);
        __builtin_amdgcn_sched_barrier(0);
    }
    float x2 = ::reduce(q, sh.red, tid);
    if (!tid) sh.inv[0] = 1.f / sqrtf(x2 / D + h.norm_eps);
    __syncthreads();
    const float iv = sh.inv[0];
    const auto wp = gptr<const U4>(r.w) + (row < r.n_experts ? row : 0) * 640 + lane;
    float acc = 0;
#pragma nounroll
    for (unsigned k = 0; k < 5; ++k) {
        const unsigned c = k * 1024 + tid * 4;
        F4 z = (k < 2 ? buf[k * 256 + tid] : collapse4(p, hp + k * 1024)) * iv;
        if (h.norm_w) z *= load4(vjgc<float>(h.norm_w) + c);
        if (!g) *reinterpret_cast<VJG<F4>>(vjg<float>(h.y) + m * D + c) = z;
        buf[tid] = z;
        __syncthreads();
        using vjds41verifyonepass::dev::dot4;
#pragma nounroll
        for (unsigned j = 0; j < 2; ++j) {
            const U4 w = wp[k * 128 + j * 64];
            dot4(w.x, w.y, buf[lane * 2 + j * 128], acc);
            dot4(w.z, w.w, buf[lane * 2 + j * 128 + 1], acc);
        }
        if (g < 4) {
            const unsigned sub = tid % 32, b = m * v3::kGuBlocks + k * 32 + g * 8 + tid / 32;
            const float v = sh.sy[g * 256 + tid];
            const float mx = max32(fabsf(v));
            const int code = q8_round(v, q8_inv(mx)), sum = sum32_i32(code);
#ifdef VJ_MOE_PREP_WIDE
            using Scratch = vjburst::Scratch;
            constexpr unsigned rows = vjburst::width;
#else
            using Scratch = GuScratch;
            constexpr unsigned rows = 6;
#endif
            auto dst = gptr<Q8Block>(a.route.scratch + offsetof(Scratch, x));
            auto& x = dst[b];
            auto& y = dst[b + rows * v3::kGuBlocks];
            x.q[perm_stripe(sub)] = y.q[perm_nibble(sub)] = code;
            if (!sub) { x.scale = y.scale = q8_scale(mx); x.sum = y.sum = sum; }
        }
        __syncthreads();
    }
#pragma unroll
    for (unsigned mask = 32; mask; mask >>= 1) acc += __shfl_xor(acc, mask, 64);
    if (!lane && row < r.n_experts) {
        auto out = gptr<float>(r.logits) + m * r.logits_stride + row;
        __builtin_nontemporal_store(acc, out);
        __builtin_nontemporal_store(vj_rtr::sqrtsoftplus(acc / r.gate_temp), out + r.n_experts);
    }
    finish_router(a, sh, groups * r.M);
}
} // namespace vjmacro

extern "C" __global__ __launch_bounds__(256, 5) __attribute__((amdgpu_num_vgpr(40)))
#ifdef VJ_MOE_PREP_WIDE
void vj_ds41_verify_moe_prep_fused12(vjmacro::HcRouter a) {
    if (a.route.route.M != vjburst::width) return;
#else
void vj_ds41_verify_moe_prep_fused(vjmacro::HcRouter a) {
#endif
    __shared__ vjmacro::RouterShared sh;
    // Issue the independent projection WGs first so their Sinkhorn tail
    // can overlap the router instead of extending its critical path.
    const unsigned groups = (a.route.route.n_experts + 3) / 4;
    const unsigned mix = 25 * ((a.route.route.M + 2) / 3);
    if (blockIdx.x >= mix) {
        const auto& h = a.hc.hc;
        const unsigned tiles = (h.flags & sp::kMixArV4) ? sp::kArV4Tiles :
                               (h.flags & sp::kMixArV2) ? sp::kArV2Tiles : vjds41batch::kTiles;
        const unsigned l = threadIdx.x % 64;
        if (!__ballot(l < tiles && vjgc<sp::Scratch>(h.scratch)->failed[l]) && !*vjgc<unsigned>(h.status))
            vjmacro::route_token(a, sh, groups, blockIdx.x - mix);
    } else vjmacro::hc_router6_hc(a, sh, 0);
    __builtin_amdgcn_s_waitcnt(0);
}

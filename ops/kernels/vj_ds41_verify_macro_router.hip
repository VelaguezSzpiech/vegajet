// SPDX-License-Identifier: AGPL-3.0-only
#define VJ_VERIFY_MAXM 6
#define VJ_COMPACT_SCHEDULE_ONLY
#include "vj_ds41_verify_gu_compact.hip"
#define VJ_VERIFY_M12
#include "vj_ds41_verify_macro.hpp"

namespace vjmacro {
// Each router WG packs disjoint stripes of the same normalized FP32 row.
// Neither the router nor its last-arrival WG reads these bytes. Only the
// following barriered GU dispatch consumes them.
__device__ __forceinline__ void activations(Router a) {
    using namespace vjverify;
    using namespace vjverify::dev;
    const unsigned lane = threadIdx.x % 32, M = a.route.M;
    const bool wide = M > 6;
    const unsigned blocks = v3::kGuBlocks;
    const auto addr = a.scratch + (wide ? offsetof(vjburst::Scratch, x) : offsetof(v3::GuScratch, x));
    const auto dst = gptr<v3::Q8Block>(addr);
    for (unsigned b = blockIdx.x * 8 + threadIdx.x / 32; b < M * blocks; b += gridDim.x * 8) {
        const float v = gptr<const float>(a.route.x)[b * 32 + lane];
        const float mx = max32(fabsf(v));
        const int q = q8_round(v, q8_inv(mx)), sum = sum32_i32(q);
        auto& x = dst[b];
        auto& y = dst[b + (wide ? 12 : 6) * blocks];
        x.q[perm_stripe(lane)] = y.q[perm_nibble(lane)] = q;
        if (!lane) {
            x.scale = y.scale = q8_scale(mx);
            x.sum = y.sum = sum;
        }
    }
}
__device__ __forceinline__ void schedule(Router a, const int* ids, void* work) {
    const unsigned tid = threadIdx.x, np = 6 * a.route.M;
    using vjverify::dev::gptr;
    if (a.route.M <= 6) {
        auto tmp = reinterpret_cast<vjverify::v3::Slot*>(work);
        vjverify::compact::Schedule::build_ws(ids, np, gptr<vjverify::v3::GuScratch>(a.scratch), tmp);
        return;
    }
    // The last eight routes of M12 do not fit a single Wave64 ballot.
    // Reuse the completed router weight LDS as the schedule workspace.
    auto tmp = reinterpret_cast<vjburst::Group*>(work);
    if (tid <= np) vjburst::collect(ids, np, tid, tmp[tid]);
    __syncthreads();
    if (tid <= np && tmp[tid].owners) {
        const auto s = gptr<vjburst::Scratch>(a.scratch);
        // Lexicographic (population, reverse index) key. Dead candidates
        // score <128, shared ranks after every live group and before dead.
        const unsigned key = tid == np ? 127u : (__popc(tmp[tid].owners) << 7) + (127u - tid);
        unsigned pos = 1;
#pragma unroll 4
        for (unsigned j = 0; j < np; ++j)
            pos += ((__popc(tmp[j].owners) << 7) + (127u - j)) > key;
        if (tid == np) s->count = pos;
        auto& dst = s->groups[tid == np ? 0 : pos];
        dst.expert = tmp[tid].expert;
        dst.owners = tmp[tid].owners;
        for (unsigned m = 0; m < a.route.M; ++m)
            dst.masks[m] = tmp[tid].masks[m];
    }
}
} // namespace vjmacro
#define VJ_MACRO_ROUTER
#include "vj_ds41_verify_router_onepass.hip"
// VJ_DS41_VERIFY_MACRO_FUSED=1: compact standalone router and the non-spinning
// HC-boundary + router fusion.  Both use the 4-wave CTA geometry above.
#define VJ_HC_HELPERS_ONLY
#define VJ_HC_COMBINED
#include "ops/kernels/vj_ds41_verify_hc_split_m.hip"

namespace vjmacro {
using namespace vjverify;
using namespace vjverify::dev;
using U4 = vjds41verifyonepass::dev::U4;
using F4 = vjds41verifyonepass::dev::F4;
using vjverify::v3::GuScratch;
using vjverify::v3::Q8Block;
namespace v3 = vjverify::v3;

__device__ __forceinline__ void hc_partial(F4 a, float* red, unsigned tid) {
    float x = (a[0] + a[1]) + (a[2] + a[3]);
    x += xor32<16>(x); x += xor32<8>(x); x += xor32<4>(x);
    x += xor32<2>(x);  x += xor32<1>(x);
    if (!(tid & 31u)) red[tid / 32] = x;
}
__device__ __forceinline__ float hc_finish(const float* r) {
    return vjhcmega::ordered8(r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7]);
}
__device__ __forceinline__ void activ6_v2(const Router& a, unsigned rb, unsigned nrb) {
    unsigned t = threadIdx.x;
    asm volatile("" : "+v"(t));
    const unsigned lane = t & 31u, M = a.route.M;
    const auto dst = gptr<Q8Block>(a.scratch + offsetof(GuScratch, x));
    for (unsigned b = rb * 8u + t / 32u; b < M * v3::kGuBlocks; b += nrb * 8u) {
        const float v = gptr<const float>(a.route.x)[b * 32u + lane];
        const float mx = max32(fabsf(v));
        const int q = q8_round(v, q8_inv(mx)),
                  sum = sum32_i32(q);
        auto& x = dst[b];
        auto& y = dst[b + 6u * v3::kGuBlocks];
        x.q[perm_stripe(lane)] = y.q[perm_nibble(lane)] = q;
        if (!lane) { x.scale = y.scale = q8_scale(mx); x.sum = y.sum = sum; }
    }
}
__device__ __forceinline__ void sched6_v2(const Router& a, const int* ids, void* work) {
    auto tmp = reinterpret_cast<v3::Slot*>(work);
    vjverify::compact::Schedule::build_ws(ids, 6u * a.route.M, gptr<GuScratch>(a.scratch), tmp);
}
struct alignas(16) RouterShared {
    union {
        float sy[2560];
#ifdef VJ_MOE_PREP_WIDE
        struct { int ids[72]; vjburst::Group tmp[73]; } t;
#else
        struct { int ids[72]; v3::Slot tmp[73]; } t;
#endif
    };
    float red[24];
    float inv[6];
    uint32_t last, won;
};
static_assert(sizeof(RouterShared) <= 12288, "macro router shared cap");
struct alignas(16) RouterV2Shared {
    struct { int ids[72]; v3::Slot tmp[73]; } t;
    uint32_t last;
};

__device__ __forceinline__ void hc_router6_hc(const HcRouter& a, RouterShared& sh, unsigned rwgs) {
    const auto& h = a.hc.hc;
    const unsigned tid = threadIdx.x, hi = blockIdx.x - rwgs;
    const unsigned tgc = (h.M + 2u) / 3u;
    const unsigned dots = 24u * tgc;
#ifdef VJ_MOE_PREP_WIDE
    const auto tmp = vjg<vjds41split::ScratchRows<vjburst::width>>(h.scratch);
#else
    const auto tmp = vjg<vjds41split::Scratch>(h.scratch);
#endif
    const unsigned tiles = (h.flags & vjds41split::kMixArV4) ? vjds41split::kArV4Tiles :
                           (h.flags & vjds41split::kMixArV2) ? vjds41split::kArV2Tiles : vjds41batch::kTiles;
    const unsigned lane64 = tid & 63u;
    if (__ballot(lane64 < tiles && tmp->failed[lane64])) {
        if (!tid && blockIdx.x == rwgs) *vjg<unsigned>(h.status) |= 2u;
        return;
    }
    if (*vjgc<unsigned>(h.status)) return;
    unsigned tg; bool x2blk;
    if (hi < dots) { tg = hi / 24u; x2blk = false; } else { tg = hi - dots; x2blk = true; }
    const unsigned m0 = tg * 3u, row = hi - tg * 24u;
    const unsigned m1 = m0 + 1u < h.M ? m0 + 1u : m0;
    const unsigned m2 = m0 + 2u < h.M ? m0 + 2u : m0;
    const auto he = vjgc<float>(h.hc) + tid * 4u;
    F4 a0{}, a1{}, a2{};
    if (!x2blk) {
        const auto we = vjgc<float>(h.hc_fn) + row * H + tid * 4u;
#pragma unroll 1
        for (unsigned off = 0; off < H; off += 1024u) {
            const F4 w = load4(we + off);
            const F4 x0 = load4(he + m0 * H + off);
            const F4 x1 = load4(he + m1 * H + off);
            const F4 x2 = load4(he + m2 * H + off);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                a0[j] = fmaf(x0[j], w[j], a0[j]);
                a1[j] = fmaf(x1[j], w[j], a1[j]);
                a2[j] = fmaf(x2[j], w[j], a2[j]);
            }
        }
    } else {
#pragma unroll 1
        for (unsigned off = 0; off < H; off += 1024u) {
            const F4 x0 = load4(he + m0 * H + off);
            const F4 x1 = load4(he + m1 * H + off);
            const F4 x2 = load4(he + m2 * H + off);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                a0[j] = fmaf(x0[j], x0[j], a0[j]);
                a1[j] = fmaf(x1[j], x1[j], a1[j]);
                a2[j] = fmaf(x2[j], x2[j], a2[j]);
            }
        }
    }
    hc_partial(a0, &sh.red[0], tid); hc_partial(a1, &sh.red[8], tid); hc_partial(a2, &sh.red[16], tid);
    __syncthreads();
    if (!tid) {
        if (m0 < h.M) { if (x2blk) tmp->row[m0].x2 = hc_finish(&sh.red[0]); else tmp->row[m0].dot[row] = hc_finish(&sh.red[0]); }
        if (m0 + 1u < h.M) { if (x2blk) tmp->row[m0 + 1u].x2 = hc_finish(&sh.red[8]); else tmp->row[m0 + 1u].dot[row] = hc_finish(&sh.red[8]); }
        if (m0 + 2u < h.M) { if (x2blk) tmp->row[m0 + 2u].x2 = hc_finish(&sh.red[16]); else tmp->row[m0 + 2u].dot[row] = hc_finish(&sh.red[16]); }
        __threadfence();
        unsigned wm = 0;
        for (unsigned t = 0; t < 3u; ++t)
            if (m0 + t < h.M && atomicInc(vjg<unsigned>(a.hc.arrivals) + m0 + t, 24u) == 24u) wm |= 1u << t;
        sh.won = wm;
    }
    __syncthreads();
    const unsigned wm = sh.won;
    if (wm && tid < 32u) {
        __threadfence();
        for (unsigned t = 0; t < 3u; ++t)
            if ((wm >> t) & 1u) sinkhorn(h, &tmp->row[m0 + t], m0 + t, tid);
    }
}

__device__ __forceinline__ void finish_router(const HcRouter&, RouterShared&, unsigned);
__device__ __forceinline__ void hc_router6_router(const HcRouter& a, RouterShared& sh) {
    const auto& r = a.route.route;
    const auto& h = a.hc.hc;
    const unsigned tid = threadIdx.x, lane = tid & 63u, wave = tid >> 6;
    const unsigned n8 = r.dim >> 3, E = r.n_experts, M = r.M;
    const unsigned rwgs = (E + 3u) / 4u;
    const unsigned row = blockIdx.x * 4u + wave;
    const unsigned chunks = (n8 + 63u) / 64u;
#pragma unroll 1
    for (unsigned m = 0; m < M; ++m) {
        const F4 p = load4(vjgc<float>(h.pre_in) + m * 4u);
        {
            F4 q{};
            const auto hp = vjgc<float>(h.hc) + m * H;
#pragma unroll 1
            for (unsigned k = 0; k < 5u; ++k) {
                const auto q4 = hp + tid * 4u + k * 1024u;
                const F4 x = load4(q4), y = load4(q4 + D);
                F4 z;
#pragma unroll
                for (int j = 0; j < 4; ++j) z[j] = fmaf(p[0], x[j], p[1] * y[j]);
                const F4 u = load4(q4 + 2u * D), v = load4(q4 + 3u * D);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float zz = z[j] + fmaf(p[2], u[j], p[3] * v[j]);
                    q[j] = fmaf(zz, zz, q[j]);
                }
            }
            const float x2 = ::reduce(q, sh.red, tid);
            if (!tid) sh.inv[m] = 1.f / sqrtf(x2 / D + h.norm_eps);
        }
        __syncthreads();
        const float iv = sh.inv[m];
        float acc = 0.f;
#pragma unroll 1
        for (unsigned c0 = 0; c0 < chunks; c0 += 4u) {
            const unsigned nph = (chunks - c0 < 4u) ? (chunks - c0) : 4u;
            const unsigned groups = nph * 128u;
            const auto hps = vjgc<float>(h.hc) + m * H;
#pragma unroll 1
            for (unsigned g = tid; g < groups; g += 256u) {
                const unsigned elem = c0 * 512u + g * 4u;
                const auto q4 = hps + elem;
                const F4 x = load4(q4), y = load4(q4 + D);
                F4 z;
#pragma unroll
                for (int j = 0; j < 4; ++j) z[j] = fmaf(p[0], x[j], p[1] * y[j]);
                const F4 u = load4(q4 + 2u * D), v = load4(q4 + 3u * D);
#pragma unroll
                for (int j = 0; j < 4; ++j) z[j] = (z[j] + fmaf(p[2], u[j], p[3] * v[j])) * iv;
                if (h.norm_w) {
                    const F4 nw = load4(vjgc<float>(h.norm_w) + elem);
#pragma unroll
                    for (int j = 0; j < 4; ++j) z[j] = z[j] * nw[j];
                }
                *reinterpret_cast<F4*>(&sh.sy[g * 4u]) = z;
                if (blockIdx.x == 0)
                    *reinterpret_cast<VJG<F4>>(vjg<float>(h.y) + (size_t)m * D + elem) = z;
            }
            __syncthreads();
            if (row < E) {
                const vjds41verifyonepass::dev::Global<const U4> wrow =
                    reinterpret_cast<vjds41verifyonepass::dev::Global<const U4>>(r.w) + static_cast<size_t>(row) * n8;
#pragma unroll 1
                for (unsigned il = 0; il < nph; ++il) {
                    const unsigned c = lane + 64u * (c0 + il);
                    if (c >= n8) continue;
                    const U4 wv = wrow[c];
                    const F4 ya = *reinterpret_cast<const F4*>(&sh.sy[il * 512u + lane * 8u]);
                    const F4 yb = *reinterpret_cast<const F4*>(&sh.sy[il * 512u + lane * 8u + 4u]);
                    U4 w = wv;
                    vjds41verifyonepass::dev::dot4(w.x, w.y, ya, acc);
                    vjds41verifyonepass::dev::dot4(w.z, w.w, yb, acc);
                }
            }
            __syncthreads();
        }
        if (row < E) {
#pragma unroll
            for (unsigned mask = 32u; mask; mask >>= 1) acc += __shfl_xor(acc, mask, 64);
            if (!lane) {
                unsigned mm = m, rr = row;
                asm volatile("" : "+v"(mm), "+v"(rr));
                const uint64_t lva = r.logits + 4ull * ((size_t)mm * r.logits_stride + rr);
                const auto lr = gptr<float>(lva);
                __builtin_nontemporal_store(acc, lr);
                __builtin_nontemporal_store(vj_rtr::sqrtsoftplus(acc / r.gate_temp), lr + E);
            }
        }
    }
    if (blockIdx.x == 0) {
        __threadfence();
        __syncthreads();
        const auto dst = gptr<Q8Block>(a.route.scratch + offsetof(GuScratch, x));
        const auto yp = gptr<const float>(h.y);
        const unsigned warp = tid >> 5, l32 = tid & 31u;
        const unsigned total = M * v3::kGuBlocks;
        for (unsigned b = warp; b < total; b += 8u) {
            const float v = yp[b * 32u + l32];
            const float mx = max32(fabsf(v));
            const int q = q8_round(v, q8_inv(mx)),
                      sum = sum32_i32(q);
            auto& xb = dst[b];
            auto& yb = dst[b + 6u * v3::kGuBlocks];
            xb.q[perm_stripe(l32)] = yb.q[perm_nibble(l32)] = q;
            if (!l32) { xb.scale = yb.scale = q8_scale(mx); xb.sum = yb.sum = sum; }
        }
    }
    finish_router(a, sh, rwgs);
}
__device__ __forceinline__ void finish_router(const HcRouter& a, RouterShared& sh, unsigned rwgs) {
    const auto& r = a.route.route;
    const unsigned tid = threadIdx.x, M = r.M;
    __threadfence();
    __syncthreads();
    if (tid == 0) {
        auto cnt = gptr<uint32_t>(r.count);
        const uint32_t old = __hip_atomic_fetch_add(cnt, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        sh.last = (old == rwgs - 1u) ? 1u : 0u;
    }
    __syncthreads();
    if (__builtin_amdgcn_readfirstlane(sh.last) == 0u) return;
    __threadfence();
    unsigned t2 = threadIdx.x;
    asm volatile("" : "+v"(t2));
    const unsigned lane2 = t2 & 63u, slot = (t2 >> 6) * 2u + ((t2 >> 5) & 1u);
    for (unsigned m = slot; m < M; m += 8u)
        vjds41verifyonepass::dev::top6_halfwave(r, m, lane2, sh.t.ids);
    __syncthreads();
#ifdef VJ_MOE_PREP_WIDE
    schedule(a.route, sh.t.ids, sh.t.tmp);
#else
    sched6_v2(a.route, sh.t.ids, sh.t.tmp);
#endif
    if (tid == 0) {
        auto cnt = gptr<uint32_t>(r.count);
        __hip_atomic_store(cnt, 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    }
}
} // namespace vjmacro

#if !defined(VJ_MOE_PREP_HELPERS) && !defined(VJ_MACRO_STANDALONE)
extern "C" __global__ __launch_bounds__(256, 5) __attribute__((amdgpu_num_vgpr(40)))
void vj_verify_macro_router_v2(vjmacro::Router a) {
    using namespace vjmacro;
    using namespace vjverify::dev;
    __shared__ RouterV2Shared sh;
    const auto& r = a.route;
    if (r.M < 2u || r.M > 6u || r.n_experts < 6u || r.n_experts > 192u || r.dim != 5120u ||
        r.slot_stride < 6u || r.logits_stride < 2u * r.n_experts || !r.x || !r.w || !r.logits || !r.bias ||
        !r.ids || !r.weights || !r.count || !(r.gate_temp > 0.0f) || ((r.x | r.w) & 15u) || (r.logits & 3u)) return;
    const unsigned tid = threadIdx.x, lane = tid & 63u, wave = tid >> 6;
    const unsigned n8 = r.dim >> 3, nf4 = r.dim >> 2, E = r.n_experts, M = r.M;
    const unsigned task = blockIdx.x * 4u + wave, total = E * M;
    if (task < total) {
        const unsigned tok = task / E, row = task - tok * E;
        const vjds41verifyonepass::dev::Global<const vjds41verifyonepass::dev::U4> wrow =
            reinterpret_cast<vjds41verifyonepass::dev::Global<const vjds41verifyonepass::dev::U4>>(r.w) + static_cast<size_t>(row) * n8;
        const vjds41verifyonepass::dev::Global<const vjds41verifyonepass::dev::F4> xr =
            reinterpret_cast<vjds41verifyonepass::dev::Global<const vjds41verifyonepass::dev::F4>>(r.x) + static_cast<size_t>(tok) * nf4;
        float acc = 0.f;
        const unsigned nchunk = (n8 + 63u) / 64u;
#pragma unroll 1
        for (unsigned i = 0; i < nchunk; ++i) {
            const unsigned c = lane + 64u * i;
            if (c >= n8) continue;
            const auto wv = wrow[c];
            const auto xa = xr[c * 2u], xb = xr[c * 2u + 1u];
            auto w = wv;
            vjds41verifyonepass::dev::dot4(w.x, w.y, xa, acc);
            vjds41verifyonepass::dev::dot4(w.z, w.w, xb, acc);
        }
#pragma unroll
        for (unsigned mask = 32u; mask; mask >>= 1) acc += __shfl_xor(acc, mask, 64);
        if (!lane) {
            unsigned tt = tok, rr = row;
            asm volatile("" : "+v"(tt), "+v"(rr));
            const uint64_t lva = r.logits + 4ull * ((size_t)tt * r.logits_stride + rr);
            const auto lr = gptr<float>(lva);
            __builtin_nontemporal_store(acc, lr);
            __builtin_nontemporal_store(vj_rtr::sqrtsoftplus(acc / r.gate_temp), lr + E);
        }
    }
    activ6_v2(a, blockIdx.x, gridDim.x);
    __threadfence();
    __syncthreads();
    if (tid == 0) {
        auto cnt = gptr<uint32_t>(r.count);
        const uint32_t old = __hip_atomic_fetch_add(cnt, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        sh.last = (old == gridDim.x - 1u) ? 1u : 0u;
    }
    __syncthreads();
    if (__builtin_amdgcn_readfirstlane(sh.last) == 0u) return;
    __threadfence();
    unsigned t2 = threadIdx.x;
    asm volatile("" : "+v"(t2));
    const unsigned lane2 = t2 & 63u, slot = (t2 >> 6) * 2u + ((t2 >> 5) & 1u);
    for (unsigned m = slot; m < M; m += 8u)
        vjds41verifyonepass::dev::top6_halfwave(r, m, lane2, sh.t.ids);
    __syncthreads();
    sched6_v2(a, sh.t.ids, sh.t.tmp);
    if (tid == 0) {
        auto cnt = gptr<uint32_t>(r.count);
        __hip_atomic_store(cnt, 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    }
    __builtin_amdgcn_s_waitcnt(0);
}

extern "C" __global__ __launch_bounds__(256, 5) __attribute__((amdgpu_num_vgpr(40)))
void vj_verify_macro_hc_router6(vjmacro::HcRouter a) {
    __shared__ vjmacro::RouterShared sh;
    // Host fold_hc_router validates M=2..6, 5120-column, cached-sigma and OutF32 shape before launch.
    const unsigned rwgs = (a.route.route.n_experts + 3u) / 4u;
    if (blockIdx.x < rwgs) vjmacro::hc_router6_router(a, sh);
    else vjmacro::hc_router6_hc(a, sh, rwgs);
    __builtin_amdgcn_s_waitcnt(0);
}
#endif

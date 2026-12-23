// SPDX-License-Identifier: AGPL-3.0-only
// vj_ds41_hc_boundary_fused -- the Attn->FFN mHC layer boundary in ONE launch (VJ_DS41_FUSE_BOUNDARY=1).
//
// Replaces, for one backbone block:
//     vj_ds41_hc_post_ar_fused(Attn site)   { BAR0 AllReduce of wo_b + y = apost * f + acomb * H }
//   + vj_ds41_hc_pre_fused(FFN site)        { HcNorm + 24-mix GEMV + Sinkhorn-20 + hc_pre + RMSNorm + quant }
// with one kernel that reduces the Attn partial in place, updates the 4-stream residual H [4][dim], and immediately
// computes the FFN hc_pre outputs by streaming the updated H, without re-launching.
//
// Grid: max(tiles, 25) workgroups of 256 threads (20 tiles + 5 extra workgroups for dim = 5120, tile_rows = 256):
//   * phase 1 (WG 0..tiles-1): one spatial tile per WG pushes its wo_b partial to the TP<=3 BAR0 receive banks,
//     drains its own stores, publishes the tile flag with the mandatory `s_waitcnt vmcnt(0); __threadfence_system()`
//     (vegajet::bar0::leader_publish), waits on every sender wrap-safely, reduces in fixed card order 0,1,2 and
//     applies Attn hc_post over H in place (every lane reads its 4 residual streams before writing any of them).
//   * grid barrier (scratch line; epoch = unique per launch sense): all WGs arrive after H is fully written.
//   * phase 2 (WG 0..23): one hc_fn row per WG. Each streams the updated H and its row with the canonical
//     two-deep b128 reduction tree of vj_ds41_hc_pre_fused (HcNorm sum-of-squares + mix dot), writes the raw dot
//     into pre/post/comb and the last arriving WG runs Sinkhorn-20 and overwrites them with the final coefficients.
//   * collapse lane (WG 24): concurrently computes y = sum_k pre_in[k] * H[k][d] in LDS, runs the fp32 RMSNorm
//     (rms_norm_eps = 1e-20, optional gamma; norm_w == 0 keeps the rmsnorm_absorb folded-scale parity) and emits
//     the fp32 / bf16 / int8+scale / Q8_1 activation image selected by flags.
//
// Exact arithmetic matches vj_ds41_hc_math.hpp / vj_ds41_fused_math.hpp: sigmoid pre + hc_eps, 2*sigmoid post,
// row softmax + hc_eps, 20 Sinkhorn sweeps, fp32 rsqrt for the norm. The by-value kernarg is 256 B
// (vjds41spec::HcBoundaryArgs), so the fast-prefill per-token BatchDispatch path holds it without overflow.
// VJ_HC_BOUNDARY_MEGA builds a separate opt-in object with the same ABI and BAR0 tile geometry.
// Its two WGs per mix row preserve all eight original half-wave sums and merge in original order.
#include <hip/hip_runtime.h>
#include <stdint.h>

#include "vj_ds41_fused_math.hpp"
#include "vj_ds41_hc_math.hpp"
#include "ops/kernels/vj_bar0_direct_push.hiph"
#include "ops/kernels/vj_ds41_spec_abi.hpp"

#if defined(VJ_HC_BOUNDARY_V3)
#include "vj_ds41_hc_boundary_v3.hpp"
#endif

#define VJ_HC_BOUNDARY_MAX_DIM 5120u
#if defined(VJ_WOB_T64) || defined(VJ_WOB_T59)
#define VJ_HC_BOUNDARY_MAX_TILES 64u
#else
#define VJ_HC_BOUNDARY_MAX_TILES 40u
#endif

#if defined(VJ_HC_BOUNDARY_MEGA)
#include "vj_ds41_hc_mega.hpp"
#endif

namespace {

enum : uint32_t { kStatusTimeout = 2u, kStatusBadArgs = 1u, kMixArrivalWord = 32u };
constexpr uint32_t kMaxRanks = 3u;
#if defined(VJ_HC_BOUNDARY_V3)
struct DrainOnExit {
    __device__ __forceinline__ ~DrainOnExit() { vegajet::bar0::drain_own_stores(); }
};
#endif

__device__ __forceinline__ float warp32_max(float x) {
    x = fmaxf(x, __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(x), 0x401F)));
    x = fmaxf(x, __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(x), 0x201F)));
    x = fmaxf(x, __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(x), 0x101F)));
    x = fmaxf(x, __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(x), 0x081F)));
    return fmaxf(x, __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(x), 0x041F)));
}

__device__ __forceinline__ float warp32_sum(float x) {
    for (uint32_t s = 16u; s >= 1u; s >>= 1u) x += __shfl_xor(x, static_cast<int>(s), 32);
    return x;
}

template <bool kGlc>
__device__ __forceinline__ float4 ld_f4(VJGC<float> p) {
    using U4 = uint32_t __attribute__((ext_vector_type(4)));
    if (kGlc) {
        const U4 w = __builtin_nontemporal_load(reinterpret_cast<VJGC<U4>>(reinterpret_cast<uint64_t>(p)));
        return __builtin_bit_cast(float4, w);
    }
    const U4 w = *reinterpret_cast<VJGC<U4>>(p);
    return __builtin_bit_cast(float4, w);
}

#if defined(VJ_HC_BOUNDARY_MEGA)
__device__ __forceinline__ float wire_h2f(uint16_t h) {
    // Native widening is exact for finite inputs (including subnormals); preserve NaN sign/payload
    // without depending on the conversion instruction's treatment of signaling NaNs.
    const uint32_t bits = h;
    const uint32_t nan_bits = ((bits & 0x8000u) << 16u) | 0x7f800000u | ((bits & 0x3ffu) << 13u);
    const float conv = __half2float(__ushort_as_half(h));
    return (bits & 0x7fffu) > 0x7c00u ? vjf::as_f32(nan_bits) : conv;
}
#define VJ_HCB_WIDEN wire_h2f
namespace mg = vjhcmega;

__device__ __forceinline__ float ordered_partials(uint64_t scratch, uint32_t word) {
    const VJGC<float> p = vjgc<float>(scratch) + word;
    const float4 lo = ld_f4<true>(p), hi = ld_f4<true>(p + 4);
    return mg::ordered8(lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w);
}

template <bool Row, uint32_t J>
__device__ __forceinline__ float gather(float v) {
#if defined(VJ_HC_BOUNDARY_V3)
    if constexpr (Row)
        return __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), vjhcboundaryv3::kRowBroadcast<J>, 0xf, 0xf, true));
#endif
    return __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), mg::kGather<Row, J>));
}

template <bool Row>
__device__ __forceinline__ float gather_sum(float v) {
    float r = gather<Row, 0>(v) + gather<Row, 1>(v);
    r += gather<Row, 2>(v);
    r += gather<Row, 3>(v);
    return r;
}
#else
#define VJ_HCB_WIDEN vjf::h2f
#endif

__device__ __forceinline__ bool boundary_abort(uint64_t status) {
    if (!status) return false;
    return (vjf::ld_u32<true>(vjgc<uint32_t>(status)) & 2u) != 0u;
}

// One-slot grid barrier on the first 128 B of scratch (counter at +0, release sense at +64), epoch as sense.
// Mega counts only H writers; extra WGs only wait. The last writer resets the counter and publishes the epoch.
__device__ __forceinline__ bool boundary_grid_barrier(const vjds41spec::HcBoundaryArgs& a, uint32_t nwg
#if defined(VJ_HC_BOUNDARY_MEGA)
                                                       , bool writes
#endif
                                                       ) {
#if defined(VJ_HC_BOUNDARY_MEGA)
    if (writes) {
        vegajet::bar0::drain_own_stores();
        __syncthreads();
    }
#else
    vegajet::bar0::drain_own_stores();
    __syncthreads();
#endif
#if defined(VJ_HC_BOUNDARY_V3)
    __shared__ uint32_t ok;
    if (threadIdx.x == 0u) {
        const auto bar = vjg<uint32_t>(a.scratch);
        const bool last = writes && __hip_atomic_fetch_add(bar, 1u, __ATOMIC_ACQ_REL,
            __HIP_MEMORY_SCOPE_AGENT) == nwg - 1u;
        bool ready = true;
        if (last) {
            __hip_atomic_store(bar, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_store(bar + 16u, a.epoch, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        } else {
            const uint64_t t0 = vegajet::vmar::ar_clock();
            #pragma nounroll
            for (uint32_t spin = 0u;; ++spin) {
                // The coherent peek avoids invalidating the CU cache on every
                // miss. Only the matching acquire load permits consuming H/y.
                if (vjf::ld_u32<true>(vjgc<uint32_t>(a.scratch) + 16u) == a.epoch &&
                    __hip_atomic_load(bar + 16u, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) == a.epoch) break;
                if (vegajet::vmar::ar_clock() - t0 >= vegajet::bar0::kTimeoutTicks ||
                    ((spin & 63u) == 63u && boundary_abort(a.status))) {
                    atomicOr(vjg<uint32_t>(a.status), kStatusTimeout);
                    ready = false;
                    break;
                }
                if (spin >= 32u) __builtin_amdgcn_s_sleep(1);
            }
        }
        ok = ready && (vjf::ld_u32<true>(vjgc<uint32_t>(a.status)) & 3u) == 0u;
    }
    __syncthreads();
    return ok != 0u;
#else
    __shared__ uint32_t ok;
    if (threadIdx.x == 0u) {
        __threadfence();
        VJG<uint32_t> bar = vjg<uint32_t>(a.scratch);
#if defined(VJ_HC_BOUNDARY_MEGA)
        const uint32_t arrived = writes ? atomicAdd(bar, 1u) + 1u : 0u;
#else
        const uint32_t arrived = atomicAdd(bar, 1u) + 1u;
#endif
        if (arrived == nwg) {
            atomicExch(bar, 0u);
            __threadfence();
            atomicExch(bar + 16u, a.epoch);
        } else {
            const uint64_t t0 = vegajet::vmar::ar_clock();
            #pragma nounroll
            for (uint32_t spin = 0u;; ++spin) {
                const uint32_t cur = vjf::ld_u32<true>(vjgc<uint32_t>(a.scratch) + 16u);
                if (cur == a.epoch) break;
                if ((vegajet::vmar::ar_clock() - t0) >= vegajet::bar0::kTimeoutTicks ||
                    ((spin & 63u) == 63u && boundary_abort(a.status))) {
                    if (a.status) atomicOr(vjg<uint32_t>(a.status), kStatusTimeout);
                    break;
                }
                if (spin >= 32u) __builtin_amdgcn_s_sleep(1);
            }
        }
        // A peer tile can set status concurrently. Broadcast one verdict so
        // waves cannot disagree about entering the mix/collapse barriers.
        ok = !a.status || (vjf::ld_u32<true>(vjgc<uint32_t>(a.status)) & 3u) == 0u;
    }
    __syncthreads();
    return ok != 0u;
#endif
}

}  // namespace

#ifdef VJ_WOB_RECV
#ifndef VJ_WARM_TILES
#define VJ_WARM_TILES 1
#endif
constexpr bool kWarmTiles = VJ_WARM_TILES;
// After the barrier the leader's acquire has emptied L1, so ordinary cached loads see the new H.
#ifndef VJ_CACHED
#define VJ_CACHED 1
#endif
constexpr bool kCachedLoads = VJ_CACHED;
// Touch one word per 64 B line so mix and router weights already sit in L2 when the grid barrier opens.
// Runs while the leader waits for the other cards; reads constants only.
__device__ __forceinline__ void warm(uint64_t base, unsigned lines, unsigned t, unsigned n) {
    using W = const uint32_t __attribute__((address_space(1)))*;
    #pragma nounroll
    for (unsigned l = t; l < lines; l += 4 * n) {
        const unsigned v0 = *reinterpret_cast<W>(base + l * 64ull);
        const unsigned v1 = *reinterpret_cast<W>(base + min(l + n, lines - 1) * 64ull);
        const unsigned v2 = *reinterpret_cast<W>(base + min(l + 2 * n, lines - 1) * 64ull);
        const unsigned v3 = *reinterpret_cast<W>(base + min(l + 3 * n, lines - 1) * 64ull);
        asm volatile("" :: "v"(v0), "v"(v1), "v"(v2), "v"(v3));
    }
}
__device__ __forceinline__ void warm_next(const vjds41spec::HcBoundaryArgs& a, uint64_t router, unsigned wg, unsigned t, unsigned n) {
    if (wg < vjwob::mix) { warm(a.hc_fn + wg * 81920ull, 1280, t, n); return; }
    const auto& r = *vjgc<vjds41super::Args>(router);
    const unsigned g = (wg - vjwob::mix) * 4, e = sol_rows(r);
    warm(r.w + g * 10240ull, (min(g + 4, e) - min(g, e)) * 160, t, n);
    if (g + 136 < e) warm(r.w + (g + 136) * 10240ull, (min(g + 140, e) - (g + 136)) * 160, t, n);
}
// Same verdict as leader_wait, but all three flags travel at once.
__device__ __forceinline__ bool wait_peers(const vegajet::vmar::ArTileDesc& d, unsigned tile, uint32_t* status) {
    const uint64_t t0 = vegajet::vmar::ar_clock(), f = d.flag + 64ull * (tile & 63u), step = 4ull * vegajet::vmar::kPeerFlagU32Stride;
    #pragma nounroll
    for (unsigned spin = 0;; ++spin) {
        const uint32_t f0 = vegajet::bar0::load_poll_word<true>(f);
        const uint32_t f1 = vegajet::bar0::load_poll_word<true>(f + step);
        const uint32_t f2 = vegajet::bar0::load_poll_word<true>(f + 2 * step);
        const bool r0 = int(f0 - d.epoch) >= 0, r1 = int(f1 - d.epoch) >= 0, r2 = int(f2 - d.epoch) >= 0;
        if (r0 && r1 && r2) break;
        if (vegajet::vmar::ar_clock() - t0 >= vegajet::bar0::kTimeoutTicks || vegajet::bar0::spin_abort<true>(status, spin)) {
            vegajet::bar0::note_wait_failure<true>(status, ((r0 ? r1 ? 2u : 1u : 0u) << 6) | (tile & 63u), d.epoch);
            return false;
        }
        vegajet::vmar::ar_pause();
    }
    __threadfence_system();
    return true;
}
template<bool Split>
#endif
#if defined(VJ_SOL_MEGA)
__device__ __forceinline__ void raw_boundary(uint64_t router, uint64_t pairs,
#ifdef VJ_STAGE0
    const fitq_act::Args frame,
#endif
#elif defined(VJ_RAW_MEGA)
__device__ __forceinline__ void raw_boundary(const vjds41trunk_b::TrunkGemvBArgs& proj,
#elif defined(VJ_HC_BOUNDARY_V3)
extern "C" __global__ __launch_bounds__(vjf::kThreads) __attribute__((amdgpu_num_vgpr(48))) void vj_ds41_hc_boundary_v3(
#elif defined(VJ_HC_BOUNDARY_MEGA)
extern "C" __global__ __launch_bounds__(vjf::kThreads) void vj_ds41_hc_boundary_mega(
#else
extern "C" __global__ __launch_bounds__(vjf::kThreads) void vj_ds41_hc_boundary_fused(
#endif
#ifdef VJ_WOB_FITQ_STAGE0
    const fitq_act::Args& frame, const vjds41spec::HcBoundaryArgs& a) {
#elif defined(VJ_RAW_MEGA)
    const vjds41spec::HcBoundaryArgs& a) {
#else
    const vjds41spec::HcBoundaryArgs a) {
#endif
#if defined(VJ_HC_BOUNDARY_V3)
    const DrainOnExit drain_on_exit;
#endif
    const uint32_t tid = threadIdx.x, lane = tid & 31u, wave = tid >> 5;
    // Wider receive groups only expand the router. Mix and RMS must use
    // exactly the original 256 logical threads and eight half-wave sums.
#ifdef VJ_WOB_RECV
    const bool hc_thread = tid < vjf::kThreads;
#else
    constexpr bool hc_thread = true;
#endif
#ifdef VJ_SOL_MEGA
    const uint32_t wg = blockIdx.x;
#else
    const uint32_t wg = blockIdx.x, nwg = gridDim.x;
#endif
#if defined(VJ_HC_BOUNDARY_MEGA)
#if defined(VJ_WOB_T59) || defined(VJ_WOB_T64)
    constexpr uint32_t kTileRows = vjwob::rows;
#elif defined(VJ_SOL_MEGA)
    constexpr uint32_t kTileRows = 128;
#elif defined(VJ_RAW_MEGA)
    constexpr uint32_t kTileRows = 128;
#else
    constexpr uint32_t kTileRows = mg::kTile;
#endif
#ifdef VJ_SOL_MEGA
    const uint32_t dim = mg::kDim, tile_rows = kTileRows, mix_wgs = vjsol::kMegaMix;
#elif defined(VJ_RAW_MEGA)
    const uint32_t dim = mg::kDim, tile_rows = kTileRows, mix_wgs = mg::kMixWgs;
#else
    const uint32_t dim = mg::kDim, tile_rows = kTileRows, mix_wgs = mg::kMixWgs;
#endif
    const bool wrong_shape = a.dim != dim || a.tile_rows != tile_rows || a.iters != mg::kIters ||
#ifdef VJ_SOL_MEGA
#ifdef VJ_WOB_RECV
                             gridDim.x != vjwob::grid + VJ_EXTRA_WG || blockDim.x != (Split ? 256 : vjwob::threads) ||
#else
                             gridDim.x != vjsol::kMegaGrid ||
#endif
                             a.nranks != mg::kTp || !a.status || !router ||
                             a.flags != vjds41spec::kHcBoundaryOutF32 || (a.partial & 7u) ||
#else
                             a.nranks != mg::kTp || nwg != mg::kBlocks || !a.status ||
#endif
                             (a.scratch & 15u) || (a.flags & vjds41spec::kHcBoundaryWireF16);
#else
    const uint32_t dim = a.dim, tile_rows = a.tile_rows, mix_wgs = vjf::kMix;
    const bool wrong_shape = false;
#endif
    const uint32_t tiles = (dim + tile_rows - 1u) / tile_rows;
#if defined(VJ_HC_BOUNDARY_MEGA) && defined(VJ_SOL_MEGA)
    // wrong_shape enforces a.dim==5120, a.tile_rows==kTileRows, a.iters==20, a.nranks==3,
    // gridDim/blockDim and a.flags==OutF32, so the redundant range/flag checks below fold away.
    bool bad = (wrong_shape || a.me >= a.nranks || a.epoch == 0u || a.scratch == 0u ||
                a.partial == 0u || a.rx == 0u || a.flag == 0u || a.ar_post == 0u || a.ar_comb == 0u ||
                a.hc == 0u || a.hc_fn == 0u || a.hc_scale == 0u || a.hc_base == 0u || a.pre_in == 0u ||
                a.pre_out == 0u || a.post_out == 0u || a.comb_out == 0u);
    for (uint32_t c = 0u; !bad && c < a.nranks; ++c)
        if (a.peer_rx[c] == 0u || a.peer_flag[c] == 0u) bad = true;
    if (a.y == 0u) bad = true;
#else
    const uint32_t out_flags = a.flags & (vjds41spec::kHcBoundaryOutF32 | vjds41spec::kHcBoundaryOutBf16 |
                                          vjds41spec::kHcBoundaryOutQ8 | vjds41spec::kHcBoundaryOutQ8_1);
    const uint32_t known_flags = out_flags | vjds41spec::kHcBoundaryWireF16;
    bool bad = (wrong_shape || dim == 0u || dim > VJ_HC_BOUNDARY_MAX_DIM || (dim & 31u) != 0u || tile_rows == 0u ||
                (tile_rows & 1u) != 0u || tiles == 0u || tiles > VJ_HC_BOUNDARY_MAX_TILES ||
                a.nranks < 1u || a.nranks > kMaxRanks || a.me >= a.nranks || a.epoch == 0u ||
                a.iters == 0u || a.scratch == 0u || uint32_t(gridDim.x) < tiles ||
                uint32_t(gridDim.x) < vjf::kMix + 1u || (a.flags & ~known_flags) != 0u ||
                a.partial == 0u || a.rx == 0u || a.flag == 0u || a.ar_post == 0u || a.ar_comb == 0u ||
                a.hc == 0u || a.hc_fn == 0u || a.hc_scale == 0u || a.hc_base == 0u || a.pre_in == 0u ||
                a.pre_out == 0u || a.post_out == 0u || a.comb_out == 0u);
    for (uint32_t c = 0u; !bad && c < a.nranks; ++c)
        if (a.peer_rx[c] == 0u || a.peer_flag[c] == 0u) bad = true;
    if ((out_flags & vjds41spec::kHcBoundaryOutF32) && a.y == 0u) bad = true;
    if ((out_flags & vjds41spec::kHcBoundaryOutBf16) && a.ybf16 == 0u) bad = true;
    if ((out_flags & vjds41spec::kHcBoundaryOutQ8) && (a.yq8 == 0u || a.yq8s == 0u)) bad = true;
    if ((out_flags & vjds41spec::kHcBoundaryOutQ8_1) && a.yq1 == 0u) bad = true;
#endif
    if (bad) {
        if (tid == 0u && a.status) atomicOr(vjg<uint32_t>(a.status), kStatusBadArgs);
        return;
    }

#ifndef VJ_SOL_MEGA
    __shared__ __attribute__((aligned(16))) float s_y[VJ_HC_BOUNDARY_MAX_DIM];
#endif
    __shared__ float s_mix[vjf::kMix];
    __shared__ __attribute__((aligned(16))) float s_pre[vjf::kHc];
    __shared__ float s_post[vjf::kHc];
    __shared__ float s_comb[vjf::kHc * vjf::kHc];
    __shared__ float s_red[8];
    __shared__ float s_x2red[8];
    __shared__ float s_inv[1];
    __shared__ uint32_t s_won;
#ifdef VJ_WOB_RECV
    __shared__ uint32_t s_arrival;
#endif

    // ---- phase 1: Attn wo_b BAR0 AllReduce + Attn hc_post, one spatial tile per workgroup --------------------------
#ifndef VJ_SPLIT
    if (wg < tiles) {
        const uint32_t r0 = wg * tile_rows;
#if defined(VJ_SOL_MEGA) && !defined(VJ_WOB_T59)
        static_assert(mg::kDim % kTileRows == 0, "SOL tiling must divide dim");
        const uint32_t rows = tile_rows;
#else
        uint32_t rows = dim - r0;
        if (rows > tile_rows) rows = tile_rows;
#endif
        const uint32_t tile_pairs = rows >> 1;
#if defined(VJ_HC_BOUNDARY_MEGA)
        const bool partial_f16 = false;
#else
        const bool partial_f16 = (a.flags & vjds41spec::kHcBoundaryWireF16) != 0u;
#endif

#if defined(VJ_SOL_MEGA) && defined(VJ_HC_BOUNDARY_V3) && defined(VJ_HC_BOUNDARY_MEGA) && !defined(VJ_WOB_T59)
        __shared__ float s_h[4u * kTileRows];
#endif
        __shared__ vegajet::vmar::ArTileDesc s_ard;
        if (tid == 0u) {
            s_ard.partial = a.partial;
            s_ard.out = 0u;
            s_ard.peer_rx[0] = a.peer_rx[0];
            s_ard.peer_flag[0] = a.peer_flag[0];
            s_ard.peer_rx[1] = a.peer_rx[a.nranks > 1u ? 1u : 0u];
            s_ard.peer_flag[1] = a.peer_flag[a.nranks > 1u ? 1u : 0u];
            s_ard.peer_rx[2] = a.peer_rx[a.nranks > 2u ? 2u : 0u];
            s_ard.peer_flag[2] = a.peer_flag[a.nranks > 2u ? 2u : 0u];
            s_ard.rx = a.rx;
            s_ard.flag = a.flag;
            s_ard.me = a.me;
            s_ard.n = a.nranks;
            s_ard.rows = dim;
            s_ard.tile_rows = tile_rows;
            s_ard.epoch = a.epoch;
            s_ard.reserved[0] = vegajet::vmar::kArFlagFp16Wire;
            s_ard.reserved[1] = dim;
            s_ard.reserved[2] = 0u;
        }
        __syncthreads();
        const vegajet::vmar::ArTileDesc& ard = s_ard;

        using U2 = uint32_t __attribute__((ext_vector_type(2)));
#ifdef VJ_WOB_RECV
        // Payload and flags were released by the preceding WO-B packet.
#elif defined(VJ_SOL_MEGA)
        // WO-B completed in the preceding packet. Push each contiguous tile
        // from its sole owner; no strip counter or intermediate scratch copy.
        if (tid < tile_pairs) {
            const unsigned row = r0 + 2 * tid;
            const U2 pair = __builtin_nontemporal_load(vjgc<U2>(a.partial) + row / 2);
            vegajet::bar0::push_pair_3(ard, row, vjf::as_f32(pair.x), vjf::as_f32(pair.y));
        }
#elif defined(VJ_RAW_MEGA)
        // The producing WG also owns this entire wire tile. Reuse the
        // collapse LDS until the global H-release point, never reread mo.
        vjraw::project_tile(proj, r0, s_y);
        if (tid < tile_pairs) {
            const unsigned j = 2 * tid;
            vegajet::bar0::push_pair_3(ard, r0 + j, s_y[1280 + j], s_y[1281 + j]);
        }
#else
        const bool partial_v2 = (a.partial & 7ull) == 0ull;
        const bool partial_u32 = (a.partial & 3ull) == 0ull;
        for (uint32_t lp = tid; lp < tile_pairs; lp += vjf::kThreads) {
            const uint64_t elem = static_cast<uint64_t>(r0) + (static_cast<uint64_t>(lp) << 1);
            float v0, v1;
            if (partial_f16 && partial_u32) {
                const uint32_t w = vjf::ld_u32<true>(vjgc<uint32_t>(a.partial) + (elem >> 1));
                v0 = vjf::h2f(static_cast<uint16_t>(w & 0xffffu));
                v1 = vjf::h2f(static_cast<uint16_t>(w >> 16));
            } else if (partial_f16) {
                const VJGC<uint16_t> src = vjgc<uint16_t>(a.partial);
                v0 = vjf::h2f(src[elem]);
                v1 = vjf::h2f(src[elem + 1u]);
            } else if (partial_v2) {
                const U2 u = __builtin_nontemporal_load(vjgc<U2>(a.partial + 4ull * elem));
                v0 = vjf::as_f32(u[0]);
                v1 = vjf::as_f32(u[1]);
            } else {
                const VJGC<float> src = vjgc<float>(a.partial);
                v0 = vjf::ld_f32<true>(src + elem);
                v1 = vjf::ld_f32<true>(src + elem + 1u);
            }
            vegajet::bar0::push_pair_3(ard, static_cast<uint32_t>(elem), v0, v1);
        }
#endif
#ifndef VJ_WOB_RECV
        vegajet::bar0::drain_own_stores();
        __syncthreads();
#endif
        __shared__ uint32_t s_ok;
#if defined(VJ_HC_BOUNDARY_MEGA)
        // Stage the 20 uniform boundary coefficients into LDS on wave 1 while wave 0's
        // leader polls the peer flags. Reuses s_comb/s_post (only written later in phase 2a,
        // after the grid barrier) and removes 20 serialized cached loads from the H tail.
        if (tid < 88u) {
            if (tid >= 64u && tid < 80u)
                s_comb[tid - 64u] = vjf::ld_f32<false>(vjgc<float>(a.ar_comb) + (tid - 64u));
            else if (tid >= 80u && tid < 84u)
                s_post[tid - 80u] = vjf::ld_f32<false>(vjgc<float>(a.ar_post) + (tid - 80u));
            else if (tid == 84u) {
                using U4 = uint32_t __attribute__((ext_vector_type(4)));
                const U4 pin4 = __builtin_nontemporal_load(vjgc<U4>(a.pre_in));
                s_pre[0] = vjf::as_f32(pin4[0]);
                s_pre[1] = vjf::as_f32(pin4[1]);
                s_pre[2] = vjf::as_f32(pin4[2]);
                s_pre[3] = vjf::as_f32(pin4[3]);
            }
        }
#if defined(VJ_SOL_MEGA) && defined(VJ_HC_BOUNDARY_V3) && defined(VJ_HC_BOUNDARY_MEGA) && !defined(VJ_WOB_T59)
        // Wave 1 also stages this tile's four H streams into LDS while wave 0's
        // leader polls the peer flags. This WG owns [r0, r0+tile_rows) exclusively,
        // so those reads do not depend on the remote partial-sum flags.
        {
            const unsigned pl = tid - 64u;
            const unsigned half = kTileRows >> 1;
            if (tid >= 64u && pl < half) {
                const uint64_t hct = a.hc + 4ull * r0;
                const uint64_t hoff = static_cast<uint64_t>(pl) * 8ull;
                U2 hu[4];
#pragma unroll
                for (unsigned j = 0u; j < 4u; ++j)
                    hu[j] = __builtin_nontemporal_load(
                        vjgc<U2>(hct + 4ull * static_cast<uint64_t>(j) * mg::kDim + hoff));
#pragma unroll
                for (unsigned j = 0u; j < 4u; ++j) {
                    s_h[2u * (j * half + pl)] = vjf::as_f32(hu[j][0]);
                    s_h[2u * (j * half + pl) + 1u] = vjf::as_f32(hu[j][1]);
                }
            }
        }
#endif
#endif
        if (tid == 0u) {
#ifndef VJ_WOB_RECV
            vegajet::bar0::leader_publish(ard, wg);
#endif
#ifdef VJ_WOB_RECV
            s_ok = !(vjf::ld_u32<true>(vjgc<uint32_t>(a.status)) & 3u) &&
                   wait_peers(ard, wg, reinterpret_cast<uint32_t*>(vjg<uint32_t>(a.status)));
#elif defined(VJ_HC_BOUNDARY_V3)
            s_ok = vegajet::bar0::leader_wait<true>(ard, wg,
                reinterpret_cast<uint32_t*>(vjg<uint32_t>(a.status))) ? 1u : 0u;
#else
            const bool ok = vegajet::bar0::leader_wait<true>(ard, wg,
                reinterpret_cast<uint32_t*>(vjg<uint32_t>(a.status)), /*report=*/false);
            s_ok = ok ? 1u : 0u;
            if (!ok && a.status) atomicOr(vjg<uint32_t>(a.status), kStatusTimeout);
#endif
        }
        __syncthreads();

#ifdef VJ_WOB_RECV
        if (kWarmTiles && tid >= 128u) warm_next(a, router, wg, tid - 128u, 384u);
#endif
        __syncthreads();
        VJ_STAMP(4);
        if (s_ok) {
#if defined(VJ_WOB_T59)
            const uint32_t pairs_row = (wg == tiles - 1 ? tile_rows : dim) >> 1;
            const uint32_t bank_words = 4 * vjwob::vector_slot(a.epoch, 0, wg, 0);
#else
            const uint32_t pairs_row = dim >> 1;
            const uint64_t bank_words = static_cast<uint64_t>(a.epoch & 1u) * a.nranks * pairs_row;
#endif
            const VJGC<uint32_t> rxw = vjgc<uint32_t>(a.rx);
#if !defined(VJ_HC_BOUNDARY_MEGA)
            const VJGC<float> post = vjgc<float>(a.ar_post);
            const VJGC<float> comb = vjgc<float>(a.ar_comb);
#endif
            const uint64_t hc_tile = a.hc + 4ull * r0;
#if defined(VJ_HC_BOUNDARY_MEGA) && defined(VJ_HC_BOUNDARY_V3)
            // Both the aligned and scalar-pair forms lower to the same 64-bit
            // vector loads/stores on gfx906; keep a single straight-line path.
            constexpr bool hc_v2 = true;
#else
            const bool hc_v2 = (a.hc & 7ull) == 0ull;
#endif
            for (uint32_t lp = tid; lp < tile_pairs; lp += vjf::kThreads) {
                const uint64_t elem = static_cast<uint64_t>(r0) + (static_cast<uint64_t>(lp) << 1);
#if defined(VJ_WOB_T59)
                const uint32_t off0 = bank_words + lp;
#else
                const uint64_t p = elem >> 1;
                const uint64_t off0 = bank_words + p;
#endif
                float f0 = 0.0f, f1 = 0.0f;
#if defined(VJ_HC_BOUNDARY_MEGA)
                {
#else
                if (a.nranks == 3u) {
#endif
                    const uint32_t w0 = vjf::ld_u32<true>(rxw + off0);
                    const uint32_t w1 = vjf::ld_u32<true>(rxw + off0 + pairs_row);
                    const uint32_t w2 = vjf::ld_u32<true>(rxw + off0 + 2ull * pairs_row);
                    f0 += VJ_HCB_WIDEN(static_cast<uint16_t>(w0 & 0xffffu));
                    f1 += VJ_HCB_WIDEN(static_cast<uint16_t>(w0 >> 16));
                    f0 += VJ_HCB_WIDEN(static_cast<uint16_t>(w1 & 0xffffu));
                    f1 += VJ_HCB_WIDEN(static_cast<uint16_t>(w1 >> 16));
#ifdef VJ_RAW_MEGA
                    asm volatile("" : "+v"(f0), "+v"(f1));
                    __builtin_amdgcn_sched_barrier(0);
#endif
                    f0 += VJ_HCB_WIDEN(static_cast<uint16_t>(w2 & 0xffffu));
                    f1 += VJ_HCB_WIDEN(static_cast<uint16_t>(w2 >> 16));
                }
#if !defined(VJ_HC_BOUNDARY_MEGA)
                else {
                    for (uint32_t c = 0u; c < a.nranks; ++c) {
                        const uint32_t w = vjf::ld_u32<true>(rxw + off0 + static_cast<uint64_t>(c) * pairs_row);
                        f0 += vjf::h2f(static_cast<uint16_t>(w & 0xffffu));
                        f1 += vjf::h2f(static_cast<uint16_t>(w >> 16));
                    }
                }
#endif
                const uint64_t roff = 4ull * (static_cast<uint64_t>(lp) << 1);
                float q0[4], q1[4];
#if defined(VJ_SOL_MEGA) && defined(VJ_HC_BOUNDARY_V3) && defined(VJ_HC_BOUNDARY_MEGA) && !defined(VJ_WOB_T59)
                {
                    const unsigned half = kTileRows >> 1;
#pragma unroll
                    for (uint32_t j = 0u; j < 4u; ++j) {
                        q0[j] = s_h[2u * (j * half + lp)];
                        q1[j] = s_h[2u * (j * half + lp) + 1u];
                    }
                }
#else
                if (hc_v2) {
#pragma unroll
                    for (uint32_t j = 0u; j < 4u; ++j) {
                        const U2 u = __builtin_nontemporal_load(
                            vjgc<U2>(hc_tile + 4ull * static_cast<uint64_t>(j) * dim + roff));
                        q0[j] = vjf::as_f32(u[0]);
                        q1[j] = vjf::as_f32(u[1]);
                    }
                } else {
#if defined(VJ_HC_BOUNDARY_MEGA) && defined(VJ_HC_BOUNDARY_V3)
                    __builtin_unreachable();
#else
                    const VJGC<float> rbase = vjgc<float>(hc_tile) + (lp << 1);
#pragma unroll
                    for (uint32_t j = 0u; j < 4u; ++j) {
                        q0[j] = vjf::ld_f32<true>(rbase + static_cast<uint64_t>(j) * dim);
                        q1[j] = vjf::ld_f32<true>(rbase + static_cast<uint64_t>(j) * dim + 1u);
                    }
#endif
                }
#endif
#if defined(VJ_HC_BOUNDARY_V3)
                float h0[4], h1[4];
#endif
                for (uint32_t k = 0u; k < 4u; ++k) {
                    float a0 = 0.0f, a1 = 0.0f;
#pragma unroll
                    for (uint32_t j = 0u; j < 4u; ++j) {
#if defined(VJ_HC_BOUNDARY_MEGA)
                        const float c = s_comb[j * 4u + k];
#else
                        const float c = vjf::ld_f32<false>(comb + j * 4u + k);
#endif
                        a0 += c * q0[j];
                        a1 += c * q1[j];
                    }
#if defined(VJ_HC_BOUNDARY_MEGA)
                    const float pk = s_post[k];
#else
                    const float pk = vjf::ld_f32<false>(post + k);
#endif
                    const float y0 = pk * f0 + a0;
                    const float y1 = pk * f1 + a1;
#if defined(VJ_HC_BOUNDARY_V3)
                    h0[k] = y0;
                    h1[k] = y1;
#if defined(VJ_HC_BOUNDARY_MEGA) && !defined(VJ_SOL_MEGA)
                    // Finish each pair before fetching the next column of
                    // LDS mix coefficients; do not hoist all sixteen.
                    asm volatile("" : "+v"(h0[k]), "+v"(h1[k]) :: "memory");
                    __builtin_amdgcn_sched_barrier(0);
#endif
#else
                    if (hc_v2) {
                        const uint64_t daddr = hc_tile + 4ull * static_cast<uint64_t>(k) * dim + roff;
                        *vjg<U2>(daddr) = U2{vjf::as_u32(y0), vjf::as_u32(y1)};
                    } else {
                        const VJG<float> dk = vjg<float>(hc_tile) + (lp << 1) + static_cast<uint64_t>(k) * dim;
                        dk[0] = y0;
                        dk[1] = y1;
                    }
#endif
                }
#if defined(VJ_HC_BOUNDARY_V3)
                if (hc_v2) {
#pragma unroll
                    for (uint32_t k = 0u; k < 4u; ++k) {
                        const uint64_t daddr = hc_tile + 4ull * static_cast<uint64_t>(k) * dim + roff;
                        *vjg<U2>(daddr) = U2{vjf::as_u32(h0[k]), vjf::as_u32(h1[k])};
                    }
                } else {
#if defined(VJ_HC_BOUNDARY_MEGA) && defined(VJ_HC_BOUNDARY_V3)
                    __builtin_unreachable();
#else
                    const VJG<float> dbase = vjg<float>(hc_tile) + (lp << 1);
#pragma unroll
                    for (uint32_t k = 0u; k < 4u; ++k) {
                        dbase[static_cast<uint64_t>(k) * dim] = h0[k];
                        dbase[static_cast<uint64_t>(k) * dim + 1u] = h1[k];
                    }
#endif
                }
#if defined(VJ_HC_BOUNDARY_MEGA)
                const float4 pin{s_pre[0], s_pre[1], s_pre[2], s_pre[3]};
#else
                const float4 pin = ld_f4<true>(vjgc<float>(a.pre_in));
#endif
                const float z0 = vjhcboundaryv3::collapse(pin.x, pin.y, pin.z, pin.w, h0[0], h0[1], h0[2], h0[3]);
                const float z1 = vjhcboundaryv3::collapse(pin.x, pin.y, pin.z, pin.w, h1[0], h1[1], h1[2], h1[3]);
                *vjg<U2>(a.scratch + vjhcboundaryv3::kCollapseOff + elem * sizeof(float)) =
                    U2{vjf::as_u32(z0), vjf::as_u32(z1)};
#endif
            }
        }
    }

#ifdef VJ_WOB_RECV
    if (wg >= tiles) warm_next(a, router, wg, tid, 512u);
#endif
    VJ_STAMP(5);
    // ---- grid barrier: every workgroup waits for the updated H -----------------------------------------------
#if defined(VJ_HC_BOUNDARY_MEGA)
    if (!boundary_grid_barrier(a, tiles, wg < tiles)) return;
#else
    if (!boundary_grid_barrier(a, nwg)) return;
#endif
#else
    __shared__ uint32_t s_go;
    if (!tid) s_go = !(vjf::ld_u32<true>(vjgc<uint32_t>(a.status)) & 3u);
    __syncthreads();
    if (!s_go) return;
#endif

    VJ_STAMP(6);
    // ---- phase 2a: mix-row workgroups (canonical hc_pre_fused decode GEMV + HcNorm) --------------------------
    if (wg < mix_wgs) {
#if defined(VJ_HC_BOUNDARY_MEGA)
#if defined(VJ_HC_BOUNDARY_V3) && !defined(VJ_SOL_MEGA)
        // One wave handles two rows: each H vector feeds both exact row chains.
        // Four WGs cover the original 256 logical threads of each row pair.
        if (tid < vjhcboundaryv3::kMixThreads) {
            constexpr uint32_t hcdim = mg::kHc * mg::kDim;
            const uint32_t row = vjhcboundaryv3::first_row(wg);
            const uint32_t lt = vjhcboundaryv3::logical_tid(wg, tid);
            const VJGC<float> xp = vjgc<float>(a.hc) + 4u * lt;
            const VJGC<float> wp = vjgc<float>(a.hc_fn) + row * hcdim + 4u * lt;
            float4 a0{}, a1{}, q{};
            #pragma unroll 1
            for (uint32_t off = 0; off < hcdim; off += 4u * mg::kThreads) {
                const float4 x = ld_f4<true>(xp + off);
                const float4 w0 = ld_f4<false>(wp + off), w1 = ld_f4<false>(wp + off + hcdim);
                a0.x = fmaf(x.x, w0.x, a0.x); a0.y = fmaf(x.y, w0.y, a0.y);
                a0.z = fmaf(x.z, w0.z, a0.z); a0.w = fmaf(x.w, w0.w, a0.w);
                a1.x = fmaf(x.x, w1.x, a1.x); a1.y = fmaf(x.y, w1.y, a1.y);
                a1.z = fmaf(x.z, w1.z, a1.z); a1.w = fmaf(x.w, w1.w, a1.w);
                if (row == 0u) {
                    q.x = fmaf(x.x, x.x, q.x); q.y = fmaf(x.y, x.y, q.y);
                    q.z = fmaf(x.z, x.z, q.z); q.w = fmaf(x.w, x.w, q.w);
                }
            }
            const uint32_t lw = lt >> 5u;
            const VJG<float> parts = vjg<float>(a.scratch);
            const float dot0 = warp32_sum((a0.x + a0.y) + (a0.z + a0.w));
            const float dot1 = warp32_sum((a1.x + a1.y) + (a1.z + a1.w));
            if (lane == 0u) {
                __builtin_nontemporal_store(dot0, parts + mg::dot_word(row, lw));
                __builtin_nontemporal_store(dot1, parts + mg::dot_word(row + 1u, lw));
            }
            if (row == 0u) {
                const float x2 = warp32_sum((q.x + q.y) + (q.z + q.w));
                if (lane == 0u) __builtin_nontemporal_store(x2, parts + mg::kX2Word + lw);
            }
        }
#else
        // Split by logical thread, NOT by K range. Keep all eight half-wave
        // sums per row and the original stride-256 FMA chain in each lane.
#ifdef VJ_SOL_MEGA
        // One logical 256-thread group per row. The overlap variant reuses
        // early finishers as router workers after publishing their dot.
        const uint32_t row = wg, lt = tid & 255u;
#ifdef VJ_WOB_RECV
        // Row 0's norm sum runs on the workgroup's otherwise idle upper half, same 256-lane order.
        if (!hc_thread && row == 0u) {
            constexpr uint32_t hcdim = mg::kHc * mg::kDim;
            const VJGC<float> xp = vjgc<float>(a.hc) + 4u * lt;
            float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
            #pragma unroll 4
            for (uint32_t off = 0; off < hcdim; off += 4u * mg::kThreads) {
                const float4 x = ld_f4<!kCachedLoads>(xp + off);
                q0 = fmaf(x.x, x.x, q0); q1 = fmaf(x.y, x.y, q1);
                q2 = fmaf(x.z, x.z, q2); q3 = fmaf(x.w, x.w, q3);
            }
            const float x2 = warp32_sum((q0 + q1) + (q2 + q3));
            if (lane == 0u) __builtin_nontemporal_store(x2, vjg<float>(a.scratch) + mg::kX2Word + (lt >> 5u));
        }
        constexpr bool x2_here = false;
#else
        constexpr bool x2_here = true;
#endif
        if (hc_thread) {
#else
        const uint32_t row = wg >> 1u, half = wg & 1u;
        if (tid < mg::kHalfThreads) {
#endif
            constexpr uint32_t hcdim = mg::kHc * mg::kDim;
#ifndef VJ_SOL_MEGA
            const uint32_t lt = mg::logical_tid(half, tid);
#endif
            const VJGC<float> xp = vjgc<float>(a.hc) + 4u * lt;
#ifdef VJ_HC_FN_BF16
            const auto wp = vjgc<uint16_t>(a.hc_fn) + row * hcdim + 4u * lt;
#else
            const VJGC<float> wp = vjgc<float>(a.hc_fn) + row * hcdim + 4u * lt;
#endif
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
            #pragma unroll 4
            for (uint32_t off = 0; off < hcdim; off += 4u * mg::kThreads) {
#ifdef VJ_HC_FN_BF16
                const float4 x = ld_f4<true>(xp + off), w = hc_fn4(wp + off);
#else
                const float4 x = ld_f4<!kCachedLoads>(xp + off), w = ld_f4<false>(wp + off);
#endif
                a0 = fmaf(x.x, w.x, a0); a1 = fmaf(x.y, w.y, a1);
                a2 = fmaf(x.z, w.z, a2); a3 = fmaf(x.w, w.w, a3);
                if (x2_here && row == 0u) {
                    q0 = fmaf(x.x, x.x, q0); q1 = fmaf(x.y, x.y, q1);
                    q2 = fmaf(x.z, x.z, q2); q3 = fmaf(x.w, x.w, q3);
                }
            }
            const float dot = warp32_sum((a0 + a1) + (a2 + a3));
            const uint32_t lw = lt >> 5u;
            const VJG<float> parts = vjg<float>(a.scratch);
            if (lane == 0u) __builtin_nontemporal_store(dot, parts + mg::dot_word(row, lw));
            if (x2_here && row == 0u) {
                const float x2 = warp32_sum((q0 + q1) + (q2 + q3));
                if (lane == 0u) __builtin_nontemporal_store(x2, parts + mg::kX2Word + lw);
            }
        }
#endif
        VJ_STAMP(7);
        // All writers drain before the workgroup's release. The last arrival may then read every slot GLC.
        vegajet::bar0::drain_own_stores();
        __syncthreads();
        if (tid == 0u) {
#if defined(VJ_HC_BOUNDARY_V3)
            const uint32_t old = __hip_atomic_fetch_add(vjg<uint32_t>(a.scratch) + kMixArrivalWord,
                1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
#else
            __threadfence();
            const uint32_t old = atomicAdd(vjg<uint32_t>(a.scratch) + kMixArrivalWord, 1u);
#endif
            s_won = (old == mix_wgs - 1u) ? 1u : 0u;
#ifdef VJ_WOB_RECV
            s_arrival = old;
#endif
        }
        __syncthreads();
#ifdef VJ_WOB_RECV
        if (s_won) {
#else
        if (!s_won) return;
#endif
        __threadfence();
        if (tid < vjf::kMix) {
            const float dot = ordered_partials(a.scratch, mg::dot_word(tid, 0u));
            const float qt = ordered_partials(a.scratch, mg::kX2Word);
            const float inv = 1.0f / sqrtf(qt / static_cast<float>(mg::kDim * mg::kHc) + a.norm_eps);
            s_mix[tid] = dot * inv;
        }
#else
        const uint32_t row = wg;
        const uint32_t hcdim = vjf::kHc * dim, nf4 = hcdim >> 2;
        VJGC<float> xp = vjgc<float>(a.hc);
        VJGC<float> wp = vjgc<float>(a.hc_fn) + static_cast<size_t>(row) * hcdim;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
        uint32_t idx = tid;
        for (; idx + vjf::kThreads < nf4; idx += 2u * vjf::kThreads) {
            const size_t off0 = static_cast<size_t>(idx) * 4u;
            const size_t off1 = static_cast<size_t>(idx + vjf::kThreads) * 4u;
            const float4 xf0 = ld_f4<true>(xp + off0);
            const float4 wf0 = ld_f4<false>(wp + off0);
            const float4 xf1 = ld_f4<true>(xp + off1);
            const float4 wf1 = ld_f4<false>(wp + off1);
            a0 = fmaf(xf0.x, wf0.x, a0); a1 = fmaf(xf0.y, wf0.y, a1);
            a2 = fmaf(xf0.z, wf0.z, a2); a3 = fmaf(xf0.w, wf0.w, a3);
            q0 = fmaf(xf0.x, xf0.x, q0); q1 = fmaf(xf0.y, xf0.y, q1);
            q2 = fmaf(xf0.z, xf0.z, q2); q3 = fmaf(xf0.w, xf0.w, q3);
            a0 = fmaf(xf1.x, wf1.x, a0); a1 = fmaf(xf1.y, wf1.y, a1);
            a2 = fmaf(xf1.z, wf1.z, a2); a3 = fmaf(xf1.w, wf1.w, a3);
            q0 = fmaf(xf1.x, xf1.x, q0); q1 = fmaf(xf1.y, xf1.y, q1);
            q2 = fmaf(xf1.z, xf1.z, q2); q3 = fmaf(xf1.w, xf1.w, q3);
        }
        for (; idx < nf4; idx += vjf::kThreads) {
            const size_t off = static_cast<size_t>(idx) * 4u;
            const float4 xf = ld_f4<true>(xp + off);
            const float4 wf = ld_f4<false>(wp + off);
            a0 = fmaf(xf.x, wf.x, a0); a1 = fmaf(xf.y, wf.y, a1);
            a2 = fmaf(xf.z, wf.z, a2); a3 = fmaf(xf.w, wf.w, a3);
            q0 = fmaf(xf.x, xf.x, q0); q1 = fmaf(xf.y, xf.y, q1);
            q2 = fmaf(xf.z, xf.z, q2); q3 = fmaf(xf.w, xf.w, q3);
        }
        const float dot = warp32_sum((a0 + a1) + (a2 + a3));
        const float x2 = warp32_sum((q0 + q1) + (q2 + q3));
        if (lane == 0u) { s_red[wave] = dot; s_x2red[wave] = x2; }
        __syncthreads();
        if (tid == 0u) {
            float dt = s_red[0] + s_red[1];
            dt += s_red[2]; dt += s_red[3]; dt += s_red[4];
            dt += s_red[5]; dt += s_red[6]; dt += s_red[7];
            float qt = s_x2red[0] + s_x2red[1];
            qt += s_x2red[2]; qt += s_x2red[3]; qt += s_x2red[4];
            qt += s_x2red[5]; qt += s_x2red[6]; qt += s_x2red[7];
            if (row < 4u) vjg<float>(a.pre_out)[row] = dt;
            else if (row < 8u) vjg<float>(a.post_out)[row - 4u] = dt;
            else vjg<float>(a.comb_out)[row - 8u] = dt;
            s_inv[0] = 1.0f / sqrtf(qt / static_cast<float>(hcdim) + a.norm_eps);
            __threadfence();
            const uint32_t old = atomicAdd(vjg<uint32_t>(a.scratch) + kMixArrivalWord, 1u);
            s_won = (old == vjf::kMix - 1u) ? 1u : 0u;
        }
        __syncthreads();
        if (!s_won) return;
        __threadfence();
        if (tid < vjf::kMix) {
            float raw;
            if (tid < 4u) raw = vjf::ld_f32<true>(vjgc<float>(a.pre_out) + tid);
            else if (tid < 8u) raw = vjf::ld_f32<true>(vjgc<float>(a.post_out) + (tid - 4u));
            else raw = vjf::ld_f32<true>(vjgc<float>(a.comb_out) + (tid - 8u));
            s_mix[tid] = raw * s_inv[0];
        }
#endif
        __syncthreads();
        if (wave == 0u) {
            const VJGC<float> scale = vjgc<float>(a.hc_scale);
            const VJGC<float> base = vjgc<float>(a.hc_base);
            const uint32_t idx16 = lane & 15u;
#if !defined(VJ_HC_BOUNDARY_MEGA)
            const uint32_t r4 = idx16 >> 2, c4 = idx16 & 3u;
#endif
            if (lane < 8u) {
                if (lane < 4u) s_pre[lane] = vj_ds41::sigmoidf(s_mix[lane] * scale[0] + base[lane]) + a.hc_eps;
                else {
                    const uint32_t j = lane - 4u;
                    s_post[j] = 2.0f * vj_ds41::sigmoidf(s_mix[j + 4u] * scale[1] + base[j + 4u]);
                }
            }
            float c = s_mix[8u + idx16] * scale[2] + base[8u + idx16];
#if defined(VJ_HC_BOUNDARY_MEGA)
            const float m0 = gather<true, 0>(c), m1 = gather<true, 1>(c);
            const float m2 = gather<true, 2>(c), m3 = gather<true, 3>(c);
            float m = m1 > m0 ? m1 : m0;
            m = m2 > m ? m2 : m;
            m = m3 > m ? m3 : m;
            const float e = expf(c - m);
            c = e / gather_sum<true>(e) + a.hc_eps;
            // Iteration 0 skips row normalization (the row softmax is already done).
            c = c / (gather_sum<false>(c) + a.hc_eps);
            #pragma nounroll
            for (uint32_t it = 1u; it < mg::kIters; ++it) {
                c = c / (gather_sum<true>(c) + a.hc_eps);
                c = c / (gather_sum<false>(c) + a.hc_eps);
            }
#else
            float m = __shfl(c, static_cast<int>(r4 * 4u), 32);
            for (uint32_t k = 1u; k < 4u; ++k) {
                const float v = __shfl(c, static_cast<int>(r4 * 4u + k), 32);
                m = v > m ? v : m;
            }
            const float e = expf(c - m);
            float ssum = __shfl(e, static_cast<int>(r4 * 4u), 32);
            ssum += __shfl(e, static_cast<int>(r4 * 4u + 1u), 32);
            ssum += __shfl(e, static_cast<int>(r4 * 4u + 2u), 32);
            ssum += __shfl(e, static_cast<int>(r4 * 4u + 3u), 32);
            c = e / ssum + a.hc_eps;
            for (uint32_t it = 0u; it < a.iters; ++it) {
                if (it) {
                    float sr = __shfl(c, static_cast<int>(r4 * 4u), 32);
                    sr += __shfl(c, static_cast<int>(r4 * 4u + 1u), 32);
                    sr += __shfl(c, static_cast<int>(r4 * 4u + 2u), 32);
                    sr += __shfl(c, static_cast<int>(r4 * 4u + 3u), 32);
                    c = c / (sr + a.hc_eps);
                }
                float sc = __shfl(c, static_cast<int>(c4), 32);
                sc += __shfl(c, static_cast<int>(4u + c4), 32);
                sc += __shfl(c, static_cast<int>(8u + c4), 32);
                sc += __shfl(c, static_cast<int>(12u + c4), 32);
                c = c / (sc + a.hc_eps);
            }
#endif
            if (lane < 16u) s_comb[idx16] = c;
        }
        __syncthreads();
        if (tid < vjf::kHc) {
            vjg<float>(a.pre_out)[tid] = s_pre[tid];
            vjg<float>(a.post_out)[tid] = s_post[tid];
        }
        if (tid < 16u) vjg<float>(a.comb_out)[tid] = s_comb[tid];
        __syncthreads();
        if (tid == 0u) {
            __threadfence();
            atomicExch(vjg<uint32_t>(a.scratch) + kMixArrivalWord, 0u);
        }
        VJ_STAMP(8);
        return;
#ifdef VJ_WOB_RECV
        } // last mix writer only; all other mix groups can proceed immediately
#endif
    }

    // ---- phase 2b: collapse lane (last WG): FFN hc_pre + RMSNorm + activation image -----------------------------
#ifdef VJ_WOB_RECV
    const unsigned group = vjwob::route_group(wg, wg < mix_wgs ? s_arrival : 0u);
#if defined(VJ_RAGGED_SOL)
    if constexpr (!Split) {
#ifdef VJ_STAGE0
        if (group <= vjwob::route)
#else
        if (group < vjwob::route)
#endif
            norm_route(*vjgc<vjds41super::Args>(router), group, vjgc<float>(a.scratch + vjhcboundaryv3::kCollapseOff),
                       a.norm_w, a.norm_eps, pairs
#ifdef VJ_STAGE0
                       , frame
#endif
                       );
        return;
    }
#endif
    if (group < (Split ? (vjwob::dim / (4 * 256)) : vjwob::route)) {
#elif defined(VJ_SOL_MEGA)
    if (wg >= mix_wgs) {
#else
    if (wg == mix_wgs) {
#endif
        const uint32_t dim4 = dim >> 2;
        const uint32_t hcdim = vjf::kHc * dim;
#if defined(VJ_HC_BOUNDARY_V3)
        const VJGC<float> staged = vjgc<float>(a.scratch + vjhcboundaryv3::kCollapseOff);
#else
        VJGC<float> xp = vjgc<float>(a.hc);
        const float4 pin = ld_f4<true>(vjgc<float>(a.pre_in));
#endif
#ifndef VJ_SOL_MEGA
        float4* sy4 = reinterpret_cast<float4*>(s_y);
#endif
        float y0 = 0.0f, y1 = 0.0f, y2 = 0.0f, y3 = 0.0f;
#if defined(VJ_SOL_MEGA) && defined(VJ_HC_BOUNDARY_V3)
        // Fixed five-stripe vector: issue all five 128-bit staged loads together (one
        // VMEM wait) and fold in the original stripe order, p = 0..4.
        static_assert(mg::kDim % (4u * vjf::kThreads) == 0, "staged stride");
        constexpr uint32_t kSteps = mg::kDim / (4u * vjf::kThreads);
        if (hc_thread) {
            const VJGC<float> sp = staged + static_cast<size_t>(tid) * 4u;
            float4 yv[kSteps];
#pragma unroll
            for (uint32_t p = 0u; p < kSteps; ++p)
                yv[p] = ld_f4<true>(sp + static_cast<size_t>(p) * (4u * vjf::kThreads));
            asm volatile("" :: "v"(yv[0].x), "v"(yv[0].y), "v"(yv[0].z), "v"(yv[0].w),
                                "v"(yv[1].x), "v"(yv[1].y), "v"(yv[1].z), "v"(yv[1].w),
                                "v"(yv[2].x), "v"(yv[2].y), "v"(yv[2].z), "v"(yv[2].w),
                                "v"(yv[3].x), "v"(yv[3].y), "v"(yv[3].z), "v"(yv[3].w),
                                "v"(yv[4].x), "v"(yv[4].y), "v"(yv[4].z), "v"(yv[4].w));
#pragma unroll
            for (uint32_t p = 0u; p < kSteps; ++p) {
                const float4 y = yv[p];
                y0 = fmaf(y.x, y.x, y0); y1 = fmaf(y.y, y.y, y1);
                y2 = fmaf(y.z, y.z, y2); y3 = fmaf(y.w, y.w, y3);
            }
        }
#else
        for (uint32_t idx = tid; hc_thread && idx < dim4; idx += vjf::kThreads) {
            const size_t off = static_cast<size_t>(idx) * 4u;
#if defined(VJ_HC_BOUNDARY_V3)
            const float4 y = ld_f4<true>(staged + off);
#else
            const float4 x0 = ld_f4<true>(xp + off);
            const float4 x1 = ld_f4<true>(xp + off + dim);
            const float4 x2 = ld_f4<true>(xp + off + 2u * dim);
            const float4 x3 = ld_f4<true>(xp + off + 3u * dim);
            float4 y;
            y.x = (pin.x * x0.x + pin.y * x1.x) + (pin.z * x2.x + pin.w * x3.x);
            y.y = (pin.x * x0.y + pin.y * x1.y) + (pin.z * x2.y + pin.w * x3.y);
            y.z = (pin.x * x0.z + pin.y * x1.z) + (pin.z * x2.z + pin.w * x3.z);
            y.w = (pin.x * x0.w + pin.y * x1.w) + (pin.z * x2.w + pin.w * x3.w);
#endif
#ifndef VJ_SOL_MEGA
            sy4[idx] = y;
#endif
            y0 = fmaf(y.x, y.x, y0); y1 = fmaf(y.y, y.y, y1);
            y2 = fmaf(y.z, y.z, y2); y3 = fmaf(y.w, y.w, y3);
        }
#endif
        const float ssy = warp32_sum((y0 + y1) + (y2 + y3));
        if (lane == 0u && hc_thread) s_red[wave] = ssy;
        __syncthreads();
        if (tid == 0u) {
            float tot = s_red[0] + s_red[1];
            tot += s_red[2]; tot += s_red[3]; tot += s_red[4];
            tot += s_red[5]; tot += s_red[6]; tot += s_red[7];
            s_inv[0] = 1.0f / sqrtf(tot / static_cast<float>(dim) + a.norm_eps);
        }
        __syncthreads();
        const float rsqrt2 = s_inv[0];
#ifdef VJ_WOB_RECV
        VJ_STAMP(9);
        recv_route<Split>(*vjgc<vjds41super::Args>(router), group, staged, a.norm_w, rsqrt2);
#ifdef VJ_WOB_FITQ_STAGE0
        // Only group zero wrote fr. raw_route has released all strips and
        // contributed its arrival (including select6 if it won). Rejoin its
        // eight waves before reading one another's FP32 stores through L2.
        // No other group or rank waits for the frame inside this dispatch.
        static_assert(!Split);
        if (!group) {
            __syncthreads();
            __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
            __shared__ fitq_act::Scratch scratch;
            fitq_act::bridge<8, 5>({frame.x, frame.signs_in, frame.out, 5120, 0}, scratch);
        }
#endif
#elif defined(VJ_SOL_MEGA)
        raw_route(*vjgc<vjds41super::Args>(router), wg - mix_wgs, staged, a.norm_w, rsqrt2);
#else
        const bool has_gamma = (a.norm_w != 0ull);
        if (has_gamma) {
            const VJGC<float> nw = vjgc<float>(a.norm_w);
            for (uint32_t idx = tid; idx < dim4; idx += vjf::kThreads) {
                float4 yv = sy4[idx];
                const float4 gv = ld_f4<false>(nw + static_cast<size_t>(idx) * 4u);
                yv.x = (yv.x * rsqrt2) * gv.x;
                yv.y = (yv.y * rsqrt2) * gv.y;
                yv.z = (yv.z * rsqrt2) * gv.z;
                yv.w = (yv.w * rsqrt2) * gv.w;
                sy4[idx] = yv;
            }
            __syncthreads();
        }
        const uint32_t nb = dim >> 5;
        if (out_flags) {
            struct Q8_1Block { int8_t qs[32]; uint16_t d; uint16_t s; };
            VJG<int8_t> yq = vjg<int8_t>(a.yq8);
            VJG<uint16_t> yb = vjg<uint16_t>(a.ybf16);
            VJG<float> yf = vjg<float>(a.y);
            VJG<float> ys = vjg<float>(a.yq8s);
            VJG<Q8_1Block> y1 = vjg<Q8_1Block>(a.yq1);
            for (uint32_t b = wave; b < nb; b += 8u) {
                const uint32_t c = b * 32u + lane;
                const float raw = s_y[c];
                const float v = has_gamma ? raw : raw * rsqrt2;
                if (a.y) yf[c] = v;
                if (a.ybf16) yb[c] = vjf::f2bf(v);
                if (a.yq8 || a.yq8s || a.yq1) {
                    const float amax = warp32_max(fabsf(raw));
                    const float d0 = vjf::q8_scale(amax);
                    const float d = has_gamma ? d0 : d0 * rsqrt2;
                    const int8_t code = vjf::q8_code(raw, amax);
                    if (a.yq8) yq[c] = code;
                    if (a.yq8s) ys[b] = d;
                    if (a.yq1) {
                        Q8_1Block* blk = y1 + b;
                        blk->qs[lane] = code;
                        int32_t sum = static_cast<int32_t>(code);
                        for (uint32_t s = 16u; s >= 1u; s >>= 1u)
                            sum += __shfl_xor(sum, static_cast<int>(s), 32);
                        if (lane == 0u) {
                            blk->d = vjf::f2h(d);
                            blk->s = vjf::f2h(d * static_cast<float>(sum));
                        }
                    }
                }
            }
        } else {
            __syncthreads();
        }
#endif
    }
}

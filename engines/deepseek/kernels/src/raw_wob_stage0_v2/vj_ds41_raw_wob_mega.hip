// SPDX-License-Identifier: AGPL-3.0-only
#define VJ_WOB_MEGA_FUSED
#ifndef VJ_HC_FN_BF16
#define VJ_RAGGED_SOL
#endif
#ifdef VJ_STAGE0 // the next kernel (FITQ activation frame) runs inside this launch, on one more workgroup
#define VJ_FITQ_HELPERS_ONLY
#include "vj_ds41_fitq_act_bridge.hip"
#define VJ_EXTRA_WG 1u
#else
#define VJ_EXTRA_WG 0u
#endif
#ifndef VJ_PAIRS_OFF
#define VJ_PAIRS_OFF 196608u  // router {key, sigma} pairs inside recv.reserved
#endif
#ifndef VJ_STAMP_SLOTS
#define VJ_STAMP_SLOTS 16
#endif
#ifndef VJ_NAME
#define VJ_NAME vj_ds41_raw_wob_mega
#endif
#ifdef VJ_STAMPS
#include <hip/hip_runtime.h>
#define VJ_STAMP(n) do { if (!threadIdx.x) { \
    const auto k_ = (const char __attribute__((address_space(4)))*)__builtin_amdgcn_kernarg_segment_ptr(); \
    const uint64_t p_ = *(const uint64_t __attribute__((address_space(4)))*)(k_ + offsetof(vjwob::FusedArgs, recv.reserved)); \
    const unsigned e_ = *(const unsigned __attribute__((address_space(4)))*)(k_ + offsetof(vjwob::FusedArgs, recv.hc.epoch)); \
    __builtin_nontemporal_store((uint64_t)__builtin_amdgcn_s_memrealtime(), \
        (uint64_t __attribute__((address_space(1)))*)(p_) + ((e_ & (VJ_STAMP_SLOTS - 1)) * 64 + blockIdx.x) * 16 + (n)); } } while (0)
#else
#define VJ_STAMP(n) do {} while (0)
#endif
#include "vj_ds41_raw_wob_bar0.hip"
#include "vj_ds41_raw_mega_recv.hip"

#ifdef VJ_SPLIT
// Two launches. First (from the Neon lane, 160 x 256): projection, exchange, H update on all 60 CUs, one flag per four
// workgroups. Second (58 x 512): mix rows + router. The packet barrier between them replaces the grid barrier.
namespace {
__device__ __forceinline__ void stage4_256(uint64_t x, uint32_t nb, uint4* q, float* scale) {
    using namespace vjraw;
    const auto src = tb_make_srd(x);
    const unsigned tid = threadIdx.x;
    const auto stage = [&](unsigned j, uint4 raw) {
        const float4 v = __builtin_bit_cast(float4, raw);
        float m = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
        m = fmaxf(m, tb_swz32<0x101F>(m));
        m = fmaxf(m, tb_swz32<0x081F>(m));
        m = fmaxf(m, tb_swz32<0x041F>(m));
        const float inv = m > 0.f ? 7.f / m : 0.f;
        reinterpret_cast<uint16_t*>(q)[j] = pack4(v.x, v.y, v.z, v.w, inv);
        if (!(j & 7)) scale[j >> 3] = m * (1.f / 7.f);
    };
    if (nb == 96u) {
        const auto v0 = tb_ld128_cached(src, tid * 16u);
        const auto v1 = tb_ld128_cached(src, (tid + 256u) * 16u);
        const auto v2 = tb_ld128_cached(src, (tid + 512u) * 16u);
        using Reg = uint32_t __attribute__((ext_vector_type(4)));
        asm volatile("" :: "v"(__builtin_bit_cast(Reg, v0)),
                           "v"(__builtin_bit_cast(Reg, v1)),
                           "v"(__builtin_bit_cast(Reg, v2)));
        stage(tid, v0);
        stage(tid + 256u, v1);
        stage(tid + 512u, v2);
    } else {
        #pragma nounroll
        for (unsigned j = tid; j < nb * 8u; j += 256u)
            stage(j, tb_ld128_cached(src, j * 16u));
    }
    __syncthreads();
}

} // namespace

// Launch 1: 160 WGs x 256 threads (32 rows/WG = 1/4 of a 128-row tile).
// Does Phase 1 (stage4 + WO-B GEMV + push to rx[0..2] + publish 40 tile flags)
// and Phase 2 (wait peer flags + sum 3 cards + update H + write collapse).
extern "C" __global__ __launch_bounds__(256, 5) __attribute__((amdgpu_num_vgpr(48))) void VJ_NAME(vjwob::FusedArgs a) {
    using namespace vjraw;
    using namespace vegajet;
    using Vec = uint32_t __attribute__((ext_vector_type(4)));
    using U2 = uint32_t __attribute__((ext_vector_type(2)));
    using U4 = uint32_t __attribute__((ext_vector_type(4)));

    const unsigned tid = threadIdx.x, wg = blockIdx.x;
    const unsigned tile = wg >> 2u;
    const unsigned r0 = wg * 32u;

    const auto& p = a.push;
    const auto& hc = a.recv.hc;
    if (!p.status || !hc.status) return;

    __shared__ unsigned s_epoch;
    if (!tid) {
        unsigned ep = hc.epoch;
        if (!ep) atomicOr(vjg<uint32_t>(p.status), 1u);
        if (__builtin_nontemporal_load(vjgc<uint32_t>(p.status)) & 3u) ep = 0u;
        s_epoch = ep;
    }
    __syncthreads();
    const unsigned epoch = s_epoch;
    if (!epoch) return;

    const bool bad_push =
        gridDim.x != 160u || blockDim.x != 256u || p.me >= 3u || p.cols < 2048u || p.cols > 4096u ||
        (p.cols & 31u) || !p.x || !p.w || !p.ws || !p.rx[0] || !p.rx[1] || !p.rx[2] ||
        ((p.rx[0] | p.rx[1] | p.rx[2] | p.x) & 15u) || !p.flag[0] || !p.flag[1] || !p.flag[2];
    const bool bad_hc =
        hc.dim != 5120u || hc.tile_rows != 128u || hc.iters != 20u || hc.nranks != 3u ||
        !a.recv.router || hc.flags != vjds41spec::kHcBoundaryOutF32 || (hc.partial & 7u) ||
        (hc.scratch & 15u) || hc.me >= 3u || !hc.scratch || !hc.partial || !hc.rx || !hc.flag ||
        !hc.ar_post || !hc.ar_comb || !hc.hc || !hc.hc_fn || !hc.hc_scale || !hc.hc_base ||
        !hc.pre_in || !hc.pre_out || !hc.post_out || !hc.comb_out || !hc.y ||
        !hc.peer_rx[0] || !hc.peer_rx[1] || !hc.peer_rx[2] ||
        !hc.peer_flag[0] || !hc.peer_flag[1] || !hc.peer_flag[2];
    if (bad_push || bad_hc) {
        if (!tid) atomicOr(vjg<uint32_t>(p.status), 1u);
        return;
    }

    __shared__ uint4 q[128];
    __shared__ float scale[128];
    __shared__ __attribute__((aligned(16))) unsigned wire[16];
    stage4_256(p.x, p.cols >> 5u, q, scale);

    const auto w = tb_make_srd(p.w), s = tb_make_srd(p.ws);
    const unsigned lane = tid & 31u, nb = p.cols >> 5u;
    #pragma nounroll
    for (unsigned pass = 0u; pass < 2u; ++pass) {
        const unsigned row = r0 + (pass * 8u + (tid >> 5u)) * 2u;
        float lo, hi;
        tile_lane_pair(w, s, row, lane, q, scale, nb, lo, hi);
        lo = tb_half_sum(lo);
        hi = tb_half_sum(hi);
        if (!lane) {
            wire[(row - r0) >> 1u] = unsigned(vmar::ar_f32_to_f16(lo)) |
                                     (unsigned(vmar::ar_f32_to_f16(hi)) << 16u);
        }
    }
    __syncthreads();

    if (tid < 4u) {
        const Vec v = reinterpret_cast<const Vec*>(wire)[tid];
        const unsigned slot = ((epoch & 1u) * 3u + p.me) * (5120u / 8u) + wg * 4u + tid;
        #pragma unroll
        for (unsigned peer = 0u; peer < 3u; ++peer)
            __builtin_nontemporal_store(v, vjg<Vec>(p.rx[peer]) + slot);
    }
    bar0::drain_own_stores();
    __syncthreads();

    __shared__ float s_comb[16];
    __shared__ float s_post[4];
    __shared__ float s_pre[4];
    __shared__ float s_h[128];
    __shared__ uint32_t s_ok;

    // Wave 1 stages uniform boundary coefficients and this WG's 32 rows of H[4]
    // while Wave 0 publishes the tile flag (if 4th sub-tile) and waits on peers.
    if (tid >= 64u && tid < 88u) {
        if (tid < 80u)
            s_comb[tid - 64u] = vjf::ld_f32<false>(vjgc<float>(hc.ar_comb) + (tid - 64u));
        else if (tid < 84u)
            s_post[tid - 80u] = vjf::ld_f32<false>(vjgc<float>(hc.ar_post) + (tid - 80u));
        else if (tid == 84u) {
            const U4 pin4 = __builtin_nontemporal_load(vjgc<U4>(hc.pre_in));
            s_pre[0] = vjf::as_f32(pin4[0]);
            s_pre[1] = vjf::as_f32(pin4[1]);
            s_pre[2] = vjf::as_f32(pin4[2]);
            s_pre[3] = vjf::as_f32(pin4[3]);
        }
    }
    if (tid >= 64u && tid < 80u) {
        const unsigned pl = tid - 64u;
        const uint64_t hct = hc.hc + 4ull * r0;
        const uint64_t hoff = static_cast<uint64_t>(pl) * 8ull;
        U2 hu[4];
        #pragma unroll
        for (unsigned j = 0u; j < 4u; ++j)
            hu[j] = __builtin_nontemporal_load(vjgc<U2>(hct + 4ull * static_cast<uint64_t>(j) * 5120u + hoff));
        #pragma unroll
        for (unsigned j = 0u; j < 4u; ++j) {
            s_h[2u * (j * 16u + pl)] = vjf::as_f32(hu[j][0]);
            s_h[2u * (j * 16u + pl) + 1u] = vjf::as_f32(hu[j][1]);
        }
    }

    __shared__ vmar::ArTileDesc s_ard;
    if (!tid) {
        s_ard.n = 3u;
        s_ard.me = p.me;
        s_ard.epoch = epoch;
        s_ard.rows = 5120u;
        s_ard.tile_rows = 128u;
        s_ard.rx = hc.rx;
        s_ard.flag = hc.flag;
        #pragma unroll
        for (unsigned peer = 0u; peer < 3u; ++peer) s_ard.peer_flag[peer] = p.flag[peer];

        // 4 sub-tiles per 128-row tile; the 4th sub-tile publishes the tile flag.
        const uint32_t old = __hip_atomic_fetch_add(vjg<uint32_t>(a.recv.reserved) + tile, 1u,
                                                    __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        if (((old + 1u) & 3u) == 0u) {
            bar0::leader_publish(s_ard, tile);
        }
        s_ok = !(vjf::ld_u32<true>(vjgc<uint32_t>(hc.status)) & 3u) &&
               wait_peers(s_ard, tile, reinterpret_cast<uint32_t*>(vjg<uint32_t>(hc.status)));
    }
    __syncthreads();

    if (s_ok && tid < 16u) {
        const uint32_t lp = tid;
        const uint32_t pairs_row = 5120u >> 1u;
        const uint64_t bank_words = static_cast<uint64_t>(epoch & 1u) * 3u * pairs_row;
        const uint64_t elem = static_cast<uint64_t>(r0) + (static_cast<uint64_t>(lp) << 1u);
        const uint64_t off0 = bank_words + (elem >> 1u);
        const VJGC<uint32_t> rxw = vjgc<uint32_t>(hc.rx);

        const uint32_t w0 = (hc.me == 0u) ? wire[lp] : vjf::ld_u32<true>(rxw + off0);
        const uint32_t w1 = (hc.me == 1u) ? wire[lp] : vjf::ld_u32<true>(rxw + off0 + pairs_row);
        const uint32_t w2 = (hc.me == 2u) ? wire[lp] : vjf::ld_u32<true>(rxw + off0 + 2ull * pairs_row);

        float f0 = 0.0f, f1 = 0.0f;
        f0 += wire_h2f(static_cast<uint16_t>(w0 & 0xffffu));
        f1 += wire_h2f(static_cast<uint16_t>(w0 >> 16u));
        f0 += wire_h2f(static_cast<uint16_t>(w1 & 0xffffu));
        f1 += wire_h2f(static_cast<uint16_t>(w1 >> 16u));
        asm volatile("" : "+v"(f0), "+v"(f1));
        __builtin_amdgcn_sched_barrier(0);
        f0 += wire_h2f(static_cast<uint16_t>(w2 & 0xffffu));
        f1 += wire_h2f(static_cast<uint16_t>(w2 >> 16u));

        float q0[4], q1[4];
        #pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            q0[j] = s_h[2u * (j * 16u + lp)];
            q1[j] = s_h[2u * (j * 16u + lp) + 1u];
        }

        float h0[4], h1[4];
        for (uint32_t k = 0u; k < 4u; ++k) {
            float a0 = 0.0f, a1 = 0.0f;
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                const float c = s_comb[j * 4u + k];
                a0 += c * q0[j];
                a1 += c * q1[j];
            }
            const float pk = s_post[k];
            h0[k] = pk * f0 + a0;
            h1[k] = pk * f1 + a1;
        }

        const uint64_t hc_tile = hc.hc + 4ull * r0;
        const uint64_t roff = 4ull * (static_cast<uint64_t>(lp) << 1u);
        #pragma unroll
        for (uint32_t k = 0u; k < 4u; ++k) {
            const uint64_t daddr = hc_tile + 4ull * static_cast<uint64_t>(k) * 5120u + roff;
            *vjg<U2>(daddr) = U2{vjf::as_u32(h0[k]), vjf::as_u32(h1[k])};
        }

        const float4 pin{s_pre[0], s_pre[1], s_pre[2], s_pre[3]};
        const float z0 = vjhcboundaryv3::collapse(pin.x, pin.y, pin.z, pin.w, h0[0], h0[1], h0[2], h0[3]);
        const float z1 = vjhcboundaryv3::collapse(pin.x, pin.y, pin.z, pin.w, h1[0], h1[1], h1[2], h1[3]);
        *vjg<U2>(hc.scratch + vjhcboundaryv3::kCollapseOff + elem * sizeof(float)) =
            U2{vjf::as_u32(z0), vjf::as_u32(z1)};
    }
    bar0::drain_own_stores();
}


#ifndef VJ_NAME_B
#define VJ_NAME_B vj_ds41_raw_mega_recv
#endif
extern "C" __global__ __launch_bounds__(512, 5) __attribute__((amdgpu_num_vgpr(48))) void VJ_NAME_B(vjwob::FusedArgs a) {
    raw_boundary<false>(a.recv.router, a.recv.reserved + VJ_PAIRS_OFF, a.recv.hc);
}
#else
#ifdef VJ_STAGE0
namespace vjwob { struct Stage0Args { FusedArgs wob; fitq_act::Args frame; }; static_assert(sizeof(Stage0Args) == 400 && offsetof(Stage0Args, frame) == 368); }
extern "C" __global__ __launch_bounds__(512, 5) __attribute__((amdgpu_num_vgpr(48))) void VJ_NAME
    (vjwob::Stage0Args b) {
    const auto& a = b.wob;
#else
extern "C" __global__ __launch_bounds__(512, 5) __attribute__((amdgpu_num_vgpr(48))) void VJ_NAME
    (vjwob::FusedArgs a) {
#endif
    // Phase-local LDS and registers; no device-call frame on gfx906.
    VJ_STAMP(0);
    vjwob::project<512>(a.push, a.recv.hc.epoch);
    vegajet::bar0::drain_own_stores();
    __syncthreads();
    raw_boundary<false>(a.recv.router, a.recv.reserved + VJ_PAIRS_OFF,
#ifdef VJ_STAGE0
        b.frame,
#endif
        a.recv.hc);
}
#endif

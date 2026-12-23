// SPDX-License-Identifier: AGPL-3.0-only
#include "vj_ds41_router_super.hpp"

#define VJ_DS41_ROUTER_LOGITS_DEVICE_ONLY
#include "vj_ds41_router_gemv.hip"
#undef VJ_DS41_ROUTER_LOGITS_DEVICE_ONLY
#define VJ_DS41_ROUTER_DPP_BODY_ONLY
#include "vj_ds41_router_dpp.hip"
#undef VJ_DS41_ROUTER_DPP_BODY_ONLY

namespace {
using namespace vegajet::ds41rg::dev;
using vegajet::ds41rg::rg_dot_fma;

#ifndef VJ_RAW_MEGA
struct DrainOnExit {
    __device__ __forceinline__ ~DrainOnExit() { asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0)" ::: "memory"); }
};
#endif

__device__ __forceinline__ float dot8(U4 w, float4 x0, float4 x1, float acc) {
    acc = rg_dot_fma(bf16_lo(w.x), x0.x, acc);
    acc = rg_dot_fma(bf16_hi(w.x), x0.y, acc);
    acc = rg_dot_fma(bf16_lo(w.y), x0.z, acc);
    acc = rg_dot_fma(bf16_hi(w.y), x0.w, acc);
    acc = rg_dot_fma(bf16_lo(w.z), x1.x, acc);
    acc = rg_dot_fma(bf16_hi(w.z), x1.y, acc);
    acc = rg_dot_fma(bf16_lo(w.w), x1.z, acc);
    return rg_dot_fma(bf16_hi(w.w), x1.w, acc);
}

__device__ __forceinline__ uint32_t xor32(uint32_t v, uint32_t lane) {
    return __builtin_amdgcn_ds_bpermute((lane ^ 32u) << 2, v);
}

template <uint32_t Xor>
__device__ __forceinline__ float add_peer(float x) {
    return x + __uint_as_float(vj_rtr::lane_xor32<Xor>(__float_as_uint(x)));
}

// Only SOL receivers understand tagged uncapped widths at offset 56.
__device__ __forceinline__ unsigned sol_rows(const vjds41super::Args& a) {
#ifdef VJ_RAGGED_SOL
    const unsigned e = a.max_experts ^ 0x52470000u;
    if (e >= 96 && e <= 224) return e;
#endif
    return 136;
}

__device__ __forceinline__ void select6(vjds41super::Args a, GPtr<const float> logits, uint32_t lane) {
    const auto bias = reinterpret_cast<GPtr<const float>>(a.bias);
    const unsigned rows = sol_rows(a);
#ifdef VJ_RAGGED_SOL
    const uint32_t last = min(128u + lane, rows - 1u);
#else
    const uint32_t last = 128u + (lane & 7u);
#endif
    const float z0 = __builtin_nontemporal_load(logits + lane);
    const unsigned second = min(64u + lane, rows - 1u);
    const float z1 = __builtin_nontemporal_load(logits + second);
    const float z2 = __builtin_nontemporal_load(logits + last);
    const float b0 = __builtin_nontemporal_load(bias + lane);
    const float b1 = __builtin_nontemporal_load(bias + second);
    const float b2 = __builtin_nontemporal_load(bias + last);
    asm volatile("" :: "v"(z0), "v"(z1), "v"(z2), "v"(b0), "v"(b1), "v"(b2));
    const float sigma[3] = {vj_rtr::sqrtsoftplus(z0), vj_rtr::sqrtsoftplus(z1), vj_rtr::sqrtsoftplus(z2)};
    const auto key_word = [](float s) { return static_cast<uint32_t>(vj_rtr::make_key(s, 0) >> 32); };
    uint32_t key[3] = {key_word(sigma[0] + b0), key_word(sigma[1] + b1), lane + 128u < rows ? key_word(sigma[2] + b2) : 0u};
    uint32_t live = lane + 128u < rows ? 7u : 3u;
#ifdef VJ_RAGGED_SOL
    if (lane + 64u >= rows) { live = 1u; key[1] = 0u; }
    const unsigned tail = min(192u + lane, rows - 1u);
    const float s3 = vj_rtr::sqrtsoftplus(__builtin_nontemporal_load(logits + tail));
    uint32_t k3 = lane + 192u < rows ? key_word(s3 + __builtin_nontemporal_load(bias + tail)) : 0u;
    if (lane + 192u < rows) live |= 8u;
#endif
    uint32_t my_id = 0;
    float my_raw = 0.f, sum = 0.f;
    // Offset 56 is gate_temp for router_onepass; router_super requires a unit
    // gate temperature, so it carries max_experts there. 0 / non-cap / >= 6
    // keeps the uncapped Top-6 path and bit-exact baseline arithmetic.
    const uint32_t raw_cap = a.max_experts;
    const uint32_t cap = (raw_cap > 0u && raw_cap < vjds41super::kTopK) ? raw_cap : vjds41super::kTopK;
    // Select on the full FP32 order word. Ballots break ties by band, then
    // by the first matching lane (the lowest expert id). Padding never wins.
    #pragma nounroll
    for (uint32_t rank = 0; rank < vjds41super::kTopK; ++rank) {
        uint32_t best = max(key[0], max(key[1], key[2]));
#ifdef VJ_RAGGED_SOL
        best = max(best, k3);
#endif
        best = max(best, vj_rtr::lane_xor32<1>(best));
        best = max(best, vj_rtr::lane_xor32<2>(best));
        best = max(best, vj_rtr::lane_xor32<4>(best));
        best = max(best, vj_rtr::lane_xor32<8>(best));
        best = max(best, vj_rtr::lane_xor32<16>(best));
        best = max(best, xor32(best, lane));
        const uint64_t b0 = __ballot((live & 1u) && key[0] == best);
        const uint64_t b1 = __ballot((live & 2u) && key[1] == best);
        const uint64_t b2 = __ballot((live & 4u) && key[2] == best);
#ifdef VJ_RAGGED_SOL
        const uint64_t b3 = __ballot((live & 8u) && k3 == best);
        const uint32_t band = b0 ? 0u : b1 ? 1u : b2 ? 2u : 3u;
        const uint32_t winner = __builtin_ctzll(b0 ? b0 : b1 ? b1 : b2 ? b2 : b3);
        const float rs = band == 0u ? sigma[0] : band == 1u ? sigma[1] : band == 2u ? sigma[2] : s3;
#else
        const uint32_t band = b0 ? 0u : b1 ? 1u : 2u;
        const uint32_t winner = __builtin_ctzll(b0 ? b0 : b1 ? b1 : b2);
        const float rs = band == 0u ? sigma[0] : band == 1u ? sigma[1] : sigma[2];
#endif
        const float raw = __uint_as_float(__builtin_amdgcn_readlane(__float_as_uint(rs), winner));
        if (rank < cap) sum += raw;
        if (lane == rank) { my_id = 64u * band + winner; my_raw = raw; }
        if (lane == winner) {
            live &= ~(1u << band);
            if (band == 0u) key[0] = 0u;
            if (band == 1u) key[1] = 0u;
            if (band == 2u) key[2] = 0u;
#ifdef VJ_RAGGED_SOL
            if (band == 3u) k3 = 0u;
#endif
        }
    }
    if (lane < vjds41super::kTopK) {
        const auto ids = reinterpret_cast<GPtr<int32_t>>(a.ids);
        const auto weights = reinterpret_cast<GPtr<float>>(a.weights);
        const bool emit = lane < cap;
        __builtin_nontemporal_store(emit ? static_cast<int32_t>(my_id) : -1, ids + lane);
        __builtin_nontemporal_store(emit ? (my_raw / (sum + 1e-20f)) * a.route_scale : 0.0f, weights + lane);
    }
}
}

#ifdef VJ_RAW_MEGA
#ifdef VJ_SOL_MEGA
__device__ __forceinline__ void raw_route(const vjds41super::Args& a, unsigned group_id,
                                           const GPtr<const float> staged, uint64_t gamma, float inv) {
#else
__device__ __forceinline__ void raw_route(const vjds41super::Args& a, unsigned group_id = blockIdx.x) {
#endif
    using namespace vjds41super;
    constexpr unsigned groups = kRows / 4;
    const uint32_t tid = threadIdx.x, lane = tid & 63u, row = group_id * 4 + tid / kWave;
#else
extern "C" __global__ __launch_bounds__(vjds41super::kThreads, 6)
void vj_ds41_router_super(const vjds41super::Args a) {
    using namespace vjds41super;
    const DrainOnExit drain_on_exit;
    if (gridDim.x != kGroups || blockDim.x != vjds41super::kThreads) return;
    constexpr unsigned groups = kGroups;
    const uint32_t tid = threadIdx.x, lane = tid & 63u;
    const uint32_t row = row_for(blockIdx.x, tid / kWave);
#endif
#ifdef VJ_RAGGED_SOL
    const auto logits = reinterpret_cast<GPtr<float>>(a.logits);
    const unsigned rows = sol_rows(a);
#ifdef VJ_WOB_RECV
    // Four low waves own the original rows, four high waves cover the tail.
    const unsigned target = group_id * 4 + ((tid / kWave) & 3u) + (tid / 256) * kRows;
    {
#else
    // Uniform trip count within each WG; padded waves still cross every LDS barrier.
    #pragma nounroll
    for (unsigned base_row = group_id * 4; base_row < max(rows, kRows); base_row += kRows) {
    const unsigned target = base_row + tid / kWave;
#endif
    const unsigned row = min(target, rows - 1u);
#endif
    // Two full row waves per WG (68 WGs), not split-K. Each lane's ten
    // ordered dot8s and its Wave64 XOR tree are identical to the separate GEMV.
    const auto w = reinterpret_cast<GPtr<const U4>>(a.w) + (row << 9) + (row << 7) + lane;
    float acc = 0.0f;
#ifdef VJ_SOL_MEGA
    // Two 10 KiB strips fit the six-WG LDS budget. Each normalized value
    // feeds four rows locally, and just group zero commits the GU input.
#ifdef VJ_RAGGED_SOL
    constexpr unsigned strip = 256;
#else
    constexpr unsigned strip = kDim / 8;
#endif
    __shared__ float4 x[strip];
    #pragma nounroll
    for (unsigned base = 0; base < kDim / 4; base += strip) {
        for (unsigned j = tid; j < strip; j += 256) {
            float4 v = ld_f4_nt(staged, base + j);
            v.x *= inv; v.y *= inv; v.z *= inv; v.w *= inv;
            if (gamma) {
                const auto g = reinterpret_cast<GPtr<const float4>>(gamma)[base + j];
                v.x *= g.x; v.y *= g.y; v.z *= g.z; v.w *= g.w;
            }
            x[j] = v;
            if (!group_id) reinterpret_cast<GPtr<float4>>(a.x)[base + j] = v;
        }
        __syncthreads();
        #pragma nounroll
        for (unsigned j = 0; j < strip / 2; j += kWave) {
#ifdef VJ_RAGGED_SOL
            if (target >= rows) continue;
#endif
            const unsigned i = (lane + j) * 2;
            acc = dot8(__builtin_nontemporal_load(w + base / 2 + j), x[i], x[i + 1], acc);
        }
        __syncthreads();
    }
#else
    const auto x = reinterpret_cast<GPtr<const float>>(a.x) + 8u * lane;
#ifdef VJ_RAW_MEGA
    // 20 KiB of HC LDS limits residency. Keep only one dot8's inputs
    // live in the composite, instead of Super's unrolled six-load cluster.
    #pragma nounroll
    for (uint32_t group = 0; group < kDim / 8u; group += kWave)
        acc = dot8(__builtin_nontemporal_load(w + group), ld_f4_nt(x, group * 2u),
                   ld_f4_nt(x, group * 2u + 1u), acc);
#else
    #pragma unroll
    for (uint32_t group = 0; group < kDim / 8u; group += kChunk) {
        const U4 w0 = __builtin_nontemporal_load(w + group);
        const U4 w1 = __builtin_nontemporal_load(w + group + 64u);
        const float4 x00 = ld_f4_nt(x, group * 2u);
        const float4 x01 = ld_f4_nt(x, group * 2u + 1u);
        const float4 x10 = ld_f4_nt(x, group * 2u + 128u);
        const float4 x11 = ld_f4_nt(x, group * 2u + 129u);
        // Force one clustered load-use boundary without encoding wait counts
        // or memory instructions. LLVM still owns the VMEM wait insertion.
        asm volatile("" :: "v"(w0.x), "v"(w0.y), "v"(w0.z), "v"(w0.w),
                            "v"(w1.x), "v"(w1.y), "v"(w1.z), "v"(w1.w),
                            "v"(x00.x), "v"(x00.y), "v"(x00.z), "v"(x00.w),
                            "v"(x01.x), "v"(x01.y), "v"(x01.z), "v"(x01.w),
                            "v"(x10.x), "v"(x10.y), "v"(x10.z), "v"(x10.w),
                            "v"(x11.x), "v"(x11.y), "v"(x11.z), "v"(x11.w));
        acc = dot8(w0, x00, x01, acc);
        acc = dot8(w1, x10, x11, acc);
    }
#endif
#endif
    // Match the exact XOR tree (32,16,8,4,2,1) without generic shfl width checks.
    acc += __uint_as_float(xor32(__float_as_uint(acc), lane));
    acc = add_peer<16>(acc);
    acc = add_peer<8>(acc);
    acc = add_peer<4>(acc);
    acc = add_peer<2>(acc);
    acc = add_peer<1>(acc);
#ifdef VJ_RAGGED_SOL
    if (lane == 0u && target < rows) __builtin_nontemporal_store(acc, logits + target);
    }
#else
    const auto logits = reinterpret_cast<GPtr<float>>(a.logits);
    if (lane == 0u) __builtin_nontemporal_store(acc, logits + row);
#endif
#ifdef VJ_RAW_MEGA
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
#else
    asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0)" ::: "memory");
#endif
    __syncthreads();
    if (tid >= 64u) return;

    // Both producer waves drained before the release. The winning wave
    // acquires the release chain and consumes with L1-bypassing loads. No WG waits for another.
    const auto count = reinterpret_cast<GPtr<uint32_t>>(a.count);
    uint32_t arrival = 0;
    if (lane == 0u)
        arrival = __hip_atomic_fetch_add(count, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
    if (__builtin_amdgcn_readfirstlane(arrival) != groups - 1u) return;
    select6(a, logits, lane);
    if (lane == 0u) __hip_atomic_store(count, 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
}

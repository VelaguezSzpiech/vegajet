// SPDX-License-Identifier: AGPL-3.0-only
#include <hip/hip_runtime.h>
#include "ops/kernels/vj_bar0_direct_push.hiph"
#include "ops/kernels/vj_ds41_fused_math.hpp"
#include "ops/kernels/vj_ds41_verify_ar_post_split.hpp"

namespace {
namespace sp = vjds41split;
namespace b = vjds41batch;
namespace bar = vegajet::bar0;
using U2 = uint32_t __attribute__((ext_vector_type(2)));
constexpr uint32_t D = b::kDim, Tile = sp::kArV3Tile;

__device__ __forceinline__ float widen(uint16_t h) {
    const uint32_t bits = h;
    if ((bits & 0x7fffu) > 0x7c00u)
        return vjf::as_f32(((bits & 0x8000u) << 16u) | 0x7f800000u | ((bits & 0x3ffu) << 13u));
    return __half2float(__ushort_as_half(h));
}

__device__ __forceinline__ void ar_post(const sp::ArArgs& a) {
    const uint32_t tid = threadIdx.x, tile = blockIdx.x, M = a.M;
    const uint32_t col0 = tile * Tile;
    const bool write_out = a.write_out != 0;
    // Uniform push inputs stay in registers; only the polling descriptor
    // uses LDS (its peer loop indexes peer_flag at run time).
    vegajet::vmar::ArTileDesc push{};
    push.n = b::kTp;
    push.me = a.me;
    push.epoch = a.epoch;
    push.rows = M * D;
    #pragma unroll
    for (uint32_t r = 0; r < b::kTp; ++r) push.peer_rx[r] = a.peer_rx[r];

    __shared__ vegajet::vmar::ArTileDesc desc;
    __shared__ uint32_t abort_down;
    if (tid == 0) {
        if (write_out) abort_down = __builtin_nontemporal_load(vjgc<uint32_t>(a.status));
        desc.n = push.n;
        desc.me = push.me;
        desc.epoch = push.epoch;
        desc.rows = push.rows;
        desc.tile_rows = M * Tile;
        desc.flag = a.flag;
        #pragma unroll
        for (uint32_t r = 0; r < b::kTp; ++r) desc.peer_flag[r] = a.peer_flag[r];
    }
    __syncthreads();
    if (write_out && abort_down) return;
    #pragma nounroll
    for (uint32_t pair = tid; pair < M * (Tile / 2); pair += sp::kArV3Threads) {
        // One wave pushes exactly one token's tile (64 pairs).
        const uint32_t m = __builtin_amdgcn_readfirstlane(pair / (Tile / 2));
        const uint32_t elem = m * D + col0 + 2 * (pair % (Tile / 2));
        const U2 u = *vjgc<U2>(a.partial + 4ull * elem);
        bar::push_pair_3(push, elem, vjf::as_f32(u[0]), vjf::as_f32(u[1]));
    }
    // Every wave drains before the leader's system fence and flag publish.
    const bool ok = bar::publish_and_wait<true, false>(desc, tile, tid, reinterpret_cast<uint32_t*>(vjg<uint32_t>(a.status)));
    if (!write_out && !tid) vjg<sp::Scratch>(a.scratch)->failed[tile] = !ok;
    if (!ok) return;

    // Two 128-lane token groups per WG; only the last odd token has a tail.
    const uint32_t group = __builtin_amdgcn_readfirstlane(tid >> 7);
    const uint32_t col = col0 + (tid & 127u), pitch = M * D / 2;
    auto rx = vjgc<uint32_t>(a.rx) + (a.epoch & 1u) * b::kTp * pitch + col / 2 + group * (D / 2);
    const auto post = vjgc<float>(a.post), comb = vjgc<float>(a.comb);
    #pragma nounroll
    for (uint32_t m = group; m < M; m += 2, rx += D) {
        uint32_t w[b::kTp];
        #pragma unroll
        for (uint32_t r = 0; r < b::kTp; ++r) w[r] = __builtin_nontemporal_load(rx + r * pitch);
        // Put all three reads in flight before decoding the first half.
        asm volatile("" :: "v"(w[0]), "v"(w[1]), "v"(w[2]));
        float f = 0.0f;
        #pragma unroll
        for (uint32_t r = 0; r < b::kTp; ++r) {
            const auto h = static_cast<uint16_t>(w[r] >> (16u * (tid & 1u)));
            if (write_out) {
                // Match k7_down's FP16 conversion and reduction (including -0).
                const float v = __half2float(__ushort_as_half(h));
                f = r == 0 ? v : f + v;
            } else f += widen(h);
        }
        if (write_out) vjg<float>(a.out)[m*D + col] = f;
        if (!a.hc) continue;
        auto hc = vjg<float>(a.hc) + 4*m*D + col;
        const float q0 = __builtin_nontemporal_load(hc), q1 = __builtin_nontemporal_load(hc + D);
        const float q2 = __builtin_nontemporal_load(hc + 2*D), q3 = __builtin_nontemporal_load(hc + 3*D);
        #pragma nounroll
        for (uint32_t k = 0; k < 4; ++k) {
            const auto c = comb + 16*m + k;
            const float p = post[4*m+k];
            if (write_out) {
                float s = c[0] * q0;
                s += c[4] * q1;
                s += c[8] * q2;
                s += c[12] * q3;
                hc[k*D] = p * f + s;
            } else hc[k*D] = sp::post_update(f, p, c[0], c[4], c[8], c[12], q0, q1, q2, q3);
        }
    }
}
} // namespace

extern "C" __global__ __launch_bounds__(sp::kArV3Threads, 8)
void vj_ds41_verify_ar_post_m_v3(const sp::ArArgs a) {
    ar_post(a);
    asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0) expcnt(0)" ::: "memory");
}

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
constexpr uint32_t D = b::kDim;

__device__ __forceinline__ float widen(uint16_t h) {
    const uint32_t bits = h;
    if ((bits & 0x7fffu) > 0x7c00u)
        return vjf::as_f32(((bits & 0x8000u) << 16u) | 0x7f800000u | ((bits & 0x3ffu) << 13u));
    return __half2float(__ushort_as_half(h));
}

// One spatial tile owns these columns in all M rows. Publish once and exit
// after hc_post; the next AQL packet, not a software join, publishes H locally.
__device__ __forceinline__ void ar_post(const sp::ArArgs& a) {
    const uint32_t tid = threadIdx.x, tile = blockIdx.x, M = a.M;
    const uint32_t col0 = tile * b::kTile;
    const bool write_out = a.write_out != 0;
    __shared__ vegajet::vmar::ArTileDesc desc;
    __shared__ uint32_t abort_down;
    if (tid == 0) {
        // If GEMV rejected its input, do not publish stale scratch as a
        // successful tile. Other ranks retain the bounded BAR0 timeout.
        if (write_out) abort_down = __builtin_nontemporal_load(vjgc<uint32_t>(a.status));
        desc.n = b::kTp;
        desc.me = a.me;
        desc.epoch = a.epoch;
        desc.rows = M * D;
        desc.tile_rows = M * b::kTile;
        desc.reserved[1] = 0;
        desc.flag = a.flag;
        #pragma unroll
        for (uint32_t r = 0; r < b::kTp; ++r) {
            desc.peer_rx[r] = a.peer_rx[r];
            desc.peer_flag[r] = a.peer_flag[r];
        }
    }
    __syncthreads();
    if (write_out && abort_down) return;
    #pragma nounroll
    for (uint32_t p = tid; p < M * (b::kTile / 2); p += sp::kArThreads) {
        const uint32_t elem = (p / (b::kTile / 2)) * D + col0 + 2 * (p % (b::kTile / 2));
#ifdef VJ_MACRO_COMBINE
        // The GEMV dispatch fence covers all planes. Never overwrite slot zero:
        // the FP32 partial exists only in registers until the FP16 wire pack.
        using Pair = float __attribute__((ext_vector_type(2)));
        const auto src = vjgc<Pair>(a.partial + 4ull * elem);
        Pair sum = src[0];
#pragma unroll
        for (unsigned j = 1; j < 7; ++j) sum += src[j * M * (D / 2)];
        bar::push_pair_3(desc, elem, sum[0], sum[1]);
#else
        const U2 u = __builtin_nontemporal_load(vjgc<U2>(a.partial + 4ull * elem));
        bar::push_pair_3(desc, elem, vjf::as_f32(u[0]), vjf::as_f32(u[1]));
#endif
    }
    // Use the same non-atomic sticky abort on timeout in both modes. Only
    // Mega's subsequent mix/collapse passes also need the tile verdict.
    const bool ok = bar::publish_and_wait<true, false>(desc, tile, tid, reinterpret_cast<uint32_t*>(vjg<uint32_t>(a.status)));
    if (!write_out && !tid) vjg<sp::Scratch>(a.scratch)->failed[tile] = !ok;
    if (!ok) return;

    const uint32_t col = col0 + tid, pitch = M * D / 2;
    auto rx = vjgc<uint32_t>(a.rx) + (a.epoch & 1u) * b::kTp * pitch + col / 2;
    const auto post = vjgc<float>(a.post), comb = vjgc<float>(a.comb);
    #pragma nounroll
    for (uint32_t m = 0; m < M; ++m, rx += D/2) {
        float f = 0.0f;
        #pragma unroll
        for (uint32_t r = 0; r < b::kTp; ++r) {
            const uint32_t w = __builtin_nontemporal_load(rx + r * pitch);
            const auto h = static_cast<uint16_t>(w >> (16u * (tid & 1u)));
            if (write_out) {
                // Match k7_down's FP16 conversion and reduction (including -0).
                const float v = __half2float(__ushort_as_half(h));
                f = r == 0 ? v : f + v;
            } else f += widen(h);
        }
        if (write_out) vjg<float>(a.out)[m*D + col] = f;
        if (!a.hc) continue;
        auto hc = vjg<float>(a.hc) + 4*m*D + col;
        const float q0 = hc[0], q1 = hc[D], q2 = hc[2*D], q3 = hc[3*D];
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

extern "C" __global__ __launch_bounds__(sp::kArThreads, 6)
#ifdef VJ_MACRO_COMBINE
void vj_verify_macro_ar(const sp::ArArgs a) {
    if (!a.write_out || a.M < 1 || a.M > 12 || gridDim.x != b::kTiles) return;
#else
void vj_ds41_verify_ar_post_m(const sp::ArArgs a) {
#endif
    ar_post(a);
    // Include the failure exits (which can still write the Mega verdict).
    asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0) expcnt(0)" ::: "memory");
}

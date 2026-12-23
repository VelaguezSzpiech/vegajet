// SPDX-License-Identifier: AGPL-3.0-only
// VJ_DS41_VERIFY_AR_V4=1: clean-slate 60-workgroup (one per MI50 CU) AR/Post.
// Geometry: 40 tiles of 88 columns + 20 tiles of 80 columns = 5120; every tile
// width is a multiple of four, so the push uses whole 16-byte U4 quads across
// all M tokens. The scalar epilogue preserves the baseline per-column rounding.
#include <hip/hip_runtime.h>
#include "ops/kernels/vj_bar0_direct_push.hiph"
#include "ops/kernels/vj_ds41_fused_math.hpp"
#include "ops/kernels/vj_ds41_verify_ar_post_split.hpp"

namespace {
namespace sp = vjds41split;
namespace b = vjds41batch;
namespace bar = vegajet::bar0;
using U4 = uint32_t __attribute__((ext_vector_type(4)));
constexpr uint32_t D = b::kDim;

__device__ __forceinline__ float widen(uint16_t h) {
    const uint32_t bits = h;
    if ((bits & 0x7fffu) > 0x7c00u)
        return vjf::as_f32(((bits & 0x8000u) << 16u) | 0x7f800000u | ((bits & 0x3ffu) << 13u));
    return __half2float(__ushort_as_half(h));
}

template <uint32_t Q>
__device__ __forceinline__ void ar_post_v4_body(const sp::ArArgs& a, uint32_t tile, uint32_t col0,
                                                vegajet::vmar::ArTileDesc& desc, uint32_t& abort_down) {
    const uint32_t tid = threadIdx.x, M = a.M;
    const bool write_out = a.write_out != 0;
    if (tid == 0) {
        if (write_out) abort_down = __builtin_nontemporal_load(vjgc<uint32_t>(a.status));
        desc.n = b::kTp;
        desc.me = a.me;
        desc.epoch = a.epoch;
        desc.rows = M * D;
        // ceil(rows / 60) keeps ar_tiles(desc) == 60 for every M in 2..6.
        desc.tile_rows = (M * D + sp::kArV4Tiles - 1u) / sp::kArV4Tiles;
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

    const uint32_t tasks = M * Q;
    #pragma nounroll
    for (uint32_t p = tid; p < tasks; p += sp::kArV4Threads) {
        const uint32_t m = p / Q, q = p - m * Q;
        const uint32_t elem = m * D + col0 + 4u * q;
        // One 16-byte U4 load per quad; aligned FP32 partial rows are 16 B aligned.
        const U4 u = *vjgc<U4>(a.partial + 4ull * elem);
        bar::push_pair_3(desc, elem, vjf::as_f32(u[0]), vjf::as_f32(u[1]));
        bar::push_pair_3(desc, elem + 2u, vjf::as_f32(u[2]), vjf::as_f32(u[3]));
    }
    const bool ok = bar::publish_and_wait<true, false>(desc, tile, tid,
                                                       reinterpret_cast<uint32_t*>(vjg<uint32_t>(a.status)));
    if (!write_out && !tid) vjg<sp::Scratch>(a.scratch)->failed[tile] = !ok;
    if (!ok) return;

    const uint32_t pitch = M * D / 2;
    const auto rx0 = vjgc<uint32_t>(a.rx) + (a.epoch & 1u) * b::kTp * pitch;
    const auto post = vjgc<float>(a.post), comb = vjgc<float>(a.comb);
    // A lane snapshots one column, not one quad: keeping four old HC
    // vectors live across the in-place stores spills at the 32-VGPR cap.
    constexpr uint32_t width = 4u * Q;
    #pragma nounroll
    for (uint32_t p = tid; p < M * width; p += sp::kArV4Threads) {
        const uint32_t m = p / width, col = col0 + p % width;
        const auto rxm = rx0 + m * (D / 2) + col / 2;
        float f = 0.0f;
        #pragma unroll
        for (uint32_t r = 0; r < b::kTp; ++r) {
            const uint32_t w = __builtin_nontemporal_load(rxm + r * pitch);
            const auto h = static_cast<uint16_t>(w >> (16u * (col & 1u)));
            if (write_out) {
                const float v = __half2float(__ushort_as_half(h));
                f = r == 0u ? v : f + v;
            } else f += widen(h);
        }
        if (write_out) vjg<float>(a.out)[m * D + col] = f;
        if (!a.hc) continue;
        const auto hc = vjg<float>(a.hc) + 4u * m * D + col;
        const float q0 = hc[0], q1 = hc[D], q2 = hc[2u * D], q3 = hc[3u * D];
        #pragma nounroll
        for (uint32_t k = 0; k < 4u; ++k) {
            const auto c = comb + 16u * m + k;
            const float pw = post[4u * m + k];
            hc[k * D] = write_out
                ? sp::post_update_moe(f, pw, c[0], c[4], c[8], c[12], q0, q1, q2, q3)
                : sp::post_update(f, pw, c[0], c[4], c[8], c[12], q0, q1, q2, q3);
        }
    }
}
} // namespace

extern "C" __global__ __launch_bounds__(vjds41split::kArV4Threads, 8)
void vj_ds41_verify_ar_post_m_v4(const vjds41split::ArArgs a) {
    const uint32_t tile = blockIdx.x;
    if (tile >= vjds41split::kArV4Tiles) return;
    __shared__ vegajet::vmar::ArTileDesc desc;
    __shared__ uint32_t abort_down;
    const uint32_t col0 = vjds41split::ar_v4_col0(tile);
    if (tile < vjds41split::kArV4BigTiles)
        ar_post_v4_body<vjds41split::kArV4BigQuads>(a, tile, col0, desc, abort_down);
    else
        ar_post_v4_body<vjds41split::kArV4SmallQuads>(a, tile, col0, desc, abort_down);
    asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0) expcnt(0)" ::: "memory");
}

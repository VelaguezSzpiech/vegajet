// SPDX-License-Identifier: AGPL-3.0-only
// Only rank-local stacked scoring. Every query retains its own causal mask,
// signed dot products, scales and weights. Only the raw 68-byte key is shared.
#include "ops/kernels/m5n/vj_m5n_lanes_rows.hiph"
#include "ops/kernels/m5n/vj_m5n_attn_body.hiph"
using namespace vegajet::m5n;
#ifndef SCORE_SPLIT
#define SCORE_SPLIT 1
#endif
#ifndef SCORE_KEYS
#define SCORE_KEYS 128
#endif
namespace {
constexpr unsigned split = SCORE_SPLIT, keys = SCORE_KEYS, block = keys * split;
static_assert(split == 1 || split == 2 || split == 4);
static_assert(block >= 128 && block <= 512 && block % 64 == 0);
static_assert(kIkeyRow == 68 && kIqueryRow == 132 && kIdxHeads == 4 && sizeof(IdxScoreLanesKA) == 216);
struct Queries {
    uint4 q[3][4][8];
    float scale[3][4], weight[3][4];
};
__device__ __forceinline__ uint4 alternating(const uint4& v) {
    return make_uint4(perm8(v.y, v.x, 0x06040200), perm8(v.y, v.x, 0x07050301), perm8(v.w, v.z, 0x06040200),
                      perm8(v.w, v.z, 0x07050301));
}
template <unsigned N>
__device__ __forceinline__ void score_rows(const IdxScoreArgs& a, const LaneRows& rows, unsigned first, unsigned key,
                                           unsigned j, Queries& y) {
    const unsigned i = threadIdx.x, sub = i & (split - 1);
    const RowAt r = row_at(rows, first);
    if (i < 32 * N) {
        const unsigned p = i / 32, h = (i >> 3) & 3;
        const auto* src = a.iq + __umul24((first + p) * 4 + h, 132u);
        y.q[p][h][i & 7] = alternating(load_u4(src, i & 7));
        if ((i & 7) == 0) {
            y.scale[p][h] = *reinterpret_cast<const float*>(src + 128);
            y.weight[p][h] = a.iw[(first + p) * 4 + h];
        }
    }
    const unsigned pos = key <= r.pos + N - 1 ? key : 0;
    const auto* rec = a.ikey + __umul24(__umul24(r.lane, rows.lane_rows) + pos, 68u);
    const float ks = *reinterpret_cast<const float*>(rec + 64);
    uint4 raw[4 / split];
#pragma unroll
    for (unsigned b = 0; b < 4 / split; ++b)
        raw[b] = load_u4(rec, b * split + sub);
    __syncthreads();
    int dot[N][4] = {};
#pragma unroll
    for (unsigned b = 0; b < 4 / split; ++b) {
        const unsigned u[4] = {raw[b].x, raw[b].y, raw[b].z, raw[b].w};
#pragma unroll
        for (unsigned d = 0; d < 2; ++d) {
            // A signed nibble in the upper half of a byte is exactly 16*x.
            const unsigned v = u[2 * d], w = u[2 * d + 1];
            constexpr unsigned high = 0xf0f0f0f0u;
            const uint4 k = make_uint4((v << 4) & high, v & high, (w << 4) & high, w & high);
#pragma unroll
            for (unsigned p = 0; p < N; ++p) {
#pragma unroll
                for (unsigned h = 0; h < 4; ++h) {
                    auto q = y.q[p][h][2 * (b * split + sub) + d];
                    auto& s = dot[p][h];
                    s = sdot4(k.w, q.w, sdot4(k.z, q.z, sdot4(k.y, q.y, sdot4(k.x, q.x, s))));
                }
                if constexpr (split > 1)
                    asm volatile("" : "+v"(dot[p][0]), "+v"(dot[p][1]), "+v"(dot[p][2]), "+v"(dot[p][3])::"memory");
            }
        }
    }
#pragma unroll
    for (unsigned p = 0; p < N; ++p) {
        float score = 0.f;
#pragma unroll
        for (unsigned h = 0; h < 4; ++h) {
            int s = dot[p][h];
#pragma unroll
            for (unsigned o = 1; o < split; o *= 2)
                s += __shfl_xor(s, o, 64);
            const float dot_scaled = float(s >> 4) * (y.scale[p][h] * ks);
            score = fmaf(fmaxf(dot_scaled, 0.f), y.weight[p][h], score);
        }
        if (!sub) a.score[(first + p) * a.nmax + j] = key <= r.pos + p ? score : -__int_as_float(0x7f800000);
    }
}
} // namespace
extern "C" __global__ __launch_bounds__(block)
    __attribute__((amdgpu_num_vgpr(48))) void vj_m5n_packed_score(const IdxScoreLanesKA) {
    const auto* k = (const __attribute__((address_space(4))) IdxScoreLanesKA*)__builtin_amdgcn_kernarg_segment_ptr();
    const auto& a = *(const IdxScoreArgs*)&k->a;
    const auto& rows = *(const LaneRows*)&k->rows;
    const unsigned row = blockIdx.x, j = blockIdx.y * keys + threadIdx.x / split;
    __shared__ Queries q;
    if (a.pos) {
        const auto* ids = (const unsigned*)(a.score + rows.m * 32768);
        const unsigned key = 8 * ids[row * 2048 + (j >> 3)] + (j & 7);
        score_rows<1>(a, rows, row, key, j, q);
    } else {
        const unsigned run = rows.run[row], first = run & 255;
        if ((run >> 8) == 3)
            score_rows<3>(a, rows, first, 8 * j, j, q);
        else if ((run >> 8) == 2)
            score_rows<2>(a, rows, first, 8 * j, j, q);
        else
            score_rows<1>(a, rows, first, 8 * j, j, q);
    }
}

// SPDX-License-Identifier: AGPL-3.0-only
// VJ_DS41_VERIFY_FLAT_FUSE=1: high-occupancy standalone micro RMS / quant row kernel.
//
// The standalone vj_ds41_micro_rms runs 8 WGs per (row, token) and duplicates the full-row
// RMS sum in every WG (4 waves x 8 WGs); at M=4 that is only 32 WGs on a 60-CU MI50, so the
// kernel is latency-bound and flat in M. This flat twin keeps the identical per-lane FMA
// chain / wave_sum butterfly / 32-column quant math, but:
//   * accepts any host gridDim.x as the number of groups (32 WGs per (row, token) when
//     launched by the flat host path): each 32-column block is still computed by one
//     half-wave and every block's arithmetic is independent of the block assignment;
//   * software-pipelines two 512-column load groups in the RMS sum (issue 16 loads, then
//     run the exact 8+8 ordered fmaf chain) so the latency-bound sum loop has half as many
//     dependent memory rounds while staying <=40 VGPR;
//   * ends with s_waitcnt(0) so the strict-gate audit sees no terminal drain hazard.
#define VJ_DS41_MICRO_ROWS_ONLY
#define VJ_DS41_RMS_QUANT_ROW_ONLY
#include "vj_ds41_rms_quant.hip"
#undef VJ_DS41_RMS_QUANT_ROW_ONLY
#undef VJ_DS41_MICRO_ROWS_ONLY
#include "vj_ds41_verify_micro_batch.hpp"

namespace vjflatrms {
using namespace vjrmsq;

// Exact block math of vjrmsq::rms_quant_row<false, 8u> with the pipelined sum loop and the
// generalized (group, groups) block stride already used by the fx phase body.
__device__ __forceinline__ void rms_quant_flat(const vjds41spec::RmsQuantArgs& a, uint32_t group,
                                               uint32_t groups) {
    const uint32_t cols = a.cols;
    const uint32_t mode = a.mode;
    if (cols == 0u || (cols & 31u) != 0u || mode > 2u || !groups) return;
    const RQCF x = reinterpret_cast<RQCF>(a.x);
    const RQCF w = reinterpret_cast<RQCF>(a.w);
    const RQF out = reinterpret_cast<RQF>(a.out);
    const RQI8 q = reinterpret_cast<RQI8>(a.q);
    const RQF sc = reinterpret_cast<RQF>(a.sc);

    const uint32_t tid = threadIdx.x;
    const uint32_t sub = tid & 31u;
    const uint32_t hw = tid >> 5;
    const uint32_t lane = tid & 63u;
    const uint32_t nb = cols >> 5;

    const uint32_t limit = cols & ~511u;
    float ss = 0.0f;
    uint32_t first = lane;
    // Two 512-column groups per step: load 16 values, then execute the exact 8+8 ordered
    // fmaf chain. The accumulation order is identical to the 8-load loop.
    for (; first + 512u < limit; first += 1024u) {
        float xv[16];
#pragma unroll
        for (unsigned j = 0; j < 8; ++j) xv[j] = x[first + 64u * j];
#pragma unroll
        for (unsigned j = 0; j < 8; ++j) xv[8u + j] = x[first + 512u + 64u * j];
#pragma unroll
        for (unsigned j = 0; j < 8; ++j) ss = fmaf(xv[j], xv[j], ss);
#pragma unroll
        for (unsigned j = 0; j < 8; ++j) ss = fmaf(xv[8u + j], xv[8u + j], ss);
    }
    for (; first < limit; first += 512u) {
        float xv[8];
#pragma unroll
        for (unsigned j = 0; j < 8; ++j) xv[j] = x[first + 64u * j];
#pragma unroll
        for (unsigned j = 0; j < 8; ++j) ss = fmaf(xv[j], xv[j], ss);
    }
    for (uint32_t c = first; c < cols; c += 64u) {
        const float xv = x[c];
        ss = fmaf(xv, xv, ss);
    }
    const float inv = rsqrtf(wave_sum(ss) / static_cast<float>(cols) + a.eps);

    for (uint32_t b = hw + group * 8u; b < nb; b += groups * 8u) {
        const uint32_t c = (b << 5) + sub;
        const float xv = c < cols ? x[c] : 0.0f;
        const float wv = c < cols ? w[c] : 0.0f;
        const float v = c < cols ? (xv * inv) * wv : 0.0f;
        if (out && c < cols) out[c] = v;
        if (mode == 2u) continue;
        const float mx = warp32_max(fabsf(v));
        if (mode == 1u) {
            const float d = mx * (1.0f / 127.0f);
            const float id = mx > 0.0f ? 127.0f / mx : 0.0f;
            if (c < cols) {
                int32_t code = __float2int_rn(v * id);
                code = code > 127 ? 127 : (code < -127 ? -127 : code);
                q[c] = static_cast<int8_t>(code);
            }
            if (sub == 0u) sc[b] = d;
        } else {
            const float d = mx * (1.0f / 7.0f);
            const float id = mx > 0.0f ? 7.0f / mx : 0.0f;
            int32_t code = 0;
            if (c < cols) {
                code = __float2int_rn(v * id);
                code = code > 7 ? 7 : (code < -8 ? -8 : code);
            }
            const uint32_t odd = __shfl_down(static_cast<uint32_t>(code) & 0xFu, 1u, 32u);
            float sum = static_cast<float>(code);
            sum += __shfl_xor(sum, 16, 32u);
            sum += __shfl_xor(sum, 8, 32u);
            sum += __shfl_xor(sum, 4, 32u);
            sum += __shfl_xor(sum, 2, 32u);
            sum += __shfl_xor(sum, 1, 32u);
            if ((sub & 1u) == 0u)
                q[b * 16u + (sub >> 1)] =
                    static_cast<int8_t>((static_cast<uint32_t>(code) & 0xFu) | (odd << 4));
            if (sub == 0u) {
                sc[2u * b] = d;
                sc[2u * b + 1u] = d * sum;
            }
        }
    }
}
} // namespace vjflatrms

extern "C" __global__ __launch_bounds__(256, 6) __attribute__((amdgpu_num_vgpr(40)))
void vj_ds41_micro_rms_flat(vjmicro::Args args) {
    const uint32_t bx = blockIdx.x;
    const bool pair = args.rows[1].base.cols != 0u;
    uint32_t row = 0u, group = bx, groups = gridDim.x;
    if (pair) {
        if (gridDim.x < 2u || (gridDim.x & 1u)) return;
        row = bx & 1u;
        group = bx >> 1;
        groups = gridDim.x >> 1;
    }
    vjflatrms::rms_quant_flat(vjmicro::at(args.rows[row], blockIdx.y), group, groups);
    __builtin_amdgcn_s_waitcnt(0);
}

// SPDX-License-Identifier: AGPL-3.0-only
// Exact wave64 prefill specialization. One workgroup owns a (sequence,head);
// eight waves process eight prompt positions together. Each lane owns the
// same coordinate in both 64-element halves of the stock 128-element head.
// This keeps the original two DPP reduction trees and FMA order unchanged.
#include "ops/kernels/q4/q4_dev.hiph"

using namespace vegajet::q4;

extern "C" __global__ __launch_bounds__(512) void vj_q4_tg_conv(const LinAttnStepKA a) {
    constexpr uint32_t rows_per_tile = 8, banks = 3, slots = banks * rows_per_tile;
    static_assert(kLinHeadDim == 128);
    // Three 8-row banks: previous three-row halo, current tile, next tile.
    // A faster wave may start writing the next bank before a slower wave
    // finishes reading the current/previous banks; none of those cells alias.
    // The following iteration's barrier prevents any wave getting two tiles ahead.
    __shared__ float field[slots][kLinHeadDim];
    const uint32_t head = blockIdx.x, seq = blockIdx.y;
    if (head >= 2u * a.qk_heads + a.v_heads || seq >= a.n_seqs) return;
    const uint32_t tid = threadIdx.x, wave = Q4_UNIFORM(tid >> 6), lane = tid & 63u;
    const auto* starts = VJ_GLOBAL_PTR(const uint32_t, a.seq_starts);
    const uint32_t first = starts[seq], end = starts[seq + 1];
    if (first >= end) return;
    const uint32_t rows = end - first;
    const uint32_t sid = VJ_GLOBAL_PTR(const uint32_t, a.seq_ids)[first];
    const uint32_t p = VJ_GLOBAL_PTR(const uint32_t, a.positions)[first];
    const uint32_t ch = head * kLinHeadDim + lane;
    auto* hist = VJ_GLOBAL_PTR(float, a.conv_state) + uint64_t(sid) * 4u * a.conv_dim + ch;
    auto* src = VJ_GLOBAL_PTR(float, a.qkv) + uint64_t(first) * a.qkv_stride + ch;
    const auto* w = VJ_GLOBAL_PTR(const float, a.conv_w) + 4u * ch;
    const float w00 = w[0], w01 = w[1], w02 = w[2], w03 = w[3];
    const float w10 = w[256], w11 = w[257], w12 = w[258], w13 = w[259];
    if (wave < 3u) {
        const uint32_t off = ((p + 1u + wave) & 3u) * a.conv_dim;
        field[slots - 3u + wave][lane] = hist[off];
        field[slots - 3u + wave][64u + lane] = hist[off + 64u];
    }
    uint32_t bank = 0;
    for (uint32_t t = 0; t < rows; t += rows_per_tile) {
        const uint32_t row = t + wave, slot = bank + wave;
        const uint64_t k = uint64_t(row) * a.qkv_stride;
        float x0 = 0.0f, x1 = 0.0f;
        if (row < rows) {
            x0 = src[k];
            x1 = src[k + 64u];
            field[slot][lane] = x0;
            field[slot][64u + lane] = x1;
        }
        __syncthreads();  // Every wave captured its raw inputs before in-place output.
        if (row < rows) {
            const uint32_t sm3 = slot >= 3u ? slot - 3u : slot + slots - 3u;
            const uint32_t sm2 = slot >= 2u ? slot - 2u : slot + slots - 2u;
            const uint32_t sm1 = slot >= 1u ? slot - 1u : slot + slots - 1u;
            float y0 = silu_dev(fmaf(w03, x0, fmaf(w02, field[sm1][lane],
                                fmaf(w01, field[sm2][lane], w00 * field[sm3][lane]))));
            float y1 = silu_dev(fmaf(w13, x1, fmaf(w12, field[sm1][64u + lane],
                                fmaf(w11, field[sm2][64u + lane], w10 * field[sm3][64u + lane]))));
            if (head < 2u * a.qk_heads) {
                const float s0 = vjred::sum64_dpp(y0 * y0), s1 = vjred::sum64_dpp(y1 * y1);
                const float inv = rsqrtf(s0 + s1 + a.eps);
                y0 *= inv;
                y1 *= inv;
            }
            src[k] = y0;
            src[k + 64u] = y1;
            if (row + 4u >= rows) {
                const uint32_t off = ((p + row) & 3u) * a.conv_dim;
                hist[off] = x0;
                hist[off + 64u] = x1;
            }
        }
        bank = bank == slots - rows_per_tile ? 0u : bank + rows_per_tile;
    }
}

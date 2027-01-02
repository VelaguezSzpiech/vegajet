// SPDX-License-Identifier: AGPL-3.0-only
// Hy4.1 Flash: attn_output of one card with the output gate, FP32 x Q8. A lane keeps 16 inputs and walks down the rows
// (inner loop of lane kexp, vj_hy41_q8_row1.hip); rows come in the order r, r + 1024, r + 2048, so a workgroup can send whole cells.
#include "ops/kernels/hy41/vj_hy41_attn_common.hiph"
using namespace vegajet::hy41;
using namespace vegajet::hy41::attn;
namespace {
DI uint32_t bits(float f) { return __builtin_bit_cast(uint32_t, f); }
}  // namespace

extern "C" __global__ __launch_bounds__(kOutLanes, 1) void vj_hy41_out(OutKA a) {
    __shared__ float part[(kOutTasks * 3 + 1) * kOutBlocks];
    const uint32_t t = __builtin_amdgcn_workitem_id_x(), blk = t >> 4, l = t & 15;
    const Span u = out_share(__builtin_amdgcn_workgroup_id_x());
    if (blk < a.nb) {
        const uint32_t cols = a.nb * 256, stride = q8_stride(cols), at = blk * 256 + l * 16;
        const G<const uint8_t> w = gp<const uint8_t>(a.w);
        float x[16];
        {
            const f16v o = ld<f16v>(a.o + at * 4ull);
            UN for (int i = 0; i < 16; i++) x[i] = o[i];
            if (a.gate) { const f16v g = ld<f16v>(a.gate + at * 4ull); UN for (int i = 0; i < 16; i++) x[i] /= 1.f + __expf(-g[i]); }
        }
        uint32_t left = u.n * 3, third = 0, slot = blk;
        uint32_t row = u.first * stride, so = cols + blk * 16 + (l >> 1) * 2;           // W has less than 4 GiB: 32-bit offsets
        const auto fetch = [&] { Row r; r.q = ld_q16(uint64_t(w + (row + at))); r.s = *reinterpret_cast<G<const _Float16>>(w + (row + so)); return r; };
        // after the last row the fetch repeats it: no branch around a load
        const auto step = [&] { const bool wrap = third == 2; row += left > 1 ? (wrap ? stride - 2048 * stride : 1024 * stride) : 0; third = wrap ? 0 : third + 1; left -= left > 1; };
        const auto put = [&](float v) { if (l == 15) part[slot] = v; slot += a.nb; };  // row i at (i + 1) nb; the first call is empty
        Row r[3];
        UN for (int p = 0; p < 2; p++) { r[p] = fetch(); step(); }
        __builtin_amdgcn_sched_barrier(0);
        float prev = 0;
        #pragma unroll 1
        for (uint32_t n = 0; n < u.n; n++)
            UN for (int p = 0; p < 3; p++) {
                r[(p + 2) % 3] = fetch(); step();
                __builtin_amdgcn_sched_barrier(0);
                const float v = row_dot(r[p], x);
                put(sum16(prev));
                prev = v;
            }
        put(sum16(prev));
    }
    __syncthreads();
    if (t < u.n) {
        float y[3];
        UN for (uint32_t i = 0; i < 3; i++) {
            y[i] = 0;
            #pragma unroll 2
            for (uint32_t b = 0; b < a.nb; b++) y[i] += part[(t * 3 + i + 1) * a.nb + b];
            gp<float>(a.partial)[u.first + t + i * kCells] = y[i];
        }
        if (a.tx[0]) {
            const uint32_t b0 = bits(y[0]), b1 = bits(y[1]), b2 = bits(y[2]);
            const u4 c = {b0, b1, b2, cell_check(b0, b1, b2, a.tag)};
            const uint64_t o = (u.first + t) * 16ull;
            send_cell(c, a.tx[0] + o, a.tx[1] + o);
        }
    }
}

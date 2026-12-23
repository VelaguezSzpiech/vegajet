// SPDX-License-Identifier: AGPL-3.0-only
#include "vj_dspark_v4.hiph"
namespace vjdsparkv4 {
using namespace vjdsparkv3;
// One WG owns one complete A4 block. Keep each dot's wave64 grouping,
// including the cross-half addition before the five half-wave sums.
V4_ENTRY void vj_dspark_v4_woa(Woa args) {
    const auto& a = args.dense;
    const unsigned i = threadIdx.x, l = i&63, g = blockIdx.y;
    const unsigned nb = a.dg/32, n = gridDim.y*nb;
    const auto codes = vj_w4_make_src(reinterpret_cast<const uint8_t*>(a.weights));
    const auto scales = vj_w4_make_src(reinterpret_cast<const uint8_t*>(a.weights+16ull*n*a.rows));
    __shared__ float tile[5][32];
    const unsigned r0 = g*a.rows + blockIdx.x*32;
#pragma unroll 1
    for (unsigned j = i/64; j < 32; j += 4) {
        float acc[5] = {};
#pragma unroll 1
        for (unsigned b = l; b < nb; b += 64) {
            const unsigned v = g*nb+b, wb = (r0+j)*nb+b;
            const uint4 w = vj_w4_load_b128(codes,wb*16);
            const float sc = w4_f16_to_f32(vj_w4_load_b16(scales,wb*2));
#pragma unroll
            for (unsigned t = 0; t < 5; ++t) if (t < a.queries) {
                const auto x = at<const uint4>(a.x[t]);
                const uint4 lo = x[v], hi = x[n+v];
                const auto m = meta_at_v3(a.x[t]+32ull*n,v);
                int p = w4_dot_word(w.x,lo.x,lo.y,0);
                p = w4_dot_word(w.y,lo.z,lo.w,p);
                p = w4_dot_word(w.z,hi.x,hi.y,p);
                p = w4_dot_word(w.w,hi.z,hi.w,p);
                acc[t] = fmaf(float(p-m.sum),sc*m.scale,acc[t]);
                w4_sched_fence();
            }
        }
#pragma unroll
        for (unsigned t = 0; t < 5; ++t) if (t < a.queries) {
            const float z = sum32(acc[t]+__shfl_xor(acc[t],32,64));
            if (!l) tile[t][j] = z;
        }
    }
    __syncthreads();
    const unsigned t = i/32;
    if (t < a.queries) {
        const auto& row = args.quant.row[t];
        quant_v3<true>(tile[t][i&31], r0/32, i&31, row.q, row.scale);
    }
    w4_drain_all();
}
} // namespace vjdsparkv4

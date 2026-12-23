// SPDX-License-Identifier: AGPL-3.0-only
#include "vj_dspark_v4.hiph"
namespace vjdsparkv4 {
using namespace vjdsparkv3;
// Cache the compact activation via ordinary buffer reads; stream the
// much larger weight plane. A single lane owns all four in-place writes,
// so there is no cross-wave residual hazard or per-token WG barrier.
V4_ENTRY void vj_dspark_v4_ob(ObHcPostV3Args a) {
    const unsigned i = threadIdx.x, l = i&31, r = blockIdx.x*8+i/32;
    if (r >= a.rows) return;
    const unsigned nb = a.cols/32;
    const auto codes = vj_w4_make_src(reinterpret_cast<const uint8_t*>(a.w));
    const auto scales = vj_w4_make_src(reinterpret_cast<const uint8_t*>(a.ws));
    float acc[5] = {};
#pragma unroll 1
    for (unsigned b = l; b < nb; b += 32) {
        const unsigned wb = r*nb+b;
        const uint4 w = vj_w4_load_b128(codes,wb*16);
        const float sc = w4_f16_to_f32(vj_w4_load_b16(scales,wb*2));
#pragma unroll
        for (unsigned t = 0; t < 5; ++t) if (t < a.m) {
            const auto v = raw_b128(a.row[t].x,16*b);
            const float s = scale_at_v3(a.row[t].xs,b);
            const int d = dot8x4_act(w,{v.x,v.y,v.z,v.w});
            acc[t] = fmaf(float(d),sc*s,acc[t]);
            w4_sched_fence();
        }
    }
    __shared__ float tile[5][8];
#pragma unroll
    for (unsigned t = 0; t < 5; ++t) if (t < a.m) {
        const float z = sum32(acc[t]);
        if (!l) tile[t][i/32] = z;
    }
    // One writer per (token, row). All eight half-waves participate even
    // on short query tiles. The host requires a whole eight-row tile.
    __syncthreads();
    const unsigned t = i/8, row = blockIdx.x*8+i%8;
    if (t < a.m) {
        const auto& rt = a.row[t];
        const auto v = at<float>(rt.res)+row;
        const auto c = at<const float>(rt.comb), p = at<const float>(rt.post);
        const float x = v[0], y = v[a.rows], u = v[2*a.rows], w = v[3*a.rows];
#pragma unroll 1
        for (unsigned j = 0; j < 4; ++j) {
            float z = c[j]*x + c[4+j]*y;
            z += c[8+j]*u;
            z += c[12+j]*w;
            v[j*a.rows] = p[j]*tile[t][i%8] + z;
        }
    }
    w4_drain_all();
}
} // namespace vjdsparkv4

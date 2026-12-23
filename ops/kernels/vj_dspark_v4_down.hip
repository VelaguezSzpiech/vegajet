// SPDX-License-Identifier: AGPL-3.0-only
#include "vj_dspark_v4.hiph"
namespace vjdsparkv4 {
using namespace vjdsparkv3;
// One token per y plane. Precompact all active slots in one cooperative
// pass, rather than a barrier per slot and a serial loop over tokens.
V4_ENTRY void vj_dspark_v4_down(DraftBatchV3 batch) {
    const auto a = batch.get<DownArgs>(blockIdx.y);
    const unsigned i = threadIdx.x, l = i&31, r = blockIdx.x*8+i/32;
    const unsigned nb = a.inter/32, steps = (nb+31)/32;
    __shared__ uint4 code[3][72];
    __shared__ F2H scale[3][72];
    const unsigned j = i/nb, b = i%nb;
    if (j < a.top_k && at<const unsigned>(a.ids)[j] < a.experts) {
        const auto c = q3_compact(at<const U4>(a.eq)[i]);
        code[j][b] = {c.x,c.y,c.z,c.w};
        scale[j][b] = ld_f2(a.es,i);
    }
    float shared = 0.f;
    if (r < a.dim) {
#pragma unroll 1
        for (unsigned k = l; k < nb; k += 32) {
            const unsigned off = r*nb+k;
            const auto w = nt_load_u4(a.shared_down,off);
            const float s = vjdsparkv3::half(at<const uint16_t>(a.shared_down_s)[off]);
            const auto x = raw_b128(a.sq,16*k);
            shared = fmaf(float(dot8x4_v3(w,x)),s*scale_at_v3(a.ss,k),shared);
        }
        shared = sum32(shared);
    }
    __syncthreads();
    if (r >= a.dim) return;
    float z = 0.f;
#pragma unroll 1
    for (unsigned k = 0; k < a.top_k; ++k) {
        const unsigned id = at<const unsigned>(a.ids)[k];
        float dot = 0.f;
        if (id < a.experts) dot = down_routed_row(a,id,nb,steps,r,l,code[k],scale[k]);
        z = fmaf(at<const float>(a.weights)[k],dot,z);
    }
    if (!l) at<float>(a.y)[r] = z + shared;
    w4_drain_all();
}
} // namespace vjdsparkv4

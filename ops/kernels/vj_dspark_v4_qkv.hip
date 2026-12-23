// SPDX-License-Identifier: AGPL-3.0-only
#include "vj_dspark_v4_finish.hiph"
namespace vjdsparkv4 {
// For the paired half-wave path keep the V3 five-row tile, so each Q/KV
// weight block is fetched once. The last layer still has all KV rows.
extern "C" __global__ __launch_bounds__(256,6) void vj_dspark_v4_qkv(Qkv a) {
    const unsigned width = a.q.format==Q8Workgroup ? 1 : a.q.format==Q8Wave64 ? 4 : 8;
    const unsigned split = (a.q.rows+width-1)/width;
    const auto& d = blockIdx.x < split ? a.q : a.kv;
    const unsigned block = blockIdx.x < split ? blockIdx.x : blockIdx.x-split;
    if (gridDim.y == 1 && d.format == Q8Halfwave) {
        dense_staged_w32<5>(d,block,Q8Halfwave);
    } else if (blockIdx.y < d.m) {
        DenseArgs one{};
        one.w = d.w; one.ws = d.ws; one.cols = d.cols; one.rows = d.rows;
        one.row[0] = d.row[blockIdx.y]; one.m = 1;
        if (d.format==Q8Halfwave || d.format==W4A8)
            dense_staged_w32<1>(one,block,static_cast<DenseFormat>(d.format));
        else if (d.format==Q8Workgroup) dense<Q8Workgroup,1>(one,block);
        else dense<Q8Wave64,1>(one,block);
    }
    if (!finish(a.arrived)) return;
    // draft_norm redundantly computes the same RMS in each wave. Assign
    // each wave complete rows instead, with exactly the original lane tree.
    const unsigned l = threadIdx.x&63;
    for (unsigned j = __builtin_amdgcn_readfirstlane(threadIdx.x/64); j < a.q.m+a.kv.m; j += 4) {
        const auto n = record<NormGrid::Item>(a.norms,j);
        const auto x = ptr<const float>(n.row.x), w = ptr<const float>(n.row.norm);
        float ss = 0.f;
        for (unsigned i = l; i < n.cols; i += 64) ss = fmaf(x[i],x[i],ss);
        const float inv = rsqrtf(sum<64>(ss)/n.cols+n.eps);
        for (unsigned i = l; i < n.cols; i += 64) {
            const float v = x[i]*inv*(w ? w[i] : 1.f);
            if (n.row.y) ptr<float>(n.row.y)[i] = v;
            if (n.mode==3) quant<true>(v,i/32,i&31,n.row.q,n.row.scale);
        }
    }
    __threadfence();
}
} // namespace vjdsparkv4

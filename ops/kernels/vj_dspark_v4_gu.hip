// SPDX-License-Identifier: AGPL-3.0-only
#include "vj_dspark_v4.hiph"
namespace vjdsparkv4 {
using namespace vjdsparkv3;
// Schedule routed slots independently. Two queries choosing the same
// expert own different output slots; no route-mask scan or serial batches.
// Keep V3 weight reuse for the always-shared W4 bank.
V4_ENTRY void vj_dspark_v4_gu(DraftBatchV3 batch) {
    const auto a = batch.get<GateUpArgs>(0);
    const unsigned nb = a.inter/32, n = a.dim/32, steps = (n+31)/32;
    const unsigned owner = blockIdx.x/nb, b = blockIdx.x%nb, tid = threadIdx.x;
    if (!blockIdx.x && !tid)
        for (unsigned q = 0; q < batch.n; ++q)
            invalid_ids_v3(batch.get<GateUpArgs>(q).ids,a.top_k,a.experts,a.status);
    __shared__ GuShared sh;
    if (owner == batch.n*a.top_k) {
        gu_compute<true>(batch,a,0x11111,0,b,nb,n,steps,tid,sh);
    } else {
        const unsigned q = owner/a.top_k, slot = owner%a.top_k;
        const auto row = batch.get<GateUpArgs>(q);
        const unsigned id = at<const unsigned>(row.ids)[slot];
        DraftBatchV3 one{batch.table + q*sizeof(GateUpArgs),1,0};
        if (id < a.experts) gu_compute<false>(one,a,slot+1,id,b,nb,n,steps,tid,sh);
    }
    w4_drain_all();
}
} // namespace vjdsparkv4

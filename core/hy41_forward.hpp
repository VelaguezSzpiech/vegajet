// SPDX-License-Identifier: AGPL-3.0-only
// Post-pass over the already fused one-row list. Do not remove the consumer barrier:
// the sender still writes the local FP32 partial (no self cell or polling). No extra kernel.
#pragma once
#include "core/hy41_attn_layout.hpp"
#include "core/hy41_step.hpp"
#include "core/hy41_ffn_abi.hpp"
#include <cstring>
namespace vegajet::hy41 {
// Return false without changing either launch on an unsupported or already sent pair.
inline bool forward_pair(Launch& product, Launch& site) {
    if (!product.kernel || !site.kernel || !product.what || product.layer>=kLayers || product.gy!=1 || site.gy!=1) return false;
    const bool moe=!std::strcmp(product.what,"ffn out");
    if (!moe && std::strcmp(product.what,"out")) return false;
    if (moe && !product.layer) return false;
    if (std::strcmp(site.kernel,"vj_hy41_hc_site")==0) {
        if (site.bytes!=sizeof(HcSiteKA) || site.gx!=1 || site.block!=1024) return false;
    } else if (std::strcmp(site.kernel,"vj_hy41_site")==0) {
        if (site.bytes!=sizeof(SiteKA) || site.gx!=kSiteGroups || site.block!=kSiteThreads) return false;
    } else return false;
    HcSiteKA h;
    std::memcpy(&h,site.ka,sizeof h);
    const auto& e=h.ex;
    if (h.M!=1 || !h.partial || h.sent || !e.status || e.card>=kCards || !e.tag || e.tag>65535 || e.tx[e.card] || e.rx[e.card]) return false;
    const unsigned nb=moe ? 8u : value_cols(product.layer,e.card).count/256;
    attn::OutKA a{};
    if (!std::strcmp(product.kernel,"vj_hy41_out")) {
        if (moe || product.bytes!=sizeof a || product.block!=attn::kOutLanes || product.gx!=attn::kOutGroups) return false;
        std::memcpy(&a,product.ka,sizeof a);
        if (a.tx[0] || a.tx[1] || a.nb!=nb) return false;
    } else {
        const char* kernel=nb<=8?"vj_hy41_q8_row1_nb8":nb<=12?"vj_hy41_q8_row1_nb12":"vj_hy41_q8_row1_nb24";
        if (std::strcmp(product.kernel,kernel) || product.bytes!=sizeof(Q8Args)) return false;
        Q8Args q;
        std::memcpy(&q,product.ka,sizeof q);
        const auto& s=q.s[0];
        if (q.abi!=kQ8Abi || q.nseg!=1 || s.rows!=kDim || s.shape!=(nb|256u) || s.wg_end!=product.gx) return false;
        a.w=s.w; a.o=s.x; a.partial=s.y; a.nb=nb;
    }
    if (!a.w || !a.o || a.partial!=h.partial || a.nb>attn::kOutBlocks) return false;
    unsigned n=0;
    for (unsigned p=0;p<kCards;++p) if (p!=e.card) {
        if (!e.tx[p] || !e.rx[p] || ((e.tx[p]|e.rx[p])&15)) return false;
        a.tx[n++]=e.tx[p];
    }
    if (a.tx[0]==a.tx[1]) return false;
    a.tag=e.tag;
    h.sent=1;
    product.kernel="vj_hy41_out"; product.gx=attn::kOutGroups; product.block=attn::kOutLanes; product.bytes=sizeof a;
    std::memcpy(product.ka,&a,sizeof a);
    std::memcpy(site.ka,&h,sizeof h); // leave SiteKA::sync and the per-site tag untouched
    return true;
}
} // namespace

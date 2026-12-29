// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "core/hy41_prefold_abi.hpp"
#include "core/hy41_site4.hpp"
namespace vegajet::hy41 {
// After site4_plan. Caller supplies a dedicated per-rank allocation and keeps
// the existing AQL barrier. Both launches are changed or neither is changed.
inline bool prefold_pair(Launch& out,Launch& site,uint64_t scratch,uint64_t bytes) {
    if(!out.kernel || !out.what || !site.what || out.layer>=kLayers || out.layer!=site.layer ||
       out.bytes!=sizeof(Q8Args) || !out.gx || out.gx>kDim || out.gy!=1 || !scratch || (scratch&15) ||
       bytes<kPrefoldBytes || scratch>UINT64_MAX-kPrefoldBytes)return false;
    auto trial=site;
    if(!site_quartet_plan(trial))return false;
    SiteKA k{}; std::memcpy(&k,site.ka,sizeof k);
    auto& a=k.s; const auto& e=a.ex;
    const bool moe=!strcmp(out.what,"ffn out");
    if(moe ? (!out.layer || out.layer+1u>=kLayers || has_engram(out.layer+1) || strcmp(site.what,"site attn"))
           : (strcmp(out.what,"out") || strcmp(site.what,"site ffn"))) return false;
    const unsigned nb=moe?8:value_cols(out.layer,e.card).count/256, room=moe?8:nb<=12?12:24;
    if(out.block!=room*16 || strcmp(out.kernel,moe?"vj_hy41_q8_row1_nb8":room==12?"vj_hy41_q8_row1_nb12":"vj_hy41_q8_row1_nb24"))return false;
    PrefoldKA p{}; std::memcpy(static_cast<Q8Args*>(&p),out.ka,sizeof(Q8Args));
    const auto& s=p.s[0];
    if(p.nseg!=1 || p.abi!=kQ8Abi || s.shape!=(nb|256u) || s.rows!=kDim || s.wg_end!=out.gx || s.y!=a.partial ||
       s.q!=kDim/out.gx || s.rem!=kDim%out.gx || (s.q+(s.rem!=0)+1)*nb>kQ8PartFloats || a.sent)return false;
    const auto clear=[&](uint64_t b,uint64_t n){return b && b<=UINT64_MAX-n && (b+n<=scratch || scratch+kPrefoldBytes<=b);};
    if(!clear(s.w,kDim*nb*272) || !clear(s.x,nb*1024) || !clear(a.fn,kSite4Bytes) || !clear(a.partial,kDim*4) ||
       !clear(a.streams,kWide*4) || !clear(a.post,16) || !clear(a.scale,8) || !clear(a.base,32) || !clear(a.post_norm,kDim*4) ||
       !clear(a.next_norm,kDim*4) || !clear(a.out,kDim*4) || !clear(k.sync,kSiteSyncBytes) || !clear(e.status,4))return false;
    for(unsigned i=0;i<kCards;++i)if(i!=e.card && (!clear(e.rx[i],kCells*16) || !clear(e.tx[i],kCells*16)))return false;
    p.fn=a.fn; p.streams=a.streams; p.post=a.post; p.workspace=scratch; a.fn=scratch;
    out=ffn_launch(moe?"vj_hy41_prefold8":room==12?"vj_hy41_prefold12":"vj_hy41_prefold24",out.what,out.layer,
                   out.gx+(kPrefoldRows+out.block-1)/out.block,out.block,p);
    site.kernel="vj_hy41_site_prefolded"; std::memcpy(site.ka,&k,sizeof k);
    return true;
}

// Preflight the actual pair before dispatch. Restore the original matrix/site
// descriptors for the caller's existing allocation and exact mailbox checks;
// only the workspace is new. Never dispatch the restored descriptors.
template<class CheckLaunch,class CheckScratch>
inline bool prefold_check(const Launch& out,const Launch& site,unsigned rank,CheckLaunch check,CheckScratch scratch) {
    if(rank>=kCards || !out.kernel || !site.kernel || out.bytes!=sizeof(PrefoldKA) || site.bytes!=sizeof(SiteKA) ||
       strcmp(site.kernel,"vj_hy41_site_prefolded"))return false;
    PrefoldKA pk{}; SiteKA sk{};
    std::memcpy(&pk,out.ka,sizeof pk); std::memcpy(&sk,site.ka,sizeof sk);
    if(sk.s.ex.card!=rank || sk.s.fn!=pk.workspace || pk.streams!=sk.s.streams || pk.post!=sk.s.post)return false;
    const char* original=out.block==128?"vj_hy41_q8_row1_nb8":out.block==192?"vj_hy41_q8_row1_nb12":"vj_hy41_q8_row1_nb24";
    Launch m=ffn_launch(original,out.what,out.layer,pk.s[0].wg_end,out.block,static_cast<const Q8Args&>(pk),out.gy);
    sk.s.fn=pk.fn;
    Launch h=ffn_launch("vj_hy41_site4",site.what,site.layer,site.gx,site.block,sk,site.gy);
    auto cm=m,ch=h;
    return prefold_pair(cm,ch,pk.workspace,kPrefoldBytes) && !strcmp(cm.kernel,out.kernel) && cm.gx==out.gx &&
        !std::memcmp(cm.ka,out.ka,out.bytes) && !std::memcmp(ch.ka,site.ka,site.bytes) &&
        scratch(rank,pk.workspace,kPrefoldBytes) && check(rank,m) && check(rank,h);
}

// Full 42-layer schedule only. Never publish a partial rewrite to the caller.
// A false return invalidates this arm; it must not silently run the control.
template<class Placed,class CheckLaunch,class CheckScratch>
inline bool prefold_list(std::vector<Placed>& list,unsigned rank,uint64_t workspace,uint64_t capacity,
                         CheckLaunch check,CheckScratch scratch) {
    if(rank>=kCards || capacity<kPrefoldBytes)return false;
    auto trial=list;
    bool seen[2][kLayers]{};
    unsigned converted=0;
    for(size_t i=0;i<trial.size();++i){
        auto& site=trial[i].x;
        if(!site.kernel || !std::strncmp(site.kernel,"vj_hy41_prefold",15) ||
           !std::strcmp(site.kernel,"vj_hy41_site_prefolded") || !std::strcmp(site.kernel,"vj_hy41_site_quartet"))return false;
        if(std::strcmp(site.kernel,"vj_hy41_site4"))continue;
        if(!i || !trial[i].barrier || !trial[i-1].barrier)return false;
        auto& out=trial[i-1].x;
        if(!prefold_pair(out,site,workspace,capacity) || !prefold_check(out,site,rank,check,scratch))return false;
        auto& used=seen[!std::strcmp(out.what,"ffn out")][out.layer];
        if(used)return false;
        used=true; ++converted;
    }
    if(converted!=site4_count(kLayers))return false;
    list.swap(trial);
    return true;
}
}

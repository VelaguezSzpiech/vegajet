// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "core/hy41_site4.hpp"
#include "core/hy41_out_site_abi.hpp"
namespace vegajet::hy41 {
// After site4_plan. The caller must replace both adjacent launches atomically,
// preserving their outer barriers. Initialize counters to zero before each arm.
constexpr unsigned kOutSiteCounterBytes=kSiteGroups*sizeof(uint32_t);
// Use on the actual device list before dispatch. The callback checks a complete
// span against this rank's allocations, or the named rank's inbox ONLY for tx.
enum class OutSiteAccess { read, write, rx, tx };
template<class Contains>
inline bool out_site_check(const Launch& launch,unsigned rank,Contains contains) {
    if(rank>=kCards || !launch.kernel || std::strcmp(launch.kernel,"vj_hy41_ffn_out_site") ||
       launch.bytes!=sizeof(OutSiteKA) || launch.gx!=kOutSiteGrid || launch.gy!=1 || launch.block!=kSiteThreads ||
       !launch.layer || launch.layer>=kLayers-1 || has_engram(launch.layer+1)) return false;
    OutSiteKA k{}; std::memcpy(&k,launch.ka,sizeof k);
    const auto& a=k.site.s; const auto& e=a.ex;
    if(e.card!=rank || a.M!=1 || a.mixes!=8 || a.sent || !k.site.tag || !e.tag || e.rx[rank] || e.tx[rank])return false;
    using A=OutSiteAccess;
    auto span=[&](unsigned card,uint64_t p,uint64_t n,A access,unsigned align=4){
        return p && !(p%align) && p<=UINT64_MAX-n && contains(card,p,n,access);
    };
    for(unsigned p=0;p<kCards;++p)if(p!=rank &&
       (!span(p,e.tx[p],kCells*sizeof(Cell),A::tx,16) || !span(rank,e.rx[p],kCells*sizeof(Cell),A::rx,16)))return false;
    return span(rank,k.w,kDim*q8_stride(2048),A::read,16) && span(rank,k.x,2048*4,A::read) &&
        span(rank,k.counters,kOutSiteCounterBytes,A::write) && span(rank,k.site.sync,kSiteSyncBytes,A::write,16) &&
        span(rank,a.fn,kWide*8*4,A::read,16) && span(rank,a.scale,8,A::read) && span(rank,a.base,32,A::read) &&
        span(rank,a.next_norm,kDim*4,A::read) && span(rank,a.post_norm,kDim*4,A::read) &&
        span(rank,a.streams,kWide*4,A::write) && span(rank,a.partial,kDim*4,A::write) &&
        span(rank,a.post,16,A::write) && span(rank,a.out,kDim*4,A::write) && span(rank,e.status,4,A::write);
}
inline bool out_site_pair(const Launch& out,const Launch& site,uint64_t counters,Launch& fused) {
    if (!out.kernel || !site.kernel || !out.what || !site.what ||
        std::strcmp(out.kernel,"vj_hy41_q8_row1_nb8") || std::strcmp(site.kernel,"vj_hy41_site4") ||
        std::strcmp(out.what,"ffn out") || std::strcmp(site.what,"site attn") ||
        out.bytes!=sizeof(Q8Args) || site.bytes!=sizeof(SiteKA) || out.block!=128 || site.block!=kSiteThreads ||
        out.gy!=1 || site.gy!=1 || site.gx!=kSiteGroups || !out.layer || out.layer>=kLayers-1 ||
        site.layer!=out.layer || !out.gx || has_engram(out.layer+1) || !counters || counters%4) return false;
    Q8Args q{};OutSiteKA k{};
    std::memcpy(&q,out.ka,sizeof q); std::memcpy(&k.site,site.ka,sizeof k.site);
    const auto& a=k.site.s; const auto& s=q.s[0]; const auto& e=a.ex;
    if (q.nseg!=1 || q.abi!=kQ8Abi || s.shape!=(8u|256u) || s.rows!=kDim || !s.w || !s.x ||
        s.wg_end!=out.gx || !s.y || s.y!=a.partial || a.M!=1 || a.mixes!=8 || a.sent || !a.fn ||
        !a.streams || !a.post || !a.out || !a.base || !a.scale || !a.next_norm || !a.post_norm ||
        (a.fn&15) || !k.site.sync || !k.site.tag || e.card>=3 || !e.status || !e.tag || e.rx[e.card]) return false;
    for (unsigned p=0;p<3;++p) if (p!=e.card && (!e.tx[p] || !e.rx[p] || ((e.tx[p]|e.rx[p])&15))) return false;
    k.w=s.w; k.x=s.x; k.counters=counters;
    fused=ffn_launch("vj_hy41_ffn_out_site","ffn out+site attn",out.layer,kOutSiteGrid,kSiteThreads,k);
    return true;
}
}

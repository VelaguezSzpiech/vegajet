// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "core/hy41_ffn.hpp"
#include "core/hy41_line.hpp"
#include <array>
#include <vector>
namespace vegajet::hy41 {
// FP32 [8][4][3072] -> [8][3072][4]. Supply two disjoint full matrices.
inline bool pack_site4(float* dst, const float* src) {
    constexpr size_t bytes = 8*kWide*sizeof(float);
    if (!dst || !src || (uintptr_t(dst)>uintptr_t(src) ? uintptr_t(dst)-uintptr_t(src) : uintptr_t(src)-uintptr_t(dst)) < bytes) return false;
    for (unsigned m=0;m<8;++m)
        for (unsigned j=0;j<kDim;++j)
            for (unsigned s=0;s<4;++s)
                std::memcpy(dst+(m*kDim+j)*4+s,src+m*kWide+s*kDim+j,sizeof(float));
    return true;
}
// After any early-send rewrite. Start-only and self-boxed cases stay explicitly
// on their original kernel and never see the packed pointer.
inline bool site4_plan(Launch& x, uint64_t original, uint64_t packed) {
    if (!x.kernel || std::strcmp(x.kernel,"vj_hy41_site") || x.bytes!=sizeof(SiteKA) ||
        x.block!=kSiteThreads || x.gx!=kSiteGroups || x.gy!=1 || !original || !packed || (packed&15)) return false;
    SiteKA k{}; std::memcpy(&k,x.ka,sizeof k);
    const auto& a=k.s; const auto& e=a.ex;
    if (a.fn!=original || a.M!=1 || a.mixes!=8 || !a.partial || e.card>=kCards || !e.status ||
        !e.tag || !k.tag || !k.sync || e.rx[e.card] || e.tx[e.card]) return false;
    for (unsigned p=0;p<kCards;++p) if (p!=e.card && (!e.tx[p] || !e.rx[p] || ((e.tx[p]|e.rx[p])&15))) return false;
    k.s.fn=packed;
    std::memcpy(x.ka,&k,sizeof k);
    x.kernel="vj_hy41_site4";
    return true;
}

// The five builds of site4 with one argument layout (the measuring ones have one word more behind it).
inline bool is_site4(const char* k) { return !std::strcmp(k,"vj_hy41_site4") || !std::strcmp(k,"vj_hy41_site4_log") || !std::strcmp(k,"vj_hy41_site4_send") || !std::strcmp(k,"vj_hy41_site4_send64") || !std::strcmp(k,"vj_hy41_site4_send64_duo") || !std::strcmp(k,"vj_hy41_site4_send64_mix") || !std::strcmp(k,"vj_hy41_site4_send64_mix_poll1") || !std::strcmp(k,"vj_hy41_site4_send_log"); }
// Only after site4_plan: cells leave from groups of their own.
inline bool site_send_plan(Launch& x, bool lines = false) {        // lines: 64-byte lines in row 1 of the boxes instead of cells in row 0
    if (!x.kernel || std::strcmp(x.kernel,"vj_hy41_site4") || x.bytes!=sizeof(SiteKA) || x.gx!=kSiteGroups || x.block!=kSiteThreads) return false;
    SiteKA k{}; std::memcpy(&k,x.ka,sizeof k);
    if (k.s.sent || !k.s.partial) return false;
    x.kernel=lines ? "vj_hy41_site4_send64" : "vj_hy41_site4_send"; x.gx=kSiteSendGroups; x.block=2*kSiteThreads;
    return true;
}
// Only after site_send_plan(x, true), one row: 1 = vj_hy41_site4_send64_duo (all waves of the mixing groups work), 2 = vj_hy41_site4_send64_mix (that, and the columns of
// site_mix_hub go the relay way), 3 = 2 that polls only for lines that are missing. Same arguments, boxes, tags and launch size.
inline bool site_wire_plan(Launch& x, int form) {
    if (!x.kernel || std::strcmp(x.kernel,"vj_hy41_site4_send64") || x.bytes!=sizeof(SiteKA) || (form<1 || form>3)) return false;
    x.kernel=form==3 ? "vj_hy41_site4_send64_mix_poll1" : form==2 ? "vj_hy41_site4_send64_mix" : "vj_hy41_site4_send64_duo";
    return true;
}
// Only after site_send_plan: M rows of a verify step, all buffers [M][...]; k.sync must have M * kSiteSyncBytes.
// form (lines only): 1 = work of a site on all waves of its groups (vj_hy41_site_duo.hip), 2 = that and the sums by halves, half the bytes for card 1.
inline bool site_rows_plan(Launch& x, uint32_t M, bool lines = false, int form = 0) {
    if (!x.kernel || std::strcmp(x.kernel,"vj_hy41_site4_send") || x.bytes!=sizeof(SiteKA) || x.gx!=kSiteSendGroups || !M || M>kSiteRowsMax) return false;
    SiteKA k{}; std::memcpy(&k,x.ka,sizeof k);
    if (k.s.M!=1 || (form && !lines)) return false;
    k.s.M=M; std::memcpy(x.ka,&k,sizeof k);
    x.kernel=form==2 ? "vj_hy41_site4_rows64_relay" : form==1 ? "vj_hy41_site4_rows64_duo" : lines ? "vj_hy41_site4_rows64" : "vj_hy41_site4_rows"; x.gx=M*kSiteSendGroups;
    return true;
}
// A pass of ONE row in an arm for several rows (@oneplain): the site of the plain step, vj_hy41_site4_send64_mix, with its lines where row 0 of vj_hy41_site4_rows64 has them.
// The kernel adds kSiteLineAt to the boxes, the rows form adds kSiteRowsLineAt: so the boxes move by the difference. Only after site_send_plan without lines.
constexpr uint64_t kSiteOneShift = kSiteRowsLineAt - kSiteLineAt;
inline bool site_one_plan(Launch& x) {
    if (!x.kernel || std::strcmp(x.kernel,"vj_hy41_site4_send") || x.bytes!=sizeof(SiteKA) || x.gx!=kSiteSendGroups || x.block!=2*kSiteThreads) return false;
    SiteKA k{}; std::memcpy(&k,x.ka,sizeof k);
    if (k.s.M!=1) return false;
    for (unsigned p=0;p<kCards;++p) { if (k.s.ex.tx[p]) k.s.ex.tx[p]+=kSiteOneShift; if (k.s.ex.rx[p]) k.s.ex.rx[p]+=kSiteOneShift; }
    std::memcpy(x.ka,&k,sizeof k);
    x.kernel="vj_hy41_site4_send64_mix";
    return true;
}
// The rows form of one row with the same boxes, for the address check: it touches the same places.
inline bool site_one_undo(const Launch& x, Launch& rows) {
    if (!x.kernel || std::strcmp(x.kernel,"vj_hy41_site4_send64_mix") || x.bytes!=sizeof(SiteKA) || x.gx!=kSiteSendGroups || x.gy!=1 || x.block!=2*kSiteThreads) return false;
    SiteKA k{}; std::memcpy(&k,x.ka,sizeof k);
    if (k.s.M!=1) return false;
    for (unsigned p=0;p<kCards;++p) for (uint64_t* q : {&k.s.ex.tx[p],&k.s.ex.rx[p]}) if (*q) { if (*q<kSiteOneShift) return false; *q-=kSiteOneShift; }
    rows=x; std::memcpy(rows.ka,&k,sizeof k); rows.kernel="vj_hy41_site4_rows64";
    return true;
}
// Only after site4_plan. The four cooperating teams use exactly the same
// packed allocation, status, scratch and peer ranges as the original group.
inline bool site_quartet_plan(Launch& x) {
    if (!x.kernel || std::strcmp(x.kernel,"vj_hy41_site4") || x.bytes!=sizeof(SiteKA)) return false;
    SiteKA k{}; std::memcpy(&k,x.ka,sizeof k);
    Launch check=x; check.kernel="vj_hy41_site";
    if (!site4_plan(check,k.s.fn,k.s.fn) || !k.s.streams || !k.s.post || !k.s.out ||
        !k.s.post_norm || !k.s.next_norm || !k.s.scale || !k.s.base) return false;
    x.kernel="vj_hy41_site_quartet";
    x.block=4*kSiteThreads;
    return true;
}

// The recorded launch.layer may denote the preceding producer; key by actual
// matrix address instead. Stage once per rank, before any steps are submitted.
constexpr uint64_t kSite4Bytes=8ull*kWide*sizeof(float);
constexpr unsigned site4_count(unsigned layers) {
    unsigned n=layers;
    for (unsigned l=1;l<layers;++l) n+=!has_engram(l);
    return n;
}
struct Site4Map {
    std::array<uint64_t,2*kLayers> original{};
    uint64_t base=0;
    unsigned count=0;
    bool patch(Launch& x) const {
        if (!x.kernel || std::strcmp(x.kernel,"vj_hy41_site") || x.bytes!=sizeof(SiteKA)) return false;
        SiteKA k{}; std::memcpy(&k,x.ka,sizeof k);
        for (unsigned i=0;i<count;++i) if (original[i]==k.s.fn)
            return site4_plan(x,k.s.fn,base+i*kSite4Bytes);
        return false;
    }
};
template<class Download, class Upload>
bool site4_stage(Site4Map& dst,const CardWeights& w,unsigned layers,uint64_t base,
                 uint64_t capacity,Download download,Upload upload) {
    dst={};
    if (!layers || layers>kLayers || !base || (base&15) || capacity<site4_count(layers)*kSite4Bytes ||
        base>UINT64_MAX-capacity) return false;
    Site4Map temp{}; temp.base=base;
    for (unsigned l=0;l<layers;++l) {
        temp.original[temp.count++]=w.layer[l].hc_ffn_fn;
        if (l && !has_engram(l)) temp.original[temp.count++]=w.layer[l].hc_attn_fn;
    }
    for (unsigned i=0;i<temp.count;++i) {
        const uint64_t a=temp.original[i];
        if (!a || (a&3) || a>UINT64_MAX-kSite4Bytes || (a<base+capacity && a+kSite4Bytes>base)) return false;
        for (unsigned j=0;j<i;++j) if (a==temp.original[j]) return false;
    }
    std::vector<float> raw(8*kWide),packed(raw.size());
    for (unsigned i=0;i<temp.count;++i) {
        if (!download(raw.data(),temp.original[i],kSite4Bytes) || !pack_site4(packed.data(),raw.data()) ||
            !upload(base+i*kSite4Bytes,packed.data(),kSite4Bytes)) return false;
    }
    dst=temp; return true;
}
}

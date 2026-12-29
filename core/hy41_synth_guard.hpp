// SPDX-License-Identifier: AGPL-3.0-only
// Host-side, fail-closed dispatch bounds for the one-row TP3 synthetic runner.
#pragma once
#include "core/hy41_far_step.hpp"
#include "core/hy41_arms.hpp"
#include "core/hy41_beside_step.hpp"
#include "core/hy41_lin_step.hpp"
#include "core/hy41_trips_step.hpp"
#include "core/hy41_trips2_step.hpp"
#include "core/hy41_bounds.hpp"
#include "core/hy41_q8s_step.hpp"
#include "core/hy41_split_step.hpp"
#include "core/hy41_split_last.hpp"
#include "core/hy41_engram2_step.hpp"
#include "core/hy41_engram3_rows_step.hpp"
#include "core/hy41_line.hpp"
#include "core/hy41_site_join.hpp"
#include "core/hy41_site_next_step.hpp"
#include <stdexcept>
#include <deque>
#include <string_view>
namespace vegajet::hy41 {
class SynthGuard {
    struct Allocation { uint64_t bytes; bool inbox; };
    std::map<uint64_t,Allocation> local[kCards];
    std::deque<Launch> prefolded[kCards];
    AttnBinding attention[kCards];
    bool active[kCards]{};
    Head6Args screen6[kCards]{};
    struct Experts { uint64_t slots=0; unsigned gf=0,uf=0,df=0; } experts[kCards];
    static void need(bool good) { if (!good) throw std::runtime_error("invalid grid, address or extent"); }
    template<class T> static T get(const void* ptr,unsigned bytes) {
        need(ptr && bytes==sizeof(T)); T a; std::memcpy(&a,ptr,sizeof a); return a;
    }
    uint64_t box(unsigned c,uint64_t p) const {
        need(c<kCards && p);
        auto it=local[c].upper_bound(p); need(it!=local[c].begin()); --it;
        need(it->second.inbox && p-it->first<it->second.bytes); return it->first;
    }
public:
    void add(unsigned c,uint64_t va,uint64_t n,bool inbox=false) {
        need(c<kCards && va && n && n<=UINT64_MAX-va && (!inbox || n>=kInboxBytes+4));
        auto& m=local[c]; auto it=m.lower_bound(va);
        need(it==m.end() || va+n<=it->first);
        if (it!=m.begin()) { auto prev=std::prev(it); need(va-prev->first>=prev->second.bytes); }
        m.emplace(va,Allocation{n,inbox});
    }
    void span(unsigned c,uint64_t p,uint64_t n) const {
        need(c<kCards && p && n && n<=UINT64_MAX-p);
        auto i=local[c].upper_bound(p); need(i!=local[c].begin()); --i;
        need(n<=i->second.bytes && p-i->first<=i->second.bytes-n);
    }
    bool bind_prefold(std::vector<Placed>& list,unsigned c,uint64_t scratch) {
        need(c<kCards && prefolded[c].empty());
        const auto check=[&](unsigned rank,const Launch& x){
            need(rank==c); dispatch(c,x.kernel,x.gx,x.gy,x.block,x.ka,x.bytes); return true;
        };
        const auto buf=[&](unsigned rank,uint64_t addr,uint64_t n){
            if (rank!=c || addr!=scratch || n!=kPrefoldBytes) return false;
            auto it=local[c].find(addr);
            return it!=local[c].end() && !it->second.inbox && it->second.bytes==n;
        };
        if (!prefold_list(list,c,scratch,kPrefoldBytes,check,buf)) return false;
        for (const auto& p:list) if (is_prefold(p.x.kernel)) prefolded[c].push_back(p.x);
        return prefolded[c].size()==2*site4_count(kLayers);
    }
    static bool is_prefold(std::string_view k) {
        return k=="vj_hy41_site_prefolded" || k.starts_with("vj_hy41_prefold");
    }
    bool bind_slice(const std::vector<Placed>& list,unsigned c,unsigned layers,unsigned pos,const StepBuffers& b,
                    const CardWeights& w,uint64_t scratch) {
        need(c<kCards && !active[c]);
        const auto it=local[c].find(scratch);
        need(it!=local[c].end() && !it->second.inbox && it->second.bytes==kSliceBytes);
        active[c]=attention[c].bind_slice(list,c,layers,pos,b,w,scratch,
            [&](unsigned rank,uint64_t va,uint64_t n){need(rank==c); span(rank,va,n);return true;});
        return active[c];
    }
    bool bind_ordered(std::vector<Placed>& list,unsigned c,unsigned layers,unsigned pos,const StepBuffers& b,
                      const CardWeights& w,uint64_t scratch,unsigned variant) {
        need(c<kCards && !active[c] && variant>=1 && variant<=3);
        if (variant>1) {
            auto it=local[c].find(scratch);
            need(it!=local[c].end() && !it->second.inbox && it->second.bytes==kOrderedScratch);
        }
        auto contains=[&](unsigned rank,uint64_t addr,uint64_t bytes){
            if (rank!=c) return false;
            span(rank,addr,bytes); return true;
        };
        const auto before=list;
        if (!attention[c].bind_ordered(list,c,layers,pos,b,w,scratch,contains,variant>1,variant==3)) return false;
        active[c]=true;
        return ordered_final_check(before,list,c,layers,pos,b,w,scratch,kOrderedScratch,contains,variant>1,variant==3);
    }
    // Nothing may run beside a site whose cells leave from groups of their own: the next launch may write partial, the site after it fills the same boxes.
    // The barrier bit of the next packet waits for ALL groups of the site, those that send included. Behind the last launch comes the status copy, always with the bit.
    template<class Launches, class Bars> static void send_closed(const Launches& list, const Bars& barrier) {
        need(list.size()==barrier.size());
        for (size_t i=0;i<list.size();++i) if (!std::strncmp(list[i].kernel,"vj_hy41_site4_send",18) || is_en2_site(list[i].kernel)) 
            need((barrier[i] || (i && barrier[i-1] && en2_beside(list[i-1].kernel) && !is_en2_site(list[i].kernel))) && (i+1==list.size() || barrier[i+1]));    // engram2: product and mix write neither partial nor a box of the sites, and have waited themselves; site_engram needs the mix
    }
    void finish_list(unsigned c) {
        need(c<kCards && prefolded[c].empty() && !screen6[c].q);
        if (active[c]) { need(attention[c].finish(c)); active[c]=false; }
    }
    void dispatch(unsigned c,const char* name,unsigned gx,unsigned gy,unsigned block,const void* ptr,unsigned bytes) {
        need(c<kCards && name && ptr && gx && gy && block && gx<=UINT32_MAX/block && bytes<=sizeof(Launch::ka));
        if (const char* base=trips2_base(name)) { dispatch(c,base,gx,gy,block,ptr,bytes); return; }
        if (const char* base=trips_base(name)) { dispatch(c,base,gx,gy,trips_block(name,block),ptr,bytes); return; }   // same arguments, same reads and writes
        using S=std::string_view; S k(name);
        if (far::is_far_kernel(name)) {
            Launch x{}; x.kernel=name; x.gx=gx; x.gy=gy; x.block=block; x.bytes=bytes; std::memcpy(x.ka,ptr,bytes);
            need(far::spans(x,[&](uint64_t va,uint64_t n){span(c,va,n);return true;},[&](unsigned p,uint64_t va,uint64_t n){need(p!=c);span(p,va,n);return true;})); return;
        }
        if (AttnBinding::handles(k)) {
            need(active[c] && attention[c].dispatch(c,name,gx,gy,block,ptr,bytes)); return;
        }
        if (is_site_join(name)) {                              // stands for a product and the site behind it: both must pass as they are
            Launch x{},product{},site{}; uint64_t counters=0;
            x.kernel=name; x.gx=gx; x.gy=gy; x.block=block; x.bytes=bytes; std::memcpy(x.ka,ptr,bytes);
            need(site_split(x,product,site,counters));
            const auto own=local[c].find(counters); need(own!=local[c].end() && !own->second.inbox && own->second.bytes==kOutSiteCounterBytes);
            dispatch(c,product.kernel,product.gx,product.gy,product.block,product.ka,product.bytes);
            dispatch(c,site.kernel,site.gx,site.gy,site.block,site.ka,site.bytes); return;
        }
        if (is_site_next(name)) {                              // stands for a site and the product behind it, with one more line behind the sums
            Launch x{},site{},in4{}; uint64_t ready=0;
            x.kernel=name; x.gx=gx; x.gy=gy; x.block=block; x.bytes=bytes; std::memcpy(x.ka,ptr,bytes);
            need(site_next_split(x,site,in4,ready));
            const auto own=local[c].find(ready-kReadyAt); need(own!=local[c].end() && !own->second.inbox && own->second.bytes>=kSiteSyncAlloc);
            dispatch(c,site.kernel,site.gx,site.gy,site.block,site.ka,site.bytes);
            dispatch(c,in4.kernel,in4.gx,in4.gy,in4.block,in4.ka,in4.bytes); return;
        }
        // Only accept the exact pairs validated by prefold_check, in list order.
        if (is_prefold(k)) {
            need(!prefolded[c].empty()); const auto& expected=prefolded[c].front();
            need(k==expected.kernel && gx==expected.gx && gy==expected.gy && block==expected.block &&
                 bytes==expected.bytes && !std::memcmp(ptr,expected.ka,bytes));
            prefolded[c].pop_front(); return;
        }
        const auto mem=[&](uint64_t va,uint64_t n){span(c,va,n);};
        const auto grid=[&](uint64_t n){need(n && n<=UINT32_MAX && gy==1 && block==256 && gx==(n+255)/256);};
        if (k=="vj_hy41_synth_fill" || k=="vj_hy41_synth_join") {
            uint64_t va,n;
            if (k=="vj_hy41_synth_fill") {auto a=get<SynthKA>(ptr,bytes); va=a.dst; n=a.words;}
            else {auto a=get<SynthJoinKA>(ptr,bytes); va=a.dst; n=a.words; need(n==synth_join_words(a.order,a.a,a.b));}
            grid(n); mem(va,n*4); return;
        }
        if (k=="vj_hy41_copy") {
            auto a=get<CopyKA>(ptr,bytes); grid(a.words); mem(a.dst,4*a.words);
            if (a.src) mem(a.src,4*a.words); // src=0 is the explicit zero-fill operation
            return;
        }
        if (k=="vj_kfd_stamp_realtime") {
            need(bytes==12 && gx==1 && gy==1 && block==64);
            uint64_t va; uint32_t i; std::memcpy(&va,ptr,8); std::memcpy(&i,(const char*)ptr+8,4);
            mem(va,(uint64_t(i)+1)*8); return;
        }
        if (k=="vj_hy41_head_screen6" || k=="vj_hy41_head_pick6") {
            auto a=get<Head6Args>(ptr,bytes); auto r=vocab_range(c);
            const bool pick=k=="vj_hy41_head_pick6";
            const auto tiles=head_tiles(r.count);
            need(a.rows==r.count && a.first==r.begin && a.k==1 && a.abi==kHead6Abi && gx==(pick?kHead6PickGroups:tiles) && a.groups==gx && gy==1 && block==(pick?256:512));
            const uint64_t qb=uint64_t(tiles)*kHead6Tile, wb=uint64_t(r.count)*kDim*2;
            const uint64_t tb=head6_thr_bytes(r.count);
            mem(a.q,head6_side_bytes(a.rows)); mem(a.thr,tb); mem(a.w,wb); mem(a.x,kDim*4); mem(a.hi,r.count*4);
            need(a.thr==a.q+qb && head6_prove(a,qb,wb,r.count*4,tb,kDim*4));
            if (!pick) {need(!screen6[c].q); screen6[c]=a;}
            else {a.groups=tiles; need(!std::memcmp(&a,&screen6[c],sizeof a)); screen6[c]={};}
            return;
        }
        if (k=="vj_hy41_head_screen8" || k=="vj_hy41_head_pick") {
            auto a=get<HeadArgs>(ptr,bytes); auto r=vocab_range(c);
            need(a.rows==r.count && a.first==r.begin && a.k==1 && a.abi==kHeadAbi && gx==head_tiles(r.count) && a.groups==gx && gy==1 && block==(k=="vj_hy41_head_pick"?64:512));
            mem(a.q,uint64_t(gx)*kHeadTile); mem(a.thr,gx*4); mem(a.w,uint64_t(r.count)*kDim*2); mem(a.x,kDim*4); mem(a.hi,r.count*4); return;
        }
        if (k=="vj_hy41_stack_push2") {
            auto a=get<SynthStackPush2KA>(ptr,bytes); const auto& g=a.g; const auto& e=g.ex;
            need(g.layer<kLayers && g.kind==kSynthStack && !g.mine && !a.replicated);
            const bool sparse=is_sparse(g.layer);
            need(a.stack_rows==stack_range(g.layer,c).count && a.gate_rows==value_cols(g.layer,c).count);
            need(a.cgroups==(sparse?kStackPush2SparseCg:kStackPush2WindowCg) && gx==a.cgroups+1 && gy==1 && block==192);
            mem(a.stack,uint64_t(a.stack_rows)*q8_stride(kDim)); mem(a.gate,uint64_t(a.gate_rows)*q8_stride(kDim));
            mem(a.x,kDim*4); mem(a.out,a.gate_rows*4); mem(g.y[0],kQRank*4); mem(g.y[1],kKvRow*4);
            if (sparse) mem(g.y[2],kIdxDim*4); else need(!g.y[2]);
            need(e.card==c && e.tag && e.tag<=65535 && !e.tx[c] && !e.rx[c]);
            const uint64_t own=box(c,e.status), offset=kGatherAt+(e.tag&1u)*(kGatherBox/2);
            need(e.status==own+kInboxBytes); mem(e.status,4);
            const auto payload=[](unsigned rows){return uint64_t((rows+2)/3)*sizeof(Cell);};
            for(unsigned p=0;p<kCards;++p) if (p!=c) {
                const uint64_t peer=box(p,e.tx[p]);
                need(e.tx[p]==peer+offset+c*kGatherBox && e.rx[p]==own+offset+p*kGatherBox);
                const auto rx=payload(stack_range(g.layer,p).count),tx=payload(a.stack_rows);
                need(rx<=kGatherCells*sizeof(Cell) && tx<=kGatherCells*sizeof(Cell));
                span(p,e.tx[p],tx); mem(e.rx[p],rx);
            }
            return;
        }
        const auto choice=[&](unsigned c,const auto& a) {      // addresses of the choice of 16 experts
                mem(a.bias,kExperts*4); mem(a.ids,kTopK*4); mem(a.w,kTopK*4); mem(a.slots,kTopK*sizeof(ExpertSlot));
                Experts e{};
                for (unsigned l=1;l<kLayers;++l) {
                    unsigned gf=gate_fmt(l),uf=up_fmt(l),df=down_fmt(l);
                    if (a.gate_stride==gu_stride(gf,uf) && a.up_stride==(packed_expert(gf)?0:expert_gate_stride(uf)) && a.down_stride==expert_down_stride(df)) e={a.slots,gf,uf,df};
                }
                need(e.slots!=0); experts[c]=e;
                mem(a.gate,uint64_t(kExperts)*a.gate_stride); mem(a.down,uint64_t(kExperts)*a.down_stride);
                if (a.up_stride) mem(a.up,uint64_t(kExperts)*a.up_stride); else need(!a.up);
        };
        if (k=="vj_hy41_split_first" || k=="vj_hy41_split_first2") {
            const bool two=k=="vj_hy41_split_first2";       // the shared gate/up product is the third segment and sends nothing
            auto a=get<SplitFirstKA>(ptr,bytes);
            const Range r=split_router(c),u=split_u(c); const unsigned nb=kDim/256;
            need(gy==1 && block==192 && a.abi==kQ8Abi && a.nseg==(two?3u:2u) && a.tag && a.tag<=65535 && bool(a.s[2].w)==two && !a.s[3].w);
            need(a.s[0].rows==r.count && a.s[1].rows==u.count && a.s[0].q==kSplitBlockRows && a.s[1].q==kSplitBlockRows && !a.s[0].rem && !a.s[1].rem);
            need(a.s[0].wg_end==r.count/kSplitBlockRows && a.s[1].wg_end==a.s[0].wg_end+u.count/kSplitBlockRows && gx==a.s[two?2:1].wg_end);
            if (two) {const auto& s=a.s[2]; need(s.wg_end>a.s[1].wg_end && s.rows==kInterShare && s.shape==(nb|1u<<8|kQ8SwiGlu<<16|kFmtQ8<<24)); mem(s.w,2ull*kInterShare*dense_unit_bytes(nb,kFmtQ8)); mem(s.x,kDim*4); mem(s.y,kInterShare*4ull);}
            need(a.s[0].shape==(nb|1u<<8|kQ8Store<<16|kFmtBf16<<24) && a.s[1].shape==(nb|1u<<8|kQ8Store<<16|kFmtQ8<<24));
            for (unsigned i:{0u,1u}) {const auto& s=a.s[i]; mem(s.w,uint64_t(s.rows)*dense_unit_bytes(nb,s.shape>>24)); mem(s.x,kDim*4); mem(s.y,s.rows*4ull);}
            const unsigned p[2]={c==0u?1u:0u,c==2u?1u:2u};
            const uint64_t at0=a.tx[0]-box(p[0],a.tx[0]), at1=a.tx[1]-box(p[1],a.tx[1]);
            need(at0==at1 && (at0==split_r_box(0,c) || at0==split_r_box(1,c)));
            for (unsigned i:{0u,1u}) span(p[i],a.tx[i],split_r_cells(c)*sizeof(Cell));
            return;
        }
        if (k=="vj_hy41_split_pick" || k=="vj_hy41_split_pick2" || k=="vj_hy41_split_pick3") {
            auto a=get<SplitPickKA>(ptr,bytes);
            need((gx==1 || gx==240) && gy==1 && block==kSplitPickThreads && a.card==c && a.tag && a.tag<=65535);
            const uint64_t own=box(c,a.status); need(a.status==own+kInboxBytes); mem(a.status,4);
            const unsigned p[2]={c==0u?1u:0u,c==2u?1u:2u};
            need(a.rx[0]==own+split_r_box(0,p[0]) || a.rx[0]==own+split_r_box(1,p[0]));
            need(a.rx[1]-a.rx[0]==split_r_box(0,p[1])-split_r_box(0,p[0]));
            for (unsigned i:{0u,1u}) mem(a.rx[i],split_r_cells(p[i])*sizeof(Cell));
            mem(a.logits,kExperts*4); mem(a.u,kLatent*4); choice(c,a); return;
        }
        if (k=="vj_hy41_split_last") {                         // both of them in one launch: the last group collects and chooses
            auto a=get<SplitLastKA>(ptr,bytes);
            const Range r=split_router(c),u=split_u(c); const unsigned nb=kDim/256;
            need(gy==1 && block==kSplitLastThreads && a.abi==kQ8Abi && a.card==c && a.tag && a.tag<=65535 && a.rows[0]==r.count && a.rows[1]==u.count);
            for (unsigned i:{0u,1u}) need((a.q[i]==4 || a.q[i]==8) && a.wg_end[i]==(i?a.wg_end[0]:0u)+a.rows[i]/a.q[i]);
            need(a.wg_end[2]>a.wg_end[1] && gx==a.wg_end[2]+1u); const unsigned n=a.wg_end[2]-a.wg_end[1];
            need(n<=kInterShare && a.q[2]==kInterShare/n && a.rem==kInterShare%n && a.q[2]+(a.rem?1u:0u)<=kSplitLastRows);
            const uint64_t bytes_of[3]={uint64_t(r.count)*dense_unit_bytes(nb,kFmtBf16),uint64_t(u.count)*dense_unit_bytes(nb,kFmtQ8),2ull*kInterShare*dense_unit_bytes(nb,kFmtQ8)};
            mem(a.x,kDim*4); mem(a.y[2],kInterShare*4ull); for (unsigned i:{0u,1u,2u}) mem(a.w[i],bytes_of[i]);
            need(a.y[0]>=r.begin*4ull && a.y[1]>=u.begin*4ull);
            mem(a.y[0]-r.begin*4ull,kExperts*4); mem(a.y[1]-u.begin*4ull,kLatent*4);      // the choice writes the peers' rows around this card's
            const uint64_t own=box(c,a.status); need(a.status==own+kInboxBytes); mem(a.status,4);
            const unsigned even=a.box==own+split_r_box(0,0)?0u:1u; need(a.box==own+split_r_box(even,0)); mem(a.box,kCards*kSplitRBox);
            const unsigned p[2]={c==0u?1u:0u,c==2u?1u:2u};
            for (unsigned i:{0u,1u}) {need(a.tx[i]==box(p[i],a.tx[i])+split_r_box(even,c)); span(p[i],a.tx[i],split_r_cells(c)*sizeof(Cell));}
            struct {uint64_t bias,ids,w,slots,gate,up,down; uint32_t gate_stride,up_stride,down_stride;} e{a.bias,a.ids,a.wt,a.slots,a.gate,a.up,a.down,a.gate_stride,a.up_stride,a.down_stride};
            choice(c,e); return;
        }
        if (k=="vj_hy41_split_first2_log") {auto g=get<SplitFirstLogKA>(ptr,bytes); need(!(g.log%8)); mem(g.log,kSplitRLogWords*8); dispatch(c,"vj_hy41_split_first2",gx,gy,block,&g.a,sizeof g.a); return;}
        if (k=="vj_hy41_split_pick2_log") {auto g=get<SplitPickLogKA>(ptr,bytes); need(!(g.log%8)); mem(g.log,kSplitRLogWords*8); dispatch(c,"vj_hy41_split_pick2",gx,gy,block,&g.a,sizeof g.a); return;}
        if (k=="vj_hy41_split_pick3_log") {auto g=get<SplitPickLogKA>(ptr,bytes); need(!(g.log%8)); mem(g.log,kSplitRLogWords*8); dispatch(c,"vj_hy41_split_pick3",gx,gy,block,&g.a,sizeof g.a); return;}
        if (k=="vj_hy41_ffn_early_log") {auto g=get<FfnInLogKA>(ptr,bytes); need(!(g.log%8) && gx<=kSplitRLogSent); mem(g.log,kSplitRLogWords*8); dispatch(c,"vj_hy41_ffn_early",gx,gy,block,&g.a,sizeof g.a); return;}
        if (k=="vj_hy41_split_first_log") {auto g=get<SplitFirstLogKA>(ptr,bytes); need(!(g.log%8)); mem(g.log,kSplitRLogWords*8); dispatch(c,"vj_hy41_split_first",gx,gy,block,&g.a,sizeof g.a); return;}
        if (k=="vj_hy41_split_pick_log") {auto g=get<SplitPickLogKA>(ptr,bytes); need(!(g.log%8)); mem(g.log,kSplitRLogWords*8); dispatch(c,"vj_hy41_split_pick",gx,gy,block,&g.a,sizeof g.a); return;}
        if (k=="vj_hy41_split_in_log") {auto g=get<SplitInLogKA>(ptr,bytes); need(!(g.log%8)); mem(g.log,kSplitLogWords*8); dispatch(c,"vj_hy41_split_in",gx,gy,block,&g.a,sizeof g.a); return;}
        if (k=="vj_hy41_split_norm_log") {auto g=get<SplitNormLogKA>(ptr,bytes); need(!(g.log%8)); mem(g.log,kSplitLogWords*8); dispatch(c,"vj_hy41_split_norm",gx,gy,block,&g.a,sizeof g.a); return;}
        if (k=="vj_hy41_split_in") {
            auto a=get<SplitInKA>(ptr,bytes);
            unsigned l=kLayers;                                  // the shares name the kind of layer, the box its parity
            for (unsigned i:{0u,2u}) if (split_range(i,c).begin==a.first && split_range(i,c).count==a.tiles && value_cols(i,c).count>=64*a.gate_tiles) l=i;
            need(l<kLayers && gx==a.tiles+a.gate_tiles && gy==1 && block==256 && a.tag && a.tag<=65535);
            const bool sparse=is_sparse(l);
            const uint64_t tile=uint64_t(kSplitTileRows)*q8_stride(kDim);
            need(tile==48ull*kQ8sRec); mem(a.x,kDim*4);
            mem(a.w[0],kSplitQa*tile); mem(a.y[0],kQRank*4); mem(a.w[1],kSplitKv*tile); mem(a.y[1],kKvRow*4);
            if (sparse) {mem(a.w[2],kSplitIk*tile); mem(a.y[2],kIdxDim*4);} else need(!a.w[2] && !a.y[2]);
            if (a.gate_tiles) {mem(a.w[3],a.gate_tiles*tile); mem(a.y[3],a.gate_tiles*kSplitTileRows*4);} else need(!a.w[3] && !a.y[3]);
            const unsigned p[2]={c==0u?1u:0u,c==2u?1u:2u};
            const uint64_t at0=a.tx[0]-box(p[0],a.tx[0]), at1=a.tx[1]-box(p[1],a.tx[1]);
            need(at0==at1 && (at0==split_box(0,c) || at0==split_box(1,c)));
            const uint64_t n=uint64_t(a.tiles)*kSplitTileCells*sizeof(Cell); need(n<=kSplitBox);
            span(p[0],a.tx[0],n); span(p[1],a.tx[1],n); return;
        }
        if (k=="vj_hy41_split_norm") {
            auto a=get<SplitNormKA>(ptr,bytes);
            need(gx==1 && gy==1 && block==kSplitNormThreads && a.card==c && a.tag && a.tag<=65535 && a.q.sparse<=1 && bool(a.ik)==bool(a.q.sparse));
            const unsigned l=a.q.sparse?0u:2u;
            for (unsigned p=0;p<kCards;++p) need(a.begin[p]==split_range(l,p).begin && a.count[p]==split_range(l,p).count);
            const uint64_t own=box(c,a.status); need(a.status==own+kInboxBytes); mem(a.status,4);
            const unsigned p[2]={c==0u?1u:0u,c==2u?1u:2u};
            need(a.rx[0]>=own && (a.rx[0]==own+split_box(0,p[0]) || a.rx[0]==own+split_box(1,p[0])));
            need(a.rx[1]-a.rx[0]==split_box(0,p[1])-split_box(0,p[0]));
            for (unsigned i=0;i<2;++i) mem(a.rx[i],uint64_t(a.count[p[i]])*kSplitTileCells*sizeof(Cell));
            if (a.ik) mem(a.ik,kIdxDim*4);
            dispatch(c,"vj_hy41_query_norm",1,1,1024,&a.q,sizeof a.q); return;
        }
        if (k=="vj_hy41_q8_v16") {
            auto a=get<ValuesKA>(ptr,bytes);
            need(a.nh && a.nh<=kMaxHeads && gx==a.nh*16 && gy==1 && block==256);
            dispatch(c,"vj_hy41_values",a.nh*64,1,256,ptr,bytes); return;
        }
        if (k=="vj_hy41_q8_k_exact_32" || k=="vj_hy41_q8_k8") {
            auto a=get<AbsorbKA>(ptr,bytes);
            need(a.nh && a.nh<=kMaxHeads && gx==a.nh*16 && gy==1 && block==256);
            dispatch(c,"vj_hy41_absorb",a.nh,1,1024,ptr,bytes); return;
        }
        if (k=="vj_hy41_q8_attn_in_16" || k=="vj_hy41_q8_short_q4") {
            const bool short_q=k=="vj_hy41_q8_short_q4";
            const auto q=get<Q8Args>(ptr,bytes);
            need(q.abi==kQ8Abi && (short_q ? q.nseg==1 : (q.nseg==3 || q.nseg==4)) && gy==1 && block==(short_q?256:192));
            unsigned start=0;
            for (unsigned i=0;i<q.nseg;++i) {
                const auto& s=q.s[i];
                need(s.rows && s.rows%16==0 && s.shape==((short_q?4u:12u)|256u) && s.q==16 && !s.rem);
                need(s.x==q.s[0].x && s.wg_end>start && s.wg_end-start==s.rows/16 && s.wg_end<=gx);
                start=s.wg_end;
            }
            need(start==gx);
            dispatch(c,short_q?"vj_hy41_q8_row1_nb8":"vj_hy41_q8_row1_nb12",gx,1,short_q?128:192,ptr,bytes); return;
        }
        const bool input=k=="vj_hy41_ffn_in" || k=="vj_hy41_ffn_early" || k=="vj_hy41_ffn_early_deal";
        if (input || k=="vj_hy41_q8_row1_nb8" || k=="vj_hy41_q8_row1_nb12" || k=="vj_hy41_q8_row1_nb24") {
            Q8Args q{};
            if (input) {
                auto a=get<FfnInKA>(ptr,bytes); q=static_cast<Q8Args>(a);
                need((a.nseg==3 && a.router_groups && a.router_groups==gx-a.s[1].wg_end && a.s[2].rows==kExperts) || (a.nseg==1 && !a.router_groups));   // one segment: the shared product beside the choice
                mem(a.done,4); if (a.nseg==3) choice(c,a);
            } else q=get<Q8Args>(ptr,bytes);
            need(q.abi==kQ8Abi && q.nseg && q.nseg<=kQ8MaxSeg && gy==1 && block==(k.ends_with("nb24")?384:k.ends_with("nb8")?128:192));
            unsigned start=0;
            for(unsigned i=0;i<q.nseg;++i){
                auto s=q.s[i]; unsigned nb=s.shape&255, sub=(s.shape>>8)&255, mode=(s.shape>>16)&255, fmt=s.shape>>24;
                need(nb && nb*16<=block && sub==1 && (mode==kQ8Store || mode==kQ8SwiGlu) && fmt<=kFmtF32);
                need(s.wg_end>start && s.wg_end<=gx && s.rows && s.q==s.rows/(s.wg_end-start) && s.rem==s.rows%(s.wg_end-start));
                const unsigned mul=mode==kQ8SwiGlu?2:1;
                need(((uint64_t(s.q)+(s.rem!=0))*mul+1)*nb<=kQ8PartFloats);
                mem(s.w,uint64_t(s.rows)*mul*dense_unit_bytes(nb,fmt)); mem(s.x,nb*256*4); mem(s.y,uint64_t(s.rows)*4); start=s.wg_end;
            }
            need(start==gx); return;
        }
        if (k=="vj_hy41_beside") {
            const auto a=get<BesideKA>(ptr,bytes); BesideKA again=a;      // the plan of its own position, nothing else
            need(!a.sel && a.pos<(a.sparse?kTopPositions:kMaxContext) && gy==1 && block==256 && a.nh && a.nh<=kMaxHeads && beside_move(again,a.pos)==gx && !std::memcmp(&again,&a,sizeof a));
            need(beside_spans(a,gx,uint64_t(a.sparse?(a.pos/kPool+1)*kPool:kWindowRing)*kCacheRowBytes,[&](uint64_t va,uint64_t n,const char*){span(c,va,n);return true;})); return;
        }
        if (k.starts_with("vj_hy41_lin_") || k.starts_with("vj_hy41_core2_")) {
            const auto held=[&](uint64_t va,uint64_t n,const char*){span(c,va,n);return true;};
            Launch x{}; x.kernel=name; x.gx=gx; x.gy=gy; x.block=block; x.bytes=bytes; need(bytes<=sizeof x.ka); std::memcpy(x.ka,ptr,bytes);
            uint64_t rows=0;
            if (is_lin_core(name)) {
                const auto a=get<BesideKA>(ptr,bytes); BesideKA again=a;
                need(!a.sel && a.pos<(a.sparse?kTopPositions:kMaxContext) && block==256 && a.nh && a.nh<=kMaxHeads && beside_move(again,a.pos)==gx && !std::memcmp(&again,&a,sizeof a));
                rows=a.sparse?(a.pos/kPool+1)*kPool:kWindowRing;
            } else if (k=="vj_hy41_lin_qk") { const auto a=get<LinQkKA>(ptr,bytes); need(block==512 && a.pos<(a.sparse?kTopPositions:kMaxContext)); rows=a.sparse?(a.pos/kPool+1)*kPool:kWindowRing; }
            else need((k=="vj_hy41_lin_in4" && block==256) || (k=="vj_hy41_lin_in4_w8" && block==512));
            need(lin_spans(x,rows*kCacheRowBytes,held)); return;
        }
        if (k=="vj_hy41_beside_transpose") {
            const auto a=get<TransposeKA>(ptr,bytes); need(gx==1 && gy==1 && block==256);
            mem(a.value,kBesideTrBytes/2); mem(a.gate,kBesideTrBytes/2); mem(a.dst,kBesideTrBytes); return;
        }
        if (k=="vj_hy41_q8_to_q8s") {
            auto a=get<Q8RepackKA>(ptr,bytes);
            need(a.rows && a.cols && a.rows%64==0 && a.cols%64==0 && gx==(a.rows/64)*(a.cols/64) && gy==1 && block==256);
            const uint64_t n=uint64_t(a.rows)*q8_stride(a.cols);
            mem(a.src,n); mem(a.dst,n); need(a.src+n<=a.dst || a.dst+n<=a.src); return;
        }
        if (k.starts_with("vj_hy41_q8s_")) {
            // Grids of the forms that q8s_step_patch emits; anything else is refused.
            if (k.starts_with("vj_hy41_q8s_one_")) {
                auto a=get<Q8sOneKA>(ptr,bytes);
                const unsigned waves=k=="vj_hy41_q8s_one_l4"?4:k=="vj_hy41_q8s_one_l16"?16:(k=="vj_hy41_q8s_one_l8"||k=="vj_hy41_q8s_one_f8x2")?8:0;
                need(waves && gy==1 && block==waves*64 && a.rows && a.rows%64==0 && gx==a.rows/64 && !a.tmp && a.mode==kQ8sStore);
                need(k!="vj_hy41_q8s_one_f8x2" || a.cols==1024);
            } else need(gy==1 && ((k=="vj_hy41_q8s_in4" && block==256) || (k=="vj_hy41_q8s_in_sub8" && block==512) || k=="vj_hy41_q8s_kb_loop" || k=="vj_hy41_q8s_val"));
            Placed one{}; one.x.kernel=name; one.x.gx=gx; one.x.gy=gy; one.x.block=block; one.x.bytes=bytes; std::memcpy(one.x.ka,ptr,bytes);
            need(q8s_step_verify_spans(std::vector<Placed>{one},[&](uint64_t va,uint64_t n,const char*){span(c,va,n);return true;})); return;
        }
        const auto e=experts[c];
        if (k=="vj_hy41_down_unit_iq3xxs") {
            auto a=get<DownArgs>(ptr,bytes);
            need(e.slots && e.df==kIQ3_XXS && gy==1 && block==512 && a.abi==kExpAbi && a.q==kDownUnits/gx && a.rem==kDownUnits%gx && a.q+(a.rem!=0)<=kDownPart && a.stride==expert_down_stride(kIQ3_XXS));
            mem(a.w,uint64_t(kExperts)*a.stride); mem(a.ids,kTopK*4); mem(a.wt,kTopK*4); mem(a.a,kTopK*kInterShare*4); mem(a.out,kLatent*4); return;
        }
        if (k=="vj_hy41_gu_unit_iq3xxs" || k=="vj_hy41_gu_unit_iq2s" || k=="vj_hy41_gu_unit_iq2xxs") {
            auto a=get<GuArgs>(ptr,bytes);
            const unsigned fmt=k=="vj_hy41_gu_unit_iq2s" ? kIQ2_S : k=="vj_hy41_gu_unit_iq3xxs" ? kIQ3_XXS : kIQ2_XXS;
            need(e.slots && e.gf==fmt && e.uf==fmt && a.abi==kExpAbi && a.gps==(fmt==kIQ2_S?18u:fmt==kIQ3_XXS?45u:30u));
            need(gy==1 && gx==a.gps*kTopK && block==192 && a.q==kGuUnits/a.gps && a.rem==kGuUnits%a.gps && a.q+(a.rem!=0)<=kGuPart);
            need(a.stride==2*expert_gate_stride(fmt));
            mem(a.w,uint64_t(kExperts)*a.stride); mem(a.ids,kTopK*4); mem(a.u,kLatent*4); mem(a.a,kTopK*kInterShare*4);
            return;
        }
        if (k.starts_with("vj_hy41_join_")) {
            const auto a=get<JoinKA>(ptr,bytes); const char* want=join_kernel(e.gf,e.uf,e.df);
            need(e.slots && want && k==want && gx==kJoinGroups && gy==1 && block==kJoinThreads && a.abi==kJoinAbi && a.clamp==kExpertClamp && a.gate_stride==gu_lut_expert_stride(e.gf,e.uf) &&
                 a.gate_stride==expert_gate_stride(e.gf)+expert_gate_stride(e.uf) && a.down_stride==expert_down_stride(e.df) && a.down_stride==down_x64_stride(e.df) && !(a.ready%8));
            const auto away=[&](uint64_t p,uint64_t n,uint64_t q,uint64_t m){need(p+n<=q || q+m<=p);};
            const uint64_t made[8][2]={{a.gate_part,kGuS64PartBytes},{a.gate_sync,kGuS64SyncBytes},{a.a,kTopK*kInterShare*4ull},{a.down_part,kDownX64PartBytes},{a.down_sync,kDownX64SyncBytes},{a.out,kLatent*4ull},{a.ready,kJoinReadyBytes},{a.status,4}},
                           read[5][2]={{a.gate,uint64_t(kExperts)*a.gate_stride},{a.down,uint64_t(kExperts)*a.down_stride},{a.ids,kTopK*4},{a.u,kLatent*4},{a.wt,kTopK*4}};
            for (const auto& m:made) mem(m[0],m[1]); for (const auto& r:read) mem(r[0],r[1]);
            for (unsigned i=0;i<8;++i) {for (const auto& r:read) away(made[i][0],made[i][1],r[0],r[1]); for (unsigned j=i+1;j<8;++j) away(made[i][0],made[i][1],made[j][0],made[j][1]);}
            return;
        }
        if (k.starts_with("vj_hy41_down_x64_")) {
            const auto a=get<DownX64Args>(ptr,bytes); const char* want=down_x64_kernel(e.df);
            need(e.slots && want && k==want && gy==1 && a.stride==expert_down_stride(e.df) && down_x64_spans(a,e.df,kExperts,gx,block,[&](uint64_t va,uint64_t n,const char*){span(c,va,n);return true;}));
            const auto away=[&](uint64_t p,uint64_t n,uint64_t q,uint64_t m){need(p+n<=q || q+m<=p);};
            const uint64_t made[3][2]={{a.part,kDownX64PartBytes},{a.sync,kDownX64SyncBytes},{a.out,kLatent*4ull}}, read[4][2]={{a.w,uint64_t(kExperts)*a.stride},{a.ids,kTopK*4},{a.wt,kTopK*4},{a.a,kTopK*kInterShare*4ull}};
            for (unsigned i=0;i<3;++i) {for (const auto& r:read) away(made[i][0],made[i][1],r[0],r[1]); for (unsigned j=i+1;j<3;++j) away(made[i][0],made[i][1],made[j][0],made[j][1]);}
            return;
        }
        if (k.starts_with("vj_hy41_gu_x64_")) {
            const auto a=get<GuX64Args>(ptr,bytes); const char* want=gu_x64_kernel(e.gf,e.uf);
            need(e.slots && want && k==want && gx==kGuX64Waves/2 && gy==1 && block==128 && a.abi==kGuX64Abi && a.clamp==kExpertClamp && a.stride==gu_x64_stride(e.gf) && a.stride==2*expert_gate_stride(e.gf));
            const auto away=[&](uint64_t p,uint64_t n,uint64_t q,uint64_t m){need(p+n<=q || q+m<=p);};
            const uint64_t made[3][2]={{a.part,kGuX64PartBytes},{a.sync,kGuX64SyncBytes},{a.a,kTopK*kInterShare*4ull}}, read[3][2]={{a.w,uint64_t(kExperts)*a.stride},{a.ids,kTopK*4},{a.u,kLatent*4}};
            for (const auto& m:made) mem(m[0],m[1]); for (const auto& r:read) mem(r[0],r[1]);
            for (unsigned i=0;i<3;++i) {for (const auto& r:read) away(made[i][0],made[i][1],r[0],r[1]); for (unsigned j=i+1;j<3;++j) away(made[i][0],made[i][1],made[j][0],made[j][1]);}
            return;
        }
        if (k.starts_with("vj_hy41_gu_s64_sl_")) {
            const auto a=get<GuLutSlArgs>(ptr,bytes); const char* want=gu_s64_sl_kernel(e.gf,e.uf);
            need(e.slots && want && k==want && gx==kGuS64Grid && gy==1 && block==kGuS64Threads && a.abi==kGuLutSlAbi && a.experts_per_wg==kGuS64Chunks && a.epoch && a.clamp==kExpertClamp && !(a.qa%64u));
            need(a.stride==gu_lut_expert_stride(e.gf,e.uf) && a.stride==expert_gate_stride(e.gf)+expert_gate_stride(e.uf));
            mem(a.w,uint64_t(kExperts)*a.stride); mem(a.ids,kTopK*4); mem(a.u,kLatent*4); mem(a.wt,kTopK*4); mem(a.qa,kDownSlQaBytes); mem(a.part,kGuS64PartBytes); mem(a.sync,kGuS64SyncBytes);
            const auto away=[&](uint64_t p,uint64_t n,uint64_t q,uint64_t m){need(p+n<=q || q+m<=p);};
            for (uint64_t o : {a.part,a.qa,a.sync}) {const uint64_t n=o==a.part?kGuS64PartBytes:o==a.qa?uint64_t(kDownSlQaBytes):uint64_t(kGuS64SyncBytes); away(o,n,a.w,uint64_t(kExperts)*a.stride); away(o,n,a.ids,kTopK*4); away(o,n,a.u,kLatent*4); away(o,n,a.wt,kTopK*4);}
            away(a.part,kGuS64PartBytes,a.qa,kDownSlQaBytes); away(a.part,kGuS64PartBytes,a.sync,kGuS64SyncBytes); away(a.qa,kDownSlQaBytes,a.sync,kGuS64SyncBytes);
            return;
        }
        if (k.starts_with("vj_hy41_down_sl_") || k.starts_with("vj_hy41_down_sl384_")) {
            const bool g384 = k.starts_with("vj_hy41_down_sl384_");
            const auto a=get<DownSlArgs>(ptr,bytes); const char* want=down_sl_kernel(e.df, g384);
            need(e.slots && want && k==want && gy==1 && down_sl_spans(a, e.df, kExperts, gx, block, g384, [&](uint64_t p, uint64_t n, const char*){ mem(p, n); return true; }));
            const auto away=[&](uint64_t p,uint64_t n,uint64_t q,uint64_t m){need(p+n<=q || q+m<=p);};
            for (uint64_t o : {a.part,a.sync,a.out}) {const uint64_t n=o==a.part?uint64_t(kDownSlPartBytes):o==a.sync?uint64_t(kDownSlSyncBytes):uint64_t(kLatent*4); away(o,n,a.w,uint64_t(kExperts)*a.stride); away(o,n,a.ids,kTopK*4); away(o,n,a.qa,kDownSlQaBytes);}
            away(a.part,kDownSlPartBytes,a.sync,kDownSlSyncBytes); away(a.part,kDownSlPartBytes,a.out,kLatent*4); away(a.sync,kDownSlSyncBytes,a.out,kLatent*4);
            return;
        }
        if (k.starts_with("vj_hy41_gu_s64_")) {
            const auto a=get<GuLutArgs>(ptr,bytes); const char* want=gu_s64_kernel(e.gf,e.uf);
            need(e.slots && want && k==want && gx==kGuS64Grid && gy==1 && block==kGuS64Threads && a.abi==kGuLutAbi && a.experts_per_wg==kGuS64Chunks && a.epoch && a.clamp==kExpertClamp);
            need(a.stride==gu_lut_expert_stride(e.gf,e.uf) && a.stride==expert_gate_stride(e.gf)+expert_gate_stride(e.uf));
            mem(a.w,uint64_t(kExperts)*a.stride); mem(a.ids,kTopK*4); mem(a.u,kLatent*4); mem(a.a,kTopK*kInterShare*4); mem(a.part,kGuS64PartBytes); mem(a.sync,kGuS64SyncBytes);
            const auto away=[&](uint64_t p,uint64_t n,uint64_t q,uint64_t m){need(p+n<=q || q+m<=p);};
            for (uint64_t o : {a.part,a.a,a.sync}) {const uint64_t n=o==a.part?kGuS64PartBytes:o==a.a?kTopK*kInterShare*4ull:kGuS64SyncBytes; away(o,n,a.w,uint64_t(kExperts)*a.stride); away(o,n,a.ids,kTopK*4); away(o,n,a.u,kLatent*4);}
            away(a.part,kGuS64PartBytes,a.a,kTopK*kInterShare*4ull); away(a.part,kGuS64PartBytes,a.sync,kGuS64SyncBytes); away(a.a,kTopK*kInterShare*4ull,a.sync,kGuS64SyncBytes);
            return;
        }
        if (k.starts_with("vj_hy41_gu_row1_") || k.starts_with("vj_hy41_down_row1_")) {
            const bool gu=k.starts_with("vj_hy41_gu_");
            need(e.slots && k==(gu?gu_kernel(e.gf,e.uf):down_kernel(e.df)) && block==(gu?192:512));
            if (gu && packed_expert(e.gf)) {
                auto a=get<GuArgs>(ptr,bytes); need(gy==1 && a.abi==kExpAbi && a.gps && gx==uint64_t(a.gps)*kTopK && a.q==kGuUnits/a.gps && a.rem==kGuUnits%a.gps && a.q+(a.rem!=0)<=kGuPart && a.stride==gu_stride(e.gf,e.uf));
                mem(a.w,uint64_t(kExperts)*a.stride); mem(a.ids,kTopK*4); mem(a.u,kLatent*4); mem(a.a,kTopK*kInterShare*4);
            } else if (gu) {
                auto a=get<dsexp::GuM1Args>(ptr,bytes); need(a.abi==dsexp::kAbiMagic && a.slots_ptr==e.slots && a.hidden==kLatent && a.n_slots==kTopK && a.ea_stride_elems==kInterShare && gx==kInterShare/16 && gy==kTopK);
                mem(a.x_f32,kLatent*4); mem(a.ea_out,kTopK*kInterShare*4);
            } else if (packed_expert(e.df)) {
                auto a=get<DownArgs>(ptr,bytes); need(gy==1 && a.abi==kExpAbi && a.q==kDownUnits/gx && a.rem==kDownUnits%gx && a.q+(a.rem!=0)<=kDownPart && a.stride==expert_down_stride(e.df));
                mem(a.w,uint64_t(kExperts)*a.stride); mem(a.ids,kTopK*4); mem(a.wt,kTopK*4); mem(a.a,kTopK*kInterShare*4); mem(a.out,kLatent*4);
            } else {
                auto a=get<dsexp::DownM1Args>(ptr,bytes); need(a.abi==dsexp::kAbiMagic && a.slots_ptr==e.slots && a.hidden==kLatent && a.n_slots==kTopK && a.ea_stride_elems==kInterShare && gx==kLatent/4 && gy==1);
                mem(a.ea_f32,kTopK*kInterShare*4); mem(a.y_out,kLatent*4);
            }
            return;
        }
        if (is_rows_engram3(name)) {                              // engram3 for several rows
            Launch y{}; y.kernel=name; y.gx=gx; y.gy=gy; y.block=block; y.bytes=bytes; std::memcpy(y.ka,ptr,bytes);
            need(rows_engram3_spans(y,c,mem,[&](unsigned p,uint64_t va,uint64_t n){span(p,va,n);},[&](unsigned p,uint64_t va){return box(p,va);})); return;
        }
        need(gy==1);
        Launch x{}; x.kernel=name; x.gx=gx; x.gy=gy; x.block=block; x.bytes=bytes; std::memcpy(x.ka,ptr,bytes);
        if (k=="vj_hy41_site4_log" || k=="vj_hy41_site4_send_log") {auto a=get<SiteLogKA>(ptr,bytes); need(!(a.log%8)); mem(a.log,kSiteGroups*kSiteLogWords*8ull); dispatch(c,k=="vj_hy41_site4_log"?"vj_hy41_site4":"vj_hy41_site4_send",gx,gy,block,&a.a,sizeof a.a); return;}
        if (k=="vj_hy41_site4_rows" || k=="vj_hy41_site4_rows64" || k=="vj_hy41_site4_rows64_duo" || k=="vj_hy41_site4_rows64_relay") {      // k rows: every row is a legal one-row launch; its cells lie in row r, its lines in row 4+r of the same half
            const auto a=get<SiteKA>(ptr,bytes); const unsigned M=a.s.M, l=k!="vj_hy41_site4_rows";
            need(M>=1 && M<=kSiteRowsMax && gx==M*kSiteSendGroups && a.s.partial && !(a.s.ex.tx[c]|a.s.ex.rx[c]));
            for (unsigned r=0;r<M;++r) {
                SiteKA one=site_row_args(a,r); one.s.M=1; one.s.ex=a.s.ex;       // the boxes of row 0 prove which half it is
                dispatch(c,"vj_hy41_site4_send",kSiteSendGroups,gy,block,&one,sizeof one);
                for (unsigned p=0;p<kCards;++p) if (p!=c) {
                    const uint64_t at=l?kSiteRowsLineAt+uint64_t(r)*kCells*sizeof(Cell):uint64_t(r)*kCells*sizeof(Cell), n=l?uint64_t(kSiteLines)*kLineBytes:kCells*sizeof(Cell);
                    need(!l || !((a.s.ex.tx[p]|a.s.ex.rx[p])%kLineBytes));
                    span(p,a.s.ex.tx[p]+at,n); mem(a.s.ex.rx[p]+at,n);
                }
            }
            // a row may finish while another still sends: nothing that any row writes touches the partial of any row
            const uint64_t from=a.s.partial, to=from+M*kDim*4ull;
            const auto apart=[&](uint64_t p,uint64_t n) {need(to<=p || p+n<=from);};
            apart(a.s.out,M*kDim*4ull); apart(a.s.streams,M*kWide*4ull); apart(a.s.post,M*16ull); apart(a.sync,M*uint64_t(kSiteSyncBytes));
            return;
        }
        if (k=="vj_hy41_site_en_kv" || k=="vj_hy41_site_en_mix") {
            Launch y{}; y.kernel=name; y.gx=gx; y.gy=gy; y.block=block; y.bytes=bytes; std::memcpy(y.ka,ptr,bytes);
            need(engram2_spans(y,c,mem,[&](unsigned p,uint64_t va,uint64_t n){span(p,va,n);},[&](unsigned p,uint64_t va){return box(p,va);})); return;
        }
        if (k=="vj_hy41_site_engram_x") {
            Launch y{}; y.kernel=name; y.gx=gx; y.gy=gy; y.block=block; y.bytes=bytes; std::memcpy(y.ka,ptr,bytes);
            need(engram2_spans(y,c,mem,[&](unsigned p,uint64_t va,uint64_t n){span(p,va,n);},[&](unsigned p,uint64_t va){return box(p,va);}));
            const auto a=get<En3SiteKA>(ptr,bytes); dispatch(c,"vj_hy41_site4_send64",kSiteSendGroups,gy,2u*kSiteThreads,&a.s,sizeof a.s); return;
        }
        if (k=="vj_hy41_site_engram") {                           // the sending site with lines and two areas more
            const auto a=get<En2SiteKA>(ptr,bytes); const uint64_t y=a.s.s.partial;
            need(!((a.mix|a.s.s.fn|a.s.sync)&15)); mem(a.mix,kEn2MixBytes); mem(a.s.sync,kEn2SyncBytes);
            for (auto [p,n]:{std::pair<uint64_t,uint64_t>{a.mix,kEn2MixBytes},{a.s.sync,kEn2SyncBytes}}) need(y+kDim*4ull<=p || p+n<=y);
            dispatch(c,"vj_hy41_site4_send64",gx,gy,block,&a.s,sizeof a.s); return;
        }
        if (k=="vj_hy41_site4_send64" || k=="vj_hy41_site4_send64_duo" || k=="vj_hy41_site4_send64_mix" || k=="vj_hy41_site4_send64_mix_poll1") {                          // lines in row 1 of the halves that the check of site4_send proves right
            const auto a=get<SiteKA>(ptr,bytes); need(!(a.s.ex.tx[c]|a.s.ex.rx[c]));
            need(a.s.M==1);                                        // the lines lie in row 1 of the boxes, which belongs to the second token of a step with several
            dispatch(c,"vj_hy41_site4_send",gx,gy,block,ptr,bytes);
            for (unsigned p=0;p<kCards;++p) if (p!=c) {
                need(!((a.s.ex.tx[p]|a.s.ex.rx[p])%kLineBytes));
                span(p,a.s.ex.tx[p]+kSiteLineAt,kSiteLines*kLineBytes); mem(a.s.ex.rx[p]+kSiteLineAt,kSiteLines*kLineBytes);
            }
            return;
        }
        if (k=="vj_hy41_site4_send") {
            need(gx==kSiteSendGroups && block==2*kSiteThreads);
            const auto a=get<SiteKA>(ptr,bytes); const auto& h=a.s;
            // Mixing groups wait for the peers' cells only: they may write while a group of this launch still reads partial to send it.
            const auto apart=[&](uint64_t p,uint64_t n) {need(h.partial+3ull*kCells*4<=p || p+n<=h.partial);};
            need(h.partial!=0); apart(h.out,kDim*4ull); apart(h.streams,kWide*4ull); apart(h.post,16); apart(a.sync,kSiteSyncBytes); apart(h.ex.status,4);
            dispatch(c,"vj_hy41_site4",kSiteGroups,gy,kSiteThreads,ptr,bytes); return;   // the same cells and values, sent by other groups
        }
        const bool quartet=k=="vj_hy41_site_quartet";
        if (k=="vj_hy41_hc_site" || k=="vj_hy41_site" || k=="vj_hy41_site4" || quartet) {
            HcSiteKA h;
            if (k=="vj_hy41_hc_site") {h=get<HcSiteKA>(ptr,bytes); need(gx==1 && block==1024);}
            else {auto a=get<SiteKA>(ptr,bytes); h=a.s; need(a.tag && gx==kSiteGroups && block==(quartet?4:1)*kSiteThreads && h.mixes==8); mem(a.sync,kSiteSyncBytes);}
            need(h.M==1 && !h.sent && (h.mixes==0 || h.mixes==4 || h.mixes==8));
            if (h.partial) {
                need(h.ex.card==c && h.ex.tag && !h.ex.tx[c] && !h.ex.rx[c]);
                const uint64_t own=box(c,h.ex.status); need(h.ex.status==own+kInboxBytes);
                constexpr uint64_t half=uint64_t(kRows)*kCells*sizeof(Cell);
                for (unsigned p=0;p<kCards;++p) if (p!=c) {
                    const uint64_t peer=box(p,h.ex.tx[p]);
                    need(h.ex.tx[p]==peer+(2*c+(h.ex.tag&1))*half && h.ex.rx[p]==own+(2*p+(h.ex.tag&1))*half);
                    span(p,h.ex.tx[p],kCells*sizeof(Cell)); mem(h.ex.rx[p],kCells*sizeof(Cell));
                    h.ex.tx[p]=h.ex.rx[p]=0; // checked as explicit peer mailboxes above
                }
            } else need(!h.ex.tag && k!="vj_hy41_site4" && !quartet);
            x.kernel="vj_hy41_hc_site"; x.bytes=sizeof h; std::memcpy(x.ka,&h,sizeof h);
        } else if (k=="vj_hy41_attend") {
            auto a=get<AttendKA>(ptr,bytes); need(!a.sel && a.pos<(a.sparse?kTopPositions:kMaxContext) && gx==a.nh && a.nh && a.nh<=kMaxHeads && block==256);
            mem(a.qh,a.nh*kKvRow*4); mem(a.sinks,a.nh*4); mem(a.lat,a.nh*kKvRank*4);
            mem(a.cache,uint64_t(a.sparse?((a.pos/kPool)+1)*kPool:kWindowRing)*kCacheRowBytes); return;
        } else if (k=="vj_hy41_engram_parallel") x.kernel="vj_hy41_engram_apply";
        else need(k=="vj_hy41_begin" || k=="vj_hy41_engram_apply" || k=="vj_hy41_engram_rows" || k=="vj_hy41_query_norm" || k=="vj_hy41_index_store" || k=="vj_hy41_absorb" || k=="vj_hy41_values" || k=="vj_hy41_act" || k=="vj_hy41_argmax" || k=="vj_hy41_dense");
        if (k=="vj_hy41_query_norm") {auto a=get<QueryNormKA>(ptr,bytes); need(a.pos<(a.sparse?kTopPositions:kMaxContext)); mem(a.cache,uint64_t(a.sparse?((a.pos/kPool)+1)*kPool:kWindowRing)*kCacheRowBytes);}
        if (k=="vj_hy41_index_store") {auto a=get<IndexStoreKA>(ptr,bytes); need(a.pos<kMaxContext); if (a.reset_sync) mem(a.reset_sync,attn::kISync*4); mem(a.raw,kRawRing*512); mem(a.keys,uint64_t(key_row(a.pos/kPool)+1)*kIdxDim*4);}
        for (auto r:extents(x)) mem(r.va,r.bytes);
    }
};
} // namespace vegajet::hy41

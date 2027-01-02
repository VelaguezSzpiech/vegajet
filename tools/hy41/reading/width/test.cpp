// SPDX-License-Identifier: AGPL-3.0-only
// Differential checks compiled against *actual native* decision primitives.
#include "tools/width/policy.hpp"
#include "core/hy41_row_steps.hpp"
#include "core/hy41_draft_skip.hpp"
#include <bit>
#include <cassert>
#include <cmath>
#include <fstream>
#include <iostream>
#include <map>
#include <random>
#include <string>
using namespace vegajet::hy41;
using namespace vegajet::hy41::width_trial;
namespace {
using PairKey=std::pair<std::string,uint32_t>;
struct Slot {
    uint32_t first, bits, width, kept, reality;
    bool operator==(const Slot&) const = default;
};
template<class Fn> void reject(Fn fn) {
    try { fn(); }
    catch(const std::logic_error&) { return; }
    throw std::runtime_error("invalid packet accepted");
}
void replay(const char* fixture) {
    std::ifstream in(fixture);
    assert(in.good());
    std::string lang, mode;
    uint32_t anchor, remaining, bits[3], top[3], truth[3], k, accepted, ran;
    uint64_t cases=0, computed=0, rounds[6]{}, escaped=0, wasted=0;
    std::map<PairKey,Slot> before,after;
    while(in>>lang>>mode>>anchor>>remaining>>bits[0]>>bits[1]>>bits[2]>>top[0]>>top[1]>>top[2]
             >>truth[0]>>truth[1]>>truth[2]>>k>>accepted>>ran) {
        auto m=std::find(std::begin(modes),std::end(modes),mode)-std::begin(modes);
        assert(m<6 && anchor && remaining);
        Policy p{Mode(m), Route::dfly};
        const auto limit=p.limit(0,.8f);
        float conf[3];
        for(unsigned j=0;j<3;++j) conf[j]=std::bit_cast<float>(bits[j]);
        const uint32_t legal=std::min(p.cap(),remaining);
        const uint32_t have=legal>1 ? draft::draft_slots_needed(conf,3,limit) : 0;
        assert(have==ran);
        if(have) {
            for(unsigned j=have;j<3;++j) conf[j]=0,top[j]=draft::kDraftSkipped;
            assert(draft::draft_slots_ok(top,conf,3,limit));
            auto d=p.decide(top,conf,3,limit,legal);
            assert(k==d.k && have==d.computed);
            if(p.mode==Mode::fixed2 || p.mode==Mode::fixed2gate) {
                auto& map=p.mode==Mode::fixed2 ? before : after;
                bool fresh=map.emplace(PairKey{lang,anchor},Slot{top[0],std::bit_cast<uint32_t>(conf[0]),
                                         k,accepted,truth[0]}).second;
                assert(fresh);
                if(p.mode==Mode::fixed2gate) {
                    escaped+=have>1;
                    wasted+=k-1-accepted;
                }
            }
        } else assert(k==1);
        unsigned keep=0;
        while(keep+1<k && top[keep]==truth[keep]) ++keep;
        assert(accepted==keep);
        ++rounds[m]; ++cases; computed+=have;
    }
    assert(in.eof() && cases==2779 && computed==4632);
    assert(before==after && before.size()==443u && escaped==1u && wasted==98u);
    std::cout<<"paired_slot_ids="<<before.size()<<" saturated_multi_slot="<<escaped
             <<" wasted_rows="<<wasted<<"\n";
    std::cout<<"historical_replay="<<cases<<" computed="<<computed;
    for(unsigned i=0;i<6;++i) std::cout<<" "<<modes[i]<<"="<<rounds[i];
    std::cout<<"\n";
}
void boundaries() {
    constexpr Policy p{Mode::adaptive4,Route::stock};
    static_assert(p.limit(499u,.8f)==.8f && p.limit(500u,.8f)==0.f && p.cap()==4u);
    static_assert(Policy{Mode::fixed1,Route::stock}.copies()==false);
    static_assert(Policy{Mode::cap2,Route::dfly}.cap()==2u);
    float c[]{.9f,.9f,.9f};
    assert(rows_for(c,3,.8f)==3u && rows_for(c,3,p.limit(500,.8f))==4u);
    c[0]=.8f; c[1]=1.f; c[2]=1.f;
    assert(rows_for(c,3,.8f)==4u);
    c[0]=std::nextafter(.8f,0.f);
    assert(rows_for(c,3,.8f)==1u && draft::draft_slots_needed(c,3,.8f)==1u);
    uint32_t t[]{0u,draft::kDraftSkipped,draft::kDraftSkipped};
    c[1]=0.f; c[2]=0.f;
    assert(draft::draft_slots_ok(t,c,3,.8f));
    assert(!draft::draft_slots_ok(t,c,3,0.f));
    t[2]=1;
    assert(!draft::draft_slots_ok(t,c,3,.8f));
    constexpr Policy one{Mode::fixed2gate,Route::dfly};
    static_assert(one.limit(0,.8f)==1.f && one.limit(500,.8f)==1.f && one.cap()==2);
    for(float a:{0.f,.1f,.8f,std::nextafter(1.f,0.f),1.f}) {
        for(float b:{0.f,.99f,1.f}) {
            float conf[]{a,b,.6f};
            uint32_t tokens[]{3,4,5};
            unsigned n=1u+(a==1)+(a==1 && b==1);
            for(unsigned j=n;j<3;++j) conf[j]=0.f,tokens[j]=draft::kDraftSkipped;
            auto d=one.decide(tokens,conf,3,1.f,2);
            assert(d.k==2u && d.computed==n);
            reject([&]{(void)one.decide(tokens,conf,3,2.f,2);});
            reject([&]{(void)one.decide(tokens,conf,3,0.f,2);});
            reject([&]{(void)one.decide(tokens,conf,2,1.f,2);});
            reject([&]{(void)one.decide(tokens,conf,3,1.f,3);});
            for(unsigned j=0;j<3;++j) {
                uint32_t saved=tokens[j];
                tokens[j]=j<n ? draft::kDraftSkipped : 9u;
                reject([&]{(void)one.decide(tokens,conf,3,1.f,2);});
                tokens[j]=saved;
            }
            for(float bad:{NAN,INFINITY,-.001f,1.01f}) {
                conf[0]=bad;
                reject([&]{(void)one.decide(tokens,conf,3,1.f,2);});
            }
        }
    }
}
void refresh_and_receipts() {
    // Model use of the native age counter around the 500-pass forced
    // refresh and the independent 700-pass clear. The choice of width
    // precedes the age_or_clear() in pass().
    constexpr Policy cap{Mode::cap2,Route::dfly};
    auto forced=[&](uint32_t slot) {
        std::array<uint32_t,4> ages{};
        unsigned forced_count=0,clears=0;
        for(unsigned pass=0;pass<4901;++pass) {
            const float limit=cap.limit(ages[slot],.8f);
            uint32_t ids[]={0u,42u,43u};
            float c[]={.5f,.5f,.5f};
            if(limit>0) {
                for(unsigned j=1;j<3;++j) { ids[j]=draft::kDraftSkipped; c[j]=0; }
            }
            auto d=cap.decide(ids,c,3,limit,2);
            assert((limit==0)==(d.k==2));
            forced_count+=limit==0;
            if(*std::max_element(ages.begin(),ages.end())>=700) {
                ages.fill(0);
                ++clears;
            }
            for(unsigned m=0;m<4;++m) ages[m]=m<d.k?0:ages[m]+1;
        }
        assert(clears==7);
        return forced_count;
    };
    const unsigned old=forced(3),current=forced(cap.cap()-1);
    assert(old==1407 && current==7);
    std::cout<<"cap2_low_confidence_passes=4901 prior_forced="<<old
             <<" legal_row_forced="<<current<<" relay_clears=7\n";
    Session s;
    Tokens prompt(80,1u);
    constexpr Policy one{Mode::fixed2gate,Route::dfly};
    Request r(s,s.consume(),one,"",true,false,prompt,80,40,true);
    uint32_t t[]={0u,draft::kDraftSkipped,draft::kDraftSkipped};
    float c[]={.5f,0.f,0.f};
    auto d=one.decide(t,c,3,1.f,2);
    r.capture(80,t,c,d);
    reject([&]{r.capture(80,t,c,d);});
    reject([&]{r.capture(79,t,c,d);});
    reject([&]{r.capture(81,t,nullptr,d);});
    reject([&]{r.capture(81,nullptr,c,d);});
    c[2]=-0.f;
    reject([&]{r.capture(81,t,c,d);});
    c[2]=0.f;
    reject([&]{r.round(2,1,INFINITY);});
    reject([&]{r.round(3,1,1.);});
    r.round(2,1,1.);
    r.finish(prompt,false);
    reject([&]{r.capture(81,t,c,d);});
    reject([&]{r.round(2,1,1.);});
}
uint64_t compare(Request& request, const Tokens& ids, unsigned n) {
    uint32_t expected[3]{},actual[3]{};
    const uint32_t a=copy_drafts(ids,n,expected);
    const uint32_t b=request.lookup(ids,n,actual);
    if(a!=b || !std::equal(expected,expected+3,actual))
        throw std::runtime_error("native suffix mismatch at size="+std::to_string(ids.size())+
                                 " want="+std::to_string(n)+" scan="+std::to_string(a)+" trial="+std::to_string(b));
    return a!=0;
}
void suffix() {
    std::mt19937 rng(12029);
    uint64_t checks=0,hits=0;
    for(auto route:{Route::stock,Route::indexed,Route::suffix}) {
        for(unsigned style=0;style<7;++style) {
            Session s;
            Tokens ids;
            Policy p{Mode::adaptive4,route};
            Request r(s,s.consume(),p,"aa",false,false,ids,60000,64,true);
            while(ids.size()<4096) {
                unsigned n=1u+rng()%4;
                while(n--) {
                    uint32_t j=ids.size();
                    switch(style) {
                        case 0: ids.push_back(4); break;
                        case 1: ids.push_back(j%3); break;
                        case 2: ids.push_back(rng()%5); break;
                        case 3: ids.push_back(j%31 ? j%11 : rng()%32); break;
                        case 4: ids.push_back(j%6 ? j%6 : j); break;
                        case 5: ids.push_back(j); break;
                        default: ids.push_back(j>=512 && j%200<100 ? ids[j-191] : rng()%1024);
                    }
                }
                for(unsigned want=1;want<=3;++want) hits+=compare(r,ids,want), ++checks;
            }
            r.finish(ids,true);
            if(route==Route::suffix) assert(r.stats.appended==ids.size() && r.stats.rebuilds==1u && s.valid && r.bytes());
            if(route==Route::indexed) assert(r.stats.fallback==0u && r.bytes());
        }
    }
    std::cout<<"native_suffix_differential="<<checks<<" hits="<<hits<<"\n";
}
void seams() {
    Policy p{Mode::adaptive4,Route::suffix};
    for(unsigned event=0;event<11;++event) {
        Session s;
        Tokens ids{4,5,6,7,8,9,10,11,12,4,5,6,7,8};
        Request first(s,s.consume(),p,"aa",false,false,ids,14,100,true);
        compare(first,ids,3);
        ids.push_back(18);
        first.finish(ids,event!=1);
        if(event==2) (void)s.consume(); // prefill cancelled before constructor
        if(event==3) ids[1]^=1;        // branch
        if(event==4) ids.resize(12);    // rewind
        if(event==5) ids.back()^=1;    // changed terminal bonus
        if(event==0) ids.push_back(23);
        const bool allowed=event!=10;
        Request next(s,s.consume(),p,event==6?"bb":event==7?"":"aa",event==8,event!=9,
                     ids,ids.size(),100,allowed);
        assert(next.stats.resumed==(event==0));
        if(allowed) {
            ids.push_back(25);
            compare(next,ids,2);
            assert(next.stats.appended==(event==0?2:ids.size()));
        } else reject([&]{compare(next,ids,2);});
        next.finish(ids,true);
        assert(s.valid==(allowed && event!=7));
    }
    Session s;
    Tokens chain;
    for(unsigned j=0;j<1024;++j) chain.insert(chain.end(),{j,9,8,7,6,5});
    Request overflow(s,s.consume(),p,"aa",false,false,chain,60000,64,true,8);
    compare(overflow,chain,3);
    overflow.finish(chain,true);
    assert(overflow.stats.fallback==1 && !s.valid && !s.sam);
    p.route=Route::indexed;
    Request idx(s,s.consume(),p,"aa",false,false,chain,60000,64,true);
    compare(idx,chain,3);
    assert(idx.chain_fallbacks()==1u);
    idx.finish(chain,true);
    for(auto bound: {std::pair{59999u,64u},std::pair{60000u,63u}}) {
        Request small(s,s.consume(),p,"aa",false,false,chain,bound.first,bound.second,true);
        compare(small,chain,3);
        assert(small.stats.fallback==1 && !small.bytes());
        small.finish(chain,true);
    }
    std::cout<<"session_seams=11 sam_capacity=1 d01_chain=1 d01_thresholds=2\n";
}
}
int main(int argc,char** argv) {
    assert(argc==2);
    boundaries(); refresh_and_receipts(); replay(argv[1]); suffix(); seams();
    std::cout<<"PASS native CPU only\n";
}

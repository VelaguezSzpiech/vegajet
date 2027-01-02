// SPDX-License-Identifier: AGPL-3.0-only
// CPU host-cost benchmark. Supplied truth drives commits. There is NO DFly
// execution, model inference, overlap estimate, HTTP, cache or device access.
#include "tools/width/policy.hpp"
#include <cassert>
#include <fstream>
#include <random>
#include <numeric>
using namespace vegajet::hy41;
using namespace vegajet::hy41::width_trial;
namespace {
using Clock=std::chrono::steady_clock;
struct Row {
    uint32_t match=0, d[3]{};
    bool operator==(const Row&) const = default;
};
void trial(uint32_t n,const char* text, const Tokens& answer, bool edit, unsigned repeat) {
    std::mt19937 gen(1227);
    Tokens prefix(n);
    for(auto& x:prefix)x=gen()%30000u;
    if(edit)std::copy(answer.begin(),answer.end(),prefix.begin()+n/2);
    std::vector<Row> oracle[2];
    for(unsigned it=0;it<repeat;++it) for(unsigned a=0;a<3;++a) {
        Route route=Route((a+it)%3);
        Policy p{Mode::adaptive4,route};
        Session s;
        Tokens prev=prefix;
        for(unsigned pass=0;pass<2;++pass) {
            Tokens ids=prev, next=answer;
            ids.reserve(ids.size()+next.size()+5);
            if(edit || pass) for(size_t j=25;j<next.size();j+=39) next[j]=(next[j]+193+pass)%30000u;
            if(pass) ids.insert(ids.end(),{89991,89992,89993,89994});
            uint32_t pos=uint32_t(ids.size());
            ids.push_back(next[0]);
            unsigned j=0,offered=0,taken=0,count=0;
            uint64_t bytes=0,states=0,chains=0;
            Stats stats;
            const auto start=Clock::now();
            {
                Request r(s,s.consume(),p,"ab",false,pass,ids,pos,uint32_t(next.size()-1),true);
                while(j+1<next.size()) {
                    unsigned k=std::min<unsigned>(4,next.size()-j-1);
                    Row row;
                    if(k>1) row.match=r.lookup(ids,k-1,row.d);
                    if(row.match) offered+=k-1;
                    if(!it && !a) oracle[pass].push_back(row);
                    else assert(count<oracle[pass].size() && oracle[pass][count]==row);
                    ++count;
                    unsigned keep=0;
                    while(row.match && keep+1<k && row.d[keep]==next[j+1+keep]) ++keep;
                    for(unsigned q=0;q<keep+1;++q) ids.push_back(next[++j]);
                    taken+=keep;
                }
                r.finish(ids,true);
                stats=r.stats;
                bytes=r.bytes(); states=r.states(); chains=r.chain_fallbacks();
            }
            auto elapsed=std::chrono::duration<double,std::micro>(Clock::now()-start).count();
            assert(count+taken==next.size()-1);
            if(route==Route::suffix) assert(stats.resumed==pass && !stats.fallback);
            std::printf("%s,%u,%u,%u,%u,%s,%u,%u,%u,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%.1f\n",
                text,n,unsigned(edit),it,pass,routes[unsigned(route)],count,offered,taken,
                (unsigned long long)stats.queries,(unsigned long long)stats.matched,
                (unsigned long long)stats.matched_len,(unsigned long long)stats.appended,
                (unsigned long long)bytes,(unsigned long long)states,(unsigned long long)chains,
                (unsigned long long)stats.update_ns,(unsigned long long)stats.query_ns,elapsed);
            assert(count==oracle[pass].size());
            if(!pass) prev=std::move(ids);
        }
    }
}
}
int main(int argc,char** argv){
    assert(argc==3);
    const unsigned repeat=std::stoul(argv[2]);
    std::ifstream in(argv[1]);
    std::string text;
    unsigned n;
    std::puts("text,n,edit,iteration,pass,route,rounds,offered,taken,queries,hits,sum_match_len,appended,bytes,states,chain_fallbacks,update_ns,query_ns,total_us");
    unsigned groups=0;
    while(in>>text>>n) {
        Tokens answer(n);
        for(auto& x:answer) in>>x;
        assert(in && n>100 && n<=512);
        for(unsigned length:{200000u,980144u}) for(bool edit:{false,true})
            trial(length,text.c_str(),answer,edit,repeat);
        ++groups;
    }
    assert(groups==4);
}

// SPDX-License-Identifier: AGPL-3.0-only
// CPU-only control for the native paired D04 packet formatter and host
// decisions. No native trace, timing or lease is produced by this test.
#ifdef NDEBUG
#error "Assertions are required"
#endif
#include "tools/width/policy.hpp"
#include <cassert>
#include <fstream>
#include <map>
#include <memory>
#include <string>
using namespace vegajet::hy41;
using namespace vegajet::hy41::width_trial;

int main(int argc,char** argv) {
    assert(argc==2);
    std::ifstream in(argv[1]);
    assert(in.good());
    std::puts("SYNTHETIC WIDTH CPU CONTROL. NO LEASE. ZERO VERIFICATION TIMES.");
    std::string lang,mode,name;
    uint32_t anchor,remaining,bits[3],top[3],truth[3],k,accepted,ran;
    std::unique_ptr<Request> request;
    std::map<std::string,unsigned> spans;
    Session session;
    Tokens prompt(256,0u),tokens;
    unsigned expected=0,previous=0,count=0,packets=0;
    while(in>>lang>>mode>>anchor>>remaining>>bits[0]>>bits[1]>>bits[2]>>top[0]>>top[1]>>top[2]
             >>truth[0]>>truth[1]>>truth[2]>>k>>accepted>>ran) {
        if(mode!="fixed2" && mode!="fixed2gate") continue;
        const Policy policy{mode=="fixed2" ? Mode::fixed2 : Mode::fixed2gate,Route::dfly};
        if(!request) {
            // The archive spans are teacher-forced and have no boundary
            // profile. Place each trace at a synthetic 256-token offset
            // to avoid introducing a 64-row slice transition.
            name="cpu-"+lang+"-"+std::to_string(++spans[lang+mode]);
            expected=remaining;
            previous=anchor;
            tokens=prompt;
            tokens.push_back(1u);
            request=std::make_unique<Request>(session,session.consume(),policy,"",true,false,
                                              prompt,prompt.size(),remaining,true);
        }
        assert(previous==anchor && remaining==expected && remaining>=1u+accepted);
        uint32_t kept=0;
        if(remaining>1) {
            float conf[3];
            for(uint32_t i=0;i<3;++i) conf[i]=std::bit_cast<float>(bits[i]);
            const float limit=policy.limit(0,.8f);
            const auto used=draft::draft_slots_needed(conf,3,limit);
            for(uint32_t i=used;i<3;++i) { conf[i]=0; top[i]=draft::kDraftSkipped; }
            const auto d=policy.decide(top,conf,3,limit,2);
            assert(k==d.k && ran==d.computed);
            request->capture(uint32_t(tokens.size()-1),top,conf,d);
            kept=top[0]==truth[0];
            ++packets;
        } else assert(k==1u && !ran);
        assert(kept==accepted);
        request->round(k,1+kept,0.);
        for(uint32_t i=0;i<=kept;++i) tokens.push_back(truth[i]);
        previous+=1+kept;
        expected-=1+kept;
        if(!expected) {
            request->finish(tokens,true);
            request->report(0,name.c_str());
            request.reset();
            ++count;
        }
    }
    assert(in.eof() && !request && count==14 && packets==886);
    std::puts("END SYNTHETIC WIDTH CPU CONTROL");
}

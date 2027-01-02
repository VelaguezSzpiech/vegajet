// SPDX-License-Identifier: AGPL-3.0-only
// CPU-only. Compile against the exact post-merge G wire parser and bridge.
#include "replay.inc"
#include "core/hy41_g_bridge.hpp"

static void test_configuration() {
    GBridge s;
    const std::string id(64,'b');
    check(!s.enabled(),"enabled by default");
    for (const char* n : {"","-1","0","2b","33","4294967304"})
        check(!s.configure(n,"768",id),"bad slot count");
    for (const char* mib : {"","-1","0","32769","200x","4294967304"})
        check(!s.configure("8",mib,id),"bad budget");
    check(!s.configure("8","768","unknown"),"bad identity");
    check(s.configure("8","768",id),"valid setup");
    check(!s.configure("8","768",id),"duplicate setup");
    for (uint32_t n : {2048u,2112u,1048704u}) {
        bool refused=false;
        try { s.open(n,far::kFar8); } catch (const std::invalid_argument&) { refused=true; }
        check(refused,"bad context");
    }
    bool refused=false;
    try { s.open(1048576u,far::kFar8); } catch (const std::invalid_argument&) { refused=true; }
    check(refused,"wrong KV identity");
}

static void test_g(const std::map<std::string,Request>& wires, uint32_t ctx) {
    const std::string id(64,'c');
    const auto fmt=slots::format_for(ctx);
    GBridge cache;
    check(cache.configure("8","768",id),"bridge setup");
    cache.open(ctx,fmt);
    const auto& a0 = wires.at("warm-A0");
    check(!cache.capture_at(a0,127) && !cache.capture_at(a0,512) &&
          !cache.capture_at(a0,1025) && !cache.capture_at(a0,1342) &&
          cache.capture_at(a0,1024) && cache.capture_at(a0,1280),"checkpoint policy");
    auto anchored=a0;
    anchored.anchor=905;
    check(cache.capture_at(anchored,896),"explicit anchor");
    int calls=0;
    check(!cache.capture(a0,1024,[&](auto,auto,auto) { ++calls; return true; },
                         [&] { return calls>=5; }),"cancelled publication");
    const auto none=[](auto,auto,auto)->bool {
        throw std::runtime_error("upload after aborted publication or on guaranteed miss");
    };
    check(!cache.restore(a0,none,running).rows,"abort leaked state");
    const std::vector<std::pair<std::string,uint32_t>> expected{
        {"A0",0},{"B0",1024},{"A1",1280},{"B1",1280},{"A2",2560},
        {"rewind",1280},{"edit",2560},{"branch",1024},{"isolated",0}
    };
    for (const auto& [label,n] : expected) {
        const auto& request=wires.at("warm-"+label);
        const auto& forced=wires.at("forced-"+label);
        check(!cache.restore(forced,none,running).rows,"forced hit");
        Oracle restored(Ids(request.tokens).first(n),fmt);
        auto hit=cache.restore(request,[&](uint32_t c,Span s,Bytes data) {
            return restored.verify(c,s,data);
        },running);
        check(hit.rows==n,"G bridge reported wrong cut");
        restored.finish();
        for (auto k=n+128; k<request.tokens.size(); k+=128) {
            if (!cache.capture_at(request,k)) continue;
            Oracle state(Ids(request.tokens).first(k),fmt);
            check(cache.capture(request,k,[&](uint32_t c,Span s,unsigned char* dst) {
                state.fill(c,s,dst); return true;
            },running),"G bridge rejected valid cut");
            state.finish();
        }
    }
    // A partially uploaded prefix must never count as a successful hit.
    const auto& retry=wires.at("warm-isolated");
    calls=0;
    auto partial=[&](auto,auto,auto) { return ++calls<3; };
    auto cancelled=[&] { return calls>=3; };
    check(!cache.restore(retry,partial,cancelled).rows && calls==3,"partial upload counted");
    calls=0;
    bool stopped=false;
    try { cache.restore(retry,partial,running); } catch (const std::runtime_error&) { stopped=true; }
    check(stopped && calls==3,"failed upload allowed to continue");
    Oracle final(Ids(retry.tokens).first(3456),fmt);
    check(cache.restore(retry,[&](uint32_t c,Span s,Bytes data) {
        return final.verify(c,s,data);
    },running).rows==3456,"validated snapshot mutated after aborted read");
    final.finish();
}

int main() try {
    (void)&play;
    test_configuration();
    const auto wires=load();
    size_t checks=0;
    for (auto ctx : {262144u,1048576u}) {
        checks+=check_geometry(ctx);
        test_g(wires,ctx);
    }
    std::printf("PASS staged G bridge, 27 wire records, 18 cold/multi comparisons, "
                "both KV identities, %zu geometry checks, cancellation and abort\n",checks);
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr,"staged bridge failure: %s\n",e.what());
    return 1;
}

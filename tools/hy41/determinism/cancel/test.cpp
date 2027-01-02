// SPDX-License-Identifier: AGPL-3.0-only
// No inference. Exercise the actual Serve parser, state, Trace and pipe writer.
#include "core/hy41_serve.hpp"
#include "tools/hy41_determinism.hpp"
#include <cassert>
#include <iostream>
using namespace vegajet::hy41;
using namespace diagnostic;

static void run(bool reader, bool tracing, bool broken, bool recompute = false) {
    assert(!recompute || reader);
    int in[2], out[2];
    assert(!pipe(in) && !pipe(out));
    Serve s;
    assert(s.open(std::to_string(in[0]) + ":" + std::to_string(out[1])));
    const std::string id = recompute ? "recompute" : reader ? "read" : "groups";
    const unsigned n = reader ? 2633 : 127;
    const unsigned pos = recompute ? n-1 : reader ? 128 : 8;
    std::string gen = " 12 0 0 " + std::to_string(n);
    for (unsigned i=0; i<n; ++i) gen += " 7";
    gen += " live:ac\n";
    auto send = [&](const std::string& msg) {
        assert(write(in[1],msg.data(),msg.size()) == ssize_t(msg.size()));
    };
    send("GEN " + id + gen);
    Serve::Request req;
    auto next = [&] {
        bool pumped = false;
        return s.next(req,262144,[&]{ bool done = pumped; pumped = true; return done; });
    };
    assert(next());
    s.begin(req);
    send("STOP wrong\n");
    assert(!s.cancelled());
    send("STOP " + id + "\n");
    assert(s.cancelled());
    s.held.assign(req.tokens.begin(),req.tokens.begin()+pos);
    s.snap = pos;
    assert(!s.held.empty() && s.snap && !s.active_session.empty());
    Serve::Keep how;
    assert(Serve::reuse(req.tokens,s.held,s.snap,how) == pos);
    const auto name = "ask-" + id;
    setenv("HY41_TRACE_COMMITTED",tracing ? (recompute ? "1" : "2") : "0",1);
    setenv("HY41_RESET_FAR_PADDING","1",1);
    Trace t(name.c_str(),req.tokens,s.on());
    assert(t.active == tracing);
    // Buffered trace and direct pipe write share one FIFO: detects missing flush/order.
    std::fflush(stdout);
    int saved = dup(1);
    assert(saved >= 0 && dup2(broken ? out[0] : out[1],1)==1);
    t.begin(req.tokens,262144,req.gen,8,req.drafts,0,"miss","live");
    if (reader && tracing && !broken) s.say("READ " + id + (recompute ? " 2633 2633 0" : " 128 2633 0"));
    // Test only. The reader succeeded and supplied one non-committed rank
    // record before the next iteration observed the stop at the far handoff.
    const uint32_t best = recompute ? 80576u : UINT32_MAX;
    if (recompute) {
        const uint32_t words[3] = {0,40320,80576};
        const float values[3] = {1.f,2.f,3.f};
        assert(t.row(false,n,best,values,words));
        assert(t.emitted == 0);
    }
    auto site = recompute ? CancelSite::recompute : reader ? CancelSite::reader : CancelSite::groups;
    assert(!cancel_prefill(s,id,t,site,pos,1));
    assert(!cancel_prefill(s,id,t,site,n,0));
    t.emitted = 1;
    assert(!cancel_prefill(s,id,t,site,pos,0));
    t.emitted = 0;
    // Compile the actual guards and continue statements from the staged .inc.
    auto& serve = s;
    auto& ask = req;
    auto& cs = req;
    auto& trace_v2 = t;
    const bool switched = reader;
    std::vector<uint32_t> made;
    auto die = [](const char* reason) { throw std::runtime_error(reason); };
    bool failed = false;
    try {
        do {
            if (switched) {
#include "reader.inc"
            }
#include "groups.inc"
            assert(false && "fell through to publish");
        } while (false);
    } catch (const std::runtime_error&) { failed = true; }
    assert(failed == broken);
    assert(s.held.empty() && !s.snap && s.active_session.empty());
    std::fflush(stdout);
    assert(dup2(saved,1)==1);
    clearerr(stdout);
    close(saved); close(out[1]);
    std::string got;
    char buf[512];
    for (ssize_t k; (k=read(out[0],buf,sizeof buf))>0;) got.append(buf,k);
    const std::string end = "END " + id + " cancelled 0 0 0 0\n";
    if (broken) assert(got.empty());
    else if (!tracing) assert(got==end);
    else {
        assert(got.find("HY41V2 BEGIN case="+name+" ") != std::string::npos);
        assert(got.ends_with("HY41V2 END case="+name+" count=0 reason=cancelled offered=0 taken=0\n"+end));
        std::cout << got;
    }
    send("GEN next" + gen);
    assert(next() && req.id=="next" && !s.cancelled());
    s.begin(req);
    assert(!Serve::reuse(req.tokens,s.held,s.snap,how) && how==Serve::Keep::nothing);
    Serve fresh;
    fresh.begin(req);
    assert(s.held==fresh.held && s.snap==fresh.snap && s.active_session==fresh.active_session);
    close(in[0]); close(in[1]); close(out[0]);
}
int main(int argc, char** argv) {
    if (argc==2) {
        assert(std::string(argv[1])=="recompute");
        run(true,true,false,true);
        run(true,false,false,true);
        run(true,true,true,true);
        return 0;
    }
    assert(argc==1);
    for (bool reader : {true,false}) {
        run(reader,true,false);
        run(reader,false,false);
        run(reader,true,true);
    }
}

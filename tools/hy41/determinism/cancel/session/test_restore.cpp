// SPDX-License-Identifier: AGPL-3.0-only
// CPU-only. Run the patched restore-abort block with the real session codec,
// native request parser and pipe. Synthetic bytes stand in for DMA.
#include "core/hy41_g_bridge.hpp"
#include "tools/hy41_determinism.hpp"
#include <cassert>
#include <cstring>
#include <iostream>
#include <utility>

using namespace vegajet::hy41;

static void probe(uint32_t context, unsigned stage) {
    constexpr uint32_t cut = 512;
    const auto fmt = context==262144 ? far::kFar8 : far::kFar5;
    const auto id = std::string("restore") + std::to_string(context) + std::to_string(stage);
    int in[2],out[2];
    assert(!pipe(in) && !pipe(out));
    Serve serve;
    assert(serve.open(std::to_string(in[0])+":"+std::to_string(out[1])));
    auto send = [&](const std::string& msg) {
        assert(write(in[1],msg.data(),msg.size())==ssize_t(msg.size()));
    };
    Serve::Request ask;
    auto request = [&](const std::string& name) {
        std::string command="GEN "+name+" 8 0 0 640";
        for (int i=0;i<640;++i) command+=" 7";
        send(command+" multi:"+std::string(64,'a')+":-:0:0\n");
        bool pumped=false;
        assert(serve.next(ask,context,[&] { return std::exchange(pumped,true); }));
        assert(ask.id==name && ask.multi && !ask.ram && ask.fresh && !ask.drafts);
        serve.begin(ask);
        assert(!serve.cancelled() && serve.held.empty() && !serve.snap);
    };
    request(id);
    GBridge store;
    assert(store.configure("8","768",std::string(64,'b')));
    store.open(context,fmt);
    const auto session_stop = [&] { return serve.cancelled(); };
    auto pattern=[](uint32_t c,Sessions::Span s) {
        return static_cast<unsigned char>(s.layer+1+(s.part==document::Part::raw ? 51*c : 0));
    };
    size_t spans=0,total=0;
    assert(store.capture(ask,cut,[&](uint32_t c,Sessions::Span s,unsigned char* dst) {
        std::memset(dst,pattern(c,s),s.bytes);
        ++spans;
        total+=s.bytes;
        return true;
    },session_stop));
    assert(spans==3*(30+4*12) && total>0);
    const auto halt = [&] { send("STOP "+id+"\n"); };
    if (stage==0) halt();
    size_t count=0,bytes=0;
    auto write_page=[&](uint32_t c,Sessions::Span s,Sessions::Bytes data) {
        if (stage==1 && count==3) halt();
        if (session_stop()) return false;
        assert(data.size()==s.bytes);
        for (auto v:data) assert(v==pattern(c,s));
        ++count;
        bytes+=data.size();
        return true;
    };
    const auto hit=store.restore(ask,write_page,session_stop);
    if (stage==2) halt();
    assert(hit.rows==(stage==2 ? cut : 0));
    assert(count==(stage==2 ? spans : stage==1 ? 3 : 0));
    assert((bytes==total)==(stage==2));
    assert(session_stop());
    // The branch under test must close the trace before telling the client.
    struct Case { std::string name; std::vector<uint32_t> tokens; uint32_t gen; };
    const Case cs{"ask-"+ask.id,ask.tokens,ask.gen};
    const std::vector<uint32_t> made;
    auto die = [](const char* reason) { throw std::runtime_error(reason); };
    std::fflush(stdout);
    const int saved=dup(1);
    assert(saved>=0 && dup2(out[1],1)==1);
    do {
#include "restore.inc"
        assert(false && "restore failure reached normal generation");
    } while(false);
    assert(!serve.snap && serve.held.empty() && serve.active_session.empty());
    std::fflush(stdout);
    assert(dup2(saved,1)==1);
    close(saved);
    char buf[2048];
    const auto got=read(out[0],buf,sizeof buf);
    assert(got>0 && size_t(got)<sizeof buf);
    std::string transcript(buf,got);
    assert(transcript.starts_with("HY41V2 BEGIN case=ask-"+id+" "));
    assert(transcript.ends_with("HY41V2 END case=ask-"+id+
        " count=0 reason=cancelled offered=0 taken=0\nEND "+id+" cancelled 0 0 0 0\n"));
    std::cout << transcript;
    // The interrupted upload must not corrupt the complete resident image.
    request("retry"+id);
    size_t replay=0;
    const auto retry=store.restore(ask,[&](uint32_t c,Sessions::Span s,Sessions::Bytes data) {
        assert(data.size()==s.bytes);
        for (auto v:data) assert(v==pattern(c,s));
        replay+=data.size();
        return true;
    },session_stop);
    assert(retry.rows==cut && !std::strcmp(retry.source,"session-ram") && replay==total);
    close(in[0]); close(in[1]); close(out[0]); close(out[1]);
}

int main() {
    setenv("HY41_TRACE_COMMITTED","2",1);
    setenv("HY41_RESET_FAR_PADDING","1",1);
    for (uint32_t ctx:{262144u,1048576u})
        for (unsigned phase:{0u,1u,2u}) probe(ctx,phase);
    std::puts("PASS 6 native checkpoint cancellation sites and clean replay");
}

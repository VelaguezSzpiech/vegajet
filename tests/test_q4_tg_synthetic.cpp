// SPDX-License-Identifier: AGPL-3.0-only
// CPU-only trial protocol. Optional argv[1] is the published native tokenizer's
// GGUF header; no tensors are read, no model runs and no tokens/text are logged.
#include "tools/q4/q4_tg_synthetic.hpp"
#include "tools/q4/q4_transfer.hpp"
#include "tools/q4/q4_chat.hpp"
#include <cstdio>
namespace s = vegajet::q4::synthetic;
int main(int argc, char** argv) {
    using namespace vegajet;
    using namespace vegajet::q4;
    if(argc>2) return 2;
    if(s::digest(std::array<int32_t,2>{1,2})!="34fb5c825de7ca4aea6e712f19d439c1da0c92c37b423936c5f618545ca4fa1f") return 1;
    auto bad=[](auto fn){try {fn();return false;}catch(const std::exception&){return true;}};
    TransferArm a;
    for(const char* item:{"base","head","pair","prefill-conv","both","all","restore"}) {
        const std::string name=item;
        if(!parse_transfer_arm(item,a) || a.head!=(name=="head"||name=="both"||name=="all") ||
           a.pair!=(name=="pair"||name=="both"||name=="all") || a.conv!=(name=="prefill-conv"||name=="all")) return 1;
    }
    if(parse_transfer_arm("turbo",a)||parse_transfer_arm(nullptr,a)) return 1;
    auto fake=[](const std::string& p) {
        size_t rows=0,pads=0;
        for(size_t i=0;(i=p.find(" A scheduler",i))!=std::string::npos;i+=12) ++rows;
        for(size_t i=0;(i=p.find(" note",i))!=std::string::npos;i+=5) ++pads;
        return std::vector<int32_t>(44+17*rows+pads,42);
    };
    for(auto len:{1024u,4096u,32768u}) {
        const auto ids=s::fixed_prompt(len,fake); if(ids.size()!=len) return 1;
        uint32_t next=len; int32_t prior=100; double now=0;
        auto measured=s::sample(ids,[&](const auto& got){if(got.size()!=len) throw 1;return prior;},
          [&](uint32_t pos,int32_t token){if(pos!=next++||token!=prior) throw 1;return ++prior;},
          [](int32_t){return false;},[&](){return now+=1;});
        std::array<int32_t,48> expected{}; for(unsigned i=0;i<48;++i) expected[i]=100+i;
        if(next!=len+47||measured.prefill_ms!=1||measured.decode_ms!=1||measured.wall_ms!=2||measured.output_sha!=s::digest(expected)) return 1;
        if(!bad([&]{s::sample(ids,[](const auto&){return 9;},[](auto,auto){return 10;},[](auto t){return t==9;},[&](){return now+=1;});})) return 1;
    }
    if(!bad([&]{s::fixed_prompt(999,fake);}) || !bad([&]{s::fixed_prompt(1024,[](const auto&){return std::vector<int32_t>(7);});})) return 1;
    if(argc==2) {
        bpe::Vocab v;bpe::Tokenizer tok;std::string err;
        if(!bpe::read_gguf_vocab(argv[1],v,&err)||!tok.load(std::move(v),&err)) return 1;
        ChatPrompt chat(tok,"high");
        for(uint32_t n:{1024,4096,32768}) {
            auto ids=s::fixed_prompt(n,[&](std::string text){toolcall::Turn t;t.role="user";t.content=std::move(text);return chat.render({t});});
            if (s::digest(ids)!=s::reference_digest(n)) return 1;
            std::printf("catalog fixed fixture: %u tokens %s\n",n,s::digest(ids).c_str());
        }
    }
    std::puts("fixed synthetic protocol: PASS");
}

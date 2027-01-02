// SPDX-License-Identifier: AGPL-3.0-only
// Isolated fixed-workload comparator. No HTTP, stdin, chat history, snapshot
// store, prompt files, speculation, turbo profile, process restart or service.
#include "tools/q4/q4_runtime.hpp"
#include "tools/q4/q4_chat.hpp"
#include "tools/q4/q4_table_ram.hpp"
#include "tools/q4/q4_tg_synthetic.hpp"
#include <chrono>
#include <limits>
#include <set>
#include <string_view>

using namespace vegajet;
using namespace vegajet::q4;
namespace {
struct Args { std::string model, table, kernels, arm_name; uint32_t ctx=0; TransferArm arm{}; };
constexpr const char* usage = "vj_q4_transfer_bench --gguf MODEL --ple-gguf TABLE --kdir KERNELS --context {1024,4096,32768} --arm {base,head,pair,prefill-conv,both,all,restore}";
Args parse(int argc, char** argv) {
    Args a; std::set<std::string_view> seen;
    if (argc != 11) throw std::invalid_argument(usage);
    for (int i=1;i<argc;i+=2) {
        std::string_view k=argv[i]; std::string v=argv[i+1];
        if (v.empty() || !seen.insert(k).second) throw std::invalid_argument(usage);
        if(k=="--gguf") a.model=v;
        else if(k=="--ple-gguf") a.table=v;
        else if(k=="--kdir") a.kernels=v;
        else if(k=="--context") {
            if(v=="1024") a.ctx=1024; else if(v=="4096") a.ctx=4096; else if(v=="32768") a.ctx=32768;
            else throw std::invalid_argument(usage);
        } else if(k=="--arm" && parse_transfer_arm(v.c_str(),a.arm)) a.arm_name=v;
        else throw std::invalid_argument(usage);
    }
    if (!a.ctx || a.arm_name.empty() || a.kernels.empty() || a.model.empty() || a.table.empty()) throw std::invalid_argument(usage);
    return a;
}
double millis() { return std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
int32_t prefill(Q4Instance& eng,const std::vector<int32_t>& ids) {
    eng.drop_prepared(); eng.expect.reset(); eng.batch_ahead.clear();
    for (auto& r : eng.rs) r.gdn.discard(0u);
    eng.reset_seq(0u); // no prefix store or snapshot restore; every input position is recomputed
    const auto count=uint32_t(ids.size());
    for (uint32_t pos=0;pos<count;) {
        const auto n=std::min(prefill_chunk,count-pos);
        std::vector<BatchToken> b; b.reserve(n);
        for (uint32_t j=0;j<n;++j) b.push_back({0u,pos+j,ids[pos+j]});
        bool last=pos+n==count;
        if(!last && pos+2u*n<count) eng.expect=eng.chunk_shape(n,pos+2u*n-1u);
        if(!last) for(uint32_t i=pos+n;i<std::min(count,pos+n+prefill_chunk);++i) eng.batch_ahead.push_back({0u,i,ids[i]});
        const auto out=eng.step_batch(b,last,nullptr,false,last?HeadRead::final_prompt:HeadRead::prompt_chunk);
        if(last) {
            if(out.tokens.empty()) throw std::runtime_error("no terminal prompt token");
            return int32_t(out.tokens.back());
        }
        pos+=n;
    }
    throw std::runtime_error("empty trial");
}
vjhsa::System* active = nullptr;
void release_owned() { if (active) (void)active->release(); }
struct Owned {
    explicit Owned(vjhsa::System& s) { active=&s; vjhsa::cards_owner=std::this_thread::get_id(); vjhsa::release_cards=release_owned; }
    ~Owned(){vjhsa::release_cards=nullptr;active=nullptr;}
};
void run(const Args& a) {
    // Exclude ambient debug/profiling/dispatch overrides and any stale
    // production profile. The queue/thermal wrapper owns non-Q4 settings.
    for (char** v=environ; *v; ++v) {
        const std::string_view item(*v);
        if (!item.starts_with("VJ_Q4_")) continue;
        if (item!="VJ_Q4_PREFILL_CHUNK=128" && item!="VJ_Q4_CACHE_PACKED=1")
            throw std::runtime_error("unexpected native profile variable; use the documented clean environment");
    }
    const char* mask=std::getenv("VEGAJET_CARD_MASK");
    if (!mask || std::strcmp(mask,"0,1,2")) throw std::runtime_error("requires an exclusive three-card rig_queue lease");
    if (prefill_chunk != 128u || !transfer_enabled(std::getenv("VJ_Q4_CACHE_PACKED")))
        throw std::runtime_error("requires pinned 128-row prefill and packed-cache configuration");
    bpe::Vocab vocab; bpe::Tokenizer tok; std::string err;
    if (!bpe::read_gguf_vocab(a.model,vocab,&err) || !tok.load(std::move(vocab),&err)) throw std::runtime_error("could not load native tokenizer");
    const ChatPrompt chat(tok,"high");
    const auto ids=synthetic::fixed_prompt(a.ctx,[&](std::string text){
        toolcall::Turn t; t.role="user"; t.content=std::move(text); return chat.render({t});
    });
    const auto prompt_sha=synthetic::digest(ids);
    if (prompt_sha!=synthetic::reference_digest(a.ctx)) throw std::runtime_error("native fixture token IDs differ from the catalog");
    Q4Instance eng; eng.trial=a.arm; eng.saved_bytes=0; eng.streams_needed=false;
    vjhsa::System sys; Owned owner(sys); sys.init();
    m5n::HeatGuard heat; // never change or bypass native thermal policy
    try {
        if(sys.gpus.size()!=3u || heat.cards()!=3u || !heat.wait()) throw std::runtime_error("three ready guarded GPUs required");
        for (auto gpu:sys.gpus) {
            char name[64]{};
            vjhsa::check(hsa_agent_get_info(gpu,HSA_AGENT_INFO_NAME,name),"GPU identity");
            if (std::string_view(name)!="gfx906") throw std::runtime_error("this trial targets gfx906 only");
        }
        eng.init_gguf(sys,heat,a.kernels,a.model,a.table,{0u,1u,2u},1u,40960u);
        if (!eng.cfg.has_ple || !table_to_ram(a.table,eng.host.ple_mmap_ptr)) throw std::runtime_error("native PLE RAM residency required");
        std::printf("VJ_TG_BEGIN {\"arm\":\"%s\",\"ctx\":%u,\"samples\":6}\n",a.arm_name.c_str(),a.ctx); std::fflush(stdout);
        for (int rep=0;rep<6;++rep) {
            const auto heads=eng.completed_heads,pairs=eng.completed_pairs,convs=eng.completed_convs;
            const auto measured=synthetic::sample(ids,[&](const auto& p){return prefill(eng,p);},
                [&](uint32_t pos,int32_t token) {return int32_t(eng.step_batch({{0,pos,token}},true,nullptr,false).tokens.at(0));},
                [&](int32_t token){const auto& e=tok.eog();return std::find(e.begin(),e.end(),token)!=e.end();},millis);
            std::printf("VJ_TG_SAMPLE {\"arm\":\"%s\",\"ctx\":%u,\"rep\":%d,\"prompt_tokens\":%u,\"generated_tokens\":48,"
                "\"prompt_sha256\":\"%s\",\"output_sha256\":\"%s\",\"prefill_ms\":%.6f,\"decode_ms\":%.6f,\"wall_ms\":%.6f,"
                "\"head_calls\":%llu,\"pair_calls\":%llu,\"conv_calls\":%llu,\"cache_hits\":0,\"draft_tokens\":0,\"chats\":1,\"raw\":1}\n",
                a.arm_name.c_str(),a.ctx,rep,a.ctx,prompt_sha.c_str(),measured.output_sha.c_str(),
                measured.prefill_ms,measured.decode_ms,measured.wall_ms,(unsigned long long)(eng.completed_heads-heads),
                (unsigned long long)(eng.completed_pairs-pairs),(unsigned long long)(eng.completed_convs-convs));
            std::fflush(stdout);
        }
        eng.drop_prepared();
    } catch(...) { sys.release(); throw; }
    if(!sys.release()) throw std::runtime_error("failed to drain the GPU queues; result invalid");
}
} // namespace
int main(int argc,char** argv){
    if(argc==2 && std::string_view(argv[1])=="--help"){std::puts(usage);return 0;}
    try {const auto a=parse(argc,argv); run(a);
        std::printf("VJ_TG_DONE {\"arm\":\"%s\",\"ctx\":%u,\"samples\":6}\n",a.arm_name.c_str(),a.ctx);
        return 0;
    } catch(const std::exception& e){std::fprintf(stderr,"fixed synthetic trial: %s\n",e.what());return 2;}
}

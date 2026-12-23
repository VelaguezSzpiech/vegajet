// SPDX-License-Identifier: AGPL-3.0-only
// Coordinator only except --dry. No prompt material or model bytes written.
#include "core/ds41_iq1m_kfd_backend.hpp"
#include "core/ds41_iq1m_prefill_engine.hpp"
#include "core/offload/ram_target.hpp"
#include "core/offload/ram_eviction.hpp"
#include "ram_t1_shapes.hpp"
#include "ram_t1_survey.hpp"
#include <chrono>
#include <cstdio>
#include <thread>
using namespace vegajet;
using namespace vegajet::ds41_iq1m;
namespace {
using Clock=std::chrono::steady_clock;
constexpr size_t reserve=900000000;
constexpr Sizes external{reserve,reserve,reserve};
constexpr unsigned vocab=129280;
bool compare(KfdTp3Backend& b,RamEngine& session,Ds41Iq1mPlan plan,T1Input& text,
             unsigned length,unsigned pause,std::string& err) {
    AdoptedImage image;
    if (!session.get() || !transfer_target(session,std::move(plan),image)) return false;
    Ds41Iq1mEngine e(b,*session.get());
    if (!e.adopt_preloaded(std::move(image),nullptr,&err)) return false;
    std::vector<uint8_t> visits(length),snapshot,after;
    e.set_engram_provider([&](uint32_t l,int32_t token,uint32_t pos,std::vector<float>& values,std::string*) {
        if (pos>=length || text.ids[pos]!=token || (l!=1 && l!=14) || visits[pos]!=(l==14)) return false;
        auto first=text.rows.begin()+((l==14?text.ids.size():0)+pos)*6144;
        values.assign(first,first+6144);++visits[pos];return true;
    });
    std::vector<int32_t> selectors(size_t(length)*8*512);
    std::vector<float> logits,ref(size_t(length)*vocab);
    double nll=0;
    for (unsigned pass=0;pass<2;pass++) {
        e.reset_sequence();
        std::fill(visits.begin(),visits.end(),0);
        unsigned seen=0;
        auto emit=[&](unsigned pos,const std::vector<float>& v) {
            if (v.size()!=vocab || pos!=seen++ || pos>=length) return false;
            auto* p=ref.data()+size_t(pos)*vocab;
            if (!pass) {
                if (!std::all_of(v.begin(),v.end(),[](float x){return std::isfinite(x);})) return false;
                std::copy_n(v.data(),vocab,p);
            } else if (std::memcmp(p,v.data(),4*vocab)) {
                std::fprintf(stderr,"FAIL logits at pos=%u\n",pos);return false;
            }
            return true;
        };
        PrefillEngine::Times times;
        auto st=e.tier_stats();
        double us=0;
        unsigned next_pause=448;
        for (unsigned pos=0;pos<length;) {
            if (pause && ((pass && !pos) || pos>=next_pause)) {
                std::this_thread::sleep_for(std::chrono::seconds(pause));
                next_pause=pos+448;
            }
            // Return to ordinary M1 for the last row to verify the cursor.
            const unsigned n=pass && pos+1<length ? std::min(64u,length-1-pos) : 1;
            auto* expected=selectors.data()+size_t(pos)*8*512;
            auto begin=Clock::now();
            if (pass && pos+1<length) {
                if (!PrefillEngine::step(e,b,session.image,text.ids.data()+pos,pos,n,true,emit,err,expected,&times)) return false;
            } else {
                if (!e.forward_m1(text.ids[pos],pos,logits,nullptr,&err) || !emit(pos,logits)) return false;
                for (unsigned l:PrefillKfd::Index::layers) {
                    auto* picks=e.csa_selected_indices(l);
                    if (!picks || picks->size()!=512) return false;
                    if (pass) {
                        if (!std::equal(picks->begin(),picks->end(),expected)) return false;
                    } else std::copy_n(picks->data(),512,expected);
                    expected+=512;
                }
            }
            us+=std::chrono::duration<double,std::micro>(Clock::now()-begin).count();
            if (us>240e6 || e.seq_pos()!=pos+n) return false;
            pos+=n;
            if (!(pos%128) || pos==length) std::fprintf(stderr,"MEASURED %s %u rows %.2f ms/input incl checks\n",
                pass?"prefill":"M1",pos,us/1000/pos);
        }
        if (seen!=length || !std::all_of(visits.begin(),visits.end(),[](unsigned n){return n==2;}) ||
            !PrefillEngine::snapshot(e,b,pass?after:snapshot) || (pass && after!=snapshot)) {
            std::fprintf(stderr,"FAIL KV/key/window bytes or Engram visits pass=%u\n",pass);return false;
        }
        if (pass) {
            double d=length-1;
            std::fprintf(stderr,"MEASURED tile us/input (excl resumed M1 and setup) prepare=%.1f index=%.1f "
                         "attention=%.1f router=%.1f ffn=%.1f post=%.1f head=%.1f\n",times.prepare/d,times.index/d,
                         times.attention/d,times.router/d,times.ffn/d,times.post/d,times.head/d);
        }
        auto end=e.tier_stats();
        std::fprintf(stderr,"MEASURED %s rows=%u us/input=%.2f copies=%llu bytes=%llu kv_checked=%zu\n",
            pass?"tile":"M1",length,us/length,(unsigned long long)(end.copies-st.copies),
            (unsigned long long)(end.bytes-st.bytes),snapshot.size());
    }
    for (unsigned i=0;i+1<length;i++) {
        auto* p=ref.data()+size_t(i)*vocab;
        double mx=*std::max_element(p,p+vocab),z=0;
        for (unsigned j=0;j<vocab;j++) z+=std::exp(double(p[j])-mx);
        nll+=mx+std::log(z)-p[text.ids[i+1]];
    }
    std::fprintf(stderr,"MEASURED equal logits and index every row; next-token loss %.12f nats over %u\n",
                 nll/(length-1),length-1);
    return true;
}
}
int main(int argc,char** argv) {
    if (argc!=7 || (std::strcmp(argv[1],"--dry") && std::strcmp(argv[1],"--compare"))) {
        std::fprintf(stderr,"usage: iq_prefill_decode --dry|--compare SHARD1 PLACEMENT MODULES T1_INPUT N\n");return 2;
    }
    char* tail=nullptr;
    unsigned long requested=std::strtoul(argv[6],&tail,10);
    T1Input input;
    if (*tail || requested<8 || requested>2000 || !input.open(argv[5],4096) || requested>input.ids.size() ||
        !std::filesystem::is_regular_file(std::filesystem::path(argv[4])/"SHA256SUMS")) return 2;
    const auto hc8=std::filesystem::path(argv[4])/"vj_ds41_iq1m_prefill_hc8.hsaco";
    if (PrefillKfd::Sites::hc8_enabled()) {
        const char* sites=std::getenv("VJ_IQ_SITES");
        const char* lean=std::getenv("VJ_IQ_PREFILL_LEAN");
        if (!sites || (std::strcmp(sites,"1") && std::strcmp(sites,"hc")) || !lean ||
            std::strcmp(lean,"1") || !std::filesystem::is_regular_file(hc8)) {
            std::fprintf(stderr,"missing prefill HC8 object or grouped lean sites\n");return 2;
        }
    }
    const auto q5x4=std::filesystem::path(argv[4])/"vj_ds41_iq1m_prefill_q5x4.hsaco";
    if (PrefillChain::q5x4_enabled() && !std::filesystem::is_regular_file(q5x4)) {
        std::fprintf(stderr,"missing prefill Q5x4 object\n");return 2;
    }
    const auto pair=std::filesystem::path(argv[4])/"vj_ds41_iq1m_prefill_pair.hsaco";
    if (PrefillEngine::pair_enabled() && !std::filesystem::is_regular_file(pair)) {
        std::fprintf(stderr,"missing prefill pair object\n");return 2;
    }
    Ds41Iq1mPlan plan;
    size_t arena=0;
    std::string err;
    {
        GgufShardSet g;
        RamImage image;
        PlanOptions opt; opt.placement_path=argv[3];
        if (!verified_open(g,argv[2],err) || !t1_shapes(g,err) || !image.build(g,argv[3],external) ||
            !build_plan(g,opt,plan,&err) || plan.resident_mask!=image.permanent || plan.meta.vocab_size!=vocab) {
            std::fprintf(stderr,"refused before KFD: %s\n",err.c_str());return 1;
        }
        arena=align_up(*std::max_element(image.slab.begin(),image.slab.end()),2<<20);
        std::fprintf(stderr,"DERIVED rows=%lu %s arena=%zu\n",requested,plan.summary().c_str(),arena);
        if (arena+reserve>RamImage::limit) return 1;
        if (!std::strcmp(argv[1],"--dry")) return 0;
        if (!ram::host_room(image.plan.registered_bytes+image.cpu+(3ull<<30))) return 1;
    }
    const char* pause=std::getenv("VJ_IQ_PAUSE_SEC");
    int seconds=pause?std::atoi(pause):0;
    if (seconds<0 || seconds>300 || (requested>448 && seconds<45)) return 2;
    auto before=kfd::Device::release_refusal_count();
    kfd::Device dev;
    bool ok=dev.prepare_compute(double(arena)/(1ull<<30),64,&err) && dev.num_gpus()==3;
    if (ok) {
        RamEngine session(dev);
        KfdTp3Backend b(dev); b.set_fp32_act_ref(true);
        bool active=session.start(argv[2],argv[3],external,err) && dev.activate_compute_ranks(3,&err);
        KfdTp3Backend::KvPlanes compressed{};
        std::array<uint64_t,4> planes{};
        IndexState::Replicas peers{};
        if (active) for (unsigned r=0;r<3;r++) for (auto p:session.image.planes[r]) {
            int i=IndexState::source(p.source);
            if (i<0 || p.source>20 || (p.stride!=68 && p.stride!=288) ||
                p.bytes!=p.stride*(IndexState::limit/(i==3?1:2))) {ok=false;break;}
            auto& target=p.stride==288?compressed[r]:(r?peers[r-1]:planes);
            if (target[i]) {ok=false;break;}
            target[i]=session.base[r]+p.offset;
        }
        if (active && PrefillKfd::Sites::hc8_enabled())
            ok=ok && dev.load_hsaco(0,hc8.string(),&err) && dev.get_kernel(0,"vj_ds41_iq1m_prefill_hc8");
        if (active && PrefillChain::q5x4_enabled()) for (unsigned r=0;r<3 && ok;r++)
            ok=dev.load_hsaco(r,q5x4.string(),&err) && dev.get_kernel(r,"vj_ds41_iq1m_prefill_q5x4");
        if (active && PrefillEngine::pair_enabled()) for (unsigned r=0;r<3 && ok;r++)
            ok=dev.load_hsaco(r,pair.string(),&err) && dev.get_kernel(r,"vj_ds41_iq1m_prefill_pair");
        constexpr auto mode=ComputeBackend::CsaMode::device;
        ok=ok && active && b.init(argv[4],5120,&err) && b.enable_csa(argv[4],mode,&err) && b.enable_csa_planes() &&
            b.enable_hc(argv[4],mode,&err) && b.enable_index(argv[4],mode,planes,&err,&peers) &&
            b.enable_compact(argv[4],&err,true) && b.enable_radix(argv[4],&err) && b.enable_kv(compressed) &&
            b.enable_chain(argv[4],&err) && b.enable_ffn_chain() && b.enable_input_chain() &&
            compare(b,session,std::move(plan),input,unsigned(requested),unsigned(seconds),err);
        if (active) for (unsigned r=0;r<3;r++) ok=b.sync_rank(r) && ok;
        ok=session.close() && ok;
    }
    ok=ram::check_eviction() && ok;
    dev.shutdown();ok=dev.teardown_verified(before) && ok;
    std::fprintf(stderr,"prefill comparison %s %s\n",ok?"PASS":"FAIL",err.c_str());return !ok;
}

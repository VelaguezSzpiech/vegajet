// SPDX-License-Identifier: AGPL-3.0-only
// Coordinator only. --dry never constructs a Device. The input fixture contains
// public token IDs and their exact 1214 Engram rows, NOT reference hidden states.
#include "core/offload/ram_target.hpp"
#include "core/offload/ram_eviction.hpp"
#include "ram_t1_shapes.hpp"
#include "ram_t1_trace.hpp"
#include "ram_t1_survey.hpp"
#include <thread>
#include <cmath>
#include "core/ds41_iq1m_kfd_backend.hpp"
#include <filesystem>
#include <functional>
using namespace vegajet;
using namespace vegajet::ds41_iq1m;
namespace fs=std::filesystem;
namespace {
constexpr size_t reserve=900000000;
constexpr Sizes external{reserve,reserve,reserve};

// Diagnostics are optional while the observer ABI is being integrated; the
// router tap below is mandatory, including on branches without HC dumps.
template<class Engine,class Fn> auto observer(Engine& e,Fn fn,int) -> decltype(e.set_layer_observer(fn),bool()) {
    e.set_layer_observer(fn); return true;
}
template<class Engine,class Fn> bool observer(Engine&,Fn,long) {return false;}

bool decode(kfd::Device& dev,KfdTp3Backend& backend,RamEngine& session,Ds41Iq1mPlan plan,
            T1Survey& data,unsigned count,const fs::path& out,bool timed,bool survey,bool paired,std::string& err) {
    AdoptedImage image;
    auto* tier=session.get();
    if (!tier || !backend.fp32_act_ref() || !transfer_target(session,std::move(plan),image)) return false;
    T1Trace tap(backend);
    tap.paired=paired;
    std::vector<std::vector<float>> check_logits;
    if (!tap.open(image,(out/"ffn.f32").string(),(timed||survey)?tier:nullptr)) return false;
    Ds41Iq1mEngine engine(tap,*tier);
    if (!engine.adopt_preloaded(std::move(image),nullptr,&err)) return false;
    using Clock=T1Clock::Clock;
    // Longer usage samples set their own limit; the default stays short.
    const char* limit=std::getenv("VJ_IQ_SURVEY_SEC");
    const int seconds=limit ? std::atoi(limit) : 50;
    if (seconds<10 || seconds>900) return false;
    auto deadline=Clock::now()+std::chrono::seconds(seconds);
    const char* mri_mode=std::getenv("VJ_IQ_MRI");
    const bool late=mri_mode && !std::strcmp(mri_mode,"long");
    auto* input=&data.text;
    unsigned observed=0;
    engine.set_engram_provider([&](uint32_t layer,int32_t token,uint32_t pos,std::vector<float>& values,std::string*){
        return input->gather(layer,token,pos,values);
    });
    std::ofstream hidden,logits(out/"logits.f32",std::ios::binary),ids(out/"ids");
    bool capturing=!timed && !survey;
    auto capture=[&](uint32_t layer,uint32_t pos,const float* h) {
        if (!capturing) return true;
        if (!h || layer!=observed%40 || pos!=observed/40 || !std::all_of(h,h+20480,[](float x){return std::isfinite(x);})) return false;
        ++observed;
        return bool(hidden.write(reinterpret_cast<const char*>(h),20480*4));
    };
    bool trace=false;
    unsigned step=0;
    std::ofstream segments;
    if (survey) segments.open(out/"segments");
    for (unsigned i=0;i<(survey?6u:1u);i++) {
        const bool domain=i>=2;
        const bool measure=timed || (survey && !i);
        capturing=!measure && !domain;
        const char* name=domain?data.names[i-2]:(measure?"time":"text");
        if (domain) input=&data.domain[i-2];
        if (const char* pause=std::getenv("VJ_IQ_PAUSE_SEC"); pause && domain) {
            // Cooling time between documents of a long sample, not measured.
            const auto rest=std::chrono::seconds(std::clamp(std::atoi(pause),0,60));
            std::this_thread::sleep_for(rest); deadline+=rest;
        }
        input->seen=0;
        if (i) {
            engine.reset_sequence();
            if (!tap.reset((out/"ffn.f32").string(),capturing?nullptr:tier)) return false;
        }
        if (capturing) {
            if (!tap.record_delta((out/"delta.f32").string()) ||
                !engine.record_routes_to((out/(survey?"all.trace":"trace")).string())) return false;
            trace=observer(engine,capture,0);
            if (trace) hidden.open(out/"hc.f32",std::ios::binary);
        }
        std::ofstream timing;
        if (!capturing) timing.open(out/(domain?std::string(name)+".tsv":"layers.tsv"));
        auto now=Clock::now();
        auto stop=domain?now+(deadline-now)/(6-i):deadline;
        unsigned start=step;
        // Late MRI is a separate time-only diagnostic. Positions 1000..1007
        // include stamp overhead and must not enter clean throughput numbers.
        const bool profile=late || (paired && capturing && backend.chain_mode()!=ComputeBackend::CsaMode::host &&
                                   mri_mode && !std::strcmp(mri_mode,"1"));
        std::ofstream mri;
        if (profile) {
            mri.open(out/"mri.tsv");
            if (!(mri<<"pos rank layer op ticks us_including_stamp\n")) return false;
        }
        for (unsigned pos=0;pos<(domain?input->ids.size():count);pos++) {
            if (survey && Clock::now()>=stop) {
                if (!domain || pos<8) return false;
                break;
            }
            // Also rest inside a long document: the first card reaches its limit in about 100 s.
            if (domain && pos && pos%500==0) if (const char* pause=std::getenv("VJ_IQ_PAUSE_SEC")) {
                const auto rest=std::chrono::seconds(std::clamp(std::atoi(pause),0,60)/2);
                std::this_thread::sleep_for(rest); stop+=rest; deadline+=rest;
            }
            std::vector<float> scores;
            StepMetrics stats;
            if (dev.drain_requested() || !session.reserve_context(pos+1) || !ram::host_room(0)) return false;
            tap.prefix={};
            const bool sample=profile && (!late || pos>=1000);
            if (late && Clock::now()>=deadline) return false;
            if (sample && !backend.start_mri()) return false;
            if (!capturing) tap.clock.begin(tier->stats());
            if (!engine.forward_m1(input->ids[pos],pos,scores,&stats,&err)) return false;
            auto end=Clock::now();
            if (sample && !backend.finish_mri(mri,pos)) return false;
            if ((!capturing && !tap.clock.save(timing,pos,end)) || !session.get() || stats.step!=step ||
                !tap.step(pos+1) || scores.size()!=129280 || input->seen!=2*(pos+1) || (capturing && trace && observed!=40*(pos+1)) ||
                !std::all_of(scores.begin(),scores.end(),[](float x){return std::isfinite(x);})) return false;
            if (paired && !domain) {
                if (!i) check_logits.push_back(scores);
                else if (pos>=check_logits.size() || check_logits[pos]!=scores) {
                    err="paired capture logits diverged at pos "+std::to_string(pos); return false;
                }
            }
            if (tap.csa_mode()!=ComputeBackend::CsaMode::host)
                std::fprintf(stderr,"MEASURED prefix phase=%s pos=%u checked=%d csa_us=%.3f hc_pre_us=%.3f key_us=%.3f select_us=%.3f\n",
                    name,pos,int(tap.csa_mode()==ComputeBackend::CsaMode::check),tap.prefix.csa*.001,tap.prefix.hc*.001,
                    tap.prefix.publish*.001,tap.prefix.select*.001);
            if (tap.prefix.sites)
                std::fprintf(stderr,"MEASURED handoff phase=%s pos=%u sites=%u host_gap_us=%.3f\n",
                             name,pos,tap.prefix.sites,tap.prefix.gap*.001);
            if (!domain && (!survey || capturing) && (!late || sample)) {
                ids<<input->ids[pos]<<'\n';
                if (!ids || !logits.write(reinterpret_cast<const char*>(scores.data()),4*scores.size())) return false;
            }
            std::fprintf(stderr,"MEASURED T1 phase=%s pos=%u forward_us=%.3f timed=%d greedy=%td requests=%llu bytes=%llu wait_ns=%llu\n",name,pos,stats.wall_ms*1000,int(measure),
                std::max_element(scores.begin(),scores.end())-scores.begin(),(unsigned long long)stats.tier_requests_delta,
                (unsigned long long)stats.tier_bytes_delta,(unsigned long long)stats.tier_wait_ns_delta);
            if (domain && pos+1<input->ids.size()) {
                // Quality of this path on real text, comparable between placements.
                float top=-INFINITY,second=-INFINITY;
                double sum=0;
                for (float x:scores) { if (x>top) { second=top; top=x; } else if (x>second) second=x; }
                for (float x:scores) sum+=std::exp(double(x)-top);
                std::fprintf(stderr,"MEASURED quality phase=%s pos=%u nll=%.6f margin=%.5f\n",
                             name,pos,std::log(sum)+top-scores[input->ids[pos+1]],top-second);
            }
            ++step;
        }
        if (profile) { mri.close(); if (!mri.good()) return false; }
        if (!capturing) timing.close();
        if (!timing.good()) return false;
        if (survey) segments<<name<<' '<<start<<' '<<step-start<<'\n';
    }
    if (survey) segments.close();
    if (trace) hidden.close();
    ids.close(); logits.close();
    return tap.close() && segments.good() && (!trace || hidden.good()) && ids.good() && logits.good() && engine.save_route_counts((out/"counts").string());
}
}
int main(int argc,char** argv) {
    if ((argc!=8 && argc!=9) || (std::strcmp(argv[1],"--dry") && std::strcmp(argv[1],"--iq1m-ram"))) {
        std::fprintf(stderr,"usage: ram_t1_decode --dry|--iq1m-ram SHARD1 PLACEMENT MODULES INPUT NEW_DOMAIN_DIR 1|all|time|survey [csa-check|csa|both-check|both|index-check|index|kv-check|kv|kv-paired|chain|chain-check|chain-paired|ffn|ffn-paired|inputs|inputs-paired|both22|both22-paired|peer|peer-paired|layer|layer-paired]\n"); return 2;
    }
    auto mode=ComputeBackend::CsaMode::host;
    bool both=false,idx=false,kv=false;
    const bool layer=argc==9 && (!std::strcmp(argv[8],"layer") || !std::strcmp(argv[8],"layer-paired"));
    const bool peer=argc==9 && (layer || !std::strcmp(argv[8],"peer") || !std::strcmp(argv[8],"peer-paired"));
    if (peer && !fs::is_regular_file(fs::path(argv[4])/"vj_ds41_iq1m_peer_post.hsaco")) return 2;
    auto layer_default=[layer](const char* name) {
        const char* value=std::getenv(name);
        if (!value) return int(layer);
        if (!std::strcmp(value,"0")) return 0;
        return layer && !std::strcmp(value,"1") ? 1 : -1;
    };
    const int split=layer_default("VJ_IQ_PLANES");
    if (split<0) return 2;
    if (split) std::fprintf(stderr,"Four CSA groups per head from 128 compressed picks\n");
    const int stage=layer_default("VJ_IQ_STAGE");
    if (stage<0) return 2;
    if (stage) std::fprintf(stderr,"HC direct stage reuse enabled\n");
    // Disabling an upstream pass disables its dependents unless explicitly
    // requested, in which case reject the inconsistent configuration.
    auto index_default=[&](const char* name,bool parent) {
        return std::getenv(name) ? layer_default(name) : int(parent);
    };
    const int compact=layer_default("VJ_IQ_COMPACT");
    const int radix=index_default("VJ_IQ_RADIX",compact);
    const int distributed=index_default("VJ_IQ_INDEX_TP",radix);
    if (distributed<0 || distributed>radix || radix>compact ||
        (compact && !fs::is_regular_file(fs::path(argv[4])/"vj_ds41_iq1m_compact.hsaco")) ||
        (radix && !fs::is_regular_file(fs::path(argv[4])/"vj_ds41_iq1m_radix.hsaco"))) return 2;
    const int direct=index_default("VJ_IQ_LIST",false);
    if (direct<0 || direct>radix) return 2;
    if (layer) std::fprintf(stderr,"Index compact=%d radix=%d tp=%d direct=%d\n",compact,radix,distributed,direct);
    const char* prepare=std::getenv("VJ_IQ_PREPARE");
    if (prepare && (!layer || std::strcmp(prepare,"1") ||
                    !fs::is_regular_file(fs::path(argv[4])/"vj_ds41_iq1m_prepare.hsaco"))) return 2;
    if (prepare) std::fprintf(stderr,"Device QA/window preparation enabled\n");
    const char* carry=std::getenv("VJ_IQ_CARRY");
    if (carry && (!peer || std::strcmp(carry,"1"))) return 2;
    if (carry) std::fprintf(stderr,"HC resident carry enabled (verify all consumed edges)\n");
    const bool combined=argc==9 && (layer || !std::strcmp(argv[8],"both22") || !std::strcmp(argv[8],"both22-paired"));
    const bool inputs=argc==9 && (combined || !std::strcmp(argv[8],"inputs") || !std::strcmp(argv[8],"inputs-paired"));
    const bool joined=argc==9 && (combined || !std::strcmp(argv[8],"ffn") || !std::strcmp(argv[8],"ffn-paired"));
    const bool chain=argc==9 && (peer || inputs || joined || !std::strcmp(argv[8],"chain") || !std::strcmp(argv[8],"chain-check") || !std::strcmp(argv[8],"chain-paired"));
    const bool paired=argc==9 && (!std::strcmp(argv[8],"peer-paired") || !std::strcmp(argv[8],"layer-paired") ||
                                !std::strcmp(argv[8],"inputs-paired") || !std::strcmp(argv[8],"both22-paired") || !std::strcmp(argv[8],"ffn-paired") || !std::strcmp(argv[8],"kv-paired") || !std::strcmp(argv[8],"chain-paired"));
    if (paired && std::strcmp(argv[7],"survey")) return 2;
    if (argc==9) {
        kv=chain || paired || !std::strcmp(argv[8],"kv-check") || !std::strcmp(argv[8],"kv");
        idx=kv || !std::strcmp(argv[8],"index-check") || !std::strcmp(argv[8],"index");
        if (idx && (!fs::is_regular_file(fs::path(argv[4])/"vj_ds41_ikey_mx4.hsaco") ||
                    !fs::is_regular_file(fs::path(argv[4])/"vj_ds41_iq1m_index.hsaco"))) return 2;
        both=idx || !std::strcmp(argv[8],"both-check") || !std::strcmp(argv[8],"both");
        if (both && !fs::is_regular_file(fs::path(argv[4])/"vj_ds41_hc_pre_v2.hsaco")) return 2;
        if (paired || !std::strcmp(argv[8],"chain-check") || !std::strcmp(argv[8],"csa-check") || !std::strcmp(argv[8],"both-check") || !std::strcmp(argv[8],"index-check") || !std::strcmp(argv[8],"kv-check")) mode=ComputeBackend::CsaMode::check;
        else if (!std::strcmp(argv[8],"csa") || both) mode=ComputeBackend::CsaMode::device;
        else return 2;
        if (!fs::is_regular_file(fs::path(argv[4])/"vj_ds41_iq1m_csa_f32.hsaco")) return 2;
    }
    T1Survey data;
    bool timed=!std::strcmp(argv[7],"time"),survey=!std::strcmp(argv[7],"survey");
    const char* mri=std::getenv("VJ_IQ_MRI");
    const bool late=mri && !std::strcmp(mri,"long");
    if (!(survey?data.open(argv[5]):data.text.open(argv[5],late?4096:16)) || (!survey && !timed && std::strcmp(argv[7],"1") && std::strcmp(argv[7],"all")) ||
        !fs::is_regular_file(fs::path(argv[4])/"SHA256SUMS") || fs::exists(argv[6])) return 2;
    unsigned count=std::strcmp(argv[7],"1")?data.text.ids.size():1;
    if (late) {
        if (!timed || !layer || paired || count<1008) return 2;
        count=1008;
        std::fprintf(stderr,"Long MRI diagnostic: stamps and logits only at 1000..1007; exclude from timing\n");
    }
    Ds41Iq1mPlan plan;
    std::string err;
    size_t arena=0;
    {
        GgufShardSet g;
        RamImage image;
        PlanOptions opt;
        opt.placement_path=argv[3];
        if (!verified_open(g,argv[2],err) || !t1_shapes(g,err) || !image.build(g,argv[3],external) || !build_plan(g,opt,plan,&err) ||
            plan.resident_mask!=image.permanent || plan.meta.vocab_size!=129280) {
            std::fprintf(stderr,"refused before KFD: %s\n",err.c_str()); return 1;
        }
        if (inputs) {
            unsigned paired_layers=0;
            for (unsigned l=0;l<40;++l) {
                HcInputs p;
                auto name="blk."+std::to_string(l)+".attn_";
                auto qa=name+"q_a.weight", kv_name=name+"kv.weight";
                // Synthetic non-null base for slab-relative offsets.
                for (const auto& d:image.dense) {
                    if (d.info.name==qa) p.weights[0]=4096+d.offset[0];
                    if (d.info.name==kv_name) p.weights[1]=4096+d.offset[0];
                }
                paired_layers+=p.contiguous_qa_kv();
            }
            std::fprintf(stderr,"DERIVED contiguous QA/KV layers=%u/40\n",paired_layers);
            if (paired_layers!=40) return 1;
        }
        arena=align_up(*std::max_element(image.slab.begin(),image.slab.end()),2<<20);
        std::fprintf(stderr,"DERIVED %s arena=%zu external_budget=%zu\n",plan.summary().c_str(),arena,reserve);
        if (arena+reserve>RamImage::limit) return 1;
        if (!std::strcmp(argv[1],"--dry")) return 0;
        if (!ram::host_room(image.plan.registered_bytes+image.cpu+(2ull<<30))) return 1;
    }
    if (!fs::create_directory(argv[6])) return 1;
    auto before=kfd::Device::release_refusal_count();
    kfd::Device dev;
    bool ok=dev.prepare_compute(double(arena)/(1ull<<30),64,&err) && dev.num_gpus()==3;
    if (ok) {
        RamEngine session(dev);
        KfdTp3Backend backend(dev);
        backend.set_fp32_act_ref(true);
        bool active=session.start(argv[2],argv[3],external,err) && dev.activate_compute_ranks(3,&err);
        std::array<uint64_t,4> planes{};
        IndexState::Replicas peers{};
        if (active && idx) for (unsigned r=0;r<(distributed?3u:1u);r++) {
            auto& target=r?peers[r-1]:planes;
            for (auto p:session.image.planes[r]) if (p.stride==68) {
                int i=IndexState::source(p.source);
                if (i<0 || p.source>20 || target[i] || p.bytes!=68ull*IndexState::limit/(i==3?1:2)) { ok=false; break; }
                target[i]=session.base[r]+p.offset;
            }
        }
        KfdTp3Backend::KvPlanes compressed{};
        if (active && kv) for (unsigned r=0;r<3;r++) for (auto p:session.image.planes[r]) if (p.stride==288) {
            int i=IndexState::source(p.source);
            if (i<0 || p.source>20 || compressed[r][i] || p.bytes!=288ull*IndexState::limit/(i==3?1:2)) { ok=false; break; }
            compressed[r][i]=session.base[r]+p.offset;
        }
        ok=ok && active && backend.init(argv[4],5120,&err) &&
            (argc==8 || backend.enable_csa(argv[4],mode,&err)) &&
            (!split || backend.enable_csa_planes()) &&
            (!both || backend.enable_hc(argv[4],mode,&err)) &&
            (!idx || backend.enable_index(argv[4],mode,planes,&err,distributed?&peers:nullptr)) &&
            (!compact || backend.enable_compact(argv[4],&err,direct)) &&
            (!radix || backend.enable_radix(argv[4],&err)) &&
            (!kv || backend.enable_kv(compressed)) &&
            (!chain || backend.enable_chain(argv[4],&err)) && (!joined || backend.enable_ffn_chain()) &&
            (!inputs || backend.enable_input_chain()) && (!peer || backend.enable_peer_post(argv[4],&err,carry!=nullptr)) &&
            (!stage || backend.enable_hc_stage()) &&
            (!prepare || backend.enable_prepare(argv[4],&err)) &&
            decode(dev,backend,session,std::move(plan),data,count,argv[6],timed,survey,paired,err);
        if (active) for (unsigned r=0;r<3;r++) ok=backend.sync_rank(r) && ok;
        ok=session.close() && ok;
    }
    ok=ram::check_eviction() && ok;
    dev.shutdown();
    ok=dev.teardown_verified(before) && ok;
    std::fprintf(stderr,"T1 capture %s (compare separately) %s\n",ok?"complete":"FAILED",err.c_str());
    return ok?0:1;
}

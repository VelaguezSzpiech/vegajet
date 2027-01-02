// SPDX-License-Identifier: AGPL-3.0-only
// Offline differential tests. Supply the pinned native tree as a system include.
#include "replay.hpp"
#include "draft_rows.hpp"
#include "suffix.hpp"
#include "confidence.hpp"
#include "shadow_kv.hpp"
#include "split_attention.hpp"
#include "partition_index.hpp"
#include "fallback.hpp"
#include <core/hy41_row_steps.hpp>
#include <core/hy41_draft_skip.hpp>
#include <core/hy41_draft.hpp>
#include <core/hy41_copy_draft.hpp>
#include <iostream>
#include <numeric>
#include <random>

namespace native=vegajet::hy41;
using namespace vegajet::hy41::trials;
static_assert(kLayers==native::kLayers && kPool==native::kPool && kMirrored==native::kMirrored &&
              kTopPools==native::kTopPools && kCards==native::kCards && kDraftLayers==native::draft::kLayers &&
              kMaxDrafts==native::draft::kMaxDrafts && kDraftBlock==native::draft::kBlock &&
              kLcRank==native::draft::kLcRank && native::kSpecRows==4 && native::draft::kDraftSlots==3);
static size_t checks;
#define CHECK(x) do { ++checks; if (!(x)) throw std::runtime_error(std::to_string(__LINE__)+": " #x); } while(false)
template<class F> void rejects(F f) {
    try { f(); } catch (const std::invalid_argument&) { CHECK(true); return; }
    CHECK(false);
}
void d03() {
    TrialFlags on; on.d03=true;
    BuiltPlan a,b;
    LaunchReplayCache cache(2);
    PlanShape sh;
    sh.per_layer_launches=14;
    for (unsigned i=0;i<8;i++) sh.addrs[i]=0x100000005ull*(i+1);
    std::vector<uint64_t> gen{1};
    auto verify=[&](uint32_t pos, bool hit) {
        PlanState st{pos, pos+7, pos+3, pos*2, pos*3};
        verify_plan({},cache,sh,st,gen,a);
        auto h=cache.stats().hits;
        verify_plan(on,cache,sh,st,gen,b);
        CHECK(a.calls==b.calls && a.checksum==b.checksum);
        CHECK(cache.stats().hits==h+hit);
    };
    for (unsigned rank=0;rank<3;rank++) for (unsigned w=1;w<=4;w++) {
        sh.rank=rank; sh.width=w;
        verify(2047,false);
        for (auto p:{3,4,63,64,511,512,1023,1024,190463,190464,655360,980143,1048572}) verify(p,true);
    }
    ++gen[0]; verify(17,false);
    sh.addrs[3]+=1ull<<32; verify(17,false);
    sh.layers--; verify(17,false);
    sh.slots=2; gen.push_back(4); verify(17,false);
    sh.active_mask=3; verify(17,false);
    CHECK(cache.stats().evictions && cache.entries()==2);
    rejects([&]{cache.prepare(sh,{}, {},b);});
    sh.width=8; rejects([&]{build_plan_fresh(sh,{},a);});
    MultiSlotDraftReplay dc(2);
    DraftBatchShape bs;
    DraftBatchState ds;
    auto draft=[&](bool hit) {
        ds.pos+=3; ++ds.tag;
        auto h=dc.stats().hits;
        draft_plan({},dc,bs,ds,a); draft_plan(on,dc,bs,ds,b);
        CHECK(a.calls==b.calls && a.checksum==b.checksum && dc.stats().hits==h+hit);
        for (auto& call:b.calls) CHECK(call.kernel_id<uint32_t(LaunchKind::Count) && call.args[6]==ds.bonus[call.args[2]]);
    };
    for (unsigned n:{1,2,4,8}) {
        bs.active_mask=(1u<<n)-1;
        for (unsigned i=0;i<n;++i) bs.slots[i]={true,i,1,4,0x100000001ull*(i+1)};
        draft(false); ++ds.bonus[n-1]; draft(true);
    }
    ++bs.slots[2].generation; draft(false);
    ++bs.slots[3].base_addr; draft(false);
    bs.slots[4].width=2; draft(false);
    ++bs.rank; draft(false);
    bs.slots[4].active=false; rejects([&]{dc.dispatch(bs,ds,b);});
    std::cout<<"verify hits="<<cache.stats().hits<<" draft hits="<<dc.stats().hits<<' ';
}
void d04() {
    DrafterLayout layout;
    CHECK(std::equal(layout.target_layers.begin(),layout.target_layers.end(),native::draft::kTargetLayer));
    TrialFlags on; on.d04=true;
    float c[7]={1,1,1,1,1,1,1};
    for (unsigned w=0;w<10;++w) {
        auto d=choose_rows(on,RowPolicy::FixedRows,w,c,7,{},layout);
        CHECK(d.valid==(w==1||w==2||w==4));
        if (d.valid) CHECK(d.rows==w && d.expected_commits==w);
    }
    layout.width_capacity=8;
    CHECK(decide_fixed_rows(c,7,8,{},layout).expected_commits==8);
    CHECK(!decide_fixed_rows(c,6,8,{},layout).valid);
    layout.target_layers[0]--;
    CHECK(!decide_fixed_rows(c,7,8,{},layout).valid);
    for (float a:{.1f,.79999995f,.8f,.9f,1.f}) for (float b:{.7f,.8f,.89f,1.f}) {
        c[0]=a; c[1]=b; c[2]=.91f;
        auto d=choose_rows({},RowPolicy::FixedRows,1,c,3,{},{});
        CHECK(d.valid && d.rows==native::rows_for(c,3,.8f));
        CHECK(std::abs(d.wall-(1+.25*d.rows+.4))<1e-10);
    }
    c[0]=NAN;
    CHECK(!decide_conf_limited(c,3,{},{}).valid && !decide_fixed_rows(nullptr,3,4,{},{}).valid);
}
void d05() {
    using Text=std::vector<uint32_t>;
    using Draft=std::array<uint32_t,7>;
    SuffixSession session;
    TrialFlags on; on.d05=true;
    Text text;
    size_t hits=0;
    auto check=[&]{
        Draft gold{},sam{},idx{};
        auto len=native::copy_drafts(text,7,gold.data());
        bool missed=false;
        CHECK(session.sam_lookup(7,sam.data(),missed)==len && missed==!len && sam==gold);
        CHECK(session.lookup({},text,7,idx.data())==len && idx==gold);
        hits+=len!=0;
    };
    Rng rng(345);
    for (unsigned alphabet:{1,2,7,512}) {
        text.clear(); session.reset_session();
        for (int i=0;i<3500;++i) {
            if (i%401==400) { text.resize(text.size()-17); CHECK(session.truncated(text.size())); }
            text.push_back(rng.uniform(alphabet)); CHECK(session.append_batch({text.back()})); check();
        }
    }
    // Older 17-token match vs newer 16-token match with a different continuation.
    text.clear(); session.reset_session();
    for (int first:{0,1,0}) {
        for (int j=first;j<17;++j) text.push_back(j);
        text.push_back(first?99:88);
    }
    text.pop_back(); CHECK(session.append_batch(text)); check();
    Text other(text.size(),42); Draft out{}; bool fallback=false;
    CHECK(session.lookup(on,other,7,out.data(),&fallback)==16 && fallback && out[0]==42);
    SuffixSession small(4);
    CHECK(!small.append_batch({1,2,2}) && small.overflow() && small.sam().states()<=4);
    CHECK(small.lookup(on,other,7,out.data(),&fallback)==16 && fallback);
    CHECK(small.truncated(1) && !small.overflow());
    for (std::string pattern:{"+line=1\n-line=0\n","{\"tool\":1}","one two three four "}) {
        text.clear(); session.reset_session();
        for (unsigned i=0;i<8192;i++) text.push_back(pattern[i%pattern.size()]);
        CHECK(session.append_batch(text)); check();
    }
    // Deep non-repetition plus a repeated final suffix, without a quadratic prefix sweep.
    session.reset_session(); text.resize(980144); std::iota(text.begin(),text.end(),0);
    CHECK(session.append_batch(text)); check();
    Text tail(text.begin()+42,text.begin()+65);
    text.insert(text.end(),tail.begin(),tail.end()); CHECK(session.append_batch(tail)); check();
    std::cout<<"copy hits="<<hits<<" last SAM bytes="<<session.sam().memory_bytes()<<' ';
}
void d06() {
    TrialFlags on; on.d06=true;
    for (unsigned seed=1;seed<=12;seed++) {
        auto m=D06Model::synthetic({9,37,3,.8f},seed);
        for (float x:{.2f,.8f,.9f,1.f}) for (float y:{.2f,.8f,.9f,1.f}) {
            std::vector<float> c{x,y,.92f};
            D06Result a,b;
            CHECK(!d06_run({},m,c,a) && d06_run(on,m,c,b) && a.valid && b.valid);
            auto n=native::draft::draft_slots_needed(c.data(),3,.8f);
            CHECK(a.active_slots==n && a.sequential_vocab_proj==n && a.batched_vocab_proj==1);
            if (x<.8f) {
                CHECK(b.early_raw_exit && !b.base_rows && !b.batched_vocab_proj && !b.sequential_vocab_proj && b.low_chain_steps==1);
                continue;
            }
            CHECK(b.active_slots==n && b.low_chain_steps==n && b.sequential_vocab_proj==n && b.batched_vocab_proj==1);
            uint32_t prev=0, tokens[3]; float scores[3];
            for (unsigned i=0;i<3;i++) {
                auto& slot=b.slots[i]; tokens[i]=slot.token; scores[i]=slot.confidence;
                if (i>=n) continue;
                // Independent scalar oracle: concatenate hidden and previous embedding.
                std::vector<float> pair(m.hidden.begin()+9*i,m.hidden.begin()+9*i+9);
                pair.insert(pair.end(),m.embed.begin()+9*prev,m.embed.begin()+9*prev+9);
                std::array<float,128> low;
                for (int k=0;k<128;k++) low[k]=std::inner_product(pair.begin(),pair.end(),m.down.begin()+18*k,0.f);
                for (int t=0;t<37;t++) {
                    float base=std::inner_product(pair.begin(),pair.begin()+9,m.vocab_w.begin()+9*t,0.f);
                    float logit=std::inner_product(low.begin(),low.end(),m.correction.begin()+128*t,base);
                    CHECK(same_bits(logit,slot.logits[t]) && same_bits(logit,a.slots[i].logits[t]));
                }
                prev=std::max_element(slot.logits.begin(),slot.logits.end())-slot.logits.begin();
                CHECK(prev==slot.token);
            }
            CHECK(native::draft::draft_slots_ok(tokens,scores,3,.8f));
        }
        CHECK(!d06_existing_skip(m,{1}).valid && !d06_first_slot_gate(m,{NAN,1,1}).valid);
        auto natural=d06_first_slot_gate(m);
        CHECK(natural.valid && natural.early_raw_exit==(d06_existing_skip(m).slots[0].confidence<.8f));
        std::fill(m.vocab_w.begin(),m.vocab_w.end(),0);
        std::fill(m.correction.begin(),m.correction.end(),0);
        CHECK(d06_first_slot_gate(m,{1,1,1}).slots.back().token==0);
    }
}
void d07() {
    ShadowConfig cfg; cfg.striped=cfg.enabled=true;
    ShadowKv cache(cfg);
    KVRow row{1,-0.f}, got{};
    for (unsigned p=kMirrored-4;p<kMirrored+24;p++) CHECK(cache.owner_of(0,p)==native::cache_owner(p));
    cache.write(0,kMirrored,row,1);
    for (unsigned c:{1,2}) {
        CHECK(cache.read(c,0,kMirrored,got)==3);
        CHECK(cache.read(c,0,kMirrored,got)==2 && std::memcmp(&row,&got,sizeof row)==0);
    }
    CHECK(cache.shadow_bytes()==2*cfg.row_bytes);
    row[0]=2; cache.write(0,kMirrored,row,1);
    CHECK(cache.stats().write_invalidations==2 && !cache.shadow_bytes());
    CHECK(cache.read(1,0,kMirrored,got)==3 && got[0]==2);
    cache.rollback_to(kMirrored,2);
    CHECK(cache.read(1,0,kMirrored,got)==UINT32_MAX && !cache.shadow_bytes());
    using K=ShadowTraceOp::Kind;
    std::vector<ShadowTraceOp> ops{{K::Write,0,0,kMirrored,row,3}};
    for(int i=0;i<10;i++) ops.push_back({K::Read,1,0,kMirrored});
    CHECK(!run_shadow_trace(ops,{}).direct.remote_reads);
    auto r=run_shadow_trace(ops,cfg);
    CHECK(!r.decision.enable_shadow && r.direct.remote_fetches==10 && r.shadow.shadow_hits==9);
    cfg.trace_wall_ns=50000;
    auto decision=run_shadow_trace(ops,cfg).decision;
    TrialFlags on; on.d07=true;
    CHECK(decision.enable_shadow && shadow_config(on,cfg,decision).enabled && !shadow_config({},cfg,decision).enabled);
    cfg.shadow_write_cost=50000; CHECK(run_shadow_trace(ops,cfg).peer_wait_saved_ns<0);
}
void d08() {
    constexpr int D=17,N=89;
    std::vector<float> q(D), k(D*N), v(D*N), out;
    Rng rng(41);
    for(auto* a:{&q,&k,&v}) for(float& x:*a) x=rng.signed_f32();
    std::vector<uint32_t> ids(N);
    std::iota(ids.rbegin(),ids.rend(),0);
    TrialFlags on; on.d08=true;
    CHECK(attention_trial({},q,ids,k,v,7,.4f).splits==1);
    size_t diffs=0;
    for (unsigned s:{1,2,3,7,128}) {
        auto c=attention_trial(on,q,ids,k,v,s,.4f);
        CHECK(c.logits_identical && c.finite_output && c.finite_normalizer && c.max_abs_diff<1e-5);
        CHECK(c.empty_splits==(s>N?s-N:0) && (s!=1 || c.strict_target_ok));
        diffs+=c.value_bit_diffs;
        attn_split_k(q.data(),ids,k.data(),v.data(),D,s,out,nullptr,nullptr,nullptr,nullptr,.4f);
        std::vector<double> acc(D);
        double denom=std::exp(.4);
        for(auto id:ids) {
            double dot=0;
            for(int j=0;j<D;j++) dot+=double(q[j])*k[id*D+j];
            double w=std::exp(dot/std::sqrt(double(D))); denom+=w;
            for(int j=0;j<D;j++) acc[j]+=w*v[id*D+j];
        }
        for(int j=0;j<D;j++) CHECK(std::abs(acc[j]/denom-out[j])<1e-6);
    }
    CHECK(diffs>0);
    std::vector<float> mask(N,-INFINITY);
    CHECK(compare_split_attention(q,ids,k,v,D,7,mask).strict_target_ok);
    CHECK(compare_split_attention(q,{},k,v,D,7).empty_splits==7);
    rejects([&]{compare_split_attention(q,{N},k,v,D,7);});
    rejects([&]{compare_split_attention(q,ids,k,v,D,0);});
    mask.pop_back(); rejects([&]{compare_split_attention(q,ids,k,v,D,7,mask);});
    FusedProjConfig f; f.in_dim=D; f.seg_rows={3,67,19};
    std::vector<std::vector<float>> w;
    size_t at=0;
    for(auto n:f.seg_rows) { w.emplace_back(k.begin()+at,k.begin()+at+n*D); at+=n*D; }
    auto p=run_fused_projection(f,q,w,N);
    CHECK(p.outputs_bit_identical && p.output_values==N && p.draft_token_matches==1 && p.separate.workgroups==4 && p.fused.workgroups==2);
    w.back().pop_back(); CHECK(!run_fused_projection(f,q,w).outputs_bit_identical);
    f.tile_rows=0; CHECK(!run_fused_projection(f,q,w).outputs_bit_identical);
    std::cout<<"split value bit differences="<<diffs<<" (X only) ";
}
void d09() {
    TrialFlags flags; flags.d09=true;
    std::mt19937 rng(44);
    for (unsigned n:{0,1,2,7,511,512,513,8191,65537}) {
        std::vector<float> x(n);
        for (auto& a:x) a=int(rng()%13)-6;
        if (n>1) x[0]=-0.f,x[1]=0.f;
        std::vector<unsigned> order(n); std::iota(order.begin(),order.end(),0);
        std::stable_sort(order.begin(),order.end(),[&](auto a,auto b){
            if (x[a]==x[b]) return !std::signbit(x[a]) && std::signbit(x[b]);
            return x[a]>x[b];
        });
        for (auto plan:{PartitionPlan::contiguous(n,3),PartitionPlan::striped(n,3),PartitionPlan::contiguous(n,3,1,93)}) {
            for(auto& part:plan.ranks) std::shuffle(part.begin(),part.end(),rng);
            for(unsigned k:{0,1,512,1024}) {
                auto a=index_search_partitioned(x,k,plan,{});
                CHECK(a.valid && a.scanned==n && a.top.size()==std::min(n,k));
                for (size_t i=0;i<a.top.size();i++) CHECK(a.top[i].pos==order[i] && same_bits(a.top[i].score,x[order[i]]));
                CHECK(a.top==index_search_reference(x,k).top);
            }
            CHECK(d09_search(flags,x,512,plan).used_occupancy_fallback);
        }
    }
    CHECK(index_search_partitioned({-0.f,+0.f},1,PartitionPlan::striped(2,3),{}).top.front().pos==1);
    auto plan=PartitionPlan::striped(9,3);
    D09Config offline; offline.require_occupancy=false;
    CHECK(d09_search(flags,std::vector<float>(9),3,plan,offline).partitioned);
    std::vector<float> ties(9,1);
    CHECK(index_search_partitioned(ties,3,plan,{}).top.back().pos==2);
    plan.ranks[1][0]=0; CHECK(!index_search_partitioned(ties,3,plan,{}).valid);
    plan.ranks[1][0]=9; CHECK(!index_search_partitioned(ties,3,plan,{}).valid);
    plan.ranks[1].clear(); CHECK(!index_search_partitioned(ties,3,plan,{}).valid);
    CHECK(!index_search_reference({INFINITY},1).valid);
    std::vector<float> deep(980144/kPool);
    for (auto& x:deep) x=float(rng()%2048);
    auto stripes=PartitionPlan::striped(deep.size(),3);
    Stopwatch timer;
    auto part=index_search_partitioned(deep,kTopPools,stripes,{});
    const double cpu_us=timer.us();
    CHECK(part.top==index_search_reference(deep,kTopPools).top);
    std::cout<<"deep scanned="<<part.scanned<<" scratch="<<part.scratch_bytes<<' ';
    std::clog<<"D09 single CPU partition+merge diagnostic us="<<cpu_us<<'\n';
}
void d10() {
    TrialFlags on; on.d10=true;
    FallbackParams p;
    for(unsigned depth:{8192,65536,200000,980144}) for(unsigned clients:{1,2,4,8}) {
        auto stream=make_fallback_stream({depth,clients,600,1234ull+depth+clients});
        auto a=run_d10({},stream,p), b=run_d10(on,stream,p);
        double cost=0, expected=0;
        for(auto& r:stream) {
            auto rows=native::rows_for(r.conf.data(),3,.8f);
            cost+=r.draft_ms+r.base_ms+rows*r.row_ms;
            double product=1; expected+=1;
            for(unsigned i=1;i<rows;i++) expected+=(product*=r.conf[i-1]);
        }
        CHECK(std::abs(a.total_cost_ms-cost)<1e-8 && std::abs(a.total_commits-expected)<1e-8 && a.draft_rounds==600);
        CHECK(b.raw_rounds+b.draft_rounds==600 && b.raw_rounds && b.probes && b.switches);
        CHECK(std::abs(b.controller_cost_ms-600*p.controller_cost_ms)<1e-9);
        std::cout<<"modeled depth="<<depth<<" streams="<<clients<<" fixed="<<a.tokens_per_ms<<" adaptive="<<b.tokens_per_ms<<" raw="<<b.raw_rounds<<" probes="<<b.probes<<'\n';
    }
    FallbackController ctl(p); bool sw=false,probe=false;
    for (unsigned i=0;i<p.min_dwell;i++) { CHECK(ctl.select(sw,probe) && !sw); ctl.observe(20,1,true); }
    CHECK(!ctl.select(sw,probe) && sw);
    p.ewma_alpha=NAN; rejects([&]{run_d10(on,{},p);});
}
int main() {
    std::cout<<std::unitbuf;
    unsigned id=0;
    for (auto fn:{d03,d04,d05,d06,d07,d08,d09,d10}) {
        auto trial=TrialId(id++);
        TrialFlags flags; flags.set(trial,true); CHECK(flags.enabled(trial));
        size_t before=checks; fn();
        std::cout<<trial_name(trial)<<" CPU PASS checks="<<checks-before<<'\n';
    }
}

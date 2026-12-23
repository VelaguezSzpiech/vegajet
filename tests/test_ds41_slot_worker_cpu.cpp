// SPDX-License-Identifier: AGPL-3.0-only
// Synthetic TP3 packet capture. No weights, device or kernel execution.
#include "core/dfly2_drafter.hpp"
#include "core/ds41_dump_hidden.hpp"
#include "core/ds41_dispatch_hot.hpp"
#include "core/vjlg_dump.hpp"
#include "core/vm_ds41_dispatch.hpp"
#include "core/ds41_slot_undo.hpp"
#include "core/vm_engine.hpp"
#include "core/quiesce.hpp"
#include "ops/kernels/vj_ds41_spec_abi.hpp"
#include "ops/kernels/vj_ds41_tail_abi.hpp"
#include <cstdio>
#include <cstdlib>
#include <future>
#include <cstring>
#include <unistd.h>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "%d: %s\n", __LINE__, #x); std::abort(); } } while (false)
namespace vegajet::vmengine {
namespace {
constexpr uint64_t ring = 0x100000, cmp = 0x200000, head = 0x300000;
constexpr uint64_t window_bytes = 128*528, cmp_bytes = 519*288;
constexpr uint64_t pitch = (cmp_bytes + 255) & ~uint64_t(255);
constexpr uint64_t chain = 0x400000, chain_undo = 0x600000;
template<class T> T get(const BatchDispatch& d, size_t off=0);
struct Capture final : MockBackend {
    Capture() : MockBackend(3, 1ull << 20u, [](const auto&) { return -1; }) {}
    std::array<std::vector<std::vector<BatchDispatch>>,3> passes;
    std::array<std::vector<BatchDispatch>,3> restores;
    // Model one position stamp per row in slot zero, in packet order.
    std::array<std::map<uint64_t,uint32_t>,3> stamps;
    std::array<unsigned,3> wrapped{};
    bool submit_batch_dispatches(uint32_t t, const std::vector<BatchDispatch>& ds, std::string*) override {
        auto& mem = stamps[t];
        CHECK(mem.at(chain + 7*528) == 135);
        for (const auto& d : ds) {
            const auto dst = get<uint64_t>(d);
            if (dst >= chain && dst < chain + window_bytes) mem[dst] = mem.at(get<uint64_t>(d,8));
        }
        CHECK(mem.at(chain + 6*528) == 6 && mem.at(chain + 7*528) == 7);
        ++wrapped[t];
        restores.at(t).insert(restores.at(t).end(), ds.begin(), ds.end());
        return true;
    }
    unsigned resets = 0, waits = 0;
    int bad = -1;
    bool fail = false;
    bool computes() const override { return true; }
    bool upload(uint32_t, uint64_t va, const void*, size_t bytes, std::string*) override {
        if (va >= ring && va < cmp && bytes == window_bytes) ++resets;
        return true;
    }
    bool download(uint32_t rank, void* dst, uint64_t va, size_t bytes, std::string*) override {
        std::memset(dst,0,bytes);
        if (va == head) for (size_t j=0; j<bytes/ds41rows::stride(true); ++j) {
            int32_t tok = rank == 2 && int(j) == bad ? -1 : int(j)+1;
            std::memcpy(static_cast<uint8_t*>(dst)+j*ds41rows::stride(true), &tok, 4);
        }
        return true;
    }
    bool wait(uint32_t, std::string*) override { ++waits; return true; }
    bool submit_batch_dispatches_verify(uint32_t t, const std::vector<BatchDispatch>& ds, std::string* why) override {
        if (fail && t == 1) { *why = "synthetic partial failure"; return false; }
        auto& mem = stamps[t];
        for (const auto& d : ds) {
            if (d.kernel_object == 99 && get<uint64_t>(d) >= chain_undo) {
                const auto src = get<uint64_t>(d,8);
                if (src < chain + window_bytes) mem[get<uint64_t>(d)] = mem.at(src);
            } else if (d.kernel_object == 4 && d.kernarg_bytes == sizeof(vjds41spec::AttnChainArgs)) {
                const auto a = get<vjds41spec::AttnChainArgs>(d).ring;
                if (a.ring_dst != chain) continue;
                if (a.start_pos == 134 && wrapped[t]) CHECK(mem.at(chain + 7*528) == 7);
                mem[chain + (a.start_pos % 128)*528] = a.start_pos;
            }
        }
        passes[t].push_back(ds);
        return true;
    }
};
template<class T> T get(const BatchDispatch& d, size_t off) {
    CHECK(off+sizeof(T)<=d.kernarg_bytes && d.kernarg_bytes<=sizeof d.kernarg);
    T v; std::memcpy(&v,d.kernarg+off,sizeof v); return v;
}
}
static void slot_dispatch_checks() {
    vmplan::TokenPlan plan;
    auto& l = plan.launches.emplace_back();
    RankState s;
    s.max_batch_slots = s.batch_M = 2;
    s.slot_stride_bytes = {{cmp,pitch}};
    s.prefix_kv_regions = {{cmp,cmp_bytes}};
    s.standalone_args = std::make_shared<std::vector<std::vector<uint8_t>>>(1);
    auto& sd = s.standalone.emplace_back();
    sd.launch = 0; sd.kernel_object = 1; sd.wg_x = sd.grid_x = 256;
    const auto pack = [&](const char* tag, const auto& a) {
        l.tag = tag;
        auto& bytes = s.standalone_args->front();
        bytes.resize(sd.kernarg_bytes = sizeof a);
        std::memcpy(bytes.data(), &a, sizeof a);
    };
    std::vector<vmling::VerifyStep> out;
    const auto expand = [&](unsigned m, unsigned sid) {
        std::string why;
        out.clear();
        bool ok = ds41hot::ds41_single_token_step(plan,s,0,0,m,9,&out,&why,false,sid);
        CHECK(ok ? out.size() == 1 : (out.empty() && !why.empty()));
        return ok;
    };
    vjds41tail::IdxTailArgs tail{};
    tail.ikey_src = cmp; tail.sel = 0x900000; tail.cand_mask = 0x910000; tail.flags = 1;
    ds41hot::register_selection_rows(s, 0, tail.sel, 2048, tail.cand_mask, 768);
    s.ds41_tok_state_va = {{tail.sel,0x920000},{tail.cand_mask,0x930000}};
    pack(vmds41::kTagCsaIndexTail, tail);
    // Reverse the slots: scratch follows packed row m, persistent keys follow sid.
    for (unsigned m : {0,1}) {
        CHECK(expand(m,1-m));
        vjds41tail::IdxTailArgs a{};
        CHECK(out.front().args.size() == sizeof a);
        std::memcpy(&a,out.front().args.data(),sizeof a);
        CHECK(a.sel == 0x920000 + m*2048 && a.cand_mask == 0x930000 + m*768);
        CHECK(a.ikey_src == cmp + (1-m)*pitch);
    }
    s.ds41_tok_state_va.erase(tail.cand_mask);
    CHECK(!expand(1,1));
    vjds41tail::IdxFrontArgs f{};
    f.x_qb = f.xs_qb = f.y_qb = f.x_hid = f.xs_hid = f.y_proj = f.y_ckv = f.y_cgate = s.values = 0x940000;
    f.w_qb = f.w_proj = f.w_ckv = f.w_cgate = f.scratch = s.values;
    s.values_bytes = 4; s.batch_values = 0x950000;
    s.ds41_verify_layout.launches = {{{s.values,4,0}}};
    pack(vmds41::kTagCsaIndexFront, f);
    CHECK(expand(1,1));
    std::memcpy(&f,out.front().args.data(),sizeof f);
    for (auto v : {f.x_qb,f.xs_qb,f.y_qb,f.x_hid,f.xs_hid,f.y_proj,f.y_ckv,f.y_cgate}) CHECK(v == s.batch_values+4);
    for (auto v : {f.w_qb,f.w_proj,f.w_ckv,f.w_cgate,f.scratch}) CHECK(v == s.values);
    for (unsigned kind : {0,1,2,4}) {
        s.pos_patches = {{0,sizeof(f)-3,kind,2}};
        CHECK(!expand(1,1));
        s.pos_patches.front().offset = sizeof(f)-4;
        CHECK(expand(1,1));
        uint32_t v;
        std::memcpy(&v,out.front().args.data()+sizeof(f)-4,4);
        CHECK(v == (kind == 0 ? 9u : kind == 1 ? 5u : kind == 2 ? 8u : 11u));
    }
    s.pos_patches.clear();
    vjds41spec::HeadRescoreArgs h{};
    pack(vmds41::kTagHead,h); l.attrs["head_q2_screen"] = 1;
    CHECK(!expand(1,1));
    s.batch_toks_va = head;
    CHECK(expand(1,1));
    std::memcpy(&h,out.front().args.data(),sizeof h);
    CHECK(h.out_pairs == head+8);

    using ds41slots::Writer;
    ds41rows::CircularWrite w;
    for (auto tag : {vmds41::kTagCsaPool,vmds41::kTagCsaIndexTail,"kv_comp_fused"}) {
        l.tag = tag; l.attrs = {{"has_pool",1}};
        CHECK(ds41slots::circular_writer(l,true,&w) == Writer::Invalid);
        l.attrs["ratio"] = 2;
        if (l.tag == vmds41::kTagCsaPool) {
            CHECK(ds41slots::circular_writer(l,true,&w) == Writer::Invalid);
            l.attrs["dim"] = 128;
            CHECK(ds41slots::circular_writer(l,true,&w) == Writer::Pool && w.slots == 2 && w.bytes == 1024);
        } else if (l.tag == vmds41::kTagCsaIndexTail) {
            CHECK(ds41slots::circular_writer(l,true,&w) == Writer::IndexPool && w.bytes == 4096);
        } else CHECK(ds41slots::circular_writer(l,true) == Writer::FusedPool);
    }
    const auto key = [&] {
        return ds41hot::ds41_template_key(plan,s,4,0,1,false,false,false,false,false,false,
                                           false,false,false,false,false,false,false,false);
    };
    Ds41VerifyTemplateCache cache;
    for (const char* name : {"VJ_DS41_VERIFY_WOB_MOE_FUSE","VJ_DS41_VERIFY_AR_V6",
                             "VJ_DS41_VERIFY_AR_V7","VJ_DS41_VERIFY_MEGA_FUSE"}) {
        const char* old = std::getenv(name);
        const std::string saved = old ? old : "";
        setenv(name,"0",1);
        const auto off = key();
        ds41hot::ds41_full_entry(cache,{off});
        setenv(name,"1",1);
        CHECK(!ds41hot::ds41_full_find(cache,{key()}));
        setenv(name,"0",1);
        CHECK(ds41hot::ds41_full_find(cache,{key()}));
        if (old) setenv(name,saved.c_str(),1); else unsetenv(name);
    }
}
struct Ds41VerifyPacketsTest {
    static void run(unsigned slots, int invalid=-1, bool fail=false) {
        VmEngine e;
        auto be = std::make_shared<Capture>();
        be->bad = invalid; be->fail = fail;
        e.be_=be;
        e.opt_.ctx=519*slots;
        e.opt_.max_batch_slots=slots;
        e.opt_.eos=-1;
        char file[]="slot-test-XXXXXX";
        e.emb_fd_=mkstemp(file); CHECK(e.emb_fd_>=0); unlink(file);
        e.emb_cols_=1; e.emb_rb_=4; e.emb_rows_=32; e.emb_type_=0;
        CHECK(ftruncate(e.emb_fd_,128)==0);
        for (auto tag : {vmds41::kTagCsaRopeRingFused,vmds41::kTagCsaFp4,vmds41::kTagCsaAttn,vmds41::kTagHead}) {
            auto& l=e.plan_.launches.emplace_back(); l.tag=tag;
            l.layer=l.tag==vmds41::kTagHead ? -1 : 0;
            l.kernel=l.layer<0 ? vmplan::Kernel::Ds41Head : vmplan::Kernel::Ds41Csa;
            l.ops={vm::ConvertF32ToF16};
        }
        if (slots == 4) {
            auto l = e.plan_.launches.front();
            l.tag = vmds41::kTagAttnChain; l.layer = 1;
            e.plan_.launches.insert(e.plan_.launches.end()-1, l);
        }
        Replica r; r.ranks={0,1,2}; r.st.resize(3);
        ds41slots::SlotConfig cfg; cfg.slots=slots; cfg.total_ctx=e.opt_.ctx; cfg.prefill_chunk=8; cfg.max_verify_rows=8;
        r.ds41_slot_sched=std::make_unique<ds41slots::Ds41SlotScheduler>(cfg);
        for (auto& s:r.st) {
            s.max_batch_slots=slots; s.batch_eligible=s.hy4_hybrid=s.ds41_verify=s.head_sharded=true;
            s.batch_M=s.hybrid_verify_rows=8; s.batch_toks_va=head; s.io=0x80000; s.body_op_end={3};
            s.slot_stride_bytes={{ring,window_bytes},{cmp,pitch}};
            s.seq_regions={{ring,window_bytes},{cmp,cmp_bytes}};
            s.prefix_kv_regions={{ring,window_bytes},{cmp,cmp_bytes}};
            s.standalone_args=std::make_shared<std::vector<std::vector<uint8_t>>>();
            auto add=[&](auto arg) {
                auto& sd=s.standalone.emplace_back(); sd.launch=s.op_launch.size(); sd.kernel_object=sd.launch+1;
                s.op_launch.push_back(sd.launch); s.prog_host.emplace_back();
                sd.grid_x=sd.wg_x=256; sd.kernarg_bytes=sizeof arg;
                auto& bytes=s.standalone_args->emplace_back(sizeof arg); std::memcpy(bytes.data(),&arg,sizeof arg);
            };
            vjds41spec::RopeRingFusedArgs rope{}; rope.ring_dst=ring; rope.ring_slots=128; add(rope);
            add(std::array<uint64_t,4>{0,cmp,0,0}); // FP4 src, dst, geometry
            vjds41spec::MlaLatentArgs a{}; a.win=ring; a.cmp=cmp; a.pad=1; add(a);
            if (slots == 4) {
                s.body_op_end = {4};
                s.slot_stride_bytes[chain] = window_bytes;
                s.seq_regions.push_back({chain,window_bytes});
                s.prefix_kv_regions.push_back({chain,window_bytes});
                vjds41spec::AttnChainArgs c{};
                c.ring = rope; c.ring.ring_dst = chain; c.ring.D = 512;
                c.ring.m = 1; c.ring.fmt = vmds41::kFmtFp8E4m3;
                add(c);
                CHECK(ds41slots::chain_window(s.standalone_args->back(), s.ds41_undo[3]));
                s.ds41_undo[3].undo = chain_undo;
            }
            add(vjds41spec::HeadArgs{});
            s.pos_patches={{0,offsetof(vjds41spec::RopeRingFusedArgs,start_pos)}, {1,8,3,1,cmp,288},
                           {2,offsetof(vjds41spec::MlaLatentArgs,pos)}};
            if (slots == 4) s.pos_patches.push_back({3,offsetof(vjds41spec::AttnChainArgs,ring) +
                                                       offsetof(vjds41spec::RopeRingFusedArgs,start_pos)});
            s.ds41_undo.emplace(0,ds41rows::CircularWrite{ring,0x500000,128,528});
        }
        std::string err;
        CHECK(!e.reset_slot(r,slots,&err));
        {
            // A scalar pair numerically equal to a KV base must survive. The real
            // patch is outside BatchDispatch's inline area, in the owned payload.
            auto s=r.st.front();
            s.standalone_args=std::make_shared<std::vector<std::vector<uint8_t>>>(*s.standalone_args);
            auto& args=s.standalone_args->at(1);
            args.resize(320);
            std::memcpy(args.data()+16,&cmp,8); // rows and dim, not a pointer
            s.standalone[1].kernarg_bytes=320;
            s.pos_patches[1].offset=304;
            std::vector<vmling::VerifyStep> out;
            CHECK(ds41hot::ds41_single_token_step(e.plan_,s,1,1,0,513,&out,&err,false,1));
            uint64_t value=0;
            std::memcpy(&value,out.front().args.data()+16,8); CHECK(value==cmp);
            std::memcpy(&value,out.front().args.data()+304,8); CHECK(value==cmp+pitch+513*288);
            CHECK(!ds41hot::ds41_single_token_step(e.plan_,s,1,1,0,519,&out,&err,false,1));
            // Both maps match real pointer fields AND scalar pairs in the same packet.
            using A = vjds41spec::MlaLatentArgs;
            A a{};
            a.win=ring; a.cmp=cmp; a.pad=1;
            a.qh=s.values=0x900000; s.values_bytes=4; s.batch_values=0x910000;
            a.sel=0x940000; s.ds41_tok_state[a.sel]={0,32}; s.ds41_tok_state_va[a.sel]=0x950000;
            a.lat=uint32_t(a.qh); a.win_slots=uint32_t(a.sel);
            s.ds41_verify_layout.launches.resize(3);
            s.ds41_verify_layout.launches[2]={{s.values,4,0}};
            std::memcpy(s.standalone_args->at(2).data(),&a,sizeof a);
            out.clear();
            CHECK(ds41hot::ds41_single_token_step(e.plan_,s,2,2,1,3,&out,&err,false,1));
            std::memcpy(&a,out.front().args.data(),sizeof a);
            CHECK(a.lat==0x900000 && a.win_slots==0x940000);
            CHECK(a.qh==s.batch_values+4 && a.sel==0x950020 && a.win==ring+window_bytes);
            e.plan_.launches[2].tag="unknown_read_only";
            out.clear();
            CHECK(!s.ds41_undo.count(2) && !ds41hot::ds41_single_token_step(e.plan_,s,2,2,1,3,&out,&err,false,1));
            CHECK(out.empty());
            e.plan_.launches[2].tag=vmds41::kTagCsaAttn;
            // The uploaded copy, not its pointer in the launch, owns the KV fields.
            vm::KvStoreDesc store{};
            store.k=store.v=s.values=0x900000; s.values_bytes=4;
            store.k_cache=cmp; store.v_cache=ring;
            s.batch_values=0x910000;
            s.ds41_verify_layout.launches={{{s.values,4,0}}};
            auto& op=s.prog_host[0]; op.opcode=vm::PagedKvStore; op.ptr0=s.side_va=0x920000;
            s.side_host.resize(sizeof store); std::memcpy(s.side_host.data(),&store,sizeof store);
            s.fb_side_va=0x930000;
            vm::VjVmOpDesc copy{}; std::vector<uint8_t> side;
            CHECK(e.hy4_fb_copy(s,0,1,2,&copy,&side,&err,1));
            CHECK(copy.ptr0==s.fb_side_va);
            std::memcpy(&store,side.data(),sizeof store);
            CHECK(store.k_cache==cmp+pitch && store.v_cache==ring+window_bytes);
        }
        // Flip the latch after the worker check and before admit_step. Reuse
        // the same replica after each clean refusal, including a bad prompt.
        for (int n : {1,2,-2}) {
            BatchJob j; j.prompt.assign(std::abs(n), n<0 ? 99 : 1); j.max_tokens=2;
            r.pending_jobs.push_back(&j); r.sched_stop=true;
            e.batch_worker_loop(r, n<0 ? nullptr : +[](bool) { vj_request_quiesce(0); });
            CHECK(j.done && !r.sched_poisoned && r.ds41_slot_sched->is_idle());
            CHECK(j.res.finish==(n<0 ? serve::FinishReason::Error : serve::FinishReason::Stop));
            CHECK(vj_quiesce_requested()==(n>0));
            vj_quiescing.store(false); // test only
            for (const auto& rank:be->passes) CHECK(rank.empty());
        }
        if (slots == 4) {
            cfg.max_verify_rows = cfg.prefill_chunk = 12;
            cfg.speculate = cfg.resident_prefix = true;
            r.ds41_slot_sched = std::make_unique<ds41slots::Ds41SlotScheduler>(cfg);
            for (auto& s : r.st) {
                s.batch_M = s.hybrid_verify_rows = 12;
                s.batch_k.memcpy_u32 = 99;
            }
            auto missing = r.st.back().ds41_undo.extract(3);
            CHECK(!ds41slots::undo_complete(e.plan_.launches, r.st)); // writer 0 still registered
            r.st.back().ds41_undo.insert(std::move(missing));
            CHECK(ds41slots::undo_complete(e.plan_.launches, r.st));
            // Slot zero: root 133 predicts 1, not 20. Reject drafts 134/135.
            // Mock rank predictions are m+1. Make spans match 0, 1, 2, 2 drafts.
            std::vector<BatchJob> agents(4);
            for (unsigned i = 0; i < 4; ++i) {
                auto& j = agents[i];
                j.prompt.assign(130, 25);
                j.prompt.insert(j.prompt.end(), {24, i ? int(i*3+1) : 20, i >= 2 ? int(i*3+2) : 21, 24});
                j.max_tokens = 3;
                r.pending_jobs.push_back(&j);
            }
            e.batch_worker_loop(r);
            const std::deque<int32_t> expected[] = {{1,1,1}, {4,5,2}, {7,8,9}, {10,11,12}};
            for (unsigned i = 0; i < 4; ++i) {
                CHECK(agents[i].done && agents[i].res.finish == serve::FinishReason::Length);
                CHECK(agents[i].tokens == expected[i]);
            }
            CHECK(r.ds41_slot_sched->stats().peak_batch_M == 12);
            for (const auto& passes : be->passes) {
                unsigned saves = 0;
                for (const auto& ds : passes) for (size_t j = 0; j < ds.size(); ++j) {
                    if (ds[j].kernel_object != 99 || get<uint64_t>(ds[j]) >= chain_undo) continue;
                    const auto m = (saves/2)*3 + 1 + saves%2;
                    CHECK(get<uint64_t>(ds[j]) == 0x500000 + m*528);
                    CHECK(get<uint64_t>(ds[j],8) == ring + (m/3)*window_bytes + ((133+m%3)%128)*528);
                    CHECK(j+1 < ds.size() && ds[j+1].kernel_object == 1);
                    ++saves;
                }
                CHECK(saves == 8);
            }
            for (auto n : be->wrapped) CHECK(n == 1);
            for (const auto& undo : be->restores) {
                CHECK(undo.size() == 6);
                unsigned k = 0;
                for (unsigned m : {5,2,1}) {
                    const auto& c = undo[k++];
                    CHECK(c.kernel_object == 99 && get<uint64_t>(c,8) == chain_undo + m*528);
                    CHECK(get<uint64_t>(c) == chain + (m/3)*window_bytes + ((133+m%3)%128)*528);
                    const auto& d = undo[k++];
                    CHECK(d.kernel_object == 99 && get<uint64_t>(d,8) == 0x500000 + m*528);
                    CHECK(get<uint64_t>(d) == ring + (m/3)*window_bytes + ((133+m%3)%128)*528);
                }
            }
            // Extend the completed third agent: no reset or re-prefill on its physical slice.
            const auto resets = be->resets;
            BatchJob turn;
            turn.prompt = agents[2].prompt;
            turn.prompt.insert(turn.prompt.end(), {7,8,9});
            turn.max_tokens = 1;
            r.pending_jobs.push_back(&turn);
            e.batch_worker_loop(r);
            CHECK(turn.done && turn.tokens.size() == 1 && be->resets == resets);
            for (const auto& passes : be->passes) {
                auto w = get<vjds41spec::RopeRingFusedArgs>(passes.back().front());
                CHECK(w.ring_dst == ring + 2*window_bytes && w.start_pos == 136);
            }
            // Like the HTTP sink, consume the final piece before returning false.
            cfg.speculate = cfg.resident_prefix = false;
            r.ds41_slot_sched = std::make_unique<ds41slots::Ds41SlotScheduler>(cfg);
            e.opt_.tokenize = [](const auto&) { return std::vector<int32_t>{1}; };
            e.opt_.detokenize = [](int32_t) { return std::string("x"); };
            r.sched_stop = false;
            std::thread worker([&] { e.batch_worker_loop(r); });
            serve::GenerateRequest req;
            req.max_tokens = 64;
            int pieces = 0;
            const auto result = e.generate_batched(r, req, [&](std::string_view) {
                return ++pieces < req.max_tokens;
            });
            {
                std::lock_guard<std::mutex> lk(r.sched_mu);
                r.sched_stop = true;
            }
            r.sched_cv.notify_one();
            worker.join();
            CHECK(pieces == 64);
            CHECK(result.completion_tokens == 64 && result.finish == serve::FinishReason::Length);
            return;
        }
        be->resets=0;
        std::vector<BatchJob> jobs(slots);
        const unsigned lengths[]={1,2,10,128,129,130,512,514};
        for (unsigned i=0;i<slots;i++) {
            auto& j=jobs[i]; j.prompt.assign(lengths[i],1); j.max_tokens=2;
            r.pending_jobs.push_back(&j);
        }
        r.sched_stop=true;
        e.batch_worker_loop(r);
        CHECK(be->resets==3*slots);
        for (unsigned i=0;i<slots;i++) {
            const auto& j=jobs[i]; CHECK(j.done);
            if (fail || int(i)==invalid) CHECK(j.res.finish==serve::FinishReason::Error);
            else {
                if (!j.res.error.empty()) std::fprintf(stderr,"%s\n",j.res.error.c_str());
                CHECK(j.res.finish==serve::FinishReason::Length && j.tokens.size()==2);
            }
        }
        if (fail) { CHECK(r.sched_poisoned && be->waits>=3); return; }
        CHECK(r.ds41_slot_sched->stats().weight_reads_saved==0); // fixture has no dense or MoE layers
        for (const auto& rank:be->passes) {
            std::vector<unsigned> pos(slots);
            bool packed=false;
            for (const auto& ds:rank) {
                size_t rows=0, heads=0;
                for (size_t k=0;k<ds.size();) {
                    if (ds[k].kernel_object==4) {
                        CHECK(get<vjds41spec::HeadArgs>(ds[k++]).out_next==head+heads*ds41rows::stride(true));
                        ++heads; continue;
                    }
                    CHECK(k+2<ds.size());
                    const auto w=get<vjds41spec::RopeRingFusedArgs>(ds[k++]);
                    const auto dst=get<uint64_t>(ds[k++],8);
                    const auto a=get<vjds41spec::MlaLatentArgs>(ds[k++]);
                    const auto sid=(w.ring_dst-ring)/window_bytes;
                    CHECK(sid<slots && a.win==ring+sid*window_bytes && a.win==w.ring_dst);
                    CHECK(a.pos==pos[sid] && w.start_pos==pos[sid]);
                    CHECK(a.cmp==cmp+sid*pitch && dst==a.cmp+pos[sid]*288);
                    ++pos[sid]; ++rows;
                }
                CHECK(!heads || heads==rows);
                packed |= heads>1;
            }
            CHECK(packed);
            for (unsigned i=0;i<slots;i++) CHECK(pos[i]==lengths[i]+(int(i)==invalid?0:1));
        }
        if (slots != 2 || invalid != -1) return;
        // Reuse the same replica. A blocked or throwing sink cannot stall the worker
        // or outlive the requesting thread, even if the device finishes first.
        e.opt_.tokenize=[](const auto&) { return std::vector<int32_t>{1}; };
        e.opt_.detokenize=[](int32_t) { return std::string("x"); };
        r.sched_stop=false;
        std::thread worker([&] { e.batch_worker_loop(r); });
        serve::GenerateRequest req;
        req.max_tokens=2;
        std::promise<void> entered, resume;
        auto slow=std::async(std::launch::async,[&] {
            auto caller=std::this_thread::get_id();
            return e.generate_batched(r,req,[&](std::string_view) -> serve::SinkResult {
                CHECK(caller==std::this_thread::get_id());
                entered.set_value();
                resume.get_future().wait();
                throw 1;
            });
        });
        CHECK(entered.get_future().wait_for(std::chrono::seconds(5))==std::future_status::ready);
        auto healthy=e.generate_batched(r,req,{});
        CHECK(healthy.finish==serve::FinishReason::Length && healthy.completion_tokens==2);
        resume.set_value();
        const auto thrown = slow.get();
        CHECK(thrown.finish==serve::FinishReason::Error && thrown.completion_tokens==0);
        unsigned calls = 0;
        const auto stopped = e.generate_batched(r,req,[&](std::string_view) { return ++calls == 1; });
        CHECK(calls == 2 && stopped.finish == serve::FinishReason::Length && stopped.completion_tokens == 2);
        const auto gone = e.generate_batched(r,req,[](std::string_view) {
            return serve::SinkResult(serve::SinkResult::State::ClientGone);
        });
        CHECK(gone.finish == serve::FinishReason::Cancelled && gone.completion_tokens == 0);
        std::atomic<int> polls{0};
        req.should_cancel=[&] { return ++polls>=3; };
        CHECK(e.generate_batched(r,req,{}).finish==serve::FinishReason::Cancelled);
        {
            std::lock_guard<std::mutex> lk(r.sched_mu);
            r.sched_stop=true;
        }
        r.sched_cv.notify_one();
        worker.join();
    }
};
}
static void divergent_branch() {
    using namespace vegajet::ds41slots;
    SlotConfig c; c.slots=2; c.total_ctx=1024;
    Ds41SlotScheduler q(c);
    SlotRequest r; r.id=1; r.prompt={4}; r.max_new=9;
    CHECK(q.submit(r)); q.admit_waiting();
    CHECK(q.mark_kv_reset_done(q.snapshot_slot(0)));
    auto root=q.snapshot_slot(0);
    int32_t tok=9;
    q.commit_decode_batch(q.pack_decode_batch(),&tok);
    auto abandoned=q.snapshot_slot(0);
    CHECK(q.rollback_slot(0,root));
    tok=10;
    q.commit_decode_batch(q.pack_decode_batch(),&tok);
    CHECK(!q.rollback_slot(0,abandoned));
    CHECK(q.slot(0).generated==std::vector<int32_t>{10} && q.pack_decode_batch().tokens[0]==10);
}
int main() {
    divergent_branch();
    setenv("VJ_DS41_MULTI_SLOT","1",1);
    setenv("VJ_DS41_VERIFY_TEMPLATE_CACHE","1",1);
    setenv("VJ_DS41_VERIFY_HOST_FAST","1",1);
    vegajet::vmengine::slot_dispatch_checks();
    using Test=vegajet::vmengine::Ds41VerifyPacketsTest;
    for (auto slots : {2,3,4,8}) Test::run(slots);
    Test::run(2,1); Test::run(2,-1,true);
    std::puts("PASS DS41 worker TP3 mock: relocation, rollback, M12 save/restore, resident cache, refusal/reuse, bad row, drain");
}

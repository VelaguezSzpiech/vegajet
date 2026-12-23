// SPDX-License-Identifier: AGPL-3.0-only
#include "core/ds41_slot_runtime.hpp"
#include "core/ds41_defaults.hpp"
#include "core/anthropic_shim.hpp"
#include "core/spec_cascade.hpp"
#include "core/ds41_dspark_markov.hpp"
#include <cstdio>
#include <cstdlib>
#include <map>
#include <thread>

using namespace vegajet;
using namespace vegajet::ds41slots;
#define REQUIRE(x) do { if (!(x)) { std::fprintf(stderr, "%d: %s\n", __LINE__, #x); std::abort(); } } while (false)

static void scheduler(uint32_t n) {
    SlotConfig cfg;
    cfg.slots = n;
    cfg.total_ctx = 520*n+1;
    cfg.prefill_chunk = 6;
    Ds41SlotScheduler q(cfg);
    REQUIRE(q.valid() && q.ctx_per_slot() == 520);
    SlotRequest req;
    req.prompt = {4}; req.id = 1; req.max_new = 0;
    REQUIRE(!q.submit(req));
    req.max_new = 520;
    for (unsigned i = 0; i < n; ++i) {
        req.id = i+1;
        req.prompt.assign(i == 0 ? 1 : i == 1 ? 2 : 8, 4+i);
        REQUIRE(q.submit(req));
    }
    REQUIRE(q.admit_waiting().size() == n && q.pack_decode_batch().empty());
    auto fresh = q.snapshot_slot(0);
    REQUIRE(q.plan_prefill_chunks(false).empty());
    for (unsigned i = 0; i < n; ++i) REQUIRE(q.mark_kv_reset_done(q.snapshot_slot(i)));
    auto stale_pf = q.plan_prefill_chunks(false).front();
    REQUIRE(q.rollback_slot(1, q.snapshot_slot(1)));
    REQUIRE(!q.mark_kv_reset_done(fresh) && !q.commit_prefill(stale_pf));
    auto p = q.pack_decode_batch();
    REQUIRE(p.M == 1 && !p.combined_pass);
    int32_t ids[kMaxVerifyRows]{};
    std::fill_n(ids, n, 9);
    q.commit_decode_batch(p, ids);
    q.commit_decode_batch(p, ids);
    REQUIRE(q.slot(0).pos == 1 && q.slot(0).history == std::vector<int32_t>{4});
    REQUIRE(q.rollback_slot(0, fresh) && q.slot(0).needs_kv_reset && q.pack_decode_batch().empty());
    REQUIRE(!q.mark_kv_reset_done(fresh) && q.mark_kv_reset_done(q.snapshot_slot(0)));
    q.commit_decode_batch(p, ids);
    REQUIRE(!q.slot(0).pos);
    while (true) {
        auto work = q.plan_prefill_chunks(false);
        if (work.empty()) break;
        for (auto w : work) {
            auto invalid = w;
            invalid.count = UINT32_MAX;
            REQUIRE(!q.commit_prefill(invalid));
            REQUIRE(q.commit_prefill(w) && !q.commit_prefill(w));
        }
    }
    auto mixed = q.pack_decode_batch();
    REQUIRE(mixed.M == n && mixed.slot_pos[1] == 1);
    auto bad = mixed; bad.M = UINT32_MAX;
    REQUIRE(q.commit_decode_batch(bad, ids).empty() && !q.slot(0).pos);
    bad = mixed; --bad.M;
    REQUIRE(q.commit_decode_batch(bad, ids).empty() && !q.slot(0).pos);
    bad = mixed; bad.rows[0].req_id++;
    q.commit_decode_batch(bad, ids);
    REQUIRE(!q.slot(0).pos && q.slot(1).pos == 2);
    REQUIRE(q.evict_slot(0, FinishKind::Cancelled));
    req.prompt = {4}; req.id = 1;
    REQUIRE(q.submit(req) && q.admit_waiting().size() == 1);
    REQUIRE(!q.mark_kv_reset_done(fresh) && !q.rollback_slot(0, fresh));
    REQUIRE(q.mark_kv_reset_done(q.snapshot_slot(0)));
    q.commit_decode_batch(p, ids);
    REQUIRE(!q.slot(0).pos);
    while (!q.is_idle()) {
        auto step = q.pack_decode_batch();
        REQUIRE(step.M && q.check_invariants());
        for (unsigned i = 0; i < step.M; ++i) REQUIRE(step.slot_pos[i] < q.ctx_per_slot());
        q.commit_decode_batch(step, ids);
    }
}

static void runtime() {
    struct Rank {
        bool batch_eligible = true, hy4_hybrid = true, ds41_verify = true;
        uint32_t max_batch_slots = 3, batch_M = 12, hybrid_verify_rows = 12;
        std::map<uint64_t,uint64_t> slot_stride_bytes{{4096,768}};
        struct Region { uint64_t va, bytes; };
        std::vector<Region> prefix_kv_regions{{4096,576}};
    };
    std::vector<Rank> ranks(3);
    ranks[1].hybrid_verify_rows = 6;
    REQUIRE(common_width(ranks,3) == 6);
    ranks[2].batch_M = 2;
    REQUIRE(!common_width(ranks,3));
    ranks[2].batch_M = 12; ranks[1].ds41_verify = false;
    REQUIRE(!common_width(ranks,3));
    uint64_t va = 0;
    REQUIRE(kv_address(ranks[0],1,4096,288,288,va) && va == 4096+1056);
    REQUIRE(!kv_address(ranks[0],3,4096,0,1,va));
    REQUIRE(!kv_address(ranks[0],1,4096,289,288,va));
    REQUIRE(!kv_address(ranks[0],1,4096,UINT64_MAX,1,va));
    TokenizerGate gate;
    std::vector<int> cache;
    std::vector<std::thread> threads;
    const auto tokenize = [&](int t) { cache.push_back(t); return cache.back(); };
    for (int i=0;i<8;i++) threads.emplace_back([&,i]{
        for (int j=0;j<1000;j++) REQUIRE(gate.run(tokenize,i) == i);
    });
    for (auto& t : threads) t.join();
    REQUIRE(cache.size()==8000);
    for (int i=0;i<100;i++) {
        std::thread worker;
        {
            JobMailbox job;
            worker = std::thread([&job]{
                for (int j=0;j<64;j++) REQUIRE(job.push(j));
                REQUIRE(!job.push(64));
                job.finish();
            });
            std::unique_lock<std::mutex> lk(job.mu);
            job.cv.wait(lk,[&]{return job.done;});
            REQUIRE(job.tokens.size()==64);
        }
        worker.join();
    }
}

static void policy() {
    Ds41PackOptions opt;
    opt.slots = 3;
    setenv("VJ_DS41_MULTI_SLOT","1",1);
    setenv("VEGAJET_DS41_VERIFY","0",1);
    REQUIRE(!resolve_ds41_pack_options({},opt).error.empty());
    setenv("VJ_DS41_NO_DEFAULTS","1",1);
    unsetenv("VEGAJET_DS41_VERIFY"); unsetenv("VJ_DS41_VERIFY_M12");
    REQUIRE(!resolve_ds41_pack_options({},opt).error.empty());
    setenv("VEGAJET_DS41_VERIFY","6",1);
    setenv("VJ_DS41_DUAL_PLAN_RAW","1",1);
    REQUIRE(!resolve_ds41_pack_options({},opt).error.empty());
    unsetenv("VJ_DS41_DUAL_PLAN_RAW");
    for (const char* key : {"VEGAJET_BATCH_VERIFY_OFF", "VJ_DS41_FAST_PREFILL", "VEGAJET_SPEC_CASCADE"}) {
        setenv(key,"1",1);
        REQUIRE(!resolve_ds41_pack_options({},opt).error.empty());
        unsetenv(key);
    }
    REQUIRE(resolve_ds41_pack_options({},opt).error.empty());
    unsetenv("VJ_DS41_NO_DEFAULTS"); unsetenv("VEGAJET_DS41_VERIFY");
    opt.explicit_spec="off";
    REQUIRE(!resolve_ds41_pack_options({},opt).error.empty());
    opt.explicit_spec.clear();
    auto normal = resolve_ds41_pack_options({},opt);
    REQUIRE(normal.error.empty() && normal.summary.find("cascade=0")!=std::string::npos);
    const auto parse = [](const std::string& extra, bool greedy, float expected) {
        json::Value root;
        REQUIRE(json::parse(R"({"messages":[{"role":"user","content":"hi"}],"max_tokens":2)" + extra + "}",root));
        serve::GenerateRequest req;
        std::string err;
        bool ok = anthropic::parse_request(root, {"ds41", 1, 100, greedy, false}, req, err);
        REQUIRE(expected < 0 ? !ok : ok && req.sampling.temperature == expected);
    };
    parse("",true,0); parse("",false,1); parse(",\"temperature\":0.5",true,0.5f);
    parse(",\"presence_penalty\":1",true,-1);
    spec_cascade::DepthCostConfig cfg{};
    cfg.seed_ver_ms[4] = 123;
    auto table = spec_cascade::round_config(cfg,9);
    REQUIRE(table.verify_ms[3]==21.30 && table.verify_ms[4]==123 && table.verify_ms[6]==28.46);
    REQUIRE(table.verify_ms[9]==34.50 && table.verify_ms[10]==0 && spec_cascade::round_config(cfg).verify_ms[7]==0);
    std::vector<uint8_t> image(256), compact(128);
    float x=0.333333f;
    std::memcpy(image.data()+128,&x,4);
    const auto fmt = vjdsparkv2::detect_markov_format(image.data(),image.size());
    REQUIRE(fmt!=vjdsparkstraight::BF16 && vjdsparkv2::pack_markov_as(compact,fmt)==fmt);
}

int main() {
    for (auto n : {2u,3u,8u}) scheduler(n);
    std::puts("PASS scheduler: reset, reuse, revision, rollback, mixed prompts, context S=2/3/8");
    runtime();
    std::puts("PASS runtime: rank sizing, KV extent, tokenizer, bounded mailbox and stack lifetime");
    policy();
    std::puts("PASS policy: admission, Anthropic, Round V2 effective costs, Markov format");
}

// SPDX-License-Identifier: AGPL-3.0-only
// CPU only. Exercise the serving scheduler and the same slot-addressed undo
// traversal as the VM, with small integer rows in place of device buffers.
#include "core/ds41_defaults.hpp"
#include "core/ds41_slot_runtime.hpp"
#include "core/ds41_verify_rows.hpp"
#include <cstdio>
#include <cstdlib>
#include <map>
#include <thread>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "%d: %s\n", __LINE__, #x); std::abort(); } } while (false)
using namespace vegajet::ds41slots;
using vegajet::vmengine::ds41rows::CircularWrite;
using Tokens = std::vector<int32_t>;

static SlotConfig config(unsigned slots, bool spec, unsigned cap = 180) {
    SlotConfig c;
    c.slots = slots;
    c.total_ctx = slots * cap;
    c.speculate = spec;
    c.resident_prefix = spec;
    return c;
}

static SlotRequest request(unsigned id, unsigned n = 130) {
    SlotRequest r;
    r.id = id;
    r.max_new = 15;
    r.prefix_hash = 42; // deliberate collision: never sufficient to restore KV
    for (unsigned j = 0; j < n; ++j) r.prompt.push_back(id*100 + j%5);
    return r;
}

static void ready(Ds41SlotScheduler& q) {
    for (unsigned sid = 0; sid < q.max_slots(); ++sid) {
        auto t = q.snapshot_slot(sid);
        if (t.valid && t.needs_kv_reset) CHECK(q.mark_kv_reset_done(t));
    }
    while (q.prefilling_slots()) {
        auto work = q.plan_prefill_chunks(false);
        CHECK(!work.empty());
        for (auto w : work) CHECK(q.commit_prefill(w));
    }
    CHECK(q.check_invariants());
}

// A deterministic causal target. The first mismatch is at offset 0, 1, 2
// respectively; the fourth request stops on a correct second proposal.
static int32_t target(const SlotRequest& r, unsigned pos) {
    const unsigned step = pos + 1 - r.prompt.size();
    if (r.id < 4 && step == r.id-1) return int32_t(100*r.id + 19);
    return int32_t(100*r.id + (pos+1)%5);
}

static CompletedRequest scalar(const SlotRequest& req) {
    Ds41SlotScheduler q(config(1, false));
    CHECK(q.submit(req));
    q.admit_waiting();
    ready(q);
    for (;;) {
        auto b = q.pack_decode_batch();
        CHECK(b.M == 1);
        auto pred = target(req, b.slot_pos[0]);
        auto done = q.commit_decode_batch(b, &pred);
        if (!done.empty()) return done.front();
    }
}

struct Rank {
    struct Region { uint64_t va, bytes; };
    unsigned max_batch_slots = 4;
    std::map<uint64_t,uint64_t> slot_stride_bytes{{1024, 528}, {4096, 32}};
    std::vector<Region> prefix_kv_regions{{1024,512}, {4096,8}};
    std::map<unsigned,CircularWrite> ds41_undo{{0,{1024,8192,128,4}}, {1,{4096,9216,2,4}}};
    std::map<uint64_t,int32_t> memory;

    void seed(unsigned sid, const Tokens& history) {
        for (const auto& entry : ds41_undo) {
            auto w = entry.second;
            for (unsigned p = 0; p < history.size(); ++p)
                memory[w.live(p) + sid*slot_stride_bytes.at(w.base)] = history[p];
        }
    }
    void run(const DecodeBatchPlan& b, const KeptRows& keep) {
        for (unsigned m = 0; m < b.M; ++m) for (const auto& entry : ds41_undo) {
            auto w = entry.second;
            uint64_t va = 0;
            CHECK(circular_address(*this, w, b, m, va));
            if (b.parent_row[m] != DecodeBatchPlan::root) memory[w.saved(m)] = memory.at(va);
            memory[va] = b.tokens[m];
        }
        CHECK(restore_rejected(*this, b, keep, [&](uint64_t dst, uint64_t src, unsigned bytes) {
            CHECK(bytes == 4);
            memory.at(dst) = memory.at(src);
        }));
    }
    bool matches(unsigned sid, const Tokens& h) const {
        for (const auto& entry : ds41_undo) {
            auto w = entry.second;
            for (size_t p = h.size()-w.slots; p < h.size(); ++p)
                if (memory.at(w.live(p) + sid*slot_stride_bytes.at(w.base)) != h[p]) return false;
        }
        return true;
    }
};

static void parity(bool stagger) {
    Ds41SlotScheduler q(config(4, true));
    Rank rank;
    std::map<unsigned,SlotRequest> requests;
    std::map<unsigned,Tokens> consumed;
    unsigned next = 1, completed = 0;
    for (unsigned tick = 0; tick < 60 && completed < 4; ++tick) {
        while (next <= 4 && (!stagger || next <= tick+1)) {
            auto r = request(next, 129+next);
            if (next == 4) r.stop_tokens = {target(r, r.prompt.size())};
            requests[next] = r;
            CHECK(q.submit(r));
            auto ids = q.admit_waiting();
            CHECK(ids.size() == 1);
            ready(q);
            consumed[next] = Tokens(r.prompt.begin(), r.prompt.end()-1);
            rank.seed(ids.front(), consumed[next]);
            ++next;
        }
        auto b = q.pack_decode_batch();
        CHECK(q.valid_spans(b) && b.M <= 12);
        const bool full = !stagger && tick == 0;
        if (full) CHECK(b.M == 12);
        int32_t pred[12]{};
        KeptRows keep{};
        for (unsigned m = 0; m < b.M; ++m) {
            auto sid = b.slot_ids[m];
            const auto& s = q.slot(sid);
            CHECK(s.history == consumed.at(s.req_id));
            CHECK(b.tokens[m]/100 == int(s.req_id));
            pred[m] = target(requests.at(s.req_id), b.slot_pos[m]);
        }
        for (unsigned sid = 0; sid < 4; ++sid) {
            auto span = b.spans[sid];
            if (!span.count) continue;
            auto& history = consumed.at(q.slot(sid).req_id);
            keep[sid] = q.keep_rows(b, sid, pred);
            if (full) {
                CHECK(span.count == 3 && span.base_m == sid*3);
                CHECK(keep[sid] == (sid == 3 ? 2 : sid+1));
            }
            for (unsigned j = 0; j < keep[sid]; ++j) history.push_back(b.tokens[span.base_m+j]);
        }
        rank.run(b, keep);
        for (unsigned sid = 0; sid < 4; ++sid) if (keep[sid]) {
            const auto& h = consumed.at(q.slot(sid).req_id);
            CHECK(rank.matches(sid,h));
            auto corrupt = h;
            ++corrupt.back();
            CHECK(!rank.matches(sid,corrupt));
        }
        for (const auto& done : q.commit_decode_batch(b, pred)) {
            const auto ref = scalar(requests.at(done.req_id));
            CHECK(done.tokens == ref.tokens && done.finish == ref.finish && done.final_pos == ref.final_pos);
            if (done.req_id == 4) CHECK(done.tokens.size() == 1 && done.finish == FinishKind::Eos);
            ++completed;
        }
        CHECK(q.check_invariants());
    }
    CHECK(completed == 4 && q.is_idle() && q.stats().rollbacks > 0);
}

static void wrapped_pool() {
    Ds41SlotScheduler q(config(4,true));
    CHECK(q.submit(request(1)));
    q.admit_waiting(); ready(q);
    auto b = q.pack_decode_batch();
    CHECK(b.M >= 6 && b.M <= 12);
    int32_t pred[12]{};
    KeptRows keep{};
    keep[0] = q.keep_rows(b,0,pred);
    CHECK(keep[0] == 1);
    Rank rank;
    rank.seed(0,q.slot(0).history);
    rank.run(b,keep);
    q.commit_decode_batch(b,pred);
    CHECK(rank.matches(0,q.slot(0).history));
    // A missing stride is not permission to fall back to slot zero.
    rank.slot_stride_bytes.erase(4096);
    CHECK(!restore_rejected(rank,b,keep,[](uint64_t,uint64_t,unsigned) {}));
}

static void reuse_and_cache() {
    Ds41SlotScheduler q(config(8, true));
    for (unsigned i = 1; i <= 8; ++i) CHECK(q.submit(request(i)));
    CHECK(q.admit_waiting().size() == 8);
    ready(q);
    CHECK(q.pack_decode_batch().M == 8);
    for (unsigned i = 5; i <= 8; ++i) CHECK(q.cancel_request(i));
    auto old = q.pack_decode_batch();
    CHECK(old.M == 12);
    auto broken = old;
    broken.parent_row[4] = 2;
    int32_t pred[12]{};
    CHECK(!q.valid_spans(broken));
    CHECK(q.commit_decode_batch(broken,pred).empty() && !q.stats().batch_steps);
    CHECK(q.cancel_request(2));
    CHECK(q.submit(request(9)) && q.admit_waiting().front() == 1);
    ready(q);
    auto before = q.slot(1).history;
    auto snap = q.snapshot_slot(0);
    q.commit_decode_batch(old,pred);
    CHECK(q.stats().stale_commits_dropped == 1 && q.slot(1).history == before && q.slot(1).generated.empty());
    CHECK(q.slot(2).generated.size() == 1 && q.rollback_slot(0,snap));
    auto fresh = q.pack_decode_batch();
    CHECK(fresh.spans[0].count == 3 && fresh.tokens[1] == old.tokens[1]);
    for (unsigned i : {1,3,4,9}) CHECK(q.cancel_request(i));

    // Finish two turns, then request the second one first. A lower free slot
    // must not steal the hit; the other slot sees a hash collision and resets.
    auto a = request(10), b = request(11);
    a.max_new = b.max_new = 1;
    CHECK(q.submit(a) && q.submit(b));
    q.admit_waiting(); ready(q);
    CHECK(q.commit_decode_batch(q.pack_decode_batch(),pred).size() == 2);
    b.id = 12;
    b.prompt.push_back(0);
    b.prompt.push_back(777);
    CHECK(q.submit(b) && q.admit_waiting().front() == 1);
    CHECK(q.slot(1).prefix_hit_tokens == 130 && !q.slot(1).needs_kv_reset);
    CHECK(q.slot(1).history == request(11).prompt);
    a.id = 13;
    a.prompt[0]++;
    a.prompt.push_back(42);
    CHECK(q.submit(a) && q.admit_waiting().front() == 0);
    CHECK(!q.slot(0).prefix_hit_tokens && q.slot(0).needs_kv_reset);
    ready(q);
    CHECK(q.slot(1).history.back() == 0 && q.slot(1).pending_tok == 777);
}

static void gates_and_bounds() {
    unsetenv("VJ_DS41_MULTI_SLOT");
    setenv("VJ_DS41_MULTI_SLOT_SPEC","1",1);
    CHECK(!vegajet::ds41_multi_slot_spec_enabled());
    setenv("VJ_DS41_MULTI_SLOT","1",1);
    for (const char* flag : {"", "0", "1"}) {
        if (*flag) setenv("VJ_DS41_MULTI_SLOT_SPEC",flag,1);
        else unsetenv("VJ_DS41_MULTI_SLOT_SPEC");
        const bool enabled = vegajet::ds41_multi_slot_spec_enabled();
        CHECK(enabled == (*flag == '1'));
        Ds41SlotScheduler q(config(4,enabled,135));
        auto external = request(8, 134);
        external.prefix_hit_tokens = 1;
        std::string why;
        CHECK(!q.submit(external, &why));
        CHECK(why == (enabled ? "external prefix length is not a slot KV ticket"
                              : "multi-slot KV restore is not implemented"));
        for (unsigned i = 1; i <= 4; ++i) CHECK(q.submit(request(i,136-i)));
        q.admit_waiting(); ready(q);
        auto b = q.pack_decode_batch();
        CHECK(b.M == (enabled ? 9u : 4u) && b.max_pos == 134);
        int32_t pred[12]{};
        auto done = q.commit_decode_batch(b,pred);
        CHECK(done.size() == 1 && done.front().finish == FinishKind::ContextFull);
        CHECK(q.submit(request(7)) && q.admit_waiting().front() == 0 && q.slot(0).needs_kv_reset);
    }
}

int main() {
    gates_and_bounds();
    wrapped_pool();
    std::thread sibling([] { parity(true); });
    parity(false);
    reuse_and_cache();
    sibling.join();
    std::puts("PASS DS41 multislot spec: M12 scalar parity, stops, rollback, cancellation, resident cache, gates");
}

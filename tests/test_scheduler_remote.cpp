// SPDX-License-Identifier: AGPL-3.0-only
// VJ-402 role split on the CPU with a deterministic mock model. The model stores KV as bytes (a pure function of
// token and position) and samples from the stored bytes of the last position AND the first one, so a wrong prefix
// changes the output: decode output equality is real evidence, not a coincidence of identical control flow.
//
// Covered: a prefill node prefills, samples its first token and stops; KV pages ship over the loopback link and the
// decode node's radix cache holds them byte for byte; the decode node produces exactly the single-node continuation
// and never prefills a chunk; a second request with the same prefix ships only its suffix, and the decode node
// reuses the already imported prefix blocks; a decode node whose prefix never arrives falls back to local prefill
// (the shipped first token is discarded); a request cancelled while waiting for its prefix ends cancelled.
#include "core/kv_ship.hpp"
#include "core/request_scheduler.hpp"
#include "tests/test_common.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <functional>
#include <map>
#include <string>
#include <thread>
#include <vector>

using namespace vegajet;
using namespace vegajet::sched;
using namespace vegajet::kvship;
namespace pp = vegajet::transport::pp;

namespace {

constexpr uint32_t kBt = 4;        // tokens per KV page / paged_kv block
constexpr uint32_t kLayers = 2;
constexpr uint32_t kPrompt = 40;   // 10 pages
constexpr uint32_t kShared = 32;   // the reusable prefix of the second request
constexpr uint32_t kPrompt2 = 56;  // 8 shared pages + 6 new pages
constexpr int32_t kNoEos = -1;

Geometry geometry() {
    Geometry g;
    g.block_tokens = kBt;
    g.n_kv_heads = 2;
    g.head_dim_k = 4;
    g.head_dim_v = 4;
    return g;
}
uint64_t page_bytes() { return geometry().page_bytes(0, kLayers - 1, kv::KvTier::F16); }

std::vector<int32_t> prompt_tokens(uint32_t n, int32_t start = 1000) {
    std::vector<int32_t> v(n);
    for (uint32_t i = 0; i < n; ++i) v[i] = start + static_cast<int32_t>(i);
    return v;
}

uint64_t mix(uint64_t x) {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdull;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ull;
    x ^= x >> 33;
    return x;
}

// Deterministic mock model: writes KV bytes for every computed position and samples from the stored KV.
struct MockModel : BatchEngine {
    const RequestScheduler* s = nullptr;
    PageStore* own = nullptr;             // pages this node computes itself (paged_kv block ids)
    const PageStore* shipped = nullptr;   // imported prompt pages (radix block ids)
    std::vector<prefix::BlockId> shipped_blocks;
    uint32_t shipped_tokens = 0;
    uint64_t token_bytes = 0;
    uint32_t eos_mod = 0;
    uint64_t prefill_items = 0, decode_items = 0, max_item = 0;

    const uint8_t* slot(paged::SeqId seq, uint32_t p) const {
        if (shipped && p < shipped_tokens)
            return shipped->page(static_cast<uint32_t>(shipped_blocks.at(p / kBt))) + (p % kBt) * token_bytes;
        const auto& tbl = s->kv().block_table(seq);
        return own->page(static_cast<uint32_t>(tbl.at(p / kBt))) + (p % kBt) * token_bytes;
    }
    void write(paged::SeqId seq, uint32_t p, int32_t t) {
        const auto& tbl = s->kv().block_table(seq);
        uint8_t* d = own->page(static_cast<uint32_t>(tbl.at(p / kBt))) + (p % kBt) * token_bytes;
        for (uint64_t i = 0; i < token_bytes; ++i)
            d[i] = static_cast<uint8_t>(mix(0x51ed270bull * static_cast<uint64_t>(static_cast<uint32_t>(t)) +
                                            uint64_t{p} * 0x9E3779B1u + i) >>
                                        19);
    }
    int32_t sample(paged::SeqId seq, uint32_t last) const {
        const uint8_t* a = slot(seq, last);
        const uint8_t* b = slot(seq, 0); // attention reads the whole prefix: a wrong first page changes the token
        uint64_t h = 0xcbf29ce484222325ull;
        for (uint64_t i = 0; i < token_bytes; ++i) h = (h ^ a[i]) * 0x100000001b3ull;
        for (uint64_t i = 0; i < token_bytes; ++i) h = (h ^ b[i]) * 0x100000001b3ull;
        if (eos_mod && h % eos_mod == 0) return 2;
        return 3 + 'a' + static_cast<int32_t>(h % 26);
    }
    std::vector<StepOutput> step(const StepPlan& plan) override {
        std::vector<StepOutput> out;
        for (const auto& w : plan.items) {
            for (uint32_t i = 0; i < w.tokens.size(); ++i) write(w.seq, w.pos0 + i, w.tokens[i]);
            if (w.decode)
                ++decode_items;
            else
                ++prefill_items;
            max_item = std::max<uint64_t>(max_item, w.tokens.size());
            if (!w.sample) continue;
            StepOutput o;
            o.req = w.req;
            o.tokens.push_back(sample(w.seq, w.pos0 + static_cast<uint32_t>(w.tokens.size()) - 1));
            out.push_back(std::move(o));
        }
        return out;
    }
};

struct Tracked {
    std::vector<int32_t> prompt, out;
    uint32_t max_tokens = 0;
    EndReason end = EndReason::None;
};

// Drives one scheduler to idle, checking scheduler invariants after every plan and recording the block table of the
// step that completes a prompt (the scheduler releases the sequence when the request finishes).
struct Driver {
    RequestScheduler& s;
    MockModel& m;
    std::map<uint64_t, Tracked> t;
    std::map<uint64_t, std::vector<prefix::BlockId>> blocks;
    std::function<void(const std::vector<uint64_t>&)> on_wait;
    size_t steps = 0;

    Driver(RequestScheduler& sched, MockModel& model) : s(sched), m(model) {}

    static void check(const RequestScheduler& sched) {
        std::string why;
        if (!sched.check_invariants(&why)) {
            std::fprintf(stderr, "scheduler invariants: %s\n", why.c_str());
            std::exit(1);
        }
    }
    void apply(std::vector<Delivery>& d) {
        for (const auto& x : d) {
            auto& r = t.at(x.req);
            VJ_CHECK(r.end == EndReason::None);
            r.out.insert(r.out.end(), x.tokens.begin(), x.tokens.end());
            if (x.end != EndReason::None) r.end = x.end;
        }
        d.clear();
    }
    void run(uint32_t guard = 400) {
        std::vector<Delivery> out;
        for (uint32_t i = 0; i < guard; ++i) {
            StepPlan plan = s.schedule(nullptr, out);
            apply(out);
            check(s);
            for (const auto& w : plan.items) {
                const Tracked& r = t.at(w.req);
                if (w.pos0 + w.tokens.size() == r.prompt.size()) blocks[w.req] = s.kv().block_table(w.seq);
            }
            if (plan.items.empty()) {
                if (s.idle()) return;
                if (!plan.awaiting_prefix.empty() && on_wait) {
                    on_wait(plan.awaiting_prefix);
                    continue;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
                continue;
            }
            const auto res = m.step(plan);
            s.commit(plan, res, out);
            ++steps;
        }
        VJ_CHECK(false); // never idles: a hang would fail here instead of spinning
    }
};

SchedulerConfig config(Role role, uint32_t ship_timeout_ms = 1000) {
    SchedulerConfig c;
    c.max_slots = 2;
    c.step_token_budget = 16;
    c.prefill_chunk = 8;
    c.kv_blocks = 64;
    c.block_tokens = kBt;
    c.speculative = false;
    c.prefix_reuse = true;
    c.role = role;
    c.ship_timeout_ms = ship_timeout_ms;
    return c;
}

std::vector<uint32_t> page_ids(const std::vector<prefix::BlockId>& blocks) {
    std::vector<uint32_t> v;
    v.reserve(blocks.size());
    for (prefix::BlockId b : blocks) v.push_back(static_cast<uint32_t>(b));
    return v;
}

Header manifest(uint64_t request_id, uint32_t token_first, uint32_t n_pages) {
    Header h;
    h.request_id = request_id;
    h.layer_first = 0;
    h.layer_last = kLayers - 1;
    h.token_first = token_first;
    h.token_count = n_pages * kBt;
    h.dtype = static_cast<uint32_t>(kv::KvTier::F16);
    h.page_size = static_cast<uint32_t>(page_bytes());
    h.n_pages = n_pages;
    return h;
}

} // namespace

int main() {
    const uint64_t pb = page_bytes();
    const auto p1 = prompt_tokens(kPrompt);
    auto p2 = prompt_tokens(kShared); // same system prompt, different tail: 8 shared pages + 6 new ones
    const auto p2_tail = prompt_tokens(kPrompt2 - kShared, 5000);
    p2.insert(p2.end(), p2_tail.begin(), p2_tail.end());

    // ---- one-node reference: role Both, prompt kPrompt, 8 tokens
    std::vector<int32_t> ref1, ref2;
    std::vector<uint8_t> ref_blocks_bytes;
    std::vector<prefix::BlockId> ref1_blocks;
    {
        RequestScheduler both(config(Role::Both));
        PageStore store(both.config().kv_blocks, pb);
        MockModel model;
        model.s = &both;
        model.own = &store;
        model.token_bytes = pb / kBt;
        Driver d{both, model};
        const uint64_t id = both.submit(p1, 8, kNoEos);
        d.t[id] = {p1, {}, 8, EndReason::None};
        d.run();
        VJ_CHECK(d.t[id].end == EndReason::Length && d.t[id].out.size() == 8);
        VJ_CHECK(both.stats().prefill_tokens == kPrompt && both.stats().decode_steps == 7);
        ref1 = d.t[id].out;
        ref1_blocks = d.blocks.at(id);
        VJ_CHECK(ref1_blocks.size() == kPrompt / kBt);

        // block bytes of the locally computed prompt, kept for the byte-for-byte comparison below
        VJ_CHECK(store.page(static_cast<uint32_t>(ref1_blocks[0])) != nullptr);

        // the same prompt through a Both node with a different pool: identical tokens (determinism control)
        RequestScheduler both2(config(Role::Both));
        PageStore store2(both2.config().kv_blocks, pb);
        MockModel model2;
        model2.s = &both2;
        model2.own = &store2;
        model2.token_bytes = pb / kBt;
        // keep the reference store alive for the comparisons below by copying the pages we need
        for (size_t i = 0; i < ref1_blocks.size(); ++i)
            ref_blocks_bytes.insert(ref_blocks_bytes.end(),
                                    store.page(static_cast<uint32_t>(ref1_blocks[i])),
                                    store.page(static_cast<uint32_t>(ref1_blocks[i])) + pb);
        {
            Driver d2{both2, model2};
            const uint64_t id2 = both2.submit(p1, 8, kNoEos);
            d2.t[id2] = {p1, {}, 8, EndReason::None};
            d2.run();
            VJ_CHECK(d2.t[id2].out == ref1);
        }
        // and the reference for the second prompt
        RequestScheduler both3(config(Role::Both));
        PageStore store3(both3.config().kv_blocks, pb);
        MockModel model3;
        model3.s = &both3;
        model3.own = &store3;
        model3.token_bytes = pb / kBt;
        Driver d3{both3, model3};
        const uint64_t id3 = both3.submit(p2, 8, kNoEos);
        d3.t[id3] = {p2, {}, 8, EndReason::None};
        d3.run();
        ref2 = d3.t[id3].out;
        VJ_CHECK(ref2 != ref1);
    }
    // ---- prefill node: prefill, sample the first token, stop; the block table is complete
    RequestScheduler pre(config(Role::Prefill));
    PageStore pre_store(pre.config().kv_blocks, pb);
    MockModel pre_model;
    pre_model.s = &pre;
    pre_model.own = &pre_store;
    pre_model.token_bytes = pb / kBt;
    Driver dp{pre, pre_model};
    const uint64_t rid1 = pre.submit(p1, 8, kNoEos);
    dp.t[rid1] = {p1, {}, 8, EndReason::None};
    dp.run();
    VJ_CHECK(dp.t[rid1].out.size() == 1 && dp.t[rid1].end == EndReason::Length);
    VJ_CHECK(pre.stats().decode_steps == 0 && pre.stats().prefill_tokens == kPrompt);
    VJ_CHECK(dp.t[rid1].out[0] == ref1[0]);
    const auto blocks1 = dp.blocks.at(rid1);
    VJ_CHECK(blocks1.size() == kPrompt / kBt);
    // the prefill node's pages are the same bytes a single node computes
    for (size_t i = 0; i < blocks1.size(); ++i)
        VJ_CHECK(std::memcmp(pre_store.page(static_cast<uint32_t>(blocks1[i])),
                             ref_blocks_bytes.data() + i * pb, pb) == 0);

    // ---- decode node: no prefill; wait for the shipped prefix, then decode
    RequestScheduler dec(config(Role::Decode));
    prefix::BlockPool pool(64);
    prefix::RadixCache cache(pool, kBt, 0, false);
    PageStore dec_import(64, pb); // imported pages, radix block ids
    PageStore dec_own(64, pb);    // pages this node computes, paged_kv block ids
    MockModel dec_model;
    dec_model.s = &dec;
    dec_model.own = &dec_own;
    dec_model.token_bytes = pb / kBt;
    const uint64_t rid = dec.submit_remote(p1, ref1[0], 8, kNoEos);
    VJ_CHECK(dec.awaiting_prefix() == 1);
    {
        std::vector<Delivery> out;
        const StepPlan plan = dec.schedule(nullptr, out);
        VJ_CHECK(plan.items.empty() && out.empty());
        VJ_CHECK(plan.awaiting_prefix.size() == 1 && plan.awaiting_prefix[0] == rid);
        VJ_CHECK(dec.check_invariants());
    }
    // ship over the loopback link and import into the radix cache
    pp::LoopbackConfig ca;
    ca.stage = 0;
    ca.peer_stage = 1;
    ca.ring_frames = 4;
    pp::LoopbackConfig cb = ca;
    cb.stage = 1;
    cb.peer_stage = 0;
    auto link = pp::make_loopback_pair(ca, cb);
    std::string err;
    ShipStats ship1;
    Header h1 = manifest(rid, 0, kPrompt / kBt);
    VJ_CHECK(ship(*link.first, pre_store, page_ids(blocks1), h1, 5000, &ship1, &err));
    Header got1;
    std::vector<prefix::BlockId> imported;
    VJ_CHECK(receive(*link.second, geometry(), kv::KvTier::F16, pool, cache, dec_import, p1.data(), kPrompt, 5000,
                     &got1, &imported, &err));
    VJ_CHECK(got1.request_id == rid && imported.size() == blocks1.size());
    for (size_t i = 0; i < imported.size(); ++i)
        VJ_CHECK(std::memcmp(dec_import.page(static_cast<uint32_t>(imported[i])),
                             pre_store.page(static_cast<uint32_t>(blocks1[i])), pb) == 0);
    VJ_CHECK(cache.check_invariants());

    dec_model.shipped = &dec_import;
    dec_model.shipped_blocks = imported;
    dec_model.shipped_tokens = kPrompt;
    dec.prefix_ready(rid, kPrompt);
    Driver dd{dec, dec_model};
    dd.t[rid] = {p1, {ref1[0]}, 8, EndReason::None};
    dd.run();
    if (!(dd.t[rid].end == EndReason::Length && dd.t[rid].out == ref1)) {
        std::fprintf(stderr, "decode end=%s out=", end_reason_name(dd.t[rid].end));
        for (int32_t t : dd.t[rid].out) std::fprintf(stderr, "%d,", t);
        std::fprintf(stderr, " ref=");
        for (int32_t t : ref1) std::fprintf(stderr, "%d,", t);
        std::fprintf(stderr, "\n");
    }
    VJ_CHECK(dd.t[rid].end == EndReason::Length && dd.t[rid].out == ref1);
    VJ_CHECK(dec.stats().prefill_tokens == 0); // decode-only: no prefill chunk was ever planned
    VJ_CHECK(dec.stats().decode_steps == 7 && dec.stats().shipped_prefix_tokens == kPrompt);
    VJ_CHECK(dec_model.prefill_items == 0 && dec_model.max_item == 1);

    // ---- a second request with the same prefix: the prefill node computes and ships only the suffix
    const uint64_t rid2 = pre.submit(p2, 8, kNoEos);
    Driver dp2{pre, pre_model};
    dp2.t[rid2] = {p2, {}, 8, EndReason::None};
    dp2.run();
    VJ_CHECK(dp2.t[rid2].end == EndReason::Length && dp2.t[rid2].out.size() == 1);
    VJ_CHECK(dp2.t[rid2].out[0] == ref2[0]);
    VJ_CHECK(pre.stats().prefill_tokens == kPrompt + (kPrompt2 - kShared)); // the shared 32 tokens were reused
    const auto blocks2 = dp2.blocks.at(rid2);
    VJ_CHECK(blocks2.size() == kPrompt2 / kBt);
    std::vector<prefix::BlockId> suffix(blocks2.begin() + kShared / kBt, blocks2.end());
    ShipStats ship2;
    Header h2 = manifest(rid2, kShared, kPrompt2 / kBt - kShared / kBt);
    VJ_CHECK(ship(*link.first, pre_store, page_ids(suffix), h2, 5000, &ship2, &err));
    VJ_CHECK(ship2.pages == suffix.size() && ship2.bytes < ship1.bytes);
    const uint32_t free_before = pool.free_count();
    Header got2;
    std::vector<prefix::BlockId> imported2;
    VJ_CHECK(receive(*link.second, geometry(), kv::KvTier::F16, pool, cache, dec_import, p2.data(), kPrompt2, 5000,
                     &got2, &imported2, &err));
    VJ_CHECK(imported2.size() == blocks2.size());
    VJ_CHECK(pool.free_count() + suffix.size() == free_before); // only the suffix blocks were new
    for (size_t i = 0; i < kShared / kBt; ++i) VJ_CHECK(imported2[i] == imported[i]); // prefix blocks reused
    dec_model.shipped_blocks = imported2;
    dec_model.shipped_tokens = kPrompt2;
    const uint64_t rid2d = dec.submit_remote(p2, ref2[0], 8, kNoEos);
    dec.prefix_ready(rid2d, kPrompt2);
    Driver dd2{dec, dec_model};
    dd2.t[rid2d] = {p2, {ref2[0]}, 8, EndReason::None};
    dd2.run();
    VJ_CHECK(dd2.t[rid2d].out == ref2);
    VJ_CHECK(dec.stats().prefill_tokens == 0);
    // byte-for-byte: the shipped suffix equals what a single node computed for those blocks
    for (size_t i = 0; i < suffix.size(); ++i)
        VJ_CHECK(std::memcmp(dec_import.page(static_cast<uint32_t>(imported2[kShared / kBt + i])),
                             pre_store.page(static_cast<uint32_t>(suffix[i])), pb) == 0);
    VJ_CHECK(pre.check_invariants() && dec.check_invariants() && cache.check_invariants());

    // ---- a decode node whose prefix never arrives falls back to local prefill (never fails)
    {
        RequestScheduler fb(config(Role::Decode, 0));
        PageStore store(fb.config().kv_blocks, pb);
        MockModel model;
        model.s = &fb;
        model.own = &store;
        model.token_bytes = pb / kBt;
        const uint64_t id = fb.submit_remote(p1, 777, 6, kNoEos); // 777 is the bogus shipped first token
        Driver d{fb, model};
        d.t[id] = {p1, {}, 6, EndReason::None}; // the driver sees only deliveries: the shipped token never surfaces
        d.run();
        VJ_CHECK(fb.stats().prefix_fallbacks == 1);
        if (!(d.t[id].end == EndReason::Length && d.t[id].out.size() == 6)) {
            std::fprintf(stderr, "fallback end=%s n=%zu out=", end_reason_name(d.t[id].end), d.t[id].out.size());
            for (int32_t t : d.t[id].out) std::fprintf(stderr, "%d,", t);
            std::fprintf(stderr, " prefill_tokens=%llu fallbacks=%llu\n",
                         static_cast<unsigned long long>(fb.stats().prefill_tokens),
                         static_cast<unsigned long long>(fb.stats().prefix_fallbacks));
        }
        VJ_CHECK(d.t[id].end == EndReason::Length && d.t[id].out.size() == 6);
        const std::vector<int32_t> want(ref1.begin(), ref1.begin() + 6);
        VJ_CHECK(d.t[id].out == want); // the bogus token was dropped and the prompt prefilled locally
        VJ_CHECK(fb.stats().prefill_tokens == kPrompt);
    }
    // ---- a request cancelled while waiting for its prefix ends cancelled, not stuck
    {
        RequestScheduler cn(config(Role::Decode, 5000));
        PageStore store(cn.config().kv_blocks, pb);
        MockModel model;
        model.s = &cn;
        model.own = &store;
        model.token_bytes = pb / kBt;
        const uint64_t id = cn.submit_remote(p1, 5, 4, kNoEos);
        cn.cancel(id);
        Driver d{cn, model};
        d.t[id] = {p1, {}, 4, EndReason::None};
        d.run();
        VJ_CHECK(d.t[id].end == EndReason::Cancelled && d.t[id].out.empty());
        VJ_CHECK(cn.idle() && cn.stats().cancelled == 1);
        VJ_CHECK(cn.check_invariants());
    }
    std::printf("test_scheduler_remote: ok (roles, wait_prefix, shipped KV byte-equal, decode parity, suffix reuse, "
                "fallback, cancel)\n");
    return 0;
}

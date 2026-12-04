// SPDX-License-Identifier: AGPL-3.0-only
// Unified drafter contract: one versioned descriptor per drafter kind (MTP, DFlash2/DFly2, suffix trie), the
// M = K + 1 verification transaction with exact FP32 ring and KV rollback, the acceptance governor (windowed
// accept rate, auto-disable of a losing drafter, forced off at a continuous batch of 3), and the >= 4-token
// suffix short-circuit with its CPU budget.
#include "core/dflash_host.hpp"
#include "core/mtp_draft.hpp"
#include "core/spec_cascade.hpp"
#include "core/spec_engine.hpp"
#include "core/spec_gate.hpp"
#include "tests/test_common.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <set>
#include <string>
#include <utility>
#include <vector>

using namespace vegajet;
using spec::DrafterKind;

namespace {

#if defined(__OPTIMIZE__) && !defined(__SANITIZE_ADDRESS__) && !defined(__SANITIZE_THREAD__)
constexpr bool kTimingBuild = true;
#else
constexpr bool kTimingBuild = false;  // -O0 / sanitizers: report the latency, do not enforce it
#endif

spec::DrafterBinding test_binding() {
    spec::DrafterBinding b;
    b.target_model_hash = 0x9E3779B97F4A7C15ull;
    b.tokenizer_id = "vj-bpe-151k";
    b.tokenizer_hash = 0xC0FFEEu;
    b.tapped_layers = {2, 8, 15, 21, 27, 33, 40, 46};
    b.state.owner_runner = 3;
    b.state.owns_kv = true;
    b.state.owns_recurrent = false;
    return b;
}

// A drafter kind defined only in this test: proves a new kind is a registry entry, not a dispatch edit.
struct ReverseDrafter {
    uint64_t proposals = 0;
};

bool reverse_propose(void* self, const spec::DraftRequest& request, spec::DraftOutput* out, std::string* err) {
    auto* d = static_cast<ReverseDrafter*>(self);
    if (!d || !out) {
        if (err) *err = "null reverse drafter";
        return false;
    }
    ++d->proposals;
    out->tokens.clear();
    out->score = 1.0;
    const uint32_t cap = std::min<uint32_t>(request.max_draft, 2u);
    for (uint32_t i = 0; i < cap && i < request.context_len; ++i)
        out->tokens.push_back(request.context[request.context_len - 1u - i]);
    return true;
}
void reverse_commit(void* self, int32_t token) { (void)self; (void)token; }
void reverse_reset(void* self) { if (auto* d = static_cast<ReverseDrafter*>(self)) d->proposals = 0; }
const spec::DrafterOps kReverseOps{reverse_propose, reverse_commit, reverse_reset};

const spec::DrafterKindSpec& host_without_ops_spec() {
    static const spec::DrafterKindSpec s = [] {
        spec::DrafterKindSpec k;
        k.name = "host-no-ops";
        k.kind = DrafterKind::kCustom;
        k.route = spec::DraftRoute::kHostChain;
        k.max_draft = 2;
        k.ops = nullptr;  // a host chain that cannot propose: bind must refuse it
        k.owner = "tests/test_spec_unified";
        return k;
    }();
    return s;
}

}  // namespace

int main() {
    std::string err;

    // ---- 1. one versioned descriptor per kind, dispatch from the registry -----------------------------
    {
        auto& reg = spec::drafter_registry();
        VJ_CHECK(reg.add(mtp_draft::mtp_kind_spec(), &err));
        VJ_CHECK(reg.add(mtp_draft::suffix_kind_spec(), &err));
        VJ_CHECK(reg.add(dflash_host::block_diffusion_kind_spec(false), &err));
        VJ_CHECK(reg.add(dflash_host::block_diffusion_kind_spec(true), &err));
        VJ_CHECK(reg.add(host_without_ops_spec(), &err));
        VJ_CHECK(reg.size() == 5);

        err.clear();
        VJ_CHECK(!reg.add(mtp_draft::mtp_kind_spec(), &err));
        VJ_CHECK(err.find("already registered") != std::string::npos);

        const auto* mtp = reg.find(DrafterKind::kMtpEmbedded);
        const auto* sfx = reg.find(DrafterKind::kSuffixTrie);
        const auto* dfly = reg.find("dfly2");
        VJ_CHECK(mtp && mtp->route == spec::DraftRoute::kDeviceChain && mtp->max_draft == spec::kMaxDraftTokens);
        VJ_CHECK(sfx && sfx->route == spec::DraftRoute::kHostChain && sfx->ops && sfx->ops->propose);
        VJ_CHECK(dfly && dfly->kind == DrafterKind::kBlockDiffusion);
        VJ_CHECK(reg.find("not-registered") == nullptr);

        const spec::DrafterBinding b = test_binding();
        spec::DrafterDescriptor d;
        VJ_CHECK(spec::bind_descriptor(DrafterKind::kMtpEmbedded, b, 0, nullptr, nullptr, &d, &err));
        VJ_CHECK(d.abi_version == spec::kDrafterAbiVersion);
        VJ_CHECK(d.name == "mtp" && d.kind == DrafterKind::kMtpEmbedded);
        VJ_CHECK(d.target_model_hash == b.target_model_hash && d.tokenizer_id == b.tokenizer_id);
        VJ_CHECK(d.tapped_layers == b.tapped_layers);
        VJ_CHECK(d.state.owner_runner == 3 && d.state.owns_kv && !d.state.owns_recurrent);
        VJ_CHECK(d.max_draft == spec::kMaxDraftTokens && d.max_draft == 5u);
        VJ_CHECK(spec::descriptor_matches(d, b, &err));

        // State ownership decides what the verifier rolls back: this binding's drafter owns its KV pages.
        const spec::RollbackPlan plan = spec::rollback_plan(d);
        VJ_CHECK(!plan.restore_kv && plan.restore_recurrent);
        VJ_CHECK(plan.max_verify_tokens == spec::kVerifyStateSlots);
        spec::DrafterBinding rec_b = b;
        rec_b.state.owns_kv = false;
        rec_b.state.owns_recurrent = true;
        spec::DrafterDescriptor rec_d;
        VJ_CHECK(spec::bind_descriptor(DrafterKind::kBlockDiffusion, rec_b, 4, nullptr, nullptr, &rec_d, &err));
        const spec::RollbackPlan rec_plan = spec::rollback_plan(rec_d);
        VJ_CHECK(rec_plan.restore_kv && !rec_plan.restore_recurrent);

        // Refusals: every one names its cause instead of binding a half-configured drafter.
        spec::DrafterDescriptor bad;
        err.clear();
        VJ_CHECK(!spec::bind_descriptor(DrafterKind::kNone, b, 0, nullptr, nullptr, &bad, &err));
        VJ_CHECK(err.find("not registered") != std::string::npos);
        err.clear();
        VJ_CHECK(!spec::bind_descriptor(DrafterKind::kMtpEmbedded, b, 6, nullptr, nullptr, &bad, &err));
        VJ_CHECK(err.find("verify ring") != std::string::npos);
        err.clear();
        VJ_CHECK(!spec::bind_descriptor(std::string("host-no-ops"), b, 0, nullptr, nullptr, &bad, &err));
        VJ_CHECK(err.find("no propose") != std::string::npos);
        err.clear();
        VJ_CHECK(!spec::bind_descriptor(std::string("not-registered"), b, 0, nullptr, nullptr, &bad, &err));
        VJ_CHECK(err.find("is not registered") != std::string::npos);
        spec::DrafterBinding no_tok = b;
        no_tok.tokenizer_id.clear();
        err.clear();
        VJ_CHECK(!spec::bind_descriptor(DrafterKind::kMtpEmbedded, no_tok, 0, nullptr, nullptr, &bad, &err));
        VJ_CHECK(err.find("tokenizer") != std::string::npos);
        spec::DrafterBinding no_hash = b;
        no_hash.target_model_hash = 0;
        err.clear();
        VJ_CHECK(!spec::bind_descriptor(DrafterKind::kMtpEmbedded, no_hash, 0, nullptr, nullptr, &bad, &err));
        VJ_CHECK(err.find("model hash") != std::string::npos);
        // A draft from another target is refused before it reaches the state.
        spec::DrafterBinding other = b;
        other.tokenizer_id = "wrong-tokenizer";
        err.clear();
        VJ_CHECK(!spec::descriptor_matches(d, other, &err));
        VJ_CHECK(err.find("wrong-tokenizer") != std::string::npos);

        // Registering a new kind needs no other file: bind + propose go through the registry's ops table.
        spec::DrafterKindSpec rev;
        rev.name = "test-reverse";
        rev.kind = DrafterKind::kCustom;
        rev.route = spec::DraftRoute::kHostChain;
        rev.max_draft = 2;
        rev.ops = &kReverseOps;
        rev.owner = "tests/test_spec_unified";
        VJ_CHECK(reg.add(rev, &err));
        ReverseDrafter instance;
        spec::DrafterDescriptor rd;
        VJ_CHECK(spec::bind_descriptor(std::string("test-reverse"), b, 2, nullptr, &instance, &rd, &err));
        VJ_CHECK(rd.name == "test-reverse" && rd.ops == &kReverseOps && rd.self == &instance);
        const int32_t ctx[4] = {10, 11, 12, 13};
        spec::DraftRequest req;
        req.context = ctx;
        req.context_len = 4;
        req.max_draft = rd.max_draft;
        spec::DraftOutput out;
        VJ_CHECK(rd.ops->propose(rd.self, req, &out, &err));
        VJ_CHECK(out.tokens.size() == 2 && out.tokens[0] == 13 && out.tokens[1] == 12);
        VJ_CHECK(instance.proposals == 1);
        std::printf("[PASS] descriptor: %zu kinds registered, mtp max_draft=%u, dispatch via registry ops\n", reg.size(),
                    static_cast<unsigned>(d.max_draft));
    }

    // ---- 2. one M = K + 1 contract: exact FP32 ring rollback, KV trim ---------------------------------
    {
        constexpr size_t kFloats = 32;  // synthetic stand-in for a [32][128][128] FP32 slot
        const size_t slot_bytes = kFloats * sizeof(float);
        std::vector<float> ring(spec::kVerifyStateSlots * kFloats);
        for (uint32_t j = 0; j < spec::kVerifyStateSlots; ++j)
            for (size_t i = 0; i < kFloats; ++i) ring[j * kFloats + i] = 1000.0f * static_cast<float>(j) + static_cast<float>(i);
        const std::vector<float> before = ring;

        spec::VerifyTransaction tx;
        VJ_CHECK(tx.bind(ring.data(), spec::kVerifyStateSlots, slot_bytes, &err));

        // K = 3 drafts -> M = 4 verified tokens; the target accepts one of them.
        VJ_CHECK(tx.begin(4, 128, &err));
        std::vector<float> state(kFloats);
        for (uint32_t j = 0; j < 4; ++j) {
            for (size_t i = 0; i < kFloats; ++i) state[i] = 5000.0f + 100.0f * static_cast<float>(j) + static_cast<float>(i);
            VJ_CHECK(tx.write(j, state.data(), &err));
        }
        const spec::VerifyReport rep = tx.commit(1);
        VJ_CHECK(rep.verify_tokens == 4u && rep.accepted == 1u && rep.keep_slot == 1u);
        VJ_CHECK(rep.kv_tokens_before == 128u && rep.kv_tokens_after == 130u);  // before + accepted + 1
        VJ_CHECK(rep.restored_slots == 2u && rep.restored_bytes == 2u * slot_bytes);
        VJ_CHECK(rep.exact && rep.reason.empty());
        VJ_CHECK(tx.restores().size() == 2u && tx.restores()[0].slot == 2u && tx.restores()[1].slot == 3u);
        // Slot j stays the state after accept token j; every later slot is byte-identical to its pre-image.
        VJ_CHECK(std::memcmp(ring.data() + 2u * kFloats, before.data() + 2u * kFloats, 2u * slot_bytes) == 0);
        for (size_t i = 0; i < kFloats; ++i) {
            VJ_CHECK(ring[i] == 5000.0f + static_cast<float>(i));
            VJ_CHECK(ring[kFloats + i] == 5100.0f + static_cast<float>(i));
        }
        VJ_CHECK(std::memcmp(ring.data() + 4u * kFloats, before.data() + 4u * kFloats, 2u * slot_bytes) == 0);

        // A fully rejected batch leaves the whole ring byte-identical to the pre-draft state.
        ring = before;
        VJ_CHECK(tx.begin(6, 1000, &err));
        for (uint32_t j = 0; j < 6; ++j) {
            for (size_t i = 0; i < kFloats; ++i) state[i] = 7000.0f + 10.0f * static_cast<float>(j) + static_cast<float>(i);
            VJ_CHECK(tx.write(j, state.data(), &err));
        }
        const spec::VerifyReport rejected = tx.abort();
        VJ_CHECK(rejected.exact && rejected.restored_slots == 6u);
        VJ_CHECK(rejected.kv_tokens_after == 1000u);  // nothing retained
        VJ_CHECK(std::memcmp(ring.data(), before.data(), before.size() * sizeof(float)) == 0);

        // accepted = 0 keeps slot 0 only: the bonus token is still the target's own.
        VJ_CHECK(tx.begin(4, 7, &err));
        for (uint32_t j = 0; j < 4; ++j) {
            for (size_t i = 0; i < kFloats; ++i) state[i] = 9000.0f + static_cast<float>(j) + static_cast<float>(i);
            VJ_CHECK(tx.write(j, state.data(), &err));
        }
        const spec::VerifyReport none = tx.commit(0);
        VJ_CHECK(none.exact && none.restored_slots == 3u && none.kv_tokens_after == 8u);
        VJ_CHECK(std::memcmp(ring.data() + kFloats, before.data() + kFloats, 3u * slot_bytes) == 0);
        VJ_CHECK(ring[0] == 9000.0f);

        // Contract refusals: a batch wider than the ring, a slot past the batch, an impossible accept.
        err.clear();
        VJ_CHECK(!tx.begin(spec::kVerifyStateSlots + 1u, 0, &err));
        VJ_CHECK(err.find("ring") != std::string::npos);
        VJ_CHECK(tx.begin(2, 0, &err));
        err.clear();
        VJ_CHECK(!tx.write(2, state.data(), &err));
        VJ_CHECK(err.find("past the batch") != std::string::npos);
        const spec::VerifyReport too_many = tx.commit(2);
        VJ_CHECK(!too_many.exact && too_many.reason.find("cannot accept") != std::string::npos);
        VJ_CHECK(tx.abort().exact);
        std::printf("[PASS] verify contract: 6-slot ring, exact rollback of rejected slots and KV trim (%u..%u)\n",
                    static_cast<unsigned>(rep.kv_tokens_before), static_cast<unsigned>(rep.kv_tokens_after));
    }

    // ---- 3. acceptance governor: windowed rate, auto-disable, forced off at B >= 3 --------------------
    {
        using spec_gate::AcceptanceGovernor;
        using spec_gate::GovernorConfig;
        using spec_gate::Reason;
        GovernorConfig cfg;
        cfg.window = 8;
        cfg.min_samples = 4;
        cfg.probe_every = 8;
        cfg.k_init = 4;
        AcceptanceGovernor g(cfg);
        g.seed_raw_ms(6.4);  // 156 tok/s raw: 0.1563 tok/ms

        const auto warm = g.decide();
        VJ_CHECK(warm.drafting() && warm.reason == Reason::kWarmup && warm.draft_len == 4u);
        VJ_CHECK(std::string(spec_gate::reason_name(warm.reason)) == "warmup");

        // 4 drafts, 1 accepted, 40 ms a cycle: 0.033 tok/ms against 0.156 tok/ms raw -> auto-disable.
        for (int i = 0; i < 8; ++i) g.observe(4, 1, 20.0, 20.0);
        VJ_CHECK(g.disabled() && g.disable_reason() == Reason::kLosingToRaw);
        const auto losing = g.decide();
        VJ_CHECK(!losing.drafting() && losing.draft_len == 0u && losing.reason == Reason::kLosingToRaw);
        VJ_CHECK(std::string(spec_gate::reason_name(losing.reason)) == "losing-to-raw");
        VJ_CHECK(losing.accept_rate > 0.24 && losing.accept_rate < 0.26 && losing.samples == 8u);
        VJ_CHECK(losing.tokens_per_ms < losing.raw_tokens_per_ms);

        // A continuous batch of three forces drafting off whatever the window says, and B = 2 resumes it.
        g.set_batch(3);
        const auto wide = g.decide();
        VJ_CHECK(!wide.drafting() && wide.reason == Reason::kBatchTooWide && wide.batch == 3u);
        VJ_CHECK(std::string(spec_gate::reason_name(wide.reason)) == "batch>=3");
        g.set_batch(2);

        // A disabled drafter is probed; a probe that beats raw re-enables it.
        bool probed = false;
        for (int i = 0; i < 16 && !probed; ++i) {
            const auto t = g.decide();
            probed = t.reason == Reason::kProbe && t.drafting() && t.draft_len == 1u;
        }
        VJ_CHECK(probed && g.probes() == 1u);
        g.observe(1, 1, 1.0, 4.0);  // 2 tokens in 5 ms = 0.4 tok/ms: pays
        VJ_CHECK(!g.disabled());
        VJ_CHECK(g.decide().drafting());

        // A zero-accept drafter is disabled for the accept floor, not for the cost.
        AcceptanceGovernor z(cfg);
        z.seed_raw_ms(6.4);
        for (int i = 0; i < 8; ++i) z.observe(4, 0, 2.0, 6.0);
        VJ_CHECK(z.disabled() && z.disable_reason() == Reason::kLowAccept);
        VJ_CHECK(z.decide().reason == Reason::kLowAccept);

        // A drafter that pays keeps drafting at its windowed rate.
        AcceptanceGovernor w(cfg);
        w.seed_raw_ms(6.4);
        for (int i = 0; i < 8; ++i) w.observe(4, 3, 3.0, 8.0);
        const auto good = w.decide();
        VJ_CHECK(!w.disabled() && good.drafting() && good.reason == Reason::kDraft);
        VJ_CHECK(good.accept_rate > 0.74 && good.expected_tokens > 3.0);
        VJ_CHECK(good.tokens_per_ms > good.raw_tokens_per_ms);
        VJ_CHECK(w.disables() == 0u);
        std::printf("[PASS] governor: window=%.3f loses at %.3f<%.3f tok/ms, B=3 off, probe re-enables, k=%u\n",
                    good.accept_rate, losing.tokens_per_ms, losing.raw_tokens_per_ms, w.k());
    }

    // ---- 4. suffix short-circuit: >= 4 matched tokens skip the GPU draft, CPU budget < 0.10 ms -------
    {
        VJ_CHECK(mtp_draft::kSuffixBypassMin == 4u);
        VJ_CHECK(mtp_draft::kSuffixDecideBudgetMs == 0.10);
        {
            // The last 4 tokens occurred earlier and were followed by 4 more: bypass.
            mtp_draft::SuffixBypass sb(4);
            sb.commit({1, 2, 3, 4, 21, 22, 23, 24, 31, 32, 33, 34, 1, 2, 3, 4});
            const auto d = sb.decide();
            VJ_CHECK(d.bypass && d.skip_gpu() && d.match_len == 4u && d.draft.size() == 4u);
            VJ_CHECK(d.draft[0] == 21 && d.draft[3] == 24);
            VJ_CHECK(sb.hits == 1u && sb.misses == 0u);
        }
        {
            // Only 3 tokens match: the GPU drafter runs, the suffix path must not take the cycle.
            mtp_draft::SuffixBypass sb(4);
            sb.commit({1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 1, 2, 3});
            const auto d = sb.decide();
            VJ_CHECK(!d.bypass && !d.skip_gpu() && d.draft.empty());
            VJ_CHECK(d.match_len == 3u);
            VJ_CHECK(sb.misses == 1u);
        }
        {
            // CPU budget on a repetitive 16K history: the decision is a suffix-automaton walk, no GPU work.
            std::vector<int32_t> hist;
            hist.reserve(16400);
            uint32_t lcg = 12345u;
            for (int i = 0; i < 16000; ++i) {
                lcg = lcg * 1664525u + 1013904223u;
                hist.push_back(static_cast<int32_t>(1000u + (lcg >> 16) % 50000u));
            }
            // The 4-token block occurs earlier and was followed by four more tokens: a 4-token match with a
            // 4-token chain, and no longer repeat for the incompressible prefix to match against.
            for (int32_t t : {101, 102, 103, 104, 201, 202, 203, 204, 101, 102, 103, 104}) hist.push_back(t);
            mtp_draft::SuffixBypass sb(4);
            sb.commit(hist);
            const auto d = sb.decide();
            VJ_CHECK(d.bypass && d.draft.size() >= 4u);
            constexpr int kRounds = 256;
            double best = 1e9, total = 0.0;
            for (int i = 0; i < kRounds; ++i) {
                const auto t0 = std::chrono::steady_clock::now();
                const auto again = sb.decide();
                const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                VJ_CHECK(again.bypass);
                best = std::min(best, ms);
                total += ms;
            }
            const double mean = total / kRounds;
            std::printf("[PASS] suffix short-circuit: 16K history, mean %.4f ms best %.4f ms (budget %.2f ms)%s\n", mean, best,
                        mtp_draft::kSuffixDecideBudgetMs, kTimingBuild ? "" : " [latency not enforced in this build]");
            if (kTimingBuild) VJ_CHECK(mean < mtp_draft::kSuffixDecideBudgetMs);
        }
        // The same chain through the descriptor's ops table (host-chain kind).
        {
            const spec::DrafterBinding b = test_binding();
            mtp_draft::SuffixDrafter sd(4);
            spec::DrafterDescriptor d;
            VJ_CHECK(spec::bind_descriptor(DrafterKind::kSuffixTrie, b, 4, nullptr, &sd, &d, &err));
            VJ_CHECK(d.self == &sd && d.ops && d.ops->propose);
            sd.commit({1, 2, 3, 4, 1, 2, 3, 4});
            const auto& hist = sd.index().history();
            spec::DraftRequest req;
            req.context = hist.data();
            req.context_len = hist.size();
            req.max_draft = 4;
            spec::DraftOutput out;
            VJ_CHECK(d.ops->propose(d.self, req, &out, &err));
            VJ_CHECK(out.tokens.size() == 4u && out.tokens[0] == 1 && out.tokens[3] == 4);
            const size_t drafted = out.tokens.size();
            // A stale context tail is refused instead of drafting from the wrong position.
            const int32_t stale[1] = {99};
            req.context = stale;
            req.context_len = 1;
            err.clear();
            VJ_CHECK(!d.ops->propose(d.self, req, &out, &err));
            VJ_CHECK(err.find("behind") != std::string::npos);
            VJ_CHECK(out.tokens.empty());  // the refused call cleared nothing stale into the engine
            std::printf("[PASS] suffix drafter ops: %zu drafts through the registry ops table\n", drafted);
        }
    }

    // ---- 5. EVICT expert-union dedup: shared experts stay cached (glc = 0, slc = 0) --------------------
    {
        // Three verify tokens, two MoE layers, top-2: expert 5 is shared by tokens 0 and 2, the rest is single use.
        std::vector<spec_cascade::Routing> cand(3);
        for (auto& c : cand) c.assign(2, {});
        cand[0][0] = {1, 5};
        cand[0][1] = {2, 5};
        cand[1][0] = {7, 9};
        cand[1][1] = {7, 3};
        cand[2][0] = {5, 11};
        cand[2][1] = {2, 13};
        spec_cascade::ExpertDedup dedup;
        spec_cascade::DedupConfig dcfg;
        VJ_CHECK(spec_cascade::expert_union_dedup(cand, 2, 256, 3, dcfg, &dedup, &err));
        VJ_CHECK(dedup.routed == 12u);              // 3 tokens * 2 layers * top-2
        VJ_CHECK(dedup.loads == 10u);               // two duplicate pairs removed
        VJ_CHECK(dedup.shared == 2u && dedup.single == 8u);  // (0,5) and (1,2) are routed by two tokens
        VJ_CHECK(dedup.saved_fraction() > 0.16 && dedup.saved_fraction() < 0.17);

        // Brute force: the unique pair sets, the hit counts and the hint of every pair.
        std::set<std::pair<uint32_t, uint32_t>> uniq;
        std::vector<std::pair<uint32_t, uint32_t>> shared_pairs;
        for (uint32_t t = 0; t < 3; ++t)
            for (uint32_t l = 0; l < 2; ++l)
                for (uint16_t e : cand[t][l]) uniq.insert({l, e});
        VJ_CHECK(uniq.size() == dedup.loads);
        for (uint32_t l = 0; l < 2; ++l) {
            const auto& slots = dedup.layers[l];
            VJ_CHECK(!slots.empty());
            for (size_t i = 1; i < slots.size(); ++i) VJ_CHECK(slots[i - 1].expert < slots[i].expert);
            for (const auto& s : slots) {
                uint32_t hits = 0;
                for (uint32_t t = 0; t < 3; ++t)
                    if (std::find(cand[t][l].begin(), cand[t][l].end(), s.expert) != cand[t][l].end()) ++hits;
                VJ_CHECK(s.hits == hits);
                if (hits >= 2) {
                    // A pair reused inside the pass must stay cached; a non-temporal hint here is a regression.
                    VJ_CHECK(s.glc == 0u && s.slc == 0u);
                } else {
                    VJ_CHECK(s.glc == 1u && s.slc == 0u);  // single use: evict-first
                }
            }
        }
        // The dedup covers exactly the experts expert_union_truncate keeps for the same prefix.
        spec_cascade::ExpertUnion u;
        spec_cascade::UnionBudget budget;
        budget.min_keep = 3;
        VJ_CHECK(spec_cascade::expert_union_truncate(cand, 2, 256, budget, &u, &err));
        VJ_CHECK(u.keep == 3u);
        for (uint32_t l = 0; l < 2; ++l) {
            std::vector<uint16_t> from_dedup;
            for (const auto& s : dedup.layers[l]) from_dedup.push_back(s.expert);
            VJ_CHECK(from_dedup == u.experts[l]);
        }
        // Streaming mode off: no evict-first hint anywhere, shared pairs unchanged.
        dcfg.stream_single_use = false;
        spec_cascade::ExpertDedup quiet;
        VJ_CHECK(spec_cascade::expert_union_dedup(cand, 2, 256, 3, dcfg, &quiet, &err));
        VJ_CHECK(quiet.shared == dedup.shared && quiet.single == dedup.single);
        for (const auto& layer : quiet.layers)
            for (const auto& s : layer) VJ_CHECK(s.glc == 0u && s.slc == 0u);
        std::printf("[PASS] expert dedup: %llu loads from %llu routed, %u shared cached (glc=0 slc=0), %u single-use\n",
                    static_cast<unsigned long long>(dedup.loads), static_cast<unsigned long long>(dedup.routed),
                    dedup.shared, dedup.single);
    }

    std::printf("test_spec_unified: PASS\n");
    return 0;
}

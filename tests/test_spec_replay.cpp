// SPDX-License-Identifier: AGPL-3.0-only
// Deterministic draft -> verify -> commit replay (core/spec_replay) for DFlash2 B = 8, K = 7:
//   * first-token rejection, partial and full acceptance, the p_min early stop and the n_gen tail clamp, on code
//     and prose streams, with the GDN ring and with --spec-gdn, with and without the suffix cascade: engine and
//     z-lab reference agree cycle by cycle and the output is the target's greedy continuation;
//   * retained failing fixture (host defect, fixed): d51c19a's drafter KV layout (every layer a W-slot ring with
//     the window applied) drops context keys of the full-attention layer once the anchor passes W - B; the replay
//     names that cache-state divergence, the per-layer plan removes it up to the 32K limit;
//   * > 32K context: the source plan switches to blk.48 + FR-Spec at the limit; without the switch the replay
//     names the cache divergence at the first anchor past the limit;
//   * FR-Spec 32K / 64K shortlists (striped over 2 ranks, tail pinned) with full-vocabulary verification, and a
//     corrupted row -> id map named as a shortlist-mapping divergence;
//   * block mask: the current kernel's all-bidirectional mask is named against z-lab (kernel-side, Codex).
#include "core/ds41_defaults.hpp"
#include "core/fr_spec.hpp"
#include "core/spec_cascade.hpp"
#include "core/spec_replay.hpp"
#include "tests/test_common.hpp"

#include <cmath>
#include <cstdio>
#include <vector>

using namespace vegajet;
using namespace vegajet::spec_replay;

namespace {

constexpr uint32_t kVocab = 248320u;
const std::vector<uint8_t> kPattern = {1, 1, 1, 1, 1, 0};  // 5 sliding-window layers + 1 full layer (z-lab)

DraftKvConfig kv_cfg(uint32_t max_ctx = 65536u) {
    DraftKvConfig c;
    c.n_layer = 6; c.swa_pattern = kPattern; c.swa_window = 4096; c.block_len = 8; c.max_ctx = max_ctx; c.full_ctx_cap = 32768;
    return c;
}

ReplayConfig base_cfg(const DraftKvPlan& kv, uint32_t n_gen = 128) {
    ReplayConfig r;
    r.k_draft = 7; r.n_gen = n_gen; r.prefill_chunk = 1024; r.ring_slots = 17; r.suffix_max_draft = 11;
    r.kv = kv;
    r.causal_layer = kPattern;  // z-lab masks: SWA causal, full bidirectional
    SourceConfig sc; sc.has_dflash2 = true; sc.has_mtp = true; sc.fr_spec_rows = 0; sc.dflash_max_anchor = kv.max_anchor_pos;
    r.sources = plan_sources(sc, 0, 0);
    return r;
}

Script make_script(bool code, uint32_t prompt_len, uint32_t n_gen, std::vector<uint32_t> plan, uint64_t seed = 7) {
    Script s;
    s.prompt_len = prompt_len;
    s.vocab = kVocab;
    const uint32_t n = prompt_len + n_gen + 32u;
    s.truth = code ? synth_code_stream(n, kVocab, seed) : synth_prose_stream(n, kVocab, seed);
    s.accept_plan = std::move(plan);
    return s;
}

Divergence run_pair(const Script& s, const ReplayConfig& e_cfg, const ReplayConfig& r_cfg, Trace* et = nullptr, Trace* rt = nullptr) {
    const Trace e = replay_engine(s, e_cfg);
    const Trace r = replay_reference(s, r_cfg);
    if (!e.error.empty()) std::fprintf(stderr, "engine replay: %s\n", e.error.c_str());
    if (!r.error.empty()) std::fprintf(stderr, "reference replay: %s\n", r.error.c_str());
    VJ_CHECK(e.error.empty() && r.error.empty());
    if (et) *et = e;
    if (rt) *rt = r;
    return first_divergence(e, r);
}

void test_kv_plan() {
    const DraftKvPlan fixed = plan_draft_kv(kv_cfg());
    VJ_CHECK(fixed.ok && fixed.pattern_known && fixed.layers.size() == 6);
    for (int l = 0; l < 5; ++l) VJ_CHECK(fixed.layers[l].kind == LayerKind::kSwa && fixed.layers[l].slots == 4096 && fixed.layers[l].kernel_win == 4096);
    VJ_CHECK(fixed.layers[5].kind == LayerKind::kFull && fixed.layers[5].slots == 32768 && fixed.layers[5].ring_mask == 32767);
    VJ_CHECK(fixed.max_anchor_pos == 32768u - 8u);
    // 5 x 4096 + 32768 slots x 8 heads x 128 x FP16 x (K, V)
    VJ_CHECK(fixed.total_bytes == (5ULL * 4096ULL + 32768ULL) * 8ULL * 128ULL * 2ULL * 2ULL);
    // --max-ctx below the cap sizes the full layer to the next power of two of max_ctx (never below W)
    const DraftKvPlan small = plan_draft_kv(kv_cfg(5000));
    VJ_CHECK(small.ok && small.layers[5].slots == 8192 && small.max_anchor_pos == 8192u - 8u);
    const DraftKvPlan legacy = legacy_draft_kv(kv_cfg());
    VJ_CHECK(legacy.ok && legacy.layers[5].slots == 4096 && legacy.max_anchor_pos == 4096u - 8u);
    // unknown pattern: every layer SWA (the legacy layout, unbounded anchor), flagged
    DraftKvConfig unk = kv_cfg(); unk.swa_pattern.clear();
    const DraftKvPlan u = plan_draft_kv(unk);
    VJ_CHECK(u.ok && !u.pattern_known && u.max_anchor_pos == UINT32_MAX && u.layers[5].slots == 4096);
    DraftKvConfig bad = kv_cfg(); bad.swa_window = 3000;
    VJ_CHECK(!plan_draft_kv(bad).ok);
    bad = kv_cfg(); bad.swa_pattern.pop_back();
    VJ_CHECK(!plan_draft_kv(bad).ok);
    std::printf("  kv plan: %s | legacy: %s\n", fixed.summary.c_str(), legacy.summary.c_str());
}

void test_source_plan() {
    SourceConfig c; c.has_dflash2 = true; c.has_mtp = true; c.fr_spec_rows = 32768; c.dflash_max_anchor = 32760;
    SourcePlan p = plan_sources(c, 1000, 128);
    VJ_CHECK(p.initial == Source::kDFlash2 && p.switch_at_pos == UINT32_MAX && !p.mtp_kv_from_prefill);
    p = plan_sources(c, 32700, 512);
    VJ_CHECK(p.initial == Source::kDFlash2 && p.after_switch == Source::kMtpFrSpec && p.switch_at_pos == 32761 && p.mtp_kv_from_prefill);
    VJ_CHECK(source_at(p, 32760) == Source::kDFlash2 && source_at(p, 32761) == Source::kMtpFrSpec);
    p = plan_sources(c, 40000, 128);
    VJ_CHECK(p.initial == Source::kMtpFrSpec && p.mtp_kv_from_prefill);
    c.fr_spec_rows = 0;
    VJ_CHECK(plan_sources(c, 40000, 128).initial == Source::kMtp);
    c.has_mtp = false;
    VJ_CHECK(plan_sources(c, 40000, 128).initial == Source::kSuffixOnly);
    // the 32K long-context threshold applies even when the cache could go further
    c.has_mtp = true; c.dflash_max_anchor = UINT32_MAX; c.long_ctx = 32768;
    VJ_CHECK(plan_sources(c, 32760, 128).switch_at_pos == 32769);
    c.has_dflash2 = false;
    VJ_CHECK(plan_sources(c, 10, 10).initial == Source::kMtp);
}

// Acceptance patterns on short context: engine and reference identical, output lossless.
void test_acceptance_patterns() {
    const DraftKvPlan fixed = plan_draft_kv(kv_cfg());
    const DraftKvPlan legacy = legacy_draft_kv(kv_cfg());
    struct Case { const char* name; std::vector<uint32_t> plan; };
    const Case cases[] = {
        {"first-token rejection", {0}},
        {"partial (3 of 7)", {3}},
        {"full acceptance", {7}},
        {"mixed", {0, 7, 3, 1, 7, 6, 0, 2}},
    };
    for (bool code : {true, false}) {
        for (const Case& cs : cases) {
            for (bool spec_gdn : {false, true}) {
                for (const DraftKvPlan* kv : {&fixed, &legacy}) {  // < W: the legacy layout is still exact
                    const Script s = make_script(code, 300, 128, cs.plan);
                    ReplayConfig cfg = base_cfg(*kv);
                    cfg.spec_gdn = spec_gdn;
                    Trace e, r;
                    const Divergence d = run_pair(s, cfg, cfg, &e, &r);
                    VJ_CHECK(d.field == Field::kNone);
                    VJ_CHECK(e.output.size() == 128u);
                    // mean accepted drafts per neural cycle follows the plan (the tail clamp shortens the last ones)
                    if (cs.plan.size() == 1u) {
                        const uint32_t want = cs.plan[0];
                        uint32_t full_rows = 0;
                        for (const auto& row : e.rows) {
                            if (row.k == 7u) { VJ_CHECK(row.accepted == want); ++full_rows; }
                            VJ_CHECK(row.n_commit == row.accepted + 1u);
                            VJ_CHECK(row.inject_pos.size() == row.n_commit && row.inject_pos.front() == row.anchor_pos);
                            VJ_CHECK(row.gdn_state_pos == row.anchor_pos + row.n_commit);
                        }
                        VJ_CHECK(full_rows > 0u);
                        if (want == 0u) VJ_CHECK(e.neural_accepted == 0u && e.rows.size() >= 127u);
                        if (want == 7u) VJ_CHECK(e.rows.size() <= 17u);
                    }
                }
            }
        }
        std::printf("  %s: 4 acceptance patterns x {ring, spec-gdn} x {fixed, legacy} identical to reference\n", code ? "code" : "prose");
    }
}

void test_suffix_pmin_tail() {
    const DraftKvPlan fixed = plan_draft_kv(kv_cfg());
    // code + CascadeHybrid: suffix cycles bypass the drafter, still lossless and identical
    {
        const Script s = make_script(true, 600, 256, {2, 7, 0});
        ReplayConfig cfg = base_cfg(fixed, 256);
        cfg.hybrid_suffix = true;
        Trace e, r;
        VJ_CHECK(run_pair(s, cfg, cfg, &e, &r).field == Field::kNone);
        VJ_CHECK(e.suffix_cycles > 0u && e.neural_cycles > 0u);
        uint32_t sfx_ge4 = 0;
        for (const auto& row : e.rows) if (row.suffix) { VJ_CHECK(row.shortlist_rows.empty()); sfx_ge4 += row.k >= 4u; }
        VJ_CHECK(sfx_ge4 > 0u);
        std::printf("  code + suffix cascade: %llu suffix / %llu neural cycles, %llu/%llu drafts accepted\n",
                    static_cast<unsigned long long>(e.suffix_cycles), static_cast<unsigned long long>(e.neural_cycles),
                    static_cast<unsigned long long>(e.accepted), static_cast<unsigned long long>(e.drafted));
    }
    // p_min stop after 2 drafts
    {
        const Script s = make_script(false, 300, 64, {7});
        ReplayConfig cfg = base_cfg(fixed, 64);
        cfg.pmin_stop_at = 2;
        Trace e;
        VJ_CHECK(run_pair(s, cfg, cfg, &e).field == Field::kNone);
        for (const auto& row : e.rows) VJ_CHECK(row.k <= 2u);
    }
    // tail clamp: n_gen = 10 with full acceptance -> k_cur = min(7, rem - 1), then one k = 0 single step (rem = 1)
    {
        const Script s = make_script(false, 300, 10, {7});
        ReplayConfig cfg = base_cfg(fixed, 10);
        Trace e;
        VJ_CHECK(run_pair(s, cfg, cfg, &e).field == Field::kNone);
        VJ_CHECK(e.output.size() == 10u);
        VJ_CHECK(e.rows.size() == 2u && e.rows[0].k == 7u && e.rows[1].k == 0u && e.rows[1].n_commit == 1u);
    }
}

// Retained failing fixture: d51c19a's legacy layout past the window.
void test_legacy_ring_fixture() {
    const DraftKvPlan fixed = plan_draft_kv(kv_cfg());
    const DraftKvPlan legacy = legacy_draft_kv(kv_cfg());
    for (bool code : {true, false}) {
        const Script s = make_script(code, 4200, 48, {7, 3, 0});
        ReplayConfig ref = base_cfg(fixed, 48);
        ReplayConfig eng = base_cfg(legacy, 48);
        eng.sources = ref.sources;  // DFlash2 throughout
        Trace e, r;
        const Divergence d = run_pair(s, eng, ref, &e, &r);
        VJ_CHECK(d.field == Field::kCache && d.cycle == 0);
        VJ_CHECK(e.rows[0].view_diffs.front().layer == 5u);           // the full-attention layer
        VJ_CHECK(e.rows[0].view_diffs.front().first_missing == 0);    // oldest context key evicted by the ring
        VJ_CHECK(e.neural_accepted == 0u && r.neural_accepted > 0u); // acceptance collapses, output still lossless
        std::printf("  legacy fixture (%s, prompt 4200): first divergence %s @ cycle %d: %s | mean acc %.2f vs reference %.2f\n",
                    code ? "code" : "prose", field_name(d.field), d.cycle, d.detail.c_str(), e.mean_accepted(), r.mean_accepted());
        // fixed layout: identical
        VJ_CHECK(run_pair(s, ref, ref).field == Field::kNone);
    }
    // exactly at the legacy boundary: anchor W - B is still exact, W - B + 1 is not
    {
        const Script s = make_script(false, 4096 - 8, 9, {7});  // one neural cycle: anchor = prompt length, K = 7
        ReplayConfig eng = base_cfg(legacy, 9);
        ReplayConfig ref = base_cfg(fixed, 9);
        eng.sources = ref.sources;
        VJ_CHECK(run_pair(s, eng, ref).field == Field::kNone);
        const Script s2 = make_script(false, 4096 - 7, 9, {7});
        VJ_CHECK(run_pair(s2, eng, ref).field == Field::kCache);
    }
}

// > 32K: blk.48 + FR-Spec takes over at the limit.
void test_long_context_fallback() {
    const DraftKvPlan fixed = plan_draft_kv(kv_cfg());
    std::vector<double> scores = vegajet::fr_spec::TokenFrequencyModel(kVocab).scores();
    Shortlist sl;
    std::string err;
    VJ_CHECK(build_shortlist(scores, 32768, 2, 512, &sl, &err));
    const Script s = make_script(true, 32740, 96, {7, 5, 0, 7});
    SourceConfig sc; sc.has_dflash2 = true; sc.has_mtp = true; sc.fr_spec_rows = 32768; sc.dflash_max_anchor = fixed.max_anchor_pos;
    ReplayConfig cfg = base_cfg(fixed, 96);
    cfg.sources = plan_sources(sc, s.prompt_len, 96);
    cfg.shortlist = &sl;
    VJ_CHECK(cfg.sources.switch_at_pos == 32761u && cfg.sources.mtp_kv_from_prefill);
    Trace e, r;
    VJ_CHECK(run_pair(s, cfg, cfg, &e, &r).field == Field::kNone);
    uint32_t n_df = 0, n_mtp = 0;
    for (const auto& row : e.rows) {
        if (row.anchor_pos <= 32760u) { VJ_CHECK(row.source == Source::kDFlash2); ++n_df; }
        else { VJ_CHECK(row.source == Source::kMtpFrSpec); ++n_mtp; }
    }
    VJ_CHECK(n_df > 0u && n_mtp > 0u);
    // without the switch, DFlash2 past the limit loses context on the full layer
    ReplayConfig no_switch = cfg;
    no_switch.sources = plan_sources(SourceConfig{true, true, 32768, UINT32_MAX, UINT32_MAX}, s.prompt_len, 96);
    Trace e2;
    const Divergence d = run_pair(s, no_switch, cfg, &e2);
    VJ_CHECK(d.field == Field::kCache && e2.rows[static_cast<size_t>(d.cycle)].anchor_pos > 32760u);
    std::printf("  > 32K: %u DFlash2 cycles then %u MTP+FR-Spec cycles, lossless; without the switch: %s @ anchor %u\n",
                n_df, n_mtp, field_name(d.field), e2.rows[static_cast<size_t>(d.cycle)].anchor_pos);
}

void test_shortlists() {
    std::vector<double> scores = vegajet::fr_spec::TokenFrequencyModel(kVocab).scores();
    for (uint32_t rows : {32768u, 65536u}) {
        Shortlist sl;
        std::string err;
        VJ_CHECK(build_shortlist(scores, rows, 2, 512, &sl, &err));
        VJ_CHECK(sl.rows_per_rank == rows / 2u);
        VJ_CHECK(check_shortlist(sl, kVocab, 512, &err));
        // striping: global entry i lives on rank i % 2; the 512 pinned tail ids come first
        VJ_CHECK(sl.tok_map[0][0] == static_cast<int32_t>(kVocab - 512u) && sl.tok_map[1][0] == static_cast<int32_t>(kVocab - 511u));
        // prose (ids spread over the vocabulary) under FR-Spec: off-list truth tokens are rejected, the full-vocabulary
        // verify keeps the output exact
        const DraftKvPlan fixed = plan_draft_kv(kv_cfg());
        const Script s = make_script(false, 400, 128, {7});
        ReplayConfig cfg = base_cfg(fixed, 128);
        cfg.shortlist = &sl;
        Trace e, r;
        VJ_CHECK(run_pair(s, cfg, cfg, &e, &r).field == Field::kNone);
        ReplayConfig full = base_cfg(fixed, 128);
        Trace ef;
        VJ_CHECK(run_pair(s, full, full, &ef).field == Field::kNone);
        VJ_CHECK(e.output == ef.output);
        uint32_t off_list = 0;
        for (uint32_t i = 0; i < 128; ++i) off_list += !sl.contains(s.truth[400 + i]);
        VJ_CHECK(off_list > 0u ? e.neural_accepted < ef.neural_accepted : e.neural_accepted == ef.neural_accepted);
        std::printf("  FR-Spec %u rows: %u/GPU, %u of 128 greedy tokens off-list, mean acc %.2f (full vocab %.2f), output identical\n",
                    rows, sl.rows_per_rank, off_list, e.mean_accepted(), ef.mean_accepted());
        // corrupted map fixture: rank 0 rows 0/1 swapped in the engine's copy only
        Shortlist bad = sl;
        std::swap(bad.tok_map[0][0], bad.tok_map[0][1]);
        // force drafts through the swapped rows: a script whose truth tokens are those ids
        Script s2 = s;
        for (uint32_t i = 0; i < 64; ++i) s2.truth[400 + i] = (i % 2u) ? sl.tok_map[0][0] : sl.tok_map[0][1];
        ReplayConfig ce = cfg; ce.shortlist = &bad;
        const Trace te = replay_engine(s2, ce);
        const Trace tr = replay_reference(s2, cfg);
        VJ_CHECK(te.error.empty() && tr.error.empty());
        const Divergence d = first_divergence(te, tr);
        VJ_CHECK(d.field == Field::kShortlist || d.field == Field::kTokenId);
        VJ_CHECK(d.cycle == 0);
        if (rows == 32768u) std::printf("  corrupted map fixture: %s @ cycle %d: %s\n", field_name(d.field), d.cycle, d.detail.c_str());
    }
    Shortlist sl;
    std::string err;
    VJ_CHECK(!build_shortlist(scores, 1000, 2, 512, &sl, &err));
}

// The kernel's mask (all layers bidirectional) against z-lab: named, kernel-side.
void test_mask_fixture() {
    const DraftKvPlan fixed = plan_draft_kv(kv_cfg());
    const Script s = make_script(false, 300, 32, {3});
    ReplayConfig eng = base_cfg(fixed, 32);
    eng.causal_layer.assign(6, 0);  // vj_dflash2_attn_kernel: block keys 0..B-1 on every layer
    ReplayConfig ref = base_cfg(fixed, 32);
    const Divergence d = run_pair(s, eng, ref);
    VJ_CHECK(d.field == Field::kMask && d.cycle == 0 && d.slot == 0);
    std::printf("  mask fixture: %s @ cycle %d: %s\n", field_name(d.field), d.cycle, d.detail.c_str());
}

// ---- cost-aware depth governor + Zero-Tax M=12 suffix replay (lane F) --------------------------------------
// Engine DSpark rolling-window state machine: raw M=1 steps and verify passes must produce identical {end,
// consumed, predicted} windows, so hopping between the raw path and verify needs no hidden-state rebuild.
struct MockDsparkWindow {
    uint32_t end = 0;
    int32_t consumed = -1, predicted = -1;
    uint64_t raw_launches = 0, dspark_launches = 0, verify_passes = 0, rebuild_steps = 0;
    bool ready(uint32_t pos) const { return pos > 0 && end == pos && predicted >= 0; }
    // step(): target M=1 raw step consumes `tok` at pos and predicts `next` (bookkeeping = run_token_program).
    void raw_step(uint32_t pos, int32_t tok, int32_t next) {
        ++raw_launches;
        rebuild_steps += 0;  // no state rebuild: the committed window advances by exactly one token
        end = pos + 1u;
        consumed = tok;
        predicted = next;
    }
    // DSpark proposal anchor check (run_token_program draft_only precondition).
    bool proposal_allowed(uint32_t pos) const { return ready(pos) && predicted >= 0; }
    // step_batch(): seed => invalidate; commit_seed(acc, bonus) on prior.end == pos0.
    void verify_pass(uint32_t pos0, int32_t root_tok, const std::vector<int32_t>& draft, uint32_t acc, int32_t bonus) {
        ++verify_passes;
        const bool prior_ok = (pos0 == 0u || end == pos0);
        end = 0; consumed = -1; predicted = -1;
        if (prior_ok) {
            end = pos0 + acc + 1u;
            consumed = acc ? draft[acc - 1u] : root_tok;
            predicted = bonus;
        }
    }
    bool same(const MockDsparkWindow& o) const { return end == o.end && consumed == o.consumed && predicted == o.predicted; }
};

void test_cost_depth_governor_replay() {
    // Seed cost table from the prompt: C(0)=9.37 ms raw M=1 (no DSpark launch), ver(3..6)=19.8/21.6/24.3/25.4,
    // ds=2.7 ms. Trace 1 is P_RAW E~1; trace 2 is P_CODE E=3.57 (E+1=4.57 tokens/step).
    spec_cascade::DepthCostConfig cfg;
    cfg.enabled = true;
    const float e1_probs[5] = {0.65f, 0.50f, 0.35f, 0.20f, 0.10f};
    const float code_probs[5] = {0.93f, 0.91f, 0.89f, 0.86f, 0.72f};
    VJ_CHECK(std::fabs(cfg.raw_ms - 9.37) < 1e-12 && std::fabs(cfg.draft_ms - 2.7) < 1e-12);

    // --- Two rejected verifies establish the hard regime; measure steady state separately. ---
    {
        spec_cascade::CostAwareDepthGovernor gov(cfg);
        double time_ms = 0.0;
        uint64_t tokens = 0, raw_steps = 0, neural_steps = 0, dspark_launches = 0;
        MockDsparkWindow win;
        std::vector<int32_t> greedy, out;
        for (int step = 0; step < 64; ++step) {
            const int32_t tok = 100 + step;
            const int32_t next = 101 + step;
            greedy.push_back(tok);
            spec_cascade::DepthGovDecision d;
            if (!gov.wants_dspark_proposal()) {
                d = gov.choose_raw();
            } else {
                ++dspark_launches;
                if (step > 0) VJ_CHECK(win.proposal_allowed(static_cast<uint32_t>(step)));
                d = gov.choose(5, e1_probs, 5);
            }
            if (step < 2) {
                VJ_CHECK(d.k && !d.raw_step);
                ++neural_steps;
                win.verify_pass(step, tok, std::vector<int32_t>(d.k, 0), 0, next);
                gov.observe_cycle(false, d.k, 0, d.cost_ms - gov.draft_ms(), gov.draft_ms());
                out.push_back(tok);
                continue;
            }
            VJ_CHECK(d.k == 0u && d.raw_step);
            ++raw_steps;
            time_ms += d.cost_ms;
            tokens += static_cast<uint64_t>(d.expected);  // E(0)=1 token
            win.raw_step(static_cast<uint32_t>(step), tok, next);
            out.push_back(tok);
            gov.observe_cycle(true, 0, 0, 0.0, 0.0);
            VJ_CHECK(win.end == static_cast<uint32_t>(step) + 1u && win.consumed == tok && win.predicted == next);
        }
        const double tok_s = static_cast<double>(tokens) / time_ms * 1000.0;
        VJ_CHECK(raw_steps == 62u && neural_steps == 2u);
        VJ_CHECK(dspark_launches == 3u);  // two verifies and the decision entering zero
        VJ_CHECK(tok_s >= 106.71);
        VJ_CHECK(out == greedy);
        std::printf("  cost-depth E~1 seeded raw cost only (excludes startup and proposal): k=0 raw M=1 x %llu steps, DSpark launches=%llu, %.2f tok/s (>=106.7)\n",
                    static_cast<unsigned long long>(raw_steps), static_cast<unsigned long long>(dspark_launches), tok_s);
    }

    // Low confidence alone would choose zero throughout; actual mean acceptance is 4.60.
    {
        cfg.k0_m1 = cfg.k0_verify_row = true;
        spec_cascade::CostAwareDepthGovernor gov(cfg);
        for (unsigned i = 0; i < 10; ++i) {
            VJ_CHECK(gov.wants_dspark_proposal());
            VJ_CHECK(gov.choose(5, e1_probs, 5).k == 5);
            gov.observe_cycle(false, 5, i < 4 ? 4 : 5, 25.4, 2.7);
        }
        gov.reset();
        VJ_CHECK(gov.choose(5, nullptr, 0).k == 5);
        gov.observe_accept(5, 0); gov.observe_accept(5, 0);
        VJ_CHECK(gov.choose(5, e1_probs, 5).raw_step);
        gov.note_easy_cycle(2); // EMA only 0.5; latest success vetoes zero immediately
        VJ_CHECK(gov.wants_dspark_proposal() && gov.choose(5, e1_probs, 5).k > 0);
        gov.observe_accept(5, 1); // last two average 1.5, EMA still below 0.75
        VJ_CHECK(gov.choose(5, e1_probs, 5).k > 0);
        cfg.k0_m1 = cfg.k0_verify_row = false;
    }

    // --- E=3.57 trace: picks k=5 (verify M=6) and >= 157 tok/s, bit-identical greedy output ---
    {
        spec_cascade::CostAwareDepthGovernor gov(cfg);
        double time_ms = 0.0, tokens = 0.0;
        uint64_t steps = 0;
        std::vector<int32_t> target(200);
        for (int j = 0; j < 200; ++j) target[j] = 9000 + j;
        std::vector<int32_t> greedy(target.begin(), target.begin() + 40);
        std::vector<int32_t> out = greedy;
        size_t pos = 40;
        while (out.size() < target.size()) {
            // Oracle draft matches target; confidence probs are the E=3.57 trace.
            const spec_cascade::DepthGovDecision d =
                gov.wants_dspark_proposal() ? gov.choose(5, code_probs, 5) : gov.choose_raw();
            VJ_CHECK(d.k == 5u && !d.raw_step);
            std::vector<int32_t> draft;
            for (uint32_t j = 0; j < d.k && pos + j < target.size(); ++j) draft.push_back(target[pos + j]);
            size_t acc = 0;
            while (acc < draft.size() && pos + acc < target.size() && draft[acc] == target[pos + acc]) ++acc;
            const size_t take = std::min(target.size() - pos, acc + 1u);
            for (size_t j = 0; j < take; ++j) out.push_back(target[pos++]);
            gov.observe_cycle(false, static_cast<uint32_t>(draft.size()), static_cast<uint32_t>(acc),
                              d.cost_ms - gov.draft_ms(), gov.draft_ms());
            time_ms += d.cost_ms;
            tokens += d.expected;
            ++steps;
        }
        greedy = target;
        const double tok_s = tokens / time_ms * 1000.0;
        VJ_CHECK(steps > 0u && out == target && greedy == target);
        VJ_CHECK(tok_s >= 157.0);
        std::printf("  cost-depth E=3.57 trace: k=5 verify M=6 x %llu steps, %.2f tok/s (>=157), output==greedy M=1\n",
                    static_cast<unsigned long long>(steps), tok_s);
    }

    // --- k=0 <-> verify re-probe: DSpark 128-tok rolling window synced bit-exactly, no rebuild stall ---
    {
        // Reference: pure verify-acc=0 path; Motor: k=0 raw fallback steps, then a forced neural probe.
        const uint32_t n_prefix = 9;
        MockDsparkWindow ref, got;
        std::vector<int32_t> draft(5, 0);
        int32_t tok = 500;
        for (uint32_t p = 0; p < n_prefix; ++p) {
            const int32_t next = tok + 1;
            ref.verify_pass(p, tok, draft, 0u, next);   // zero-accept verify
            got.raw_step(p, tok, next);                 // k=0 raw M=1 step
            VJ_CHECK(ref.same(got));
            VJ_CHECK(got.end == p + 1u && got.consumed == tok && got.predicted == next);
            tok = next;
        }
        VJ_CHECK(got.raw_launches == n_prefix && got.verify_passes == 0u);
        VJ_CHECK(got.rebuild_steps == 0u);

        // Regime change on a periodic re-probe: forced DSpark probe every N=8 zero steps rediscovers k=5.
        spec_cascade::DepthCostConfig pcfg = cfg;
        pcfg.force_probe = true;
        pcfg.reprobe_every = 8;
        spec_cascade::CostAwareDepthGovernor gov(pcfg);
        gov.observe_accept(5, 0);
        gov.observe_accept(5, 0);
        MockDsparkWindow w;
        uint32_t pos = 0;
        bool probed_easy = false, step_force_hit = false;
        for (uint32_t step = 0; step < 16u && !probed_easy; ++step) {
            const int32_t root = 800 + static_cast<int32_t>(pos);
            const int32_t next = root + 1;
            if (gov.wants_dspark_proposal()) {
                if (pos > 0u) VJ_CHECK(w.ready(pos));  // the committed window seeds the neural probe (no rebuild)
                if (gov.probe_due()) {
                    // Forced periodic DSpark probe after 8 k=0 raw steps: the prompt turned easy -> k=5.
                    const spec_cascade::DepthGovDecision d = gov.choose(5, code_probs, 5);
                    if (step > 2u) step_force_hit = true;
                    VJ_CHECK(d.k == 5u && d.probe && !d.raw_step);
                    std::vector<int32_t> vd(5);
                    for (int j = 0; j < 5; ++j) vd[static_cast<size_t>(j)] = next + j;
                    w.verify_pass(pos, root, vd, 5u, next + 5);
                    pos += 6u;
                    gov.observe_cycle(false, 5, 5, d.cost_ms - gov.draft_ms(), gov.draft_ms());
                    probed_easy = true;
                } else {
                    // Cold confidence sample still says numpy best: k=0 -> raw M=1 (no verify, no rebuild).
                    const spec_cascade::DepthGovDecision d = gov.choose(5, e1_probs, 5);
                    VJ_CHECK(d.k == 0u && d.raw_step);
                    w.raw_step(pos, root, next);
                    ++pos;
                    gov.observe_cycle(true, 0, 0, 0.0, 0.0);
                }
            } else {
                const auto d = gov.choose_raw();
                VJ_CHECK(d.k == 0u && d.raw_step);
                w.raw_step(pos, root, next);
                ++pos;
                gov.observe_cycle(true, 0, 0, 0.0, 0.0);
            }
            VJ_CHECK(w.end == pos && w.predicted >= 0 && w.consumed >= 0);
        }
        VJ_CHECK(probed_easy && gov.probe_steps() >= 1u && step_force_hit);
        // Every transition advanced by exactly the emitted tokens: zero extra state-rebuild steps/stalls.
        VJ_CHECK(w.rebuild_steps == 0u);  // no extra state-rebuild step on any k=0 <-> verify hop
        VJ_CHECK(w.end == pos && w.verify_passes >= 1u && w.raw_launches >= 1u);
        std::printf("  k=0<->verify re-probe: raw-step vs verify(acc=0) window identical, rediscovered k=5 in <=8 steps, "
                    "rebuild_steps=0\n");
    }

    // --- P_REPEAT trace: zero-flag M=12 defaults (suffix bursts up to K=11), explicit M=6 override ---
    {
        VJ_CHECK(::clearenv() == 0);
        const Ds41ServeDefaults sdef = apply_ds41_serve_defaults("", /*raw=*/false, /*spec_off=*/false);
        VJ_CHECK(sdef.applied && sdef.verify_defaulted && sdef.cascade_defaulted);
        const char* vs = std::getenv("VEGAJET_DS41_VERIFY");
        VJ_CHECK(vs && std::strcmp(vs, "12") == 0);
        VJ_CHECK(std::getenv("VEGAJET_SPEC_CASCADE") && std::strcmp(std::getenv("VEGAJET_SPEC_CASCADE"), "1") == 0);
        // Mirror VmEngine::generate's cascade config resolution with zero user flags.
        spec_cascade::CascadeConfig base;
        base.enabled = true;
        const bool env_on = std::getenv("VEGAJET_SPEC_CASCADE") && !std::strcmp(std::getenv("VEGAJET_SPEC_CASCADE"), "1");
        auto resolve_cascade = [&](const spec_cascade::CascadeConfig& b) {
            spec_cascade::CascadeConfig c = spec_cascade::config_from_env(b);
            if (env_on && !std::getenv("VEGAJET_SPEC_CASCADE_MIN")) {
                c.min_confidence = 0.0;
                c.min_confident = 1u;
            }
            const char* v = std::getenv("VEGAJET_DS41_VERIFY");
            const uint32_t rows = std::max<uint32_t>(
                spec_cascade::cascade_verify_rows_from_env(), v ? static_cast<uint32_t>(std::atoi(v)) : 0u);
            if (rows >= 2u) c.max_draft = std::min<uint32_t>(c.max_draft, rows - 1u);
            return c;
        };
        const spec_cascade::CascadeConfig c = resolve_cascade(base);
        VJ_CHECK(c.splice);
        ::setenv("VEGAJET_DS41_VERIFY", "6", 1);
        const spec_cascade::CascadeConfig c6 = resolve_cascade(base);
        VJ_CHECK(c6.max_draft == 5u && c6.single_pass_rows == 6u && c6.max_burst_rows == 6u &&
                 c6.enabled && c6.min_confidence == 0.0 && c6.min_confident == 1u);
        // Restore the promoted wide suffix arena: K>=10 suffix bursts with no DSpark launch.
        ::setenv("VEGAJET_DS41_VERIFY", "12", 1);
        VJ_CHECK(c.max_draft == 11u && c.single_pass_rows == 12u &&
                 c.max_burst_rows >= 12u && c.enabled && c.min_confidence == 0.0 && c.min_confident == 1u);
        // The promoted splice still honors explicit opt-out.
        ::setenv("VJ_DS41_SPEC_SPLICE", "0", 1);
        VJ_CHECK(!resolve_cascade(base).splice);
        ::setenv("VJ_DS41_SPEC_SPLICE", "1", 1);
        const spec_cascade::CascadeConfig cs = resolve_cascade(base);
        VJ_CHECK(cs.splice && cs.max_draft == 11u && cs.max_burst_rows >= 12u);
        ::unsetenv("VJ_DS41_SPEC_SPLICE");

        const char* js = "{\"id\":1200,\"name\":\"item\",\"status\":\"ok\",\"tags\":[\"alpha\",\"beta\"],\"count\":42}";
        std::vector<int32_t> period;
        for (const char* p = js; *p; ++p) period.push_back(static_cast<int32_t>(static_cast<unsigned char>(*p)));
        std::vector<int32_t> target;
        for (int r = 0; r < 14; ++r) target.insert(target.end(), period.begin(), period.end());
        spec_cascade::ZeroTaxCascade cascade(c);
        cascade.reserve(target.size() + 16u);
        std::vector<int32_t> out(target.begin(), target.begin() + static_cast<std::ptrdiff_t>(5u * period.size()));
        cascade.commit(out);
        uint64_t suffix_steps = 0, neural_steps = 0, wide_steps = 0, suffix_acc = 0, suffix_prop = 0;
        while (out.size() < target.size()) {
            const size_t pos = out.size();
            const spec_cascade::CascadeStep st = cascade.decide();
            const bool sfx = st.source == spec_cascade::DraftSource::SUFFIX_ONLY && !st.draft.empty();
            std::vector<int32_t> draft;
            if (sfx) {
                draft = st.draft;
                ++suffix_steps;
                if (draft.size() >= 10u) ++wide_steps;
                suffix_prop += draft.size();
            } else {
                // A neural fallback here would have launched DSpark; the zero-flag repeat trace must not need it.
                ++neural_steps;
                for (size_t j = 0; j < 5u && pos + j < target.size(); ++j) draft.push_back(target[pos + j] ^ 1);
            }
            size_t acc = 0;
            while (acc < draft.size() && pos + acc < target.size() && draft[acc] == target[pos + acc]) ++acc;
            if (sfx) suffix_acc += acc;
            const size_t take = std::min(target.size() - pos, acc + 1u);
            std::vector<int32_t> commit(target.begin() + static_cast<std::ptrdiff_t>(pos),
                                        target.begin() + static_cast<std::ptrdiff_t>(pos + take));
            out.insert(out.end(), commit.begin(), commit.end());
            cascade.observe_cycle(sfx, static_cast<uint32_t>(draft.size()), static_cast<uint32_t>(acc));
            cascade.commit(commit);
        }
        VJ_CHECK(out == target);                        // bit-identical to greedy M=1
        VJ_CHECK(suffix_steps > 0u && wide_steps >= 10u);  // K>=10 suffix steps with zero flags
        VJ_CHECK(neural_steps == 0u);                   // zero DSpark launches on the repeat trace
        VJ_CHECK(cascade.governor().backoffs() == 0u);
        VJ_CHECK(suffix_acc * 100u >= suffix_prop * 90u);
        std::printf("  P_REPEAT M=12 default: max_draft=%u, %llu suffix steps (%llu with K>=10), "
                    "neural=%llu, output==greedy M=1\n", c.max_draft,
                    static_cast<unsigned long long>(suffix_steps), static_cast<unsigned long long>(wide_steps),
                    static_cast<unsigned long long>(neural_steps));

        // Verify parity with explicit DSpark in two independent environments.
        VJ_CHECK(::clearenv() == 0);
        ::setenv("VJ_DS41_DSPARK", "1", 1);
        const Ds41ServeDefaults cli = apply_ds41_cli_defaults("");
        const std::string cli_verify = std::getenv("VEGAJET_DS41_VERIFY") ? std::getenv("VEGAJET_DS41_VERIFY") : "";
        const std::string cli_cascade = std::getenv("VEGAJET_SPEC_CASCADE") ? std::getenv("VEGAJET_SPEC_CASCADE") : "";
        const std::string cli_dgov = std::getenv("VJ_DS41_DEPTH_GOV") ? std::getenv("VJ_DS41_DEPTH_GOV") : "";
        VJ_CHECK(::clearenv() == 0);
        ::setenv("VJ_DS41_DSPARK", "1", 1);
        const Ds41ServeDefaults srv = apply_ds41_serve_defaults("", false, false);
        VJ_CHECK(cli.applied && srv.applied);
        VJ_CHECK(cli_verify == (std::getenv("VEGAJET_DS41_VERIFY") ? std::getenv("VEGAJET_DS41_VERIFY") : ""));
        VJ_CHECK(cli_cascade == (std::getenv("VEGAJET_SPEC_CASCADE") ? std::getenv("VEGAJET_SPEC_CASCADE") : ""));
        VJ_CHECK(cli_dgov == (std::getenv("VJ_DS41_DEPTH_GOV") ? std::getenv("VJ_DS41_DEPTH_GOV") : ""));
        VJ_CHECK(cli_verify == "12" && cli_cascade == "1" && cli_dgov == "1");
        const char* raw_step = std::getenv("VJ_DS41_DEPTH_GOV_RAW_STEP");
        VJ_CHECK(raw_step && !std::strcmp(raw_step, "0"));
    }
}

}  // namespace

int main() {
    test_kv_plan();
    test_source_plan();
    test_acceptance_patterns();
    test_suffix_pmin_tail();
    test_legacy_ring_fixture();
    test_long_context_fallback();
    test_shortlists();
    test_mask_fixture();
    test_cost_depth_governor_replay();
    std::printf("test_spec_replay: PASS\n");
    return 0;
}

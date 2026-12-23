// SPDX-License-Identifier: AGPL-3.0-only
// Offline CPU tests for the DS41 DSpark serving stack pieces:
//   1. VEGAJET_DSPARK_P_MIN cumulative confidence truncation (K = 1..5 => M = 2..6);
//   2. the balanced 3-way striped 32K draft-head shortlist (10944/10944/10880), binary DSPK and FR-Spec text table;
//   3. Zero-Tax Suffix Cascade SUFFIX_ONLY bursts up to M=6 / M=8 (chunked verify) with exact greedy parity and
//      lossless fallback to the neural/DSpark drafter;
//   4. VEGAJET_SPEC_CASCADE=1 high-confidence SUFFIX_ONLY bursts M=8..12 via chained lean m4/m6 passes
//      (M=8 -> 4+4, M=10 -> 6+4, M=12 -> 6+6) behind VEGAJET_SPEC_CASCADE_MAX (default safe cap 6, opt-in <=12).
#include "core/dspark_shortlist.hpp"
#include "core/spec_cascade.hpp"
#include "tests/test_common.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <set>
#include <string>
#include <vector>
#include <unistd.h>

using namespace vegajet;

namespace {

float logit_of(double p) { return static_cast<float>(std::log(p / (1.0 - p))); }

uint32_t chunked_greedy_accept(const std::vector<int32_t>& draft, const std::vector<int32_t>& target,
                               size_t pos, uint32_t max_verify_rows, uint64_t* chunks) {
    if (max_verify_rows < 2u) max_verify_rows = 2u;
    // A device pass handles at most M=6 rows (the separated m4/m6 verify kernels); M=7..8 split into chunks.
    const uint32_t chunk_rows = std::min<uint32_t>(max_verify_rows, 6u);
    size_t acc = 0;
    while (acc < draft.size()) {
        const size_t batch = std::min<size_t>(draft.size() - acc, chunk_rows - 1u);
        if (chunks) ++*chunks;
        size_t local = 0;
        while (local < batch && pos + acc + local < target.size() &&
               draft[acc + local] == target[pos + acc + local])
            ++local;
        acc += local;
        if (local < batch) break;  // mismatch inside this verify chunk
    }
    return static_cast<uint32_t>(acc);
}

struct SimStats {
    uint64_t cycles = 0, suffix_cycles = 0, neural_cycles = 0, verify_chunks = 0;
    uint32_t max_draft = 0, max_m = 0;
    std::set<uint32_t> draft_sizes;
};

// Chained m4/m6 greedy acceptance for one planned SUFFIX_ONLY burst. `plan.rows == 1 + drafts` and the pass
// widths sum to plan.rows. Each pass after the first continues from the previous pass's accepted bonus token;
// a mismatch stops immediately with the verifier's own bonus token committed, so the emitted stream is exact.
uint32_t chained_greedy_accept(const std::vector<int32_t>& draft, const std::vector<int32_t>& target,
                               size_t pos, const spec_cascade::BurstPlan& plan, uint64_t* passes_run) {
    if (plan.empty()) return 0;
    const size_t K = std::min<size_t>(draft.size(), plan.drafts());
    size_t start = 0;
    uint32_t committed = 0;
    for (size_t pi = 0; pi < plan.passes.size(); ++pi) {
        if (passes_run) ++*passes_run;
        const uint32_t r = plan.passes[pi];
        const size_t checks = std::min<size_t>(r > 0 ? r - 1u : 0u, K - std::min(K, start));
        size_t local = 0;
        while (local < checks && pos + start + local < target.size() &&
               draft[start + local] == target[pos + start + local])
            ++local;
        committed += static_cast<uint32_t>(local);
        const size_t bonus_idx = start + local;
        if (local < checks) {  // mismatch inside this pass: verifier bonus token is committed and we stop
            if (pos + bonus_idx < target.size()) ++committed;
            return committed;
        }
        if (pi + 1u == plan.passes.size()) {  // final pass: its bonus token is the verifier's own token
            if (pos + bonus_idx < target.size()) ++committed;
            return committed;
        }
        // Boundary between chained passes: the bonus token is committed; the next pass runs only if it equals
        // the next draft (which becomes that pass's committed root).
        if (pos + bonus_idx >= target.size()) return committed;
        ++committed;
        if (bonus_idx >= K || target[pos + bonus_idx] != draft[bonus_idx]) return committed;
        start = bonus_idx + 1u;
    }
    return committed;
}

// Simulate the M=8..12 suffix bursts with chained plan splitting (no neural drafter on suffix streaks).
struct BurstSimStats {
    uint64_t cycles = 0, suffix_cycles = 0, neural_cycles = 0, chain_passes = 0;
    uint32_t max_m = 0, max_draft = 0, max_passes = 0;
    bool saw_plan = false;
};

BurstSimStats simulate_burst(const std::vector<int32_t>& target, size_t prompt, spec_cascade::CascadeConfig cfg,
                             const std::vector<uint32_t>& expected_passes, std::vector<int32_t>* out) {
    spec_cascade::ZeroTaxCascade cascade(cfg);
    cascade.reserve(target.size() + 16);
    out->assign(target.begin(), target.begin() + static_cast<std::ptrdiff_t>(prompt));
    cascade.commit(*out);
    BurstSimStats st;
    while (out->size() < target.size()) {
        const size_t pos = out->size();
        const size_t rem = target.size() - pos;
        const auto step = cascade.decide();
        std::vector<int32_t> draft;
        if (step.source == spec_cascade::DraftSource::SUFFIX_ONLY && !step.draft.empty()) {
            ++st.suffix_cycles;
            const size_t cap = std::min<size_t>({step.burst.drafts() ? step.burst.drafts() : step.draft.size(),
                                                 step.draft.size(), rem});
            draft.assign(step.draft.begin(), step.draft.begin() + static_cast<std::ptrdiff_t>(cap));
            const uint32_t m = static_cast<uint32_t>(1u + draft.size());
            st.max_m = std::max(st.max_m, m);
            st.max_draft = std::max(st.max_draft, static_cast<uint32_t>(draft.size()));
            st.max_passes = std::max(st.max_passes, static_cast<uint32_t>(step.burst.passes.size()));
            if (!expected_passes.empty() && draft.size() == cfg.max_draft && draft.size() + 1u <= target.size() - pos) {
                VJ_CHECK(step.burst.rows == m);
                VJ_CHECK(step.burst.passes == expected_passes);
                VJ_CHECK(step.burst.chained());
                VJ_CHECK(step.burst.max_pass_rows() <= spec_cascade::kLeanPassMaxRows);
                st.saw_plan = true;
            }
            const uint32_t acc = chained_greedy_accept(draft, target, pos, step.burst, &st.chain_passes);
            const size_t take = std::min(rem, static_cast<size_t>(acc));
            for (size_t j = 0; j < take; ++j) out->push_back(target[pos + j]);
            cascade.commit(std::vector<int32_t>(out->end() - static_cast<std::ptrdiff_t>(take), out->end()));
        } else {
            ++st.neural_cycles;
            // Oracle neural fallback (not expected on repetitive suffix streaks, kept so the loop always advances).
            const size_t take = std::min<size_t>(6u, rem);
            for (size_t j = 0; j < take; ++j) out->push_back(target[pos + j]);
            cascade.commit(std::vector<int32_t>(out->end() - static_cast<std::ptrdiff_t>(take), out->end()));
        }
        ++st.cycles;
    }
    VJ_CHECK(*out == target);
    return st;
}

struct SimDrafter {
    std::vector<float> conf_logits;  // cyclic per-slot raw confidence logits
    spec_cascade::DsparkConfidenceConfig dconf;
};

SimStats simulate(const std::vector<int32_t>& target, size_t prompt, spec_cascade::CascadeConfig cfg,
                  const SimDrafter& drafter, uint32_t max_verify_rows, bool chunked_verify,
                  std::vector<int32_t>* out) {
    spec_cascade::ZeroTaxCascade cascade(cfg);
    cascade.reserve(target.size() + 16);
    out->assign(target.begin(), target.begin() + static_cast<std::ptrdiff_t>(prompt));
    cascade.commit(*out);
    SimStats st;
    spec_cascade::DsparkConfidenceConfig dconf = drafter.dconf;
    dconf.max_keep = std::max(1u, std::min(dconf.max_keep, max_verify_rows - 1u));
    while (out->size() < target.size()) {
        const size_t pos = out->size();
        const size_t rem = target.size() - pos;
        std::vector<int32_t> draft;
        const auto step = cascade.decide();
        if (step.source == spec_cascade::DraftSource::SUFFIX_ONLY && !step.draft.empty()) {
            const size_t cap = std::min<size_t>({step.draft.size(), cfg.max_draft, rem});
            draft.assign(step.draft.begin(), step.draft.begin() + static_cast<std::ptrdiff_t>(cap));
            ++st.suffix_cycles;
        } else {
            ++st.neural_cycles;
            const size_t cap = std::min<size_t>({static_cast<size_t>(5), rem, static_cast<size_t>(max_verify_rows - 1u)});
            for (size_t j = 0; j < cap; ++j) draft.push_back(target[pos + j]);  // oracle neural drafter
            if (!draft.empty() && dconf.p_min > 0.0) {
                std::vector<float> logs(draft.size());
                for (size_t j = 0; j < logs.size(); ++j)
                    logs[j] = drafter.conf_logits.empty() ? 3.0f : drafter.conf_logits[j % drafter.conf_logits.size()];
                draft = spec_cascade::dspark_truncate_draft(draft, logs.data(), dconf);
            }
        }
        if (draft.size() > max_verify_rows - 1u) draft.resize(max_verify_rows - 1u);
        const uint32_t m = static_cast<uint32_t>(1u + draft.size());
        st.max_draft = std::max(st.max_draft, static_cast<uint32_t>(draft.size()));
        st.max_m = std::max(st.max_m, m);
        st.draft_sizes.insert(static_cast<uint32_t>(draft.size()));
        uint32_t acc = 0;
        if (chunked_verify) {
            acc = chunked_greedy_accept(draft, target, pos, max_verify_rows, &st.verify_chunks);
        } else {
            ++st.verify_chunks;
            while (acc < draft.size() && pos + acc < target.size() && draft[acc] == target[pos + acc]) ++acc;
        }
        // Accepted drafts + the target's own bonus token; this is the exact greedy stream.
        const size_t take = std::min(target.size() - pos, static_cast<size_t>(acc) + 1u);
        for (size_t j = 0; j < take; ++j) out->push_back(target[pos + j]);
        cascade.commit(std::vector<int32_t>(out->end() - static_cast<std::ptrdiff_t>(take), out->end()));
        ++st.cycles;
    }
    VJ_CHECK(*out == target);
    return st;
}

std::vector<int32_t> repetitive_stream(size_t n) {
    // Periodic code/tool-call streak: a long suffix match is available every cycle.
    const std::vector<int32_t> pat = {10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21};
    std::vector<int32_t> s;
    s.reserve(n);
    while (s.size() < n) s.insert(s.end(), pat.begin(), pat.end());
    s.resize(n);
    return s;
}

std::vector<int32_t> suffix_then_new_stream(size_t n) {
    std::vector<int32_t> s;
    const std::vector<int32_t> pat = {40, 41, 42, 43, 44, 45, 46, 47};
    while (s.size() < n / 2) s.insert(s.end(), pat.begin(), pat.end());
    int32_t t = 5000;
    while (s.size() < n) s.push_back(t++);  // never seen before -> no suffix match, neural fallback
    return s;
}

}  // namespace

int main(int argc, char** argv) {
    uint64_t checks = 0;

    // ---- 1. VEGAJET_DSPARK_P_MIN confidence schedule ----
    {
        std::string note;
        VJ_CHECK(unsetenv(spec_cascade::kDsparkPMinEnv) == 0);
        VJ_CHECK(spec_cascade::dspark_confidence_from_env({}, &note).p_min == 0.0 && note.empty());
        VJ_CHECK(setenv(spec_cascade::kDsparkPMinEnv, "0.65", 1) == 0);
        auto ec = spec_cascade::dspark_confidence_from_env({}, &note);
        VJ_CHECK(std::fabs(ec.p_min - 0.65) < 1e-12 && note.empty());
        VJ_CHECK(setenv(spec_cascade::kDsparkPMinEnv, "0", 1) == 0 &&
                 spec_cascade::dspark_confidence_from_env({}, &note).p_min == 0.0 && note.empty());
        VJ_CHECK(setenv(spec_cascade::kDsparkPMinEnv, "1.5", 1) == 0 &&
                 spec_cascade::dspark_confidence_from_env({}, &note).p_min == 0.0 && !note.empty());
        VJ_CHECK(setenv(spec_cascade::kDsparkPMinEnv, "abc", 1) == 0 &&
                 spec_cascade::dspark_confidence_from_env({}, &note).p_min == 0.0 && !note.empty());
        VJ_CHECK(unsetenv(spec_cascade::kDsparkPMinEnv) == 0);
        checks += 2;

        spec_cascade::DsparkConfidenceConfig cfg;
        cfg.p_min = 0.65;
        const float high[8] = {3.0f, 3.0f, 3.0f, 3.0f, 3.0f, 3.0f, 3.0f, 3.0f};
        VJ_CHECK(spec_cascade::dspark_confidence_keep_logits(high, 8, cfg) == 5u);  // max_keep=5
        const float mixed[5] = {logit_of(0.9), logit_of(0.8), logit_of(0.5), 3.0f, 3.0f};
        VJ_CHECK(spec_cascade::dspark_confidence_keep_logits(mixed, 5, cfg) == 2u);  // .72 >= .65, .36 < .65
        const float low[5] = {-5.0f, 3.0f, 3.0f, 3.0f, 3.0f};
        VJ_CHECK(spec_cascade::dspark_confidence_keep_logits(low, 5, cfg) == 1u);    // K=1 floor => M=2
        auto cfg2 = cfg;
        cfg2.min_keep = 2;
        VJ_CHECK(spec_cascade::dspark_confidence_keep_logits(low, 5, cfg2) == 2u);
        auto off = cfg;
        off.p_min = 0.0;
        VJ_CHECK(spec_cascade::dspark_confidence_keep_logits(mixed, 5, off) == 5u);
        // Probability form and logit form agree, and NaN confidence cuts the tail.
        const float probs[5] = {0.9f, 0.8f, 0.5f, 0.9f, 0.9f};
        VJ_CHECK(spec_cascade::dspark_confidence_keep_probs(probs, 5, cfg) == 2u);
        const float nanl[5] = {std::nanf(""), 3.0f, 3.0f, 3.0f, 3.0f};
        VJ_CHECK(spec_cascade::dspark_confidence_keep_logits(nanl, 5, cfg) == 1u);
        VJ_CHECK(spec_cascade::dspark_confidence_keep_logits(low, 5, cfg) >= 1u &&
                 spec_cascade::dspark_confidence_keep_logits(low, 5, cfg) <= 5u);
        // Truncate a 1..5 slot draft vector; M = K + 1 stays in 2..6.
        const std::vector<int32_t> d1 = {101, 102, 103, 104, 105};
        VJ_CHECK(spec_cascade::dspark_truncate_draft(d1, mixed, cfg) == std::vector<int32_t>({101, 102}));
        VJ_CHECK(spec_cascade::dspark_truncate_draft(d1, high, cfg).size() == 5u);
        VJ_CHECK(spec_cascade::dspark_truncate_draft(d1, low, cfg) == std::vector<int32_t>({101}));
        // Verify width env controls the cascade draft budget (M=6 -> K=5, M=8 -> K=7).
        VJ_CHECK(unsetenv("VEGAJET_LING_VERIFY") == 0 && unsetenv(spec_cascade::kDs41VerifyEnv) == 0);
        VJ_CHECK(spec_cascade::cascade_verify_rows_from_env() == 0u);
        VJ_CHECK(setenv(spec_cascade::kDs41VerifyEnv, "6", 1) == 0 &&
                 spec_cascade::config_from_env({}, &note).max_draft == 5u);
        VJ_CHECK(setenv(spec_cascade::kDs41VerifyEnv, "8", 1) == 0 &&
                 spec_cascade::cascade_verify_rows_from_env() == 8u &&
                 spec_cascade::config_from_env({}, &note).max_draft == 7u);
        VJ_CHECK(setenv(spec_cascade::kDs41VerifyEnv, "12", 1) == 0 &&
                 spec_cascade::cascade_verify_rows_from_env() == 12u &&
                 spec_cascade::config_from_env({}, &note).single_pass_rows == 12u);
        VJ_CHECK(setenv(spec_cascade::kDs41VerifyEnv, "13", 1) == 0 &&
                 spec_cascade::cascade_verify_rows_from_env() == 0u);  // out of range ignored
        VJ_CHECK(unsetenv(spec_cascade::kDs41VerifyEnv) == 0);
        VJ_CHECK(setenv("VJ_DS41_VERIFY_M12", "1", 1) == 0);
        VJ_CHECK(spec_cascade::config_from_env({}).max_draft == 11u);
        VJ_CHECK(setenv(spec_cascade::kDs41VerifyEnv, "6", 1) == 0);
        VJ_CHECK(spec_cascade::config_from_env({}).max_draft == 5u);
        VJ_CHECK(unsetenv(spec_cascade::kDs41VerifyEnv) == 0);
        VJ_CHECK(unsetenv("VJ_DS41_VERIFY_M12") == 0);
        checks += 8;
    }

    // ---- 2. Balanced 3-way striped 32K draft-head shortlist ----
    {
        const auto want = dspark::balanced_rank_counts(32768u, 3u);
        VJ_CHECK(want.size() == 3u && want[0] == 10944u && want[1] == 10944u && want[2] == 10880u);
        VJ_CHECK(dspark::balanced_rank_counts(32768u, 2u) == std::vector<uint32_t>({16384u, 16384u}));
        VJ_CHECK(dspark::balanced_rank_counts(10u, 3u) == std::vector<uint32_t>({4u, 3u, 3u}));
        const std::string path = argc > 1 ? argv[1] : "tests/data/dspark_shortlist_32k.bin";
        dspark::Shortlist sl;
        std::string why;
        VJ_CHECK(dspark::load(path, &sl, &why));
        VJ_CHECK(sl.n == 32768u && sl.vocab == 129280u && sl.n_ranks == 3u && dspark::balanced(sl));
        VJ_CHECK(sl.rank_count == want);
        VJ_CHECK(sl.rank_offset[0] == 0u && sl.rank_offset[1] == 10944u && sl.rank_offset[2] == 21888u);
        for (uint32_t r = 0; r < 3u; ++r) {
            VJ_CHECK(!sl.rank_rows[r].empty() && sl.rank_rows[r].size() == sl.rank_count[r]);
            for (uint32_t i = 0; i < sl.rank_count[r]; ++i)
                VJ_CHECK(sl.rank_rows[r][i] == sl.ids[sl.rank_offset[r] + i]);
        }
        VJ_CHECK(sl.ids.front() == 0u && sl.inverse[sl.ids[100]] == 100u);
        // object selection: draft head only
        VJ_CHECK(std::string(dspark::kObject) == "vj_dspark_shortlist_argmax.hsaco");
        VJ_CHECK(unsetenv(dspark::kEnvVar) == 0 && dspark::object_if_armed() == nullptr);
        VJ_CHECK(setenv(dspark::kEnvVar, path.c_str(), 1) == 0 &&
                 std::string(dspark::object_if_armed()) == "vj_dspark_shortlist_argmax.hsaco");
        VJ_CHECK(unsetenv(dspark::kEnvVar) == 0);

        // A Rank-0-only / imbalanced shortlist is refused (never a solo Rank-0 draft head).
        {
            std::ifstream in(path, std::ios::binary);
            std::vector<char> b((std::istreambuf_iterator<char>(in)), {});
            VJ_CHECK(b.size() > 128u);
            const uint32_t off0 = 0u, off1 = 32768u, off2 = 32768u;
            const uint32_t c0 = 32768u, c1 = 0u, c2 = 0u;
            std::memcpy(b.data() + 24, &off0, 4); std::memcpy(b.data() + 28, &off1, 4); std::memcpy(b.data() + 32, &off2, 4);
            std::memcpy(b.data() + 36, &c0, 4); std::memcpy(b.data() + 40, &c1, 4); std::memcpy(b.data() + 44, &c2, 4);
            char tmp[] = "dspark-shortlist-solo-XXXXXX";
            const int fd = mkstemp(tmp);
            VJ_CHECK(fd >= 0);
            close(fd);
            std::ofstream out(tmp, std::ios::binary);
            out.write(b.data(), static_cast<std::streamsize>(b.size()));
            out.close();
            dspark::Shortlist bad;
            std::string berr;
            VJ_CHECK(!dspark::load(tmp, &bad, &berr) && !berr.empty());
            std::remove(tmp);
        }
        checks += 6;

        // Validate the FR-Spec text arm without relying on another checkout's files.
        char text_path[] = "dspark-frspec-XXXXXX";
        const int fd = mkstemp(text_path);
        VJ_CHECK(fd >= 0);
        auto* text = fdopen(fd, "w");
        VJ_CHECK(text != nullptr);
        std::fprintf(text, "# vocab %u\n", sl.vocab);
        for (auto it = sl.ids.rbegin(); it != sl.ids.rend(); ++it) std::fprintf(text, "%u\n", *it);
        std::fclose(text);
        dspark::Shortlist tsl;
        std::string terr;
        VJ_CHECK(dspark::load(text_path, &tsl, &terr));
        std::remove(text_path);
        VJ_CHECK(tsl.vocab == sl.vocab && tsl.rank_rows == sl.rank_rows && dspark::balanced(tsl));
    }

    // ---- 3. SUFFIX_ONLY burst (M=6 and chunked M=8) with exact greedy parity ----
    {
        spec_cascade::CascadeConfig cfg;
        cfg.enabled = true;
        cfg.max_draft = 5;
        cfg.min_match = 4;
        cfg.min_confidence = 0.0;
        cfg.min_confident = 1;
        const auto target = repetitive_stream(600);
        SimDrafter dr;  // neural fallback unused on the repetitive streak
        std::vector<int32_t> out;
        const SimStats s6 = simulate(target, 128, cfg, dr, 6, false, &out);
        VJ_CHECK(s6.suffix_cycles > 0u && s6.neural_cycles == 0u);
        VJ_CHECK(s6.max_m <= 6u && s6.max_draft == 5u && s6.draft_sizes.count(5u) == 1u);
        VJ_CHECK(out == target);

        cfg.max_draft = 7;  // M=8, chunked verify in <=6-row chunks
        const SimStats s8 = simulate(target, 128, cfg, dr, 8, true, &out);
        VJ_CHECK(s8.suffix_cycles > 0u && s8.neural_cycles == 0u);
        VJ_CHECK(s8.max_m <= 8u && s8.max_draft == 7u && s8.draft_sizes.count(7u) == 1u);
        VJ_CHECK(s8.verify_chunks > s8.cycles);  // M=8 bursts really split into multiple verify chunks
        VJ_CHECK(out == target);

        // Repetitive prefix then unseen tokens: suffix burst falls back to the neural drafter losslessly.
        const auto mixed_target = suffix_then_new_stream(600);
        cfg.max_draft = 5;
        const SimStats sf = simulate(mixed_target, 128, cfg, dr, 6, false, &out);
        VJ_CHECK(sf.suffix_cycles > 0u && sf.neural_cycles > 0u && sf.max_m <= 6u);
        VJ_CHECK(out == mixed_target);
        std::printf("[ds41_dspark_cascade] suffix burst: M<=6 %.1f%% suffix-only, M<=8 chunked %.1f%% suffix-only, fallback %llu cycles\n",
                    100.0 * double(s6.suffix_cycles) / double(s6.cycles),
                    100.0 * double(s8.suffix_cycles) / double(s8.cycles),
                    static_cast<unsigned long long>(sf.cycles));
        checks += 5;
    }

    // ---- 4. DSpark confidence truncation in the neural draft loop (and on top of suffix cascade) ----
    {
        spec_cascade::CascadeConfig cfg;  // cascade disabled -> all neural
        cfg.enabled = false;
        SimDrafter dr;
        dr.conf_logits = {logit_of(0.95), logit_of(0.90), logit_of(0.50), logit_of(0.95), logit_of(0.95)};
        dr.dconf.p_min = 0.65;
        const auto target = repetitive_stream(400);
        std::vector<int32_t> out;
        const SimStats sc = simulate(target, 64, cfg, dr, 6, false, &out);
        VJ_CHECK(sc.neural_cycles > 0u && sc.suffix_cycles == 0u);
        VJ_CHECK(sc.max_draft == 2u && sc.draft_sizes.count(2u) == 1u);  // .95*.90=.855 >= .65; *.50=.427 < .65
        VJ_CHECK(sc.max_m <= 3u);
        VJ_CHECK(out == target);

        dr.dconf.p_min = 0.0;
        const SimStats full = simulate(target, 64, cfg, dr, 6, false, &out);
        VJ_CHECK(full.max_draft == 5u && full.max_m == 6u && out == target);

        // DSpark confidence scheduling + Zero-Tax Suffix Cascade together: suffix skips the drafter on streaks,
        // neural cycles obey the cumulative survival truncation, output stays exactly greedy.
        cfg.enabled = true;
        cfg.max_draft = 5;
        cfg.min_match = 4;
        cfg.min_confidence = 0.0;
        cfg.min_confident = 1;
        dr.dconf.p_min = 0.65;
        const auto mixed = suffix_then_new_stream(400);
        const SimStats both = simulate(mixed, 128, cfg, dr, 6, false, &out);
        VJ_CHECK(both.suffix_cycles > 0u && both.neural_cycles > 0u && both.max_m <= 6u && out == mixed);
        checks += 4;
    }

    // ---- 5. SUFFIX_ONLY M=8..12 bursts via chained lean m4/m6 passes (VEGAJET_SPEC_CASCADE_MAX) ----
    {
        using spec_cascade::plan_burst;
        auto bp8 = plan_burst(8u);
        VJ_CHECK(bp8.rows == 8u && bp8.drafts() == 7u && bp8.chained() && bp8.n_passes() == 2u);
        VJ_CHECK(bp8.passes == std::vector<uint32_t>({4u, 4u}) && bp8.max_pass_rows() == 4u);
        auto bp10 = plan_burst(10u);
        VJ_CHECK(bp10.rows == 10u && bp10.passes == std::vector<uint32_t>({6u, 4u}) && bp10.max_pass_rows() == 6u);
        auto bp12 = plan_burst(12u);
        VJ_CHECK(bp12.rows == 12u && bp12.passes == std::vector<uint32_t>({6u, 6u}) && bp12.max_pass_rows() == 6u);
        VJ_CHECK(plan_burst(4u).passes == std::vector<uint32_t>({4u}) && !plan_burst(4u).chained());
        VJ_CHECK(plan_burst(6u).passes == std::vector<uint32_t>({6u}) && !plan_burst(6u).chained());
        VJ_CHECK(plan_burst(7u).passes == std::vector<uint32_t>({4u, 3u}));
        VJ_CHECK(plan_burst(9u).passes == std::vector<uint32_t>({4u, 5u}));
        VJ_CHECK(plan_burst(11u).passes == std::vector<uint32_t>({6u, 5u}));
        VJ_CHECK(plan_burst(0u).empty());
        VJ_CHECK(plan_burst(32u).rows == spec_cascade::kMaxBurstRows &&
                 plan_burst(32u).passes == std::vector<uint32_t>({6u, 6u}));  // hard cap at M=12
        for (uint32_t m = 1; m <= 12u; ++m) {
            const auto bp = plan_burst(m);
            uint32_t sum = 0;
            for (uint32_t r : bp.passes) { VJ_CHECK(r >= 1u && r <= spec_cascade::kLeanPassMaxRows); sum += r; }
            VJ_CHECK(bp.rows == m && sum == m && bp.max_pass_rows() <= 6u);
        }

        // VEGAJET_SPEC_CASCADE_MAX: default safe single-pass cap (6); explicit opt-in up to 12.
        std::string note;
        VJ_CHECK(unsetenv(spec_cascade::kCascadeEnv) == 0 && unsetenv(spec_cascade::kCascadeMaxEnv) == 0);
        VJ_CHECK(setenv(spec_cascade::kCascadeEnv, "1", 1) == 0);
        auto cdef = spec_cascade::config_from_env({}, &note);
        VJ_CHECK(cdef.enabled && cdef.max_burst_rows == spec_cascade::kSafeBurstRows && note.empty());
        VJ_CHECK(setenv(spec_cascade::kCascadeMaxEnv, "8", 1) == 0);
        auto c8 = spec_cascade::config_from_env({}, &note);
        VJ_CHECK(c8.max_draft == 8u && c8.max_burst_rows == 8u && note.empty());
        VJ_CHECK(setenv(spec_cascade::kCascadeMaxEnv, "10", 1) == 0);
        auto c10 = spec_cascade::config_from_env({}, &note);
        VJ_CHECK(c10.max_draft == 10u && c10.max_burst_rows == 10u && note.empty());
        VJ_CHECK(setenv(spec_cascade::kCascadeMaxEnv, "12", 1) == 0);
        auto c12 = spec_cascade::config_from_env({}, &note);
        VJ_CHECK(c12.max_draft == 12u && c12.max_burst_rows == 12u && note.empty());
        VJ_CHECK(setenv(spec_cascade::kCascadeMaxEnv, "13", 1) == 0);
        auto cbad = spec_cascade::config_from_env({}, &note);
        VJ_CHECK(cbad.max_burst_rows == spec_cascade::kSafeBurstRows && !note.empty());
        VJ_CHECK(unsetenv(spec_cascade::kCascadeMaxEnv) == 0 && unsetenv(spec_cascade::kCascadeEnv) == 0);
        checks += 4;

        // Direct SUFFIX_ONLY decision carries the chained burst plan and stats count chained bursts.
        {
            spec_cascade::CascadeConfig cfg;
            cfg.enabled = true;
            cfg.max_draft = 11;
            cfg.max_burst_rows = 12;
            cfg.min_match = 4;
            cfg.min_confidence = 0.0;
            cfg.min_confident = 1;
            const auto target = repetitive_stream(1200);
            spec_cascade::ZeroTaxCascade c(cfg);
            c.reserve(2048);
            c.commit(std::vector<int32_t>(target.begin(), target.begin() + 128));
            const auto step = c.decide();
            VJ_CHECK(step.source == spec_cascade::DraftSource::SUFFIX_ONLY && step.draft.size() >= 11u);
            VJ_CHECK(step.burst.rows == 12u && step.burst.passes == std::vector<uint32_t>({6u, 6u}));
            VJ_CHECK(step.burst.chained() && step.burst.drafts() == 11u);
            VJ_CHECK(c.stats().burst_steps == 1u && c.stats().burst_tokens == 12u);
            for (unsigned m = 7; m <= 12; ++m) {
                VJ_CHECK(setenv(spec_cascade::kDs41VerifyEnv, std::to_string(m).c_str(), 1) == 0);
                spec_cascade::ZeroTaxCascade wide(spec_cascade::config_from_env(cfg));
                wide.reserve(2048);
                wide.commit(std::vector<int32_t>(target.begin(), target.begin() + 128));
                const auto burst = wide.decide().burst;
                VJ_CHECK(burst.rows == m && burst.passes == std::vector<uint32_t>{m});
            }
            VJ_CHECK(unsetenv(spec_cascade::kDs41VerifyEnv) == 0);
            checks += 2;
        }

        // Exact greedy parity + pass splitting for M=8, M=10 and M=12 bursts on a repetitive code/edit streak.
        const auto target = repetitive_stream(1200);
        struct Arm { uint32_t max_draft, max_burst; std::vector<uint32_t> passes; };
        const std::vector<Arm> arms = {{7u, 8u, {4u, 4u}}, {9u, 10u, {6u, 4u}}, {11u, 12u, {6u, 6u}}};
        for (const auto& a : arms) {
            spec_cascade::CascadeConfig cfg;
            cfg.enabled = true;
            cfg.max_draft = a.max_draft;
            cfg.max_burst_rows = a.max_burst;
            cfg.min_match = 4;
            cfg.min_confidence = 0.0;
            cfg.min_confident = 1;
            std::vector<int32_t> out;
            const BurstSimStats bs = simulate_burst(target, 128, cfg, a.passes, &out);
            VJ_CHECK(out == target);
            VJ_CHECK(bs.suffix_cycles > 0u && bs.neural_cycles == 0u && bs.saw_plan);
            VJ_CHECK(bs.max_draft == a.max_draft && bs.max_m == a.max_burst);
            VJ_CHECK(bs.max_passes == 2u && bs.chain_passes > bs.suffix_cycles);
            std::printf("[ds41_dspark_cascade] chained suffix burst M=%u (%u+%u): %llu cycles, %llu passes, exact greedy parity\n",
                        a.max_burst, a.passes[0], a.passes[1],
                        static_cast<unsigned long long>(bs.cycles), static_cast<unsigned long long>(bs.chain_passes));
            ++checks;
        }

        // Long suffix burst still falls back losslessly to the neural path when the stream leaves the streak.
        {
            spec_cascade::CascadeConfig cfg;
            cfg.enabled = true;
            cfg.max_draft = 11;
            cfg.max_burst_rows = 12;
            cfg.min_match = 4;
            cfg.min_confidence = 0.0;
            cfg.min_confident = 1;
            const auto mixed = suffix_then_new_stream(1200);
            std::vector<int32_t> out;
            const BurstSimStats bs = simulate_burst(mixed, 128, cfg, {}, &out);
            VJ_CHECK(out == mixed && bs.suffix_cycles > 0u && bs.neural_cycles > 0u);
            ++checks;
        }
    }

    std::printf("test_ds41_dspark_cascade: all %llu checks passed\n", static_cast<unsigned long long>(checks));
    return 0;
}

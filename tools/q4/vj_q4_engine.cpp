// SPDX-License-Identifier: AGPL-3.0-only
// Unified Qwen4-35B-A3B inference engine for 3x AMD MI50 (gfx906).
// Supports:
//   --ranks 1 | 3     (single card or TP=3 BAR0 P2P AllReduce)
//   --dp 1 | 3        (independent copies across 3 MI50 cards, zero BAR0 exchange, dominant for 8..24 chats!)
//   --synth           (synthetic weights in exact real shapes; --dense-fmt q8|q4 --exp-fmt q8|q4)
//   --gguf PATH       (native lossless unsloth/Qwen4-35B-A3B-GGUF UD-Q4_K_XL + optional --ple-gguf PATH)
//   --chats N         (batched multi-chat decode, e.g. 1, 4, 8, 12, 16, 24)
//   --prefill N       (prompt length, chunked at --chunk, up to VJ_Q4_PREFILL_CHUNK)
//   --verify-ref      (checks GPU output against CPU q4_ref.hpp on synthetic model)
//   --profile         (per-kernel HSA dispatch timing breakdown)
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "core/m5n_spec.hpp"
#include "tools/m5n/m5n_heat.hpp"
#include "tools/m5n/m5n_hsa.hpp"
#include "tools/q4/q4_backend.hpp"
#include "tools/q4/q4_batch.hpp"
#include "tools/q4/q4_lookup.hpp"
#include "tools/q4/q4_cache.hpp"
#include "tools/q4/q4_runtime.hpp"

using namespace vegajet::q4;

static std::vector<uint32_t> parse_u32_list(const std::string& s) {
    std::vector<uint32_t> out;
    size_t p = 0;
    while (p < s.size()) {
        size_t c = s.find(',', p);
        if (c == std::string::npos) c = s.size();
        out.push_back(uint32_t(std::stoul(s.substr(p, c - p))));
        p = c + 1;
    }
    return out;
}

static WFormat parse_fmt(const std::string& s) {
    if (s == "q8") return kWFmtQ8;
    if (s == "q4") return kWFmtQ4;
    vjhsa::die("unknown weight format: " + s + " (expected q8 or q4)");
}

struct CliOpts {
    std::string kdir;
    std::string gguf_path;
    std::string ple_gguf_path;
    bool synth = false;
    uint32_t layers = kLayers;
    uint32_t experts = kNumExperts;
    uint32_t vocab = kVocab;
    uint32_t idx_budget = kIdxBudget;
    WFormat dense_fmt = kWFmtQ8;
    WFormat exp_fmt = kWFmtQ4;
    uint32_t ranks = 1;
    uint32_t dp = 1;
    std::vector<uint32_t> devices = {0};
    uint32_t chats = 1;
    uint32_t tokens = 32;
    uint32_t prefill = 16;
    uint32_t chunk = prefill_chunk;
    uint32_t max_seq = 4096;
    bool verify_ref = false;
    bool verify_mtp = false;
    std::string many;  // file with prompts: several chats at once, plain and with drafts
    int adaptive = 0;  // --baseline: at the largest --mtp-depth choose the number of drafts per round, up to this many, 0 = off
    int lookup = 0;  // --baseline: up to this many drafts copied from the text, 0 = off
    bool verify_batch = false;
    bool suite = false;
    bool profile = false;
    bool mtp_bench = false;
    bool spec_mtp = false;
    bool spec_gate = false;
    int mtp_depth = 3;
    std::string baseline;  // file with prompts
    bool step_profile = false;  // kernel times of checking, drafting and prefill
    std::string path_test;     // prompts whose tokens are computed again on every path
    std::string cache_test;    // file with prompts
    double cache_gb = 2;       // per card
    bool no_ahead = false;     // record every step only after the last one has finished
    bool merge = false;        // one launch per site instead of separate ones (slower, see q4_runtime.hpp)
    bool no_ple = false;
    std::vector<int32_t> prompt_tokens;
};

static CliOpts parse_args(int argc, char** argv) {
    CliOpts o;
    o.kdir = std::filesystem::path(argv[0]).parent_path().string();
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) vjhsa::die("missing value for " + a);
            return argv[++i];
        };
        if (a == "--kdir") o.kdir = next();
        else if (a == "--gguf") o.gguf_path = next();
        else if (a == "--ple-gguf") o.ple_gguf_path = next();
        else if (a == "--synth") o.synth = true;
        else if (a == "--layers") o.layers = uint32_t(std::stoul(next()));
        else if (a == "--experts") o.experts = uint32_t(std::stoul(next()));
        else if (a == "--vocab") o.vocab = uint32_t(std::stoul(next()));
        else if (a == "--idx-budget") o.idx_budget = uint32_t(std::stoul(next()));
        else if (a == "--dense-fmt") o.dense_fmt = parse_fmt(next());
        else if (a == "--exp-fmt") o.exp_fmt = parse_fmt(next());
        else if (a == "--ranks") o.ranks = uint32_t(std::stoul(next()));
        else if (a == "--dp") o.dp = uint32_t(std::stoul(next()));
        else if (a == "--devices") o.devices = parse_u32_list(next());
        else if (a == "--chats") o.chats = uint32_t(std::stoul(next()));
        else if (a == "--tokens") o.tokens = uint32_t(std::stoul(next()));
        else if (a == "--prefill") o.prefill = uint32_t(std::stoul(next()));
        else if (a == "--chunk") o.chunk = uint32_t(std::stoul(next()));
        else if (a == "--max-seq") o.max_seq = uint32_t(std::stoul(next()));
        else if (a == "--verify-ref") o.verify_ref = true;
        else if (a == "--verify-mtp") o.verify_mtp = true;
        else if (a == "--verify-batch") o.verify_batch = true;
        else if (a == "--suite") o.suite = true;
        else if (a == "--baseline") o.baseline = next();
        else if (a == "--cache-test") o.cache_test = next();
        else if (a == "--path-test") o.path_test = next();
        else if (a == "--step-profile") o.step_profile = true;
        else if (a == "--cache-gb") o.cache_gb = std::stod(next());
        else if (a == "--merge") o.merge = true;
        else if (a == "--no-merge") o.merge = false;
        else if (a == "--no-ahead") o.no_ahead = true;
        else if (a == "--prompt-tokens") {
            auto v = parse_u32_list(next());
            o.prompt_tokens.assign(v.begin(), v.end());
        }
        else if (a == "--profile") o.profile = true;
        else if (a == "--mtp-bench") o.mtp_bench = true;
        else if (a == "--spec") { if (next() == "mtp") o.spec_mtp = true; }
        else if (a == "--spec-gate") o.spec_gate = true;
        else if (a == "--mtp-depth") o.mtp_depth = std::stoi(next());
        else if (a == "--many") o.many = next();
        else if (a == "--adaptive") o.adaptive = std::stoi(next());
        else if (a == "--lookup") o.lookup = std::stoi(next());
        else if (a == "--no-ple") o.no_ple = true;
        else vjhsa::die("unknown arg: " + a);
    }
    if (o.chunk == 0 || o.chunk > prefill_chunk)
        vjhsa::die("--chunk must be positive and within VJ_Q4_PREFILL_CHUNK (default 32)");
    if (o.adaptive < 0 || o.adaptive > int(kQ4MaxCheck) - 1) vjhsa::die("--adaptive must be 0..7: the check takes 8 rows");
    if (o.lookup < 0 || o.lookup > int(kQ4MaxCheck) - 1) vjhsa::die("--lookup must be 0..7: the check takes 8 rows");
    if (o.ranks != 1 && o.ranks != 3) vjhsa::die("--ranks must be 1 or 3");
    if (o.dp != 1 && o.dp != 3) vjhsa::die("--dp must be 1 or 3");
    if (o.dp > 1 && o.ranks > 1) vjhsa::die("use either --dp 3 (with --ranks 1) OR --ranks 3 (with --dp 1)");
    return o;
}

static void run_verify_ref(vjhsa::System& sys, vegajet::m5n::HeatGuard& heat, const CliOpts& o) {
    RefConfig cfg;
    cfg.n_layers = o.layers;
    cfg.n_experts = o.experts;
    cfg.top_k = std::min<uint32_t>(kTopK, o.experts);
    cfg.vocab = o.vocab;
    cfg.idx_budget = o.idx_budget;
    cfg.dense_fmt = o.dense_fmt;
    cfg.exp_fmt = o.exp_fmt;
    cfg.has_ple = !o.no_ple;
    cfg.has_mtp = true;
    cfg.ple_table_rows = 1024;

    std::printf("Building CPU reference model (layers=%u, experts=%u, vocab=%u, ranks=%u)...\n",
                cfg.n_layers, cfg.n_experts, cfg.vocab, o.ranks);
    RefModel ref_m = make_synth_model(cfg, 12345ull);
    RefState ref_st = RefState::create(cfg);

    Q4Instance eng;
    std::vector<uint32_t> devs(o.devices.begin(), o.devices.begin() + o.ranks);
    eng.init_synth(sys, heat, o.kdir, cfg, devs, 2, std::max<uint32_t>(64, o.prefill + o.tokens + 8), 12345ull, &ref_m);

    // Compare token-by-token against CPU reference (crossing sparse threshold if idx_budget is small!)
    const uint32_t n_steps = o.tokens;
    int32_t tok = 5;
    uint32_t matches = 0;
    StepOut ref_last;
    std::vector<float> gpu_h;
    for (uint32_t t = 0; t < n_steps; ++t) {
        ref_last = ref_trunk_step(ref_m, ref_st, tok);
        BatchOut bo = eng.step_batch({{0, t, tok}}, true, &gpu_h);
        const bool ok = (bo.tokens[0] == ref_last.token);
        matches += ok ? 1u : 0u;
        // Check h_nextn cosine similarity
        double dot = 0, na = 0, nb = 0;
        for (size_t i = 0; i < gpu_h.size(); ++i) {
            dot += double(gpu_h[i]) * ref_last.h_nextn[i];
            na += double(gpu_h[i]) * gpu_h[i];
            nb += double(ref_last.h_nextn[i]) * ref_last.h_nextn[i];
        }
        const double cos_h = dot / (std::sqrt(na * nb) + 1e-12);
        std::printf("  step %2u: in=%u  ref_tok=%u (v=%.4f m=%.4f)  gpu_tok=%u (v=%.4f m=%.4f)  h_cos=%.6f  %s\n",
                    t, tok, ref_last.token, ref_last.logit1, ref_last.margin,
                    bo.tokens[0], bo.val1[0], bo.margin[0], cos_h, ok ? "EXACT" : "DIFF");
        tok = int32_t(ref_last.token);
    }

    // Check MTP step parity too!
    StepOut ref_mtp = ref_mtp_step(ref_m, ref_st, int32_t(ref_last.token), ref_last.h_nextn, n_steps - 1u);
    BatchOut gpu_mtp = eng.mtp_step_batch({{0, n_steps - 1u, int32_t(ref_last.token)}}, true);
    std::printf("  MTP d1 : ref_tok=%u (v=%.4f)  gpu_tok=%u (v=%.4f)  %s\n",
                ref_mtp.token, ref_mtp.logit1, gpu_mtp.tokens[0], gpu_mtp.val1[0],
                gpu_mtp.tokens[0] == ref_mtp.token ? "EXACT" : "DIFF");

    // Check batched M=2 parity (chat 0 vs chat 1 running identical prompt!)
    eng.reset_seq(0); eng.reset_seq(1);
    BatchOut b2 = eng.step_batch({{0, 0, 5}, {1, 0, 5}}, true);
    const bool batch_eq = (b2.tokens[0] == b2.tokens[1]) && (std::fabs(b2.val1[0] - b2.val1[1]) < 1e-5f);
    std::printf("  batch M=2 symmetry: tok0=%u tok1=%u diff=%.2e %s\n",
                b2.tokens[0], b2.tokens[1], std::fabs(b2.val1[0] - b2.val1[1]), batch_eq ? "PASS" : "FAIL");
    std::printf("VERIFY-REF SUMMARY: %u/%u exact trunk tokens, MTP=%s, batch=%s\n",
                matches, n_steps, gpu_mtp.tokens[0] == ref_mtp.token ? "PASS" : "DIFF", batch_eq ? "PASS" : "FAIL");
}

// 1, 2, 4 ... chats at once: plain decoding, then with drafts. Every chat must give the same tokens both times.
static int run_many(Q4Instance& eng, vegajet::m5n::HeatGuard& heat, const std::string& file, uint32_t n_tok, int lookup) {
    auto now_ms = [] { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
    std::ifstream f(file);
    std::vector<std::vector<int32_t>> prompts;
    for (std::string line; std::getline(f, line);) {
        std::istringstream s(line);
        std::vector<int32_t> p;
        for (int32_t t; s >> t;) p.push_back(t);
        if (!p.empty()) prompts.push_back(std::move(p));
    }
    if (prompts.empty()) vjhsa::die("no prompts in " + file);
    PrefixCache none(eng, 0);
    int different = 0;
    // One chat at a time over all texts, for every bold value given: "0.8 1.0 1.2".
    if (const char* rules = std::getenv("VJ_Q4_MANY_RULES")) {
        std::vector<std::vector<int32_t>> plain;
        for (const auto& p : prompts) {
            plain.push_back({none.prefill(0, p, kMaxBatch, false)});
            for (uint32_t t = 1; t < n_tok; ++t) plain.back().push_back(int32_t(eng.step_batch({{0, uint32_t(p.size()) + t - 1u, plain.back().back()}}, true).tokens[0]));
        }
        for (int pass = 0; pass < 2; ++pass) {
            std::istringstream rs(rules);
            for (std::string r; rs >> r;) {
                BatchChats one(eng);
                one.lookup = lookup, one.bold = std::atof(r.c_str());
                double ms = 0;
                std::printf("rule %-5s", r.c_str());
                for (size_t i = 0; i < prompts.size(); ++i) {
                    std::vector<int32_t> got;
                    one.add(none, prompts[i], n_tok, [&](int32_t t) { got.push_back(t); return true; });
                    const double p0 = heat.paused_ms(), t0 = now_ms();
                    while (one.active()) one.round();
                    const double d = now_ms() - t0 - (heat.paused_ms() - p0);
                    ms += d, different += got != plain[i];
                    std::printf(" %.0f", (n_tok - 1) * 1e3 / d);
                }
                const double n = double(one.st.rounds);
                std::printf("  all %.1f tok/s, %.0f rounds: check %.2f ms (cards %.2f), rollback %.2f, drafts %.2f + %.2f\n", double(prompts.size()) * (n_tok - 1) * 1e3 / ms, n,
                            one.st.ms[0] / n, one.st.ms[1] / n, one.st.ms[2] / n, one.st.ms[3] / n, one.st.ms[4] / n);
                std::fflush(stdout);
            }
        }
        std::printf("texts that differ: %d, chats measured without heat pauses, hottest junction %.1f C\n", different, heat.peak_junction());
        return different ? 1 : 0;
    }
    const char* from = std::getenv("VJ_Q4_MANY_FROM");
    for (uint32_t n = from ? uint32_t(std::atoi(from)) : 1u; n <= eng.max_seqs; n = n == 2 ? 3 : n == 3 ? 4 : n * 2) {
        std::vector<std::vector<int32_t>> plain(n), got(n);
        for (uint32_t c = 0; c < n; ++c) plain[c].push_back(none.prefill(c, prompts[c % prompts.size()], kMaxBatch, false));
        const double p0 = heat.paused_ms();
        const double t0 = now_ms();
        for (uint32_t t = 1; t < n_tok; ++t) {
            std::vector<BatchToken> b;
            for (uint32_t c = 0; c < n; ++c) b.push_back({c, uint32_t(prompts[c % prompts.size()].size()) + t - 1u, plain[c].back()});
            const BatchOut o = eng.step_batch(b, true);
            for (uint32_t c = 0; c < n; ++c) plain[c].push_back(int32_t(o.tokens[c]));
        }
        const double t1 = now_ms();
        const double p1 = heat.paused_ms();
        BatchChats many(eng);
        if (const char* e = std::getenv("VJ_Q4_MANY_DRAFTS")) many.drafts = std::atoi(e);
        many.lookup = lookup;
        if (const char* e = std::getenv("VJ_Q4_BOLD")) many.bold = std::atof(e);
        // The other chats already go on while a prompt is read; only the time after the last prompt counts.
        for (uint32_t c = 0; c < n; ++c)
            many.add(none, prompts[c % prompts.size()], n_tok, [&got, c](int32_t t) { got[c].push_back(t); return true; });
        size_t before = 0, after = 0;
        for (const auto& g : got) before += g.size();
        const auto s0 = many.st;
        const double p2 = heat.paused_ms();
        const double t2 = now_ms();
        while (many.active() == n) many.round();  // all chats busy
        const double t3 = now_ms();
        const double p3 = heat.paused_ms();
        for (const auto& g : got) after += g.size();
        const auto s1 = many.st;
        while (many.active()) many.round();
        int bad = 0;
        for (uint32_t c = 0; c < n; ++c) if (got[c] != plain[c]) {
            size_t i = 0;
            while (i < got[c].size() && i < plain[c].size() && got[c][i] == plain[c][i]) ++i;
            std::printf("chat %u of %u DIFFERS at token %zu\n", c, n, i);
            ++bad;
        }
        different += bad;
        const double rounds = double(std::max<uint64_t>(1, s1.rounds - s0.rounds));
        std::printf("%2u chats: plain %.1f tok/s, with drafts %.1f tok/s in all (%zu tokens, %.0f rounds of %.2f ms, %.1f rows and %.1f draft steps each, %llu of %llu drafts held), %s\n", n,
                    n * double(n_tok - 1) * 1e3 / (t1 - t0), double(after - before) * 1e3 / (t3 - t2), after - before, rounds, (t3 - t2) / rounds, double(s1.rows - s0.rows) / rounds,
                    double(s1.draft_steps - s0.draft_steps) / rounds, (unsigned long long)(s1.held - s0.held), (unsigned long long)(s1.drafted - s0.drafted), bad ? "DIFFERENT" : "same tokens");
        std::printf("          heat pauses: plain %.0f ms, drafts %.0f ms; per round without them: plain %.1f tok/s, drafts %.1f tok/s\n", p1 - p0, p3 - p2,
                    n * double(n_tok - 1) * 1e3 / (t1 - t0 - (p1 - p0)), double(after - before) * 1e3 / (t3 - t2 - (p3 - p2)));
        std::printf("          per round: check %.2f ms (cards %.2f), rollback %.2f, first drafts %.2f, further drafts %.2f\n", (s1.ms[0] - s0.ms[0]) / rounds, (s1.ms[1] - s0.ms[1]) / rounds,
                    (s1.ms[2] - s0.ms[2]) / rounds, (s1.ms[3] - s0.ms[3]) / rounds, (s1.ms[4] - s0.ms[4]) / rounds);
        std::fflush(stdout);
    }
    std::printf("chats that differ: %d, hottest junction %.1f C, heat pauses %.0f ms\n", different, heat.peak_junction(), heat.paused_ms());
    return different ? 1 : 0;
}

// Three equal runs per text and draft count, printed in the format of gate/math_engine/tools/build_baseline.py.
// Every prompt of the file (one per line, token ids) needs its own length: the length names the workload.
static int run_baseline(Q4Instance& eng, vegajet::m5n::HeatGuard& heat, const std::string& file, uint32_t chunk, uint32_t n_tok, int max_depth, int lookup, int adaptive) {
    auto now_ms = [] { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
    std::ifstream f(file);
    std::vector<std::vector<int32_t>> prompts;
    for (std::string line; std::getline(f, line);) {
        std::istringstream s(line);
        std::vector<int32_t> p;
        for (int32_t t; s >> t;) p.push_back(t);
        if (!p.empty()) prompts.push_back(std::move(p));
    }
    if (prompts.empty()) vjhsa::die("no prompts in " + file);
    if (n_tok < 2) vjhsa::die("--baseline needs --tokens of 2 or more");
    if (max_depth > int(vegajet::m5n::kMtpDepth)) vjhsa::die("--mtp-depth too large");
    int different = 0;
    for (const auto& p : prompts) {
        if (p.size() + n_tok + 8u > eng.max_seq) vjhsa::die("prompt does not fit --max-seq");
        std::vector<int32_t> raw;
        std::vector<float> raw_gap;  // lead of the best token over the second, plain decoding
        for (int rep = 0; rep < 3; ++rep) for (int depth = 0; depth <= max_depth; ++depth) {
            std::vector<int32_t> gen;
            vegajet::m5n::SpecStats st;
            const double t0 = now_ms();
            double t1 = 0;
            std::array<double, 4> before{};
            if (depth == 0) {
                gen.push_back(PrefixCache(eng, 0).prefill(0, p, chunk, false));
                t1 = now_ms(), before = eng.phase_ms;
                while (gen.size() < n_tok) {
                    BatchOut o = eng.step_batch({{0, uint32_t(p.size() + gen.size() - 1), gen.back()}}, true);
                    gen.push_back(int32_t(o.tokens[0]));
                    if (!rep) raw_gap.resize(gen.size()), raw_gap.back() = o.margin[0];
                    ++st.steps;
                }
            } else {
                Q4MtpBackend be{.eng = eng};
                const int32_t first = be.prefill(p, chunk);
                t1 = now_ms(), before = eng.phase_ms;
                vegajet::m5n::SpecConfig sc;
                sc.min_k = sc.max_k = depth;
                vegajet::m5n::AdaptiveK pol(sc);
                const bool adapt = adaptive && depth == max_depth;
                if (lookup || adapt) {
                    LookupStats ls;
                    gen = lookup_decode(be, p, first, n_tok, adapt ? adaptive : depth, lookup, ls, now_ms, adapt);
                    st.steps = ls.rounds + ls.mtp_rounds, st.drafted = ls.drafted + ls.mtp_drafted, st.accepted = ls.accepted + ls.mtp_accepted;
                    std::printf("copied drafts: %llu rounds, %llu of %llu accepted\n", (unsigned long long)ls.rounds, (unsigned long long)ls.accepted, (unsigned long long)ls.drafted);
                    if (adapt) {
                        std::array<std::array<int, 2>, DraftOdds::kBuckets> held{};
                        for (const auto& d : ls.log) ++held[size_t(DraftOdds::bucket(d.margin))][d.ok];
                        if (std::getenv("VJ_Q4_DRAFT_ALL") && !rep) {
                            std::printf("draft log:");
                            for (const auto& d : ls.log) std::printf(" %d:%.3f:%d", d.depth, d.margin, d.ok);
                            std::printf("\n");
                        }
                        std::printf("adaptive: %llu rounds, %zu drafts judged, held by margin:", (unsigned long long)ls.mtp_rounds, ls.log.size());
                        for (const auto& b : held) std::printf(" %d/%d", b[1], b[0] + b[1]);
                        std::printf("\n");
                    }
                } else gen = vegajet::m5n::spec_decode(be, first, n_tok, {}, pol, st, now_ms);
            }
            const double t2 = now_ms();
            const auto phases = eng.phase_ms;
            uint64_t h = 1469598103934665603ull;
            for (int32_t t : gen) h = (h ^ uint32_t(t)) * 1099511628211ull;
            const size_t made = gen.size() - 1;
            std::printf("== chats 1, mtp %d, n %u, copies 1\nprefill %zu tokens in %.3f ms = %.1f tok/s\n", depth, n_tok, p.size(), t1 - t0, p.size() * 1e3 / (t1 - t0));
            std::printf("decode %zu tokens in %.3f ms = %.1f tok/s, %llu steps, %.3f ms per step, output %016llx\n", made, t2 - t1, made * 1e3 / (t2 - t1),
                        (unsigned long long)st.steps, (t2 - t1) / double(st.steps), (unsigned long long)h);
            std::printf("per step: inputs %.3f, upload and recording %.3f, cards %.3f, reading %.3f, other %.3f ms\n", (phases[0] - before[0]) / double(st.steps), (phases[1] - before[1]) / double(st.steps),
                        (phases[2] - before[2]) / double(st.steps), (phases[3] - before[3]) / double(st.steps),
                        (t2 - t1 - (phases[0] + phases[1] + phases[2] + phases[3] - before[0] - before[1] - before[2] - before[3])) / double(st.steps));
            if (depth) std::printf("drafts %llu, accepted %llu\n", (unsigned long long)st.drafted, (unsigned long long)st.accepted);
            if (rep == 0 && depth == 0) {
                raw = gen;
                std::printf("ids:");
                for (int32_t t : gen) std::printf(" %d", t);
                std::printf("\n");
            } else if (gen != raw) {
                size_t i = 0;
                while (raw[i] == gen[i]) ++i;
                ++different;
                std::printf("DIFFERS from the first raw run at token %zu, where raw had %d ahead by %.5f and this run chose %d\n", i, raw[i], i < raw_gap.size() ? raw_gap[i] : 0.0f, gen[i]);
            }
            std::fflush(stdout);
        }
    }
    std::printf("runs that differ from raw: %d, hottest junction %.1f C, heat pauses %.0f ms\n", different, heat.peak_junction(), heat.paused_ms());
    return 0;
}

// The tokens of a plain run are fed again through every other way to compute them; scores must agree up to rounding.
// Kernel times of the steps that plain decoding does not have: checking 4 tokens, one draft, 32 prompt tokens.
static void profile_steps(Q4Instance& eng) {
    const uint32_t n = 24;
    auto row = [](uint32_t pos) { return BatchToken{0, pos, 1000 + int32_t(pos % 5000u)}; };
    // Every kind of step twice: plain (the clock and where the host's time goes), then with the kernel profile.
    auto run = [&](const char* name, uint32_t steps, auto&& step, uint32_t trace_rows = 0) {
        for (const bool profiled : {false, true}) {
            eng.drop_prepared();
            for (auto& r : eng.rs) r.q.times.clear(), r.q.span_us = r.q.idle_us = 0, r.q.set_profile(profiled);
            step();  // the first one has nothing prepared
            if (profiled) for (auto& r : eng.rs) r.q.set_profile(true);
            eng.phase_ms = {};
            const auto t0 = std::chrono::steady_clock::now();
            for (uint32_t i = 0; i < steps; ++i) step();
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / steps;
            const auto& p = eng.phase_ms;
            std::printf("\nSTEP %s%s: %.3f ms on the clock: inputs %.3f, upload and recording %.3f, cards %.3f, reading %.3f, other %.3f\n", name, profiled ? " (profiled)" : "", ms,
                        p[0] / steps, p[1] / steps, p[2] / steps, p[3] / steps, ms - (p[0] + p[1] + p[2] + p[3]) / steps);
            if (profiled) eng.print_profile(steps);
            // Read only after queue completion, outside the timed region.
            // Last check only: 80 sites fit the ring. Never mix card clocks.
            if (profiled && trace_rows && eng.ranks == 3 && eng.rs[0].trace_ar) {
                for (uint32_t r = 0; r < eng.ranks; ++r) {
                    double front = 0, wait = 0, tail = 0, spread = 0;
                    uint32_t count = 0;
                    for (uint32_t tag = eng.ar_tag > 80 ? eng.ar_tag-80 : 1; tag < eng.ar_tag; ++tag) {
                        const auto* base = eng.rs[r].ar_status + 16 + (tag % kArTraceTags)*kArTraceStride;
                        int first = 0, poll = INT32_MAX, early = INT32_MAX, ready = 0, end = 0;
                        bool valid = true;
                        for (uint32_t w = 0; w < trace_rows*16; ++w) {
                            const auto* p = base + w*kArTraceWords;
                            if (p[0] != tag) { valid = false; break; }
                            // Signed offsets from wave 0 handle low-word wrap.
                            first = std::min(first, int32_t(p[1]-base[1]));
                            poll = std::min(poll, int32_t(p[2]-base[1]));
                            early = std::min(early, int32_t(p[3]-base[1]));
                            ready = std::max(ready, int32_t(p[3]-base[1]));
                            end = std::max(end, int32_t(p[4]-base[1]));
                        }
                        if (!valid) continue;
                        ++count;
                        front += poll-first; wait += ready-poll; tail += end-ready; spread += ready-early;
                    }
                    const double scale = count ? 1./(25.*count) : 0.;
                    std::printf("AR trace rank %u, %u sites, mean us: entry->first poll %.3f, poll->last ready %.3f, last ready->end %.3f, ready spread %.3f\n",
                                r, count, front*scale, wait*scale, tail*scale, spread*scale);
                }
            }
        }
        for (auto& r : eng.rs) r.q.set_profile(false);
    };
    eng.reset_seq(0);
    uint32_t pos = 0;
    // As in the engine: what comes next is recorded while the cards run.
    run("32 prompt tokens", 8, [&] {
        std::vector<BatchToken> b;
        for (uint32_t k = 0; k < 32u; ++k) b.push_back(row(pos + k));
        eng.expect = eng.chunk_shape(32u, pos + 63u);
        for (uint32_t k = 32u; k < 64u; ++k) eng.batch_ahead.push_back(row(pos + k));
        eng.step_batch(b, false);
        pos += 32u;
    });
    run("one token", n, [&] { eng.step_batch({row(pos)}); ++pos; });
    run("check 4 tokens", n, [&] {
        eng.expect = eng.verify_shape(4u, pos + 7u);
        eng.step_batch({row(pos), row(pos + 1u), row(pos + 2u), row(pos + 3u)}, true, nullptr, true);
        eng.rollback_seq(0, 4, 4, pos);
        pos += 4u;
    }, 4);
    run("check 4 tokens, keep 2", n, [&] {
        eng.step_batch({row(pos), row(pos + 1u), row(pos + 2u), row(pos + 3u)}, true, nullptr, true);
        eng.rollback_seq(0, 2, 4, pos);
        pos += 2u;
    }, 4);
    run("one draft", n, [&] {
        eng.expect = eng.draft_shape(1u, pos - 1u, 2, 0);
        eng.mtp_step_batch({row(pos - 1u)}, false, nullptr, true, 2, 0);
    });
    run("draft with 3 old rows", n, [&] {
        eng.expect = eng.draft_shape(4u, pos - 1u, 0, 0);
        eng.mtp_step_batch({row(pos - 4u), row(pos - 3u), row(pos - 2u), row(pos - 1u)}, false, nullptr, true, 0);
    });
    // Start both keep counts at position zero to stay within the original
    // sequence budget. The warmup seeds pending replay.
    for (uint32_t keep : {8u, 3u}) {
        eng.drop_prepared();
        eng.reset_seq(0);
        pos = 0;
        run(keep == 8 ? "check 8 tokens, keep 8" : "check 8 tokens, keep 3", n, [&] {
            std::vector<BatchToken> b;
            b.reserve(kQ4MaxCheck);
            for (uint32_t i = 0; i < kQ4MaxCheck; ++i) b.push_back(row(pos+i));
            if (keep == kQ4MaxCheck) eng.expect = eng.verify_shape(kQ4MaxCheck, pos+2*kQ4MaxCheck-1);
            eng.step_batch(b, true, nullptr, true);
            eng.rollback_seq(0, keep, kQ4MaxCheck, pos);
            pos += keep;
        });
    }
    // Multi-chat checks include the GDN replay and per-sequence snapshots,
    // unlike a plain batch of single tokens. Use distinct ids to avoid
    // measuring artificial expert reuse from identical input streams.
    if (eng.max_seqs >= 8) for (uint32_t rows : {12u,16u,24u,32u}) {
        const uint32_t chats = rows > 16 && eng.max_seqs >= 16 ? 16u : 8u;
        eng.drop_prepared();
        std::vector<uint32_t> next(chats,0);
        for (uint32_t s = 0; s < chats; ++s) eng.reset_seq(s);
        const auto label = "check " + std::to_string(rows) + " rows, " + std::to_string(chats) + " chats";
        run(label.c_str(), 8, [&] {
            std::vector<BatchToken> b;
            std::vector<Q4Instance::Rollback> back;
            for (uint32_t s = 0; s < chats; ++s) {
                const uint32_t count = rows/chats + (s < rows%chats);
                for (uint32_t i = 0; i < count; ++i)
                    b.push_back({s, next[s]+i, 1000+int32_t(s*257+next[s]+i)});
                back.push_back({s,count,count,next[s]});
                next[s] += count;
            }
            eng.step_batch(b,true,nullptr,true);
            eng.rollback_seqs(back);
        });
    }
}

static int run_path_test(Q4Instance& eng, const std::string& file, uint32_t chunk, uint32_t n_tok) {
    std::ifstream f(file);
    int bad = 0;
    for (std::string line; std::getline(f, line);) {
        std::istringstream in(line);
        std::vector<int32_t> p, ids;
        for (int32_t t; in >> t;) p.push_back(t);
        if (p.empty() || p.size() > 200u) continue;
        if (p.size() + n_tok + 8u > eng.max_seq) vjhsa::die("prompt does not fit --max-seq");
        const uint32_t P = uint32_t(p.size());
        std::vector<float> v0, m0;
        std::vector<uint32_t> t0;
        auto start = [&] { eng.multi = 0; eng.nudge = false; eng.drop_prepared(); return PrefixCache(eng, 0).prefill(0, p, chunk, false); };
        ids.push_back(start());
        for (uint32_t i = 0; i < n_tok; ++i) {
            BatchOut o = eng.step_batch({{0, P + i, ids[i]}}, true);
            ids.push_back(int32_t(o.tokens[0])), t0.push_back(o.tokens[0]), v0.push_back(o.val1[0]), m0.push_back(o.margin[0]);
        }
        // rows per step, verify step, how many rows are kept (the others hold wrong tokens), kernel groups swapped
        bool nudge = false;
        double noise = 0;  // mean score change of the nudged run
        auto pass = [&](const char* name, uint32_t rows, bool verify, uint32_t keep, uint32_t multi) {
            start();
            eng.multi = multi, eng.nudge = nudge;
            double sum = 0;
            float worst = 0;
            uint32_t n = 0, wrong = 0, clear = 0, first = ~0u, at = 0;
            for (uint32_t i = 0; i + rows <= n_tok; i += keep) {
                std::vector<BatchToken> b;
                for (uint32_t k = 0; k < rows; ++k) b.push_back({0, P + i + k, k < keep ? ids[i + k] : 1000 + int32_t(i)});
                BatchOut o = eng.step_batch(b, true, nullptr, verify);
                if (verify) eng.rollback_seq(0, keep, rows, P + i);
                for (uint32_t k = 0; k < keep; ++k, ++n) {
                    const float d = std::fabs(o.val1[k] - v0[i + k]);
                    sum += d;
                    if (d > worst) worst = d, at = i + k;
                    if (d > 0.05f && first == ~0u) first = i + k;
                    if (o.tokens[k] != t0[i + k]) ++wrong, clear += m0[i + k] > 0.2f;
                }
            }
            // Rounding alone is amplified by the model: one input step moves scores by 0.1 to 0.3 on average. A path is wrong if it moves them clearly more.
            if (nudge) noise = sum / n;
            const bool ok = sum / n <= 2.0 * noise;
            bad += !ok;
            std::printf("PATH prompt %u %-22s tokens %u, other choice %u (clear lead: %u), score change mean %.5f, largest %.5f at %u, first above 0.05 at %d%s\n", P, name, n, wrong, clear, sum / n, worst, at, int(first), ok ? "" : "  MORE THAN ROUNDING");
            std::fflush(stdout);
        };
        pass("one row again", 1, false, 1, 0);
        nudge = true;
        pass("input nudged", 1, false, 1, 0);
        nudge = false;
        pass("products", 1, false, 1, Q4Instance::kMultiGemv);
        pass("product sets", 1, false, 1, Q4Instance::kMultiSet);
        pass("mix up", 1, false, 1, Q4Instance::kMultiUp);
        pass("linear attention", 1, false, 1, Q4Instance::kMultiLin);
        pass("full attention prep", 1, false, 1, Q4Instance::kMultiPrep);
        pass("router", 1, false, 1, Q4Instance::kMultiRouter);
        pass("experts", 1, false, 1, Q4Instance::kMultiMoe);
        pass("head", 1, false, 1, Q4Instance::kMultiHead);
        pass("all of these", 1, false, 1, 255u);
        pass("4 rows", 4, false, 4, 0);
        pass("verify 1 row", 1, true, 1, 0);
        pass("verify 2 rows", 2, true, 2, 0);
        pass("verify 4 rows", 4, true, 4, 0);
        pass("verify 4, keep 1", 4, true, 1, 0);
        pass("verify 4, keep 2", 4, true, 2, 0);
    }
    eng.multi = 0;
    std::printf("PATH TEST: %s\n", bad ? "FAIL (scores moved more than rounding explains)" : "PASS");
    return bad ? 1 : 0;
}

// Prefix cache: the same prompt again, a longer one and one that turns off half-way must give the tokens of a computation from scratch.
static int run_cache_test(Q4Instance& eng, const std::string& file, uint32_t chunk, uint32_t n_tok, size_t bytes, int depth) {
    auto now_ms = [] { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
    std::ifstream f(file);
    std::vector<int32_t> p;
    for (std::string line; std::getline(f, line);) {  // the longest prompt of the file
        std::istringstream s(line);
        std::vector<int32_t> q;
        for (int32_t t; s >> t;) q.push_back(t);
        if (q.size() > p.size()) p = std::move(q);
    }
    if (p.size() < 200) vjhsa::die("--cache-test needs a prompt of 200 or more tokens");
    if (n_tok < 1 || p.size() + 2u * n_tok + 48u > eng.max_seq) vjhsa::die("--cache-test: prompt does not fit --max-seq");
    PrefixCache cache(eng, bytes);
    std::printf("prefix cache: %zu snapshots of %.1f MB per card\n", cache.capacity(), cache.bytes_per_snapshot() / 1e6);
    int bad = 0;
    auto once = [&](const char* name, const std::vector<int32_t>& q, PrefixCache* c, double& ms) {
        Q4MtpBackend be{.eng = eng};
        be.cache = c;
        const uint64_t before = cache.st.reused;
        const double t0 = now_ms();
        const int32_t first = be.prefill(q, chunk);
        ms = now_ms() - t0;
        vegajet::m5n::SpecConfig sc;
        sc.min_k = sc.max_k = depth;
        vegajet::m5n::AdaptiveK pol(sc);
        vegajet::m5n::SpecStats st;
        auto gen = vegajet::m5n::spec_decode(be, first, n_tok, {}, pol, st, now_ms);
        std::printf("%-28s %5zu tokens, %5llu from the cache, first token after %8.2f ms, drafts %llu, accepted %llu\n", name, q.size(),
                    (unsigned long long)(cache.st.reused - before), ms, (unsigned long long)st.drafted, (unsigned long long)st.accepted);
        std::fflush(stdout);
        return gen;
    };
    auto pair = [&](const char* name, const std::vector<int32_t>& q) {
        double cold = 0, warm = 0;
        const auto a = once("  from scratch", q, nullptr, cold), b = once(name, q, &cache, warm);
        if (a != b) ++bad, std::printf("  DIFFERENT OUTPUT\n");
        return a;
    };
    const auto gen = pair("first time, fills the cache", p);
    pair("same prompt again", p);
    std::vector<int32_t> longer = p;
    longer.insert(longer.end(), gen.begin(), gen.end());
    longer.insert(longer.end(), p.begin(), p.begin() + 40);
    pair("next turn of the chat", longer);
    pair("next turn again", longer);
    // A finished reply computed into the cache while the chat is idle: the next turn starts behind it.
    std::vector<int32_t> turn = p;
    turn.insert(turn.end(), gen.begin(), gen.end());
    double t0 = now_ms();
    const uint32_t kept = cache.remember(0, turn, chunk, true);
    std::printf("reply kept: %u of %zu tokens, %.2f ms while idle\n", kept, turn.size(), now_ms() - t0);
    if (kept != (turn.size() - 1u) / PrefixCache::kAlign * PrefixCache::kAlign) ++bad, std::printf("  REPLY NOT KEPT\n");
    std::vector<int32_t> after = turn;
    after.insert(after.end(), p.begin() + 60, p.begin() + 85);
    const uint64_t reused = cache.st.reused;
    pair("next turn, reply kept", after);
    if (cache.st.reused - reused != kept) ++bad, std::printf("  REPLY NOT USED\n");
    std::vector<int32_t> turned(p.begin(), p.begin() + p.size() / 2);
    turned.insert(turned.end(), p.begin(), p.begin() + 50);
    pair("other text from the middle", turned);
    pair("same prompt after that", p);
    // Directly behind a snapshot, with another next token than the first time.
    std::vector<int32_t> edge(p.begin(), p.begin() + (p.size() - 1u) / PrefixCache::kAlign * PrefixCache::kAlign);
    edge.push_back(p[1]);
    pair("other token at the snapshot", edge);
    std::printf("cache: %zu snapshots, %llu evicted, restore %.2f ms, save %.2f ms in all | %s\n", cache.used(), (unsigned long long)cache.st.evicted,
                cache.st.restore_ms, cache.st.save_ms, bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}

static void run_verify_batch(Q4Instance& eng, const std::vector<int32_t>& prompt, uint32_t chunk, uint32_t decode_toks) {
    // 1. Plain M=1 token-by-token greedy reference on this exact engine
    eng.reset_seq(0);
    int32_t tok = 0;
    for (uint32_t p = 0; p < prompt.size(); ++p) {
        BatchOut bo = eng.step_batch({{0, p, prompt[p]}}, p + 1u == prompt.size());
        if (p + 1u == prompt.size()) tok = int32_t(bo.tokens[0]);
    }
    std::vector<int32_t> ref_toks = {tok};
    uint32_t pos = uint32_t(prompt.size());
    for (uint32_t t = 1; t < decode_toks; ++t) {
        BatchOut bo = eng.step_batch({{0, pos++, tok}}, true);
        tok = int32_t(bo.tokens[0]);
        ref_toks.push_back(tok);
    }

    // 2. Chunked prefill (chunk <= 32) + batched multi-chat decode (chats = eng.max_seqs, all identical prompt!)
    const uint32_t C = eng.max_seqs;
    std::vector<int32_t> cur(C, 0);
    for (uint32_t c = 0; c < C; ++c) {
        eng.reset_seq(c);
        uint32_t p = 0;
        while (p < prompt.size()) {
            const uint32_t n = std::min(chunk, uint32_t(prompt.size()) - p);
            std::vector<BatchToken> bt;
            for (uint32_t i = 0; i < n; ++i) bt.push_back({c, p + i, prompt[p + i]});
            BatchOut bo = eng.step_batch(bt, p + n == prompt.size());
            if (p + n == prompt.size()) cur[c] = int32_t(bo.tokens.back());
            p += n;
        }
    }
    uint32_t exact = 0;
    for (uint32_t c = 0; c < C; ++c) if (cur[c] == ref_toks[0]) ++exact;
    pos = uint32_t(prompt.size());
    for (uint32_t t = 1; t < decode_toks; ++t) {
        std::vector<BatchToken> bt;
        for (uint32_t c = 0; c < C; ++c) bt.push_back({c, pos, cur[c]});
        BatchOut bo = eng.step_batch(bt, true);
        for (uint32_t c = 0; c < C; ++c) {
            cur[c] = int32_t(bo.tokens[c]);
            if (cur[c] == ref_toks[t]) ++exact;
        }
        ++pos;
    }
    std::printf("VERIFY-BATCH (chunk=%u, chats=%u, toks=%u): %u/%u EXACT vs plain M=1 greedy | %s\n",
                chunk, C, decode_toks, exact, C * decode_toks, exact == C * decode_toks ? "PASS" : "DIFF");
    std::printf("  plain M=1 tokens:");
    for (size_t i = 0; i < std::min<size_t>(ref_toks.size(), 16); ++i) std::printf(" %d", ref_toks[i]);
    std::printf("\n");
}

static void run_verify_mtp(Q4Instance& eng, uint32_t prefill_len, uint32_t chunk, uint32_t decode_toks, int max_depth,
                           const std::vector<int32_t>& custom_prompt = {}) {
    std::vector<int32_t> prompt = custom_prompt;
    if (prompt.empty()) {
        prompt.resize(prefill_len);
        for (uint32_t i = 0; i < prefill_len; ++i) prompt[i] = int32_t((i * 13u + 7u) % eng.cfg.vocab);
    }
    prefill_len = uint32_t(prompt.size());

    // 1. Plain raw greedy decode
    eng.reset_seq(0);
    int32_t tok = 0;
    uint32_t pos = 0;
    while (pos < prefill_len) {
        const uint32_t n = std::min(chunk, prefill_len - pos);
        std::vector<BatchToken> bt;
        for (uint32_t i = 0; i < n; ++i) bt.push_back({0, pos + i, prompt[pos + i]});
        BatchOut bo = eng.step_batch(bt, pos + n == prefill_len);
        if (pos + n == prefill_len) tok = int32_t(bo.tokens.back());
        pos += n;
    }
    std::vector<int32_t> raw_out = {tok};
    const auto tr0 = std::chrono::steady_clock::now();
    for (uint32_t t = 1; t < decode_toks; ++t) {
        BatchOut bo = eng.step_batch({{0, pos++, tok}}, true);
        tok = int32_t(bo.tokens[0]);
        raw_out.push_back(tok);
    }
    const double raw_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tr0).count();

    // 2. MTP speculative greedy decode (depth = max_depth)
    Q4MtpBackend be{eng, 0, 0, 0, {}, 0, {}, false};
    int32_t first = be.prefill(prompt, chunk);
    vegajet::m5n::SpecConfig sc;
    sc.min_k = max_depth;
    sc.max_k = max_depth;
    vegajet::m5n::AdaptiveK pol(sc);
    vegajet::m5n::SpecStats st;
    auto now_ms = []() {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
    };
    const auto tm0 = std::chrono::steady_clock::now();
    std::vector<int32_t> mtp_out = vegajet::m5n::spec_decode(be, first, decode_toks, {}, pol, st, now_ms);
    const double mtp_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tm0).count();

    uint32_t match = 0;
    for (size_t i = 0; i < std::min(raw_out.size(), mtp_out.size()); ++i)
        if (raw_out[i] == mtp_out[i]) ++match;
    std::printf("VERIFY-MTP (depth=%d): %u/%zu EXACT tokens | raw=%.1f tok/s | mtp=%.1f tok/s (acc=%.1f%%, %.2f tok/step) | %s\n",
                max_depth, match, raw_out.size(),
                (decode_toks - 1u) / (raw_ms / 1000.0),
                (decode_toks - 1u) / (mtp_ms / 1000.0),
                100.0 * st.acceptance(),
                st.steps ? double(st.emitted - 1u) / st.steps : 0.0,
                (match == raw_out.size() && raw_out.size() == mtp_out.size()) ? "PASS" : "MISMATCH");
}

static void bench_worker(Q4Instance& eng, uint32_t worker_id, uint32_t n_chats, uint32_t prefill_len,
                         uint32_t chunk, uint32_t decode_toks, bool profile, bool mtp_bench,
                         double& prefill_tok_s, double& decode_tok_s, double& step_ms_out, double& mtp_ms_out) {
    // 1. Prefill each chat in chunks <= 32
    double pref_ms = 0.0;
    std::vector<int32_t> last_tok(n_chats, 1);
    for (uint32_t c = 0; c < n_chats; ++c) {
        eng.reset_seq(c);
        uint32_t pos = 0;
        while (pos < prefill_len) {
            const uint32_t n = std::min(chunk, prefill_len - pos);
            std::vector<BatchToken> bt;
            bt.reserve(n);
            for (uint32_t i = 0; i < n; ++i)
                bt.push_back({c, pos + i, int32_t((pos + i + c * 17u + 3u) % eng.cfg.vocab)});
            const bool is_last = (pos + n == prefill_len);
            BatchOut bo = eng.step_batch(bt, is_last);
            pref_ms += bo.step_ms;
            if (is_last) last_tok[c] = int32_t(bo.tokens.back());
            pos += n;
        }
    }
    prefill_tok_s = (double(n_chats) * prefill_len) / (pref_ms / 1000.0);

    // 2. Warmup 2 batched decode steps
    uint32_t cur_pos = prefill_len;
    for (int w = 0; w < 2; ++w) {
        std::vector<BatchToken> bt;
        for (uint32_t c = 0; c < n_chats; ++c) bt.push_back({c, cur_pos, last_tok[c]});
        BatchOut bo = eng.step_batch(bt, true);
        for (uint32_t c = 0; c < n_chats; ++c) last_tok[c] = int32_t(bo.tokens[c]);
        ++cur_pos;
    }

    // 3. Timed batched decode steps
    if (profile) {
        for (auto& r : eng.rs) r.q.set_profile(true);
    }
    double dec_ms = 0.0;
    for (uint32_t t = 0; t < decode_toks; ++t) {
        std::vector<BatchToken> bt;
        bt.reserve(n_chats);
        for (uint32_t c = 0; c < n_chats; ++c) bt.push_back({c, cur_pos, last_tok[c]});
        BatchOut bo = eng.step_batch(bt, true);
        dec_ms += bo.step_ms;
        for (uint32_t c = 0; c < n_chats; ++c) last_tok[c] = int32_t(bo.tokens[c]);
        ++cur_pos;
    }
    step_ms_out = dec_ms / decode_toks;
    decode_tok_s = (double(n_chats) * decode_toks) / (dec_ms / 1000.0);

    if (profile && worker_id == 0) {
        eng.print_profile(decode_toks);
        for (auto& r : eng.rs) r.q.set_profile(false);
    }

    // 4. Optional MTP draft latency measurement
    mtp_ms_out = 0.0;
    if (mtp_bench && eng.cfg.has_mtp) {
        const uint32_t n_mtp = 8;
        double mms = 0.0;
        for (uint32_t t = 0; t < n_mtp; ++t) {
            std::vector<BatchToken> bt;
            for (uint32_t c = 0; c < n_chats; ++c) bt.push_back({c, cur_pos - 1u, last_tok[c]});
            BatchOut bo = eng.mtp_step_batch(bt, true);
            mms += bo.step_ms;
        }
        mtp_ms_out = mms / n_mtp;
    }
}

int main(int argc, char** argv) {
    CliOpts o = parse_args(argc, argv);

    vjhsa::System sys;
    sys.init();
    vegajet::m5n::HeatGuard heat;
    std::printf("vj_q4_engine: GPUs=%zu, HeatGuard cards=%zu (peak=%.1f C), ranks=%u, dp=%u\n",
                sys.gpus.size(), heat.cards(), heat.peak_junction(), o.ranks, o.dp);

    if (o.verify_ref) {
        run_verify_ref(sys, heat, o);
        return 0;
    }

    if (o.dp == 1) {
        if (o.devices.size() < o.ranks) vjhsa::die("--devices has fewer cards than --ranks");
        std::vector<uint32_t> devs(o.devices.begin(), o.devices.begin() + o.ranks);
        Q4Instance eng;
        if (o.synth) {
            RefConfig cfg;
            cfg.n_layers = o.layers; cfg.n_experts = o.experts; cfg.vocab = o.vocab;
            cfg.idx_budget = o.idx_budget; cfg.dense_fmt = o.dense_fmt; cfg.exp_fmt = o.exp_fmt;
            cfg.has_ple = !o.no_ple; cfg.has_mtp = true;
            eng.init_synth(sys, heat, o.kdir, cfg, devs, o.chats, o.max_seq, 42ull);
        } else {
            if (o.gguf_path.empty()) vjhsa::die("specify --synth or --gguf PATH");
            eng.init_gguf(sys, heat, o.kdir, o.gguf_path, o.ple_gguf_path, devs, o.chats, o.max_seq);
        }
        eng.merge_sites = o.merge;
        eng.plan_ahead = !o.no_ahead;
        std::printf("Loaded rank 0 weights: %.2f GiB VRAM (total queue alloc: %.2f GiB)\n",
                    double(eng.rs[0].w.vram_bytes) / (1024.0 * 1024.0 * 1024.0),
                    double(eng.rs[0].q.bytes) / (1024.0 * 1024.0 * 1024.0));

        if (!o.baseline.empty()) return run_baseline(eng, heat, o.baseline, o.chunk, o.tokens, o.mtp_depth, o.lookup, o.adaptive);
        if (!o.many.empty()) return run_many(eng, heat, o.many, o.tokens, o.lookup);
        if (o.step_profile) { profile_steps(eng); return 0; }
        if (!o.path_test.empty()) return run_path_test(eng, o.path_test, o.chunk, o.tokens);
        if (!o.cache_test.empty()) return run_cache_test(eng, o.cache_test, o.chunk, o.tokens, size_t(o.cache_gb * 1e9), o.mtp_depth);
        if (o.suite) {
            // Single-load full benchmark suite: parity + raw M=1 + MTP (fixed & gated) + prefill (512/2048/8000) + multi-chat!
            std::vector<int32_t> prompt = o.prompt_tokens;
            if (prompt.empty()) prompt = {9707, 11, 1246, 525, 498, 30, 198, 9707, 11, 1246, 525, 498, 30, 198, 9707, 11};
            run_verify_batch(eng, prompt, std::min<uint32_t>(16u, o.chunk), 12);
            run_verify_mtp(eng, uint32_t(prompt.size()), std::min<uint32_t>(16u, o.chunk), 24, o.mtp_depth, prompt);

            // Raw decode M=1 with profile
            double p_ts = 0, d_ts = 0, s_ms = 0, m_ms = 0;
            bench_worker(eng, 0, 1, 64, std::min<uint32_t>(32u, o.chunk), 32, o.profile, true, p_ts, d_ts, s_ms, m_ms);
            std::printf("MEASURED [SUITE ranks=%u raw M=1]: %.2f ms/step (%.1f tok/s) | mtp_draft=%.2f ms | peak_j=%.1f C\n",
                        o.ranks, s_ms, d_ts, m_ms, heat.peak_junction());

            // MTP decode (depth=3, DraftGate) on realistic repeating/prose prompt
            {
                std::vector<int32_t> mp = prompt;
                while (mp.size() < 64) mp.push_back(prompt[mp.size() % prompt.size()]);
                for (int use_gate = 0; use_gate <= 1; ++use_gate) {
                    Q4MtpBackend be{eng, 0, 0, 0, {}, 0, {}, false};
                    int32_t first = be.prefill(mp, std::min<uint32_t>(32u, o.chunk));
                    vegajet::m5n::SpecConfig sc; sc.min_k = use_gate ? 1 : o.mtp_depth; sc.max_k = o.mtp_depth;
                    vegajet::m5n::AdaptiveK pol(sc); vegajet::m5n::DraftGate gate(true); vegajet::m5n::SpecStats st;
                    auto now_ms = []() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
                    const auto td0 = std::chrono::steady_clock::now();
                    auto gen = vegajet::m5n::spec_decode(be, first, 64, {}, pol, st, now_ms, use_gate ? &gate : nullptr);
                    const double dec_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
                    std::printf("MEASURED [SUITE ranks=%u MTP d=%d gate=%d]: %.1f tok/s (acc=%.1f%%, %.2f tok/step, %zu toks in %.1f ms) | peak_j=%.1f C\n",
                                o.ranks, o.mtp_depth, use_gate, (gen.size() - 1) / (dec_ms / 1000.0),
                                100.0 * st.acceptance(), st.steps ? double(st.emitted - 1u) / st.steps : 0.0,
                                gen.size(), dec_ms, heat.peak_junction());
                }
            }

            // Prefill sweep at chunk <= 32 (512, 2048, and up to max_seq)
            for (uint32_t plen : {512u, 2048u, 8000u}) {
                if (plen + 32u > o.max_seq) continue;
                eng.reset_seq(0);
                double pms = 0.0;
                uint32_t pos = 0;
                while (pos < plen) {
                    const uint32_t n = std::min(o.chunk, plen - pos);
                    std::vector<BatchToken> bt; bt.reserve(n);
                    for (uint32_t i = 0; i < n; ++i) bt.push_back({0, pos + i, int32_t((pos + i * 7u + 3u) % eng.cfg.vocab)});
                    BatchOut bo = eng.step_batch(bt, pos + n == plen);
                    pms += bo.step_ms;
                    pos += n;
                }
                std::printf("MEASURED [SUITE ranks=%u prefill=%u chunk=%u]: %.1f tok/s (%.1f ms) | peak_j=%.1f C\n",
                            o.ranks, plen, o.chunk, plen / (pms / 1000.0), pms, heat.peak_junction());
            }

            // Multi-chat sweep up to o.chats
            for (uint32_t c : {4u, 8u, 16u, 24u}) {
                if (c > o.chats) continue;
                bench_worker(eng, 0, c, 32, std::min<uint32_t>(32u, o.chunk), 20, false, false, p_ts, d_ts, s_ms, m_ms);
                std::printf("MEASURED [SUITE ranks=%u chats=%u]: %.2f ms/step (%.1f tok/s/chat, %.1f TOTAL tok/s) | peak_j=%.1f C\n",
                            o.ranks, c, s_ms, 1000.0 / s_ms, d_ts, heat.peak_junction());
            }
            return 0;
        }
        if (o.verify_batch) {
            std::vector<int32_t> prompt = o.prompt_tokens;
            if (prompt.empty()) {
                prompt.resize(o.prefill);
                for (uint32_t i = 0; i < o.prefill; ++i) prompt[i] = int32_t((i * 13u + 7u) % eng.cfg.vocab);
            }
            run_verify_batch(eng, prompt, o.chunk, o.tokens);
            return 0;
        }
        if (o.verify_mtp) {
            run_verify_mtp(eng, o.prefill, o.chunk, o.tokens, o.mtp_depth, o.prompt_tokens);
            return 0;
        }
        if (o.spec_mtp && o.chats == 1u) {
            std::vector<int32_t> prompt = o.prompt_tokens;
            if (prompt.empty()) {
                prompt.resize(o.prefill);
                for (uint32_t i = 0; i < o.prefill; ++i) prompt[i] = int32_t((i * 13u + 7u) % eng.cfg.vocab);
            }
            Q4MtpBackend be{eng, 0, 0, 0, {}, 0, {}, false};
            const auto tp0 = std::chrono::steady_clock::now();
            int32_t first = be.prefill(prompt, o.chunk);
            const double pref_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();
            vegajet::m5n::SpecConfig sc;
            sc.min_k = o.spec_gate ? 1 : o.mtp_depth;
            sc.max_k = o.mtp_depth;
            vegajet::m5n::AdaptiveK pol(sc);
            vegajet::m5n::DraftGate gate(true);
            vegajet::m5n::SpecStats st;
            auto now_ms = []() {
                return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
            };
            const auto td0 = std::chrono::steady_clock::now();
            auto gen = vegajet::m5n::spec_decode(be, first, o.tokens, {}, pol, st, now_ms, o.spec_gate ? &gate : nullptr);
            const double dec_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
            std::printf("MEASURED [MTP ranks=%u depth=%d gate=%d prefill=%zu chunk=%u]: prefill=%.1f tok/s | "
                        "MTP decode=%.1f tok/s (%zu toks in %.1f ms, steps=%llu, acc=%.1f%%, %.2f tok/step) | "
                        "peak_j=%.1f C heat_pause=%.0f ms\n",
                        o.ranks, o.mtp_depth, o.spec_gate ? 1 : 0, prompt.size(), o.chunk,
                        prompt.size() / (pref_ms / 1000.0),
                        (gen.size() > 1 ? gen.size() - 1 : 1) / (dec_ms / 1000.0),
                        gen.size(), dec_ms, (unsigned long long)st.steps, 100.0 * st.acceptance(),
                        st.steps ? double(st.emitted - 1u) / st.steps : 0.0,
                        heat.peak_junction(), heat.paused_ms());
            return 0;
        }

        double pref_ts = 0, dec_ts = 0, step_ms = 0, mtp_ms = 0;
        bench_worker(eng, 0, o.chats, o.prefill, o.chunk, o.tokens, o.profile, o.mtp_bench,
                     pref_ts, dec_ts, step_ms, mtp_ms);
        std::printf("MEASURED [ranks=%u dp=1 chats=%u prefill=%u chunk=%u]: prefill=%.1f tok/s | "
                    "decode=%.2f ms/step (%.1f tok/s/chat, %.1f TOTAL tok/s) | mtp_draft=%.2f ms | "
                    "peak_j=%.1f C heat_pause=%.0f ms\n",
                    o.ranks, o.chats, o.prefill, o.chunk, pref_ts, step_ms,
                    1000.0 / step_ms, dec_ts, mtp_ms, heat.peak_junction(), heat.paused_ms());
    } else {
        // DP=3: 3 independent single-card copies running in parallel!
        if (o.devices.size() < 3) vjhsa::die("--dp 3 requires 3 devices in --devices 0,1,2");
        const uint32_t chats_per_card = std::max<uint32_t>(1, (o.chats + 2u) / 3u);
        std::vector<std::unique_ptr<Q4Instance>> insts(3);
        for (uint32_t w = 0; w < 3; ++w) {
            insts[w] = std::make_unique<Q4Instance>();
            insts[w]->merge_sites = o.merge;
            insts[w]->plan_ahead = !o.no_ahead;
            if (o.synth) {
                RefConfig cfg;
                cfg.n_layers = o.layers; cfg.n_experts = o.experts; cfg.vocab = o.vocab;
                cfg.idx_budget = o.idx_budget; cfg.dense_fmt = o.dense_fmt; cfg.exp_fmt = o.exp_fmt;
                cfg.has_ple = !o.no_ple; cfg.has_mtp = true;
                insts[w]->init_synth(sys, heat, o.kdir, cfg, {o.devices[w]}, chats_per_card, o.max_seq, 42ull + w);
            } else {
                if (o.gguf_path.empty()) vjhsa::die("specify --synth or --gguf PATH");
                insts[w]->init_gguf(sys, heat, o.kdir, o.gguf_path, o.ple_gguf_path, {o.devices[w]}, chats_per_card, o.max_seq);
            }
        }
        std::printf("DP=3 loaded: %.2f GiB weights/card, %u chats/card (%u total)\n",
                    double(insts[0]->rs[0].w.vram_bytes) / (1024.0 * 1024.0 * 1024.0),
                    chats_per_card, o.chats);

        if (o.suite) {
            for (uint32_t total_c : {4u, 8u, 16u, 24u}) {
                if (total_c > o.chats) continue;
                double pref_ts[3] = {}, dec_ts[3] = {}, step_ms[3] = {}, mtp_ms[3] = {};
                std::vector<std::thread> ths;
                for (uint32_t w = 0; w < 3; ++w) {
                    const uint32_t my_c = (total_c / 3u) + (w < (total_c % 3u) ? 1u : 0u);
                    if (my_c == 0u) continue;
                    ths.emplace_back([&, w, my_c] {
                        bench_worker(*insts[w], w, my_c, 32, std::min<uint32_t>(32u, o.chunk), 24, false, false,
                                     pref_ts[w], dec_ts[w], step_ms[w], mtp_ms[w]);
                    });
                }
                for (auto& t : ths) t.join();
                const double total_dec = dec_ts[0] + dec_ts[1] + dec_ts[2];
                const double max_step = std::max({step_ms[0], step_ms[1], step_ms[2]});
                std::printf("MEASURED [SUITE DP=3 chats=%u]: %.2f ms/step max (%.1f tok/s/chat min, %.1f TOTAL tok/s) | peak_j=%.1f C\n",
                            total_c, max_step, 1000.0 / max_step, total_dec, heat.peak_junction());
            }
            return 0;
        }

        double pref_ts[3] = {}, dec_ts[3] = {}, step_ms[3] = {}, mtp_ms[3] = {};
        std::vector<std::thread> ths;
        for (uint32_t w = 0; w < 3; ++w) {
            const uint32_t my_chats = (w == 2) ? (o.chats - 2u * (o.chats / 3u)) : (o.chats / 3u);
            const uint32_t active_c = std::max<uint32_t>(1, my_chats);
            ths.emplace_back([&, w, active_c] {
                bench_worker(*insts[w], w, active_c, o.prefill, o.chunk, o.tokens, o.profile && w == 0, o.mtp_bench,
                             pref_ts[w], dec_ts[w], step_ms[w], mtp_ms[w]);
            });
        }
        for (auto& t : ths) t.join();
        const double total_pref = pref_ts[0] + pref_ts[1] + pref_ts[2];
        const double total_dec = dec_ts[0] + dec_ts[1] + dec_ts[2];
        const double avg_step = (step_ms[0] + step_ms[1] + step_ms[2]) / 3.0;
        std::printf("MEASURED [ranks=1 dp=3 chats=%u prefill=%u chunk=%u]: prefill=%.1f tok/s total | "
                    "decode=%.2f ms/step avg (%.1f tok/s/chat, %.1f TOTAL tok/s) | "
                    "peak_j=%.1f C heat_pause=%.0f ms\n",
                    o.chats, o.prefill, o.chunk, total_pref, avg_step,
                    1000.0 / avg_step, total_dec, heat.peak_junction(), heat.paused_ms());
    }
    return 0;
}

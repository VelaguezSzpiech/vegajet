// SPDX-License-Identifier: AGPL-3.0-only
#include "core/guarded_greedy.hpp"
#include "core/committed_loop_guard.hpp"
#include "cli/pack_sampling.hpp"
#include "core/ds41_defaults.hpp"
#include "core/sampler.hpp"
#include "core/sampler_stack.hpp"
#include "tests/test_common.hpp"
#include <chrono>
#include <cstring>
#include <random>

using namespace vegajet::sampling;

static void presence() {
    StackParams p;
    p.temperature = 0;
    p.top_k = 1; // raw top-1 is not sufficient after demotion
    p.presence_penalty = 1.5f;
    p.penalty_last_n = 0; // independent of frequency/repeat
    SamplerStack stack(p);
    SamplerParams q;
    q.presence_penalty = p.presence_penalty;
    Sampler simple(q);
    const float row[] = {4, 3, 0};
    for (int i = 0; i < 20481; ++i) {
        const int id = i == 0 ? 0 : 2;
        stack.accept(id);
        simple.accept(id);
        if (i == 12000 || i >= 20479) {
            const int expected = i < 20480 ? 1 : 0;
            VJ_CHECK(stack.sample(row, 3).id == expected);
            VJ_CHECK(simple.sample(row, 3) == expected);
            VJ_CHECK(simple.sample_candidates({{0, 4}, {1, 3}}) == expected);
        }
    }
    p.presence_window = 3;
    p.n_logprobs = 3;
    SamplerStack short_win(p);
    for (int i : {0, 2, 0, 2}) short_win.accept(i);
    const auto r = short_win.sample(row, 3);
    VJ_CHECK(r.id == 1 && r.top[1].id == 0 && std::abs(r.top[0].logprob - r.top[1].logprob - .5f) < 1e-5);
    short_win.reset();
    VJ_CHECK(short_win.sample(row, 3).id == 0);

    // Zero disables both state and edits, including negative zero. Compare
    // tokens to direct greedy and logprob bits to a history-free sampler.
    p.presence_penalty = 0;
    SamplerStack off(p);
    p.presence_window = 20480;
    p.presence_penalty = -0.f;
    SamplerStack clean(p);
    std::mt19937 gen(37);
    std::vector<float> logits(103);
    for (int i = 0; i < 30000; ++i) off.accept(i % 103);
    for (int i = 0; i < 256; ++i) {
        for (auto& f : logits) f = static_cast<float>(gen() % 101) / 17.f;
        const auto a = off.sample(logits.data(), logits.size());
        const auto b = clean.sample(logits.data(), logits.size());
        VJ_CHECK(a.id == std::max_element(logits.begin(), logits.end()) - logits.begin());
        VJ_CHECK(a.id == b.id && !std::memcmp(&a.logprob, &b.logprob, sizeof(float)));
        off.accept(a.id);
    }
    // Dense reference for the lazy top-k boundary (ties, duplicates, expiry).
    p.presence_penalty = 1.5f;
    p.presence_window = 37;
    p.temperature = .9f;
    p.top_k = 7;
    p.n_logprobs = 0;
    SamplerStack lazy(p);
    p.presence_penalty = 0;
    SamplerStack reference(p);
    std::vector<int> history;
    for (int i = 0; i < 500; ++i) {
        for (auto& f : logits) f = static_cast<float>(gen() % 12) / 4.f;
        const auto a = lazy.sample(logits.data(), logits.size());
        for (size_t j = 0; j < logits.size(); ++j)
            if (std::find(history.begin(), history.end(), int(j)) != history.end()) logits[j] -= 1.5f;
        VJ_CHECK(a.id == reference.sample(logits.data(), logits.size()).id);
        lazy.accept(a.id); reference.accept(a.id);
        history.push_back(a.id);
        if (history.size() > 37) history.erase(history.begin());
    }
}

static void loops() {
    for (size_t p : {20, 200, 3000, 6000, 6001}) {
        LoopGuard g;
        // A unique marker and a nonperiodic body avoid shorter tail runs.
        std::string data(p, '!');
        std::mt19937 gen(9);
        for (size_t j = 1; j < p; ++j) data[j] = char('a' + gen() % 26);
        const auto check = (std::max<size_t>(5 * p, 200) + 255) / 256 * 256;
        std::string stream;
        while (stream.size() < check + 50) stream += data;
        VJ_CHECK(!g.try_append(std::string_view(stream).substr(0, check - 1)));
        VJ_CHECK(g.try_append(std::string_view(stream).substr(check - 1, 51)) == (p <= 6000 ? p : 0));
        VJ_CHECK(!g.try_append("?")); // rejected piece rolled back
    }
    LoopGuard collisions;
    // Many identical suffix tags, but no 200-char loop until the last checkpoint.
    std::string near;
    for (int i = 0; i < 16; ++i) near += std::string(127, 'a') + char('b' + i);
    VJ_CHECK(!collisions.try_append(near));
    VJ_CHECK(collisions.try_append(std::string(256, 'a')) == 1);
    LoopGuard normal;
    for (int i = 0; i < 2000; ++i) {
        const auto n = std::to_string(i);
        VJ_CHECK(!normal.try_append("At step " + n + " the reader checks the next item.\n"));
        VJ_CHECK(!normal.try_append("if (items[" + n + "].ready()) emit(" + n + ");\n"));
    }
    LoopGuard utf;
    for (int i = 0; i < 255; ++i) VJ_CHECK(!utf.try_append("界"));
    VJ_CHECK(!utf.try_append("\xe7"));
    VJ_CHECK(utf.try_append("\x95\x8c") == 1);
    LoopGuard edge;
    VJ_CHECK(!edge.try_append(std::string(57, 'b') + std::string(199, 'a')));
}

static void redraw() {
    using A = GuardedGreedy::Action;
    int reads = 0;
    auto read = [&](std::vector<float>& row) { ++reads; row = {4, 3, 0}; return true; };
    auto stop = [](int id) { return id == 2; };
    auto decode = [](int id) { return id ? "b" : "a"; };
    GuardedGreedy control(0, 20480, true, {});
    int id = 0;
    std::string piece;
    for (int i = 0; i < 255; ++i) VJ_CHECK(control.choose(id, piece, read, decode, stop) == A::Emit && id == 0);
    VJ_CHECK(!reads && control.choose(id, piece, read, decode, stop) == A::Emit && id == 1 && piece == "b");
    VJ_CHECK(reads == 1);
    std::vector<int32_t> prompt(20480, 2);
    prompt.front() = 0;
    GuardedGreedy penalty(1.5f, 20480, false, prompt);
    id = 0;
    VJ_CHECK(penalty.choose(id, piece, read, decode, stop) == A::Emit && id == 1 && reads == 2);
    id = 0;
    // Committing 1 evicted the oldest prompt token (0): no readback now.
    VJ_CHECK(penalty.choose(id, piece, read, decode, stop) == A::Emit && id == 0 && reads == 2);
    // Both 0 and 1 are now present, so the common penalty preserves their order.
    VJ_CHECK(penalty.choose(id, piece, read, decode, stop) == A::Emit && id == 0 && reads == 3);
    GuardedGreedy fail(1.5f, 20480, false, {0});
    VJ_CHECK(fail.choose(id, piece, [](auto&) { return false; }, decode, stop) == A::Error);
    GuardedGreedy boost(-1.5f, 20480, false, {1});
    VJ_CHECK(boost.choose(id, piece, read, decode, stop) == A::Emit && id == 1);
    GuardedGreedy stuck(0, 20480, true, {});
    VJ_CHECK(stuck.choose(id, piece, read, [](int) { return std::string(256, 'x'); }, stop) == A::Stop);
}

static void enumeration() {
    using namespace vegajet::serve;
    setenv("VJ_LOOP_GUARD", "1", 1);
    auto run = [](std::string prefix, std::string suffix, int n) {
        return generate_with_loop_guard(true, 0, {}, [&](const TokenSink& emit) {
            GenerateResult r;
            for (int i = 1; i <= n; ++i) {
                // Split even multi-digit runs between token pieces.
                for (char c : prefix + std::to_string(i) + suffix) {
                    ++r.completion_tokens;
                    if (!emit(std::string_view(&c, 1))) return r;
                }
            }
            return r;
        });
    };
    VJ_CHECK(run("Step ", ": ...\n", 68).finish == FinishReason::LoopDetected);
    VJ_CHECK(run("", ", ", 68).finish == FinishReason::LoopDetected);
    VJ_CHECK(run("Step ", ": ...\n", 5).finish == FinishReason::Stop);
    VJ_CHECK(run("items[", "] = true;\n", 68).finish == FinishReason::Stop);
    VJ_CHECK(run("", ", ", 11).finish == FinishReason::Stop);
}

static void fast_seam() {
    using namespace vegajet::serve;
    VJ_CHECK(::clearenv() == 0);
    setenv("VJ_LOOP_GUARD", "1", 1);
    const char* flags[] = {"VJ_DS41_FAST_HEAD", "VJ_DS41_RAW_FAST_REPLAY", "VJ_DS41_RAW_SOL_V2",
                           "VJ_DS41_RAW_WOB_AR_OVERLAP", "VEGAJET_SPEC_CASCADE"};
    for (auto key : flags) setenv(key, "1", 1);
    setenv("VEGAJET_DS41_VERIFY", "12", 1);
    vegajet::cli::PackSampling pack;
    unsetenv("VJ_DS41_HEAD_RESCAN");
    vegajet::Ds41PackOptions request;
    request.host_logits = pack.needs_host_logits();
    VJ_CHECK(!pack.allow_presence() && !request.host_logits && vegajet::resolve_ds41_pack_options("", request).applied);
    for (auto key : flags) VJ_CHECK(std::string_view(getenv(key)) == "1");
    VJ_CHECK(std::string_view(getenv("VEGAJET_DS41_VERIFY")) == "12");
    std::string bytes;
    TokenSink sink = [&](std::string_view piece) { bytes += piece; return true; };
    // Mock accepted 12-token bursts with UTF-8 characters split across tokens.
    auto verify = [&](const TokenSink& emit) {
        GenerateResult r;
        r.finish = FinishReason::Length;
        for (int burst = 0; burst < 50; ++burst) {
            for (int i = 0; i < 12; ++i) {
                ++r.completion_tokens;
                if (!emit(i % 2 ? "\x95\x8c" : "\xe7")) return r;
            }
        }
        return r;
    };
    auto result = generate_with_loop_guard(true, pack.penalty, sink, verify);
    VJ_CHECK(result.completion_tokens == 512 && bytes.size() == 256 * 3);
    VJ_CHECK(std::string_view(finish_reason_name(result.finish)) == "loop_detected");
    int calls = 0;
    TokenSink limit = [&](std::string_view) { return ++calls < 512; };
    VJ_CHECK(generate_with_loop_guard(true, 0, limit, verify).finish == FinishReason::LoopDetected);
    VJ_CHECK(generate_with_loop_guard(true, 1, sink, verify).completion_tokens == 600);
    setenv("VJ_LOOP_GUARD", "0", 1);
    VJ_CHECK(generate_with_loop_guard(true, 0, sink, verify).completion_tokens == 600);
    setenv("VJ_DS41_HEAD_RESCAN", "1", 1);
    VJ_CHECK(pack.allow_presence() && !pack.needs_host_logits()); // allow per-request penalty on fast head
    pack.penalty = 1;
    VJ_CHECK(pack.allow_presence() && !pack.needs_host_logits()); // CLI penalty must not lower away fast head
    for (auto key : flags) VJ_CHECK(std::string_view(getenv(key)) == "1");
    VJ_CHECK(std::string_view(getenv("VEGAJET_DS41_VERIFY")) == "12");
    pack.host_logits = true;
    request.host_logits = pack.needs_host_logits();
    VJ_CHECK(request.host_logits && !vegajet::resolve_ds41_pack_options("", request).error.empty());
    pack.host_logits = false;
    unsetenv("VJ_DS41_HEAD_RESCAN");
    request.host_logits = pack.needs_host_logits();
    VJ_CHECK(request.host_logits && !vegajet::resolve_ds41_pack_options("", request).error.empty());
    VJ_CHECK(std::string_view(getenv("VEGAJET_DS41_VERIFY")) == "12"); // conflicting requests are not overwritten
    VJ_CHECK(::clearenv() == 0);
    VJ_CHECK(vegajet::resolve_ds41_pack_options("", request).applied);
    for (auto key : flags) VJ_CHECK(std::string_view(getenv(key)) == "0");
    VJ_CHECK(std::string_view(getenv("VEGAJET_DS41_VERIFY")) == "0");
}

int main() {
    presence(); loops(); redraw(); enumeration(); fast_seam();
    PresenceWindow w(20480);
    for (int i = 0; i < 20480; ++i) w.accept(i);
    const auto begin = std::chrono::steady_clock::now();
    int hits = 0;
    for (int i = 0; i < 500000; ++i) {
        hits += w.needs_row(i % 32768, 1.5f);
        w.accept((i + 20480) % 32768);
    }
    VJ_CHECK(hits == 500000);
    std::printf("PASS: presence, parity, loop periods, redraw; 20K lookup + eviction + insert %.3f us/tok (CPU only)\n",
                std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - begin).count() / hits);
}

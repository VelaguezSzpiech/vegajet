// SPDX-License-Identifier: AGPL-3.0-only
#include "vegajet/spine/chat_format.hpp"
#include "vegajet/spine/reasoning.hpp"
#include "vegajet/spine/sampler.hpp"
#include "vegajet/spine/vram_planner.hpp"
#include <array>
#include <cassert>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>

using namespace vegajet::spine;
namespace {
template<class Error, class F> void expect_error(F f) {
    try { f(); } catch (const Error&) { return; }
    assert(false && "missing expected exception");
}
void test_sampler() {
    const float logits[] = {3, 5, 4, 5};
    const int history[] = {1, 3, 1};
    assert(Sampler{}.sample(logits, history) == 1);
    SamplerConfig c;
    c.temperature = -1;
    c.repeat_penalty = 2;
    assert(Sampler(c).sample(logits, history) == 2);
    const float negative[] = {-2, -3};
    const int zero[] = {0};
    assert(Sampler(c).sample(negative, zero) == 1);
    c.repeat_last_n = 1;
    assert(Sampler(c).sample(logits, history) == 3);
    c.repeat_last_n = 0;
    assert(Sampler(c).sample(logits, history) == 1);
    c = {};
    c.frequency_penalty = .75f;
    assert(Sampler(c).sample(logits, history) == 3);
    c.frequency_penalty = 0;
    c.presence_penalty = 1.5f;
    assert(Sampler(c).sample(logits, history) == 2);
    c.temperature = 1;
    c.top_k = 1;
    assert(Sampler(c).sample(logits, history) == 2);
    c = {};
    c.temperature = 1;
    c.seed = 987;
    const float scores[] = {0, 2, 1, -INFINITY};
    auto distribution = [&](SamplerConfig config) {
        Sampler a(config), b(config);
        std::array<int, 4> count{};
        for (int i = 0; i < 4096; ++i) {
            int id = a.sample(scores);
            assert(id == b.sample(scores));
            ++count.at(id);
        }
        assert(count[3] == 0);
        return count;
    };
    auto counts = distribution(c);
    assert(counts[1] > 2500 && counts[1] < 2900 && counts[0] > 250);
    c.temperature = 10;
    assert(distribution(c)[1] < 1800);
    c.temperature = 1;
    c.top_k = 2;
    counts = distribution(c);
    assert(!counts[0] && counts[2] > 800);
    c.top_k = 0;
    c.top_p = .65f;
    assert(distribution(c)[1] == 4096);
    c.top_p = .75f;
    counts = distribution(c);
    assert(!counts[0] && counts[2] > 800);
    c.top_p = 1;
    c.min_p = .2f;
    assert(distribution(c) == counts);
    c.min_p = .4f;
    assert(distribution(c)[1] == 4096);
    c.min_p = 1;
    Sampler ties(c);
    bool first = false, last = false;
    for (int i = 0; i < 100; ++i) {
        auto id = ties.sample(logits);
        first |= id == 1;
        last |= id == 3;
        assert(id == 1 || id == 3);
    }
    assert(first && last);
    expect_error<std::invalid_argument>([] { Sampler{}.sample({}); });
    expect_error<std::invalid_argument>([] { Sampler({.repeat_penalty = 0}); });
    const float masked[] = {-INFINITY, -INFINITY};
    expect_error<std::domain_error>([&] { Sampler{}.sample(masked); });
}
void test_stops() {
    StopMatcher m({"END", "STOP"});
    assert(m.push("hello EN") == "hello " && !m.stopped());
    assert(m.push("xST") == "ENx");
    assert(m.push("OPignored") == "" && m.stopped());
    assert(m.push("more").empty() && m.finish().empty());
    StopMatcher eof({"abc", "abcd"});
    assert(eof.push("abab") == "ab" && eof.finish() == "ab");
    StopMatcher early({"later", "first"});
    assert(early.push("a first later") == "a ");
    StopMatcher unicode({"🛑!"});
    std::string result;
    for (char c : std::string("é🛑!xyz")) {
        auto part = unicode.push({&c, 1});
        assert(part.empty() || part == "é");
        result += part;
    }
    assert(result == "é" && unicode.stopped());
    expect_error<std::invalid_argument>([] { StopMatcher bad({""}); });
}
void test_reasoning() {
    assert(default_thinking_budget(parse_reasoning_effort("off"), 500) == 0);
    assert(default_thinking_budget(parse_reasoning_effort("low"), 600) == 512);
    assert(default_thinking_budget(parse_reasoning_effort("medium"), 5000) == 2048);
    assert(default_thinking_budget(parse_reasoning_effort("high"), 8000) == 6144);
    assert(default_thinking_budget(parse_reasoning_effort("xhigh"), 20000) == 12288);
    assert(default_thinking_budget(ReasoningEffort::kHigh, 30) == 30);
    expect_error<std::invalid_argument>([] { parse_reasoning_effort("bad"); });
    const std::string text = "a<think>one</think>b[THINK]two[/THINK]c<|thought|>3</|thought|>d<thi";
    for (size_t split = 0; split <= text.size(); ++split) {
        ReasoningParser p;
        auto a = p.push(text.substr(0, split));
        auto b = p.push(text.substr(split));
        auto tail = p.finish();
        assert(a.reasoning_delta + b.reasoning_delta == "onetwo3");
        assert(a.content_delta + b.content_delta + tail.content_delta == "abcd<thi");
    }
    ReasoningParser p(2);
    assert(p.push("start<th").content_delta == "start");
    assert(p.push("ink>").reasoning_delta.empty() && p.thinking_tokens() == 0);
    assert(p.push("one").reasoning_delta == "one" && !p.should_force_close());
    assert(p.push("two").reasoning_delta == "two" && p.should_force_close());
    expect_error<std::logic_error>([&] { p.push("extra"); });
    assert(p.force_close() == "</think>" && p.force_close().empty());
    assert(p.push("visible").content_delta == "visible");
    assert(p.thinking_tokens() == 2);
    ReasoningParser q(1);
    q.push("[TH");
    q.push("INK]x");
    assert(q.should_force_close() && q.force_close() == "[/THINK]");
    ReasoningParser partial(1);
    partial.push("<think>x</th");
    assert(partial.force_close() == "ink>");
    ReasoningParser disabled(0);
    assert(disabled.push("<|thought|>hidden").reasoning_delta.empty());
    assert(disabled.force_close() == "</|thought|>");
    ReasoningParser ambiguous(2);
    ambiguous.push("<think><");
    assert(ambiguous.push("x").reasoning_delta == "<x");
    assert(ambiguous.thinking_tokens() == 2 && ambiguous.should_force_close());
    ReasoningParser unfinished;
    unfinished.push("<think>body");
    unfinished.push("</");
    assert(unfinished.finish().reasoning_delta == "</" && unfinished.thinking_tokens() == 2);
    ReasoningParser natural(1);
    auto d = natural.push("[THINK]x[/THINK]ok");
    assert(d.reasoning_delta == "x" && d.content_delta == "ok" && !natural.should_force_close());
}
void test_tools() {
    auto calls = parse_tool_calls(R"(text <tool_call>{"name":"get","arguments":{"x":1}}</tool_call>)");
    assert(calls.size() == 1 && calls[0].id == "call_0");
    assert(normalize_openai_tool_calls_json(calls) ==
        R"([{"id":"call_0","type":"function","function":{"name":"get","arguments":"{\"x\":1}"}}])");
    assert(normalize_anthropic_tool_use_json(calls) ==
        R"([{"type":"tool_use","id":"call_0","name":"get","input":{"x":1}}])");
    calls = parse_tool_calls(R"(prefix [TOOL_CALLS][{"arguments":{"s":"} ] \"","a":[1,null,true,{}]},"name":"a"},
        {"name":"b","arguments":"{\"y\":false}"}] followed by
        ```json
        {"name":"\uD83D\uDE80","arguments":{"n":-1.2e+3}}
        ```
        <tool_call>{"name":"last","arguments":{"v":"</tool_call>"}}</tool_call>)");
    assert(calls.size() == 4 && calls[0].name == "a" && calls[1].arguments_json == R"({"y":false})");
    assert(calls[2].name == "🚀" && calls[3].id == "call_3");
    assert(normalize_anthropic_tool_use_json(calls).find("\"input\":{\"y\":false}") != std::string::npos);
    assert(normalize_openai_tool_calls_json({}) == "[]");
    assert(normalize_anthropic_tool_use_json({}) == "[]");
    for (auto bad : {R"({"name":"x","arguments":{}})",
                     R"(<tool_call>{"name":"x","arguments":{"key":[1}}</tool_call>)",
                     R"(<tool_call>{"name":"x","arguments":{"n":00}}</tool_call>)",
                     R"(<tool_call>{"name":"x","arguments":{}})",
                     R"([TOOL_CALLS][{"name":"x","arguments":{}},{"name":"oops"}])",
                     R"(```json {"name":"\ud800","arguments":{}} ```)",
                     R"(```json {"name":"x","arguments":{}})"})
        assert(parse_tool_calls(bad).empty());
    expect_error<std::invalid_argument>([] {
        normalize_anthropic_tool_use_json({{"id", "name", "{}]}"}});
    });
}
void test_planner() {
    // 1 MiB/token across two cards; each has exactly 4 GiB left for KV.
    ModelGeometry g{64, 64, 128, 10, 1, 1};
    RigBudget rig{2, 10};
    auto p = compute_vram_plan(g, rig, 2);
    assert(p.fits && p.max_ctx == 4096 && p.max_chats == 2);
    assert(p.weights_per_card_gib == 5 && p.kv_per_card_gib == 4 && p.headroom_per_card_gib == 0);
    assert(!compute_vram_plan(g, rig, 2, 4097).fits);
    p = compute_vram_plan(g, rig, 0, 2000);
    assert(p.fits && p.max_chats == 4 && p.headroom_per_card_gib > 0);
    assert(!compute_vram_plan(g, rig, 5, 2000).fits);
    assert(compute_vram_plan(g, rig, 3).max_ctx == 2048);
    assert(compute_vram_plan(g, rig, 0).max_ctx == 8192);
    assert(!compute_vram_plan(g, rig, 9).fits);
    assert(!compute_vram_plan(g, rig, 0, 9000).fits);
    g.kv_bytes_per_elem = .75;
    assert(compute_vram_plan(g, rig, 1).max_ctx == 10240);
    g.kv_bytes_per_elem = 2;
    assert(compute_vram_plan(g, rig, 1).max_ctx == 4096);
    assert(!compute_vram_plan(g, {0, 10}, 1).fits);
    assert(!compute_vram_plan(g, rig, -1).fits);
    g.weights_gib = 21;
    assert(!compute_vram_plan(g, rig, 1, 1).fits);
    g.weights_gib = std::numeric_limits<double>::quiet_NaN();
    assert(!compute_vram_plan(g, rig, 1).fits);
}
} // namespace
int main() {
    test_sampler();
    test_stops();
    test_reasoning();
    test_tools();
    test_planner();
    std::cout << "PASS: 5/5 Spine test groups\n";
}

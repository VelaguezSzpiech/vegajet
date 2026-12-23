// SPDX-License-Identifier: AGPL-3.0-only
#include "core/ds41_chat.hpp"
#include "core/json_lite.hpp"

#include <algorithm>

namespace vegajet::ds41chat {
namespace {
constexpr char kDsml[] = "｜DSML｜";
constexpr char kOpen[] = "<｜DSML｜ calls>\n";
constexpr char kThink[] = "<think>";
constexpr char kEndThink[] = "</think>";

} // namespace

struct CachedTokenizer::Prompt {
    const bpe::Tokenizer& tok;
    CachedTokenizer& cache;
    std::vector<int32_t> ids;
    std::string literal;
    size_t span = 0, bytes = 0;

    void flush() {
        if (literal.empty()) return;
        auto& spans = cache.spans_;
        // Compare the actual rendered bytes, so edits, tool reordering and thinking-mode
        // changes cannot reuse stale IDs. Skip tiny fragments (especially DSML tags).
        const bool eligible = literal.size() >= 256 && span < 4096 && literal.size() <= cache.budget_ - bytes;
        if (eligible && span < spans.size() && spans[span].text == literal) {
            const auto& plain = spans[span++].ids;
            ids.insert(ids.end(), plain.begin(), plain.end());
            cache.reused_ += plain.size();
            bytes += literal.size() + plain.size() * sizeof(int32_t);
        } else {
            const auto plain = tok.encode(literal, false, false);
            ids.insert(ids.end(), plain.begin(), plain.end());
            if (eligible) {
                spans.resize(span);  // discard the old suffix before caching a new one
                const size_t cost = literal.size() + plain.size() * sizeof(int32_t);
                if (cost <= cache.budget_ - bytes) {
                    spans.push_back({literal, plain});
                    bytes += cost;
                    ++span;
                }
            }
        }
        literal.clear();
    }
    void marker(const std::string& text) {
        flush();
        const auto id = tok.token_id(text);
        if (id >= 0) ids.push_back(id);
        else literal += text;
    }
    void tag(const std::string& tail, bool close = false) {
        literal += close ? "</" : "<";
        marker(kDsml);
        literal += tail;
    }
    void invoke(const std::string& name) { tag(" invoke name=" + json::quote(name) + ">\n"); }
};

std::string generation_prefill(const toolcall::ToolRequest& tools) {
    if (!tools.active()) return {};
    if (tools.choice.mode == toolcall::ChoiceMode::Required) return kOpen;
    if (tools.choice.mode == toolcall::ChoiceMode::Named)
        return std::string(kOpen) + "<｜DSML｜ invoke name=" + json::quote(tools.choice.name) + ">\n";
    return {};
}

bool starts_in_reasoning(const toolcall::ToolRequest& tools, bool thinking) {
    // A forced call prefix occupies the generated continuation; don't leave an open reasoning block in front of it.
    return thinking && ds41chat::generation_prefill(tools).empty();
}

std::vector<int32_t> tokenize(const bpe::Tokenizer& tok, const serve::GenerateRequest& req, bool thinking) {
    return CachedTokenizer(tok, 0).tokenize(req, thinking);
}

std::vector<int32_t> CachedTokenizer::tokenize(const serve::GenerateRequest& req, bool thinking) {
    reused_ = 0;
    if (req.raw_prompt) {
        spans_.clear();
        return tok_.encode(req.prompt, tok_.add_bos());
    }
    thinking = starts_in_reasoning(req.tools, thinking);
    Prompt p{tok_, *this, {}, {}};
    if (tok_.add_bos()) p.ids.push_back(tok_.bos());
    const auto& msgs = req.messages;
    size_t i = 0;
    const bool system = !msgs.empty() && (msgs[0].role == "system" || msgs[0].role == "developer");
    if (thinking || system || req.tools.active()) {
        p.marker("<｜System｜>");
        if (thinking) p.literal += "Reasoning Effort: 75 (range 1-100, the higher the value, the more thorough the reasoning)\n\n";
        if (system) p.literal += msgs[i++].content;
        if (req.tools.active()) {
            p.literal += "\n\n## Tools\n\nInvoke tools using this format:\n";
            p.tag(" calls>\n");
            p.invoke("$TOOL_NAME");
            p.tag(" parameter name=\"$PARAMETER_NAME\" string=\"true|false\">$PARAMETER_VALUE");
            p.tag(" parameter>\n", true);
            p.tag(" invoke>\n", true);
            p.tag(" calls>\n", true);
            p.literal += "Use string=\"true\" for literal strings and string=\"false\" for other JSON values.\n"
                         "\n### Available Tool Schemas\n\n";
            for (const auto& t : req.tools.tools) {
                json::Value schema;
                if (json::parse(t.json, schema)) {
                    const auto* fn = schema.get("function");
                    p.literal += fn ? toolcall::dump_json(*fn, true) : t.json;
                } else p.literal += t.json;
                p.literal += '\n';
            }
        }
    }
    size_t last_user = i;
    for (size_t j = i; j < msgs.size(); ++j)
        if (msgs[j].role == "user" || msgs[j].role == "system" || msgs[j].role == "developer") last_user = j;
    for (; i < msgs.size(); ++i) {
        if (req.cancelled()) return {};
        const auto& m = msgs[i];
        if (m.role == "assistant") {
            if (thinking && i > last_user) {
                p.literal += m.reasoning_content;
                p.marker(kEndThink);
            }
            p.literal += m.content;
            if (!m.tool_calls.empty()) {
                p.literal += "\n\n";
                p.tag(" calls>\n");
                for (const auto& c : m.tool_calls) {
                    p.invoke(c.name);
                    json::Value args;
                    if (json::parse(c.arguments, args) && args.is_object()) {
                        for (const auto& [key, val] : args.obj) {
                            p.tag(" parameter name=" + json::quote(key) + (val.is_string() ? " string=\"true\">" : " string=\"false\">"));
                            p.literal += val.is_string() ? val.str : toolcall::dump_json(val, false);
                            p.tag(" parameter>\n", true);
                        }
                    }
                    p.tag(" invoke>\n", true);
                }
                p.tag(" calls>", true);
            }
            p.marker("<｜end▁of▁sentence｜>");
            continue;
        }
        if (m.role == "tool") {
            p.marker("<｜User｜>");
            std::vector<const toolcall::Turn*> results{&m};
            const auto* calls = i && msgs[i - 1].role == "assistant" ? &msgs[i - 1].tool_calls : nullptr;
            while (i + 1 < msgs.size() && msgs[i + 1].role == "tool") results.push_back(&msgs[++i]);
            if (calls) {
                auto order = [&](const toolcall::Turn* t) {
                    return std::find_if(calls->begin(), calls->end(), [&](const auto& c) { return c.id == t->tool_call_id; });
                };
                std::stable_sort(results.begin(), results.end(), [&](auto* a, auto* b) { return order(a) < order(b); });
            }
            for (size_t j = 0; j < results.size(); ++j) {
                if (j) p.literal += "\n\n";
                p.literal += "<tool_result>";
                p.literal += results[j]->content;
                p.literal += "</tool_result>";
            }
        } else {
            p.marker(m.role == "system" || m.role == "developer" ? "<｜System｜>" : "<｜User｜>");
            p.literal += m.content;
        }
        if (i + 1 < msgs.size() && msgs[i + 1].role == "assistant") {
            p.marker("<｜Assistant｜>");
            if (!thinking || i < last_user) p.marker(kEndThink);
            else p.marker(kThink);
        }
    }
    p.marker("<｜Assistant｜>");
    p.marker(thinking ? kThink : kEndThink);
    if (!ds41chat::generation_prefill(req.tools).empty()) {
        p.tag(" calls>\n");
        if (req.tools.choice.mode == toolcall::ChoiceMode::Named) p.invoke(req.tools.choice.name);
    }
    p.flush();
    spans_.resize(p.span);
    return std::move(p.ids);
}

} // namespace vegajet::ds41chat

// SPDX-License-Identifier: AGPL-3.0-only
// Chat messages to token ids, after the model's own template. Text from messages is never read as a control token.
#pragma once
#include <algorithm>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/bpe_tokenizer.hpp"
#include "core/json_lite.hpp"
#include "core/tool_call_parser.hpp"

namespace vegajet::q4 {

class ChatPrompt {
public:
    // effort: xhigh, high, low or off (no thinking)
    ChatPrompt(const bpe::Tokenizer& t, std::string effort) : tok(t), effort_(std::move(effort)) {
        if (effort_ != "xhigh" && effort_ != "high" && effort_ != "low" && effort_ != "off") throw std::runtime_error("effort must be xhigh, high, low or off");
        start_ = id("<|im_start|>"), end_ = id("<|im_end|>"), think_ = id("<think>"), think_end_ = id("</think>"), call_ = id("<tool_call>"), call_end_ = id("</tool_call>");
    }
    bool thinking() const { return effort_ != "off"; }

    // A reply that must be a call starts inside it, without thinking.
    static bool forced(const toolcall::ToolRequest& r) {
        return r.active() && (r.choice.mode == toolcall::ChoiceMode::Required || r.choice.mode == toolcall::ChoiceMode::Named);
    }
    std::vector<int32_t> render(const std::vector<toolcall::Turn>& given, const toolcall::ToolRequest& tools = {}) const {
        std::vector<int32_t> out;
        std::string head = "Reasoning effort is set to " + effort_ + ".";
        if (tools.active()) {
            head += "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
                    "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n";
            for (const auto& t : tools.tools) head += t.json + "\n";
            open(out, "system", head + "</tools>\n\nIf you choose to call a function, use exactly this format:\n");
            out.push_back(call_);
            text(out, "\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n");
            out.push_back(call_end_);
        } else open(out, "system", head);
        close(out);
        for (const auto& t : ordered(given)) {
            const std::string role = t.role == "developer" ? "system" : t.role;
            if (role == "system" || role == "user") open(out, role, t.content);
            else if (role == "tool") open(out, role, t.content + "\n");
            else if (role == "assistant") {
                open(out, role, "");
                out.push_back(think_);
                text(out, trim(t.reasoning_content));
                out.push_back(think_end_);
                text(out, trim(t.content));
                for (const auto& c : t.tool_calls) call(out, c);
            } else throw std::runtime_error("unknown message role " + t.role);
            close(out);
        }
        open(out, "assistant", "");
        out.push_back(think_);
        if (!thinking() || forced(tools)) out.push_back(think_end_);
        if (forced(tools)) {
            out.push_back(call_);
            text(out, tools.choice.mode == toolcall::ChoiceMode::Named ? "\n<function=" + tools.choice.name + ">\n" : "\n");
        }
        return out;
    }
    // What a generated token adds to the reply.
    std::string piece(int32_t t) const { return t == think_ ? "<think>" : t == think_end_ ? "</think>" : t == call_ ? "<tool_call>" : t == call_end_ ? "</tool_call>" : tok.token_bytes(t); }
    bool opens_call(int32_t t) const { return t == call_; }
    bool closes_call(int32_t t) const { return t == call_end_; }

private:
    const bpe::Tokenizer& tok;
    std::string effort_;
    int32_t start_, end_, think_, think_end_, call_, call_end_;

    int32_t id(const char* s) const {
        const int32_t t = tok.token_id(s);
        if (t < 0) throw std::runtime_error(std::string("the vocabulary has no ") + s);
        return t;
    }
    void text(std::vector<int32_t>& out, const std::string& s) const {
        const auto ids = tok.encode(s, false, false);
        out.insert(out.end(), ids.begin(), ids.end());
    }
    void call(std::vector<int32_t>& out, const toolcall::ToolCall& c) const {
        json::Value v;
        if (!trim(c.arguments).empty() && (!json::parse(c.arguments, v) || !v.is_object())) throw std::runtime_error("the arguments of a tool call must be a JSON object");
        std::string s = "\n<function=" + c.name + ">\n";
        for (const auto& [k, x] : v.obj) s += "<parameter=" + k + ">\n" + (x.is_string() ? x.str : toolcall::dump_json(x, true)) + "\n</parameter>\n";
        out.push_back(call_);
        text(out, s + "</function>\n");
        out.push_back(call_end_);
    }
    // Results of one round of calls in the order of the calls, if every one of them names its call.
    static std::vector<toolcall::Turn> ordered(std::vector<toolcall::Turn> t) {
        const std::vector<toolcall::ToolCall>* calls = nullptr;
        for (size_t i = 0; i < t.size();) {
            if (t[i].role != "tool") {
                if (t[i].role == "assistant") calls = &t[i].tool_calls;
                ++i;
                continue;
            }
            size_t e = i;
            std::vector<std::pair<size_t, size_t>> at;
            bool known = calls != nullptr;
            for (; e < t.size() && t[e].role == "tool"; ++e) {
                size_t k = 0;
                while (known && k < calls->size() && (t[e].tool_call_id.empty() || (*calls)[k].id != t[e].tool_call_id)) ++k;
                known = known && k < calls->size();
                at.push_back({k, e});
            }
            if (known) {
                std::stable_sort(at.begin(), at.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
                std::vector<toolcall::Turn> r;
                for (const auto& a : at) r.push_back(t[a.second]);
                std::move(r.begin(), r.end(), t.begin() + std::ptrdiff_t(i));
            }
            i = e;
        }
        return t;
    }
    void open(std::vector<int32_t>& out, const std::string& role, const std::string& content) const {
        out.push_back(start_);
        text(out, role + "\n" + content);
    }
    void close(std::vector<int32_t>& out) const {
        out.push_back(end_);
        text(out, "\n");
    }
    static std::string trim(const std::string& s) {
        const char* ws = " \t\n\r\f\v";
        const size_t a = s.find_first_not_of(ws);
        return a == std::string::npos ? "" : s.substr(a, s.find_last_not_of(ws) - a + 1);
    }
};

}  // namespace vegajet::q4

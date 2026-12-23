// SPDX-License-Identifier: AGPL-3.0-only
// Tool calls: the model writes <function=NAME><parameter=KEY>value..., the parser of the server reads JSON. ToolText turns one into the
// other while the reply is written. Text that is no valid call goes through unchanged.
#pragma once
#include <algorithm>
#include <string>
#include <string_view>
#include <vector>

#include "core/json_lite.hpp"
#include "core/tool_call_parser.hpp"

namespace vegajet::q4 {

class ToolText {
public:
    static constexpr std::string_view kOpen = "<tool_call>", kClose = "</tool_call>";

    explicit ToolText(const toolcall::ToolRequest& r) {
        for (const auto& t : r.tools) {
            json::Value v;
            if (json::parse(t.json, v)) specs.emplace_back(t.name, std::move(v));
        }
        // The prompt ends inside a call, see ChatPrompt::render.
        if (r.active() && r.choice.mode == toolcall::ChoiceMode::Required) inside = true;
        if (r.active() && r.choice.mode == toolcall::ChoiceMode::Named) inside = true, named = r.choice.name;
    }
    // open, close: the piece is the control token itself, not text that looks like it.
    std::string push(const std::string& piece, bool open, bool close) {
        if (!inside) {
            if (open) inside = true;
            return piece;
        }
        if (!close) { body += piece; return {}; }
        std::string s;
        if (!convert(s)) s = body;
        s += kClose;
        inside = false, named.clear(), body.clear();
        return s;
    }
    // The reply ended inside a call: its text as it is.
    std::string rest() {
        inside = false;
        return std::move(body);
    }

private:
    std::vector<std::pair<std::string, json::Value>> specs;
    bool inside = false;
    std::string named, body;  // named: the prompt already holds the name

    static bool eat(std::string_view& s, std::string_view w) {
        if (s.substr(0, w.size()) != w) return false;
        s.remove_prefix(w.size());
        return true;
    }
    static void space(std::string_view& s) { while (!s.empty() && (s[0] == ' ' || s[0] == '\n' || s[0] == '\t' || s[0] == '\r')) s.remove_prefix(1); }
    static bool until(std::string_view& s, char c, std::string& out) {
        const size_t e = s.find(c);
        if (e == std::string_view::npos || !e) return false;
        out = std::string(s.substr(0, e));
        s.remove_prefix(e + 1);
        return true;
    }
    bool convert(std::string& out) const {
        std::string_view s = body;
        std::string name = named;
        space(s);
        if (named.empty() && (!eat(s, "<function=") || !until(s, '>', name))) return false;
        json::Value args;
        args.type = json::Value::Type::Object;
        for (;;) {
            space(s);
            if (eat(s, "</function>")) break;
            std::string key;
            if (!eat(s, "<parameter=") || !until(s, '>', key) || args.get(key)) return false;
            eat(s, "\n");
            // The value ends at the first closing tag that the format can go on from.
            size_t e = 0;
            std::string_view after;
            for (;; ++e) {
                e = s.find("</parameter>", e);
                if (e == std::string_view::npos) return false;
                after = s.substr(e + 12);
                space(after);
                if (after.substr(0, 11) == "<parameter=" || after.substr(0, 11) == "</function>") break;
            }
            std::string_view v = s.substr(0, e);
            if (!v.empty() && v.back() == '\n') v.remove_suffix(1);
            args.obj.emplace_back(key, value(name, key, std::string(v)));
            s = after;
        }
        space(s);
        if (!s.empty()) return false;
        json::Value n;
        n.type = json::Value::Type::String, n.str = name;
        out = named.empty() ? "{\"name\": " + toolcall::dump_json(n, false) + ", \"arguments\": " : "";
        out += toolcall::dump_json(args, false) + "}";
        // A value may hold "</tool_call>": in JSON every "<" is inside a string.
        std::string safe;
        for (const char c : out) c == '<' ? safe += "\\u003c" : safe += c;
        out = "\n" + safe + "\n";
        return true;
    }
    static void types(const json::Value* p, std::vector<std::string>& out) {
        if (!p) return;
        if (const auto* t = p->get("type")) {
            if (t->is_string()) out.push_back(t->str);
            for (const auto& x : t->arr) if (x.is_string()) out.push_back(x.str);
        }
        for (const char* k : {"anyOf", "oneOf"}) if (const auto* a = p->get(k)) for (const auto& x : a->arr) types(&x, out);
    }
    // Text stays text where the tool wants text. Otherwise the value is JSON if it reads as the wanted type.
    json::Value value(const std::string& name, const std::string& key, std::string v) const {
        std::vector<std::string> want;
        for (const auto& [n, spec] : specs) {
            if (n != name) continue;
            const json::Value* p = spec.get("function");
            for (const char* k : {"parameters", "properties"}) p = p ? p->get(k) : nullptr;
            types(p ? p->get(key) : nullptr, want);
        }
        auto wants = [&](const char* t) { return want.empty() || std::count(want.begin(), want.end(), t) > 0; };
        json::Value text, x;
        text.type = json::Value::Type::String;
        if (v == "True") v = wants("boolean") && !want.empty() ? "true" : v;
        else if (v == "False") v = wants("boolean") && !want.empty() ? "false" : v;
        text.str = v;
        if (!json::parse(v, x)) return text;
        const bool fits = (x.is_object() && wants("object")) || (x.is_array() && wants("array")) || (x.is_bool() && wants("boolean")) ||
                          (x.is_null() && wants("null")) || (x.is_number() && (wants("number") || wants("integer")));
        return fits ? x : text;
    }
};

}  // namespace vegajet::q4

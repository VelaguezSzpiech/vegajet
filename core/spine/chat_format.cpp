// SPDX-License-Identifier: AGPL-3.0-only
#include "vegajet/spine/chat_format.hpp"
#include <algorithm>
#include <stdexcept>
#include <utility>

namespace vegajet::spine {
namespace {
using View = std::string_view;
struct InvalidJson {};

void require(bool ok) {
    if (!ok) throw InvalidJson{};
}

// Validate raw UTF-8 separately from JSON escapes, including overlong encodings.
bool valid_utf8(View s) {
    for (size_t i = 0; i < s.size();) {
        unsigned char c = s[i++];
        if (c < 128) continue;
        if (c < 0xc2 || c > 0xf4) return false;
        int n = c < 0xe0 ? 1 : c < 0xf0 ? 2 : 3;
        unsigned cp = c & (0x3f >> n);
        for (int j = 0; j < n; ++j) {
            if (i == s.size() || (s[i] & 0xc0) != 0x80) return false;
            cp = (cp << 6) | (s[i++] & 63);
        }
        if ((n == 2 && cp < 0x800) || (n == 3 && cp < 0x10000) ||
            (cp >= 0xd800 && cp <= 0xdfff) || cp > 0x10ffff) return false;
    }
    return true;
}

void append_scalar(std::string& out, unsigned cp) {
    if (cp < 128) {
        out += static_cast<char>(cp);
        return;
    }
    const int n = cp < 0x800 ? 1 : cp < 0x10000 ? 2 : 3;
    const unsigned lead = n == 1 ? 0xc0 : n == 2 ? 0xe0 : 0xf0;
    out += static_cast<char>(lead | (cp >> (6 * n)));
    for (int i = n - 1; i >= 0; --i)
        out += static_cast<char>(0x80 | ((cp >> (6 * i)) & 63));
}

// A bounded JSON cursor preserves original numeric precision and argument spelling.
struct Cursor {
    View rest;
    void ws() {
        rest.remove_prefix(std::min(rest.size(), rest.find_first_not_of(" \t\r\n")));
    }
    bool take(View text) {
        if (!rest.starts_with(text)) return false;
        rest.remove_prefix(text.size());
        return true;
    }
    char pop() {
        require(!rest.empty());
        char c = rest.front();
        rest.remove_prefix(1);
        return c;
    }
    unsigned hex4() {
        unsigned n = 0;
        for (int i = 0; i < 4; ++i) {
            char c = pop();
            n *= 16;
            if (c >= '0' && c <= '9') n += c - '0';
            else if (c >= 'a' && c <= 'f') n += c - 'a' + 10;
            else if (c >= 'A' && c <= 'F') n += c - 'A' + 10;
            else throw InvalidJson{};
        }
        return n;
    }
    std::string string() {
        require(take("\""));
        std::string out;
        while (!take("\"")) {
            char c = pop();
            require(static_cast<unsigned char>(c) >= 32);
            if (c != '\\') {
                out += c;
            } else if (take("u")) {
                unsigned cp = hex4();
                if (cp >= 0xd800 && cp <= 0xdbff) {
                    require(take("\\u"));
                    unsigned low = hex4();
                    require(low >= 0xdc00 && low <= 0xdfff);
                    cp = 0x10000 + (cp - 0xd800) * 1024 + low - 0xdc00;
                } else require(cp < 0xdc00 || cp > 0xdfff);
                append_scalar(out, cp);
            } else {
                auto i = View("\"\\/bfnrt").find(pop());
                require(i != View::npos);
                out += "\"\\/\b\f\n\r\t"[i];
            }
        }
        require(valid_utf8(out));
        return out;
    }
    void digits() {
        auto n = std::min(rest.size(), rest.find_first_not_of("0123456789"));
        require(n != 0);
        rest.remove_prefix(n);
    }
    View value(unsigned depth = 0) {
        require(depth < 128);
        ws();
        View start = rest;
        bool object = take("{");
        if (object || take("[")) {
            View end = object ? "}" : "]";
            ws();
            if (!take(end)) {
                do {
                    if (object) {
                        ws();
                        string();
                        ws();
                        require(take(":"));
                    }
                    value(depth + 1);
                    ws();
                } while (take(","));
                require(take(end));
            }
        } else if (rest.starts_with('"')) {
            string();
        } else if (!take("true") && !take("false") && !take("null")) {
            take("-");
            if (!take("0")) digits();
            if (take(".")) digits();
            if (take("e") || take("E")) {
                if (!take("+")) take("-");
                digits();
            }
        }
        return start.substr(0, start.size() - rest.size());
    }
    void object_only() {
        require(value().starts_with('{'));
        ws();
        require(rest.empty());
    }
    ToolCall call() {
        ws();
        require(take("{"));
        ToolCall result;
        bool named = false, args = false;
        do {
            ws();
            auto key = string();
            ws();
            require(take(":"));
            ws();
            if (key == "name") {
                require(!named);
                named = true;
                result.name = string();
            } else if (key == "arguments") {
                require(!args);
                args = true;
                if (rest.starts_with('"')) {
                    result.arguments_json = string();
                    Cursor{result.arguments_json}.object_only();
                } else {
                    require(rest.starts_with('{'));
                    result.arguments_json = value();
                }
            } else value();
            ws();
        } while (take(","));
        require(take("}") && !result.name.empty() && args);
        return result;
    }
};

std::string quote(View s) {
    if (!valid_utf8(s)) throw std::invalid_argument("invalid UTF-8");
    constexpr char hex[] = "0123456789abcdef";
    std::string out = "\"";
    for (unsigned char c : s) {
        if (c < 32) {
            out += "\\u00";
            out += hex[c >> 4];
            out += hex[c & 15];
        } else {
            if (c == '"' || c == '\\') out += '\\';
            out += static_cast<char>(c);
        }
    }
    return out + '"';
}

std::string normalize(const std::vector<ToolCall>& calls, bool anthropic) {
    std::string out = "[";
    for (const auto& call : calls) {
        try { Cursor{call.arguments_json}.object_only(); }
        catch (InvalidJson&) { throw std::invalid_argument("expected JSON object arguments"); }
        if (out.size() > 1) out += ',';
        if (anthropic) {
            out += "{\"type\":\"tool_use\",\"id\":" + quote(call.id) + ",\"name\":" +
                   quote(call.name) + ",\"input\":" + call.arguments_json + "}";
        } else {
            out += "{\"id\":" + quote(call.id) + ",\"type\":\"function\",\"function\":{\"name\":" +
                   quote(call.name) + ",\"arguments\":" + quote(call.arguments_json) + "}}";
        }
    }
    return out + ']';
}
} // namespace

std::vector<ToolCall> parse_tool_calls(View text) {
    std::vector<ToolCall> calls;
    while (!text.empty()) {
        const auto pos = text.find_first_of("<[`");
        if (pos == View::npos) break;
        text.remove_prefix(pos);
        Cursor cur{text};
        const bool xml = cur.take("<tool_call>");
        const bool list = !xml && cur.take("[TOOL_CALLS]");
        const bool fence = !xml && !list && cur.take("```");
        if (!xml && !list && !fence) {
            text.remove_prefix(1);
            continue;
        }
        const auto before = calls.size();
        try {
            if (fence) require(cur.take("json") || cur.take("tool_call") || cur.take("tool"));
            cur.ws();
            const bool array = cur.take("[");
            require(!list || array);
            do {
                auto call = cur.call();
                call.id = "call_" + std::to_string(calls.size());
                calls.push_back(std::move(call));
                cur.ws();
            } while (array && cur.take(","));
            if (array) require(cur.take("]"));
            cur.ws();
            if (xml) require(cur.take("</tool_call>"));
            if (fence) require(cur.take("```"));
            text = cur.rest;
        } catch (InvalidJson&) {
            calls.resize(before);
            // Never interpret fragments inside an invalid block as a fresh call.
            if (list) break;
            View end = xml ? "</tool_call>" : "```";
            auto close = text.find(end, 3);
            if (close == View::npos) break;
            text.remove_prefix(close + end.size());
        }
    }
    return calls;
}
std::string normalize_openai_tool_calls_json(const std::vector<ToolCall>& calls) {
    return normalize(calls, false);
}
std::string normalize_anthropic_tool_use_json(const std::vector<ToolCall>& calls) {
    return normalize(calls, true);
}
} // namespace vegajet::spine

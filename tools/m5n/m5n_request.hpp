#pragma once
// One request line: a flat JSON object. Only keys at the top level count, never text inside a value.
#include <map>
#include <string>

namespace vegajet::m5n {

using Fields = std::map<std::string, std::string>;  // key -> value as written (strings keep their quotes)

// The end of the string that starts at s[i], one past its closing quote; npos when it is not closed or holds a raw
// control character (JSON forbids them, and a NUL would cut a file name short).
inline size_t string_end(const std::string& s, size_t i) {
    for (++i; i < s.size(); ++i) {
        if (static_cast<unsigned char>(s[i]) < 0x20) return std::string::npos;
        if (s[i] == '\\') {
            if (++i >= s.size() || static_cast<unsigned char>(s[i]) < 0x20) return std::string::npos;
        } else if (s[i] == '"') return i + 1;
    }
    return std::string::npos;
}

inline bool parse_request(const std::string& s, Fields& out) {
    size_t i = 0;
    const auto skip = [&] { while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\r' || s[i] == '\n')) ++i; };
    const auto eat = [&](char c) { skip(); return i < s.size() && s[i] == c && ++i; };
    if (!eat('{')) return false;
    if (eat('}')) return skip(), i == s.size();
    do {
        skip();
        if (i >= s.size() || s[i] != '"') return false;
        size_t e = string_end(s, i);
        if (e == std::string::npos) return false;
        const std::string key = s.substr(i + 1, e - i - 2);
        if (key.find('\\') != std::string::npos) return false;  // names are compared as written
        i = e;
        if (!eat(':')) return false;
        skip();
        const size_t b = i;
        if (i < s.size() && s[i] == '"') {
            if ((i = string_end(s, i)) == std::string::npos) return false;
        } else {
            for (int depth = 0; i < s.size(); ++i) {
                if (s[i] == '"') {
                    if ((e = string_end(s, i)) == std::string::npos) return false;
                    i = e - 1;
                } else if (s[i] == '[' || s[i] == '{') ++depth;
                else if (depth && (s[i] == ']' || s[i] == '}')) --depth;
                else if (!depth && (s[i] == ',' || s[i] == '}')) break;
            }
        }
        size_t n = i;
        while (n > b && (s[n - 1] == ' ' || s[n - 1] == '\t')) --n;
        if (n == b || !out.emplace(key, s.substr(b, n - b)).second) return false;  // empty value or repeated key
    } while (eat(','));
    return eat('}') && (skip(), i == s.size());
}

// The value without quotes; "" when absent.
inline std::string text(const Fields& f, const std::string& key) {
    const auto it = f.find(key);
    if (it == f.end()) return "";
    const std::string& v = it->second;
    return v.size() >= 2 && v.front() == '"' ? v.substr(1, v.size() - 2) : v;
}

// A value that names a file: absent, or a plain string. Escapes are not decoded here, so they are refused, never guessed.
inline bool path(const Fields& f, const std::string& key, std::string& out) {
    const auto it = f.find(key);
    out.clear();
    if (it == f.end()) return true;
    const std::string& v = it->second;
    if (v.size() < 2 || v.front() != '"' || v.find('\\') != std::string::npos) return false;
    out = v.substr(1, v.size() - 2);
    return true;
}

}  // namespace vegajet::m5n

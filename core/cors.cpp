// SPDX-License-Identifier: AGPL-3.0-only
#include "core/cors.hpp"

namespace vegajet::cors {
namespace {

constexpr size_t kMaxOrigin = 128;

std::string_view trim(std::string_view s) {
    const auto first = s.find_first_not_of(" \t\r\n");
    if (first == std::string_view::npos) return {};
    return s.substr(first, s.find_last_not_of(" \t\r\n") - first + 1);
}

// One origin: scheme, host, optional port. No path/query/fragment, no wildcard, no control characters.
bool valid_origin(std::string_view o, std::string* error) {
    auto reject = [&](const char* why) {
        if (error) *error = "invalid CORS origin \"" + std::string(o) + "\": " + why;
        return false;
    };
    if (o.empty()) return reject("empty");
    if (o.size() > kMaxOrigin) return reject("longer than 128 characters");
    if (o == "*") return reject("a wildcard is not allowed; list the exact origins");
    std::string_view rest;
    if (o.rfind("https://", 0) == 0)
        rest = o.substr(8);
    else if (o.rfind("http://", 0) == 0)
        rest = o.substr(7);
    else
        return reject("must start with https:// or http://");
    for (const char c : rest) {
        if (c == '/' || c == '?' || c == '#') return reject("must be an origin only (no path, query or fragment)");
        if (c == '*') return reject("a wildcard in the host is not allowed");
        const auto u = static_cast<unsigned char>(c);
        if (u <= 0x20 || u == 0x7f) return reject("contains whitespace or a control character");
    }
    if (rest.empty()) return reject("missing host");
    // A port may follow the host, and an IPv6 literal in brackets may contain ':' itself.
    std::string_view host = rest, port;
    if (rest.front() == '[') {
        const size_t close = rest.find(']');
        if (close == std::string_view::npos) return reject("unterminated IPv6 literal");
        host = rest.substr(0, close + 1);
        const std::string_view tail = rest.substr(close + 1);
        if (!tail.empty()) {
            if (tail.front() != ':') return reject("unexpected characters after the IPv6 literal");
            port = tail.substr(1);
        }
    } else if (const size_t colon = rest.rfind(':'); colon != std::string_view::npos) {
        host = rest.substr(0, colon);
        port = rest.substr(colon + 1);
    }
    if (host.empty() || (host.size() == 2 && host.front() == '[')) return reject("missing host");
    if (!port.empty() || rest.back() == ':') {
        if (port.empty()) return reject("missing port after ':'");
        if (port.size() > 5 || port.find_first_not_of("0123456789") != std::string_view::npos)
            return reject("the port must be 1..65535");
        const unsigned long v = std::stoul(std::string(port));
        if (v == 0 || v > 65535) return reject("the port must be 1..65535");
    }
    return true;
}

bool parse_layer(std::string_view text, std::vector<std::string>& out, std::string* error) {
    std::string_view rest = text;
    while (true) {
        const size_t comma = rest.find(',');
        std::string_view entry = trim(comma == std::string_view::npos ? rest : rest.substr(0, comma));
        if (!entry.empty()) {
            if (entry.size() > 1 && entry.back() == '/') entry.remove_suffix(1);
            std::string origin(entry);
            if (!valid_origin(origin, error)) return false;
            bool seen = false;
            for (const auto& o : out)
                seen = seen || o == origin;
            if (!seen) out.push_back(std::move(origin));
        }
        if (comma == std::string_view::npos) break;
        rest = rest.substr(comma + 1);
    }
    return true;
}

} // namespace

bool parse_list(std::string_view text, std::vector<std::string>& out, std::string* error) {
    return parse_layer(text, out, error);
}

bool resolve(const Layers& layers, std::vector<std::string>& out, std::string* source, std::string* error) {
    out.clear();
    if (source) source->clear();
    const std::pair<const std::string*, const char*> order[] = {
        {&layers.flag, "flag"}, {&layers.env, "env"}, {&layers.file, "file"}};
    for (const auto& layer : order) {
        if (layer.first->empty()) continue;
        std::vector<std::string> parsed;
        if (!parse_layer(*layer.first, parsed, error)) return false;
        if (parsed.empty()) continue;
        if (source) *source = layer.second;
        out = std::move(parsed);
        return true;
    }
    return true;
}

bool allowed(const std::vector<std::string>& allowed_list, std::string_view origin) {
    if (origin.empty()) return false;
    for (const auto& o : allowed_list)
        if (o == origin) return true;
    return false;
}

} // namespace vegajet::cors

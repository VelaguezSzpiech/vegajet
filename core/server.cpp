// SPDX-License-Identifier: AGPL-3.0-only
#include "core/server.hpp"
#include "core/quiesce.hpp"
#include "core/api_auth.hpp"
#include "core/cors.hpp"
#include "core/ds41_chat.hpp"
#include "core/vj_error.hpp"
#include "ui_assets.hpp"  // generated at build time from ui/ by cmake/lanes/ui_embed.cmake

#include "core/anthropic_shim.hpp"

#include "core/json_lite.hpp"
#include "core/log.hpp"

#include <arpa/inet.h>
#include <fcntl.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/epoll.h>
#include <sys/eventfd.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <deque>
#include <dirent.h>
#include <fstream>
#include <mutex>
#include <thread>
#include <unordered_map>

namespace vegajet::serve {

const char* finish_reason_name(FinishReason f) {
    switch (f) {
        case FinishReason::Stop: return "stop";
        case FinishReason::Length: return "length";
        case FinishReason::Cancelled: return "cancelled";
        case FinishReason::Error: return "error";
        case FinishReason::ToolCalls: return "tool_calls";
        case FinishReason::LoopDetected: return "loop_detected";
    }
    return "stop";
}

// =================================================================================================
// StopMatcher
// =================================================================================================
namespace {

// Length of `s` without a trailing incomplete UTF-8 sequence.
size_t utf8_complete_len(std::string_view s) {
    const size_t n = s.size();
    for (size_t back = 1; back <= 4 && back <= n; ++back) {
        const auto c = static_cast<unsigned char>(s[n - back]);
        if ((c & 0xC0u) == 0x80u) continue;  // continuation byte: keep looking for the lead byte
        const size_t need = c < 0x80u ? 1 : (c & 0xE0u) == 0xC0u ? 2 : (c & 0xF0u) == 0xE0u ? 3 : (c & 0xF8u) == 0xF0u ? 4 : 1;
        return back < need ? n - back : n;
    }
    return n;  // only continuation bytes: invalid input, pass through
}

} // namespace

StopMatcher::StopMatcher(std::vector<std::string> stops) {
    for (auto& s : stops)
        if (!s.empty()) stops_.push_back(std::move(s));
}

std::string StopMatcher::push(std::string_view piece) {
    if (stopped_) return {};
    pending_.append(piece.data(), piece.size());
    size_t cut = std::string::npos;
    for (const auto& s : stops_) {
        const size_t p = pending_.find(s);
        if (p < cut) {
            cut = p;
            matched_ = s;
        }
    }
    if (cut != std::string::npos) {
        stopped_ = true;
        std::string out = pending_.substr(0, cut);
        pending_.clear();
        return out;
    }
    size_t hold = 0;  // longest suffix of pending_ that is a proper prefix of some stop string
    for (const auto& s : stops_) {
        for (size_t len = std::min(s.size() - 1, pending_.size()); len > hold; --len) {
            if (pending_.compare(pending_.size() - len, len, s, 0, len) == 0) { hold = len; break; }
        }
    }
    const size_t emit = utf8_complete_len(std::string_view(pending_).substr(0, pending_.size() - hold));
    std::string out = pending_.substr(0, emit);
    pending_.erase(0, emit);
    return out;
}

std::string StopMatcher::flush() {
    if (stopped_) return {};
    std::string out;
    out.swap(pending_);
    const size_t ok = utf8_complete_len(out);
    if (ok < out.size()) out.replace(ok, std::string::npos, "\xEF\xBF\xBD");
    return out;
}

// =================================================================================================
// HTTP helpers
// =================================================================================================
namespace {

using Clock = std::chrono::steady_clock;

int64_t now_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now().time_since_epoch()).count();
}

std::string lower(std::string s) {
    for (auto& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

std::string trim(const std::string& s) {
    const size_t b = s.find_first_not_of(" \t");
    if (b == std::string::npos) return {};
    return s.substr(b, s.find_last_not_of(" \t") - b + 1);
}

struct HttpRequest {
    std::string method, target, version;
    std::vector<std::pair<std::string, std::string>> headers;  // names lower-cased
    std::string_view body;  // borrows Conn::in only for synchronous routing
    bool keep_alive = true;
};

enum class Parse { Incomplete, Done, Error };

struct ParseOut {
    Parse status = Parse::Incomplete;
    size_t consumed = 0;  // total bytes required once headers are complete
    int err_status = 400;
    const char* err_msg = "bad request";
    bool expect_continue = false;  // headers complete, body pending, client sent Expect: 100-continue
};

ParseOut parse_http(const std::string& buf, size_t max_hdr, size_t max_body, HttpRequest& req) {
    ParseOut r;
    const size_t hdr_end = buf.find("\r\n\r\n");
    if (hdr_end == std::string::npos) {
        if (buf.size() > max_hdr) { r.status = Parse::Error; r.err_status = 431; r.err_msg = "request header too large"; }
        return r;
    }
    if (hdr_end > max_hdr) { r.status = Parse::Error; r.err_status = 431; r.err_msg = "request header too large"; return r; }
    req = HttpRequest{};
    size_t line_end = buf.find("\r\n");
    const std::string line = buf.substr(0, line_end);
    const size_t s1 = line.find(' '), s2 = line.rfind(' ');
    if (s1 == std::string::npos || s2 == s1) { r.status = Parse::Error; r.err_msg = "malformed request line"; return r; }
    req.method = line.substr(0, s1);
    req.target = line.substr(s1 + 1, s2 - s1 - 1);
    req.version = line.substr(s2 + 1);
    if (req.version.rfind("HTTP/1.", 0) != 0 || req.target.empty()) {
        r.status = Parse::Error; r.err_status = 505; r.err_msg = "only HTTP/1.x is supported"; return r;
    }
    size_t content_length = 0;
    std::string connection, expect;
    for (size_t pos = line_end + 2; pos < hdr_end;) {
        const size_t e = buf.find("\r\n", pos);
        const std::string h = buf.substr(pos, e - pos);
        pos = e + 2;
        const size_t colon = h.find(':');
        if (colon == std::string::npos || colon == 0) { r.status = Parse::Error; r.err_msg = "malformed header"; return r; }
        std::string name = lower(h.substr(0, colon));
        std::string value = trim(h.substr(colon + 1));
        if (name == "content-length") {
            if (value.empty() || value.size() > 12 || value.find_first_not_of("0123456789") != std::string::npos) {
                r.status = Parse::Error; r.err_msg = "invalid Content-Length"; return r;
            }
            content_length = std::stoull(value);
            if (content_length > max_body) { r.status = Parse::Error; r.err_status = 413; r.err_msg = "request body too large"; return r; }
        } else if (name == "transfer-encoding") {
            r.status = Parse::Error; r.err_status = 501; r.err_msg = "chunked request bodies are not supported"; return r;
        } else if (name == "connection") {
            connection = lower(value);
        } else if (name == "expect") {
            expect = lower(value);
        }
        req.headers.emplace_back(std::move(name), std::move(value));
    }
    req.keep_alive = req.version == "HTTP/1.1" ? connection.find("close") == std::string::npos
                                               : connection.find("keep-alive") != std::string::npos;
    const size_t body_at = hdr_end + 4;
    r.consumed = body_at + content_length;
    if (buf.size() - body_at < content_length) {
        r.expect_continue = expect == "100-continue";
        return r;
    }
    req.body = std::string_view(buf).substr(body_at, content_length);
    r.status = Parse::Done;
    return r;
}

const char* reason_phrase(int status) {
    switch (status) {
        case 200: return "OK";
        case 202: return "Accepted";
        case 204: return "No Content";
        case 400: return "Bad Request";
        case 401: return "Unauthorized";
        case 404: return "Not Found";
        case 405: return "Method Not Allowed";
        case 413: return "Payload Too Large";
        case 422: return "Unprocessable Entity";
        case 431: return "Request Header Fields Too Large";
        case 500: return "Internal Server Error";
        case 501: return "Not Implemented";
        case 503: return "Service Unavailable";
        case 505: return "HTTP Version Not Supported";
    }
    return "Error";
}

std::string http_response(int status, std::string_view ctype, std::string_view body, bool keep_alive,
                          const std::string& extra = {}, std::string_view allow_origin = {}) {
    std::string h = "HTTP/1.1 " + std::to_string(status) + " " + reason_phrase(status) + "\r\n";
    if (!ctype.empty()) h += "Content-Type: " + std::string(ctype) + "\r\n";
    h += "Content-Length: " + std::to_string(body.size()) + "\r\n";
    h += keep_alive ? "Connection: keep-alive\r\n" : "Connection: close\r\n";
    // Only an allow-listed origin gets the header (VJ-215: no wildcard). `Vary` keeps caches honest when the
    // same response is fetched by the embedded same-origin page and by an allowed external one.
    if (!allow_origin.empty()) {
        h += "Access-Control-Allow-Origin: " + std::string(allow_origin) + "\r\n";
        h += "Vary: Origin\r\n";
    }
    h += extra;
    h += "\r\n";
    h.append(body.data(), body.size());
    return h;
}

std::string error_json(std::string_view msg, std::string_view type, std::string_view code = {}) {
    return "{\"error\":{\"message\":" + json::quote(msg) + ",\"type\":" + json::quote(type) +
           ",\"param\":null,\"code\":" + (code.empty() ? std::string("null") : json::quote(code)) + "}}";
}

std::string error_response(int status, std::string_view msg, bool keep_alive, const std::string& extra = {},
                           std::string_view allow_origin = {}) {
    const char* type = status == 503 ? "server_busy" : status >= 500 ? "server_error" : "invalid_request_error";
    return http_response(status, "application/json", error_json(msg, type), keep_alive, extra, allow_origin);
}

// VJ-215: bounded non-negative integer from a query string; `fallback` when absent or malformed.
size_t query_uint(std::string_view query, std::string_view name, size_t fallback, size_t lo, size_t hi) {
    const std::string raw = query_param(query, name);
    if (raw.empty() || raw.size() > 19 || raw.find_first_not_of("0123456789") != std::string::npos) return fallback;
    const unsigned long long v = std::strtoull(raw.c_str(), nullptr, 10);
    if (v < lo) return lo;
    if (v > hi) return hi;
    return static_cast<size_t>(v);
}

// ---- VJ-215: POST /vj/v1/plan body (docs/api/openapi.yaml, PlanRequest). Bounded and explicit: only
// "cards", "context" and "tp" are accepted, so a misspelt or not-yet-implemented field ("goal", "kv_bits") is a
// 400 instead of a silently ignored slider.
constexpr size_t kPlanBodyLimit = 4096;
constexpr uint32_t kPlanContextMin = 512;
constexpr uint32_t kPlanContextMax = 1048576;

// Card count of a "mi50-32:3,mi50-16" spec; 0 when the spec is not understood (the planner reports the detail).
uint32_t plan_spec_cards(std::string_view spec) {
    uint32_t total = 0;
    size_t pos = 0;
    while (pos <= spec.size()) {
        size_t end = spec.find(',', pos);
        if (end == std::string_view::npos) end = spec.size();
        const std::string_view part = spec.substr(pos, end - pos);
        const size_t colon = part.find(':');
        uint32_t count = 1;
        if (colon != std::string_view::npos) {
            const std::string_view digits = part.substr(colon + 1);
            if (digits.empty() || digits.size() > 3 || digits.find_first_not_of("0123456789") != std::string_view::npos)
                return 0;
            count = 0;
            for (const char c : digits)
                count = count * 10 + static_cast<uint32_t>(c - '0');
        }
        total += count;
        if (end == spec.size()) break;
        pos = end + 1;
    }
    return total;
}

// 0 on success, else the HTTP status (400/413) and a message for the standard error body.
int parse_plan_request(std::string_view body, PlanRequest& out, std::string& error) {
    if (body.size() > kPlanBodyLimit) {
        error = "plan request body is larger than " + std::to_string(kPlanBodyLimit) + " bytes";
        return 413;
    }
    if (body.empty() || body.find_first_not_of(" \t\r\n") == std::string_view::npos) {
        error = "plan request body is empty: send {\"cards\":\"mi50-32:3\",\"context\":8192}";
        return 400;
    }
    json::Value root;
    if (!json::parse(body, root)) {
        error = "plan request body is not valid JSON";
        return 400;
    }
    if (!root.is_object()) {
        error = "plan request body must be a JSON object";
        return 400;
    }
    PlanRequest req;
    for (const auto& field : root.obj) {
        const json::Value& v = field.second;
        if (field.first == "cards") {
            if (!v.is_string() || v.str.empty() || v.str.size() > 96) {
                error = "\"cards\" must be a card spec string such as \"mi50-32:3\"";
                return 400;
            }
            req.cards = v.str;
        } else if (field.first == "context") {
            if (!v.is_number() || v.num < 0 || v.num > static_cast<double>(kPlanContextMax) ||
                v.num != static_cast<double>(static_cast<uint64_t>(v.num))) {
                error = "\"context\" must be an integer between " + std::to_string(kPlanContextMin) + " and " +
                        std::to_string(kPlanContextMax);
                return 400;
            }
            req.context = static_cast<uint32_t>(v.num);
            if (req.context < kPlanContextMin) {
                error = "\"context\" must be an integer between " + std::to_string(kPlanContextMin) + " and " +
                        std::to_string(kPlanContextMax);
                return 400;
            }
        } else if (field.first == "tp") {
            if (!v.is_number() || v.num < 1 || v.num > 8 ||
                v.num != static_cast<double>(static_cast<uint32_t>(v.num))) {
                error = "\"tp\" must be an integer between 1 and 8";
                return 400;
            }
            req.tp = static_cast<uint32_t>(v.num);
        } else {
            error = "unknown field \"" + field.first +
                    "\": this build accepts only \"cards\", \"context\" and \"tp\" (the reference solver derives "
                    "tp from the card spec and plans FP16 KV only)";
            return 400;
        }
    }
    if (req.tp != 0 && !req.cards.empty()) {
        const uint32_t cards = plan_spec_cards(req.cards);
        if (cards != 0 && cards != req.tp) {
            error = "\"tp\" (" + std::to_string(req.tp) + ") must equal the card count of \"cards\" (" +
                    std::to_string(cards) + "); tensor parallelism is derived from the card spec";
            return 400;
        }
    }
    out = std::move(req);
    return 0;
}

// UTC "2026-01-31T12:00:00Z" for a Unix timestamp (the UI parses it with Date()).
std::string iso8601_utc(int64_t seconds) {
    const std::time_t t = static_cast<std::time_t>(seconds);
    std::tm tm{};
    char buf[32] = {0};
    if (gmtime_r(&t, &tm) == nullptr || std::strftime(buf, sizeof(buf), "%Y-%m-%dT%H:%M:%SZ", &tm) == 0)
        return "1970-01-01T00:00:00Z";
    return buf;
}


std::string fmt_num(double v) {
    char b[64];
    std::snprintf(b, sizeof(b), "%.3f", v);
    return b;
}

// Discover the rig's MI50 BDFs once, without embedding machine-specific PCI addresses.
// Keep three nullable slots in mock mode and when the sysfs mount is missing.
std::vector<std::string> mi50_devices(const std::string& root) {
    std::vector<std::string> ids;
    const std::string pci = root + "/bus/pci/devices/";
    if (!root.empty()) {
        if (DIR* dir = opendir(pci.c_str())) {
            while (auto* entry = readdir(dir)) {
                const std::string id = entry->d_name;
                if (id.size() != 12 || id[4] != ':' || id[7] != ':' || id[10] != '.') continue;
                const std::string path = pci + id;
                unsigned vendor, device;
                if (std::ifstream(path + "/vendor") >> std::hex >> vendor && vendor == 0x1002 &&
                    std::ifstream(path + "/device") >> std::hex >> device && device == 0x66a1)
                    ids.push_back(id);
            }
            closedir(dir);
        }
    }
    std::sort(ids.begin(), ids.end());
    ids.resize(3);
    return ids;
}

// amdgpu reports temp3 in millidegrees, power in microwatts and freq1/2 in Hz (older drivers: DPM).
std::string status_cards(const std::string& root, const std::vector<std::string>& ids) {
    std::string out = "[";
    for (const auto& bdf : ids) {
        const std::string dev = root + "/bus/pci/devices/" + bdf + "/";
        std::string hw;
        if (!bdf.empty()) {
            if (DIR* dir = opendir((dev + "hwmon").c_str())) {
                while (auto* entry = readdir(dir)) {
                    if (std::strncmp(entry->d_name, "hwmon", 5) != 0) continue;
                    hw = dev + "hwmon/" + entry->d_name + "/";
                    break;
                }
                closedir(dir);
            }
        }
        const auto sensor = [&](const char* name, double scale) -> std::string {
            long long raw;
            if (hw.empty() || !(std::ifstream(hw + name) >> raw)) return "null";
            return fmt_num(static_cast<double>(raw) / scale);
        };
        const auto clock_mhz = [&](const char* name, const char* dpm) {
            auto value = sensor(name, 1e6);
            if (bdf.empty() || value != "null") return value;
            std::ifstream file(dev + dpm);
            std::string line;
            while (std::getline(file, line)) {
                unsigned mhz;
                if (line.find('*') != std::string::npos && std::sscanf(line.c_str(), "%*u: %u", &mhz) == 1)
                    return std::to_string(mhz);
            }
            return value;
        };
        if (out.size() > 1) out += ',';
        out += "{\"bdf\":" + (bdf.empty() ? std::string("null") : json::quote(bdf)) + ",\"temp_mem_c\":" + sensor("temp3_input", 1e3) +
               ",\"power_w\":" + sensor("power1_average", 1e6) +
               ",\"sclk_mhz\":" + clock_mhz("freq1_input", "pp_dpm_sclk") +
               ",\"mclk_mhz\":" + clock_mhz("freq2_input", "pp_dpm_mclk") + "}";
    }
    return out + "]";
}

std::string fmt_logprob(float v) {
    const double d = std::isfinite(v) ? static_cast<double>(v) : 0.0;
    char b[64];
    std::snprintf(b, sizeof(b), "%.6f", d);
    return b;
}

std::string bytes_json(std::string_view s) {
    std::string out = "[";
    for (size_t i = 0; i < s.size(); ++i) {
        if (i) out += ',';
        out += std::to_string(static_cast<unsigned>(static_cast<unsigned char>(s[i])));
    }
    out += ']';
    return out;
}

TokenLogprobInfo synth_logprob(std::string_view piece, int32_t top_k, uint32_t step) {
    TokenLogprobInfo info;
    info.token.assign(piece.data(), piece.size());
    const double p0 = 0.85 - 0.01 * static_cast<double>(step % 5);
    info.logprob = static_cast<float>(std::log(p0));
    const int32_t k = std::clamp(top_k, 0, 20);
    if (k > 0) {
        info.top_logprobs.reserve(static_cast<size_t>(k));
        info.top_logprobs.push_back(TopLogprob{info.token, info.logprob});
        double rem = 1.0 - p0;
        for (int32_t alt = 1; alt < k; ++alt) {
            const double pa = rem * 0.5;
            rem -= pa;
            info.top_logprobs.push_back(
                TopLogprob{"alt_" + std::to_string(alt), static_cast<float>(std::log(pa))});
        }
    }
    return info;
}

// Logprob labels are individual token pieces, not the reassembled StopMatcher output. Replace
// partial code points at their boundaries for display; the bytes field remains lossless.
std::string quote_token(std::string_view token) {
    size_t start = 0;
    while (start < token.size() && (static_cast<unsigned char>(token[start]) & 0xC0u) == 0x80u) ++start;
    token.remove_prefix(start);
    const size_t end = utf8_complete_len(token);
    if (!start && end == token.size()) return json::quote(token);
    std::string label = start ? "\xEF\xBF\xBD" : "";
    label += token.substr(0, end);
    if (end != token.size()) label += "\xEF\xBF\xBD";
    return json::quote(label);
}

std::string chat_logprob_entry_json(const TokenLogprobInfo& info) {
    std::string out = "{\"token\":" + quote_token(info.token) + ",\"logprob\":" + fmt_logprob(info.logprob) +
                      ",\"bytes\":" + bytes_json(info.token) + ",\"top_logprobs\":[";
    for (size_t i = 0; i < info.top_logprobs.size(); ++i) {
        if (i) out += ',';
        const auto& t = info.top_logprobs[i];
        out += "{\"token\":" + quote_token(t.token) + ",\"logprob\":" + fmt_logprob(t.logprob) +
               ",\"bytes\":" + bytes_json(t.token) + "}";
    }
    out += "]}";
    return out;
}

std::string chat_logprobs_json(const std::vector<TokenLogprobInfo>& items) {
    std::string out = "{\"content\":[";
    for (size_t i = 0; i < items.size(); ++i) {
        if (i) out += ',';
        out += chat_logprob_entry_json(items[i]);
    }
    out += "]}";
    return out;
}

std::string completion_logprobs_json(const std::vector<TokenLogprobInfo>& items, size_t start_offset) {
    std::string tokens = "[", lps = "[", tops = "[", offsets = "[";
    size_t off = start_offset;
    for (size_t i = 0; i < items.size(); ++i) {
        if (i) { tokens += ','; lps += ','; tops += ','; offsets += ','; }
        const auto& item = items[i];
        tokens += quote_token(item.token);
        lps += fmt_logprob(item.logprob);
        offsets += std::to_string(off);
        off += item.token.size();
        tops += '{';
        for (size_t j = 0; j < item.top_logprobs.size(); ++j) {
            if (j) tops += ',';
            tops += quote_token(item.top_logprobs[j].token) + ":" + fmt_logprob(item.top_logprobs[j].logprob);
        }
        tops += '}';
    }
    tokens += ']'; lps += ']'; tops += ']'; offsets += ']';
    return "{\"tokens\":" + tokens + ",\"token_logprobs\":" + lps + ",\"top_logprobs\":" + tops +
           ",\"text_offset\":" + offsets + "}";
}

bool get_number(const json::Value& root, const char* key, double& out, std::string& err) {
    const auto* v = root.get(key);
    if (!v || v->is_null()) return true;
    if (!v->is_number()) { err = std::string("'") + key + "' must be a number"; return false; }
    out = v->num;
    return true;
}

bool parse_sampling_and_stream(const json::Value& root, const ServerOptions& opt, GenerateRequest& g,
                               bool& include_usage, std::string& err) {
    if (const auto* n = root.get("n"); n && !n->is_null() && !(n->is_number() && n->num == 1.0)) {
        err = "only n = 1 is supported";
        return false;
    }
    double max_tokens = opt.default_max_tokens;
    if (!get_number(root, "max_tokens", max_tokens, err) || !get_number(root, "max_completion_tokens", max_tokens, err))
        return false;
    if (max_tokens < 1 || max_tokens > 1e9) { err = "'max_tokens' must be >= 1"; return false; }
    g.max_tokens = static_cast<int32_t>(max_tokens);
    if (opt.max_tokens_cap > 0) g.max_tokens = std::min(g.max_tokens, opt.max_tokens_cap);

    double presence = opt.presence_penalty, window = opt.presence_window;
    if (!get_number(root, "presence_penalty", presence, err) || !get_number(root, "presence_window", window, err))
        return false;
    if (!std::isfinite(presence) || presence < -2 || presence > 2) {
        err = "'presence_penalty' must be in [-2, 2]"; return false;
    }
    if (presence != 0 && !opt.allow_presence) {
        err = "'presence_penalty' requires a DS4.1 pack served with --host-logits"; return false;
    }
    if (!std::isfinite(window) || window != std::floor(window) || window < 1 || window > sampling::kMaxPresenceWindow) {
        err = "'presence_window' must be an integer in [1, 1048576]"; return false;
    }
    g.sampling.presence_penalty = static_cast<float>(presence);
    g.sampling.presence_window = static_cast<uint32_t>(window);
    // Fast-head DS4.1 serves greedy argmax unless --host-logits enables sampling; default omitted temperature to 0
    // so Smart Exit V2, Root Rescue, and Round Policy V2 are not silently disabled for non-Pi clients.
    double temperature = (opt.ds41_chat && !opt.host_logits) ? 0.0 : 1.0;
    double top_p = 1.0, top_k = 0, min_p = 0.0, rep = 1.0, seed = 0;
    if (!get_number(root, "temperature", temperature, err) || !get_number(root, "top_p", top_p, err) ||
        !get_number(root, "top_k", top_k, err) || !get_number(root, "min_p", min_p, err) ||
        !get_number(root, "repeat_penalty", rep, err) || !get_number(root, "seed", seed, err))
        return false;
    if (temperature < 0 || temperature > 100) { err = "'temperature' must be in [0, 100]"; return false; }
    if (!(top_p > 0 && top_p <= 1)) { err = "'top_p' must be in (0, 1]"; return false; }
    if (min_p < 0 || min_p > 1) { err = "'min_p' must be in [0, 1]"; return false; }
    if (rep <= 0) { err = "'repeat_penalty' must be > 0"; return false; }
    g.sampling.temperature = static_cast<float>(temperature);
    g.sampling.top_p = static_cast<float>(top_p);
    g.sampling.top_k = static_cast<int32_t>(std::max(0.0, top_k));
    g.sampling.min_p = static_cast<float>(min_p);
    g.sampling.repeat_penalty = static_cast<float>(rep);
    g.sampling.seed = static_cast<uint64_t>(std::max(0.0, seed));

    if (const auto* st = root.get("stop"); st && !st->is_null()) {
        if (st->is_string()) g.stop.push_back(st->str);
        else if (st->is_array()) {
            for (const auto& s : st->arr) {
                if (!s.is_string()) { err = "'stop' entries must be strings"; return false; }
                g.stop.push_back(s.str);
            }
        } else { err = "'stop' must be a string or an array of strings"; return false; }
        if (g.stop.size() > 16) { err = "at most 16 stop sequences"; return false; }
    }
    if (const auto* s = root.get("stream"); s && !s->is_null()) {
        if (!s->is_bool()) { err = "'stream' must be a boolean"; return false; }
        g.stream = s->b;
    }
    // Per-request opt-out from speculative drafting; accepted in the vendor extension block so a plain
    // OpenAI client never sends it by accident.
    if (const auto* s = root.get("spec_off"); s && !s->is_null()) {
        if (!s->is_bool()) { err = "'spec_off' must be a boolean"; return false; }
        g.spec_off = s->b;
    }
    include_usage = false;
    if (const auto* so = root.get("stream_options"); so && so->is_object())
        if (const auto* iu = so->get("include_usage"); iu && iu->is_bool()) include_usage = iu->b;
    return true;
}

bool parse_int_0_20(const json::Value& v, int32_t& out) {
    if (!v.is_number() || !std::isfinite(v.num) || v.num < 0.0 || v.num > 20.0 || std::floor(v.num) != v.num)
        return false;
    out = static_cast<int32_t>(v.num);
    return true;
}

// OpenAI chat request -> GenerateRequest. Unknown fields are ignored.
bool parse_chat(const json::Value& root, const ServerOptions& opt, GenerateRequest& g, bool& include_usage,
                std::string& err) {
    if (!root.is_object()) { err = "request body must be a JSON object"; return false; }
    if (const auto* m = root.get("model"); m && m->is_string()) g.model = m->str;
    if (g.model.empty()) g.model = opt.model_id;
    const auto* msgs = root.get("messages");
    if (!msgs || !msgs->is_array() || msgs->arr.empty()) { err = "'messages' must be a non-empty array"; return false; }
    for (const auto& m : msgs->arr) {
        const auto* role = m.get("role");
        if (!role || !role->is_string()) { err = "every message needs a string 'role'"; return false; }
        ChatTurn t;
        t.role = role->str;
        const auto* c = m.get("content");
        if (c && c->is_string()) {
            t.content = c->str;
        } else if (c && c->is_array()) {
            for (const auto& part : c->arr) {
                const auto* type = part.get("type");
                const auto* text = part.get("text");
                if (type && type->is_string() && type->str == "text" && text && text->is_string()) t.content += text->str;
                else { err = "only text content parts are supported"; return false; }
            }
        } else if (c && !c->is_null()) {
            err = "message 'content' must be a string, an array of text parts, or null";
            return false;
        }
        if (!toolcall::parse_message_tools(m, t, err)) return false;
        g.messages.push_back(std::move(t));
    }
    if (!toolcall::parse_tool_request(root, g.tools, err)) return false;
    if (const auto* rf = root.get("reasoning_format"); rf && !rf->is_null()) {
        if (!rf->is_string()) { err = "'reasoning_format' must be a string"; return false; }
        g.parse_reasoning = rf->str != "none";
    }
    if (!parse_sampling_and_stream(root, opt, g, include_usage, err)) return false;
    if (const auto* lp = root.get("logprobs"); lp && !lp->is_null()) {
        if (!lp->is_bool()) { err = "'logprobs' must be a boolean"; return false; }
        g.logprobs = lp->b;
    }
    if (const auto* tlp = root.get("top_logprobs"); tlp && !tlp->is_null()) {
        int32_t k = 0;
        if (!parse_int_0_20(*tlp, k)) { err = "'top_logprobs' must be an integer between 0 and 20"; return false; }
        if (k > 0 && !g.logprobs) { err = "'top_logprobs' requires 'logprobs' to be true"; return false; }
        g.top_logprobs = k;
    }
    return true;
}

// OpenAI legacy text completion request -> GenerateRequest.
bool parse_completion(const json::Value& root, const ServerOptions& opt, GenerateRequest& g, bool& include_usage,
                      std::string& err) {
    if (!root.is_object()) { err = "request body must be a JSON object"; return false; }
    if (const auto* m = root.get("model"); m && m->is_string()) g.model = m->str;
    if (g.model.empty()) g.model = opt.model_id;
    const auto* pr = root.get("prompt");
    if (!pr) { err = "'prompt' is required"; return false; }
    if (pr->is_string()) {
        g.prompt = pr->str;
    } else if (pr->is_array() && pr->arr.size() == 1 && pr->arr[0].is_string()) {
        g.prompt = pr->arr[0].str;
    } else {
        err = "'prompt' must be a string or a single-element array of strings";
        return false;
    }
    g.raw_prompt = true;
    g.parse_reasoning = false;
    if (!parse_sampling_and_stream(root, opt, g, include_usage, err)) return false;
    bool explicit_logprobs_false = false;
    if (const auto* lp = root.get("logprobs"); lp && !lp->is_null()) {
        if (lp->is_bool()) {
            g.logprobs = lp->b;
            if (lp->b) g.top_logprobs = 1;
            else explicit_logprobs_false = true;
        } else {
            int32_t k = 0;
            if (!parse_int_0_20(*lp, k)) {
                err = "'logprobs' must be a boolean or an integer between 0 and 20";
                return false;
            }
            g.logprobs = true;
            g.top_logprobs = k;
        }
    }
    if (const auto* tlp = root.get("top_logprobs"); tlp && !tlp->is_null()) {
        int32_t k = 0;
        if (!parse_int_0_20(*tlp, k)) { err = "'top_logprobs' must be an integer between 0 and 20"; return false; }
        if (explicit_logprobs_false && k > 0) { err = "'top_logprobs' conflicts with 'logprobs': false"; return false; }
        g.top_logprobs = k;
        if (k > 0) g.logprobs = true;
    }
    return true;
}

// Splits s into pieces of at most `max` bytes without cutting a UTF-8 sequence.
std::vector<std::string_view> utf8_pieces(std::string_view s, size_t max) {
    std::vector<std::string_view> out;
    for (size_t i = 0; i < s.size();) {
        size_t cut = std::min(s.size(), i + max);
        while (cut < s.size() && cut > i + 1 && (static_cast<unsigned char>(s[cut]) & 0xC0u) == 0x80u) --cut;
        out.push_back(s.substr(i, cut - i));
        i = cut;
    }
    return out;
}

void set_nonblocking(int fd, bool on) {
    const int fl = fcntl(fd, F_GETFL, 0);
    fcntl(fd, F_SETFL, on ? (fl | O_NONBLOCK) : (fl & ~O_NONBLOCK));
}

// The drafting policy itself lives in core/server.hpp (kMtpOffBatch / speculation_allowed) so the scheduler,
// the CLI and this server cannot disagree on when a request may be drafted for. ServerOptions::workers is the
// width of a batched engine step: cli/serve_cmd sets it from --slots and hands the same value to
// SchedulerConfig::max_slots, so the server can apply the width rule without reaching into the engine.

} // namespace

// =================================================================================================
// Server
// =================================================================================================
struct OpenAiServer::Impl {
    enum class Lane { Normal, Monitor, Reject };
    static constexpr size_t kRejectSlots = 8;

    struct Conn {
        Lane lane = Lane::Normal;
        int fd = -1;
        std::string in, out;
        size_t expected = 0;  // avoid reparsing headers on every receive of a long body
        bool close_after = false;
        bool busy = false;           // owned by the worker
        bool sent_continue = false;
        bool peer_closed = false;
        int64_t last_ms = 0;
    };
    struct Job {
        int fd = -1;
        GenerateRequest req;
        bool keep_alive = true;
        bool include_usage = false;
        bool anthropic = false;  // POST /v1/messages
        bool completion = false; // POST /v1/completions
        std::string cors_origin; // allow-listed Origin of this request, else empty (VJ-215: no wildcard)
    };
    struct Done {
        int fd = -1;
        bool keep_alive = false;
    };

    ServerOptions opt;
    GenerateFn gen;
    int listen_fd = -1, ep = -1, wake_fd = -1;
    uint16_t bound_port = 0;
    int64_t created = 0;
    std::atomic<bool> stopping{false};
    bool started = false;
    std::thread io;
    std::vector<std::thread> workers;

    std::mutex mu;
    std::condition_variable cv;
    std::deque<Job> jobs;
    std::deque<Done> done;
    size_t in_flight = 0;
    Clock::time_point started_at;
    std::vector<std::string> card_ids;
    std::string cards_json;  // I/O thread only; don't repeat synchronous sensor reads for every tab
    Clock::time_point cards_expiry{};
    struct Snapshot {
        uint64_t requests = 0, loop_stops = 0, context = 0;
        double decode = 0, prefill = 0, acceptance = 0, prefix = 0, engram = 0;
    } last;  // published under the existing queue lock, once per generation, never per token

    std::string status_json() {
        Snapshot s;
        size_t active;
        {
            std::lock_guard<std::mutex> lk(mu);
            s = last;
            active = in_flight;
        }
        if (Clock::now() >= cards_expiry) {
            cards_json = status_cards(opt.status_sysfs_root, card_ids);
            cards_expiry = Clock::now() + std::chrono::seconds(1);
        }
        const auto uptime = std::chrono::duration_cast<std::chrono::seconds>(Clock::now() - started_at).count();
        const auto flag = [](bool on) { return on ? "true" : "false"; };
        return "{\"engine\":\"VegaJet\",\"model\":" + json::quote(opt.model_id) +
               ",\"pack_name\":" + json::quote(opt.pack_name.empty() ? opt.model_id : opt.pack_name) +
               ",\"ctx_max\":" + std::to_string(opt.context_length) +
               ",\"ctx_total\":" + std::to_string(opt.total_context ? opt.total_context : opt.context_length) + ",\"tp_ranks\":" + std::to_string(opt.tp_ranks) +
               ",\"flags\":{\"ds41_chat\":" + flag(opt.ds41_chat) + ",\"thinking\":" + flag(opt.ds41_thinking) +
               ",\"parse_reasoning\":" + flag(opt.parse_reasoning) + ",\"allow_presence\":" + flag(opt.allow_presence) +
               "},\"in_flight\":" + std::to_string(active) + ",\"decode_tok_s\":" + fmt_num(s.decode) +
               ",\"prefill_tok_s\":" + fmt_num(s.prefill) + ",\"mtp_accept_avg\":" + fmt_num(s.acceptance) +
               ",\"prefix_cache_hit_pct\":" + fmt_num(s.prefix) + ",\"engram_lru_hit_pct\":" + fmt_num(s.engram) +
               ",\"active_ctx_tokens\":" + std::to_string(s.context) + ",\"loop_guard_stops\":" + std::to_string(s.loop_stops) +
               ",\"total_requests\":" + std::to_string(s.requests) + ",\"uptime_s\":" + std::to_string(uptime) +
               ",\"cards\":" + cards_json + "}";
    }

    std::mutex wait_mu;
    std::condition_variable wait_cv;
    bool io_exited = false;

    std::unordered_map<int, Conn> conns;  // I/O thread only (and stop() after joins)
    std::atomic<uint64_t> next_id{1};
    std::atomic<uint64_t> n_requests{0}, n_completions{0}, n_streamed{0}, n_cancelled{0}, n_rejected{0}, n_errors{0};

    void wake() {
        const uint64_t one = 1;
        if (wake_fd >= 0) { ssize_t r = ::write(wake_fd, &one, sizeof(one)); (void)r; }
    }

    // ---------------------------------------------------------------- I/O thread
    void watch(int fd, bool want_out, int op) {
        epoll_event ev{};
        ev.events = EPOLLIN | EPOLLRDHUP | (want_out ? EPOLLOUT : 0u);
        ev.data.fd = fd;
        epoll_ctl(ep, op, fd, &ev);
    }

    static void close_gracefully(int fd) {
        // Finish the response before discarding unread request bytes.
        ::shutdown(fd, SHUT_WR);
        char buf[4096];
        for (int i = 0; i < 32; ++i)
            if (::recv(fd, buf, sizeof(buf), MSG_DONTWAIT) <= 0) break;
        ::close(fd);
    }

    void close_conn(int fd, bool graceful = false) {
        epoll_ctl(ep, EPOLL_CTL_DEL, fd, nullptr);
        if (graceful) close_gracefully(fd);
        else ::close(fd);
        conns.erase(fd);
    }

    // Returns false if the connection was closed.
    bool flush_out(int fd) {
        auto it = conns.find(fd);
        if (it == conns.end()) return false;
        Conn& c = it->second;
        while (!c.out.empty()) {
            const ssize_t n = ::send(fd, c.out.data(), c.out.size(), MSG_NOSIGNAL | MSG_DONTWAIT);
            if (n > 0) { c.out.erase(0, static_cast<size_t>(n)); continue; }
            if (n < 0 && errno == EINTR) continue;
            if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) { watch(fd, true, EPOLL_CTL_MOD); return true; }
            close_conn(fd);
            return false;
        }
        if (c.close_after || c.peer_closed) { close_conn(fd, true); return false; }
        watch(fd, false, EPOLL_CTL_MOD);
        return true;
    }

    void respond(int fd, std::string bytes, bool keep_alive) {
        auto it = conns.find(fd);
        if (it == conns.end()) return;
        if (it->second.out.empty()) it->second.out = std::move(bytes);
        else it->second.out += bytes;
        if (!keep_alive) it->second.close_after = true;
        flush_out(fd);
    }

    void process_input(int fd) {
        while (true) {
            auto it = conns.find(fd);
            if (it == conns.end()) return;
            Conn& c = it->second;
            if (c.busy || !c.out.empty() || c.close_after || c.in.empty() || c.in.size() < c.expected) return;
            HttpRequest req;
            const ParseOut p = parse_http(c.in, opt.max_header_bytes, opt.max_body_bytes, req);
            if (p.status == Parse::Incomplete) {
                // Uploads precede authentication and queue admission. Don't let every connection
                // buffer a full-size prompt. Charge declared sizes, without reserving that memory.
                constexpr size_t large = 1u << 20;
                if (p.consumed > large) {
                    size_t available = std::max<size_t>(256u << 20, p.consumed);
                    for (const auto& entry : conns) {
                        const size_t n = entry.second.expected;
                        if (n > large) available -= std::min(n, available);
                    }
                    if (p.consumed > available) {
                        ++n_rejected;
                        respond(fd, error_response(503, "server busy: upload budget exhausted", false,
                                                   "Retry-After: 1\r\n"), false);
                        return;
                    }
                }
                c.expected = p.consumed;
                if (p.expect_continue && !c.sent_continue) {
                    c.sent_continue = true;
                    c.out += "HTTP/1.1 100 Continue\r\n\r\n";
                    flush_out(fd);
                }
                return;
            }
            if (p.status == Parse::Error) {
                c.in.clear();
                respond(fd, error_response(p.err_status, p.err_msg, false), false);
                return;
            }
            c.expected = 0;
            c.sent_continue = false;
            ++n_requests;
            try {
                route(fd, req);
                // route may close the socket. Jobs own their parsed strings, not the HTTP buffer.
                if (conns.find(fd) == conns.end()) return;
                c.in.erase(0, p.consumed);
                if (c.in.capacity() > (1u << 20) && c.in.size() < 65536) std::string(c.in).swap(c.in);
            } catch (...) {
                auto current = conns.find(fd);
                if (current != conns.end() && !current->second.busy) {
                    try { respond(fd, error_response(500, "request processing failed", false), false); }
                    catch (...) { close_conn(fd); }
                }
                return;
            }
        }
    }

    // The allow-listed Origin of this request: "" when no allow-list is configured, the header is absent, or the
    // origin is not listed. There is no wildcard fallback — an unknown origin gets no CORS header at all.
    std::string cors_origin(const HttpRequest& req) const {
        if (opt.cors_origins.empty()) return {};
        for (const auto& h : req.headers)
            if (h.first == "origin") return cors::allowed(opt.cors_origins, h.second) ? h.second : std::string();
        return {};
    }

    void route(int fd, const HttpRequest& req) {
        std::string path = req.target.substr(0, req.target.find('?'));
        const bool ka = req.keep_alive;
        // VJ-215: preflight before the API-key check. A browser sends no credentials on a preflight, so answering
        // it with 401 would break every allow-listed cross-origin UI. It returns no data: a 204 and, only for a
        // listed origin, the CORS headers.
        const std::string origin = cors_origin(req);
        const Lane lane = conns.at(fd).lane;
        if (lane == Lane::Reject || (lane == Lane::Monitor && path != "/health" && path != "/metrics" && path != "/v1/status")) {
            ++n_rejected;
            respond(fd, error_response(503, "server busy: connection limit reached", false,
                                       "Retry-After: 1\r\n", origin), false);
            return;
        }
        if (req.method == "OPTIONS") {
            const std::string cors_extra = "Access-Control-Allow-Methods: GET, POST, DELETE, OPTIONS\r\n"
                                           "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
                                           "Access-Control-Max-Age: 600\r\n";
            respond(fd, http_response(204, "", "", ka, cors_extra, origin), ka);
            return;
        }
        // VJ-215: embedded static UI. Assets carry no data and no secrets, so they are served before the API
        // key check: a browser address bar cannot send `Authorization`, and gating the code would break the
        // page itself. The data routes (/health, /v1/*, /metrics) stay behind the key exactly as before.
        // Only exact matches from a compile-time table are served; nothing is opened from the request path,
        // so an unknown /ui/* path is a 404, never a read.
        if (path == "/" || path.rfind("/ui/", 0) == 0 || path == "/ui" || path == "/app.js" ||
            path == "/style.css" || path == "/index.html") {
            if (req.method != "GET" && req.method != "HEAD") {
                respond(fd, error_response(405, "method not allowed", ka, "Allow: GET, HEAD\r\n", origin), ka);
                return;
            }
            for (const auto& asset : ui::kAssets) {
                if (path != asset.path) continue;
                const std::string etag = std::string("\"") + ui::kEtag + "\"";
                std::string if_none_match;
                for (const auto& h : req.headers)
                    if (h.first == "if-none-match") if_none_match = h.second;
                if (if_none_match == etag) {
                    // 304 carries the validator only: no Content-Length and no body.
                    respond(fd, "HTTP/1.1 304 Not Modified\r\nConnection: " +
                                    std::string(ka ? "keep-alive" : "close") + "\r\nETag: " + etag +
                                    "\r\nCache-Control: no-cache\r\n\r\n",
                            ka);
                    return;
                }
                const std::string extra =
                    "Cache-Control: no-cache\r\n"
                    "ETag: " + etag + "\r\n"
                    "X-Content-Type-Options: nosniff\r\n"
                    "Referrer-Policy: no-referrer\r\n"
                    "Content-Security-Policy: default-src 'none'; script-src 'self'; style-src 'self'; "
                    "img-src 'self' data:; connect-src 'self'; font-src 'self'; object-src 'none'; "
                    "base-uri 'none'; form-action 'none'; frame-ancestors 'none'\r\n";
                const std::string_view body(reinterpret_cast<const char*>(asset.data), asset.size);
                std::string resp = http_response(200, asset.ctype, body, ka, extra);
                if (req.method == "HEAD") resp.resize(resp.size() - body.size());  // headers keep the real length
                respond(fd, std::move(resp), ka);
                return;
            }
            respond(fd, error_response(404, "not found", ka), ka);
            return;
        }
        if (path == "/favicon.ico") {
            if (req.method == "GET" || req.method == "HEAD") {
                respond(fd, http_response(204, "", "", ka, {}, origin), ka);
                return;
            }
        }
        std::string_view authorization;
        size_t auth_headers = 0;
        for (const auto& h : req.headers) if (h.first == "authorization") {
            authorization = h.second;
            ++auth_headers;
        }
        if (!opt.api_key.empty() &&
            (auth_headers != 1 || !api_key_authorized(opt.api_key, authorization))) {
            const std::string body = "{\"error\":{\"code\":" +
                json::quote(error_code_name(ErrorCode::Unauthorized)) +
                ",\"message\":\"Invalid or missing API key\",\"type\":\"authentication_error\"}}";
            respond(fd, http_response(401, "application/json", body, ka, "WWW-Authenticate: Bearer\r\n", origin), ka);
            return;
        }
        // ---- VJ-215 step 3: JSON data routes for the web UI pages (same API key as /health and /v1/*).
        if (path.rfind("/vj/v1/", 0) == 0) {
            const bool plan_post = path == "/vj/v1/plan" && req.method == "POST";
            const bool jobs_root = path == "/vj/v1/advisor/jobs";
            const bool jobs_item = path.rfind("/vj/v1/advisor/jobs/", 0) == 0;
            const bool jobs_allowed =
                (jobs_root && (req.method == "GET" || req.method == "HEAD" || req.method == "POST")) ||
                (jobs_item && (req.method == "GET" || req.method == "HEAD" || req.method == "DELETE"));
            if (!jobs_allowed && req.method != "GET" && req.method != "HEAD" && !plan_post) {
                const char* allow = path == "/vj/v1/plan" || jobs_root ? "Allow: GET, HEAD, POST\r\n"
                                    : jobs_item                         ? "Allow: GET, HEAD, DELETE\r\n"
                                                                        : "Allow: GET, HEAD\r\n";
                respond(fd, error_response(405, "method not allowed", ka, allow, origin), ka);
                return;
            }
            const std::string_view query =
                req.target.size() > path.size() ? std::string_view(req.target).substr(path.size() + 1) : std::string_view();
            const UiRequest ureq{query, req.body, req.method, path};
            // A handler failure must never take down the I/O thread.
            auto run = [&](const auto& handler, const auto& argument) -> UiBody {
                try {
                    return handler(argument);
                } catch (const std::exception& e) {
                    log(LogLevel::Error, std::string("ui route ") + path + " failed: " + e.what());
                    return UiBody{500, error_json(e.what(), "server_error")};
                }
            };
            auto not_configured = [&](const char* what) {
                return UiBody{501, error_json(std::string(what) + " is not configured on this server; use the CLI "
                                                                  "for the same numbers",
                                              "not_implemented")};
            };
            UiBody body;
            if (plan_post) {
                if (!opt.plan_post) {
                    body = not_configured("the plan data source");
                } else {
                    PlanRequest plan_req;
                    std::string err;
                    const int status = parse_plan_request(req.body, plan_req, err);
                    body = status ? UiBody{status, error_json(err, "invalid_request_error")}
                                  : run(opt.plan_post, plan_req);
                }
            } else if (jobs_root || jobs_item) {
                body = opt.advisor_jobs ? run(opt.advisor_jobs, ureq) : not_configured("the advisor jobs store");
            } else if (path == "/vj/v1/rig" || path == "/vj/v1/plan") {
                const UiHandler& handler = path == "/vj/v1/rig" ? opt.rig_json : opt.plan_json;
                body = handler ? run(handler, ureq)
                               : not_configured(path == "/vj/v1/rig" ? "the rig data source" : "the plan data source");
            } else if (path == "/vj/v1/advisor") {
                body = opt.advisor_json ? run(opt.advisor_json, ureq) : not_configured("the advisor data source");
            } else if (path == "/vj/v1/logs") {
                const size_t since = query_uint(query, "since", 0, 0, UINT64_MAX);
                const size_t limit = query_uint(query, "limit", 200, 1, kLogRingCapacity);
                std::vector<LogRecord> records;
                const uint64_t next = recent_logs(since, limit, records);
                std::string logs = "{\"next\":" + std::to_string(next) + ",\"retained\":" +
                                   std::to_string(kLogRingCapacity) + ",\"entries\":[";
                for (size_t i = 0; i < records.size(); ++i) {
                    if (i) logs += ',';
                    logs += "{\"seq\":" + std::to_string(records[i].seq) + ",\"ts\":" +
                            json::quote(iso8601_utc(records[i].ts)) + ",\"level\":" +
                            json::quote(log_level_name(records[i].level)) + ",\"message\":" +
                            json::quote(records[i].message) + "}";
                }
                logs += "]}";
                body = UiBody{200, std::move(logs)};
            } else {
                respond(fd, error_response(404, "not found", ka, {}, origin), ka);
                return;
            }
            std::string resp =
                http_response(body.status, "application/json", body.json, ka, "Cache-Control: no-store\r\n", origin);
            if (req.method == "HEAD") resp.resize(resp.size() - body.json.size());
            respond(fd, std::move(resp), ka);
            return;
        }
        if (path == "/metrics" && opt.metrics_text) {
            if (req.method != "GET" && req.method != "HEAD") {
                respond(fd, error_response(405, "method not allowed", ka, "Allow: GET\r\n", origin), ka);
                return;
            }
            const std::string body = opt.metrics_text();
            std::string resp = http_response(200, "text/plain; version=0.0.4; charset=utf-8", body, ka, {}, origin);
            if (req.method == "HEAD") resp.resize(resp.size() - body.size());
            respond(fd, std::move(resp), ka);
            return;
        }
        if (path == "/health" || path == "/v1/models" || path == "/v1/status") {
            if (req.method != "GET" && req.method != "HEAD") {
                respond(fd, error_response(405, "method not allowed", ka, "Allow: GET\r\n", origin), ka);
                return;
            }
            std::string body;
            if (path == "/v1/status") {
                body = status_json();
            } else if (path == "/health") {
                size_t q;
                { std::lock_guard<std::mutex> lk(mu); q = in_flight; }
                body = "{\"status\":\"ok\",\"model\":" + json::quote(opt.model_id) + ",\"in_flight\":" + std::to_string(q) +
                       ",\"max_queue\":" + std::to_string(opt.max_queue) + "}";
            } else {
                body = "{\"object\":\"list\",\"data\":[{\"id\":" + json::quote(opt.model_id) +
                       ",\"object\":\"model\",\"created\":" + std::to_string(created) + ",\"owned_by\":\"vegajet\"";
                if (opt.total_context) body += ",\"total_context\":" + std::to_string(opt.total_context);
                if (opt.context_length) body += ",\"context_length\":" + std::to_string(opt.context_length);
                body += "}]}";
            }
            std::string resp = http_response(200, "application/json", body, ka,
                                             path == "/v1/status" ? "Cache-Control: no-store\r\n" : "", origin);
            if (req.method == "HEAD") resp.resize(resp.size() - body.size());
            respond(fd, std::move(resp), ka);
            return;
        }
        if (path == "/v1/chat/completions" || path == "/v1/completions" || path == "/v1/messages") {
            const bool anth = path == "/v1/messages";
            const bool cmpl = path == "/v1/completions";
            auto fail = [&](int status, const std::string& msg, const std::string& extra = {}) {
                respond(fd,
                        anth ? http_response(status, "application/json",
                                             anthropic::error_json(anthropic::error_type(status), msg), ka, extra,
                                             origin)
                             : error_response(status, msg, ka, extra, origin),
                        ka);
            };
            if (req.method != "POST") {
                fail(405, "method not allowed", "Allow: POST\r\n");
                return;
            }
            json::Value root;
            json::Parser parser(req.body, 64, opt.max_json_nodes);
            try {
                if (!parser.parse(root)) {
                    if (parser.node_limit_hit()) fail(413, "request body exceeds the JSON value limit");
                    else fail(400, "request body is not valid JSON");
                    return;
                }
            } catch (const std::bad_alloc&) {
                fail(413, "request body is too expensive to parse");
                return;
            }
            if (const auto* model = root.get("model"); model && !model->is_null()) {
                if (!model->is_string()) { fail(400, "'model' must be a string"); return; }
                if (model->str.size() > opt.max_model_name_len) {
                    fail(400, "'model' is longer than the configured limit");
                    return;
                }
            }
            Job job;
            std::string err;
            const bool ok = anth ? anthropic::parse_request(
                                       root, anthropic::Limits{opt.model_id, opt.default_max_tokens, opt.max_tokens_cap,
                                                               opt.ds41_chat && !opt.host_logits, opt.allow_presence},
                                       job.req, err)
                            : cmpl ? parse_completion(root, opt, job.req, job.include_usage, err)
                                   : parse_chat(root, opt, job.req, job.include_usage, err);
            if (!ok) {
                fail(400, err);
                return;
            }
            job.req.context_limit = opt.ctx_per_slot ? opt.ctx_per_slot : opt.context_length;
            {
                std::lock_guard<std::mutex> lk(mu);
                if (in_flight >= opt.max_queue || stopping) {
                    ++n_rejected;
                    fail(503, "server busy: generation queue is full", "Retry-After: 1\r\n");
                    return;
                }
                job.fd = fd;
                job.anthropic = anth;
                job.completion = cmpl;
                job.keep_alive = ka;
                job.cors_origin = origin;
                jobs.push_back(std::move(job));
                ++in_flight;
                ++last.requests;
            }
            auto it = conns.find(fd);
            it->second.busy = true;
            epoll_ctl(ep, EPOLL_CTL_DEL, fd, nullptr);  // the worker owns the socket until it posts Done
            cv.notify_one();
            return;
        }
        respond(fd, error_response(404, "not found", ka, {}, origin), ka);
    }

    void on_readable(int fd) {
        auto it = conns.find(fd);
        if (it == conns.end()) return;
        Conn& c = it->second;
        char buf[16384];
        // Level-triggered epoll: validate headers early, then yield between large upload slices.
        size_t budget = 256u << 10;
        while (budget) {
            const ssize_t n = ::recv(fd, buf, std::min(budget, sizeof(buf)), MSG_DONTWAIT);
            if (n > 0) {
                c.in.append(buf, static_cast<size_t>(n));
                c.last_ms = now_ms();
                budget -= static_cast<size_t>(n);
                if (c.in.size() > opt.max_header_bytes + opt.max_body_bytes + sizeof(buf)) { close_conn(fd); return; }
                if (c.in.size() >= c.expected) break;
                continue;
            }
            if (n == 0) { c.peer_closed = true; break; }
            if (errno == EINTR) continue;
            if (errno == EAGAIN || errno == EWOULDBLOCK) break;
            close_conn(fd);
            return;
        }
        process_input(fd);
        auto again = conns.find(fd);
        if (again != conns.end() && again->second.peer_closed && !again->second.busy && again->second.out.empty())
            close_conn(fd, true);
    }

    void drain_done() {
        std::deque<Done> d;
        { std::lock_guard<std::mutex> lk(mu); d.swap(done); }
        for (const auto& x : d) {
            auto it = conns.find(x.fd);
            if (it == conns.end()) { ::close(x.fd); continue; }
            Conn& c = it->second;
            c.busy = false;
            if (!x.keep_alive || stopping || c.peer_closed) {
                close_gracefully(x.fd);  // already removed from epoll
                conns.erase(it);
                continue;
            }
            set_nonblocking(x.fd, true);
            c.last_ms = now_ms();
            watch(x.fd, false, EPOLL_CTL_ADD);
            process_input(x.fd);  // pipelined request bytes that arrived before the handoff
        }
    }

    void accept_all() {
        while (true) {
            sockaddr_storage ss{};
            socklen_t len = sizeof(ss);
            const int fd = ::accept4(listen_fd, reinterpret_cast<sockaddr*>(&ss), &len, SOCK_NONBLOCK | SOCK_CLOEXEC);
            if (fd < 0) {
                if (errno == EINTR) continue;
                return;  // EAGAIN or a transient error
            }
            // Keep the overflow pool bounded, including sockets awaiting a 503.
            Lane lane = Lane::Normal;
            if (conns.size() >= opt.max_connections) {
                size_t normal = 0, monitor = 0, reject = 0;
                for (const auto& entry : conns) {
                    switch (entry.second.lane) {
                        case Lane::Normal: ++normal; break;
                        case Lane::Monitor: ++monitor; break;
                        case Lane::Reject: ++reject; break;
                    }
                }
                if (normal >= opt.max_connections) {
                    if (monitor < opt.reserve_connections) lane = Lane::Monitor;
                    else if (reject < kRejectSlots) lane = Lane::Reject;
                    else { ::close(fd); continue; }
                }
            }
            const int one = 1;
            setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
            Conn c;
            c.lane = lane;
            c.fd = fd;
            c.last_ms = now_ms();
            conns.emplace(fd, std::move(c));
            watch(fd, false, EPOLL_CTL_ADD);
        }
    }

    void io_loop() {
        epoll_event evs[64];
        int64_t last_sweep = now_ms();
        while (!stopping && !vj_quiesce_requested()) {
            const int n = epoll_wait(ep, evs, 64, 250);
            if (n < 0 && errno != EINTR) break;
            for (int i = 0; i < n && !stopping; ++i) {
                const int fd = evs[i].data.fd;
                const uint32_t e = evs[i].events;
                if (fd == listen_fd) { accept_all(); continue; }
                if (fd == wake_fd) {
                    uint64_t v;
                    ssize_t r = ::read(wake_fd, &v, sizeof(v));
                    (void)r;
                    drain_done();
                    continue;
                }
                auto it = conns.find(fd);
                if (it == conns.end() || it->second.busy) continue;
                if (e & (EPOLLERR | EPOLLHUP)) { close_conn(fd); continue; }
                if (e & EPOLLIN) on_readable(fd);
                if (conns.count(fd) && (e & EPOLLOUT)) {
                    if (flush_out(fd)) process_input(fd);
                }
                if (conns.count(fd) && (e & EPOLLRDHUP)) {
                    auto& c = conns[fd];
                    c.peer_closed = true;
                    if (!c.busy && c.out.empty()) close_conn(fd, true);
                }
            }
            const int64_t t = now_ms();
            if (t - last_sweep >= 500) {
                last_sweep = t;
                std::vector<int> idle;
                for (const auto& kv : conns)
                    if (!kv.second.busy && t - kv.second.last_ms > opt.idle_timeout_ms) idle.push_back(kv.first);
                for (int fd : idle) close_conn(fd);
            }
        }
        {
            std::lock_guard<std::mutex> lk(wait_mu);
            io_exited = true;
        }
        wait_cv.notify_all();
    }

    // ---------------------------------------------------------------- worker thread
    static bool send_blocking(int fd, std::string_view s) {
        size_t off = 0;
        while (off < s.size()) {
            const ssize_t n = ::send(fd, s.data() + off, s.size() - off, MSG_NOSIGNAL);
            if (n > 0) { off += static_cast<size_t>(n); continue; }
            if (n < 0 && errno == EINTR) continue;
            return false;  // EPIPE, ECONNRESET, or SO_SNDTIMEO expired
        }
        return true;
    }

    static bool peer_alive(int fd) {
        pollfd p{fd, POLLRDHUP, 0};
        if (::poll(&p, 1, 0) < 0) return true;
        return (p.revents & (POLLRDHUP | POLLHUP | POLLERR | POLLNVAL)) == 0;
    }

    void run_job(Job& job, bool& released) {
        const int fd = job.fd;
        set_nonblocking(fd, false);
        timeval tv{opt.send_timeout_ms / 1000, (opt.send_timeout_ms % 1000) * 1000};
        setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));

        const GenerateRequest& rq = job.req;
        const bool stream = rq.stream;
        const bool anth = job.anthropic;
        const bool cmpl = job.completion;
        const std::string seq_suffix = std::to_string(created) + "-" + std::to_string(next_id++);
        const std::string id = (cmpl ? "cmpl-" : "chatcmpl-") + seq_suffix;
        const std::string ts = std::to_string(static_cast<long long>(std::time(nullptr)));
        const std::string model = json::quote(rq.model);
        // Keep internal diagnostics distinct from the OpenAI finish enum.
        const auto finish_fields = [](const FinishReason* finish) -> std::string {
            if (!finish) return "\"finish_reason\":null";
            if (*finish == FinishReason::LoopDetected)
                return "\"finish_reason\":\"stop\",\"stop_reason\":\"loop_detected\"";
            return "\"finish_reason\":" + json::quote(finish_reason_name(*finish));
        };
        // OpenAI clients expect model in every chunk. Build the invariant bytes once per stream.
        std::string chunk_prefix;
        if (stream && !anth && !cmpl)
            chunk_prefix = "data: {\"id\":\"" + id + "\",\"object\":\"chat.completion.chunk\",\"created\":" + ts +
                           ",\"model\":" + model + ",\"choices\":[{\"index\":0,\"delta\":";
        auto end_chunk = [&](std::string& out, const FinishReason* finish, std::string_view lp_field) {
            if (!lp_field.empty()) { out += ",\"logprobs\":"; out += lp_field; }
            if (finish) { out += ','; out += finish_fields(finish); }
            else out += ",\"finish_reason\":null";
            out += job.include_usage ? "}],\"usage\":null}\n\n" : "}]}\n\n";
        };
        auto chunk = [&](std::string_view delta, const FinishReason* finish, std::string_view lp_field) {
            std::string out = chunk_prefix;
            out += delta;
            end_chunk(out, finish, lp_field);
            return out;
        };
        auto cmpl_chunk = [&](const std::string& text, const FinishReason* finish, const std::string& lp_json) {
            return "data: {\"id\":\"" + id + "\",\"object\":\"text_completion\",\"created\":" + ts +
                   ",\"model\":" + model + ",\"choices\":[{\"text\":" + json::quote(text) +
                   ",\"index\":0,\"logprobs\":" + lp_json + "," + finish_fields(finish) + "}]}\n\n";
        };

        anthropic::SseEncoder enc("msg_" + seq_suffix, rq.model);
        job.req.should_cancel = [this, fd] { return stopping || vj_quiesce_requested() || !peer_alive(fd); };
        // A queued request may have been abandoned long before the worker got the socket.
        bool gone = rq.cancelled();
        if (stream && !gone) {
            std::string head = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n"
                               "Connection: close\r\n";
            if (!job.cors_origin.empty())
                head += "Access-Control-Allow-Origin: " + job.cors_origin + "\r\nVary: Origin\r\n";
            head += "X-Accel-Buffering: no\r\n\r\n";
            if (cmpl) {
                gone = !send_blocking(fd, head);
            } else {
                const std::string lp_init = rq.logprobs ? "null" : "";
                gone = !send_blocking(fd, head + (anth ? enc.start()
                                                       : chunk("{\"role\":\"assistant\",\"content\":\"\"}", nullptr, lp_init)));
            }
        }

        StopMatcher sm(rq.stop);
        // Parse reasoning and validated DSML/Hermes calls before formatting either response shape.
        toolcall::ParserOptions po;
        po.parse_reasoning = !cmpl && opt.parse_reasoning && rq.parse_reasoning;
        po.reasoning_tags = po.parse_reasoning;
        po.parse_tool_calls = !cmpl && rq.tools.active();
        po.parallel = rq.tools.parallel;
        if (po.parse_tool_calls) po.known_tools = rq.tools.names();
        po.id_prefix = (anth ? "toolu_" : "call_") + seq_suffix + "_";  // deterministic per completion id
        if (!cmpl && opt.ds41_chat) {
            po.prefill = ds41chat::generation_prefill(rq.tools);
            po.start_in_reasoning = po.parse_reasoning && ds41chat::starts_in_reasoning(rq.tools, opt.ds41_thinking);
        } else if (!cmpl) {
            po.prefill = toolcall::generation_prefill(rq.tools);
        }
        toolcall::StreamParser parser(po);
        toolcall::Message msg;  // non-streaming accumulation
        std::string cmpl_text;
        size_t cmpl_offset = 0;
        std::vector<TokenLogprobInfo> all_lps;
        std::vector<TokenLogprobInfo> step_lps;
        TokenLogprobInfo pending_lp;
        bool has_pending_lp = false;
        if (rq.logprobs) {
            job.req.on_logprob = [&](const TokenLogprobInfo& info) {
                pending_lp = info;
                has_pending_lp = true;
            };
        }
        uint32_t pieces = 0;
        bool hit_length = false;
        const auto t0 = Clock::now();
        Clock::time_point t_first{};
        std::vector<toolcall::Event> ev;
        std::string out;
        auto deliver = [&] {
            if (gone || ev.empty()) { ev.clear(); return; }
            if (!stream) { toolcall::accumulate(ev, msg); ev.clear(); return; }
            if (anth) {
                out = enc.events(ev);
                ev.clear();
                if (!out.empty()) gone = !send_blocking(fd, out);
                return;
            }
            out.clear();
            for (const auto& e : ev) {
                if (e.kind != toolcall::Event::Kind::ToolCall) {
                    const bool content = e.kind == toolcall::Event::Kind::Content;
                    out += chunk_prefix;
                    out += content ? "{\"content\":\"" : "{\"reasoning_content\":\"";
                    json::append_escaped(out, e.text);
                    out += "\"}";
                    if (rq.logprobs && content) {
                        end_chunk(out, nullptr, chat_logprobs_json(step_lps));
                        step_lps.clear();
                    } else end_chunk(out, nullptr, rq.logprobs ? "null" : "");
                } else {  // OpenAI streaming shape: header delta (id, type, name), then argument fragments
                    const std::string idx = std::to_string(e.index);
                    const std::string lp_null = rq.logprobs ? "null" : "";
                    out += chunk("{\"tool_calls\":[{\"index\":" + idx + ",\"id\":" + json::quote(e.call.id) +
                                 ",\"type\":\"function\",\"function\":{\"name\":" + json::quote(e.call.name) +
                                 ",\"arguments\":\"\"}}]}", nullptr, lp_null);
                    for (const auto& a : utf8_pieces(e.call.arguments, 256))
                        out += chunk("{\"tool_calls\":[{\"index\":" + idx + ",\"function\":{\"arguments\":" +
                                     json::quote(a) + "}}]}", nullptr, lp_null);
                }
            }
            ev.clear();
            if (!out.empty()) gone = !send_blocking(fd, out);
        };
        auto emit = [&](const std::string& text) {
            if (text.empty() || gone) return;
            if (cmpl) {
                if (stream) {
                    const std::string lp_json =
                        rq.logprobs ? completion_logprobs_json(step_lps, cmpl_offset) : std::string("null");
                    step_lps.clear();
                    cmpl_offset += text.size();
                    gone = !send_blocking(fd, cmpl_chunk(text, nullptr, lp_json));
                } else {
                    cmpl_text += text;
                    if (rq.logprobs) {
                        for (auto& lp : step_lps) all_lps.push_back(std::move(lp));
                        step_lps.clear();
                    }
                }
                return;
            }
            if (!stream && rq.logprobs) {
                for (auto& lp : step_lps) all_lps.push_back(std::move(lp));
                step_lps.clear();
            }
            parser.push(text, ev);
            deliver();
        };
        const TokenSink sink = [&](std::string_view piece) -> SinkResult {
            if (stopping || vj_quiesce_requested()) return false;
            if (gone || !peer_alive(fd)) { gone = true; return SinkResult(SinkResult::State::ClientGone); }
            const uint32_t step_idx = pieces;
            if (pieces++ == 0) t_first = Clock::now();
            TokenLogprobInfo cur_lp;
            if (rq.logprobs) {
                if (has_pending_lp) {
                    cur_lp = std::move(pending_lp);
                    has_pending_lp = false;
                } else {
                    cur_lp = synth_logprob(piece, rq.top_logprobs, step_idx);
                }
            }
            const std::string emitted = sm.push(piece);
            if (rq.logprobs && !(sm.stopped() && emitted.empty())) {
                step_lps.push_back(std::move(cur_lp));
            }
            emit(emitted);
            if (gone) return SinkResult(SinkResult::State::ClientGone);
            if (sm.stopped()) return false;
            if (!cmpl && parser.done()) return false;  // single-call policy or DSML buffer limit
            if (static_cast<int32_t>(pieces) >= rq.max_tokens) { hit_length = true; return false; }
            return true;
        };

        GenerateResult res;
        if (!gone) {
            try {
                res = gen(rq, sink);
            } catch (const std::exception& e) {
                res.error = e.what();
            } catch (...) {
                res.error = "generator threw a non-standard exception";
            }
        }
        if (res.finish == FinishReason::Cancelled && rq.cancelled()) gone = true;
        if (!gone && !stopping) {
            emit(sm.flush());
            if (!cmpl) {
                parser.finish(ev, res.finish == FinishReason::LoopDetected);
                deliver();
            }
        }
        const uint32_t completion = res.completion_tokens ? res.completion_tokens : pieces;
        const auto finished = Clock::now();
        const double wall_ms = std::chrono::duration<double, std::milli>(finished - t0).count();
        const double decode_ms = res.decode_ms > 0 ? res.decode_ms
                                 : pieces ? std::chrono::duration<double, std::milli>(finished - t_first).count() : 0.0;
        const double prefill_ms = res.prefill_ms > 0 ? res.prefill_ms : std::max(0.0, wall_ms - decode_ms);
        const auto rate = [](uint32_t tokens, double ms) {
            const double value = ms > 0 ? tokens * 1000.0 / ms : 0.0;
            return std::isfinite(value) ? value : 0.0;
        };
        const double decode = rate(completion, decode_ms), prefill = rate(res.prompt_tokens, prefill_ms);
        // Generation is over: free the queue slot before the final write. Releasing it after the write (as before)
        // let a client that sends its next request the moment it holds this response be refused with 503 by its
        // own previous request (seen at max_queue=1 under load: test_server_sse, 1-5 in 480 runs).
        {
            std::lock_guard<std::mutex> lk(mu);
            --in_flight;
            released = true;
            if (!gone && !stopping && res.error.empty()) {
                last.decode = decode;
                last.prefill = prefill;
                last.context = uint64_t(res.prompt_tokens) + completion;
                last.acceptance = res.mean_accept();
                last.prefix = res.prompt_tokens ? 100.0 * res.prefix_reused_tokens / res.prompt_tokens : 0;
                last.engram = res.engram_unique_rows ? 100.0 * static_cast<double>(res.engram_lru_hits) /
                                                       static_cast<double>(res.engram_unique_rows) : 0;
                if (res.finish == FinishReason::LoopDetected) ++last.loop_stops;
            }
        }

        bool keep_alive = false;
        if (gone || stopping) {
            ++n_cancelled;
        } else if (!res.error.empty()) {
            const int status = res.http_status ? res.http_status : 500;
            if (status < 500) ++n_rejected; else ++n_errors;
            if (stream) {
                send_blocking(fd, anth ? enc.error(anthropic::error_type(status), res.error)
                                       : "data: " + error_json(res.error, status < 500 ? "invalid_request_error" : "server_error") + "\n\ndata: [DONE]\n\n");
            } else {
                keep_alive = job.keep_alive;
                send_blocking(fd, anth ? http_response(status, "application/json",
                                                       anthropic::error_json(anthropic::error_type(status), res.error), keep_alive, {},
                                                       job.cors_origin)
                                       : error_response(status, res.error, keep_alive, {}, job.cors_origin));
            }
        } else {
            FinishReason fr = res.finish;
            if (fr != FinishReason::LoopDetected) {
                if (sm.stopped()) fr = FinishReason::Stop;
                else if (hit_length) fr = FinishReason::Length;
                // A sink stop (parallel=false) can leave the engine's default Length in place.
                if (!cmpl && parser.tool_calls() && (parser.done() || fr != FinishReason::Length))
                    fr = FinishReason::ToolCalls;
            }
            const std::string usage = "{\"prompt_tokens\":" + std::to_string(res.prompt_tokens) +
                                      ",\"completion_tokens\":" + std::to_string(completion) +
                                      ",\"total_tokens\":" + std::to_string(uint64_t(res.prompt_tokens) + completion) +
                                      ",\"prompt_tokens_details\":{\"cached_tokens\":" +
                                      std::to_string(std::min(res.prefix_reused_tokens, res.prompt_tokens)) + "}}";
            const std::string timings =
                "{\"prefill_ms\":" + fmt_num(prefill_ms) + ",\"decode_ms\":" + fmt_num(decode_ms) +
                ",\"prompt_tok_per_s\":" + fmt_num(prefill) +
                ",\"decode_tok_per_s\":" + fmt_num(decode) + "}";
            ++n_completions;
            const anthropic::Usage au{res.prompt_tokens, completion};
            const char* areason = anthropic::stop_reason(fr, sm.stopped());
            const std::string aseq = std::string_view(areason) == "stop_sequence" ? sm.matched() : std::string();
            if (anth && stream) {
                ++n_streamed;
                send_blocking(fd, enc.finish(areason, aseq, au));
            } else if (anth) {
                keep_alive = job.keep_alive;
                const std::string body = anthropic::response_json("msg_" + seq_suffix, rq.model, msg, areason, aseq, au);
                if (!send_blocking(fd, http_response(200, "application/json", body, keep_alive, {}, job.cors_origin)))
                    keep_alive = false;
            } else if (cmpl && stream) {
                ++n_streamed;
                std::string tail = cmpl_chunk("", &fr, "null");
                if (job.include_usage)
                    tail += "data: {\"id\":\"" + id + "\",\"object\":\"text_completion\",\"created\":" + ts +
                            ",\"model\":" + model + ",\"choices\":[],\"usage\":" + usage + ",\"timings\":" + timings +
                            "}\n\n";
                tail += "data: [DONE]\n\n";
                send_blocking(fd, tail);
            } else if (cmpl) {
                keep_alive = job.keep_alive;
                const std::string lp_json =
                    rq.logprobs ? completion_logprobs_json(all_lps, 0) : std::string("null");
                const std::string body =
                    "{\"id\":\"" + id + "\",\"object\":\"text_completion\",\"created\":" + ts + ",\"model\":" + model +
                    ",\"choices\":[{\"text\":" + json::quote(cmpl_text) + ",\"index\":0,\"logprobs\":" + lp_json +
                    "," + finish_fields(&fr) + "}],\"usage\":" + usage +
                    ",\"timings\":" + timings + "}";
                if (!send_blocking(fd, http_response(200, "application/json", body, keep_alive, {}, job.cors_origin)))
                    keep_alive = false;
            } else if (stream) {
                ++n_streamed;
                std::string tail = chunk("{}", &fr, rq.logprobs ? "null" : "");
                if (job.include_usage)
                    tail += "data: {\"id\":\"" + id + "\",\"object\":\"chat.completion.chunk\",\"created\":" + ts +
                            ",\"model\":" + model + ",\"choices\":[],\"usage\":" + usage + ",\"timings\":" + timings +
                            "}\n\n";
                tail += "data: [DONE]\n\n";
                send_blocking(fd, tail);
            } else {
                keep_alive = job.keep_alive;
                std::string message = "{\"role\":\"assistant\",\"content\":" +
                                      (msg.content.empty() && !msg.tool_calls.empty() ? std::string("null") : json::quote(msg.content));
                if (!msg.reasoning.empty()) message += ",\"reasoning_content\":" + json::quote(msg.reasoning);
                if (!msg.tool_calls.empty()) {
                    message += ",\"tool_calls\":[";
                    for (size_t i = 0; i < msg.tool_calls.size(); ++i) {
                        const auto& c = msg.tool_calls[i];
                        message += std::string(i ? "," : "") + "{\"id\":" + json::quote(c.id) +
                                   ",\"type\":\"function\",\"function\":{\"name\":" + json::quote(c.name) +
                                   ",\"arguments\":" + json::quote(c.arguments) + "}}";
                    }
                    message += "]";
                }
                message += "}";
                const std::string lp_part = rq.logprobs ? (",\"logprobs\":" + chat_logprobs_json(all_lps)) : std::string();
                const std::string body =
                    "{\"id\":\"" + id + "\",\"object\":\"chat.completion\",\"created\":" + ts + ",\"model\":" + model +
                    ",\"choices\":[{\"index\":0,\"message\":" + message + lp_part +
                    "," + finish_fields(&fr) + "}],\"usage\":" + usage +
                    ",\"timings\":" + timings + "}";
                if (!send_blocking(fd, http_response(200, "application/json", body, keep_alive, {}, job.cors_origin)))
                    keep_alive = false;
            }
        }
        {
            std::lock_guard<std::mutex> lk(mu);
            done.push_back({fd, keep_alive});
        }
        wake();
    }

    void worker_loop() {
        while (true) {
            Job job;
            {
                std::unique_lock<std::mutex> lk(mu);
                // Timed wait: request_stop() may set `stopping` from a signal handler without notifying.
                while (jobs.empty() && !stopping) cv.wait_for(lk, std::chrono::milliseconds(200));
                if (jobs.empty()) return;
                job = std::move(jobs.front());
                jobs.pop_front();
                if (stopping) {  // shutting down: hand the socket back unanswered
                    done.push_back({job.fd, false});
                    --in_flight;
                    ++n_cancelled;
                    continue;
                }
            }
            bool released = false;
            try {
                run_job(job, released);
            } catch (...) {
                // A stream may already have emitted HTTP 200; close rather than writing another status.
                if (!job.req.stream && !released)
                    send_blocking(job.fd, "HTTP/1.1 500 Internal Server Error\r\nConnection: close\r\nContent-Length: 0\r\n\r\n");
                {
                    std::lock_guard<std::mutex> lk(mu);
                    if (!released) --in_flight;
                    done.push_back({job.fd, false});
                }
                ++n_errors;
                wake();
            }
        }
    }
};

OpenAiServer::OpenAiServer(ServerOptions opt, GenerateFn gen) : impl_(std::make_unique<Impl>()) {
    impl_->opt = std::move(opt);
    impl_->gen = std::move(gen);
}

OpenAiServer::~OpenAiServer() { stop(); }

bool OpenAiServer::start(std::string* err) {
    Impl& s = *impl_;
    auto fail = [&](const std::string& m) {
        if (err) *err = m + (errno ? std::string(": ") + std::strerror(errno) : std::string());
        if (s.listen_fd >= 0) { ::close(s.listen_fd); s.listen_fd = -1; }
        if (s.ep >= 0) { ::close(s.ep); s.ep = -1; }
        if (s.wake_fd >= 0) { ::close(s.wake_fd); s.wake_fd = -1; }
        return false;
    };
    if (s.started) return fail("already started");
    if (s.opt.host.empty()) return fail("listen address must not be empty");
    if (!s.gen) return fail("no GenerateFn");
    errno = 0;
    addrinfo hints{};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_flags = AI_PASSIVE | AI_NUMERICSERV;
    addrinfo* res = nullptr;
    const std::string port = std::to_string(s.opt.port);
    if (getaddrinfo(s.opt.host.empty() ? nullptr : s.opt.host.c_str(), port.c_str(), &hints, &res) != 0 || !res)
        return fail("cannot resolve listen address " + s.opt.host);
    for (addrinfo* a = res; a; a = a->ai_next) {
        const int fd = ::socket(a->ai_family, a->ai_socktype | SOCK_NONBLOCK | SOCK_CLOEXEC, a->ai_protocol);
        if (fd < 0) continue;
        const int one = 1;
        setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
        if (::bind(fd, a->ai_addr, a->ai_addrlen) == 0 && ::listen(fd, 128) == 0) { s.listen_fd = fd; break; }
        ::close(fd);
    }
    freeaddrinfo(res);
    if (s.listen_fd < 0) return fail("cannot bind " + s.opt.host + ":" + port);
    sockaddr_storage ss{};
    socklen_t len = sizeof(ss);
    getsockname(s.listen_fd, reinterpret_cast<sockaddr*>(&ss), &len);
    s.bound_port = ntohs(ss.ss_family == AF_INET6 ? reinterpret_cast<sockaddr_in6*>(&ss)->sin6_port
                                                  : reinterpret_cast<sockaddr_in*>(&ss)->sin_port);
    s.ep = epoll_create1(EPOLL_CLOEXEC);
    s.wake_fd = eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC);
    if (s.ep < 0 || s.wake_fd < 0) return fail("epoll/eventfd setup failed");
    s.watch(s.listen_fd, false, EPOLL_CTL_ADD);
    epoll_event ev{};
    ev.events = EPOLLIN;
    ev.data.fd = s.wake_fd;
    epoll_ctl(s.ep, EPOLL_CTL_ADD, s.wake_fd, &ev);
    s.card_ids = mi50_devices(s.opt.status_sysfs_root);
    s.cards_expiry = {};
    s.started_at = Clock::now();
    s.last = {};
    s.created = static_cast<int64_t>(std::time(nullptr));
    s.started = true;
    // Into the retained log tail as well: the Logs page must show at least the serving endpoint.
    log(LogLevel::Info, "HTTP server listening on http://" + s.opt.host + ":" + std::to_string(s.bound_port) +
                            " (model=" + s.opt.model_id + ")");
    // Say it once, at start, instead of per request: a wide batch must not draft, and a run that drafts
    // anyway is a configuration the operator has to see.
    if (!speculation_allowed(false, s.opt.workers))
        log(LogLevel::Info, "batch width " + std::to_string(s.opt.workers) + " >= " +
                                std::to_string(kMtpOffBatch) + ": MTP drafting is off for this server");
    s.io = std::thread([&s] { s.io_loop(); });
    for (size_t i = 0; i < std::max<size_t>(1, s.opt.workers); ++i) s.workers.emplace_back([&s] { s.worker_loop(); });
    return true;
}

uint16_t OpenAiServer::port() const { return impl_->bound_port; }

void OpenAiServer::request_stop() {
    impl_->stopping.store(true);
    impl_->wake();
}

void OpenAiServer::stop() {
    Impl& s = *impl_;
    if (!s.started) return;
    s.stopping.store(true);
    s.wake();
    s.cv.notify_all();
    if (s.io.joinable()) s.io.join();
    for (auto& w : s.workers)
        if (w.joinable()) w.join();
    s.workers.clear();
    for (const auto& kv : s.conns) ::close(kv.first);
    s.conns.clear();
    {
        std::lock_guard<std::mutex> lk(s.mu);
        s.done.clear();  // every handed-back fd is still in `conns` (busy) and was closed above
        s.jobs.clear();
    }
    if (s.listen_fd >= 0) ::close(s.listen_fd);
    if (s.ep >= 0) ::close(s.ep);
    if (s.wake_fd >= 0) ::close(s.wake_fd);
    s.listen_fd = s.ep = s.wake_fd = -1;
    s.started = false;
    {
        std::lock_guard<std::mutex> lk(s.wait_mu);
        s.io_exited = true;
    }
    s.wait_cv.notify_all();
}

void OpenAiServer::wait() {
    {
        std::unique_lock<std::mutex> lk(impl_->wait_mu);
        impl_->wait_cv.wait(lk, [&] { return impl_->io_exited; });
    }
    stop();
}

OpenAiServer::Stats OpenAiServer::stats() const {
    const Impl& s = *impl_;
    Stats st;
    st.requests = s.n_requests;
    st.completions = s.n_completions;
    st.streamed = s.n_streamed;
    st.cancelled = s.n_cancelled;
    st.rejected = s.n_rejected;
    st.errors = s.n_errors;
    return st;
}

} // namespace vegajet::serve

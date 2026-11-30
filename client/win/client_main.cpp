// SPDX-License-Identifier: AGPL-3.0-only
// vegajet-remote: portable remote-node client. Talks HTTP to a VegaJet node (health, models, streaming chat,
// status). It never opens a GPU and never loads weights; the Windows build is the same program.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

#include "http.hpp"
#include "json_lite.hpp"
#include "net.hpp"
#include "sse.hpp"

#ifdef _WIN32
#include <io.h>
#else
#include <unistd.h>
#endif

namespace {

namespace http = vegajet::remote::http;
namespace json = vegajet::json;
namespace net = vegajet::remote::net;
using vegajet::remote::LineReader;

constexpr const char* kProgram = "vegajet-remote";
constexpr const char* kVersion = "0.1.0";

struct Options {
    std::string command;
    std::string node = "http://127.0.0.1:8080";
    std::string api_key;
    std::string api_key_env = "VEGAJET_API_KEY";
    std::string model;
    std::string system;
    std::string once;
    int max_tokens = 256;
    int timeout_ms = 30000;
    bool have_once = false;
    bool raw_json = false;
    bool api_key_from_flag = false;
    bool help = false;
    bool version = false;
};

const char* platform_name() {
#ifdef _WIN32
    return "windows";
#elif defined(__linux__)
    return "linux";
#else
    return "posix";
#endif
}

bool stdin_is_tty() {
#ifdef _WIN32
    return ::_isatty(::_fileno(stdin)) != 0;
#else
    return ::isatty(STDIN_FILENO) != 0;
#endif
}

void print_usage(std::FILE* out) {
    std::fprintf(out,
                 "%s %s - remote node client for a VegaJet server (no GPU access)\n"
                 "\n"
                 "usage: %s <command> [options]\n"
                 "\n"
                 "commands:\n"
                 "  health    GET /health: liveness, model, queue depth\n"
                 "  models    GET /v1/models: model id, context length, owner\n"
                 "  chat      POST /v1/chat/completions, stream SSE deltas to stdout\n"
                 "  status    one-screen summary of the node (health + model + auth mode)\n"
                 "\n"
                 "options:\n"
                 "  --node URL            server root (default http://127.0.0.1:8080); http:// only\n"
                 "  --api-key KEY         bearer token (prefer %s; a flag is visible in process listings)\n"
                 "  --api-key-env VAR     environment variable holding the key (default VEGAJET_API_KEY)\n"
                 "  --model NAME          chat model id (default: the node's /health model)\n"
                 "  --system TEXT         system prompt for chat\n"
                 "  --once TEXT           one chat turn, then exit (otherwise chat reads stdin lines)\n"
                 "  --max-tokens N        completion limit for chat (default 256)\n"
                 "  --timeout MS          socket timeout (default 30000)\n"
                 "  --json                print the raw response body for health/models\n"
                 "  --version, --help\n"
                 "\n"
                 "HTTPS is not supported by this client: terminate TLS in a reverse proxy and pass its\n"
                 "http:// address, or use the Python client in clients/python/vegajet_client.\n",
                 kProgram, kVersion, kProgram, "VEGAJET_API_KEY");
}

int usage_error(const std::string& message) {
    std::fprintf(stderr, "%s: %s\n", kProgram, message.c_str());
    std::fprintf(stderr, "try '%s --help'\n", kProgram);
    return 2;
}

bool take_value(int argc, char** argv, int& i, const char* flag, std::string& out) {
    if (i + 1 >= argc) return false;
    out = argv[++i];
    (void)flag;
    return true;
}

// 0 = parsed, 2 = usage error (already reported).
int parse_args(int argc, char** argv, Options& o) {
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--help" || a == "-h") {
            o.help = true;
        } else if (a == "--version") {
            o.version = true;
        } else if (a == "--json") {
            o.raw_json = true;
        } else if (a == "--node" || a == "--api-key" || a == "--api-key-env" || a == "--model" ||
                   a == "--system" || a == "--once" || a == "--max-tokens" || a == "--timeout") {
            std::string value;
            if (!take_value(argc, argv, i, a.c_str(), value) || value.empty()) {
                return usage_error("option " + a + " needs a value");
            }
            if (a == "--node") {
                o.node = value;
            } else if (a == "--api-key") {
                o.api_key = value;
                o.api_key_from_flag = true;
            } else if (a == "--api-key-env") {
                o.api_key_env = value;
            } else if (a == "--model") {
                o.model = value;
            } else if (a == "--system") {
                o.system = value;
            } else if (a == "--once") {
                o.once = value;
                o.have_once = true;
            } else if (a == "--max-tokens") {
                char* end = nullptr;
                const long v = std::strtol(value.c_str(), &end, 10);
                if (*end != '\0' || v < 1 || v > 1000000) return usage_error("bad --max-tokens: " + value);
                o.max_tokens = static_cast<int>(v);
            } else {
                char* end = nullptr;
                const long v = std::strtol(value.c_str(), &end, 10);
                if (*end != '\0' || v < 1 || v > 3600000) return usage_error("bad --timeout: " + value);
                o.timeout_ms = static_cast<int>(v);
            }
        } else if (!a.empty() && a[0] == '-') {
            return usage_error("unknown option " + a);
        } else if (o.command.empty()) {
            o.command = a;
        } else {
            return usage_error("unexpected argument: " + a);
        }
    }
    if (o.api_key_from_flag) {
        std::fprintf(stderr,
                     "warning: --api-key is visible in the process list and shell history; prefer the %s "
                     "environment variable\n",
                     o.api_key_env.c_str());
    }
    return 0;
}

std::string api_key_of(const Options& o) {
    if (!o.api_key.empty()) return o.api_key;
    const char* value = std::getenv(o.api_key_env.c_str());
    return value ? std::string(value) : std::string();
}

std::string auth_source(const Options& o) {
    if (o.api_key_from_flag) return "--api-key";
    return "environment " + o.api_key_env;
}

http::Headers request_headers(bool json_body, const std::string& key, bool stream) {
    http::Headers h;
    h.emplace_back("Accept", stream ? "text/event-stream" : "application/json");
    if (json_body) h.emplace_back("Content-Type", "application/json");
    if (!key.empty()) h.emplace_back("Authorization", "Bearer " + key);
    return h;
}

void print_field(const char* label, const std::string& value) {
    std::printf("%-9s %s\n", label, value.c_str());
}

std::string trimmed(std::string_view s) {
    std::size_t b = 0;
    std::size_t e = s.size();
    while (b < e && (s[b] == ' ' || s[b] == '\t' || s[b] == '\r' || s[b] == '\n')) ++b;
    while (e > b && (s[e - 1] == ' ' || s[e - 1] == '\t' || s[e - 1] == '\r' || s[e - 1] == '\n')) --e;
    return std::string(s.substr(b, e - b));
}

// A server error body is short; keep the message on one line and bounded for a terminal.
std::string one_line(std::string_view body) {
    std::string out;
    out.reserve(std::min<std::size_t>(body.size(), 400));
    bool space = false;
    for (char c : body) {
        if (out.size() >= 400) {
            out += "...";
            break;
        }
        if (c == '\r' || c == '\n' || c == '\t' || c == ' ') {
            space = !out.empty();
            continue;
        }
        if (space) {
            out += ' ';
            space = false;
        }
        out += c;
    }
    return out;
}

std::string json_string(const json::Value& v, const char* key, const std::string& fallback = std::string()) {
    const json::Value* leaf = v.get(key);
    if (leaf && leaf->is_string()) return leaf->str;
    return fallback;
}

bool json_int(const json::Value& v, const char* key, long& out) {
    const json::Value* leaf = v.get(key);
    if (!leaf || !leaf->is_number()) return false;
    out = static_cast<long>(leaf->num);
    return true;
}

int report_transport(const Options& o, const std::string& path, const std::string& err) {
    std::fprintf(stderr, "%s: %s%s: %s\n", kProgram, o.node.c_str(), path.c_str(), err.c_str());
    std::fprintf(stderr,
                 "hint: the client only opens outbound connections; check that the node is running "
                 "(vegajet serve), that --node is the URL it printed, and that the port is reachable from "
                 "this machine (host firewall).\n");
    return 1;
}

int report_http_error(int status, const std::string& body, const std::string& path) {
    std::string message = one_line(body);
    json::Value v;
    if (json::parse(body, v)) {
        const json::Value* error = v.get("error");
        if (error) {
            const json::Value* m = error->get("message");
            if (m && m->is_string()) message = one_line(m->str);
        }
    }
    std::fprintf(stderr, "%s: %s -> HTTP %d: %s\n", kProgram, path.c_str(), status, message.c_str());
    if (status == 401) {
        std::fprintf(stderr, "hint: the node requires a key; set VEGAJET_API_KEY or pass --api-key\n");
    }
    return 1;
}

// Shared: parse the node URL, reporting a configuration error as exit code 2.
bool resolve_node(const Options& o, http::Url& u) {
    std::string err;
    if (http::parse_url(o.node, u, &err)) return true;
    std::fprintf(stderr, "%s: %s\n", kProgram, err.c_str());
    return false;
}

int cmd_health(const Options& o) {
    http::Url u;
    if (!resolve_node(o, u)) return 2;
    std::string body;
    std::string err;
    const int status = http::get(u, "/health", request_headers(false, api_key_of(o), false), body, &err, o.timeout_ms);
    if (status < 0) return report_transport(o, "/health", err);
    if (status != 200) return report_http_error(status, body, "/health");
    json::Value v;
    if (!json::parse(body, v)) {
        std::fprintf(stderr, "%s: /health returned malformed JSON\n", kProgram);
        return 1;
    }
    if (o.raw_json) {
        std::printf("%s\n", body.c_str());
        return 0;
    }
    const std::string state = json_string(v, "status", "unknown");
    print_field("status", state);
    print_field("model", json_string(v, "model", "-"));
    long n = 0;
    if (json_int(v, "in_flight", n)) print_field("in_flight", std::to_string(n));
    if (json_int(v, "max_queue", n)) print_field("max_queue", std::to_string(n));
    if (json_int(v, "context_length", n)) print_field("context", std::to_string(n));
    return state == "ok" ? 0 : 1;
}

int cmd_models(const Options& o) {
    http::Url u;
    if (!resolve_node(o, u)) return 2;
    std::string body;
    std::string err;
    const int status =
        http::get(u, "/v1/models", request_headers(false, api_key_of(o), false), body, &err, o.timeout_ms);
    if (status < 0) return report_transport(o, "/v1/models", err);
    if (status != 200) return report_http_error(status, body, "/v1/models");
    json::Value v;
    if (!json::parse(body, v)) {
        std::fprintf(stderr, "%s: /v1/models returned malformed JSON\n", kProgram);
        return 1;
    }
    if (o.raw_json) {
        std::printf("%s\n", body.c_str());
        return 0;
    }
    const json::Value* data = v.get("data");
    if (!data || !data->is_array() || data->arr.empty()) {
        std::fprintf(stderr, "%s: /v1/models listed no models\n", kProgram);
        return 1;
    }
    for (const json::Value& entry : data->arr) {
        const std::string id = json_string(entry, "id", "-");
        long ctx = 0;
        const bool has_ctx = json_int(entry, "context_length", ctx) && ctx > 0;
        std::printf("%-24s %s\n", id.c_str(), has_ctx ? ("ctx=" + std::to_string(ctx)).c_str() : "");
    }
    return 0;
}

std::string resolve_model(const http::Url& u, const Options& o, const std::string& key) {
    if (!o.model.empty()) return o.model;
    std::string body;
    std::string err;
    if (http::get(u, "/health", request_headers(false, key, false), body, &err, 5000) == 200) {
        json::Value v;
        if (json::parse(body, v)) {
            const json::Value* m = v.get("model");
            if (m && m->is_string() && !m->str.empty()) return m->str;
        }
    }
    return "vegajet";
}

// One streaming chat turn. Assistant deltas go to stdout as they arrive; the accumulated text is returned so
// the interactive loop can keep the conversation.
int chat_turn(const http::Url& u, const Options& o, const std::string& key, const std::string& model,
              const std::vector<std::pair<std::string, std::string>>& messages, std::string& reply) {
    std::string body = "{\"model\":" + json::quote(model) + ",\"messages\":[";
    for (std::size_t i = 0; i < messages.size(); ++i) {
        if (i) body += ',';
        body += "{\"role\":" + json::quote(messages[i].first) + ",\"content\":" + json::quote(messages[i].second) +
                "}";
    }
    body += "],\"stream\":true,\"max_tokens\":" + std::to_string(o.max_tokens) +
            ",\"stream_options\":{\"include_usage\":true}}";

    LineReader lines;
    std::string stream_error;
    std::string prefix;  // bounded copy of the body for an error response
    std::string err;
    long prompt_tokens = -1;
    long completion_tokens = -1;
    bool done = false;

    const int status = http::request(
        u, "POST", "/v1/chat/completions", request_headers(true, key, true), body,
        [&](std::string_view piece) {
            if (prefix.size() < 8192) prefix.append(piece.substr(0, 8192 - prefix.size()));
            lines.feed(piece, [&](std::string_view line) {
                if (done) return;
                if (line.size() < 5 || line.compare(0, 5, "data:") != 0) return;
                const std::string payload = trimmed(line.substr(5));
                if (payload.empty()) return;
                if (payload == "[DONE]") {
                    done = true;
                    return;
                }
                json::Value v;
                if (!json::parse(payload, v)) {
                    stream_error = "malformed SSE payload";
                    done = true;
                    return;
                }
                if (const json::Value* error = v.get("error")) {
                    const json::Value* m = error->get("message");
                    stream_error = m && m->is_string() ? m->str : "server error";
                    done = true;
                    return;
                }
                const json::Value* choices = v.get("choices");
                if (choices && choices->is_array()) {
                    for (const json::Value& choice : choices->arr) {
                        const json::Value* delta = choice.get("delta");
                        if (!delta) continue;
                        const json::Value* content = delta->get("content");
                        if (content && content->is_string() && !content->str.empty()) {
                            reply += content->str;
                            std::fwrite(content->str.data(), 1, content->str.size(), stdout);
                            std::fflush(stdout);
                        }
                    }
                }
                if (const json::Value* usage = v.get("usage")) {
                    long n = 0;
                    if (json_int(*usage, "prompt_tokens", n)) prompt_tokens = n;
                    if (json_int(*usage, "completion_tokens", n)) completion_tokens = n;
                }
            });
            return !done;
        },
        &err, o.timeout_ms);

    if (status < 0) return report_transport(o, "/v1/chat/completions", err);
    if (status != 200) return report_http_error(status, prefix, "/v1/chat/completions");
    lines.flush([&](std::string_view) {});
    std::fputc('\n', stdout);
    std::fflush(stdout);
    if (!stream_error.empty()) {
        std::fprintf(stderr, "%s: stream error: %s\n", kProgram, one_line(stream_error).c_str());
        return 1;
    }
    if (!done) std::fprintf(stderr, "%s: warning: the stream ended without [DONE]\n", kProgram);
    if (completion_tokens >= 0) {
        std::fprintf(stderr, "[tokens: %ld prompt, %ld completion]\n", prompt_tokens < 0 ? 0 : prompt_tokens,
                     completion_tokens);
    }
    return 0;
}

int cmd_chat(const Options& o) {
    http::Url u;
    if (!resolve_node(o, u)) return 2;
    const std::string key = api_key_of(o);
    const std::string model = resolve_model(u, o, key);

    std::vector<std::pair<std::string, std::string>> messages;
    if (!o.system.empty()) messages.emplace_back("system", o.system);

    if (o.have_once) {
        messages.emplace_back("user", o.once);
        std::string reply;
        return chat_turn(u, o, key, model, messages, reply);
    }

    const bool tty = stdin_is_tty();
    if (tty) {
        std::fprintf(stderr, "%s chat: node %s, model %s; a blank line or Ctrl-D exits\n", kProgram,
                     o.node.c_str(), model.c_str());
    }
    std::string line;
    for (;;) {
        if (tty) {
            std::fputs("you> ", stderr);
            std::fflush(stderr);
        }
        if (!std::getline(std::cin, line)) break;
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) break;
        messages.emplace_back("user", line);
        std::string reply;
        const int rc = chat_turn(u, o, key, model, messages, reply);
        if (rc != 0) return rc;
        messages.emplace_back("assistant", reply);
    }
    return 0;
}

int cmd_status(const Options& o) {
    http::Url u;
    if (!resolve_node(o, u)) return 2;
    const std::string key = api_key_of(o);
    print_field("url", o.node);

    const auto start = std::chrono::steady_clock::now();
    std::string body;
    std::string err;
    const int status = http::get(u, "/health", request_headers(false, key, false), body, &err, o.timeout_ms);
    const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
                             std::chrono::steady_clock::now() - start)
                             .count();
    if (status < 0) {
        print_field("health", "unreachable");
        print_field("error", one_line(err));
        std::fprintf(stderr,
                     "hint: the node may not be running, or a firewall on the node blocks this port; the client "
                     "itself needs no inbound rule.\n");
        return 1;
    }
    if (status != 200) return report_http_error(status, body, "/health");

    json::Value v;
    if (!json::parse(body, v)) {
        std::fprintf(stderr, "%s: /health returned malformed JSON\n", kProgram);
        return 1;
    }
    const std::string state = json_string(v, "status", "unknown");
    print_field("health", state + " (" + std::to_string(elapsed) + " ms)");
    print_field("model", json_string(v, "model", "-"));
    long in_flight = 0;
    long max_queue = 0;
    if (json_int(v, "in_flight", in_flight) && json_int(v, "max_queue", max_queue)) {
        print_field("queue", std::to_string(in_flight) + "/" + std::to_string(max_queue));
    }
    long context = 0;
    if (!json_int(v, "context_length", context)) {
        std::string models_body;
        std::string models_err;
        if (http::get(u, "/v1/models", request_headers(false, key, false), models_body, &models_err, o.timeout_ms) ==
            200) {
            json::Value mv;
            if (json::parse(models_body, mv)) {
                const json::Value* data = mv.get("data");
                if (data && data->is_array() && !data->arr.empty()) json_int(data->arr.front(), "context_length", context);
            }
        }
    }
    if (context > 0) print_field("context", std::to_string(context));
    print_field("auth", key.empty() ? "none" : "bearer from " + auth_source(o));
    print_field("client", std::string(kProgram) + " " + kVersion + " (" + platform_name() + ")");
    return state == "ok" ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
    std::string err;
    if (!net::startup(&err)) {
        std::fprintf(stderr, "%s: %s\n", kProgram, err.c_str());
        return 1;
    }
    Options o;
    const int parsed = parse_args(argc, argv, o);
    if (parsed != 0) {
        net::cleanup();
        return parsed;
    }
    if (o.version) {
        std::printf("%s %s (%s)\n", kProgram, kVersion, platform_name());
        net::cleanup();
        return 0;
    }
    if (o.help || o.command.empty()) {
        print_usage(o.help ? stdout : stderr);
        net::cleanup();
        return o.help ? 0 : 2;
    }

    int rc = 2;
    if (o.command == "health") {
        rc = cmd_health(o);
    } else if (o.command == "models") {
        rc = cmd_models(o);
    } else if (o.command == "chat") {
        rc = cmd_chat(o);
    } else if (o.command == "status") {
        rc = cmd_status(o);
    } else {
        rc = usage_error("unknown command: " + o.command);
    }
    net::cleanup();
    return rc;
}

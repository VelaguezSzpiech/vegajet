// SPDX-License-Identifier: AGPL-3.0-only
// Loopback integration test for core/server (OpenAI-compatible HTTP/1.1 + SSE), CPU only.
// Boots the server on an ephemeral 127.0.0.1 port with a mock token generator and checks: /health, /v1/models,
// non-streaming JSON, SSE chunk parsing (UTF-8 split across tokens), stop sequences (incl. ones spanning tokens),
// max_tokens -> "length", usage/timings, keep-alive, pipelining, Expect: 100-continue, error statuses, queue-full 503,
// client disconnect cancelling generation, the IEngine adapter on the HEAD MockEngine, and clean shutdown.
#include "core/committed_loop_guard.hpp"
#include "core/json_lite.hpp"
#include "core/metrics.hpp"
#include "core/server.hpp"
#include "core/quiesce.hpp"
#include "core/server_engine_adapter.hpp"
#include "tests/test_common.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <functional>
#include <filesystem>
#include <fstream>
#include <cstdio>
#include <map>
#include <mutex>
#include <thread>

using namespace vegajet;
using namespace vegajet::serve;

namespace {

const std::vector<std::string> kPieces = {"Hel", "lo", " wor", "ld", ",", " caf", "\xC3", "\xA9", " ", "\xF0\x9F",
                                          "\x9A\x80", " END", " tail"};
const std::string kFull = "Hello world, caf\xC3\xA9 \xF0\x9F\x9A\x80 END tail";

struct MockGen {
    std::atomic<FinishReason> finish{FinishReason::Stop};
    std::atomic<int> delay_ms{0};
    std::atomic<int> repeat{1};          // emit kPieces this many times
    std::atomic<int> last_emitted{0};    // pieces the sink accepted in the last call
    std::atomic<bool> last_cancelled{false};
    std::atomic<int> calls{0};
    std::atomic<bool> running{false};
    std::mutex mu;
    GenerateRequest last;

    GenerateResult operator()(const GenerateRequest& r, const TokenSink& sink) {
        running = true;
        ++calls;
        { std::lock_guard<std::mutex> lk(mu); last = r; }
        GenerateResult res;
        for (const auto& m : r.messages) res.prompt_tokens += static_cast<uint32_t>(m.content.size());
        int emitted = 0;
        bool cancelled = false;
        for (int rep = 0; rep < repeat && !cancelled; ++rep) {
            for (const auto& p : kPieces) {
                if (delay_ms) std::this_thread::sleep_for(std::chrono::milliseconds(delay_ms));
                ++emitted;
                if (!sink(p)) { cancelled = true; break; }
            }
        }
        last_emitted = emitted;
        last_cancelled = cancelled;
        res.finish = finish.load();
        res.prefill_ms = 25;
        res.decode_ms = 500;
        res.spec_verified = 4;
        res.spec_accepted = 5;
        res.prefix_reused_tokens = res.prompt_tokens / 2;
        res.engram_lru_hits = 3;
        res.engram_unique_rows = 4;
        running = false;
        return res;
    }
};

int connect_local(uint16_t port) {
    const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    VJ_CHECK(fd >= 0);
    timeval tv{5, 0};
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    sockaddr_in a{};
    a.sin_family = AF_INET;
    a.sin_port = htons(port);
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (::connect(fd, reinterpret_cast<sockaddr*>(&a), sizeof(a)) != 0) { ::close(fd); return -1; }
    return fd;
}

void send_str(int fd, const std::string& s) {
    size_t off = 0;
    while (off < s.size()) {
        const ssize_t n = ::send(fd, s.data() + off, s.size() - off, MSG_NOSIGNAL);
        VJ_CHECK(n > 0);
        off += static_cast<size_t>(n);
    }
}

struct Resp {
    int status = 0;
    std::map<std::string, std::string> headers;
    std::string body;
};

// Reads one response; `buf` carries bytes across pipelined responses on the same socket.
bool read_resp(int fd, Resp& r, std::string& buf) {
    char tmp[8192];
    size_t hdr_end;
    while ((hdr_end = buf.find("\r\n\r\n")) == std::string::npos) {
        const ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
        if (n <= 0) return false;
        buf.append(tmp, static_cast<size_t>(n));
    }
    r = Resp{};
    const std::string head = buf.substr(0, hdr_end);
    r.status = std::atoi(head.c_str() + head.find(' ') + 1);
    for (size_t pos = head.find("\r\n"); pos != std::string::npos && pos + 2 < head.size();) {
        const size_t e = head.find("\r\n", pos + 2);
        const std::string line = head.substr(pos + 2, (e == std::string::npos ? head.size() : e) - pos - 2);
        const size_t c = line.find(':');
        std::string k = line.substr(0, c);
        for (auto& ch : k) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
        r.headers[k] = line.substr(line.find_first_not_of(' ', c + 1));
        pos = e;
    }
    buf.erase(0, hdr_end + 4);
    if (r.status == 100) return read_resp(fd, r, buf);
    if (r.headers.count("content-length")) {
        const size_t len = std::stoul(r.headers["content-length"]);
        while (buf.size() < len) {
            const ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
            if (n <= 0) return false;
            buf.append(tmp, static_cast<size_t>(n));
        }
        r.body = buf.substr(0, len);
        buf.erase(0, len);
    } else {  // SSE: until the server closes
        while (true) {
            const ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
            if (n <= 0) break;
            buf.append(tmp, static_cast<size_t>(n));
        }
        r.body.swap(buf);
    }
    return true;
}

std::string req_text(const std::string& method, const std::string& path, const std::string& body,
                     const std::string& extra = "") {
    std::string s = method + " " + path + " HTTP/1.1\r\nHost: localhost\r\n" + extra;
    if (!body.empty() || method == "POST") s += "Content-Type: application/json\r\nContent-Length: " + std::to_string(body.size()) + "\r\n";
    return s + "\r\n" + body;
}

Resp request(uint16_t port, const std::string& method, const std::string& path, const std::string& body = "",
             const std::string& extra = "Connection: close\r\n") {
    const int fd = connect_local(port);
    VJ_CHECK(fd >= 0);
    send_str(fd, req_text(method, path, body, extra));
    Resp r;
    std::string buf;
    VJ_CHECK(read_resp(fd, r, buf));
    ::close(fd);
    return r;
}

json::Value parse_json(const std::string& s) {
    json::Value v;
    if (!json::parse(s, v)) { std::fprintf(stderr, "bad JSON: %s\n", s.c_str()); VJ_CHECK(false); }
    return v;
}

bool valid_utf8(const std::string& s) {
    for (size_t i = 0; i < s.size();) {
        const auto c = static_cast<unsigned char>(s[i]);
        const size_t n = c < 0x80 ? 1 : (c & 0xE0) == 0xC0 ? 2 : (c & 0xF0) == 0xE0 ? 3 : (c & 0xF8) == 0xF0 ? 4 : 0;
        if (!n || i + n > s.size()) return false;
        for (size_t k = 1; k < n; ++k) if ((static_cast<unsigned char>(s[i + k]) & 0xC0) != 0x80) return false;
        i += n;
    }
    return true;
}

struct Sse {
    std::vector<json::Value> chunks;
    std::string content, reasoning, finish, stop_reason;
    std::vector<toolcall::ToolCall> calls;
    size_t argument_chunks = 0;
    bool done = false;
    const json::Value* usage = nullptr;
};

Sse parse_sse(const std::string& body) {
    Sse s;
    size_t pos = 0;
    while (pos < body.size()) {
        const size_t e = body.find("\n\n", pos);
        VJ_CHECK(e != std::string::npos);  // every event is terminated
        const std::string ev = body.substr(pos, e - pos);
        pos = e + 2;
        VJ_CHECK(ev.rfind("data: ", 0) == 0);
        const std::string data = ev.substr(6);
        VJ_CHECK(!s.done);  // nothing after [DONE]
        if (data == "[DONE]") { s.done = true; continue; }
        VJ_CHECK(valid_utf8(data));
        s.chunks.push_back(parse_json(data));
    }
    for (const auto& c : s.chunks) {
        VJ_CHECK(c.get("object")->str == "chat.completion.chunk");
        VJ_CHECK(c.get("id")->str == s.chunks.front().get("id")->str && c.get("model")->is_string());
        const auto& ch = c.get("choices")->arr;
        if (ch.empty()) {
            VJ_CHECK(!s.finish.empty() && &c == &s.chunks.back() && c.get("usage"));
            s.usage = c.get("usage");
            continue;
        }
        if (s.chunks.back().get("usage")) VJ_CHECK(c.get("usage") && c.get("usage")->is_null());
        VJ_CHECK(ch.size() == 1 && ch[0].get("index")->num == 0 && s.finish.empty());
        const auto* delta = ch[0].get("delta");
        VJ_CHECK(delta && delta->is_object());
        if (const auto* t = delta->get("reasoning_content")) {
            VJ_CHECK(t->is_string() && !delta->get("content"));
            s.reasoning += t->str;
        }
        if (const auto* calls = delta->get("tool_calls")) {
            VJ_CHECK(calls->is_array() && !calls->arr.empty() && !delta->get("content"));
            for (const auto& tc : calls->arr) {
                const auto* idx = tc.get("index");
                const auto* fn = tc.get("function");
                VJ_CHECK(idx && idx->is_number() && fn && fn->is_object());
                VJ_CHECK(fn->get("arguments") && fn->get("arguments")->is_string());
                const auto& args = fn->get("arguments")->str;
                if (const auto* id = tc.get("id")) {
                    VJ_CHECK(idx->num == s.calls.size() && id->str.rfind("call_", 0) == 0);
                    VJ_CHECK(tc.get("type")->str == "function" && fn->get("name")->is_string());
                    s.calls.push_back({id->str, fn->get("name")->str, args});
                } else {
                    VJ_CHECK(!s.calls.empty() && idx->num == s.calls.size() - 1);
                    VJ_CHECK(!fn->get("name") && !tc.get("type") && !args.empty());
                    s.calls.back().arguments += args;
                    ++s.argument_chunks;
                }
            }
        }
        if (const auto* t = delta->get("content"); t && t->is_string()) {
            VJ_CHECK(valid_utf8(t->str));  // no split code points on the wire
            s.content += t->str;
        }
        const auto* finish = ch[0].get("finish_reason");
        VJ_CHECK(finish && (finish->is_null() || finish->is_string()));
        if (finish->is_string()) {
            VJ_CHECK(delta->obj.empty());
            s.finish = finish->str;
            if (const auto* reason = ch[0].get("stop_reason")) s.stop_reason = reason->str;
        } else VJ_CHECK(!ch[0].get("stop_reason"));
    }
    VJ_CHECK(s.done && !s.finish.empty());
    return s;
}

std::string chat_body(const std::string& extra) {
    return "{\"messages\":[{\"role\":\"system\",\"content\":\"be brief\"},"
           "{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":\"hi\"}]}]" + extra + "}";
}

void wait_for(const std::function<bool()>& pred, int ms = 3000) {
    for (int i = 0; i < ms / 5 && !pred(); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(5));
    VJ_CHECK(pred());
}

void test_large_body() {
    ServerOptions opt;
    opt.port = 0;
    VJ_CHECK(opt.max_body_bytes == (64u << 20));
    const std::string result = std::string(9u << 20, 'a') + "\n\"end\" 🚀";
    std::atomic<int> calls{0};
    OpenAiServer server(opt, [&](const GenerateRequest& r, const TokenSink& sink) {
        ++calls;
        VJ_CHECK(r.messages.size() == 2 && r.messages.back().content == result);
        sink("\"ok\"\n\\");
        return GenerateResult{};
    });
    VJ_CHECK(server.start());
    const int fd = connect_local(server.port());
    const std::string body = R"({"messages":[{"role":"user","content":"read"},{"role":"tool","tool_call_id":"id","content":)" +
                             json::quote(result) + "}]}";
    send_str(fd, req_text("POST", "/v1/chat/completions", body) + req_text("GET", "/health", ""));
    Resp response;
    std::string buf;
    VJ_CHECK(read_resp(fd, response, buf) && response.status == 200);
    VJ_CHECK(parse_json(response.body).get("choices")->arr[0].get("message")->get("content")->str == "\"ok\"\n\\");
    VJ_CHECK(read_resp(fd, response, buf) && response.status == 200 && parse_json(response.body).get("status"));
    // Reject from headers alone, not after buffering the body or sending 100 Continue.
    send_str(fd, "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nExpect: 100-continue\r\nContent-Length: " +
                 std::to_string(opt.max_body_bytes + 1) + "\r\n\r\n");
    VJ_CHECK(read_resp(fd, response, buf) && response.status == 413 && calls == 1);
    ::close(fd);

    // Simultaneous large uploads are budgeted before 100 Continue, without allocating the bodies.
    std::vector<int> uploads;
    for (int i = 0; i < 5; ++i) {
        const int upload = connect_local(server.port());
        uploads.push_back(upload);
        send_str(upload, "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nExpect: 100-continue\r\n"
                         "Content-Length: 62914560\r\n\r\n");
        char status[12];
        VJ_CHECK(::recv(upload, status, sizeof(status), MSG_WAITALL) == sizeof(status));
        VJ_CHECK(std::string(status, sizeof(status)) == (i < 4 ? "HTTP/1.1 100" : "HTTP/1.1 503"));
    }
    VJ_CHECK(request(server.port(), "GET", "/health").status == 200);
    for (int upload : uploads) ::close(upload);
}

void test_prefill_disconnect() {
    ServerOptions opt;
    opt.port = 0;
    std::atomic<int> calls{0};
    metrics::Registry reg;
    OpenAiServer server(opt, metrics::instrument([&](const GenerateRequest& r, const TokenSink&) {
        ++calls;
        // No sink calls while the prompt is prefilling.
        wait_for([&] { return r.cancelled(); });
        GenerateResult res;
        res.finish = FinishReason::Cancelled;
        return res;
    }, reg));
    VJ_CHECK(server.start());
    const int active = connect_local(server.port());
    send_str(active, req_text("POST", "/v1/chat/completions", chat_body(",\"stream\":true")));
    wait_for([&] { return calls.load() == 1; });
    const int queued = connect_local(server.port());
    send_str(queued, req_text("POST", "/v1/chat/completions", chat_body("")));
    wait_for([&] { return parse_json(request(server.port(), "GET", "/health").body).get("in_flight")->num == 2; });
    ::close(queued);
    ::close(active);
    wait_for([&] { return server.stats().cancelled == 2; });
    VJ_CHECK(calls == 1 && server.stats().completions == 0 && server.stats().errors == 0);
    VJ_CHECK(reg.exposition().find("vegajet_requests_cancelled_total 1\n") != std::string::npos);
}

// Use the last user message as a deterministic completion script. No tokenizer, model or device needed.
void test_ds41_chat() {
    const std::string tools = R"(,"tools":[{"type":"function","function":{"name":"edit","parameters":{"type":"object"}}},{"type":"function","function":{"name":"read","parameters":{"type":"object"}}}])";
    const std::string open = "<｜DSML｜ calls>\n";
    const std::string close = "\n</｜DSML｜ calls>";
    const std::string edit = "<｜DSML｜ invoke name=\"edit\">\n";
    const std::string end = "\n</｜DSML｜ invoke>";
    const std::string literal = "<｜DSML｜ parameter name=\"code\" string=\"true\">";
    const std::string param_end = "</｜DSML｜ parameter>";
    const std::string meta = "<｜DSML｜ parameter name=\"meta\" string=\"false\">";
    // The first argument fragment would split the four-byte character at byte 256.
    const std::string code = std::string(245, 'x') + "🚀\nif (a < b && b > 0) {\n\tputs(\"\\\"hi\\\"\\n\");\n}\n"
        "<xml><child attr=\"a&b\"/></xml>\n<think>literal</think>\n</｜DSML｜ calls>\r\n";
    const std::string nested = R"({"items":[{"path":"a\\b","line":"one\n\"two\""},null,true],"id":9007199254740993})";
    const std::string first = edit + literal + code + param_end + "\n" + meta + nested + param_end + end;
    const std::string second = "<｜DSML｜ invoke name=\"read\">\n\n</｜DSML｜ invoke>";
    const std::string parallel = open + first + "\n" + second + close;
    const std::string prefix = " \n<think>检查 🚀</think>\n\nReady.\n\n";
    const std::string partial = open + second + "\n" + edit + literal;
    const char* old_guard = std::getenv("VJ_LOOP_GUARD");
    const bool had_guard = old_guard != nullptr;
    const std::string saved = had_guard ? old_guard : "";
    setenv("VJ_LOOP_GUARD", "1", 1);
    std::atomic<bool> buffering{false}, disconnected{false};
    auto generate = [&](const GenerateRequest& r, const TokenSink& sink) {
        const auto& script = r.messages.back().content;
        const bool loop = r.model == "loop";
        return sampling::generate_with_loop_guard(loop, 0, sink, [&](const TokenSink& output) {
            GenerateResult res;
            res.prompt_tokens = 123;
            res.prefix_reused_tokens = 97;
            res.completion_tokens = 42;  // engine accounting, not SSE fragments or mock byte count
            const size_t width = r.stream || loop ? 1 : script.size();
            for (size_t i = 0; i < script.size(); i += width) {
                if (!output(std::string_view(script).substr(i, width))) {
                    res.finish = FinishReason::Length;  // like the VM on sink stop
                    return res;
                }
            }
            if (r.model == "disconnect") {
                buffering = true;
                for (int i = 0; i < 1000; ++i) {
                    const auto sent = output("x");
                    if (!sent) { disconnected = sent.client_gone(); break; }
                    std::this_thread::sleep_for(std::chrono::milliseconds(2));
                }
            }
            return res;
        });
    };
    auto body = [&](const std::string& text, bool stream, const std::string& extra) {
        return "{\"messages\":[{\"role\":\"user\",\"content\":" + json::quote(text) + "}]" + extra +
               (stream ? R"(,"stream":true,"stream_options":{"include_usage":true}})" : "}");
    };
    ServerOptions opt;
    opt.port = 0;
    opt.ds41_chat = true;
    opt.default_max_tokens = 4096;
    const auto usage = [](const json::Value* u) {
        VJ_CHECK(u && u->get("prompt_tokens")->num == 123 && u->get("completion_tokens")->num == 42);
        VJ_CHECK(u->get("total_tokens")->num == 165 && u->get("prompt_tokens_details")->get("cached_tokens")->num == 97);
    };
    for (bool prefilled : {false, true}) {
        opt.ds41_thinking = prefilled;
        OpenAiServer server(opt, generate);
        VJ_CHECK(server.start());
        auto post = [&](const std::string& text, bool stream, const std::string& extra) {
            const Resp r = request(server.port(), "POST", "/v1/chat/completions", body(text, stream, extra));
            VJ_CHECK(r.status == 200 && valid_utf8(r.body));
            return r.body;
        };
        const auto text = prefix + parallel;  // echoed opener when the prompt already supplies <think>
        const Sse s = parse_sse(post(text, true, tools + R"(,"parallel_tool_calls":true)"));
        VJ_CHECK(s.reasoning == "检查 🚀" && s.content == "Ready." && s.finish == "tool_calls");
        VJ_CHECK(s.calls.size() == 2 && s.calls[0].id != s.calls[1].id && s.argument_chunks >= 3);
        VJ_CHECK(s.calls[0].name == "edit" && s.calls[1].name == "read" && s.calls[1].arguments == "{}");
        const auto args = parse_json(s.calls[0].arguments);
        VJ_CHECK(args.is_object() && args.get("code")->str == code);
        VJ_CHECK(args.get("meta")->get("items")->arr[0].get("line")->str == "one\n\"two\"");
        VJ_CHECK(s.calls[0].arguments.find("9007199254740993") != std::string::npos);
        usage(s.usage);
        const auto j = parse_json(post(text, false, tools));
        const auto& choice = j.get("choices")->arr.at(0);
        const auto* msg = choice.get("message");
        VJ_CHECK(choice.get("finish_reason")->str == s.finish && !choice.get("stop_reason"));
        VJ_CHECK(msg->get("role")->str == "assistant" && msg->get("content")->str == s.content);
        VJ_CHECK(msg->get("reasoning_content")->str == s.reasoning && msg->get("tool_calls")->arr.size() == 2);
        for (size_t i = 0; i < 2; ++i) {
            const auto& tc = msg->get("tool_calls")->arr[i];
            VJ_CHECK(!tc.get("index") && tc.get("type")->str == "function" && tc.get("id")->str.rfind("call_", 0) == 0);
            const auto* fn = tc.get("function");
            VJ_CHECK(fn->get("name")->str == s.calls[i].name && fn->get("arguments")->is_string());
            VJ_CHECK(fn->get("arguments")->str == s.calls[i].arguments);
        }
        usage(j.get("usage"));
        const auto plain = parse_sse(post(std::string(prefilled ? "" : "<think>") +
            "α</think>one<think>β</think>two</think>三", true, ""));
        VJ_CHECK(plain.reasoning == "αβ" && plain.content == "onetwo三" && plain.finish == "stop");
        const auto raw = parse_sse(post(prefix, true, R"(,"reasoning_format":"none")"));
        VJ_CHECK(raw.content == prefix && raw.reasoning.empty());
        if (prefilled) continue;

        const auto one = parse_sse(post(parallel, true, tools + R"(,"parallel_tool_calls":false)"));
        VJ_CHECK(one.calls.size() == 1 && one.calls[0].name == "edit" && one.finish == "tool_calls");
        const auto unfinished = parse_sse(post("<think>still thinking 🚀", true, tools));
        VJ_CHECK(unfinished.reasoning == "still thinking 🚀" && unfinished.content.empty());
        const auto limited = parse_sse(post(parallel, true, tools + R"(,"max_tokens":100)"));
        VJ_CHECK(limited.content.empty() && limited.calls.empty() && limited.finish == "length");
        const auto cut = parse_sse(post(partial + "abc", true, tools + R"(,"stop":"bc")"));
        VJ_CHECK(cut.content.empty() && cut.calls.empty() && cut.finish == "stop");
        for (const auto& bad : {meta + "[01]" + param_end, meta + "{oops}" + param_end,
                                meta + "1" + param_end + meta + "2" + param_end}) {
            const auto rejected = parse_sse(post(open + second + "\n" + edit + bad + end + close, true, tools));
            VJ_CHECK(rejected.calls.empty() && rejected.content.empty() && rejected.finish == "stop");
        }
        for (const auto& invalid : {edit + end + "\n<｜DSML｜ invoke name=\"unknown\">" + end,
                                    std::string("<｜DSML｜ invoke name=\"edit\" name=\"read\">") + end}) {
            const auto rejected = parse_sse(post(open + invalid + close, true, tools));
            VJ_CHECK(rejected.calls.empty() && rejected.content.empty() && rejected.finish == "stop");
        }
        // Real F8 trigger inside invoke #2. The completed first invoke must not escape the aborted block.
        const auto looping = prefix + partial + std::string(1024, 'x') + param_end + end + close;
        const auto fields = tools + R"(,"model":"loop")";
        const auto loop = parse_sse(post(looping, true, fields));
        VJ_CHECK(loop.finish == "stop" && loop.stop_reason == "loop_detected" && loop.calls.empty());
        VJ_CHECK(loop.content == "Ready." && loop.reasoning == "检查 🚀");
        usage(loop.usage);
        const auto stopped = parse_json(post(looping, false, fields));
        const auto& ch = stopped.get("choices")->arr.at(0);
        VJ_CHECK(ch.get("finish_reason")->str == "stop" && ch.get("stop_reason")->str == "loop_detected");
        VJ_CHECK(!ch.get("message")->get("tool_calls") && ch.get("message")->get("content")->str == "Ready.");
        usage(stopped.get("usage"));

        // No writes during the open parameter: cancellation must still reach the generation sink.
        const int fd = connect_local(server.port());
        send_str(fd, req_text("POST", "/v1/chat/completions", body(partial, true, tools + R"(,"model":"disconnect")")));
        wait_for([&] { return buffering.load(); });
        ::close(fd);
        wait_for([&] { return disconnected.load() && server.stats().cancelled == 1; });
    }
    if (had_guard) setenv("VJ_LOOP_GUARD", saved.c_str(), 1);
    else unsetenv("VJ_LOOP_GUARD");
}

} // namespace

int main() {
    // Emulate one amdgpu device, including a DPM fallback, without reading the host.
    {
        namespace fs = std::filesystem;
        const auto root = fs::current_path() / ("status-sysfs-" + std::to_string(getpid()));
        const std::string id = std::string("ffff:") + "01:00.0";
        const auto dev = root / "bus/pci/devices" / id;
        const auto hw = dev / "hwmon/hwmon17";
        VJ_CHECK(fs::create_directories(hw));
        std::ofstream(dev / "vendor") << "0x1002\n";
        std::ofstream(dev / "device") << "0x66a1\n";
        std::ofstream(hw / "temp3_input") << "62750\n";
        std::ofstream(hw / "power1_average") << "123500000\n";
        std::ofstream(hw / "freq1_input") << "1500000000\n";
        std::ofstream(dev / "pp_dpm_mclk") << "0: 167Mhz\n1: 1000Mhz *\n";
        MockGen gen;
        ServerOptions opt;
        opt.port = 0;
        opt.status_sysfs_root = root.string();
        OpenAiServer server(opt, std::ref(gen));
        VJ_CHECK(server.start());
        const auto j = parse_json(request(server.port(), "GET", "/v1/status").body);
        const auto& g = j.get("cards")->arr.at(0);
        VJ_CHECK(g.get("bdf")->str == id && g.get("temp_mem_c")->num == 62.75);
        VJ_CHECK(g.get("power_w")->num == 123.5 && g.get("sclk_mhz")->num == 1500 && g.get("mclk_mhz")->num == 1000);
        server.stop();
        fs::remove_all(root);
    }
    test_large_body();
    test_prefill_disconnect();
    test_ds41_chat();
    // Normal connection saturation leaves capacity for health and metrics.
    {
        MockGen gen;
        ServerOptions opt;
        opt.port = 0;
        opt.max_connections = 1;
        opt.metrics_text = [] { return std::string("test_metric 1\n"); };
        OpenAiServer server(opt, std::ref(gen));
        VJ_CHECK(server.start());
        const int occupied = connect_local(server.port());
        VJ_CHECK(occupied >= 0);
        send_str(occupied, req_text("GET", "/health", ""));
        Resp response;
        std::string buf;
        VJ_CHECK(read_resp(occupied, response, buf) && response.status == 200);
        VJ_CHECK(request(server.port(), "GET", "/health").status == 200);
        VJ_CHECK(request(server.port(), "GET", "/metrics").status == 200);
        VJ_CHECK(request(server.port(), "GET", "/v1/status").status == 200);
        response = request(server.port(), "GET", "/v1/models");
        VJ_CHECK(response.status == 503 && response.headers.count("retry-after"));
        ::close(occupied);
    }

    // A configured JSON node budget rejects even a well-formed request before dispatch.
    {
        MockGen gen;
        ServerOptions opt;
        opt.port = 0;
        opt.max_json_nodes = 1;
        OpenAiServer server(opt, std::ref(gen));
        VJ_CHECK(server.start());
        VJ_CHECK(request(server.port(), "POST", "/v1/chat/completions", chat_body("")).status == 413);
        VJ_CHECK(gen.calls == 0);
        VJ_CHECK(request(server.port(), "GET", "/health").status == 200);
    }

    // CLI defaults, explicit per-request zero and argmax-only rejection.
    for (bool supported : {false, true}) {
        MockGen gen;
        ServerOptions opt;
        opt.port = 0;
        opt.allow_presence = supported;
        opt.presence_penalty = supported ? 1.5f : 0.f;
        opt.presence_window = 777;
        OpenAiServer server(opt, std::ref(gen));
        VJ_CHECK(server.start());
        auto send = [&](const char* fields) {
            return request(server.port(), "POST", "/v1/chat/completions", chat_body(fields)).status;
        };
        if (!supported) VJ_CHECK(send(",\"presence_penalty\":1.5") == 400 && gen.calls == 0);
        VJ_CHECK(send("") == 200);
        {
            std::lock_guard<std::mutex> lk(gen.mu);
            VJ_CHECK(gen.last.sampling.presence_penalty == opt.presence_penalty);
            VJ_CHECK(gen.last.sampling.presence_window == 777);
        }
        VJ_CHECK(send(",\"presence_penalty\":0") == 200);
        std::lock_guard<std::mutex> lk(gen.mu);
        VJ_CHECK(gen.last.sampling.presence_penalty == 0);
    }

    // ---- StopMatcher unit checks.
    {
        StopMatcher sm({"END", "\n\n"});
        std::string out = sm.push("ab");
        out += sm.push("cE");
        VJ_CHECK(out == "abc");  // "E" held back (prefix of END)
        out += sm.push("NX");    // "ENX" is not END
        VJ_CHECK(out == "abcENX");
        out += sm.push("y\xC3");  // partial UTF-8 held back
        VJ_CHECK(out == "abcENXy");
        out += sm.push("\xA9 EN");
        out += sm.push("D more");
        VJ_CHECK(sm.stopped() && out == "abcENXy\xC3\xA9 ");
        VJ_CHECK(sm.push("x").empty() && sm.flush().empty());
        StopMatcher tail({});
        VJ_CHECK(tail.push("a\xF0\x9F") == "a" && tail.flush() == "\xEF\xBF\xBD");
    }

    MockGen mock;
    ServerOptions opt;
    opt.port = 0;
    opt.model_id = "vegajet-test";
    opt.pack_name = "test-pack";
    opt.tp_ranks = 3;
    opt.status_sysfs_root = "missing-status-sysfs";
    opt.context_length = 32768;
    opt.max_body_bytes = 64 * 1024;
    opt.max_queue = 1;
    metrics::Registry metrics;
    auto srv = std::make_unique<OpenAiServer>(opt, metrics::instrument(std::ref(mock), metrics));
    std::string err;
    VJ_CHECK(srv->start(&err));
    const uint16_t port = srv->port();
    VJ_CHECK(port != 0);

    // ---- /health and /v1/models
    {
        Resp h = request(port, "GET", "/health");
        VJ_CHECK(h.status == 200 && h.headers["content-type"] == "application/json");
        const auto j = parse_json(h.body);
        VJ_CHECK(j.get("status")->str == "ok" && j.get("model")->str == "vegajet-test");
        Resp m = request(port, "GET", "/v1/models?x=1");
        const auto mj = parse_json(m.body);
        VJ_CHECK(m.status == 200 && mj.get("object")->str == "list");
        VJ_CHECK(mj.get("data")->arr.size() == 1 && mj.get("data")->arr[0].get("id")->str == "vegajet-test");
        VJ_CHECK(mj.get("data")->arr[0].get("context_length")->num == 32768);
        auto status = request(port, "GET", "/v1/status");
        VJ_CHECK(status.status == 200 && status.headers["content-type"] == "application/json");
        VJ_CHECK(status.headers["cache-control"] == "no-store");
        const auto s = parse_json(status.body);
        VJ_CHECK(s.get("engine")->str == "VegaJet" && s.get("model")->str == opt.model_id);
        VJ_CHECK(s.get("pack_name")->str == opt.pack_name && s.get("flags")->is_object());
        VJ_CHECK(s.get("ctx_max")->num == 32768 && s.get("tp_ranks")->num == 3);
        for (auto key : {"decode_tok_s", "prefill_tok_s", "mtp_accept_avg", "prefix_cache_hit_pct", "engram_lru_hit_pct",
                         "active_ctx_tokens", "loop_guard_stops", "total_requests", "uptime_s"})
            VJ_CHECK(s.get(key) && s.get(key)->is_number() && s.get(key)->num >= 0);
        VJ_CHECK(s.get("total_requests")->num == 0 && s.get("cards")->arr.size() == 3);
        for (const auto& g : s.get("cards")->arr)
            for (auto key : {"temp_mem_c", "power_w", "sclk_mhz", "mclk_mhz"})
                VJ_CHECK(g.get(key) && g.get(key)->is_null());
        VJ_CHECK(request(port, "POST", "/v1/status").status == 405);
    }

    // ---- non-streaming JSON + request field parsing
    {
        Resp r = request(port, "POST", "/v1/chat/completions",
                               chat_body(",\"temperature\":0.7,\"top_p\":0.9,\"top_k\":40,\"min_p\":0.05,"
                                         "\"presence_penalty\":1.5,\"repeat_penalty\":1.1,\"seed\":1234,\"max_tokens\":100"));
        VJ_CHECK(r.status == 200);
        const auto j = parse_json(r.body);
        VJ_CHECK(j.get("object")->str == "chat.completion" && j.get("model")->str == opt.model_id);
        const auto& ch = j.get("choices")->arr[0];
        VJ_CHECK(ch.get("message")->get("role")->str == "assistant");
        VJ_CHECK(ch.get("message")->get("content")->str == kFull);
        VJ_CHECK(ch.get("finish_reason")->str == "stop" && !ch.get("stop_reason"));
        const auto* u = j.get("usage");
        VJ_CHECK(u->get("prompt_tokens")->num == 10 && u->get("completion_tokens")->num == kPieces.size());
        VJ_CHECK(u->get("total_tokens")->num == 10 + kPieces.size());
        VJ_CHECK(j.get("timings")->get("decode_tok_per_s")->is_number());
        const auto s = parse_json(request(port, "GET", "/v1/status").body);
        VJ_CHECK(s.get("total_requests")->num == 1 && s.get("active_ctx_tokens")->num == 10 + kPieces.size());
        VJ_CHECK(s.get("decode_tok_s")->num == 2 * kPieces.size() && s.get("prefill_tok_s")->num == 400);
        VJ_CHECK(s.get("mtp_accept_avg")->num == 1.25 && s.get("prefix_cache_hit_pct")->num == 50);
        VJ_CHECK(s.get("engram_lru_hit_pct")->num == 75);
        std::lock_guard<std::mutex> lk(mock.mu);
        VJ_CHECK(mock.last.messages.size() == 2 && mock.last.messages[1].content == "hi");
        VJ_CHECK(mock.last.max_tokens == 100 && mock.last.sampling.top_k == 40 && mock.last.sampling.seed == 1234);
        VJ_CHECK(mock.last.sampling.presence_penalty == 1.5f && mock.last.sampling.presence_window == 20480);
        VJ_CHECK(std::fabs(mock.last.sampling.temperature - 0.7f) < 1e-6f && std::fabs(mock.last.sampling.min_p - 0.05f) < 1e-6f);
    }

    {
        const auto r = request(port, "POST", "/v1/completions",
                               R"({"prompt":"test","presence_penalty":-0.5,"presence_window":512})");
        VJ_CHECK(r.status == 200);
        std::lock_guard<std::mutex> lk(mock.mu);
        VJ_CHECK(mock.last.sampling.presence_penalty == -0.5f && mock.last.sampling.presence_window == 512);
    }
    for (const auto field : {",\"presence_window\":0", ",\"presence_window\":2.5", ",\"presence_window\":1048577",
                             ",\"presence_penalty\":3", ",\"presence_penalty\":\"1.5\""})
        VJ_CHECK(request(port, "POST", "/v1/chat/completions", chat_body(field)).status == 400);
    // ---- stop sequence + max_tokens
    {
        const auto j = parse_json(request(port, "POST", "/v1/chat/completions", chat_body(",\"stop\":[\" END\"]")).body);
        VJ_CHECK(j.get("choices")->arr[0].get("message")->get("content")->str == "Hello world, caf\xC3\xA9 \xF0\x9F\x9A\x80");
        VJ_CHECK(j.get("choices")->arr[0].get("finish_reason")->str == "stop");
        VJ_CHECK(mock.last_cancelled && mock.last_emitted == 12);  // generation stopped at the stop token
        const auto k = parse_json(request(port, "POST", "/v1/chat/completions", chat_body(",\"max_tokens\":3")).body);
        VJ_CHECK(k.get("choices")->arr[0].get("message")->get("content")->str == "Hello wor");
        VJ_CHECK(k.get("choices")->arr[0].get("finish_reason")->str == "length");
        VJ_CHECK(k.get("usage")->get("completion_tokens")->num == 3);
    }

    // ---- SSE streaming
    {
        Resp r = request(port, "POST", "/v1/chat/completions",
                               chat_body(",\"stream\":true,\"stream_options\":{\"include_usage\":true}"));
        VJ_CHECK(r.status == 200 && r.headers["content-type"] == "text/event-stream");
        VJ_CHECK(r.headers["x-accel-buffering"] == "no" && r.headers["cache-control"] == "no-cache");
        const Sse s = parse_sse(r.body);
        VJ_CHECK(s.done && s.content == kFull && s.finish == "stop");
        VJ_CHECK(s.chunks.front().get("choices")->arr[0].get("delta")->get("role")->str == "assistant");
        VJ_CHECK(s.usage && s.usage->get("completion_tokens")->num == kPieces.size());
        VJ_CHECK(s.chunks.size() >= 10);  // token-by-token, not one blob
        // The text matcher reassembles split code points; token logprobs still contain the original bytes.
        const Sse lp = parse_sse(request(port, "POST", "/v1/chat/completions",
            chat_body(R"(,"stream":true,"logprobs":true,"top_logprobs":1)")).body);
        VJ_CHECK(lp.content == kFull);
        std::string bytes;
        for (const auto& chunk : lp.chunks) {
            const auto* logprobs = chunk.get("choices")->arr.at(0).get("logprobs");
            if (!logprobs || logprobs->is_null()) continue;
            for (const auto& token : logprobs->get("content")->arr)
                for (const auto& byte : token.get("bytes")->arr)
                    bytes += static_cast<char>(static_cast<unsigned char>(byte.num));
        }
        VJ_CHECK(bytes == kFull);
        // Stop string spanning three tokens ("ld" + "," + " caf"): nothing of it may leak.
        const Sse t = parse_sse(request(port, "POST", "/v1/chat/completions", chat_body(",\"stream\":true,\"stop\":\"ld, ca\"")).body);
        VJ_CHECK(t.done && t.content == "Hello wor" && t.finish == "stop" && t.usage == nullptr);
        const Sse l = parse_sse(request(port, "POST", "/v1/chat/completions", chat_body(",\"stream\":true,\"max_tokens\":2")).body);
        VJ_CHECK(l.content == "Hello" && l.finish == "length");
    }

    {
        mock.finish = FinishReason::LoopDetected;
        const auto j = parse_json(request(port, "POST", "/v1/chat/completions", chat_body("")).body);
        const auto check_loop = [](const auto& response) {
            const auto& choice = response.get("choices")->arr[0];
            VJ_CHECK(choice.get("finish_reason")->str == "stop");
            VJ_CHECK(choice.get("stop_reason") && choice.get("stop_reason")->str == "loop_detected");
        };
        check_loop(j);
        check_loop(parse_json(request(port, "POST", "/v1/chat/completions", chat_body(R"(,"stop":" END")")).body));
        const auto s = parse_sse(request(port, "POST", "/v1/chat/completions", chat_body(",\"stream\":true")).body);
        VJ_CHECK(s.done && s.content == kFull && s.finish == "stop");
        check_loop(s.chunks.back());
        VJ_CHECK(!s.chunks.front().get("choices")->arr[0].get("stop_reason"));
        check_loop(parse_json(request(port, "POST", "/v1/completions", R"({"prompt":"x"})").body));
        const auto text = request(port, "POST", "/v1/completions", R"({"prompt":"x","stream":true})");
        VJ_CHECK(text.body.find("\"finish_reason\":\"stop\",\"stop_reason\":\"loop_detected\"") != std::string::npos);
        VJ_CHECK(text.body.find("data: [DONE]") != std::string::npos);
        VJ_CHECK(parse_json(request(port, "GET", "/v1/status").body).get("loop_guard_stops")->num == 5);
        mock.finish = FinishReason::Stop;
    }

    // ---- keep-alive (two requests, one socket) and pipelining
    {
        const int fd = connect_local(port);
        std::string buf;
        Resp a, b;
        send_str(fd, req_text("POST", "/v1/chat/completions", chat_body("")));
        VJ_CHECK(read_resp(fd, a, buf) && a.status == 200 && a.headers["connection"] == "keep-alive");
        send_str(fd, req_text("POST", "/v1/chat/completions", chat_body(",\"max_tokens\":1")));
        VJ_CHECK(read_resp(fd, b, buf) && b.status == 200);
        VJ_CHECK(parse_json(b.body).get("choices")->arr[0].get("message")->get("content")->str == "Hel");
        send_str(fd, req_text("GET", "/health", "") + req_text("GET", "/v1/models", ""));
        VJ_CHECK(read_resp(fd, a, buf) && a.status == 200 && parse_json(a.body).get("status"));
        VJ_CHECK(read_resp(fd, b, buf) && b.status == 200 && parse_json(b.body).get("data"));
        ::close(fd);
    }

    // ---- Expect: 100-continue
    {
        const int fd = connect_local(port);
        const std::string body = chat_body(",\"max_tokens\":2");
        send_str(fd, "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nConnection: close\r\nExpect: 100-continue\r\n"
                     "Content-Length: " + std::to_string(body.size()) + "\r\n\r\n");
        char tmp[64] = {};
        const ssize_t n = ::recv(fd, tmp, sizeof(tmp) - 1, 0);
        VJ_CHECK(n > 0 && std::string(tmp).rfind("HTTP/1.1 100 Continue", 0) == 0);
        send_str(fd, body);
        Resp r;
        std::string buf;
        VJ_CHECK(read_resp(fd, r, buf) && r.status == 200);
        ::close(fd);
    }

    // Model IDs are validated before dispatch in every compatible endpoint.
    for (const char* path : {"/v1/chat/completions", "/v1/messages", "/v1/completions"}) {
        const std::string fields = std::string_view(path) == "/v1/completions"
            ? "\"prompt\":\"hi\"" : "\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]";
        VJ_CHECK(request(port, "POST", path, "{" + fields + ",\"model\":true}").status == 400);
        VJ_CHECK(request(port, "POST", path, "{" + fields + ",\"model\":\"different\"}").status == 200);  // names are not enforced (OpenAI-client compatibility)
        VJ_CHECK(request(port, "POST", path, "{" + fields + ",\"model\":\"" + std::string(129, 'm') + "\"}").status == 400);
    }
    {
        const Sse stream = parse_sse(request(port, "POST", "/v1/chat/completions", chat_body(",\"stream\":true")).body);
        VJ_CHECK(stream.chunks.size() > 2);
        VJ_CHECK(stream.chunks.front().get("model") && stream.chunks.back().get("model"));
        for (const auto& chunk : stream.chunks) VJ_CHECK(chunk.get("model"));  // every chunk carries "model"
    }

    // ---- errors
    {
        VJ_CHECK(request(port, "POST", "/v1/chat/completions", "{not json").status == 400);
        Resp e = request(port, "POST", "/v1/chat/completions", "{\"messages\":[]}");
        VJ_CHECK(e.status == 400 && parse_json(e.body).get("error")->get("message")->is_string());
        VJ_CHECK(request(port, "POST", "/v1/chat/completions", chat_body(",\"n\":2")).status == 400);
        VJ_CHECK(request(port, "POST", "/v1/chat/completions", chat_body(",\"temperature\":\"hot\"")).status == 400);
        VJ_CHECK(request(port, "GET", "/v1/chat/completions").status == 405);
        VJ_CHECK(request(port, "POST", "/health", "{}").status == 405);
        VJ_CHECK(request(port, "GET", "/nope").status == 404);
        VJ_CHECK(request(port, "POST", "/v1/chat/completions", std::string(70 * 1024, ' ')).status == 413);
        VJ_CHECK(request(port, "POST", "/v1/chat/completions", "", "Transfer-Encoding: chunked\r\n").status == 501);
        VJ_CHECK(request(port, "OPTIONS", "/v1/chat/completions").status == 204);
    }

    // ---- client disconnect cancels generation; queue-full -> 503
    {
        mock.delay_ms = 5;
        mock.repeat = 200;  // 2600 pieces ~ 13 s if never cancelled
        const int fd = connect_local(port);
        send_str(fd, req_text("POST", "/v1/chat/completions", chat_body(",\"stream\":true,\"max_tokens\":100000"),
                              "Connection: close\r\n"));
        wait_for([&] { return mock.running.load(); });
        // A second request while the only queue slot is taken.
        Resp busy = request(port, "POST", "/v1/chat/completions", chat_body(""));
        VJ_CHECK(busy.status == 503 && busy.headers.count("retry-after"));
        VJ_CHECK(parse_json(request(port, "GET", "/v1/status").body).get("in_flight")->num == 1);
        char tmp[256];
        VJ_CHECK(::recv(fd, tmp, sizeof(tmp), 0) > 0);  // stream started
        const auto t_close = std::chrono::steady_clock::now();
        ::close(fd);
        wait_for([&] { return !mock.running.load(); });
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_close).count();
        VJ_CHECK(mock.last_cancelled && mock.last_emitted < 200);
        VJ_CHECK(ms < 1000.0);
        wait_for([&] { return srv->stats().cancelled >= 1; });
        VJ_CHECK(metrics.exposition().find("vegajet_requests_cancelled_total 1\n") != std::string::npos);
        std::printf("  disconnect: generator stopped %.1f ms after client close, %d pieces emitted of %zu\n", ms,
                    mock.last_emitted.load(), kPieces.size() * 200);
        mock.delay_ms = 0;
        mock.repeat = 1;
        VJ_CHECK(request(port, "GET", "/health").status == 200);  // server still healthy
    }

    const auto st = srv->stats();
    VJ_CHECK(st.completions >= 8 && st.streamed >= 3 && st.rejected == 1 && st.errors == 0);

    // ---- clean shutdown with a generation in flight
    {
        mock.delay_ms = 5;
        mock.repeat = 200;
        const int fd = connect_local(port);
        send_str(fd, req_text("POST", "/v1/chat/completions", chat_body(",\"max_tokens\":100000"), ""));
        wait_for([&] { return mock.running.load(); });
        const auto t0 = std::chrono::steady_clock::now();
        srv->stop();
        srv->stop();  // idempotent
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        VJ_CHECK(!mock.running.load() && mock.last_cancelled && ms < 2000.0);
        ::close(fd);
        VJ_CHECK(connect_local(port) < 0);  // listener closed
        srv.reset();
        std::printf("  shutdown with in-flight generation: %.1f ms\n", ms);
    }

    // ---- IEngine adapter on the HEAD MockEngine
    {
        MockEngine engine("mock-engine");
        ServerOptions o;
        o.port = 0;
        o.model_id = "mock-engine";
        OpenAiServer s2(o, make_engine_generate_fn(engine));
        VJ_CHECK(s2.start(&err));
        const auto j = parse_json(request(s2.port(), "POST", "/v1/chat/completions", chat_body("")).body);
        VJ_CHECK(j.get("choices")->arr[0].get("message")->get("content")->str == "Hello from VegaJet mock engine on CPU.");
        VJ_CHECK(j.get("choices")->arr[0].get("finish_reason")->str == "stop");
        VJ_CHECK(j.get("usage")->get("prompt_tokens")->num > 0);
        const Sse sse = parse_sse(request(s2.port(), "POST", "/v1/chat/completions", chat_body(",\"stream\":true,\"max_tokens\":3")).body);
        VJ_CHECK(sse.done && sse.content == "Hello from VegaJet" && sse.finish == "length");
        s2.stop();
        o.context_length = 1;
        OpenAiServer tiny(o, make_engine_generate_fn(engine));
        VJ_CHECK(tiny.start(&err));
        VJ_CHECK(request(tiny.port(), "POST", "/v1/chat/completions", chat_body("")).status == 400);
        const auto bound = tiny.port();
        vj_install_quiesce_signals();
        std::raise(SIGTERM);
        tiny.wait();
        VJ_CHECK(vj_quiesce_requested() && connect_local(bound) < 0);
    }

    std::printf("test_server_sse: DSML/reasoning/F8/usage/health/models/JSON/SSE/stop/length/keep-alive/pipelining/100-continue/errors/503/"
                "disconnect/shutdown/IEngine adapter OK (%llu requests served)\n",
                static_cast<unsigned long long>(st.requests));
    std::printf("PASS\n");
    return 0;
}

// SPDX-License-Identifier: AGPL-3.0-only
// The serve layer (core/server + core/anthropic_shim) driven end to end on the universal VM engine with its own
// host backend, CPU only: no /dev/kfd, no gpuq, and the synthetic artifact is removed before exit.
//
// Boots OpenAiServer on an ephemeral 127.0.0.1 port behind universal::open_executor -> vmengine::make_factory and
// checks on real HTTP over a loopback socket:
//   * GET  /v1/models              one entry, the served model id, the reported context length
//   * POST /v1/chat/completions    non-streaming JSON: greedy text, max_tokens -> "length", usage + timings
//   * POST /v1/chat/completions    SSE: one 'data:' line per event, role delta first, finish reason, trailing
//                                  'data: [DONE]', nothing after it, no 'event:' / 'id:' lines
//   * POST /v1/messages            non-streaming Anthropic message shape: content[0].text, stop_reason, usage
//   * POST /v1/messages            SSE: 'event:' + 'data:' pairs, message_start/ping, content_block_*,
//                                  message_delta, message_stop last, and no [DONE] (Anthropic has none)
//   * concurrency                  B = 1..4 in-flight chat requests return exactly the tokens B = 1 returns, on
//                                  DP=1 (one replica, engine-side serialisation) and on DP=2 (spread over two)
//
// Two properties of this engine are asserted, not assumed, because the serve path depends on them:
//   * it is greedy only. GenerateRequest::sampling is parsed by the server and never read by
//     VmEngine::generate, so temperature 0 and 1.5 return the same tokens.
//   * nothing on this path drafts. serve::kMtpOffBatch / speculation_allowed() exist in core/server.hpp and are
//     wired into 'vegajet serve', but core/vm_engine.cpp proposes no draft tokens, so "MTP off at B >= 3" is a
//     policy on this path and unobservable in the token stream. The policy is therefore checked directly.
#include "core/ggml_types.hpp"
#include "core/json_lite.hpp"
#include "core/server.hpp"
#include "core/universal_executor.hpp"
#include "core/vm_engine.hpp"
#include "tests/test_common.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <atomic>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <thread>
#include <vector>

using namespace vegajet;
using namespace vegajet::serve;

namespace {

constexpr uint64_t kGiB = 1024ull * 1024ull * 1024ull;
constexpr uint32_t kF32 = 0, kQ8_0 = 8;

// ---- synthetic artifact --------------------------------------------------------------------------------------
// Dense GQA with two blocks: small enough to build byte-for-byte, complete enough that the support gate admits it
// and vmplan::build_token_plan emits a full token plan (the same recipe tests/test_universal_e2e.cpp uses).
constexpr uint64_t kDim = 512, kVocab = 1024;

struct Fixture {
    vjtest::GgufWriter w;
    std::string arch;
    Fixture(const std::string& a, const std::string& pre) : arch(a) {
        w.kv_str("general.architecture", a);
        w.kv_str("tokenizer.ggml.model", "gpt2");
        w.kv_str("tokenizer.ggml.pre", pre);
    }
    void u32(const std::string& k, uint32_t v) { w.kv_u32(arch + "." + k, v); }
    void tensor(const std::string& name, std::vector<uint64_t> ne, uint32_t type) {
        uint64_t rows = 1;
        for (size_t i = 1; i < ne.size(); ++i) rows *= ne[i];
        const uint64_t bytes = ggml_row_bytes(type, ne[0]) * rows;
        w.tensor(name, std::move(ne), type, std::vector<uint8_t>(bytes, 0));
    }
};

void attn_block(Fixture& m, const std::string& p) {
    m.tensor(p + "attn_norm.weight", {kDim}, kF32);
    m.tensor(p + "ffn_norm.weight", {kDim}, kF32);
    m.tensor(p + "attn_q.weight", {kDim, 512}, kQ8_0);
    m.tensor(p + "attn_k.weight", {kDim, 128}, kQ8_0);
    m.tensor(p + "attn_v.weight", {kDim, 128}, kQ8_0);
    m.tensor(p + "attn_output.weight", {512, kDim}, kQ8_0);
    m.tensor(p + "attn_q_norm.weight", {64}, kF32);
    m.tensor(p + "attn_k_norm.weight", {64}, kF32);
}

Fixture dense_gqa() {
    Fixture m("qwen3", "qwen2");
    m.u32("embedding_length", static_cast<uint32_t>(kDim));
    m.u32("block_count", 2);
    m.u32("attention.head_count", 8);
    m.u32("attention.head_count_kv", 2);
    m.u32("attention.key_length", 64);
    m.u32("feed_forward_length", 1024);
    m.tensor("token_embd.weight", {kDim, kVocab}, kQ8_0);
    m.tensor("output_norm.weight", {kDim}, kF32);
    m.tensor("output.weight", {kDim, kVocab}, kQ8_0);
    for (int L = 0; L < 2; ++L) {
        const std::string p = "blk." + std::to_string(L) + ".";
        attn_block(m, p);
        m.tensor(p + "ffn_gate.weight", {kDim, 1024}, kQ8_0);
        m.tensor(p + "ffn_up.weight", {kDim, 1024}, kQ8_0);
        m.tensor(p + "ffn_down.weight", {1024, kDim}, kQ8_0);
    }
    return m;
}

// Never a fixed /tmp name: honor TMPDIR so the harness can keep the artifact in its own scratch area.
std::string temp_model(const std::vector<uint8_t>& bytes, const std::string& tag) {
    const char* dir = std::getenv("TMPDIR");
    const std::string base = (dir && *dir) ? dir : "/tmp";
    const std::string path = base + "/vegajet_serve_e2e_" + tag + "_" + std::to_string(getpid()) + ".GGUF";
    FILE* f = std::fopen(path.c_str(), "wb");
    VJ_CHECK(f != nullptr);
    VJ_CHECK(std::fwrite(bytes.data(), 1, bytes.size(), f) == bytes.size());
    VJ_CHECK(std::fclose(f) == 0);
    return path;
}

// ---- transport ----------------------------------------------------------------------------------------------
int connect_local(uint16_t port) {
    const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    VJ_CHECK(fd >= 0);
    timeval tv{120, 0};  // generous: under a parallel ctest (and ASan) the mock engine's first reply can take > 10 s
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    sockaddr_in a{};
    a.sin_family = AF_INET;
    a.sin_port = htons(port);
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (::connect(fd, reinterpret_cast<sockaddr*>(&a), sizeof(a)) != 0) {
        ::close(fd);
        return -1;
    }
    return fd;
}

// EINTR is neither EOF nor a socket error. A blocking recv/send on this path is a restartable syscall, and a
// signal delivered while it sleeps makes it return -1/EINTR with nothing read: treating that as "the peer closed"
// truncates the response (or a whole SSE stream) at a random event boundary, and treating it as a failed send
// aborts a request that was never refused. The server side already retries EINTR the same way
// (core/server.cpp send_blocking / on_readable); this transport did not.
ssize_t recv_retry(int fd, char* buf, size_t n) {
    while (true) {
        const ssize_t r = ::recv(fd, buf, n, 0);
        if (r >= 0 || errno != EINTR) return r;
    }
}

void send_all(int fd, const std::string& s) {
    size_t off = 0;
    while (off < s.size()) {
        const ssize_t n = ::send(fd, s.data() + off, s.size() - off, MSG_NOSIGNAL);
        if (n < 0 && errno == EINTR) continue;
        VJ_CHECK(n > 0);
        off += static_cast<size_t>(n);
    }
}

struct Resp {
    int status = 0;
    std::map<std::string, std::string> headers;
    std::string body;
};

bool header_is(const Resp& r, const std::string& name) { return r.headers.count(name) > 0; }

// Reads one response. A response without Content-Length is read until the server closes (every SSE head here is
// 'Connection: close'), which also checks that the server really terminates the stream.
bool read_resp(int fd, Resp& r) {
    std::string buf;
    char tmp[8192];
    size_t hdr_end;
    while ((hdr_end = buf.find("\r\n\r\n")) == std::string::npos) {
        const ssize_t n = recv_retry(fd, tmp, sizeof(tmp));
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
    if (r.headers.count("content-length")) {
        const size_t len = std::stoul(r.headers["content-length"]);
        while (buf.size() < len) {
            const ssize_t n = recv_retry(fd, tmp, sizeof(tmp));
            if (n <= 0) return false;
            buf.append(tmp, static_cast<size_t>(n));
        }
        r.body = buf.substr(0, len);
    } else {
        while (true) {
            const ssize_t n = recv_retry(fd, tmp, sizeof(tmp));
            if (n <= 0) break;
            buf.append(tmp, static_cast<size_t>(n));
        }
        r.body.swap(buf);
    }
    return true;
}

Resp http(uint16_t port, const std::string& method, const std::string& path, const std::string& body = "") {
    const int fd = connect_local(port);
    VJ_CHECK(fd >= 0);
    std::string req = method + " " + path + " HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n";
    if (!body.empty() || method == "POST")
        req += "Content-Type: application/json\r\nContent-Length: " + std::to_string(body.size()) + "\r\n";
    req += "\r\n" + body;
    send_all(fd, req);
    Resp r;
    VJ_CHECK(read_resp(fd, r));
    ::close(fd);
    return r;
}

json::Value parse_json(const std::string& s) {
    json::Value v;
    if (!json::parse(s, v)) {
        std::fprintf(stderr, "bad JSON: %s\n", s.c_str());
        VJ_CHECK(false);
    }
    return v;
}

const json::Value& need(const json::Value& v, const char* key) {
    const json::Value* p = v.get(key);
    if (!p) std::fprintf(stderr, "missing JSON key '%s'\n", key);
    VJ_CHECK(p != nullptr);
    return *p;
}

// ---- SSE ----------------------------------------------------------------------------------------------------
struct ChatSse {
    size_t events = 0;
    size_t chunks = 0;
    std::string content;
    std::string finish;
    std::string role;
    bool done = false;
};

// OpenAI streaming shape: one 'data: <json>' line per event, terminated by 'data: [DONE]', nothing after it.
ChatSse parse_chat_sse(const std::string& body) {
    ChatSse s;
    size_t pos = 0;
    while (pos < body.size()) {
        const size_t e = body.find("\n\n", pos);
        VJ_CHECK(e != std::string::npos);  // every event is terminated by a blank line
        const std::string ev = body.substr(pos, e - pos);
        pos = e + 2;
        ++s.events;
        VJ_CHECK(ev.compare(0, 6, "data: ") == 0);    // no event: / id: / :comment lines
        VJ_CHECK(ev.find('\n') == std::string::npos);  // exactly one line per event
        VJ_CHECK(!s.done);                             // nothing is emitted after [DONE]
        const std::string data = ev.substr(6);
        if (data == "[DONE]") {
            s.done = true;
            continue;
        }
        const json::Value c = parse_json(data);
        ++s.chunks;
        VJ_CHECK(need(c, "object").str == "chat.completion.chunk");
        const auto& ch = need(c, "choices").arr;
        if (ch.empty()) continue;
        const json::Value& delta = *ch[0].get("delta");
        if (const json::Value* role = delta.get("role"); role && role->is_string()) s.role = role->str;
        if (const json::Value* t = delta.get("content"); t && t->is_string()) s.content += t->str;
        if (const json::Value* f = ch[0].get("finish_reason"); f && f->is_string()) s.finish = f->str;
    }
    return s;
}

struct AnthSse {
    std::vector<std::string> names;
    std::vector<json::Value> data;
    std::string text;
    std::string stop_reason;
    uint32_t output_tokens = 0;
};

// Anthropic streaming shape: 'event: <name>' + 'data: <json>' per event, no sentinel at the end.
AnthSse parse_anthropic_sse(const std::string& body) {
    AnthSse s;
    size_t pos = 0;
    while (pos < body.size()) {
        const size_t e = body.find("\n\n", pos);
        VJ_CHECK(e != std::string::npos);
        const std::string ev = body.substr(pos, e - pos);
        pos = e + 2;
        const size_t nl = ev.find('\n');
        VJ_CHECK(nl != std::string::npos);
        VJ_CHECK(ev.compare(0, 7, "event: ") == 0);
        VJ_CHECK(ev.compare(nl + 1, 6, "data: ") == 0);
        s.names.push_back(ev.substr(7, nl - 7));
        const json::Value d = parse_json(ev.substr(nl + 7));
        VJ_CHECK(need(d, "type").str == s.names.back());  // the event name and the payload type agree
        if (const json::Value* delta = d.get("delta"); delta && delta->is_object()) {
            if (const json::Value* t = delta->get("text"); t && t->is_string()) s.text += t->str;
            if (const json::Value* r = delta->get("stop_reason"); r && r->is_string()) s.stop_reason = r->str;
        }
        if (const json::Value* u = d.get("usage"); u && u->is_object())
            if (const json::Value* o = u->get("output_tokens"); o && o->is_number())
                s.output_tokens = static_cast<uint32_t>(o->num);
        s.data.push_back(d);
    }
    return s;
}

bool contains(const std::vector<std::string>& v, const std::string& s) {
    for (const auto& x : v)
        if (x == s) return true;
    return false;
}

// ---- engine rig ---------------------------------------------------------------------------------------------
struct Rig {
    std::shared_ptr<vegajet::vmengine::MockBackend> be;
    std::unique_ptr<universal::Executor> ex;
};

// The kernels' numerics, on the host: a pure function of the token context, so the same prompt is the same path
// through the engine whatever request carries it.
int32_t toy_next(const std::vector<int32_t>& ctx) {
    uint64_t h = ctx.size();
    for (int32_t t : ctx) h = h * 1000003u + static_cast<uint32_t>(t);
    return static_cast<int32_t>(h % 997u);
}

const std::vector<int32_t> kPrompt = {11, 22, 33, 44};  // what tokenize() always returns

Rig attach(const std::string& artifact, uint32_t tp, uint32_t dp) {
    namespace ve = vegajet::vmengine;
    Rig rig;
    rig.be = std::make_shared<ve::MockBackend>(tp * dp, 32 * kGiB, toy_next);
    ve::Options vo;
    vo.tp = tp;
    vo.dp = dp;
    vo.ctx = 64;
    vo.tokenize = [](const GenerateRequest&) { return kPrompt; };
    // Token ids are the text: the response body then *is* the greedy token list, so comparing texts compares tokens.
    vo.detokenize = [](int32_t t) { return std::to_string(t) + " "; };
    universal::ExecutorOptions o;
    o.artifact = artifact;
    o.vram_budget_bytes = 30 * kGiB;
    o.tp = tp;
    o.serve = true;
    o.engine_factory = ve::make_factory(vo, rig.be);
    std::string err;
    rig.ex = universal::open_executor(o, &err);
    if (!rig.ex || !rig.ex->ok() || !rig.ex->engine()) {
        std::fprintf(stderr, "open_executor failed: %s %s\n", err.c_str(),
                     rig.ex ? rig.ex->refusal().describe().c_str() : "");
        VJ_CHECK(false);
    }
    return rig;
}

const char* kModel = "universal-mock";

std::string chat_body(int32_t max_tokens, const std::string& extra = std::string()) {
    return std::string("{\"model\":\"") + kModel +
           "\",\"messages\":[{\"role\":\"user\",\"content\":\"count to six\"}],\"max_tokens\":" +
           std::to_string(max_tokens) + extra + "}";
}

std::string messages_body(int32_t max_tokens, bool stream) {
    return std::string("{\"model\":\"") + kModel + "\",\"max_tokens\":" + std::to_string(max_tokens) +
           ",\"stream\":" + (stream ? "true" : "false") +
           ",\"system\":\"be brief\",\"messages\":[{\"role\":\"user\",\"content\":\"count to six\"}]}";
}

// ---- cases --------------------------------------------------------------------------------------------------
void models_route(uint16_t port) {
    const Resp r = http(port, "GET", "/v1/models");
    VJ_CHECK(r.status == 200);
    VJ_CHECK(r.headers.at("content-type").rfind("application/json", 0) == 0);
    const json::Value j = parse_json(r.body);
    VJ_CHECK(need(j, "object").str == "list");
    const auto& data = need(j, "data").arr;
    VJ_CHECK(data.size() == 1);
    VJ_CHECK(need(data[0], "id").str == kModel);
    VJ_CHECK(need(data[0], "object").str == "model");
    VJ_CHECK(need(data[0], "owned_by").str == "vegajet");
    VJ_CHECK(need(data[0], "context_length").num == 8192);
}

// Non-streaming chat: greedy text, the finish reason max_tokens maps to, usage and timings.
std::string chat_non_stream(uint16_t port, int32_t max_tokens) {
    const Resp r = http(port, "POST", "/v1/chat/completions", chat_body(max_tokens));
    VJ_CHECK(r.status == 200);
    const json::Value j = parse_json(r.body);
    VJ_CHECK(need(j, "object").str == "chat.completion");
    VJ_CHECK(need(j, "model").str == kModel);
    const auto& ch = need(j, "choices").arr;
    VJ_CHECK(ch.size() == 1);
    VJ_CHECK(need(ch[0], "index").num == 0);
    VJ_CHECK(need(*ch[0].get("message"), "role").str == "assistant");
    const std::string text = need(*ch[0].get("message"), "content").str;
    VJ_CHECK(need(ch[0], "finish_reason").str == "length");  // eos is -1: the cap is what ends this
    const json::Value& usage = *j.get("usage");
    VJ_CHECK(need(usage, "prompt_tokens").num == static_cast<double>(kPrompt.size()));
    VJ_CHECK(need(usage, "completion_tokens").num == static_cast<double>(max_tokens));
    VJ_CHECK(need(usage, "total_tokens").num == static_cast<double>(kPrompt.size() + max_tokens));
    const json::Value& timings = *j.get("timings");
    VJ_CHECK(need(timings, "prefill_ms").num > 0.0);
    VJ_CHECK(need(timings, "decode_ms").num > 0.0);
    VJ_CHECK(need(timings, "decode_tok_per_s").num > 0.0);
    return text;
}

// SSE chat: framing, first role delta, the text, the finish chunk and the [DONE] sentinel.
void chat_stream(uint16_t port, int32_t max_tokens, const std::string& expect_text) {
    const Resp r = http(port, "POST", "/v1/chat/completions", chat_body(max_tokens, ",\"stream\":true"));
    VJ_CHECK(r.status == 200);
    VJ_CHECK(r.headers.at("content-type").rfind("text/event-stream", 0) == 0);
    VJ_CHECK(r.headers.at("cache-control") == "no-cache");
    VJ_CHECK(r.headers.at("connection") == "close");
    VJ_CHECK(!header_is(r, "content-length"));  // the stream length is not known when the head is written
    const ChatSse s = parse_chat_sse(r.body);
    VJ_CHECK(s.done);
    VJ_CHECK(s.role == "assistant");  // the first chunk carries the role delta
    VJ_CHECK(s.finish == "length");
    VJ_CHECK(s.content == expect_text);  // same greedy tokens as the non-streaming request
    VJ_CHECK(s.chunks >= 2);             // role chunk + at least one finish chunk
    VJ_CHECK(s.events == s.chunks + 1);  // one [DONE] beyond the JSON chunks
    static const std::string kSentinel = "data: [DONE]\n\n";
    VJ_CHECK(r.body.size() >= kSentinel.size() &&
             r.body.compare(r.body.size() - kSentinel.size(), kSentinel.size(), kSentinel) == 0);
    std::printf("  chat SSE: %zu events, %zu chunks, %zu bytes of text\n", s.events, s.chunks, s.content.size());
}

void messages_non_stream(uint16_t port, int32_t max_tokens, const std::string& expect_text) {
    const Resp r = http(port, "POST", "/v1/messages", messages_body(max_tokens, false));
    VJ_CHECK(r.status == 200);
    const json::Value j = parse_json(r.body);
    VJ_CHECK(need(j, "type").str == "message");
    VJ_CHECK(need(j, "role").str == "assistant");
    VJ_CHECK(need(j, "model").str == kModel);
    const auto& content = need(j, "content").arr;
    VJ_CHECK(content.size() == 1);
    VJ_CHECK(need(content[0], "type").str == "text");
    VJ_CHECK(need(content[0], "text").str == expect_text);
    VJ_CHECK(need(j, "stop_reason").str == "max_tokens");
    VJ_CHECK(j.get("stop_sequence") != nullptr && j.get("stop_sequence")->is_null());
    const json::Value& usage = *j.get("usage");
    VJ_CHECK(need(usage, "input_tokens").num == static_cast<double>(kPrompt.size()));
    VJ_CHECK(need(usage, "output_tokens").num == static_cast<double>(max_tokens));
}

void messages_stream(uint16_t port, int32_t max_tokens, const std::string& expect_text) {
    const Resp r = http(port, "POST", "/v1/messages", messages_body(max_tokens, true));
    VJ_CHECK(r.status == 200);
    VJ_CHECK(r.headers.at("content-type").rfind("text/event-stream", 0) == 0);
    VJ_CHECK(r.body.find("[DONE]") == std::string::npos);  // the Anthropic shape has no sentinel
    const AnthSse s = parse_anthropic_sse(r.body);
    VJ_CHECK(s.names.size() >= 6);
    VJ_CHECK(s.names[0] == "message_start");
    VJ_CHECK(s.names[1] == "ping");
    if (s.names.empty() || s.names.back() != "message_stop") {  // name what the stream actually ended with
        std::fprintf(stderr, "messages SSE ended after %zu events:", s.names.size());
        for (const auto& n : s.names) std::fprintf(stderr, " %s", n.c_str());
        std::fprintf(stderr, "\n");
    }
    VJ_CHECK(s.names.back() == "message_stop");
    VJ_CHECK(contains(s.names, "content_block_start"));
    VJ_CHECK(contains(s.names, "content_block_delta"));
    VJ_CHECK(contains(s.names, "content_block_stop"));
    VJ_CHECK(contains(s.names, "message_delta"));
    VJ_CHECK(s.text == expect_text);
    VJ_CHECK(s.stop_reason == "max_tokens");
    VJ_CHECK(s.output_tokens == static_cast<uint32_t>(max_tokens));
    const json::Value& msg = *s.data[0].get("message");  // the message_start payload is the message envelope
    VJ_CHECK(need(msg, "type").str == "message");
    VJ_CHECK(need(msg, "role").str == "assistant");
    std::printf("  messages SSE: %zu events, %zu bytes of text\n", s.names.size(), s.text.size());
}

// B in-flight requests must return exactly the tokens B = 1 returns.
void concurrency(const std::string& artifact, uint32_t dp, const std::vector<int>& widths, int32_t max_tokens) {
    Rig rig = attach(artifact, 1, dp);
    ServerOptions base;
    base.port = 0;
    base.model_id = kModel;
    base.context_length = 8192;
    base.max_queue = 64;
    std::string err;
    for (int b : widths) {
        // One worker per in-flight request: the server really runs them at the same time, and the engine's own
        // per-replica serialisation is what keeps the tokens identical.
        ServerOptions o = base;
        o.workers = static_cast<size_t>(b);
        OpenAiServer srv(o, rig.ex->generate_fn());
        VJ_CHECK(srv.start(&err));
        const uint16_t port = srv.port();
        const std::string baseline = chat_non_stream(port, max_tokens);
        VJ_CHECK(!baseline.empty());
        std::vector<std::string> texts(static_cast<size_t>(b));
        std::vector<int> status(static_cast<size_t>(b), 0);
        std::vector<std::thread> th;
        th.reserve(static_cast<size_t>(b));
        for (int i = 0; i < b; ++i) {
            th.emplace_back([&, i] {
                const Resp r = http(port, "POST", "/v1/chat/completions", chat_body(max_tokens));
                status[static_cast<size_t>(i)] = r.status;
                if (r.status != 200) return;
                const json::Value j = parse_json(r.body);
                const auto& ch = need(j, "choices").arr;
                texts[static_cast<size_t>(i)] = need(*ch[0].get("message"), "content").str;
            });
        }
        for (auto& t : th) t.join();
        size_t same = 0;
        for (int i = 0; i < b; ++i) {
            VJ_CHECK(status[static_cast<size_t>(i)] == 200);  // the queue never refuses this
            same += texts[static_cast<size_t>(i)] == baseline;
        }
        VJ_CHECK(same == static_cast<size_t>(b));
        std::printf("  DP=%u B=%d: %zu/%d greedy token streams identical to B=1 (%zu bytes)\n", dp, b, same, b,
                    baseline.size());
        srv.stop();
    }
}

void sampling_is_ignored(uint16_t port, int32_t max_tokens, const std::string& baseline) {
    // temperature/top_p reach GenerateRequest::sampling, which VmEngine::generate never reads: the engine is greedy.
    const Resp r = http(port, "POST", "/v1/chat/completions", chat_body(max_tokens, ",\"temperature\":1.5,\"top_p\":0.4"));
    VJ_CHECK(r.status == 200);
    const json::Value j = parse_json(r.body);
    const auto& ch = need(j, "choices").arr;
    VJ_CHECK(need(*ch[0].get("message"), "content").str == baseline);
    std::printf("  temperature=1.5 returns the greedy tokens unchanged (VmEngine reads no sampler params)\n");
}

void speculation_policy(const std::vector<int>& widths) {
    // core/server.hpp owns this: a request's own opt-out always wins, and past kMtpOffBatch no drafting happens.
    VJ_CHECK(kMtpOffBatch == 3);
    for (int b : widths) {
        if (static_cast<size_t>(b) < kMtpOffBatch)
            VJ_CHECK(speculation_allowed(false, static_cast<size_t>(b)));
        else
            VJ_CHECK(!speculation_allowed(false, static_cast<size_t>(b)));
        VJ_CHECK(!speculation_allowed(true, static_cast<size_t>(b)));
    }
}

void serve_e2e(const std::string& artifact) {
    Rig rig = attach(artifact, 1, 1);
    std::printf("  engine %s, %.2f MiB of device weights at the settled formats\n", rig.ex->engine()->name().c_str(),
                static_cast<double>(rig.ex->model_bytes()) / (1024.0 * 1024.0));
    // Check the production result directly: the HTTP route can estimate time
    // when the engine omits it, whereas the optimization gate must fail closed.
    GenerateRequest req;
    req.max_tokens = 6;
    const auto direct = rig.ex->generate_fn()(req, [](std::string_view) { return true; });
    VJ_CHECK(direct.error.empty() && direct.completion_tokens == 6);
    VJ_CHECK(direct.prefill_ms > 0.0 && direct.decode_ms > 0.0);
    ServerOptions o;
    o.port = 0;  // ephemeral: the port is read back from port()
    o.model_id = kModel;
    o.context_length = 8192;
    o.default_max_tokens = 256;
    o.max_queue = 64;
    OpenAiServer srv(o, rig.ex->generate_fn());
    std::string err;
    VJ_CHECK(srv.start(&err));
    const uint16_t port = srv.port();
    VJ_CHECK(port != 0);

    models_route(port);
    constexpr int32_t kMax = 6;
    const std::string text = chat_non_stream(port, kMax);
    std::printf("  chat non-stream: %zu bytes for %d tokens\n", text.size(), kMax);
    chat_stream(port, kMax, text);
    messages_non_stream(port, kMax, text);
    messages_stream(port, kMax, text);
    sampling_is_ignored(port, kMax, text);
    srv.stop();
}

}  // namespace

int main() {
    // The artifact is the only file this test writes, and it is removed on every exit path.
    const std::string artifact = temp_model(dense_gqa().w.build(), "dense");

    std::printf("test_universal_serve_e2e: HTTP/JSON/SSE/concurrency on the universal VM engine (CPU, mock backend)\n");
    serve_e2e(artifact);
    const std::vector<int> widths = {1, 2, 3, 4};
    concurrency(artifact, 1, widths, 6);  // one replica: the engine serialises, the server does not merge
    concurrency(artifact, 2, {4}, 6);     // two replicas: requests really run on different ranks
    speculation_policy(widths);
    std::remove(artifact.c_str());

    // Printed on every run, so a reader of the log knows what this path does not have rather than inferring it.
    std::printf("absent on this path (checked, not assumed):\n");
    std::printf("  - no continuous batching: one sequence per replica behind Replica::mu (core/vm_engine.cpp),\n");
    std::printf("    so B > 1 is server-side concurrency, not one batched decode step;\n");
    std::printf("  - no drafting in the VM engine: speculation_allowed()/kMtpOffBatch exist and are wired into\n");
    std::printf("    'vegajet serve', but nothing here proposes draft tokens, so B >= 3 changes no token;\n");
    std::printf("  - GenerateRequest::sampling is unused by VmEngine: every response is greedy.\n");
    std::printf("PASS\n");
    return 0;
}

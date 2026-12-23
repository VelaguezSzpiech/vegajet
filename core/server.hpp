// SPDX-License-Identifier: AGPL-3.0-only
// Zero-dependency OpenAI-compatible HTTP/1.1 server (Linux epoll), decoupled from any model through GenerateFn.
//
//   GET  /                       embedded web UI (ui/index.html; see cmake/lanes/ui_embed.cmake)
//   GET  /ui/*                   embedded ui/app.js and ui/style.css (public: no API key needed)
//   GET  /health                 {"status":"ok", ...}
//   GET  /v1/status              last completed generation, lifetime counters and optional MI50 sensors
//   GET  /v1/models              one model entry (ServerOptions::model_id)
//   POST /v1/chat/completions    JSON, or Server-Sent Events when "stream": true
//   GET  /metrics                ServerOptions::metrics_text() (Prometheus text, core/metrics) when it is set
//   POST /v1/messages            Anthropic Messages API (core/anthropic_shim): same queue, generator and output
//                                parser; Anthropic request / response / SSE event shapes and error bodies
//   GET  /vj/v1/rig              hardware inventory for the Rig page (doctor --report JSON, ServerOptions::rig_json)
//   GET  /vj/v1/plan?cards=SPEC  CPU planner result for the served model (ServerOptions::plan_json)
//   POST /vj/v1/plan             same object for an explicit {"cards","context","tp"} body (ServerOptions::plan_post)
//   GET  /vj/v1/advisor?cards=..  ranked catalog recommendations (ServerOptions::advisor_json)
//   GET  /vj/v1/logs?since=SEQ&limit=N  retained log tail (core/log ring), secrets redacted
// The /vj/v1/* data routes sit behind the same API key as /health, /v1/* and /metrics.
//
// CORS: no `Access-Control-Allow-Origin` header is sent by default (the embedded UI is same-origin). Set
// ServerOptions::cors_origins to an exact origin allow-list to serve a separately hosted UI; a preflight from any
// other origin is a 403 and no other response carries the header. The old unconditional `*` is gone.
//
// Threads: one epoll I/O thread (accept, parse, small responses, keep-alive) and one generation worker. A GPU engine
// runs one sequence at a time, so requests queue FIFO (up to max_queue; beyond that 503 + Retry-After).
// The worker owns a connection while it generates; it detects client disconnects (send failure or POLLRDHUP) and
// returns false from the TokenSink so the engine stops early. Stop sequences, max_tokens and UTF-8 boundaries are
// enforced here, so every GenerateFn gets them for free.
// Function calling and reasoning (core/tool_call_parser): requests may carry "tools" / "tool_choice" /
// "parallel_tool_calls" and tool-call / tool-result messages; output passes through a StreamParser, so a leading
// <think>...</think> becomes "reasoning_content" and <tool_call> blocks become OpenAI "tool_calls" (streamed as
// tool_calls deltas, finish_reason "tool_calls"). "reasoning_format": "none" in a request (or
// ServerOptions::parse_reasoning = false) keeps the raw text. ServerOptions::workers > 1 runs that many generations
// concurrently (for a GenerateFn that batches, e.g. core/request_scheduler); the default 1 keeps the FIFO behaviour.
// GET /metrics serves ServerOptions::metrics_text() (Prometheus text, core/metrics) when it is set, 404 otherwise.
#pragma once

#include "core/sampler.hpp"
#include "core/tool_call_parser.hpp"

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace vegajet::serve {

// role, content, plus reasoning_content / tool_calls (assistant) and tool_call_id / name (tool).
using ChatTurn = toolcall::Turn;

enum class FinishReason : uint8_t { Stop = 0, Length = 1, Cancelled = 2, Error = 3, ToolCalls = 4, LoopDetected = 5 };
const char* finish_reason_name(FinishReason f);

struct TopLogprob {
    std::string token;
    float logprob = 0.0f;
};

struct TokenLogprobInfo {
    std::string token;
    float logprob = 0.0f;
    std::vector<TopLogprob> top_logprobs;
};

struct GenerateRequest {
    std::string model;
    std::vector<ChatTurn> messages;
    int32_t max_tokens = 256;
    sampling::SamplerParams sampling;
    std::vector<std::string> stop;  // informational: the server already enforces these
    bool stream = false;
    toolcall::ToolRequest tools;    // render with toolcall::format_chat(); it appends generation_prefill(tools)
    bool parse_reasoning = true;    // false: "reasoning_format": "none"
    bool logprobs = false;          // true: include per-token logprobs in response
    int32_t top_logprobs = 0;       // 0..20: top alternative logprobs per token
    bool raw_prompt = false;        // true: /v1/completions (encode `prompt` directly, no chat template)
    std::string prompt;             // raw prompt string when raw_prompt == true
    // Explicit per-request opt-out from speculative drafting. Speculation is lossless by construction (the
    // target verifies every draft), so this is a cost/behaviour switch, not a correctness one: a request that
    // sets it must never be drafted for, whatever the server default is.
    bool spec_off = false;
    // Optional per-token logprob callback set by the server when logprobs == true; called right before TokenSink.
    std::function<void(const TokenLogprobInfo&)> on_logprob;
    uint32_t context_limit = 0;  // server limit supplied to tokenized generation adapters
    // Like TokenSink, valid only during generate(). Poll between prefill chunks, before there are tokens to send.
    std::function<bool()> should_cancel;
    bool cancelled() const { return should_cancel && should_cancel(); }
};

struct GenerateResult {
    FinishReason finish = FinishReason::Stop;  // Stop (EOS) or Length; the server overrides on stop sequences
    uint32_t prompt_tokens = 0;
    uint32_t completion_tokens = 0;  // 0: the server counts TokenSink calls
    double prefill_ms = 0.0;
    double decode_ms = 0.0;
    uint64_t spec_verified = 0;
    uint64_t spec_accepted = 0;
    double mean_accept() const { return spec_verified ? static_cast<double>(spec_accepted) / static_cast<double>(spec_verified) : 0.0; }
    std::string error;               // non-empty: request failed
    int http_status = 0;             // error status; 0 defaults to HTTP 500
    uint32_t prefix_reused_tokens = 0;
    uint64_t engram_lru_hits = 0, engram_unique_rows = 0;  // last sampled batch
};

// Receives one decoded token piece (any bytes; may split UTF-8 sequences). Returns false when generation must stop
// (client gone, stop sequence hit, max_tokens reached, or server shutting down).
// Both the context size and the prompt length are measured in actual tokens.
inline bool fit_generation_context(size_t prompt_tokens, uint32_t context, int32_t& max_tokens, GenerateResult& res) {
    if (!context) return true;
    if (prompt_tokens >= context) {
        res.finish = FinishReason::Error;
        res.http_status = 400;
        res.error = "tokenized prompt leaves no generation room in the model context";
        return false;
    }
    if (max_tokens > 0 && static_cast<uint32_t>(max_tokens) > context - prompt_tokens)
        max_tokens = static_cast<int32_t>(context - prompt_tokens);
    return true;
}

struct SinkResult {
    enum class State { Continue, Stop, ClientGone };
    State state;
    SinkResult(bool keep_going) : state(keep_going ? State::Continue : State::Stop) {}
    explicit SinkResult(State s) : state(s) {}
    operator bool() const { return state == State::Continue; }
    bool client_gone() const { return state == State::ClientGone; }
};
using TokenSink = std::function<SinkResult(std::string_view piece)>;
using GenerateFn = std::function<GenerateResult(const GenerateRequest&, const TokenSink&)>;

// ---- speculative drafting policy: one decision, shared by every front end ------------------------
//
// Two independent inputs decide whether a request may be drafted for: the request's own opt-out, and the
// width of the batched engine step. Past this many concurrent sequences the verify batch already fills the
// CUs on gfx906, so a draft costs more than it saves and drafting is turned off for that width. Keeping the
// rule in the header means `vegajet serve`, the CLI and the scheduler cannot drift apart on it.
constexpr size_t kMtpOffBatch = 3;

// True when draft tokens may be proposed for a request. request_spec_off always wins; the width test only
// ever removes drafting, never adds it back.
inline bool speculation_allowed(bool request_spec_off, size_t batch_width) {
    return !request_spec_off && batch_width < kMtpOffBatch;
}

// VJ-215: one JSON document for a /vj/v1/* page. The server owns routing, the API key, framing and the log tail;
// the caller supplies the data so vegajet_core keeps no planner/hardware dependency (see cli/ui_api.hpp).
struct UiBody {
    int status = 200;
    std::string json;  // a complete JSON object; keep the error shape identical to the other routes
};
// One /vj/v1/* request: the raw query string, optional body, HTTP method, and request path.
struct UiRequest {
    std::string_view query;
    std::string_view body;
    std::string_view method = {};
    std::string_view path = {};
};
using UiHandler = std::function<UiBody(const UiRequest&)>;

// POST /vj/v1/plan body, parsed and validated by the server (see parse_plan_request in core/server.cpp):
// `{"cards":"mi50-32:3","context":8192,"tp":3}` — every field optional, unknown fields are a 400, `tp` must equal
// the card count of `cards` when both are given. `goal`/`kv_bits` from the UI contract are NOT accepted yet: the
// reference solver derives tp from the card spec and plans FP16 KV only, so accepting them would be a no-op that
// looks like a promise. The handler therefore only sees checked values.
struct PlanRequest {
    std::string cards;    // empty: the handler's default spec
    uint32_t context = 0; // 0: the handler's default context
    uint32_t tp = 0;      // 0: derived from `cards`
};
using PlanPostHandler = std::function<UiBody(const PlanRequest&)>;

// Value of `name` in a raw query string; percent-decoded, empty when absent or malformed.
inline std::string query_param(std::string_view query, std::string_view name) {
    std::string value;
    size_t pos = 0;
    auto hex = [](char c) -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        return -1;
    };
    auto decode = [&](std::string_view raw) {
        for (size_t i = 0; i < raw.size(); ++i) {
            const char c = raw[i];
            if (c == '+') { value.push_back(' '); continue; }
            if (c == '%' && i + 2 < raw.size()) {
                const int hi = hex(raw[i + 1]), lo = hex(raw[i + 2]);
                if (hi >= 0 && lo >= 0) { value.push_back(static_cast<char>(hi * 16 + lo)); i += 2; continue; }
            }
            value.push_back(c);
        }
    };
    while (pos <= query.size()) {
        size_t end = query.find('&', pos);
        if (end == std::string_view::npos) end = query.size();
        const std::string_view pair = query.substr(pos, end - pos);
        const size_t eq = pair.find('=');
        const std::string_view key = eq == std::string_view::npos ? pair : pair.substr(0, eq);
        if (key == name) {
            value.clear();
            if (eq != std::string_view::npos) decode(pair.substr(eq + 1));
            return value;
        }
        if (end == query.size()) break;
        pos = end + 1;
    }
    return {};
}

struct ServerOptions {
    std::string host = "127.0.0.1";
    std::string api_key;               // empty: authentication disabled; never log this value
    uint16_t port = 8080;               // 0: ephemeral (read it back with port())
    std::string model_id = "vegajet";
    bool host_logits = false;
    uint32_t total_context = 0;
    uint32_t context_length = 0;        // reported in /v1/models when non-zero
    uint32_t ctx_per_slot = 0;          // non-zero: per-slot prompt limit (e.g. DS4.1 VJ_DS41_MULTI_SLOT=1)
    int32_t default_max_tokens = 256;
    int32_t max_tokens_cap = 0;         // 0: no cap
    bool allow_presence = true;         // false for argmax-only engines
    float presence_penalty = 0;
    uint32_t presence_window = sampling::kPresenceWindow;
    size_t max_header_bytes = 16 * 1024;
    size_t max_body_bytes = 64u << 20;   // serialized request bytes, independent of the model token limit
    size_t max_json_nodes = 65536;
    size_t max_model_name_len = 128;
    size_t max_queue = 16;              // queued + running generations
    size_t max_connections = 256;
    size_t reserve_connections = 2;  // overflow slots restricted to /health, /metrics and /v1/status
    int idle_timeout_ms = 30000;        // idle keep-alive / slow-header connections are closed after this
    int send_timeout_ms = 10000;        // a client that stops reading for this long is dropped
    bool parse_reasoning = true;        // split a leading <think>...</think> into reasoning_content
    bool ds41_chat = false;             // the generator uses the native DeepSeek-V4.1 prompt/prefill
    bool ds41_thinking = false;
    size_t workers = 1;                 // concurrent generations (> 1 needs a GenerateFn that is safe to call concurrently)
    std::function<std::string()> metrics_text;  // set: GET /metrics serves it (Prometheus text, core/metrics)
    // CORS allow-list: exact origins (`https://host:port`), empty by default = same-origin only, no CORS header.
    std::vector<std::string> cors_origins;
    std::string pack_name;             // basename only, defaults to model_id
    uint32_t tp_ranks = 1;
    std::string status_sysfs_root;     // empty disables sensor reads (mock/offline)
    UiHandler rig_json;                         // set: GET /vj/v1/rig serves it; unset: 501
    UiHandler plan_json;                        // set: GET /vj/v1/plan serves it; unset: 501
    PlanPostHandler plan_post;                  // set: POST /vj/v1/plan serves it; unset: 501
    UiHandler advisor_json;                     // set: GET /vj/v1/advisor serves it; unset: 501
    UiHandler advisor_jobs;                     // set: /vj/v1/advisor/jobs[/*] serves it; unset: 501
};

// Stop-sequence matcher with UTF-8 holdback (exposed for tests and for non-HTTP front ends).
class StopMatcher {
public:
    explicit StopMatcher(std::vector<std::string> stops = {});
    // Appends a piece; returns text that is safe to emit now (never part of a stop string, never a partial UTF-8
    // sequence). After a stop string is seen, stopped() is true and the stop string and anything after it are dropped.
    std::string push(std::string_view piece);
    // End of generation: returns held-back text (a dangling partial UTF-8 sequence becomes U+FFFD).
    std::string flush();
    bool stopped() const { return stopped_; }
    const std::string& matched() const { return matched_; }  // the stop string that ended the text ("" if none)

private:
    std::vector<std::string> stops_;
    std::string pending_;
    std::string matched_;
    bool stopped_ = false;
};

class OpenAiServer {
public:
    OpenAiServer(ServerOptions opt, GenerateFn gen);
    ~OpenAiServer();
    OpenAiServer(const OpenAiServer&) = delete;
    OpenAiServer& operator=(const OpenAiServer&) = delete;

    bool start(std::string* err = nullptr);  // bind + listen + spawn threads; non-blocking
    uint16_t port() const;
    void stop();   // idempotent: cancels the running generation, closes connections, joins threads
    void wait();   // blocks until stop() is called (from another thread or a signal handler via request_stop())
    void request_stop();  // async-signal-safe: only writes to an eventfd

    struct Stats {
        uint64_t requests = 0, completions = 0, streamed = 0, cancelled = 0, rejected = 0, errors = 0;
    };
    Stats stats() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace vegajet::serve

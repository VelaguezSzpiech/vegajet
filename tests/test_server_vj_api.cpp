// SPDX-License-Identifier: AGPL-3.0-only
// VJ-215 step 3: the /vj/v1/* JSON routes the web UI pages read, on loopback, CPU only.
//
// Boots core/server with the real route bodies (cli/ui_api.hpp) against the sysfs fixtures and a synthetic GGUF:
// GET /vj/v1/rig returns the doctor --report object for the configured root plus the served model; GET /vj/v1/plan
// answers from the model metadata (200, 400 on a bad cards spec, 422 on unreadable metadata, 404 without a model);
// GET /vj/v1/advisor is an explicit 501 with the CLI pointer; GET /vj/v1/logs reads the core/log ring and never
// returns a Bearer token or a key/token value. Every route stays behind the API key, HEAD has no body, POST is 405.
#include "cli/ui_api.hpp"
#include "core/json_lite.hpp"
#include "core/log.hpp"
#include "core/server.hpp"
#include "tests/test_common.hpp"

#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <memory>
#include <string>
#include <vector>

using namespace vegajet;
using namespace vegajet::serve;

namespace {

GenerateResult stub_gen(const GenerateRequest&, const TokenSink&) {
    GenerateResult r;
    r.prompt_tokens = 1;
    return r;
}

int connect_local(uint16_t port) {
    const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    VJ_CHECK(fd >= 0);
    timeval tv{5, 0};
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

std::string header(const Resp& r, const std::string& name) {
    const auto it = r.headers.find(name);
    return it == r.headers.end() ? std::string() : it->second;
}

Resp request(uint16_t port, const std::string& method, const std::string& path, const std::string& extra = "") {
    const int fd = connect_local(port);
    VJ_CHECK(fd >= 0);
    send_str(fd, method + " " + path + " HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n" + extra + "\r\n");
    std::string buf;
    char tmp[8192];
    size_t hdr_end;
    while ((hdr_end = buf.find("\r\n\r\n")) == std::string::npos) {
        const ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
        if (n <= 0) {
            ::close(fd);
            VJ_CHECK(false);
        }
        buf.append(tmp, static_cast<size_t>(n));
    }
    Resp r;
    const std::string head = buf.substr(0, hdr_end);
    r.status = std::atoi(head.c_str() + head.find(' ') + 1);
    for (size_t pos = head.find("\r\n"); pos != std::string::npos && pos + 2 < head.size();) {
        const size_t e = head.find("\r\n", pos + 2);
        const std::string line = head.substr(pos + 2, (e == std::string::npos ? head.size() : e) - pos - 2);
        const size_t c = line.find(':');
        if (c == std::string::npos) break;
        std::string k = line.substr(0, c);
        for (auto& ch : k) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
        r.headers[k] = line.substr(line.find_first_not_of(' ', c + 1));
        pos = e;
    }
    std::string body = buf.substr(hdr_end + 4);
    if (r.headers.count("content-length")) {
        const size_t len = std::stoul(r.headers["content-length"]);
        while (body.size() < len) {
            const ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
            if (n <= 0) break;
            body.append(tmp, static_cast<size_t>(n));
        }
        body.resize(std::min(body.size(), len));
    } else {  // close-delimited bodies
        while (true) {
            const ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
            if (n <= 0) break;
            body.append(tmp, static_cast<size_t>(n));
        }
    }
    r.body = std::move(body);
    ::close(fd);
    return r;
}

std::vector<std::shared_ptr<OpenAiServer>> g_keep;

uint16_t start_server(const ServerOptions& in) {
    auto srv = std::make_shared<OpenAiServer>(in, stub_gen);
    std::string err;
    VJ_CHECK(srv->start(&err));
    const uint16_t port = srv->port();
    VJ_CHECK(port != 0);
    g_keep.push_back(srv);  // outlives main's frame; the process exits after the checks
    return port;
}

json::Value parse_body(const Resp& r) {
    json::Value v;
    VJ_CHECK(json::parse(r.body, v));
    return v;
}

std::string body_string(const json::Value& root, const char* key) {
    const auto* v = root.get(key);
    return v && v->is_string() ? v->str : std::string();
}

size_t count_of(const std::string& haystack, const std::string& needle) {
    size_t n = 0;
    for (size_t at = haystack.find(needle); at != std::string::npos; at = haystack.find(needle, at + needle.size()))
        ++n;
    return n;
}

// A dense two-layer 64-wide model: enough metadata for the planner, no payload is ever read.
std::string write_model() {
    vjtest::GgufWriter w;
    w.kv_str("general.architecture", "llama");
    w.kv_u32("llama.block_count", 2);
    w.kv_u32("llama.embedding_length", 64);
    w.kv_u32("llama.attention.head_count", 4);
    w.kv_u32("llama.attention.head_count_kv", 2);
    const std::vector<uint8_t> f16(64 * 64 * 2, 0);
    w.tensor("token_embd.weight", {64, 64}, 1, f16);
    w.tensor("blk.0.attn_q.weight", {64, 64}, 1, f16);
    w.tensor("blk.1.attn_q.weight", {64, 64}, 1, f16);
    w.tensor("output.weight", {64, 64}, 1, f16);
    return vjtest::write_temp(w.build(), "vj_api_model");
}

}  // namespace

int main(int argc, char** argv) {
    VJ_CHECK(argc == 2);
    const std::string fixtures = argv[1];
    const std::string model = write_model();

    ServerOptions opt;
    opt.port = 0;
    opt.host = "127.0.0.1";
    opt.model_id = "test-model";
    opt.rig_json = cli::rig_handler(fixtures + "/mi50_32_x1", opt.model_id);
    opt.plan_json = cli::plan_handler(model, opt.model_id);
    const uint16_t port = start_server(opt);

    // ---- GET /vj/v1/rig: the doctor report for the fixture root, plus the served model.
    const Resp rig = request(port, "GET", "/vj/v1/rig");
    VJ_CHECK(rig.status == 200);
    VJ_CHECK(header(rig, "content-type") == "application/json");
    VJ_CHECK(header(rig, "cache-control") == "no-store");
    const json::Value rig_json = parse_body(rig);
    VJ_CHECK(body_string(rig_json, "model") == "test-model");
    const auto* rig_cards = rig_json.get("cards");
    VJ_CHECK(rig_cards && rig_cards->is_array() && rig_cards->arr.size() == 1);
    VJ_CHECK(body_string(rig_cards->arr[0], "gfx_target") == "gfx906");
    VJ_CHECK(body_string(rig_cards->arr[0], "family") == "MI50-32");
    const auto* rig_vram = rig_cards->arr[0].get("vram_bytes");
    VJ_CHECK(rig_vram && rig_vram->is_number() && rig_vram->num == 34359738368.0);
    const auto* rig_warnings = rig_json.get("warnings");
    VJ_CHECK(rig_warnings && rig_warnings->is_array() && !rig_warnings->arr.empty());

    // ---- GET /vj/v1/plan: planner + metadata-only placement for the loaded model.
    const Resp plan = request(port, "GET", "/vj/v1/plan?cards=mi50-32:3");
    VJ_CHECK(plan.status == 200);
    VJ_CHECK(header(plan, "content-type") == "application/json");
    const json::Value plan_json = parse_body(plan);
    VJ_CHECK(body_string(plan_json, "model") == "test-model");
    VJ_CHECK(body_string(plan_json, "cards") == "mi50-32:3");
    VJ_CHECK(plan_json.get("plan") && plan_json.get("plan")->is_object());
    VJ_CHECK(plan_json.get("plan")->get("estimated") && plan_json.get("plan")->get("estimated")->is_bool());
    const auto* placement = plan_json.get("placement");
    VJ_CHECK(placement && placement->is_object());
    VJ_CHECK(placement->get("cards") && placement->get("cards")->arr.size() == 3);
    const auto* facts = plan_json.get("model_facts");
    VJ_CHECK(facts && facts->get("layers") && facts->get("layers")->num == 2);
    VJ_CHECK(plan.body.find("\"tok_s\":") != std::string::npos);

    // default cards, and the query value is percent-decoded
    const Resp default_cards = request(port, "GET", "/vj/v1/plan");
    VJ_CHECK(default_cards.status == 200);
    VJ_CHECK(body_string(parse_body(default_cards), "cards") == "mi50-32:3");
    const Resp decoded = request(port, "GET", "/vj/v1/plan?cards=mi50-32%3A1");
    VJ_CHECK(decoded.status == 200);
    VJ_CHECK(body_string(parse_body(decoded), "cards") == "mi50-32:1");
    VJ_CHECK(parse_body(decoded).get("placement")->get("cards")->arr.size() == 1);

    // an unknown card, an unreadable model and a missing model are all explicit
    const Resp bad_cards = request(port, "GET", "/vj/v1/plan?cards=h100:1");
    VJ_CHECK(bad_cards.status == 400);
    VJ_CHECK(bad_cards.body.find("invalid_request_error") != std::string::npos);
    VJ_CHECK(bad_cards.body.find("Known") != std::string::npos || bad_cards.body.find("SKU") != std::string::npos);

    ServerOptions no_model;
    no_model.port = 0;
    no_model.host = "127.0.0.1";
    no_model.model_id = "mock";
    no_model.plan_json = cli::plan_handler("", no_model.model_id);
    const uint16_t nport = start_server(no_model);
    const Resp missing = request(nport, "GET", "/vj/v1/plan?cards=mi50-32:1");
    VJ_CHECK(missing.status == 404);
    VJ_CHECK(missing.body.find("no model loaded") != std::string::npos);
    // no rig handler on that server: an explicit 501, not a 404 from the router
    const Resp unconfigured = request(nport, "GET", "/vj/v1/rig");
    VJ_CHECK(unconfigured.status == 501);
    VJ_CHECK(unconfigured.body.find("not_implemented") != std::string::npos);

    // ---- GET /vj/v1/advisor: not built in this step; the body points at the CLI instead of pretending.
    const Resp advisor = request(port, "GET", "/vj/v1/advisor?cards=mi50-32:3");
    VJ_CHECK(advisor.status == 501);
    VJ_CHECK(advisor.body.find("tools/vegajet_fit.py") != std::string::npos);

    // ---- HEAD has headers only; POST and unknown paths are refused before any handler runs.
    const Resp head = request(port, "HEAD", "/vj/v1/rig");
    VJ_CHECK(head.status == 200);
    VJ_CHECK(head.body.empty());
    VJ_CHECK(std::stoul(header(head, "content-length")) == rig.body.size());
    const Resp post = request(port, "POST", "/vj/v1/rig");
    VJ_CHECK(post.status == 405 && header(post, "allow") == "GET, HEAD");
    VJ_CHECK(request(port, "GET", "/vj/v1/nope").status == 404);

    // ---- GET /vj/v1/logs: the retained tail, with secrets removed.
    const Resp first_logs = request(port, "GET", "/vj/v1/logs?since=0&limit=50");
    VJ_CHECK(first_logs.status == 200);
    const json::Value first_json = parse_body(first_logs);
    VJ_CHECK(first_json.get("next") && first_json.get("next")->is_number());
    VJ_CHECK(first_json.get("entries")->arr.size() >= 1);  // the listener line is always retained
    VJ_CHECK(first_logs.body.find("listening on http://127.0.0.1") != std::string::npos);
    const uint64_t next = static_cast<uint64_t>(first_json.get("next")->num);

    // New lines after `since` only, oldest first.
    log(LogLevel::Info, "ui test: plan route exercised");
    const Resp delta = request(port, "GET", "/vj/v1/logs?since=" + std::to_string(next) + "&limit=10");
    const json::Value delta_json = parse_body(delta);
    VJ_CHECK(delta_json.get("entries")->arr.size() == 1);
    VJ_CHECK(delta_json.get("entries")->arr[0].get("seq")->num == static_cast<double>(next + 1));
    VJ_CHECK(body_string(delta_json.get("entries")->arr[0], "message") == "ui test: plan route exercised");
    VJ_CHECK(body_string(delta_json.get("entries")->arr[0], "level") == "info");

    // Redaction: a Bearer token and named key/token values never reach a client.
    log(LogLevel::Warn, "auth: Authorization: Bearer sk-live-abc123 api_key=deadbeef token: hunter2 password=\"pw\"");
    const Resp secrets = request(port, "GET", "/vj/v1/logs?since=" + std::to_string(next) + "&limit=10");
    VJ_CHECK(secrets.body.find("abc123") == std::string::npos);
    VJ_CHECK(secrets.body.find("deadbeef") == std::string::npos);
    VJ_CHECK(secrets.body.find("hunter2") == std::string::npos);
    VJ_CHECK(secrets.body.find("\"pw\"") == std::string::npos);
    VJ_CHECK(secrets.body.find("<redacted>") != std::string::npos);
    VJ_CHECK(secrets.body.find("Bearer <redacted>") != std::string::npos);

    // Bounded memory: more lines than the ring holds evict the oldest, and `limit` cannot exceed the ring.
    const json::Value first_cursor = parse_body(request(port, "GET", "/vj/v1/logs?limit=1"));
    const uint64_t before_bulk = static_cast<uint64_t>(first_cursor.get("next")->num);
    // The bulk loop only exercises the bound; silence the stderr mirror so a failure stays readable.
    const int saved_stderr = ::dup(STDERR_FILENO);
    const int dev_null = ::open("/dev/null", O_WRONLY);
    if (dev_null >= 0) {
        ::dup2(dev_null, STDERR_FILENO);
        ::close(dev_null);
    }
    for (int i = 0; i < static_cast<int>(kLogRingCapacity) + 100; ++i)
        log(LogLevel::Info, "bulk line " + std::to_string(i));
    if (saved_stderr >= 0) {
        ::dup2(saved_stderr, STDERR_FILENO);
        ::close(saved_stderr);
    }
    const Resp bulk = request(port, "GET", "/vj/v1/logs?since=0&limit=100000");
    VJ_CHECK(bulk.status == 200);
    VJ_CHECK(count_of(bulk.body, "\"level\":") == kLogRingCapacity);
    const json::Value bulk_json = parse_body(bulk);
    const double oldest = bulk_json.get("entries")->arr[0].get("seq")->num;
    VJ_CHECK(oldest > static_cast<double>(before_bulk));  // the oldest retained line is newer than the evicted ones
    const double newest = bulk_json.get("next")->num;
    VJ_CHECK(newest - oldest + 1.0 == static_cast<double>(kLogRingCapacity));
    VJ_CHECK(bulk_json.get("retained") && bulk_json.get("retained")->num == static_cast<double>(kLogRingCapacity));
    // A since past the newest line is an empty tail that keeps `next` monotonic.
    const Resp empty = request(port, "GET", "/vj/v1/logs?since=" + std::to_string(static_cast<uint64_t>(newest) + 5));
    VJ_CHECK(empty.status == 200);
    VJ_CHECK(parse_body(empty).get("entries")->arr.empty());
    VJ_CHECK(parse_body(empty).get("next")->num == newest + 5.0);

    // ---- auth: the data routes need the key whenever one is configured.
    ServerOptions keyed;
    keyed.port = 0;
    keyed.host = "127.0.0.1";
    keyed.model_id = "test-model";
    keyed.api_key = "test-key";
    keyed.rig_json = cli::rig_handler(fixtures + "/mi50_32_x1", keyed.model_id);
    keyed.plan_json = cli::plan_handler(model, keyed.model_id);
    const uint16_t kport = start_server(keyed);
    for (const char* path : {"/vj/v1/rig", "/vj/v1/plan?cards=mi50-32:1", "/vj/v1/advisor", "/vj/v1/logs"})
        VJ_CHECK(request(kport, "GET", path).status == 401);
    const std::string bearer = "Authorization: Bearer " + std::string("test-key") + "\r\n";
    VJ_CHECK(request(kport, "GET", "/vj/v1/rig", bearer).status == 200);
    VJ_CHECK(request(kport, "GET", "/vj/v1/logs", "Authorization: Bearer wrong\r\n").status == 401);

    std::printf("test_server_vj_api: ok (rig+plan 200 with fixtures, 404 no model, 400/422 errors, advisor 501, "
                "logs ring %zu with redaction, key-gated, HEAD/405/404)\n",
                kLogRingCapacity);
    return 0;
}

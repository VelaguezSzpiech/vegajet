// SPDX-License-Identifier: AGPL-3.0-only
// VJ-215 step 3/4: the /vj/v1/* JSON routes the web UI pages read, on loopback, CPU only.
//
// Boots core/server with the real route bodies (cli/ui_api.hpp) against the sysfs fixtures and a synthetic GGUF:
// GET /vj/v1/rig returns the doctor --report object for the configured root plus the served model; GET /vj/v1/plan
// answers from the model metadata (200, 400 on a bad cards spec, 422 on unreadable metadata, 404 without a model)
// and POST /vj/v1/plan answers the same object for a checked {"cards","context","tp"} body (400 unknown field,
// 413 oversized, 501 no handler); GET /vj/v1/advisor ranks the built-in reference catalog with an explanation per
// entry; GET /vj/v1/logs reads the core/log ring and never returns a Bearer token or a key/token value. CORS: no
// wildcard, no header by default, an exact allow-list only. Every route stays behind the API key, HEAD has no body.
#include <filesystem>
#include "cli/ui_api.hpp"
#include "core/cors.hpp"
#include "core/hsaco_bundle.hpp"
#include "core/json_lite.hpp"
#include "core/log.hpp"
#include "core/plan_report.hpp"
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

Resp request(uint16_t port, const std::string& method, const std::string& path, const std::string& extra = "",
             const std::string& body = "") {
    const int fd = connect_local(port);
    VJ_CHECK(fd >= 0);
    std::string req_head = method + " " + path + " HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n" + extra;
    if (!body.empty()) req_head += "Content-Length: " + std::to_string(body.size()) + "\r\n";
    send_str(fd, req_head + "\r\n" + body);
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
    std::string resp_body = buf.substr(hdr_end + 4);
    if (r.headers.count("content-length")) {
        const size_t len = std::stoul(r.headers["content-length"]);
        while (resp_body.size() < len) {
            const ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
            if (n <= 0) break;
            resp_body.append(tmp, static_cast<size_t>(n));
        }
        resp_body.resize(std::min(resp_body.size(), len));
    } else {  // close-delimited bodies
        while (true) {
            const ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
            if (n <= 0) break;
            resp_body.append(tmp, static_cast<size_t>(n));
        }
    }
    r.body = std::move(resp_body);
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

// A dense IQ3_XXS + IQ2_S model: the route must plan it (the B5 422 regression), with an estimated quality.
std::string write_iq_model() {
    vjtest::GgufWriter w;
    w.kv_str("general.architecture", "llama");
    w.kv_u32("llama.block_count", 2);
    w.kv_u32("llama.embedding_length", 256);
    w.kv_u32("llama.attention.head_count", 4);
    w.kv_u32("llama.attention.head_count_kv", 2);
    // The planner reads names, dims and types only; a zero payload of the real size keeps the table honest.
    w.tensor("token_embd.weight", {256, 512}, 18, std::vector<uint8_t>(256 * 512 / 256 * 98));
    w.tensor("blk.0.attn_q.weight", {256, 256}, 18, std::vector<uint8_t>(256 * 256 / 256 * 98));
    w.tensor("blk.1.attn_q.weight", {256, 256}, 22, std::vector<uint8_t>(256 * 256 / 256 * 82));
    w.tensor("output.weight", {256, 512}, 8, std::vector<uint8_t>(256 * 512 / 32 * 34));
    return vjtest::write_temp(w.build(), "vj_api_iq_model");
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
    opt.plan_json = cli::plan_handler(model, opt.model_id, "mi50-32:3");
    opt.plan_post = cli::plan_post_handler(model, opt.model_id, "mi50-32:3");
    opt.advisor_json = cli::advisor_handler("mi50-32:3");
    opt.advisor_jobs = cli::advisor_jobs_handler("mi50-32:3");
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
    const std::string json_ct = "Content-Type: application/json\r\n";
    // B5: every IQ tensor type is a precision budget with its real bits-per-weight, not a 422.
    for (const int t : {16, 17, 18, 19, 20, 21, 22, 23, 29}) VJ_CHECK(vegajet::planreport::precision_budget_type(t));
    for (const int t : {24, 25, 26, 27, 28}) VJ_CHECK(!vegajet::planreport::precision_budget_type(t));
    VJ_CHECK(!vegajet::planreport::precision_budget_type(4) && !vegajet::planreport::precision_budget_type(5));
    using vegajet::ggml_type_traits;
    VJ_CHECK(std::abs(8.0 * ggml_type_traits(18).block_bytes / ggml_type_traits(18).block_elems - 3.0625) < 1e-9);

    // An IQ3_XXS/IQ2_S source plans end to end: GET and POST both answer 200 with an estimated quality.
    const std::string iq_model = write_iq_model();
    ServerOptions iq;
    iq.port = 0;
    iq.host = "127.0.0.1";
    iq.model_id = "iq-model";
    iq.plan_json = cli::plan_handler(iq_model, iq.model_id, "mi50-32:3");
    iq.plan_post = cli::plan_post_handler(iq_model, iq.model_id, "mi50-32:3");
    const uint16_t iqport = start_server(iq);
    const Resp iq_plan = request(iqport, "GET", "/vj/v1/plan?cards=mi50-32:3&ctx=4096");
    VJ_CHECK(iq_plan.status == 200);
    const json::Value iq_json = parse_body(iq_plan);
    VJ_CHECK(iq_json.get("plan") && iq_json.get("plan")->get("estimated") && iq_json.get("plan")->get("estimated")->b);
    VJ_CHECK(iq_json.get("plan")->get("quality_measured") && !iq_json.get("plan")->get("quality_measured")->b);
    VJ_CHECK(request(iqport, "POST", "/vj/v1/plan", "Content-Type: application/json\r\n",
                     "{\"cards\":\"mi50-32:3\",\"context\":4096}")
                 .status == 200);
    std::remove(iq_model.c_str());

    // ---- GET /vj/v1/advisor?goal=...: the goal filter narrows the ranking, and an unknown goal is a 400.
    {
        const Resp all = request(port, "GET", "/vj/v1/advisor");
        VJ_CHECK(all.status == 200);
        const size_t total = parse_body(all).get("entries")->arr.size();
        VJ_CHECK(total > 1);
        const Resp some = request(port, "GET", "/vj/v1/advisor?goal=qwen");
        VJ_CHECK(some.status == 200);
        const json::Value some_json = parse_body(some);
        VJ_CHECK(body_string(some_json, "goal") == "qwen");
        const auto* entries = some_json.get("entries");
        VJ_CHECK(entries && entries->is_array() && !entries->arr.empty() && entries->arr.size() < total);
        for (const auto& e : entries->arr) VJ_CHECK(body_string(e, "id").find("qwen") != std::string::npos);
        // The recommended entry is one of the filtered rows, never an entry the filter removed.
        const std::string rec = body_string(some_json, "recommended");
        bool rec_found = rec.empty();
        for (const auto& e : entries->arr) rec_found = rec_found || body_string(e, "id") == rec;
        VJ_CHECK(rec_found);
        const Resp unknown = request(port, "GET", "/vj/v1/advisor?goal=no-such-family");
        VJ_CHECK(unknown.status == 400);
        VJ_CHECK(unknown.body.find("matched no catalog entry") != std::string::npos);
    }

    // ---- --mock advisor jobs: a pull reaches the terminal "served" state without a network or a file write.
    {
        ServerOptions mopt;
        mopt.port = 0;
        mopt.host = "127.0.0.1";
        mopt.model_id = "mock";
        mopt.advisor_jobs = cli::advisor_jobs_handler("mi50-32:3", cli::MockAdvisorJobs{"models-dir", ""});
        const uint16_t mport = start_server(mopt);
        const Resp pull = request(mport, "POST", "/vj/v1/advisor/jobs", json_ct,
                                  "{\"action\":\"pull\",\"model_id\":\"qwen3-32b\"}");
        VJ_CHECK(pull.status == 202);
        const json::Value pj = parse_body(pull);
        VJ_CHECK(body_string(pj, "status") == "served");
        const auto* res = pj.get("result");
        VJ_CHECK(res && res->is_object() && res->get("simulated") && res->get("simulated")->b);
        VJ_CHECK(body_string(*res, "dest") == "models-dir");
        const Resp get = request(mport, "GET", "/vj/v1/advisor/jobs/" + body_string(pj, "id"));
        VJ_CHECK(get.status == 200);
        VJ_CHECK(body_string(parse_body(get), "status") == "served");

        // Non-mock stores (the second one below, created after this block) answer a pull honestly: a failed job
        // that names the CLI, not a fake progress. A fresh store keeps the job-id sequence here deterministic.
        ServerOptions copt;
        copt.port = 0;
        copt.host = "127.0.0.1";
        copt.model_id = "cli";
        copt.advisor_jobs = cli::advisor_jobs_handler("mi50-32:3");
        const uint16_t cport = start_server(copt);
        const Resp cli_pull = request(cport, "POST", "/vj/v1/advisor/jobs", json_ct,
                                      "{\"action\":\"pull\",\"model_id\":\"qwen3-32b\"}");
        VJ_CHECK(cli_pull.status == 202);
        const json::Value cpj = parse_body(cli_pull);
        VJ_CHECK(body_string(cpj, "status") == "failed");
        VJ_CHECK(body_string(cpj, "id") == "advjob-1");
        const auto* cres = cpj.get("result");
        VJ_CHECK(cres && cres->is_object() && body_string(*cres, "cli") == "vegajet models pull");
        VJ_CHECK(body_string(*cres, "error").find("vegajet models pull") != std::string::npos);
    }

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
    no_model.plan_json = cli::plan_handler("", no_model.model_id, "mi50-32:3");
    no_model.plan_post = cli::plan_post_handler("", no_model.model_id, "mi50-32:3");
    const uint16_t nport = start_server(no_model);
    const Resp missing = request(nport, "GET", "/vj/v1/plan?cards=mi50-32:1");
    VJ_CHECK(missing.status == 404);
    VJ_CHECK(missing.body.find("no model loaded") != std::string::npos);
    const Resp missing_post =
        request(nport, "POST", "/vj/v1/plan", "Content-Type: application/json\r\n", "{\"cards\":\"mi50-32:1\"}");
    VJ_CHECK(missing_post.status == 404);
    VJ_CHECK(missing_post.body.find("no model loaded") != std::string::npos);
    // no rig handler on that server: an explicit 501, not a 404 from the router
    const Resp unconfigured = request(nport, "GET", "/vj/v1/rig");
    VJ_CHECK(unconfigured.status == 501);
    VJ_CHECK(unconfigured.body.find("not_implemented") != std::string::npos);
    // no advisor handler: 501 rather than an empty table.
    const Resp advisor_unconfigured = request(nport, "GET", "/vj/v1/advisor");
    VJ_CHECK(advisor_unconfigured.status == 501);
    VJ_CHECK(advisor_unconfigured.body.find("advisor") != std::string::npos);

    // ---- POST /vj/v1/plan: a checked body, same object as the GET, unknown fields refused.
    const Resp post_plan = request(port, "POST", "/vj/v1/plan", json_ct, "{\"cards\":\"mi50-32:1\",\"context\":4096}");
    VJ_CHECK(post_plan.status == 200);
    VJ_CHECK(header(post_plan, "cache-control") == "no-store");
    const json::Value post_json = parse_body(post_plan);
    VJ_CHECK(body_string(post_json, "cards") == "mi50-32:1");
    VJ_CHECK(post_json.get("placement")->get("cards")->arr.size() == 1);
    VJ_CHECK(post_json.get("model_facts")->get("context_tokens")->num == 4096.0);
    VJ_CHECK(post_json.get("placement")->get("context")->num == 4096.0);
    // tp must agree with the card count, and both tp-only and cards-only bodies work.
    VJ_CHECK(request(port, "POST", "/vj/v1/plan", json_ct, "{\"cards\":\"mi50-32:3\",\"tp\":3}").status == 200);
    const Resp tp_mismatch = request(port, "POST", "/vj/v1/plan", json_ct, "{\"cards\":\"mi50-32:3\",\"tp\":2}");
    VJ_CHECK(tp_mismatch.status == 400);
    VJ_CHECK(tp_mismatch.body.find("must equal the card count") != std::string::npos);
    // Unknown and not-yet-implemented fields are refused instead of silently ignored.
    for (const char* body : {"{\"goal\":\"coding\"}", "{\"kv_bits\":8}", "{\"cards\":\"mi50-32:3\",\"extra\":1}"}) {
        const Resp unknown = request(port, "POST", "/vj/v1/plan", json_ct, body);
        VJ_CHECK(unknown.status == 400);
        VJ_CHECK(unknown.body.find("unknown field") != std::string::npos);
    }
    // Bounded inputs: odd JSON, empty body, an out-of-range context and an oversized body.
    VJ_CHECK(request(port, "POST", "/vj/v1/plan", json_ct, "{").status == 400);
    VJ_CHECK(request(port, "POST", "/vj/v1/plan", json_ct, "").status == 400);
    VJ_CHECK(request(port, "POST", "/vj/v1/plan", json_ct, "[1,2]").status == 400);
    VJ_CHECK(request(port, "POST", "/vj/v1/plan", json_ct, "{\"context\":1}").status == 400);
    VJ_CHECK(request(port, "POST", "/vj/v1/plan", json_ct, "{\"context\":8192.5}").status == 400);
    VJ_CHECK(request(port, "POST", "/vj/v1/plan", json_ct, "{\"cards\":\"h100:1\"}").status == 400);
    const Resp too_big =
        request(port, "POST", "/vj/v1/plan", json_ct, "{\"cards\":\"" + std::string(5000, 'a') + "\"}");
    VJ_CHECK(too_big.status == 413);
    VJ_CHECK(too_big.body.find("larger than 4096 bytes") != std::string::npos);
    // An unknown route still refuses POST with an explicit Allow header.
    const Resp post_rig = request(port, "POST", "/vj/v1/rig", "Content-Length: 0\r\n");
    VJ_CHECK(post_rig.status == 405 && header(post_rig, "allow") == "GET, HEAD");

    // ---- GET /vj/v1/advisor: the reference catalog ranked by the planner, explanations included.
    const Resp advisor = request(port, "GET", "/vj/v1/advisor?cards=mi50-32:3&ctx=8192");
    VJ_CHECK(advisor.status == 200);
    VJ_CHECK(header(advisor, "content-type") == "application/json");
    VJ_CHECK(header(advisor, "cache-control") == "no-store");
    const json::Value advisor_json = parse_body(advisor);
    VJ_CHECK(body_string(advisor_json, "catalog_source") == "builtin");
    VJ_CHECK(advisor_json.get("estimated") && advisor_json.get("estimated")->b);
    VJ_CHECK(advisor_json.get("measured") && !advisor_json.get("measured")->b);
    VJ_CHECK(advisor_json.get("hardware") && body_string(*advisor_json.get("hardware"), "cards") == "mi50-32:3");
    VJ_CHECK(advisor_json.get("hardware")->get("gpus")->num == 3.0);
    VJ_CHECK(advisor_json.get("context")->num == 8192.0);
    const auto* entries = advisor_json.get("entries");
    VJ_CHECK(entries && entries->is_array() && entries->arr.size() == 8); // the reference catalog size
    size_t fitting = 0, refused = 0;
    for (const auto& entry : entries->arr) {
        VJ_CHECK(entry.get("id") && entry.get("id")->is_string());
        VJ_CHECK(entry.get("why") && entry.get("why")->is_string() && !entry.get("why")->str.empty());
        VJ_CHECK(entry.get("fits") && entry.get("fits")->is_bool());
        if (entry.get("fits")->b) {
            ++fitting;
            VJ_CHECK(entry.get("quant") && entry.get("quant")->is_string());
            VJ_CHECK(entry.get("tok_s") && entry.get("tok_s")->is_number());
            VJ_CHECK(entry.get("quality") && entry.get("quality")->is_number());
            VJ_CHECK(entry.get("rank")->num == static_cast<double>(fitting)); // fitting entries rank from 1
        } else {
            ++refused;
            VJ_CHECK(entry.get("error") && entry.get("error")->is_string() && !entry.get("error")->str.empty());
        }
    }
    VJ_CHECK(fitting >= 1 && fitting + refused == 8);
    // Ranked: quality never increases down the list.
    for (size_t i = 1; i < fitting; ++i)
        VJ_CHECK(entries->arr[i - 1].get("quality")->num >= entries->arr[i].get("quality")->num);
    VJ_CHECK(advisor_json.get("recommended") && advisor_json.get("recommended")->is_string());
    VJ_CHECK(body_string(advisor_json, "recommended") == entries->arr[0].get("id")->str);
    // Cards and context are bounded the same way as the plan route; limit caps the list.
    VJ_CHECK(request(port, "GET", "/vj/v1/advisor?cards=h100:1").status == 400);
    const json::Value limited = parse_body(request(port, "GET", "/vj/v1/advisor?limit=2"));
    VJ_CHECK(limited.get("entries")->arr.size() == 2);
    VJ_CHECK(parse_body(request(port, "GET", "/vj/v1/advisor?ctx=1")).get("context")->num == 512.0);
    const Resp post_advisor = request(port, "POST", "/vj/v1/advisor");
    VJ_CHECK(post_advisor.status == 405 && header(post_advisor, "allow") == "GET, HEAD");

    // ---- GET /vj/v1/advisor with external VJ-214 catalog (parameter + VEGAJET_CATALOG_PATH + fallback).
    {
        const std::string ext_path = (std::filesystem::temp_directory_path() / "vegajet_test_catalog_").string() + std::to_string(getpid()) + ".json";
        const std::string ext_sha = ext_path + ".sha256";
        const std::string ext_body =
            "{\n"
            "  \"schema\": \"vegajet-catalog/1\",\n"
            "  \"generated_at\": \"2026-12-01T00:00:00Z\",\n"
            "  \"models\": [\n"
            "    {\"id\": \"ornith-122b\", \"display_name\": \"Ornith-122B (A10B hybrid)\",\n"
            "     \"community_vj_eval\": [{\"quant\": \"Q5_K\", \"score\": 74}], \"status\": \"recommended\"},\n"
            "    {\"id\": \"custom-moe-40b\", \"display_name\": \"Custom-MoE-40B\", \"params_total_b\": 40,\n"
            "     \"params_active_b\": 6, \"layers\": 32, \"experts\": 64, \"top_k\": 4,\n"
            "     \"routed_expert_fraction\": 0.90, \"kv_kib_per_token_q8\": 48, \"status\": \"experimental\"}\n"
            "  ]\n"
            "}\n";
        {
            FILE* f = std::fopen(ext_path.c_str(), "wb");
            VJ_CHECK(f != nullptr);
            VJ_CHECK(std::fwrite(ext_body.data(), 1, ext_body.size(), f) == ext_body.size());
            std::fclose(f);
        }
        const std::string digest_hex =
            bundle::to_hex(bundle::sha256(reinterpret_cast<const uint8_t*>(ext_body.data()), ext_body.size()));
        {
            const std::string line = digest_hex + "  vegajet_test_catalog_" + std::to_string(getpid()) + ".json\n";
            FILE* f = std::fopen(ext_sha.c_str(), "wb");
            VJ_CHECK(f != nullptr);
            VJ_CHECK(std::fwrite(line.data(), 1, line.size(), f) == line.size());
            std::fclose(f);
        }

        ServerOptions ext_opt;
        ext_opt.port = 0;
        ext_opt.host = "127.0.0.1";
        ext_opt.model_id = "test-model";
        ext_opt.advisor_json = cli::advisor_handler("mi50-32:3", ext_path);
        const uint16_t eport = start_server(ext_opt);
        const Resp ext_resp = request(eport, "GET", "/vj/v1/advisor?cards=mi50-32:3&ctx=8192");
        VJ_CHECK(ext_resp.status == 200);
        const json::Value ext_json = parse_body(ext_resp);
        VJ_CHECK(body_string(ext_json, "catalog_source") == "external");
        VJ_CHECK(ext_json.get("catalog_verified") && ext_json.get("catalog_verified")->b);
        VJ_CHECK(ext_json.get("scores_measured") && ext_json.get("scores_measured")->b);
        VJ_CHECK(body_string(ext_json, "catalog_generated_at") == "2026-12-01T00:00:00Z");
        const auto* ext_entries = ext_json.get("entries");
        VJ_CHECK(ext_entries && ext_entries->is_array() && ext_entries->arr.size() == 2);
        bool saw_custom = false, saw_ornith = false;
        for (const auto& e : ext_entries->arr) {
            if (body_string(e, "id") == "custom-moe-40b") saw_custom = true;
            if (body_string(e, "id") == "ornith-122b") {
                saw_ornith = true;
                VJ_CHECK(e.get("scores_measured") && e.get("scores_measured")->b);
            }
        }
        VJ_CHECK(saw_custom && saw_ornith);

        // Tampered .sha256 manifest refuses external catalog and falls back cleanly to builtin.
        {
            const std::string bad_line = std::string(64, '0') + "  bad.json\n";
            FILE* f = std::fopen(ext_sha.c_str(), "wb");
            VJ_CHECK(f != nullptr);
            VJ_CHECK(std::fwrite(bad_line.data(), 1, bad_line.size(), f) == bad_line.size());
            std::fclose(f);
        }
        const json::Value tampered_json = parse_body(request(eport, "GET", "/vj/v1/advisor?cards=mi50-32:3"));
        VJ_CHECK(body_string(tampered_json, "catalog_source") == "builtin");
        VJ_CHECK(tampered_json.get("entries") && tampered_json.get("entries")->arr.size() == 8);

        // VEGAJET_CATALOG_PATH env var works without explicit parameter, and unsetting falls back to builtin.
        std::remove(ext_sha.c_str());
        ::setenv("VEGAJET_CATALOG_PATH", ext_path.c_str(), 1);
        const json::Value env_ext = parse_body(request(port, "GET", "/vj/v1/advisor?cards=mi50-32:3"));
        VJ_CHECK(body_string(env_ext, "catalog_source") == "external");
        VJ_CHECK(env_ext.get("catalog_verified") && !env_ext.get("catalog_verified")->b);
        VJ_CHECK(env_ext.get("entries") && env_ext.get("entries")->arr.size() == 2);
        ::unsetenv("VEGAJET_CATALOG_PATH");
        const json::Value env_unset = parse_body(request(port, "GET", "/vj/v1/advisor?cards=mi50-32:3"));
        VJ_CHECK(body_string(env_unset, "catalog_source") == "builtin");
        VJ_CHECK(env_unset.get("entries") && env_unset.get("entries")->arr.size() == 8);
        std::remove(ext_path.c_str());
    }

    // ---- CORS: no wildcard, same-origin only by default, an exact allow-list opts in.
    const std::string evil_origin = "Origin: http://evil.test\r\n";
    VJ_CHECK(header(request(port, "GET", "/health", evil_origin), "access-control-allow-origin").empty());
    VJ_CHECK(header(request(port, "GET", "/vj/v1/rig"), "access-control-allow-origin").empty());
    VJ_CHECK(request(port, "GET", "/health").body.find("*") == std::string::npos);
    const Resp preflight_default = request(port, "OPTIONS", "/v1/chat/completions", evil_origin);
    VJ_CHECK(preflight_default.status == 204);
    VJ_CHECK(header(preflight_default, "access-control-allow-origin").empty());
    VJ_CHECK(header(preflight_default, "access-control-allow-methods").find("POST") != std::string::npos);
    // The old unconditional wildcard is gone: no response carries a CORS header unless the origin is listed.
    VJ_CHECK(header(request(port, "GET", "/vj/v1/advisor"), "access-control-allow-origin").empty());

    ServerOptions scoped;
    scoped.port = 0;
    scoped.host = "127.0.0.1";
    scoped.model_id = "test-model";
    scoped.api_key = "test-key";
    scoped.cors_origins = {"http://ui.test:3000"};
    scoped.rig_json = cli::rig_handler(fixtures + "/mi50_32_x1", scoped.model_id);
    const uint16_t cport = start_server(scoped);
    const std::string allowed_origin = "Origin: http://ui.test:3000\r\n";
    const Resp allowed = request(cport, "GET", "/vj/v1/rig", allowed_origin + "Authorization: Bearer test-key\r\n");
    VJ_CHECK(allowed.status == 200);
    VJ_CHECK(header(allowed, "access-control-allow-origin") == "http://ui.test:3000");
    VJ_CHECK(header(allowed, "vary").find("Origin") != std::string::npos);
    const Resp other = request(cport, "GET", "/vj/v1/rig", evil_origin + "Authorization: Bearer test-key\r\n");
    VJ_CHECK(other.status == 200);
    VJ_CHECK(header(other, "access-control-allow-origin").empty());
    // A preflight carries no credentials: it must be answered before the key check, for a listed origin only.
    const Resp preflight = request(cport, "OPTIONS", "/v1/chat/completions", allowed_origin);
    VJ_CHECK(preflight.status == 204);
    VJ_CHECK(header(preflight, "access-control-allow-origin") == "http://ui.test:3000");
    VJ_CHECK(header(preflight, "access-control-allow-headers").find("Authorization") != std::string::npos);
    const Resp preflight_evil = request(cport, "OPTIONS", "/v1/chat/completions", evil_origin);
    VJ_CHECK(preflight_evil.status == 204);
    VJ_CHECK(header(preflight_evil, "access-control-allow-origin").empty());

    // ---- cors::parse_list / resolve: exact origins only, flag > env > file.
    {
        std::vector<std::string> list;
        std::string cerr;
        VJ_CHECK(cors::parse_list(" https://a.test:8443 , https://a.test:8443,http://b.test/ ", list, &cerr));
        VJ_CHECK(list.size() == 2 && list[0] == "https://a.test:8443" && list[1] == "http://b.test");
        list.clear();
        VJ_CHECK(cors::parse_list("", list, &cerr) && list.empty());
        for (const char* bad : {"*", "https://a.test/path", "ftp://a.test", "https://a.test:0", "https://a.test:*"}) {
            list.clear();
            VJ_CHECK(!cors::parse_list(bad, list, &cerr) && !cerr.empty());
        }
        cors::Layers layers;
        layers.file = "https://file.test";
        layers.env = "https://env.test";
        layers.flag = "https://flag.test";
        std::string source;
        VJ_CHECK(cors::resolve(layers, list, &source, &cerr) && source == "flag" && list.size() == 1 &&
                 list[0] == "https://flag.test");
        VJ_CHECK(cors::resolve(layers, list, &source, &cerr) && cors::allowed(list, "https://flag.test"));
        VJ_CHECK(!cors::allowed(list, "https://flag.test.evil"));
        layers.flag.clear();
        VJ_CHECK(cors::resolve(layers, list, &source, &cerr) && source == "env" && list[0] == "https://env.test");
        layers.env.clear();
        VJ_CHECK(cors::resolve(layers, list, &source, &cerr) && source == "file");
        layers.file.clear();
        VJ_CHECK(cors::resolve(layers, list, &source, &cerr) && source.empty() && list.empty());
        layers.flag = "not-an-origin";
        VJ_CHECK(!cors::resolve(layers, list, &source, &cerr)); // a bad flag never falls through to the next layer
    }

    // ---- HEAD has headers only; unknown paths are refused before any handler runs.
    const Resp head = request(port, "HEAD", "/vj/v1/rig");
    VJ_CHECK(head.status == 200);
    VJ_CHECK(head.body.empty());
    VJ_CHECK(std::stoul(header(head, "content-length")) == rig.body.size());
    VJ_CHECK(request(port, "GET", "/vj/v1/nope").status == 404);
    VJ_CHECK(request(port, "POST", "/vj/v1/nope", json_ct, "{}").status == 405);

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
    keyed.plan_json = cli::plan_handler(model, keyed.model_id, "mi50-32:3");
    keyed.advisor_jobs = cli::advisor_jobs_handler("mi50-32:3");
    const uint16_t kport = start_server(keyed);
    for (const char* path : {"/vj/v1/rig", "/vj/v1/plan?cards=mi50-32:1", "/vj/v1/advisor", "/vj/v1/advisor/jobs", "/vj/v1/logs"})
        VJ_CHECK(request(kport, "GET", path).status == 401);
    VJ_CHECK(request(kport, "POST", "/vj/v1/advisor/jobs", "Content-Type: application/json\r\n",
                     "{\"action\":\"pull\",\"model_id\":\"ornith-122b\"}")
                 .status == 401);
    // POST /vj/v1/plan with no handler configured is a 501, and the key check comes first.
    VJ_CHECK(request(kport, "POST", "/vj/v1/plan", "Content-Type: application/json\r\n", "{}").status == 401);
    const std::string bearer = "Authorization: Bearer " + std::string("test-key") + "\r\n";
    VJ_CHECK(request(kport, "GET", "/vj/v1/rig", bearer).status == 200);
    VJ_CHECK(request(kport, "GET", "/vj/v1/advisor/jobs", bearer).status == 200);
    const Resp keyed_job = request(kport, "POST", "/vj/v1/advisor/jobs", bearer + "Content-Type: application/json\r\n",
                                   "{\"action\":\"pull\",\"model_id\":\"ornith-122b\"}");
    VJ_CHECK(keyed_job.status == 202);
    const Resp post_unset = request(kport, "POST", "/vj/v1/plan", bearer + "Content-Type: application/json\r\n",
                                    "{\"cards\":\"mi50-32:1\"}");
    VJ_CHECK(post_unset.status == 501);
    VJ_CHECK(post_unset.body.find("plan data source is not configured") != std::string::npos);
    VJ_CHECK(request(kport, "GET", "/vj/v1/logs", "Authorization: Bearer wrong\r\n").status == 401);

    // ---- VJ-215: /vj/v1/advisor/jobs (POST/GET/list/DELETE, 400/404/405/413/501, bounded 64 history).
    {
        // Unconfigured server returns 501.
        VJ_CHECK(request(nport, "GET", "/vj/v1/advisor/jobs").status == 501);

        // Empty list initially.
        const Resp list0 = request(port, "GET", "/vj/v1/advisor/jobs");
        VJ_CHECK(list0.status == 200);
        VJ_CHECK(header(list0, "cache-control") == "no-store");
        const json::Value list0_json = parse_body(list0);
        VJ_CHECK(list0_json.get("jobs") && list0_json.get("jobs")->is_array() && list0_json.get("jobs")->arr.empty());

        // POST plan job executes immediately via C++ planner -> 202 Accepted, status "completed".
        const Resp plan_job = request(port, "POST", "/vj/v1/advisor/jobs", json_ct,
                                      "{\"action\":\"plan\",\"model_id\":\"ornith-122b\",\"cards\":\"mi50-32:3\",\"context\":8192}");
        VJ_CHECK(plan_job.status == 202);
        const json::Value pj = parse_body(plan_job);
        const std::string pj_id = body_string(pj, "id");
        VJ_CHECK(pj_id == "advjob-1");
        VJ_CHECK(body_string(pj, "action") == "plan");
        VJ_CHECK(body_string(pj, "model_id") == "ornith-122b");
        VJ_CHECK(body_string(pj, "status") == "completed");
        VJ_CHECK(pj.get("created_ms") && pj.get("created_ms")->is_number() && pj.get("created_ms")->num > 0);
        VJ_CHECK(pj.get("result") && pj.get("result")->is_object());
        VJ_CHECK(pj.get("result")->get("plan") && pj.get("result")->get("plan")->is_object());

        // POST pull & bench jobs -> 202 Accepted; a pull without a catalog names the CLI, bench stays queued.
        const Resp pull_job = request(port, "POST", "/vj/v1/advisor/jobs", json_ct,
                                      "{\"action\":\"pull\",\"model_id\":\"qwen3-32b\",\"params\":{\"cards\":\"mi50-32:1\"}}");
        VJ_CHECK(pull_job.status == 202);
        const json::Value pullj = parse_body(pull_job);
        VJ_CHECK(body_string(pullj, "id") == "advjob-2");
        VJ_CHECK(body_string(pullj, "status") == "failed");
        VJ_CHECK(pullj.get("result") && pullj.get("result")->is_object());

        const Resp bench_job = request(port, "POST", "/vj/v1/advisor/jobs", json_ct,
                                       "{\"action\":\"bench\",\"model_id\":\"llama-3.3-70b\"}");
        VJ_CHECK(bench_job.status == 202);
        VJ_CHECK(body_string(parse_body(bench_job), "id") == "advjob-3");
        VJ_CHECK(body_string(parse_body(bench_job), "status") == "queued");

        // GET list returns all 3 jobs.
        const Resp list3 = request(port, "GET", "/vj/v1/advisor/jobs");
        VJ_CHECK(list3.status == 200);
        VJ_CHECK(parse_body(list3).get("jobs")->arr.size() == 3);

        // GET single job by id + 404 for unknown id.
        const Resp get1 = request(port, "GET", "/vj/v1/advisor/jobs/" + pj_id);
        VJ_CHECK(get1.status == 200);
        VJ_CHECK(body_string(parse_body(get1), "id") == pj_id);
        VJ_CHECK(request(port, "GET", "/vj/v1/advisor/jobs/does-not-exist").status == 404);

        // DELETE removes job and returns 200; subsequent GET/DELETE return 404.
        const Resp del2 = request(port, "DELETE", "/vj/v1/advisor/jobs/advjob-2");
        VJ_CHECK(del2.status == 200);
        const json::Value del2_json = parse_body(del2);
        VJ_CHECK(body_string(del2_json, "status") == "cancelled");
        VJ_CHECK(del2_json.get("deleted") && del2_json.get("deleted")->b);
        VJ_CHECK(request(port, "GET", "/vj/v1/advisor/jobs/advjob-2").status == 404);
        VJ_CHECK(request(port, "DELETE", "/vj/v1/advisor/jobs/advjob-2").status == 404);

        // Validation errors -> 400 / 405 / 413.
        VJ_CHECK(request(port, "POST", "/vj/v1/advisor/jobs", json_ct, "{\"action\":\"nuke\",\"model_id\":\"x\"}").status == 400);
        VJ_CHECK(request(port, "POST", "/vj/v1/advisor/jobs", json_ct, "{\"action\":\"plan\"}").status == 400);
        VJ_CHECK(request(port, "POST", "/vj/v1/advisor/jobs", json_ct, "{\"action\":\"plan\",\"model_id\":\"\"}").status == 400);
        VJ_CHECK(request(port, "POST", "/vj/v1/advisor/jobs", json_ct, "{\"action\":\"plan\",\"model_id\":\"ornith-122b\",\"cards\":\"h100:1\"}").status == 400);
        VJ_CHECK(request(port, "POST", "/vj/v1/advisor/jobs", json_ct, "{\"action\":\"plan\",\"model_id\":\"ornith-122b\",\"context\":10}").status == 400);
        VJ_CHECK(request(port, "POST", "/vj/v1/advisor/jobs", json_ct, "{\"action\":\"plan\",\"model_id\":\"ornith-122b\",\"extra\":1}").status == 400);
        VJ_CHECK(request(port, "POST", "/vj/v1/advisor/jobs", json_ct, "{").status == 400);
        VJ_CHECK(request(port, "POST", "/vj/v1/advisor/jobs", json_ct, "").status == 400);
        VJ_CHECK(request(port, "POST", "/vj/v1/advisor/jobs", json_ct, "{\"action\":\"pull\",\"model_id\":\"" + std::string(5000, 'x') + "\"}").status == 413);
        const Resp del_root = request(port, "DELETE", "/vj/v1/advisor/jobs");
        VJ_CHECK(del_root.status == 405 && header(del_root, "allow") == "GET, HEAD, POST");
        const Resp post_item = request(port, "POST", "/vj/v1/advisor/jobs/advjob-1", json_ct, "{}");
        VJ_CHECK(post_item.status == 405 && header(post_item, "allow") == "GET, HEAD, DELETE");

        // Bounded history: pushing 70 jobs keeps at most 64.
        for (int i = 0; i < 70; ++i) {
            const Resp r = request(port, "POST", "/vj/v1/advisor/jobs", json_ct,
                                   "{\"action\":\"bench\",\"model_id\":\"qwen3-32b\"}");
            VJ_CHECK(r.status == 202);
        }
        const Resp list_bounded = request(port, "GET", "/vj/v1/advisor/jobs");
        VJ_CHECK(list_bounded.status == 200);
        VJ_CHECK(parse_body(list_bounded).get("jobs")->arr.size() == 64);
        VJ_CHECK(request(port, "GET", "/vj/v1/advisor/jobs/advjob-1").status == 404); // evicted
    }

    std::printf("test_server_vj_api: ok (rig 200, plan GET+POST with checked bodies (400/413/422/404/501) and an "
                "IQ3_XXS/IQ2_S source planned, plan 200, advisor ranking + goal filter (400 unknown) + advisor/jobs "
                "CRUD/bounded-64 + mock pull served + honest CLI pull, CORS allow-list without wildcard, "
                "logs ring %zu with redaction, key-gated, HEAD/405/404)\n",
                kLogRingCapacity);
    return 0;
}

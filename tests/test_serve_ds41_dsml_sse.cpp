// SPDX-License-Identifier: AGPL-3.0-only
// Focused CPU regression for spaced-DSML OpenAI tool_calls streaming on the DeepSeek-V4.1 chat path.
#include "core/json_lite.hpp"
#include "core/server.hpp"
#include "tests/test_common.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <cstdio>
#include <map>
#include <mutex>
#include <string>

using namespace vegajet;
using namespace vegajet::serve;

namespace {

struct Script {
    std::mutex mu;
    std::string text;
    GenerateResult operator()(const GenerateRequest&, const TokenSink& sink) {
        std::string t;
        { std::lock_guard<std::mutex> lk(mu); t = text; }
        for (size_t i = 0, k = 0; i < t.size(); i += k) {
            k = 1 + (i * 7 + 3) % 3;  // 1..3-byte pieces split every marker
            if (!sink(std::string_view(t).substr(i, k))) break;
        }
        GenerateResult res;
        res.finish = FinishReason::Stop;
        return res;
    }
};

int connect_local(uint16_t port) {
    const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    VJ_CHECK(fd >= 0);
    timeval tv{10, 0};
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    sockaddr_in a{};
    a.sin_family = AF_INET;
    a.sin_port = htons(port);
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    VJ_CHECK(::connect(fd, reinterpret_cast<sockaddr*>(&a), sizeof(a)) == 0);
    return fd;
}

struct Resp { int status = 0; std::string body; };

Resp post(uint16_t port, const std::string& body) {
    const int fd = connect_local(port);
    const std::string req = "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n"
                            "Content-Type: application/json\r\nContent-Length: " + std::to_string(body.size()) + "\r\n\r\n" + body;
    for (size_t off = 0; off < req.size();) {
        const ssize_t n = ::send(fd, req.data() + off, req.size() - off, MSG_NOSIGNAL);
        VJ_CHECK(n > 0);
        off += static_cast<size_t>(n);
    }
    std::string all;
    char buf[8192];
    for (ssize_t n; (n = ::recv(fd, buf, sizeof(buf), 0)) > 0;) all.append(buf, static_cast<size_t>(n));
    ::close(fd);
    Resp r;
    const size_t he = all.find("\r\n\r\n");
    VJ_CHECK(he != std::string::npos);
    r.status = std::atoi(all.c_str() + all.find(' ') + 1);
    r.body = all.substr(he + 4);
    return r;
}

json::Value parse(const std::string& s) {
    json::Value v;
    if (!json::parse(s, v)) { std::fprintf(stderr, "bad JSON: %s\n", s.c_str()); VJ_CHECK(false); }
    return v;
}

struct Call { std::string id, type, name, args; int headers = 0; };
struct Stream {
    std::string content, reasoning, finish;
    std::map<int, Call> calls;
    bool done = false;
};

Stream parse_sse(const std::string& body) {
    Stream s;
    for (size_t pos = 0; pos < body.size();) {
        const size_t e = body.find("\n\n", pos);
        VJ_CHECK(e != std::string::npos);
        const std::string ev = body.substr(pos, e - pos);
        pos = e + 2;
        VJ_CHECK(ev.rfind("data: ", 0) == 0 && !s.done);
        if (ev == "data: [DONE]") { s.done = true; continue; }
        const json::Value c = parse(ev.substr(6));
        const auto& ch = c.get("choices")->arr;
        if (ch.empty()) continue;
        if (const auto* f = ch[0].get("finish_reason"); f && f->is_string()) s.finish = f->str;
        const json::Value* d = ch[0].get("delta");
        if (const auto* x = d->get("content"); x && x->is_string()) s.content += x->str;
        if (const auto* x = d->get("reasoning_content"); x && x->is_string()) s.reasoning += x->str;
        if (const auto* tc = d->get("tool_calls"); tc) {
            VJ_CHECK(tc->is_array() && tc->arr.size() == 1);
            const json::Value& t = tc->arr[0];
            Call& cl = s.calls[static_cast<int>(t.get("index")->num)];
            if (const auto* id = t.get("id")) { cl.id = id->str; cl.type = t.get("type")->str; ++cl.headers; }
            const json::Value* fn = t.get("function");
            if (const auto* n = fn->get("name")) cl.name = n->str;
            cl.args += fn->get("arguments")->str;
        }
    }
    VJ_CHECK(s.done);
    return s;
}

const std::string kTools =
    R"("tools":[{"type":"function","function":{"name":"get_weather","description":"Weather now","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}},)"
    R"({"type":"function","function":{"name":"search","parameters":{"type":"object","properties":{"q":{"type":"string"}}}}}])";
const std::string kUser = R"("messages":[{"role":"user","content":"Weather in Paris?"}])";

}  // namespace

int main() {
    Script gen;
    ServerOptions opt;
    opt.port = 0;
    opt.workers = 1;
    opt.ds41_chat = true;  // DeepSeek-V4.1 native chat/DSML path
    OpenAiServer srv(opt, [&](const GenerateRequest& r, const TokenSink& s) { return gen(r, s); });
    std::string err;
    VJ_CHECK(srv.start(&err));
    const uint16_t port = srv.port();
    auto set = [&](const std::string& t) { std::lock_guard<std::mutex> lk(gen.mu); gen.text = t; };

    // Spaced DSML: spaces around the marker and inside tag names, fragmented across token pieces.
    const std::string calls =
        "< \xEF\xBD\x9C DSML \xEF\xBD\x9C function_calls >\n"
        "< \xEF\xBD\x9C DSML \xEF\xBD\x9C invoke name=\"get_weather\" >\n"
        "< \xEF\xBD\x9C DSML \xEF\xBD\x9C parameter name=\"city\" string=\"true\" >Paris</ \xEF\xBD\x9C DSML \xEF\xBD\x9C parameter >\n"
        "</ \xEF\xBD\x9C DSML \xEF\xBD\x9C invoke >\n</ \xEF\xBD\x9C DSML \xEF\xBD\x9C function_calls >";
    set("<think>Check the forecast.</think>\n\n" + calls);
    for (const bool stream : {true, false}) {
        const Resp res = post(port, "{" + kUser + "," + kTools + (stream ? ",\"stream\":true}" : ",\"stream\":false}"));
        VJ_CHECK(res.status == 200 && res.body.find("DSML") == std::string::npos);
        if (stream) {
            const Stream parsed = parse_sse(res.body);
            VJ_CHECK(parsed.reasoning == "Check the forecast." && parsed.content.empty() && parsed.finish == "tool_calls");
            VJ_CHECK(parsed.calls.size() == 1 && parsed.calls.count(0) == 1);
            const Call& c = parsed.calls.at(0);
            VJ_CHECK(c.headers == 1 && c.id.rfind("call_", 0) == 0 && c.type == "function" &&
                     c.name == "get_weather" && c.args == "{\"city\":\"Paris\"}");
        } else {
            const auto parsed = parse(res.body);
            const auto& choice = parsed.get("choices")->arr[0];
            const auto* msg = choice.get("message");
            VJ_CHECK(choice.get("finish_reason")->str == "tool_calls" && msg->get("content")->is_null() &&
                     msg->get("reasoning_content")->str == "Check the forecast.");
            const auto& tc = msg->get("tool_calls")->arr;
            VJ_CHECK(tc.size() == 1 && tc[0].get("type")->str == "function");
            const auto* fn = tc[0].get("function");
            VJ_CHECK(fn->get("name")->str == "get_weather" && parse(fn->get("arguments")->str).get("city")->str == "Paris");
        }
    }

    // Named tool_choice continuation with the native DSML prefix split across pieces.
    set("<\xEF\xBD\x9C""DSML\xEF\xBD\x9C parameter name=\"q\" string=\"true\">test</\xEF\xBD\x9C""DSML\xEF\xBD\x9C parameter>"
        "</\xEF\xBD\x9C""DSML\xEF\xBD\x9C invoke></\xEF\xBD\x9C""DSML\xEF\xBD\x9C calls>");
    const Stream named = parse_sse(post(port, "{" + kUser + "," + kTools +
        R"(,"tool_choice":{"type":"function","function":{"name":"search"}},"stream":true})").body);
    VJ_CHECK(named.content.empty() && named.finish == "tool_calls" && named.calls.size() == 1 &&
             named.calls.at(0).name == "search" && named.calls.at(0).args == "{\"q\":\"test\"}");
    srv.stop();
    std::puts("test_serve_ds41_dsml_sse: spaced DSML OpenAI tool_calls streaming PASS");
    return 0;
}

// SPDX-License-Identifier: AGPL-3.0-only
// VJ-202: HTTP wire logprobs / top_logprobs on /v1/chat/completions and /v1/completions (CPU/mock, loopback).
#include "core/engine_interface.hpp"
#include "core/json_lite.hpp"
#include "core/server.hpp"
#include "core/server_engine_adapter.hpp"
#include "tests/test_common.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <string>
#include <vector>

using namespace vegajet;
using namespace vegajet::serve;

namespace {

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

void send_all(int fd, const std::string& s) {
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

Resp post_json(uint16_t port, const std::string& path, const std::string& body) {
    const int fd = connect_local(port);
    VJ_CHECK(fd >= 0);
    const std::string req = "POST " + path +
                            " HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\n"
                            "Connection: close\r\nContent-Length: " +
                            std::to_string(body.size()) + "\r\n\r\n" + body;
    send_all(fd, req);
    std::string raw;
    char buf[8192];
    while (true) {
        const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n <= 0) break;
        raw.append(buf, static_cast<size_t>(n));
    }
    ::close(fd);
    const size_t sep = raw.find("\r\n\r\n");
    VJ_CHECK(sep != std::string::npos);
    Resp r;
    const std::string head = raw.substr(0, sep);
    r.status = std::atoi(head.c_str() + head.find(' ') + 1);
    r.body = raw.substr(sep + 4);
    return r;
}

json::Value parse_json(const std::string& s) {
    json::Value v;
    VJ_CHECK(json::parse(s, v));
    return v;
}

std::vector<std::string> split_sse_data(const std::string& body) {
    std::vector<std::string> out;
    size_t pos = 0;
    while (pos < body.size()) {
        size_t eol = body.find('\n', pos);
        if (eol == std::string::npos) eol = body.size();
        std::string line = body.substr(pos, eol - pos);
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.rfind("data: ", 0) == 0) out.push_back(line.substr(6));
        pos = eol + 1;
    }
    return out;
}

} // namespace

int main() {
    MockEngine mock("vegajet-mock-logprobs");
    ServerOptions opt;
    opt.host = "127.0.0.1";
    opt.port = 0;
    opt.model_id = "vegajet-mock-logprobs";

    OpenAiServer srv(opt, make_engine_generate_fn(mock));
    std::string err;
    VJ_CHECK(srv.start(&err));
    const uint16_t port = srv.port();

    // 1. Default /v1/chat/completions (logprobs omitted): NO "logprobs" key in choices[0].
    {
        const Resp r = post_json(port, "/v1/chat/completions",
                                 "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"max_tokens\":8}");
        VJ_CHECK(r.status == 200);
        const json::Value j = parse_json(r.body);
        const auto* ch = j.get("choices");
        VJ_CHECK(ch && ch->is_array() && ch->arr.size() == 1);
        VJ_CHECK(ch->arr[0].get("logprobs") == nullptr);
        VJ_CHECK(r.body.find("\"logprobs\"") == std::string::npos);
    }

    // 2. Default /v1/chat/completions streaming (logprobs omitted): NO "logprobs" key in chunks.
    {
        const Resp r = post_json(port, "/v1/chat/completions",
                                 "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"max_tokens\":4,\"stream\":true}");
        VJ_CHECK(r.status == 200);
        VJ_CHECK(r.body.find("\"logprobs\"") == std::string::npos);
        VJ_CHECK(r.body.find("data: [DONE]") != std::string::npos);
    }

    // 3. /v1/chat/completions with logprobs=true, top_logprobs=3 (non-streaming).
    {
        const Resp r = post_json(port, "/v1/chat/completions",
                                 "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"max_tokens\":8,"
                                 "\"logprobs\":true,\"top_logprobs\":3}");
        VJ_CHECK(r.status == 200);
        const json::Value j = parse_json(r.body);
        const auto* ch = j.get("choices");
        VJ_CHECK(ch && ch->is_array() && ch->arr.size() == 1);
        const auto* lp = ch->arr[0].get("logprobs");
        VJ_CHECK(lp && lp->is_object());
        const auto* content = lp->get("content");
        VJ_CHECK(content && content->is_array() && content->arr.size() == 8);
        for (const auto& item : content->arr) {
            const auto* tok = item.get("token");
            const auto* val = item.get("logprob");
            const auto* bytes = item.get("bytes");
            const auto* top = item.get("top_logprobs");
            VJ_CHECK(tok && tok->is_string() && !tok->str.empty());
            VJ_CHECK(val && val->is_number() && std::isfinite(val->num) && val->num <= 0.0);
            VJ_CHECK(bytes && bytes->is_array() && bytes->arr.size() == tok->str.size());
            VJ_CHECK(top && top->is_array() && top->arr.size() == 3);
            for (const auto& t : top->arr) {
                VJ_CHECK(t.get("token") && t.get("token")->is_string());
                VJ_CHECK(t.get("logprob") && t.get("logprob")->is_number() && t.get("logprob")->num <= 0.0);
                VJ_CHECK(t.get("bytes") && t.get("bytes")->is_array());
            }
        }
    }

    // 4. /v1/chat/completions with logprobs=true, top_logprobs=0 -> empty top_logprobs array per token.
    {
        const Resp r = post_json(port, "/v1/chat/completions",
                                 "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"max_tokens\":4,"
                                 "\"logprobs\":true,\"top_logprobs\":0}");
        VJ_CHECK(r.status == 200);
        const json::Value j = parse_json(r.body);
        const auto* content = j.get("choices")->arr[0].get("logprobs")->get("content");
        VJ_CHECK(content && content->is_array() && content->arr.size() == 4);
        for (const auto& item : content->arr) {
            VJ_CHECK(item.get("top_logprobs") && item.get("top_logprobs")->arr.empty());
        }
    }

    // 5. /v1/chat/completions streaming with logprobs=true, top_logprobs=2.
    {
        const Resp r = post_json(port, "/v1/chat/completions",
                                 "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"max_tokens\":4,"
                                 "\"stream\":true,\"logprobs\":true,\"top_logprobs\":2}");
        VJ_CHECK(r.status == 200);
        const auto events = split_sse_data(r.body);
        VJ_CHECK(events.size() >= 3);
        VJ_CHECK(events.back() == "[DONE]");
        size_t content_chunks = 0;
        for (size_t i = 0; i + 1 < events.size(); ++i) {
            const json::Value ev = parse_json(events[i]);
            const auto* c0 = &ev.get("choices")->arr[0];
            const auto* delta = c0->get("delta");
            const auto* lp = c0->get("logprobs");
            VJ_CHECK(lp != nullptr);
            if (delta->get("content") && delta->get("content")->is_string() && !delta->get("content")->str.empty()) {
                ++content_chunks;
                VJ_CHECK(lp->is_object());
                const auto* arr = lp->get("content");
                VJ_CHECK(arr && arr->is_array() && !arr->arr.empty());
                VJ_CHECK(arr->arr[0].get("top_logprobs")->arr.size() == 2);
            } else {
                VJ_CHECK(lp->is_null());
            }
        }
        VJ_CHECK(content_chunks == 4);
    }

    // 6. /v1/chat/completions validation errors -> 400.
    VJ_CHECK(post_json(port, "/v1/chat/completions",
                       "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"logprobs\":\"yes\"}")
                 .status == 400);
    VJ_CHECK(post_json(port, "/v1/chat/completions",
                       "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"logprobs\":true,\"top_logprobs\":-1}")
                 .status == 400);
    VJ_CHECK(post_json(port, "/v1/chat/completions",
                       "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"logprobs\":true,\"top_logprobs\":21}")
                 .status == 400);
    VJ_CHECK(post_json(port, "/v1/chat/completions",
                       "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"logprobs\":true,\"top_logprobs\":2.5}")
                 .status == 400);
    VJ_CHECK(post_json(port, "/v1/chat/completions",
                       "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"top_logprobs\":3}")
                 .status == 400);

    // 7. /v1/completions default (no logprobs) -> object=="text_completion", logprobs==null.
    {
        const Resp r = post_json(port, "/v1/completions", "{\"prompt\":\"Hello\",\"max_tokens\":8}");
        VJ_CHECK(r.status == 200);
        const json::Value j = parse_json(r.body);
        VJ_CHECK(j.get("object") && j.get("object")->str == "text_completion");
        const auto& c0 = j.get("choices")->arr[0];
        VJ_CHECK(c0.get("text") && c0.get("text")->str == "Hello from VegaJet mock engine on CPU.");
        VJ_CHECK(c0.get("logprobs") && c0.get("logprobs")->is_null());
    }

    // 8. /v1/completions with logprobs=3 (int, non-streaming).
    {
        const Resp r = post_json(port, "/v1/completions", "{\"prompt\":\"Hello\",\"max_tokens\":5,\"logprobs\":3}");
        VJ_CHECK(r.status == 200);
        const json::Value j = parse_json(r.body);
        const auto* lp = j.get("choices")->arr[0].get("logprobs");
        VJ_CHECK(lp && lp->is_object());
        const auto* tokens = lp->get("tokens");
        const auto* tlps = lp->get("token_logprobs");
        const auto* tops = lp->get("top_logprobs");
        const auto* offs = lp->get("text_offset");
        VJ_CHECK(tokens && tokens->arr.size() == 5);
        VJ_CHECK(tlps && tlps->arr.size() == 5);
        VJ_CHECK(tops && tops->arr.size() == 5);
        VJ_CHECK(offs && offs->arr.size() == 5);
        size_t expected_off = 0;
        for (size_t i = 0; i < 5; ++i) {
            VJ_CHECK(tlps->arr[i].is_number() && tlps->arr[i].num <= 0.0);
            VJ_CHECK(tops->arr[i].is_object() && tops->arr[i].obj.size() == 3);
            VJ_CHECK(offs->arr[i].num == static_cast<double>(expected_off));
            expected_off += tokens->arr[i].str.size();
        }
    }

    // 9. /v1/completions with logprobs=true (bool) and streaming SSE.
    {
        const Resp r = post_json(port, "/v1/completions",
                                 "{\"prompt\":\"Hello\",\"max_tokens\":4,\"stream\":true,\"logprobs\":2}");
        VJ_CHECK(r.status == 200);
        const auto events = split_sse_data(r.body);
        VJ_CHECK(events.size() >= 5); // 4 token chunks + finish chunk + [DONE]
        VJ_CHECK(events.back() == "[DONE]");
        size_t tok_chunks = 0;
        double prev_off = -1.0;
        for (size_t i = 0; i + 1 < events.size(); ++i) {
            const json::Value ev = parse_json(events[i]);
            VJ_CHECK(ev.get("object") && ev.get("object")->str == "text_completion");
            const auto& c0 = ev.get("choices")->arr[0];
            if (c0.get("finish_reason")->is_null()) {
                ++tok_chunks;
                const auto* lp = c0.get("logprobs");
                VJ_CHECK(lp && lp->is_object());
                VJ_CHECK(lp->get("tokens")->arr.size() == 1);
                VJ_CHECK(lp->get("top_logprobs")->arr[0].obj.size() == 2);
                const double off = lp->get("text_offset")->arr[0].num;
                VJ_CHECK(off > prev_off);
                prev_off = off;
            } else {
                VJ_CHECK(c0.get("logprobs")->is_null());
            }
        }
        VJ_CHECK(tok_chunks == 4);
    }

    // 10. /v1/completions validation errors -> 400.
    VJ_CHECK(post_json(port, "/v1/completions", "{\"max_tokens\":4}").status == 400);
    VJ_CHECK(post_json(port, "/v1/completions", "{\"prompt\":\"x\",\"logprobs\":-1}").status == 400);
    VJ_CHECK(post_json(port, "/v1/completions", "{\"prompt\":\"x\",\"logprobs\":21}").status == 400);
    VJ_CHECK(post_json(port, "/v1/completions", "{\"prompt\":\"x\",\"logprobs\":\"bad\"}").status == 400);
    VJ_CHECK(post_json(port, "/v1/completions", "{\"prompt\":\"x\",\"top_logprobs\":25}").status == 400);
    VJ_CHECK(post_json(port, "/v1/completions", "{\"prompt\":\"x\",\"logprobs\":false,\"top_logprobs\":2}").status == 400);

    srv.stop();
    std::printf("test_server_logprobs: ok (chat + completions logprobs/top_logprobs, streaming + non-streaming, "
                "default omitted, out-of-range 400)\n");
    return 0;
}

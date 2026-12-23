// SPDX-License-Identifier: AGPL-3.0-only
// VJ-215 step 2: the server serves the embedded web UI (ui/) on loopback, CPU only, no model.
//
// Boots core/server on an ephemeral 127.0.0.1 port with a stub GenerateFn and checks the static asset
// contract: GET / is HTML with the strict CSP (no external sources), GET /ui/app.js and /app.js are the
// same JavaScript, /style.css is CSS, unknown and traversal-looking /ui/* paths are 404, HEAD has no body,
// a matching If-None-Match gets 304, and the assets stay reachable without the API key while /health and
// /v1/* still require it.
#include "core/server.hpp"
#include "tests/test_common.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <memory>
#include <string>
#include <thread>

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

bool has_header(const Resp& r, const std::string& name) { return r.headers.count(name) != 0; }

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
        if (n <= 0) { ::close(fd); VJ_CHECK(false); }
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
    } else {  // 304 and close-delimited bodies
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

uint16_t start_server(const ServerOptions& in) {
    auto srv = std::make_shared<OpenAiServer>(in, stub_gen);
    std::string err;
    VJ_CHECK(srv->start(&err));
    const uint16_t port = srv->port();
    VJ_CHECK(port != 0);
    // Leak the server object into a static so it outlives main's stack frame; the process exits after the checks.
    static std::shared_ptr<OpenAiServer> keep;
    keep = srv;
    return port;
}

}  // namespace

int main() {
    ServerOptions opt;
    opt.port = 0;
    opt.host = "127.0.0.1";
    const uint16_t port = start_server(opt);

    // ---- GET / : the app shell, as HTML, with the strict CSP and no external source.
    const Resp index = request(port, "GET", "/");
    VJ_CHECK(index.status == 200);
    VJ_CHECK(index.body.find("<details id=\"telemetry\">") != std::string::npos);
    VJ_CHECK(header(index, "content-type") == "text/html; charset=utf-8");
    VJ_CHECK(header(index, "cache-control") == "no-cache");
    VJ_CHECK(header(index, "x-content-type-options") == "nosniff");
    VJ_CHECK(has_header(index, "etag"));
    VJ_CHECK(header(index, "etag").size() > 2 && header(index, "etag")[0] == '"');
    VJ_CHECK(index.body.rfind("<!DOCTYPE html>", 0) == 0);
    VJ_CHECK(index.body.find("SPDX-License-Identifier: AGPL-3.0-only") != std::string::npos);
    VJ_CHECK(index.body.find("<title>VegaJet</title>") != std::string::npos);
    const std::string csp = header(index, "content-security-policy");
    VJ_CHECK(csp.find("default-src 'none'") != std::string::npos);
    VJ_CHECK(csp.find("script-src 'self'") != std::string::npos);
    VJ_CHECK(csp.find("style-src 'self'") != std::string::npos);
    VJ_CHECK(csp.find("connect-src 'self'") != std::string::npos);
    VJ_CHECK(csp.find("frame-ancestors 'none'") != std::string::npos);
    // Strict CSP: no wildcard or external origin anywhere in the policy.
    VJ_CHECK(csp.find("http:") == std::string::npos && csp.find("https:") == std::string::npos);
    VJ_CHECK(csp.find(" *") == std::string::npos);

    // ---- GET /ui/app.js and /app.js: same JavaScript, correct type (index.html loads the relative URL).
    const Resp js = request(port, "GET", "/ui/app.js");
    VJ_CHECK(js.status == 200);
    VJ_CHECK(js.body.find("/v1/status") != std::string::npos);
    VJ_CHECK(header(js, "content-type") == "text/javascript; charset=utf-8");
    VJ_CHECK(js.body.find("\"use strict\"") != std::string::npos);
    VJ_CHECK(js.body.find("SPDX-License-Identifier: AGPL-3.0-only") != std::string::npos);
    const Resp js_root = request(port, "GET", "/app.js");
    VJ_CHECK(js_root.status == 200 && js_root.body == js.body);

    // ---- GET /style.css : CSS.
    const Resp css = request(port, "GET", "/style.css");
    VJ_CHECK(css.status == 200);
    VJ_CHECK(header(css, "content-type") == "text/css; charset=utf-8");
    VJ_CHECK(css.body.find("prefers-color-scheme") != std::string::npos);

    // ---- unknown asset and traversal-looking path: 404, never a file read.
    VJ_CHECK(request(port, "GET", "/ui/missing.js").status == 404);
    VJ_CHECK(request(port, "GET", "/ui/../CMakeLists.txt").status == 404);
    VJ_CHECK(request(port, "GET", "/ui/").body == index.body);

    // ---- HEAD / : headers only.
    const Resp head = request(port, "HEAD", "/");
    VJ_CHECK(head.status == 200);
    VJ_CHECK(head.headers.count("content-length") && std::stoul(header(head, "content-length")) == index.body.size());
    VJ_CHECK(head.body.empty());

    // ---- revalidation: the ETag from GET / gets a 304 with no body.
    const Resp not_modified = request(port, "GET", "/", "If-None-Match: " + header(index, "etag") + "\r\n");
    VJ_CHECK(not_modified.status == 304);
    VJ_CHECK(!not_modified.headers.count("content-length"));
    VJ_CHECK(not_modified.body.empty());

    // ---- method not allowed on the asset namespace.
    VJ_CHECK(request(port, "POST", "/ui/app.js").status == 405);

    // ---- auth: assets are public code; data routes keep the API key.
    ServerOptions keyed;
    keyed.port = 0;
    keyed.host = "127.0.0.1";
    keyed.api_key = "test-key";
    const uint16_t kport = start_server(keyed);
    VJ_CHECK(request(kport, "GET", "/").status == 200);
    VJ_CHECK(request(kport, "GET", "/ui/app.js").status == 200);
    VJ_CHECK(request(kport, "GET", "/v1/status").status == 401);
    VJ_CHECK(request(kport, "GET", "/v1/status", "Authorization: Bearer test-key\r\n").status == 200);
    const Resp gated = request(kport, "GET", "/health");
    VJ_CHECK(gated.status == 401);
    VJ_CHECK(request(kport, "GET", "/health", "Authorization: Bearer test-key\r\n").status == 200);

    std::printf("test_server_ui: ok (GET / html+csp, /ui/app.js js, /style.css css, 404 unknown, 304 etag, "
                "assets public / data gated)\n");
    return 0;
}

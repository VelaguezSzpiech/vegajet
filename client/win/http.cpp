// SPDX-License-Identifier: AGPL-3.0-only
// HTTP/1.1 request framing shared by every platform. Only the socket calls come from net.hpp.
#include "http.hpp"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <cstring>

#include "net.hpp"

namespace vegajet::remote::http {

namespace {

bool fail(std::string* err, const std::string& message) {
    if (err) *err = message;
    return false;
}

}  // namespace

bool parse_url(const std::string& url, Url& out, std::string* err) {
    if (url.compare(0, 8, "https://") == 0) {
        return fail(err, "https:// is not supported by this client (no TLS stack): put the node behind a "
                         "TLS-terminating reverse proxy and pass its http:// address, or use the Python client "
                         "in clients/python/vegajet_client");
    }
    const std::string prefix = "http://";
    if (url.compare(0, prefix.size(), prefix) != 0) {
        return fail(err, "only http:// URLs are supported, got: " + url);
    }
    std::string rest = url.substr(prefix.size());
    const size_t slash = rest.find('/');
    std::string hostport = rest.substr(0, slash);
    out.base = slash == std::string::npos ? std::string() : rest.substr(slash);
    while (!out.base.empty() && out.base.back() == '/') out.base.pop_back();
    if (hostport.empty()) return fail(err, "URL without a host: " + url);
    out.port = 80;

    if (hostport.front() == '[') {  // [v6]:port
        const size_t rb = hostport.find(']');
        if (rb == std::string::npos) return fail(err, "bad IPv6 host in " + url);
        out.host = hostport.substr(1, rb - 1);
        std::string after = hostport.substr(rb + 1);
        if (!after.empty() && after[0] != ':') return fail(err, "bad URL " + url);
        if (!after.empty()) {
            const std::string ps = after.substr(1);
            char* end = nullptr;
            const long p = std::strtol(ps.c_str(), &end, 10);
            if (ps.empty() || *end != '\0' || p < 1 || p > 65535) return fail(err, "bad port in " + url);
            out.port = static_cast<std::uint16_t>(p);
        }
        return true;
    }

    const size_t colon = hostport.rfind(':');
    out.host = hostport.substr(0, colon);
    if (colon != std::string::npos) {
        const std::string ps = hostport.substr(colon + 1);
        char* end = nullptr;
        const long p = std::strtol(ps.c_str(), &end, 10);
        if (ps.empty() || *end != '\0' || p < 1 || p > 65535) return fail(err, "bad port in " + url);
        out.port = static_cast<std::uint16_t>(p);
    }
    if (out.host.empty()) return fail(err, "URL without a host: " + url);
    return true;
}

int request(const Url& u, std::string_view method, std::string_view path, const Headers& headers,
            std::string_view body, const BodySink& on_body, std::string* err, int timeout_ms) {
    const net::socket_t fd = net::connect_tcp(u.host, u.port, timeout_ms, err);
    if (fd == net::kInvalidSocket) return -1;

    std::string req;
    req.reserve(256 + body.size());
    req.append(method.data(), method.size());
    req += ' ';
    req.append(u.base);
    req.append(path.data(), path.size());
    req += " HTTP/1.1\r\nHost: " + u.host + (u.port == 80 ? std::string() : ":" + std::to_string(u.port)) +
           "\r\nConnection: close\r\n";
    for (const auto& h : headers) req += h.first + ": " + h.second + "\r\n";
    if (!body.empty() || method == "POST") req += "Content-Length: " + std::to_string(body.size()) + "\r\n";
    req += "\r\n";
    req.append(body.data(), body.size());

    if (net::send_all(fd, req.data(), req.size(), err) != 0) {
        net::close_socket(fd);
        return -1;
    }

    std::string buf;
    int status = -1;
    bool headers_done = false;
    bool chunked = false;
    bool aborted = false;
    bool chunk_trailer = false;
    std::size_t chunk_left = 0;
    char tmp[16384];

    auto deliver = [&](std::string_view piece) {
        if (!aborted && !piece.empty() && !on_body(piece)) aborted = true;
    };
    auto drain = [&]() {
        if (!chunked) {
            deliver(buf);
            buf.clear();
            return;
        }
        while (!aborted) {
            if (chunk_trailer) {  // CRLF that terminates the previous chunk
                if (buf.size() < 2) return;
                buf.erase(0, 2);
                chunk_trailer = false;
            }
            if (chunk_left == 0) {
                const size_t e = buf.find("\r\n");
                if (e == std::string::npos) return;
                chunk_left = static_cast<std::size_t>(std::strtoull(buf.c_str(), nullptr, 16));
                buf.erase(0, e + 2);
                if (chunk_left == 0) {  // last chunk; trailers are not read
                    aborted = true;
                    return;
                }
            }
            const std::size_t n = std::min(chunk_left, buf.size());
            if (n == 0) return;
            deliver(std::string_view(buf).substr(0, n));
            buf.erase(0, n);
            chunk_left -= n;
            if (chunk_left == 0) chunk_trailer = true;
        }
    };

    while (!aborted) {
        const int got = net::recv_some(fd, tmp, sizeof tmp, err);
        if (got <= 0) break;
        buf.append(tmp, static_cast<std::size_t>(got));
        if (!headers_done) {
            const size_t he = buf.find("\r\n\r\n");
            if (he == std::string::npos) {
                if (buf.size() > 65536) break;
                continue;
            }
            std::string head = buf.substr(0, he);
            buf.erase(0, he + 4);
            headers_done = true;
            const size_t sp = head.find(' ');
            if (sp != std::string::npos) status = std::atoi(head.c_str() + sp + 1);
            for (char& c : head) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            chunked = head.find("transfer-encoding: chunked") != std::string::npos;
        }
        drain();
    }
    net::close_socket(fd);

    if (!headers_done || status <= 0) {
        if (err && err->empty()) *err = "no HTTP response from " + u.host + ":" + std::to_string(u.port);
        return -1;
    }
    return status;
}

int get(const Url& u, std::string_view path, const Headers& headers, std::string& body, std::string* err,
        int timeout_ms) {
    body.clear();
    return request(
        u, "GET", path, headers, {},
        [&](std::string_view piece) {
            body.append(piece.data(), piece.size());
            return true;
        },
        err, timeout_ms);
}

}  // namespace vegajet::remote::http

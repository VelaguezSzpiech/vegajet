// SPDX-License-Identifier: AGPL-3.0-only
// Minimal blocking HTTP/1.1 client for the remote-node client: plain http:// only, Connection: close,
// Content-Length or chunked bodies delivered incrementally so SSE output appears as it arrives.
#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace vegajet::remote::http {

struct Url {
    std::string host = "127.0.0.1";
    std::uint16_t port = 80;
    std::string base;  // path prefix without a trailing '/', e.g. "" or "/proxy"
};

using Headers = std::vector<std::pair<std::string, std::string>>;
using BodySink = std::function<bool(std::string_view)>;

// Parses http://host[:port][/base]. https:// is rejected by name rather than downgraded: v1 has no TLS stack
// and expects a TLS-terminating reverse proxy (see docs/archive/plan/TECH_UI_WINDOWS_DOCKING.md §2.4).
bool parse_url(const std::string& url, Url& out, std::string* err);

// Sends one request and streams the de-chunked body into on_body; returning false aborts the transfer.
// Returns the HTTP status, or -1 with *err set when the server cannot be reached or the response is malformed.
int request(const Url& u, std::string_view method, std::string_view path, const Headers& headers,
            std::string_view body, const BodySink& on_body, std::string* err, int timeout_ms = 30000);

// Convenience: whole body in one string.
int get(const Url& u, std::string_view path, const Headers& headers, std::string& body,
        std::string* err = nullptr, int timeout_ms = 5000);

}  // namespace vegajet::remote::http

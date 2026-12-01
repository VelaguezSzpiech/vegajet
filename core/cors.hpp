// SPDX-License-Identifier: AGPL-3.0-only
// CORS allow-list: the only way a browser page hosted somewhere else may call this server.
//
// The embedded UI is same-origin and needs no CORS header at all, so the default is an empty list: the server
// sends no `Access-Control-Allow-Origin` header (the old unconditional `*` is gone). An operator who hosts the UI
// separately lists the exact origins; anything else is refused, and a preflight from an unknown origin is a 403.
//
// Precedence is flag > environment > config file, resolved as one list (the first layer that names a value wins,
// because an origin list is all-or-nothing: merging layers would let a stale file entry survive a tightened flag).
#pragma once

#include <string>
#include <string_view>
#include <vector>

namespace vegajet::cors {

// Splits a comma-separated list of origins, trims, validates and de-duplicates (first occurrence wins).
// An origin must be `http://host[:port]` or `https://host[:port]`: no path, no query, no fragment, no wildcard,
// no whitespace or control characters. A single trailing '/' is dropped. Empty text is an empty list, not an
// error. `error` is set (and false returned) on the first invalid entry.
bool parse_list(std::string_view text, std::vector<std::string>& out, std::string* error);

// The three configuration layers, already ordered by precedence.
struct Layers {
    std::string flag; // --cors-origin (repeatable, or comma-separated)
    std::string env;  // VEGAJET_CORS_ORIGINS
    std::string file; // vegajet.toml: cors_origins
};

// First non-empty layer wins. `source` is "flag", "env", "file" or "" (none). False with `error` on a bad entry.
bool resolve(const Layers& layers, std::vector<std::string>& out, std::string* source, std::string* error);

// True when `origin` (a request `Origin` header value) is in `allowed`, compared byte for byte.
bool allowed(const std::vector<std::string>& allowed, std::string_view origin);

} // namespace vegajet::cors

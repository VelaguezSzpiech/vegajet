// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>
namespace vegajet {
enum class LogLevel { Debug, Info, Warn, Error, Off };
LogLevel parse_log_level(std::string_view value);
void set_log_level(LogLevel level);
void log(LogLevel level, std::string_view message);

// VJ-215: a bounded in-memory tail of the lines log() actually emitted (same levels as stderr), so the web UI's
// Logs page can read them over HTTP instead of tailing a file. Memory is capped at kLogRingCapacity records of at
// most kLogMessageMax bytes: a long-running server cannot grow it.
constexpr size_t kLogRingCapacity = 512;
constexpr size_t kLogMessageMax = 1024;

struct LogRecord {
    uint64_t seq = 0;  // 1-based, monotonic; survives a full ring
    int64_t ts = 0;    // Unix seconds, UTC
    LogLevel level = LogLevel::Info;
    std::string message;  // secrets redacted (see redact_secrets), truncated to kLogMessageMax
};

// "debug", "info", "warn", "error", "off" (lower case; never nullptr).
const char* log_level_name(LogLevel level) noexcept;

// Copies the retained records with seq > since, oldest first, at most `limit` of them, into `out` (replaced).
// Returns the highest seq copied, or `since` when nothing matched (a caller passes it back as `since`).
uint64_t recent_logs(uint64_t since, size_t limit, std::vector<LogRecord>& out);

// Removes request credentials from a log line before it is retained or displayed:
//   * `Bearer <token>` (any case) -> `Bearer <redacted>`
//   * `name=value` / `name: value` / `name="value"` for api_key, api-key, apikey, access_token, refresh_token,
//     authorization, token, secret, password (any case, word boundary before the name).
// The line itself is never dropped; only the value is replaced.
std::string redact_secrets(std::string_view message);
} // namespace vegajet

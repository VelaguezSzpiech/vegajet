// SPDX-License-Identifier: AGPL-3.0-only
#include "core/log.hpp"
#include "core/vj_error.hpp"
#include <atomic>
#include <cctype>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <mutex>
namespace vegajet {
namespace {
std::atomic<LogLevel> threshold{LogLevel::Info};
std::mutex output_mutex;

bool is_word_char(unsigned char c) {
    return std::isalnum(c) != 0 || c == '_' || c == '-';
}
bool is_token_char(unsigned char c) {
    return std::isalnum(c) != 0 || c == '.' || c == '_' || c == '-' || c == '+' || c == '/' || c == '=' || c == '~';
}
std::string lower_ascii(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (unsigned char c : s)
        out.push_back(static_cast<char>(std::tolower(c)));
    return out;
}
bool matches_at(std::string_view text, size_t at, std::string_view word) {
    return at + word.size() <= text.size() && lower_ascii(text.substr(at, word.size())) == word;
}

constexpr const char* kSecretNames[] = {"authorization", "api_key", "api-key", "apikey",  "access_token",
                                        "refresh_token", "token",   "secret",  "password"};

// Bounded tail of emitted lines. Fixed capacity vector of records, index = (seq - 1) % capacity.
struct Ring {
    std::mutex mutex;
    std::vector<LogRecord> records = std::vector<LogRecord>(kLogRingCapacity);
    size_t count = 0;
    uint64_t seq = 0;
};
Ring& ring() {
    static Ring instance;
    return instance;
}

std::string redact_bearer(std::string_view message) {
    std::string out;
    out.reserve(message.size());
    size_t i = 0;
    while (i < message.size()) {
        // `Bearer <token>` (any case). The scheme is kept so the line still reads as an auth header.
        if (matches_at(message, i, "bearer")) {
            size_t k = i + 6;
            while (k < message.size() && (message[k] == ' ' || message[k] == '\t'))
                ++k;
            if (k > i + 6 && k < message.size() && is_token_char(static_cast<unsigned char>(message[k]))) {
                out.append(message.substr(i, k - i));
                while (k < message.size() && is_token_char(static_cast<unsigned char>(message[k])))
                    ++k;
                out.append("<redacted>");
                i = k;
                continue;
            }
        }
        out.push_back(message[i++]);
    }
    return out;
}

// Second pass, after redact_bearer: a value that is exactly the scheme is left alone.
std::string redact_named(std::string_view message) {
    std::string out;
    out.reserve(message.size());
    // A bare value ends at whitespace, a separator or a quote.
    const auto ends_value = [](char c) {
        return std::isspace(static_cast<unsigned char>(c)) != 0 || c == ',' || c == ';' || c == '&' || c == '"' ||
               c == '\'';
    };
    size_t i = 0;
    while (i < message.size()) {
        if (i == 0 || !is_word_char(static_cast<unsigned char>(message[i - 1]))) {
            bool matched = false;
            for (const char* name : kSecretNames) {
                if (!matches_at(message, i, name)) continue;
                size_t k = i + std::strlen(name);
                if (k < message.size() && (message[k] == '"' || message[k] == '\'')) ++k; // closing quote of a name
                while (k < message.size() && (message[k] == ' ' || message[k] == '\t'))
                    ++k;
                if (k >= message.size() || (message[k] != '=' && message[k] != ':')) continue;
                ++k;
                while (k < message.size() && (message[k] == ' ' || message[k] == '\t'))
                    ++k;
                if (k >= message.size()) continue;
                char quote = 0;
                if (message[k] == '"' || message[k] == '\'') quote = message[++k];
                size_t value_end = k;
                if (quote) {
                    while (value_end < message.size() && message[value_end] != quote)
                        ++value_end;
                } else {
                    while (value_end < message.size() && !ends_value(message[value_end]))
                        ++value_end;
                }
                if (value_end == k) continue; // empty value: nothing to hide
                if (value_end - k == 6 && lower_ascii(message.substr(k, 6)) == "bearer") continue;
                out.append(message.substr(i, k - i)); // name, separator and the opening quote, if any
                out.append("<redacted>");
                i = value_end;
                matched = true;
                break;
            }
            if (matched) continue;
        }
        out.push_back(message[i++]);
    }
    return out;
}

void retain(LogLevel level, std::string_view message) {
    std::string text = redact_named(redact_bearer(message));
    if (text.size() > kLogMessageMax) text = text.substr(0, kLogMessageMax - 3) + "...";
    Ring& r = ring();
    std::lock_guard<std::mutex> lock(r.mutex);
    const uint64_t seq = ++r.seq;
    LogRecord& slot = r.records[static_cast<size_t>((seq - 1) % kLogRingCapacity)];
    slot.seq = seq;
    slot.ts = static_cast<int64_t>(std::time(nullptr));
    slot.level = level;
    slot.message = std::move(text);
    if (r.count < kLogRingCapacity) ++r.count;
}
} // namespace

LogLevel parse_log_level(std::string_view value) {
    if (value == "debug") return LogLevel::Debug;
    if (value == "info") return LogLevel::Info;
    if (value == "warn") return LogLevel::Warn;
    if (value == "error") return LogLevel::Error;
    if (value == "off") return LogLevel::Off;
    throw Error(ErrorCode::Config, "log_level must be debug, info, warn, error or off");
}
void set_log_level(LogLevel level) {
    threshold.store(level);
}
const char* log_level_name(LogLevel level) noexcept {
    switch (level) {
    case LogLevel::Debug:
        return "debug";
    case LogLevel::Info:
        return "info";
    case LogLevel::Warn:
        return "warn";
    case LogLevel::Error:
        return "error";
    case LogLevel::Off:
        return "off";
    }
    return "info";
}
void log(LogLevel level, std::string_view message) {
    if (level < threshold.load() || level == LogLevel::Off) return;
    static const char* names[] = {"DEBUG", "INFO", "WARN", "ERROR"};
    {
        std::lock_guard<std::mutex> lock(output_mutex);
        std::fprintf(stderr, "[vegajet] %s: ", names[static_cast<unsigned>(level)]);
        std::fwrite(message.data(), 1, message.size(), stderr);
        std::fputc('\n', stderr);
    }
    retain(level, message); // the UI tail mirrors what was emitted; suppressed lines are not retained
}

uint64_t recent_logs(uint64_t since, size_t limit, std::vector<LogRecord>& out) {
    out.clear();
    Ring& r = ring();
    std::lock_guard<std::mutex> lock(r.mutex);
    if (limit == 0 || r.count == 0) return since;
    const uint64_t oldest = r.seq - static_cast<uint64_t>(r.count) + 1; // 1-based seq of the oldest retained line
    uint64_t at = since + 1 > oldest ? since + 1 : oldest;
    uint64_t last = since;
    for (; at <= r.seq && out.size() < limit; ++at) {
        const LogRecord& slot = r.records[static_cast<size_t>((at - 1) % kLogRingCapacity)];
        out.push_back(slot);
        last = at;
    }
    return last;
}

std::string redact_secrets(std::string_view message) {
    return redact_named(redact_bearer(message));
}
} // namespace vegajet

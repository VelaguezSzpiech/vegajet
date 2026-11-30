// SPDX-License-Identifier: AGPL-3.0-only
#include "core/log.hpp"
#include "core/vj_error.hpp"
#include <atomic>
#include <cstdio>
#include <mutex>
namespace vegajet {
namespace {
std::atomic<LogLevel> threshold{LogLevel::Info};
std::mutex output_mutex;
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
void log(LogLevel level, std::string_view message) {
    if (level < threshold.load() || level == LogLevel::Off) return;
    static const char* names[] = {"DEBUG", "INFO", "WARN", "ERROR"};
    std::lock_guard<std::mutex> lock(output_mutex);
    std::fprintf(stderr, "[vegajet] %s: ", names[static_cast<unsigned>(level)]);
    std::fwrite(message.data(), 1, message.size(), stderr);
    std::fputc('\n', stderr);
}
} // namespace vegajet

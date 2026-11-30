// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include <string_view>
namespace vegajet {
enum class LogLevel { Debug, Info, Warn, Error, Off };
LogLevel parse_log_level(std::string_view value);
void set_log_level(LogLevel level);
void log(LogLevel level, std::string_view message);
} // namespace vegajet

// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include <stdexcept>
#include <string>

namespace vegajet {
// Values and names are public diagnostics: never renumber or reuse them.
enum class ErrorCode { Config = 1001, Usage = 1002, Io = 1003, Unauthorized = 1004, Runtime = 1005 };
inline const char* error_code_name(ErrorCode code) {
    switch (code) {
    case ErrorCode::Config:
        return "VJ_CONFIG";
    case ErrorCode::Usage:
        return "VJ_USAGE";
    case ErrorCode::Io:
        return "VJ_IO";
    case ErrorCode::Unauthorized:
        return "VJ_UNAUTHORIZED";
    case ErrorCode::Runtime:
        return "VJ_RUNTIME";
    }
    return "VJ_UNKNOWN";
}
class Error : public std::runtime_error {
  public:
    Error(ErrorCode code, const std::string& message) : std::runtime_error(message), code_(code) {}
    ErrorCode code() const noexcept { return code_; }

  private:
    ErrorCode code_;
};
} // namespace vegajet

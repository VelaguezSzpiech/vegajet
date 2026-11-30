// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include <string>
// Reference value errors must coexist with VJ-106 runtime exceptions.
namespace vegajet::status {
// Value errors at lane boundaries; no exceptions for ordinary refusal.
enum class ErrorCode { None, InvalidInput, Unsupported, NoPlan, SpeedFloor, Unmeasured };
struct Error {
    ErrorCode code = ErrorCode::None;
    std::string message;
    explicit operator bool() const { return code != ErrorCode::None; }
};
} // namespace vegajet

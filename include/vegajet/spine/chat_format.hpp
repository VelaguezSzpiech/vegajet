// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include <string>
#include <string_view>
#include <vector>

namespace vegajet::spine {
struct ToolCall {
    std::string id;
    std::string name;
    std::string arguments_json;
};
// Only explicit tool blocks are recognized. Invalid blocks are discarded atomically.
std::vector<ToolCall> parse_tool_calls(std::string_view assistant_text);
std::string normalize_openai_tool_calls_json(const std::vector<ToolCall>& calls);
std::string normalize_anthropic_tool_use_json(const std::vector<ToolCall>& calls);
} // namespace vegajet::spine

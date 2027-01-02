// SPDX-License-Identifier: AGPL-3.0-only
// Synchronous ctypes bridge into the same Spine v2 formatters as native packs.
#include "vegajet/spine/chat_format.hpp"
#include <cstddef>
#include <cstring>

struct WireCall {
    const char* id;
    const char* name;
    const char* arguments;
};

// Strings are UTF-8. Python rejects embedded NULs before passing a C string.
// The returned JSON belongs to this library until vj_chat_free is called.
extern "C" char* vj_chat_normalize_v1(const WireCall* rows, std::size_t count,
                                     int to_anthropic) noexcept {
    if ((!rows && count) || (to_anthropic != 0 && to_anthropic != 1)) return nullptr;
    try {
        std::vector<vegajet::spine::ToolCall> calls;
        calls.reserve(count);
        for (std::size_t i = 0; i < count; ++i) {
            const auto& row = rows[i];
            if (!row.id || !*row.id || !row.name || !*row.name || !row.arguments) return nullptr;
            calls.push_back({row.id, row.name, row.arguments});
        }
        const auto json = to_anthropic
            ? vegajet::spine::normalize_anthropic_tool_use_json(calls)
            : vegajet::spine::normalize_openai_tool_calls_json(calls);
        auto* output = new char[json.size() + 1];
        std::memcpy(output, json.c_str(), json.size() + 1);
        return output;
    } catch (...) {
        // Never propagate an exception or an incomplete cluster across the ABI.
        return nullptr;
    }
}

extern "C" void vj_chat_free(char* output) noexcept {
    delete[] output;
}

// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace vegajet::spine {

struct EnginePackDesc {
    std::string id;                // "qwen4" | "hy41" | "mistral-nano" | "deepseek" | "deepseek-iq1m"
    std::string title;
    std::string model_id;
    int default_port = 8090;
    int max_ctx = 32768;
    int max_chats = 1;
    bool supports_int8_bar0 = false;
    bool supports_spec_cascade = false;
    bool supports_quest_1m = false;
    bool uses_vrmem1_guard = true;
    std::string kernel_dir_rel;    // relative to repo root
    std::string build_script_rel;  // relative to repo root
};

class EngineRegistry {
public:
    static const std::vector<EnginePackDesc>& all();
    static std::optional<EnginePackDesc> find(const std::string& id);
};

}  // namespace vegajet::spine

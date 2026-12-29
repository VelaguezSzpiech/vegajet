// SPDX-License-Identifier: AGPL-3.0-only
#include "vegajet/spine/engine_pack.hpp"

namespace vegajet::spine {

const std::vector<EnginePackDesc>& EngineRegistry::all() {
    static const std::vector<EnginePackDesc> kPacks = {
        {
            .id = "qwen4",
            .title = "Qwen4-35B-A3B (UD-Q4_K_XL, 30x118K swarm + ablit)",
            .model_id = "qwen4-35b-a3b",
            .default_port = 8090,
            .max_ctx = 122880,
            .max_chats = 30,
            .supports_int8_bar0 = true,
            .supports_spec_cascade = true,
            .supports_quest_1m = false,
            .uses_vrmem1_guard = true,
            .kernel_dir_rel = "ops/kernels/q4",
            .build_script_rel = "tools/q4/build_q4.sh",
        },
        {
            .id = "hy41",
            .title = "Hy4.1 Flash (IQ3_S + DFly2.1 Q8 + 1M ctx)",
            .model_id = "hy41-flash",
            .default_port = 8100,
            .max_ctx = 1048576,
            .max_chats = 4,
            .supports_int8_bar0 = true,
            .supports_spec_cascade = true,
            .supports_quest_1m = true,
            .uses_vrmem1_guard = true,
            .kernel_dir_rel = "ops/kernels/hy41",
            .build_script_rel = "tools/hy41/build_hy41.sh",
        },
        {
            .id = "mistral-nano",
            .title = "Mistral 5 Nano (NemoChonk-Nano-95B-A7B, Q8 + Turbo INT8, 10x250K)",
            .model_id = "mistral-5-nano",
            .default_port = 8137,
            .max_ctx = 250880,
            .max_chats = 10,
            .supports_int8_bar0 = true,
            .supports_spec_cascade = true,
            .supports_quest_1m = false,
            .uses_vrmem1_guard = true,
            .kernel_dir_rel = "ops/kernels/m5n",
            .build_script_rel = "tools/m5n/build_engine.sh",
        },
        {
            .id = "deepseek",
            .title = "DeepSeek V4.1 Flash 1214 (Recipe E / GIGA FITQ, 1M ctx)",
            .model_id = "ds41",
            .default_port = 8080,
            .max_ctx = 1048576,
            .max_chats = 1,
            .supports_int8_bar0 = true,
            .supports_spec_cascade = true,
            .supports_quest_1m = true,
            .uses_vrmem1_guard = true,
            .kernel_dir_rel = "engines/deepseek/kernels",
            .build_script_rel = "CMakeLists.txt",
        },
        {
            .id = "deepseek-iq1m",
            .title = "DeepSeek V4.1 Flash 1214 (GSQ-RCO IQ1_M, all 384 experts)",
            .model_id = "ds41-iq1m",
            .default_port = 8081,
            .max_ctx = 1048576,
            .max_chats = 1,
            .supports_int8_bar0 = false,
            .supports_spec_cascade = false,
            .supports_quest_1m = true,
            .uses_vrmem1_guard = true,
            .kernel_dir_rel = "engines/deepseek/kernels/iq1m",
            .build_script_rel = "engines/build_iq1m.sh",
        },
    };
    return kPacks;
}

std::optional<EnginePackDesc> EngineRegistry::find(const std::string& id) {
    for (const auto& p : all()) {
        if (p.id == id) return p;
    }
    return std::nullopt;
}

}  // namespace vegajet::spine

// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "core/log.hpp"
#include <cstdint>
#include <functional>
#include <string>
#include <vector>
namespace vegajet {
struct Config {
    std::string host = "127.0.0.1";
    uint16_t port = 8080;
    std::string api_key;
    LogLevel log_level = LogLevel::Info;
    std::string spec = "off";  // speculative draft source: off | suffix | auto (default off)
    std::string role = "both"; // VJ-402 node role: both | prefill | decode (default both)
};
using ConfigEnv = std::function<const char*(const char*)>;
// Flat TOML subset: host, port, api_key, log_level, spec, role. Env > CLI > file > defaults.
// Consumes only common flags; preserves subcommand options and positional arguments.
Config load_config(std::vector<std::string>& args, ConfigEnv env = {});
} // namespace vegajet

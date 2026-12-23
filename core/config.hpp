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
    std::string spec = "off";  // speculative draft source: off | suffix | auto | slimspec (default off)
    std::string role = "both"; // VJ-402 node role: both | prefill | decode (default both)
    // File layer only: the SlimSpec head sidecar. `--spec-slimspec` / VJ_SLIMSPEC_WEIGHTS layer over it.
    std::string spec_slimspec_weights;
    // File layer only: comma-separated CORS origin allow-list. `--cors-origin` / VEGAJET_CORS_ORIGINS layer over
    // it (flag > env > file); empty = same-origin only, no Access-Control-Allow-Origin at all.
    std::string cors_origins;
    // Pack opt-outs need the explicit flag (then environment), not an implicit file/default value.
    std::string explicit_spec;
};
using ConfigEnv = std::function<const char*(const char*)>;
// Flat TOML subset: host, port, api_key, log_level, spec, role, spec_slimspec_weights, cors_origins.
// Env > CLI > file > defaults.
// (Two exceptions resolved by their owners as flag > env > file: the SlimSpec head file, see core/slim_spec_config,
// and the CORS allow-list, see core/cors + cli/serve_cmd.)
// Consumes only common flags; preserves subcommand options and positional arguments.
Config load_config(std::vector<std::string>& args, ConfigEnv env = {});
} // namespace vegajet

// SPDX-License-Identifier: AGPL-3.0-only
#include "core/config.hpp"
#include "core/json_lite.hpp"
#include "core/vj_error.hpp"
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>

namespace vegajet {
namespace {
std::string trim(const std::string& s) {
    const auto first = s.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) return {};
    return s.substr(first, s.find_last_not_of(" \t\r\n") - first + 1);
}
void assign(Config& c, const std::string& key, const std::string& value) {
    if (key == "host") {
        if (value.empty()) throw Error(ErrorCode::Config, "host must not be empty");
        c.host = value;
    } else if (key == "api_key")
        c.api_key = value;
    else if (key == "log_level")
        c.log_level = parse_log_level(value);
    else if (key == "spec") {
        if (value != "off" && value != "suffix" && value != "auto" && value != "slimspec")
            throw Error(ErrorCode::Config, "spec must be off|suffix|auto|slimspec");
        c.spec = value;
    } else if (key == "role") {
        if (value != "both" && value != "prefill" && value != "decode")
            throw Error(ErrorCode::Config, "role must be both|prefill|decode");
        c.role = value;
    } else if (key == "spec_slimspec_weights")
        c.spec_slimspec_weights = value;
    else if (key == "cors_origins")
        // File layer only: cli/serve_cmd resolves flag > VEGAJET_CORS_ORIGINS > this key, so it is deliberately
        // absent from the env map below.
        c.cors_origins = value;
    else if (key == "port") {
        if (value.empty() || value.size() > 5 || value.find_first_not_of("0123456789") != std::string::npos ||
            std::stoul(value) > 65535)
            throw Error(ErrorCode::Config, "port must be 0..65535");
        c.port = static_cast<uint16_t>(std::stoul(value));
    } else
        throw Error(ErrorCode::Config, "unknown config field: " + key);
}
} // namespace
Config load_config(std::vector<std::string>& args, ConfigEnv env) {
    if (!env)
        env = [](const char* key) -> const char* {
            // Literal getenv names keep the CLI reference's environment audit exhaustive.
            const std::string name(key);
            if (name == "VEGAJET_HOST") return std::getenv("VEGAJET_HOST");
            if (name == "VEGAJET_PORT") return std::getenv("VEGAJET_PORT");
            if (name == "VEGAJET_API_KEY") return std::getenv("VEGAJET_API_KEY");
            if (name == "VEGAJET_LOG_LEVEL") return std::getenv("VEGAJET_LOG_LEVEL");
            if (name == "VJ_SPEC") return std::getenv("VJ_SPEC");
            if (name == "VJ_ROLE") return std::getenv("VJ_ROLE");
            return nullptr;
        };
    std::string path = "vegajet.toml";
    bool explicit_file = false;
    bool lan_explicit = false;
    std::map<std::string, std::string> cli;
    std::vector<std::string> rest;
    for (size_t i = 0; i < args.size(); ++i) {
        const auto& a = args[i];
        if (a.rfind("--spec=", 0) == 0)
            cli["spec"] = a.substr(7);
        else if (a == "--config" || a == "--host" || a == "--port" || a == "--api-key" || a == "--log-level" ||
                 a == "--spec" || a == "--role") {
            if (i + 1 == args.size()) throw Error(ErrorCode::Usage, a + " needs a value");
            const std::string value = args[++i];
            if (a == "--config") {
                path = value;
                explicit_file = true;
            } else {
                std::string key = a.substr(2);
                for (char& ch : key)
                    if (ch == '-') ch = '_';
                cli[key] = value;
                if (a == "--host" && value == "0.0.0.0") lan_explicit = true;
            }
        } else
            rest.push_back(a);
    }
    Config c;
    std::ifstream file(path);
    if (!file && (explicit_file || std::filesystem::exists(path)))
        throw Error(ErrorCode::Io, "cannot read config file");
    std::string line;
    while (std::getline(file, line)) {
        // Comments outside double-quoted strings only; JSON string escaping is reused.
        bool quoted = false, escaped = false;
        for (size_t i = 0; i < line.size(); ++i) {
            const char ch = line[i];
            if (ch == '#' && !quoted) {
                line.resize(i);
                break;
            }
            if (ch == '"' && !escaped) quoted = !quoted;
            if (ch == '\\' && !escaped)
                escaped = true;
            else
                escaped = false;
        }
        line = trim(line);
        if (line.empty()) continue;
        const auto eq = line.find('=');
        if (eq == std::string::npos) throw Error(ErrorCode::Config, "expected key = value in config");
        const auto key = trim(line.substr(0, eq));
        auto value = trim(line.substr(eq + 1));
        if (key != "port") {
            json::Value parsed;
            if (!json::parse(value, parsed) || !parsed.is_string())
                throw Error(ErrorCode::Config, "config strings must be double quoted");
            value = parsed.str;
        }
        assign(c, key, value);
    }
    if (file.bad()) throw Error(ErrorCode::Io, "config read failed");
    for (const auto& kv : cli)
        assign(c, kv.first, kv.second);
    if (cli.count("spec")) c.explicit_spec = c.spec;
    for (const auto& kv : std::map<std::string, const char*>{{"host", "VEGAJET_HOST"},
                                                             {"port", "VEGAJET_PORT"},
                                                             {"api_key", "VEGAJET_API_KEY"},
                                                             {"log_level", "VEGAJET_LOG_LEVEL"},
                                                             {"spec", "VJ_SPEC"},
                                                             {"role", "VJ_ROLE"}})
        if (const char* value = env(kv.second)) {
            assign(c, kv.first, value);
            if (kv.first == "spec" && c.explicit_spec.empty()) c.explicit_spec = value;
        }
    if (c.host != "127.0.0.1" && c.host != "localhost" && c.host != "::1" && !(c.host == "0.0.0.0" && lan_explicit))
        throw Error(ErrorCode::Config, "LAN serving requires explicit --host 0.0.0.0");
    args.swap(rest);
    return c;
}
} // namespace vegajet

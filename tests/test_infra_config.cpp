// SPDX-License-Identifier: AGPL-3.0-only
#include "core/config.hpp"
#include "core/vj_error.hpp"
#include "core/api_auth.hpp"
#include "core/doctor_rules.hpp"
#include "cli/serve_cmd.hpp"
#include "core/server.hpp"
#include "tests/test_common.hpp"
#include <fstream>
#include <map>

using namespace vegajet;
int main() {
    const std::string path = "infra-config-" + std::to_string(getpid()) + ".toml";
    {
        std::ofstream f(path);
        f << "host = \"127.0.0.1\"\nport = 8100\napi_key = \"file#key\" # comment\nlog_level = \"warn\"\n";
    }
    std::map<std::string, std::string> values;
    const ConfigEnv env = [&](const char* name) -> const char* {
        const auto it = values.find(name);
        return it == values.end() ? nullptr : it->second.c_str();
    };
    std::vector<std::string> a{"--config", path, "--mock"};
    auto c = load_config(a, env);
    VJ_CHECK(c.port == 8100 && c.api_key == "file#key" && c.log_level == LogLevel::Warn);
    VJ_CHECK(a == std::vector<std::string>{"--mock"});
    a = {"--config", path, "--port", "8200", "--api-key", "cli-key", "--log-level", "debug"};
    c = load_config(a, env);
    VJ_CHECK(c.port == 8200 && c.api_key == "cli-key" && c.log_level == LogLevel::Debug);
    values = {{"VEGAJET_PORT", "8300"}, {"VEGAJET_API_KEY", "env-key"}, {"VEGAJET_LOG_LEVEL", "off"}};
    a = {"--config", path, "--port", "8200", "--api-key", "cli-key"};
    c = load_config(a, env);
    VJ_CHECK(c.port == 8300 && c.api_key == "env-key" && c.log_level == LogLevel::Off);
    values.clear();
    const auto rejects = [&](std::vector<std::string> args, ErrorCode expected) {
        try {
            load_config(args, env);
            VJ_CHECK(false);
        } catch (const Error& e) {
            VJ_CHECK(e.code() == expected);
        }
    };
    rejects({"--config", path, "--port", "65536"}, ErrorCode::Config);
    rejects({"--config", path, "--port", "-1"}, ErrorCode::Config);
    rejects({"--port"}, ErrorCode::Usage);
    rejects({"--config", path + ".missing"}, ErrorCode::Io);
    rejects({"--config", path, "--host", ""}, ErrorCode::Config);
    values["VEGAJET_HOST"] = "0.0.0.0";
    rejects({"--config", path}, ErrorCode::Config);
    a = {"--config", path, "--host", "0.0.0.0"};
    VJ_CHECK(load_config(a, env).host == "0.0.0.0");
    values.clear();
    {
        std::ofstream f(path);
        f << "unknown = \"x\"\n";
    }
    rejects({"--config", path}, ErrorCode::Config);
    {
        std::ofstream f(path);
        f << "api_key = not-quoted\n";
    }
    rejects({"--config", path}, ErrorCode::Config);
    std::remove(path.c_str());
    VJ_CHECK(static_cast<int>(ErrorCode::Config) == 1001);
    VJ_CHECK(static_cast<int>(ErrorCode::Usage) == 1002);
    VJ_CHECK(static_cast<int>(ErrorCode::Io) == 1003);
    VJ_CHECK(static_cast<int>(ErrorCode::Unauthorized) == 1004);
    VJ_CHECK(static_cast<int>(ErrorCode::Runtime) == 1005);
    VJ_CHECK(std::string(error_code_name(ErrorCode::Unauthorized)) == "VJ_UNAUTHORIZED");
    VJ_CHECK(serve::api_key_authorized("", ""));
    VJ_CHECK(serve::api_key_authorized("secret", "Bearer secret"));
    for (const auto* h : {"", "secret", "Basic secret", "Bearer secreu", "Bearer secret-more", "Bearer secr"})
        VJ_CHECK(!serve::api_key_authorized("secret", h));
    VJ_CHECK(!serve::constant_time_equal(std::string("a\0b", 3), "a"));
    VJ_CHECK(serve::ServerOptions{}.host == "127.0.0.1");
    VJ_CHECK(cli::ServeConfig{}.host == "127.0.0.1");
    using doctor_rules::Status;
    for (const auto* release : {"6.12.0", "6.18.9-custom", "7.0.0"}) {
        const auto check = doctor_rules::kernel_range_check(release);
        VJ_CHECK(check.status != Status::Fail && check.detail.find("Within") != std::string::npos);
    }
    for (const auto* release : {"6.11.9", "6.8.0", "7.1.0", "8.0.0", "garbage", ""})
        VJ_CHECK(doctor_rules::kernel_range_check(release).status == Status::Warn);
    VJ_CHECK(doctor_rules::kernel_range_check("7.0.2-custom").status == Status::Pass);
    int descriptors[2];
    VJ_CHECK(pipe(descriptors) == 0);
    const int saved_stderr = dup(STDERR_FILENO);
    VJ_CHECK(saved_stderr >= 0 && dup2(descriptors[1], STDERR_FILENO) >= 0);
    close(descriptors[1]);
    set_log_level(LogLevel::Warn);
    log(LogLevel::Info, "hidden");
    log(LogLevel::Warn, "visible warning");
    log(LogLevel::Error, "visible error");
    set_log_level(LogLevel::Off);
    log(LogLevel::Error, "suppressed diagnostic");
    VJ_CHECK(dup2(saved_stderr, STDERR_FILENO) >= 0);
    close(saved_stderr);
    char logged[256] = {};
    const auto count = read(descriptors[0], logged, sizeof(logged));
    close(descriptors[0]);
    VJ_CHECK(count > 0);
    VJ_CHECK(std::string(logged, static_cast<size_t>(count)) ==
             "[vegajet] WARN: visible warning\n[vegajet] ERROR: visible error\n");
    std::puts("infra_config: precedence, errors, auth, bind default, kernel range PASS");
}

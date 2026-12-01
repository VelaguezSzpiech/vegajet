// SPDX-License-Identifier: AGPL-3.0-only
#include "core/doctor_fix.hpp"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <istream>
#include <ostream>
#include <sstream>
#include <string>
#include <vector>

#include <grp.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

namespace fs = std::filesystem;

namespace vegajet::doctor_fix {

const char* scope_name(Scope s) {
    switch (s) {
        case Scope::User: return "user";
        case Scope::Root: return "root";
    }
    return "?";
}

namespace {

std::string env_home() {
    const char* v = std::getenv("HOME");
    return (v && *v) ? std::string(v) : std::string();
}

bool absolute(const std::string& p) { return !p.empty() && p[0] == '/'; }

// A logical absolute path -> the path to touch under a fixture root ("/" keeps it unchanged).
std::string in_root(const std::string& root, const std::string& path) {
    if (root.empty() || root == "/") return path;
    std::string r = root;
    while (r.size() > 1 && r.back() == '/') r.pop_back();
    if (path.empty()) return r;
    return path[0] == '/' ? r + path : r + "/" + path;
}

std::string group_name(gid_t gid, const doctor_rules::AccessIdentity& who) {
    if (who.group_name) {
        const std::string s = who.group_name(gid);
        if (!s.empty()) return s;
    }
    struct group gr {};
    struct group* out = nullptr;
    char buf[2048];
    if (::getgrgid_r(gid, &gr, buf, sizeof buf, &out) == 0 && out != nullptr) return gr.gr_name;
    return "gid " + std::to_string(static_cast<unsigned long>(gid));
}

std::string read_text(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return std::string();
    std::ostringstream os;
    os << f.rdbuf();
    return os.str();
}

bool ensure_dir(const std::string& path, std::string& err) {
    std::error_code ec;
    if (fs::is_directory(path, ec)) return true;
    fs::create_directories(path, ec);
    if (ec) { err = ec.message(); return false; }
    fs::permissions(path, fs::perms::owner_all, fs::perm_options::replace, ec);
    if (ec) { err = ec.message(); return false; }
    return true;
}

// Never clobbers: an existing config or unit is left alone.
bool write_new_file(const std::string& path, const std::string& content, std::string& err) {
    std::error_code ec;
    if (fs::exists(path, ec)) return true;
    const fs::path p(path);
    fs::create_directories(p.parent_path(), ec);
    if (ec) { err = ec.message(); return false; }
    const std::string tmp = path + ".tmp";
    {
        std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
        if (!f) { err = "cannot open " + tmp; return false; }
        f.write(content.data(), static_cast<std::streamsize>(content.size()));
        if (!f) { err = "cannot write " + tmp; return false; }
    }
    fs::rename(tmp, p, ec);
    if (ec) {
        std::error_code ignored;
        fs::remove(tmp, ignored);
        err = ec.message();
        return false;
    }
    return true;
}

std::string default_config() {
    return "# VegaJet config: flat TOML subset parsed by core/config.cpp.\n"
           "# Precedence: VEGAJET_* environment > CLI flags > this file > defaults.\n"
           "# The API key is deliberately absent: export VEGAJET_API_KEY in\n"
           "# $XDG_CONFIG_HOME/vegajet/vegajet.env (the user unit's EnvironmentFile).\n"
           "host = \"127.0.0.1\"\n"
           "port = 8080\n"
           "log_level = \"info\"\n";
}

std::string fallback_unit() {
    return "[Unit]\n"
           "Description=VegaJet inference server (user)\n"
           "After=network-online.target\n"
           "\n"
           "[Service]\n"
           "ExecStart=%h/.local/bin/vegajet serve --config %h/.config/vegajet/vegajet.toml\n"
           "EnvironmentFile=-%h/.config/vegajet/vegajet.env\n"
           "Restart=on-failure\n"
           "RestartSec=2\n"
           "LimitMEMLOCK=infinity\n"
           "NoNewPrivileges=yes\n"
           "ProtectSystem=strict\n"
           "ProtectHome=read-only\n"
           "CacheDirectory=vegajet\n"
           "PrivateTmp=yes\n"
           "\n"
           "[Install]\n"
           "WantedBy=default.target\n";
}

std::string unit_content(const Options& opt) {
    std::vector<std::string> candidates;
    if (!opt.unit_template.empty()) candidates.push_back(opt.unit_template);
    candidates.push_back("packaging/systemd/vegajet.service");
    candidates.push_back(in_root(opt.root, "/usr/share/vegajet/vegajet.service"));
    for (const auto& c : candidates) {
        std::error_code ec;
        if (c.empty() || !fs::is_regular_file(c, ec)) continue;
        const std::string text = read_text(c);
        if (!text.empty()) return text;
    }
    return fallback_unit();
}

std::string json_escape(const std::string& s) {
    std::string out;
    for (const char ch : s) {
        switch (ch) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default: out += ch; break;
        }
    }
    return out;
}

std::string shell_quote(const std::string& s) {
    std::string out = "'";
    for (char ch : s) {
        if (ch == '\'') out += "'\\''";
        else out += ch;
    }
    out += "'";
    return out;
}

bool run_shell_command(const std::string& cmd, std::string& err) {
    const int rc = std::system(cmd.c_str());
    if (rc == -1) {
        err = "failed to spawn command: " + cmd;
        return false;
    }
    if (WIFEXITED(rc) && WEXITSTATUS(rc) == 0) return true;
    err = "command exited with status " + std::to_string(WIFEXITED(rc) ? WEXITSTATUS(rc) : rc) + ": " + cmd;
    return false;
}

bool default_root_runner(const Fix& f, const std::string& root, std::string& err) {
    if (!root.empty() && root != "/") {
        err = "refusing to execute real root commands against fixture root " + root;
        return false;
    }
    if (!f.path.empty()) {
        const std::string cmd = "sudo tee " + shell_quote(f.path) + " > /dev/null";
        FILE* pipe = ::popen(cmd.c_str(), "w");
        if (!pipe) {
            err = "failed to spawn: " + cmd;
            return false;
        }
        const size_t written = std::fwrite(f.content.data(), 1, f.content.size(), pipe);
        const int rc = ::pclose(pipe);
        if (written != f.content.size() || rc != 0) {
            err = "failed to write root file " + f.path;
            return false;
        }
    }
    if (!f.command.empty()) return run_shell_command(f.command, err);
    return true;
}

std::string trim_lower(const std::string& s) {
    size_t b = 0;
    while (b < s.size() && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
    size_t e = s.size();
    while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
    std::string out;
    out.reserve(e - b);
    for (size_t i = b; i < e; ++i) out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(s[i]))));
    return out;
}

bool prompt_root_consent(const Plan& p, const Options& opt) {
    if (opt.prompt_out != nullptr) {
        *opt.prompt_out << "Root-level fixes to execute (--allow-root):\n";
        for (const auto& f : p.fixes) {
            if (f.scope != Scope::Root || f.applied) continue;
            if (!f.path.empty()) {
                *opt.prompt_out << "  - write " << f.path << "\n";
                if (!f.command.empty()) *opt.prompt_out << "  - " << f.command << "\n";
            } else {
                *opt.prompt_out << "  - " << f.command << "\n";
            }
        }
    }
    if (opt.apply) return true;  // explicit --yes + --allow-root confirms without interactive prompt
    if (!opt.is_tty || opt.prompt_in == nullptr) {
        if (opt.prompt_out != nullptr) {
            *opt.prompt_out << "Non-interactive input: refusing root fixes (pass --yes with --allow-root to confirm).\n";
            opt.prompt_out->flush();
        }
        return false;
    }
    if (opt.prompt_out != nullptr) {
        *opt.prompt_out << "Apply root fixes? [y/N]: ";
        opt.prompt_out->flush();
    }
    std::string line;
    if (!std::getline(*opt.prompt_in, line)) return false;
    const std::string ans = trim_lower(line);
    return ans == "y" || ans == "yes";
}

}  // namespace

bool Plan::ok() const {
    if (pending_root > 0 || manual_fail > 0) return false;
    for (const auto& f : fixes) {
        if (!f.applied || !f.error.empty()) return false;
    }
    return true;
}

Plan plan(const doctor_rules::Report& rep, const Options& opt) {
    Plan p;
    p.root = opt.root.empty() ? "/" : opt.root;
    p.allow_root = opt.allow_root;
    p.dry_run = !opt.apply && !opt.allow_root;

    const doctor_rules::AccessIdentity who =
        opt.identity_explicit ? opt.identity : doctor_rules::current_access_identity();
    struct stat node_st {};
    const std::string kfd_path = in_root(p.root, "/dev/kfd");
    const bool kfd_present = ::stat(kfd_path.c_str(), &node_st) == 0;
    const doctor_rules::Check* node = rep.find("kfd.device_node");
    const doctor_rules::Check* access = rep.find("kfd.access");
    bool access_covered = false;

    if (node != nullptr && node->status == doctor_rules::Status::Fail) {
        Fix f;
        f.check = "kfd.device_node";
        f.code = "VJ-E0002";
        f.detail = node->detail;
        f.scope = Scope::Root;
        f.command = "sudo modprobe amdgpu";
        p.fixes.push_back(f);
        access_covered = true;  // loading amdgpu also creates the node; do not stack a second hint
    }

    if (!access_covered && access != nullptr && access->status == doctor_rules::Status::Fail && kfd_present) {
        const unsigned mode = static_cast<unsigned>(node_st.st_mode);
        if (!doctor_rules::device_rw_allowed(mode, node_st.st_uid, node_st.st_gid, who)) {
            Fix f;
            f.check = "kfd.access";
            f.code = "VJ-E0001";
            f.detail = access->detail;
            f.scope = Scope::Root;
            if ((node_st.st_mode & S_IRGRP) && (node_st.st_mode & S_IWGRP)) {
                f.command = "sudo usermod -aG " + group_name(node_st.st_gid, who) + " \"$USER\"";
                f.needs_relogin = true;
            } else {
                // The node does not grant its group read+write: install the udev rule instead.
                f.path = "/etc/udev/rules.d/70-vegajet-kfd.rules";
                f.content = "KERNEL==\"kfd\", GROUP=\"render\", MODE=\"0660\"\n"
                            "SUBSYSTEM==\"drm\", KERNEL==\"renderD*\", GROUP=\"render\", MODE=\"0660\"\n";
                f.command = "sudo udevadm control --reload-rules && sudo udevadm trigger";
            }
            p.fixes.push_back(f);
        }
    }

    // The kernel command line is always the owner's edit; --fix names it and stops.
    for (const char* name : {"kernel.cmdline.unsafe_vm", "kernel.cmdline.noretry",
                             "kernel.cmdline.vm_fragment_size", "kernel.cmdline.iommu_pt"}) {
        const doctor_rules::Check* c = rep.find(name);
        if (c == nullptr || c->status == doctor_rules::Status::Pass) continue;
        p.manual.push_back(std::string(name) + ": " + c->detail +
                           " | VJ-E0033 | edit the kernel command line (keep amdgpu.vm_fragment_size=9) and reboot;"
                           " --fix never touches it");
        if (c->status == doctor_rules::Status::Fail) ++p.manual_fail;
    }

    // Every other failing rule has no safe automated fix; say so instead of guessing.
    for (const auto& c : rep.checks) {
        if (c.status != doctor_rules::Status::Fail) continue;
        if (c.name == "kfd.device_node" || c.name == "kfd.access" || c.name.rfind("kernel.cmdline.", 0) == 0) continue;
        p.manual.push_back(c.name + ": " + c.detail + " | no safe automated fix");
        ++p.manual_fail;
    }

    // User-level files the wizard owns. Missing only: an existing file is never rewritten.
    const std::string home = !opt.home.empty() ? opt.home : env_home();
    const char* cfg_env = std::getenv("XDG_CONFIG_HOME");
    const char* cache_env = std::getenv("XDG_CACHE_HOME");
    std::string config_home = (cfg_env && *cfg_env) ? std::string(cfg_env) : std::string();
    std::string cache_home = (cache_env && *cache_env) ? std::string(cache_env) : std::string();
    if (!absolute(config_home)) config_home = home.empty() ? std::string() : home + "/.config";
    if (!absolute(cache_home)) cache_home = home.empty() ? std::string() : home + "/.cache";

    const std::string config_path = !opt.config_path.empty() ? opt.config_path
                                   : config_home.empty() ? std::string()
                                                         : config_home + "/vegajet/vegajet.toml";
    const std::string cache_path = !opt.cache_path.empty() ? opt.cache_path
                                  : cache_home.empty() ? std::string()
                                                       : cache_home + "/vegajet";
    const std::string unit_path = !opt.unit_path.empty() ? opt.unit_path
                                 : config_home.empty() ? std::string()
                                                       : config_home + "/systemd/user/vegajet.service";

    if (!config_path.empty()) {
        std::error_code ec;
        if (!fs::exists(in_root(p.root, config_path), ec)) {
            Fix f;
            f.check = "user.config";
            f.code = "VJ-E0046";
            f.detail = "no user config at " + config_path;
            f.scope = Scope::User;
            f.path = config_path;
            f.content = default_config();
            p.fixes.push_back(f);
        }
    }
    if (!cache_path.empty()) {
        std::error_code ec;
        if (!fs::is_directory(in_root(p.root, cache_path), ec)) {
            Fix f;
            f.check = "user.cache";
            f.code = "VJ-E0046";
            f.detail = "cache directory missing at " + cache_path;
            f.scope = Scope::User;
            f.path = cache_path;
            f.directory = true;
            p.fixes.push_back(f);
        }
    }
    if (!unit_path.empty()) {
        std::error_code ec;
        if (!fs::exists(in_root(p.root, unit_path), ec)) {
            Fix f;
            f.check = "user.unit";
            f.code = "VJ-E0046";
            f.detail = "systemd user unit not installed at " + unit_path;
            f.scope = Scope::User;
            f.path = unit_path;
            f.content = unit_content(opt);
            p.fixes.push_back(f);
        }
    }

    for (const auto& f : p.fixes) if (f.scope == Scope::Root) ++p.pending_root;
    return p;
}

int apply(Plan& p, const Options& opt) {
    if (!opt.apply && !opt.allow_root) return 0;
    int applied = 0;
    if (opt.apply) {
        for (auto& f : p.fixes) {
            if (f.scope != Scope::User || f.applied) continue;
            const std::string target = in_root(p.root, f.path);
            std::string err;
            const bool ok = f.directory ? ensure_dir(target, err) : write_new_file(target, f.content, err);
            if (ok) {
                f.applied = true;
                ++applied;
            } else {
                f.error = err;
            }
        }
    }

    int root_pending_before = 0;
    for (const auto& f : p.fixes) {
        if (f.scope == Scope::Root && !f.applied) ++root_pending_before;
    }

    p.allow_root = opt.allow_root;
    if (opt.allow_root && root_pending_before > 0) {
        p.root_consent_prompted = !opt.apply && opt.is_tty && opt.prompt_in != nullptr;
        const bool granted = prompt_root_consent(p, opt);
        p.root_consent_granted = granted;
        if (granted) {
            for (auto& f : p.fixes) {
                if (f.scope != Scope::Root || f.applied) continue;
                std::string err;
                const bool ok = opt.root_runner ? opt.root_runner(f, err)
                                                : default_root_runner(f, p.root, err);
                if (ok) {
                    f.applied = true;
                    ++applied;
                } else {
                    f.error = err.empty() ? "root command failed" : err;
                }
            }
        }
    }

    int total_applied = 0;
    int pending_root = 0;
    for (const auto& f : p.fixes) {
        if (f.applied) ++total_applied;
        else if (f.scope == Scope::Root) ++pending_root;
    }
    p.applied = total_applied;
    p.pending_root = pending_root;
    p.dry_run = false;
    return applied;
}

std::string format_text(const Plan& p, const doctor_rules::Report& rep) {
    std::ostringstream out;
    out << "=== VegaJet doctor --fix "
        << (p.dry_run ? "(dry run: nothing written; pass --yes to apply user-level fixes)" : "(apply)") << " ===\n";
    out << "checks: " << rep.pass << " pass, " << rep.warn << " warn, " << rep.fail << " fail";
    if (p.root != "/") out << " (root " << p.root << ")";
    out << "\n";
    if (p.fixes.empty()) {
        out << "fixes: none (nothing to repair)\n";
    } else {
        out << "fixes:\n";
        for (const auto& f : p.fixes) {
            out << "  [" << f.code << "] " << f.check << "  " << f.detail << "\n";
            if (f.scope == Scope::Root) {
                if (f.applied) {
                    if (f.path.empty()) out << "    applied (root): " << f.command << "\n";
                    else out << "    applied (root): write " << f.path
                             << (f.command.empty() ? "" : " && " + f.command) << "\n";
                    if (f.needs_relogin) out << "    then: log out and back in (or reboot)\n";
                    continue;
                }
                if (!f.error.empty()) {
                    out << "    FAILED (root): " << f.error << "\n";
                    continue;
                }
                if (f.path.empty()) {
                    out << "    run as root: " << f.command << "\n";
                } else {
                    out << "    run as root: write " << f.path << ":\n";
                    std::istringstream body(f.content);
                    std::string line;
                    while (std::getline(body, line)) out << "      | " << line << "\n";
                    if (!f.command.empty()) out << "    then: " << f.command << "\n";
                }
                if (f.needs_relogin) out << "    then: log out and back in (or reboot)\n";
                continue;
            }
            const char* verb = f.directory ? "create directory" : "write";
            if (f.applied) out << "    applied: " << verb << " " << f.path << "\n";
            else if (!f.error.empty()) out << "    FAILED: " << f.path << ": " << f.error << "\n";
            else out << "    would " << verb << " " << f.path << " (--yes)\n";
            if (!f.directory && !f.applied && f.error.empty()) {
                std::istringstream body(f.content);
                std::string line;
                while (std::getline(body, line)) out << "      | " << line << "\n";
            }
        }
    }
    if (!p.manual.empty()) {
        out << "no safe automated fix (yours to do):\n";
        for (const auto& m : p.manual) out << "  - " << m << "\n";
    }
    int applied = 0, pending_user = 0, pending_root = 0, failed = 0;
    for (const auto& f : p.fixes) {
        if (!f.error.empty()) ++failed;
        else if (f.applied) ++applied;
        else if (f.scope == Scope::Root) ++pending_root;
        else ++pending_user;
    }
    out << "summary: " << p.fixes.size() << " fix(es): " << applied << " applied, " << pending_user
        << " user-level pending, " << pending_root << " root-level pending";
    if (failed) out << ", " << failed << " failed";
    out << "\n";
    if (pending_root > 0) {
        if (!p.allow_root) {
            out << "note: root-level fixes were not executed; pass --allow-root to prompt for consent.\n";
        } else if (!p.root_consent_granted) {
            out << "note: root-level fixes were declined and not executed.\n";
        }
    }
    return out.str();
}

std::string to_json(const Plan& p, const doctor_rules::Report& rep) {
    std::ostringstream out;
    out << "{\n  \"schema\": \"vegajet-doctor-fix/1\",\n";
    out << "  \"root\": \"" << json_escape(p.root) << "\",\n";
    out << "  \"dry_run\": " << (p.dry_run ? "true" : "false") << ",\n";
    out << "  \"checks\": {\"pass\": " << rep.pass << ", \"warn\": " << rep.warn << ", \"fail\": " << rep.fail
        << "},\n  \"fixes\": [\n";
    for (size_t i = 0; i < p.fixes.size(); ++i) {
        const auto& f = p.fixes[i];
        out << "    {\"check\": \"" << json_escape(f.check) << "\", \"code\": \"" << json_escape(f.code)
            << "\", \"scope\": \"" << scope_name(f.scope) << "\", \"detail\": \"" << json_escape(f.detail)
            << "\", \"path\": \"" << json_escape(f.path) << "\", \"command\": \"" << json_escape(f.command)
            << "\", \"content\": \"" << json_escape(f.content) << "\", \"directory\": "
            << (f.directory ? "true" : "false") << ", \"needs_relogin\": " << (f.needs_relogin ? "true" : "false")
            << ", \"applied\": " << (f.applied ? "true" : "false") << ", \"error\": \"" << json_escape(f.error)
            << "\"}" << (i + 1 < p.fixes.size() ? "," : "") << "\n";
    }
    out << "  ],\n  \"manual\": [";
    for (size_t i = 0; i < p.manual.size(); ++i) out << (i ? ", " : "") << "\"" << json_escape(p.manual[i]) << "\"";
    out << "],\n  \"applied\": " << p.applied << ",\n  \"pending_root\": " << p.pending_root
        << ",\n  \"manual_fail\": " << p.manual_fail << ",\n  \"ok\": "
        << (p.ok() ? "true" : "false") << "\n}\n";
    return out.str();
}

} // namespace vegajet::doctor_fix

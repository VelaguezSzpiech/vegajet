// SPDX-License-Identifier: AGPL-3.0-only
// `vegajet doctor --fix`: map failed doctor rules onto the allow-listed safe fixes and, with --yes, apply the
// user-level ones. Root-level fixes are only ever printed; nothing here runs sudo, systemctl, udevadm or modprobe,
// and nothing opens a device node. The forbidden list is unchanged: VBIOS, power caps, pp_table, amdgpu module
// parameters, the kernel command line and reboots are never edited.
#pragma once

#include "core/doctor_rules.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace vegajet::doctor_fix {

enum class Scope : uint8_t { User, Root };
const char* scope_name(Scope s);

struct Fix {
    std::string check;                 // doctor rule name, or user.config / user.cache / user.unit
    std::string code;                  // stable VJ-E code
    std::string detail;                // why the rule failed (or what is missing)
    Scope scope = Scope::Root;
    std::string command;               // exact command for a root fix, or the post-write step
    std::string path;                  // absolute target path (file or directory)
    std::string content;               // file content; empty for a directory
    bool directory = false;
    bool needs_relogin = false;
    bool applied = false;
    std::string error;                 // apply failure, empty on success
};

struct Options {
    std::string root = "/";            // fixture root for the rules and for every path this writes
    std::string home;                  // default: $HOME
    std::string config_path;           // default: $XDG_CONFIG_HOME/vegajet/vegajet.toml
    std::string cache_path;            // default: $XDG_CACHE_HOME/vegajet
    std::string unit_path;             // default: $XDG_CONFIG_HOME/systemd/user/vegajet.service
    std::string unit_template;         // default: packaging/systemd/vegajet.service, then /usr/share/vegajet
    doctor_rules::AccessIdentity identity;   // used only when identity_explicit is true
    bool identity_explicit = false;
    bool apply = false;                // --yes: apply user-level fixes, never root-level ones
};

struct Plan {
    std::vector<Fix> fixes;
    std::vector<std::string> manual;   // failed/warned checks with no safe automated fix
    std::string root = "/";
    bool dry_run = true;
    int applied = 0;
    int pending_root = 0;
    int manual_fail = 0;               // failed checks with no safe automated fix
    bool ok() const;                   // true when nothing is left to do
};

Plan plan(const doctor_rules::Report& rep, const Options& opt);
// Applies every User-scope fix when opt.apply; fills Fix::applied / Fix::error. Returns the number applied.
int apply(Plan& p, const Options& opt);

std::string format_text(const Plan& p, const doctor_rules::Report& rep);
std::string to_json(const Plan& p, const doctor_rules::Report& rep);

} // namespace vegajet::doctor_fix

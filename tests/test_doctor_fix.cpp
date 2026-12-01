// SPDX-License-Identifier: AGPL-3.0-only
// `doctor --fix` against synthetic fixture roots: failed kfd.device_node / kfd.access rules map to the exact
// allow-listed fix, the kernel command line is never touched, and --yes writes only user-level files (config,
// cache directory, systemd user unit) while root-level fixes stay printed. Nothing here runs sudo or touches /dev.
#include "core/doctor_fix.hpp"
#include "core/doctor_rules.hpp"
#include "tests/test_common.hpp"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include <sys/stat.h>
#include <unistd.h>

namespace fs = std::filesystem;
using namespace vegajet;

namespace {

// Keep synthetic defaults independent of the runner's desktop/XDG setup.
struct ScopedEnv {
    std::string name;
    std::string value;
    bool present;
    ScopedEnv(const char* key, const char* replacement) : name(key) {
        const char* old = std::getenv(key);
        present = old != nullptr;
        if (old) value = old;
        VJ_CHECK((replacement ? ::setenv(key, replacement, 1) : ::unsetenv(key)) == 0);
    }
    ~ScopedEnv() {
        if (present) ::setenv(name.c_str(), value.c_str(), 1);
        else ::unsetenv(name.c_str());
    }
};

struct Fixture {
    fs::path root;
    Fixture() {
        const char* t = std::getenv("TMPDIR");
        std::string tmpl = std::string(t && *t ? t : "/tmp") + "/vj-doctor-fix-XXXXXX";
        VJ_CHECK(::mkdtemp(&tmpl[0]) != nullptr);
        root = tmpl;
        put("proc/sys/kernel/osrelease", "7.0.0-43-generic\n");
        put("proc/cmdline", "BOOT_IMAGE=/vmlinuz root=UUID=0 ro quiet\n");
    }
    ~Fixture() { std::error_code ec; fs::remove_all(root, ec); }
    void put(const std::string& rel, const std::string& text) {
        const fs::path p = root / rel;
        fs::create_directories(p.parent_path());
        std::ofstream(p) << text;
    }
    std::string s() const { return root.string(); }
};

doctor_rules::Report rules(const Fixture& f, doctor_rules::Options opt) {
    opt.root = f.s();
    opt.power_samples = 1;
    opt.mode = doctor_rules::Mode::Normal;
    return doctor_rules::run(opt);
}

const doctor_fix::Fix* find_fix(const doctor_fix::Plan& p, const std::string& check) {
    for (const auto& f : p.fixes) {
        if (f.check == check) return &f;
    }
    return nullptr;
}

// A failed access check on a group-rw node the injected identity does not belong to.
doctor_fix::Options denied_options(const Fixture& f) {
    doctor_fix::Options o;
    o.root = f.s();
    o.home = "/var/lib/vegajet-test/userdir";
    o.unit_template = (f.root / "unit.template").string();
    std::ofstream(f.root / "unit.template") << "[Service]\nExecStart=%h/.local/bin/vegajet serve\n";
    o.identity.uid = 4242;
    o.identity.groups = {};
    o.identity.group_name = [](gid_t) { return std::string("render"); };
    o.identity_explicit = true;
    return o;
}

void test_missing_node_prints_root_fix() {
    Fixture f;
    const auto rep = rules(f, {});
    const doctor_fix::Options o = denied_options(f);
    auto p = doctor_fix::plan(rep, o);
    VJ_CHECK(p.dry_run);
    const auto* fix = find_fix(p, "kfd.device_node");
    VJ_CHECK(fix != nullptr);
    VJ_CHECK(fix->scope == doctor_fix::Scope::Root);
    VJ_CHECK(fix->code == "VJ-E0002");
    VJ_CHECK(fix->command == "sudo modprobe amdgpu");
    VJ_CHECK(find_fix(p, "kfd.access") == nullptr);  // covered by loading the driver
    const std::string text = doctor_fix::format_text(p, rep);
    VJ_CHECK(text.find("run as root: sudo modprobe amdgpu") != std::string::npos);
    VJ_CHECK(text.find("dry run") != std::string::npos);
    // Dry run writes nothing: the user config/unit paths do not exist yet.
    VJ_CHECK(!fs::exists(f.root / "var/lib/vegajet-test/userdir/.config/vegajet/vegajet.toml"));
    VJ_CHECK(fs::exists(f.root / "unit.template"));
}

void test_group_fix_prints_usermod() {
    Fixture f;
    f.put("dev/kfd", "");
    std::error_code ec;
    fs::permissions(f.root / "dev/kfd", fs::perms::owner_read | fs::perms::owner_write |
                                             fs::perms::group_read | fs::perms::group_write, ec);
    VJ_CHECK(!ec);
    doctor_rules::Options ro;
    ro.identity = denied_options(f).identity;
    ro.identity_explicit = true;
    const auto rep = rules(f, ro);
    VJ_CHECK(rep.find("kfd.access") != nullptr);
    VJ_CHECK(rep.find("kfd.access")->status == doctor_rules::Status::Fail);
    auto p = doctor_fix::plan(rep, denied_options(f));
    const auto* fix = find_fix(p, "kfd.access");
    VJ_CHECK(fix != nullptr);
    VJ_CHECK(fix->code == "VJ-E0001");
    VJ_CHECK(fix->command == "sudo usermod -aG render \"$USER\"");
    VJ_CHECK(fix->needs_relogin);
    const std::string text = doctor_fix::format_text(p, rep);
    VJ_CHECK(text.find("run as root: sudo usermod -aG render") != std::string::npos);
    VJ_CHECK(text.find("log out and back in") != std::string::npos);
}

void test_udev_rule_when_group_bits_absent() {
    Fixture f;
    f.put("dev/kfd", "");
    std::error_code ec;
    fs::permissions(f.root / "dev/kfd", fs::perms::owner_read | fs::perms::owner_write, ec);  // 0600
    VJ_CHECK(!ec);
    doctor_rules::Options ro;
    ro.identity = denied_options(f).identity;
    ro.identity_explicit = true;
    const auto rep = rules(f, ro);
    auto p = doctor_fix::plan(rep, denied_options(f));
    const auto* fix = find_fix(p, "kfd.access");
    VJ_CHECK(fix != nullptr);
    VJ_CHECK(fix->path == "/etc/udev/rules.d/70-vegajet-kfd.rules");
    VJ_CHECK(fix->content.find("KERNEL==\"kfd\"") != std::string::npos);
    VJ_CHECK(fix->command.find("udevadm trigger") != std::string::npos);
    const std::string text = doctor_fix::format_text(p, rep);
    VJ_CHECK(text.find("run as root: write /etc/udev/rules.d/70-vegajet-kfd.rules") != std::string::npos);
}

void test_unsafe_cmdline_is_manual_only() {
    Fixture f;
    f.put("proc/cmdline", "BOOT_IMAGE=/vmlinuz ro amdgpu.vm_block_size=9 quiet\n");
    const auto rep = rules(f, {});
    VJ_CHECK(rep.find("kernel.cmdline.unsafe_vm") != nullptr);
    VJ_CHECK(rep.find("kernel.cmdline.unsafe_vm")->status == doctor_rules::Status::Fail);
    auto p = doctor_fix::plan(rep, denied_options(f));
    VJ_CHECK(find_fix(p, "kernel.cmdline.unsafe_vm") == nullptr);
    bool manual = false;
    for (const auto& m : p.manual) if (m.find("kernel.cmdline.unsafe_vm") != std::string::npos) manual = true;
    VJ_CHECK(manual);
    const std::string text = doctor_fix::format_text(p, rep);
    VJ_CHECK(text.find("--fix never touches it") != std::string::npos);
    VJ_CHECK(!p.ok());
    VJ_CHECK(p.manual_fail > 0);
}

void test_yes_applies_user_level_files_only() {
    Fixture f;
    auto o = denied_options(f);
    o.apply = true;
    const auto rep = rules(f, {});
    auto p = doctor_fix::plan(rep, o);
    VJ_CHECK(find_fix(p, "user.config") != nullptr);
    VJ_CHECK(find_fix(p, "user.cache") != nullptr);
    VJ_CHECK(find_fix(p, "user.unit") != nullptr);
    const auto* root_fix = find_fix(p, "kfd.device_node");
    VJ_CHECK(root_fix != nullptr && !root_fix->applied);
    const int applied = doctor_fix::apply(p, o);
    VJ_CHECK(applied >= 3);
    const fs::path home = f.root / "var/lib/vegajet-test/userdir";
    VJ_CHECK(fs::exists(home / ".config/vegajet/vegajet.toml"));
    VJ_CHECK(fs::is_directory(home / ".cache/vegajet"));
    VJ_CHECK(fs::exists(home / ".config/systemd/user/vegajet.service"));
    {
        std::ifstream c(home / ".config/vegajet/vegajet.toml");
        std::string line, all;
        while (std::getline(c, line)) all += line + "\n";
        VJ_CHECK(all.find("host = \"127.0.0.1\"") != std::string::npos);
        VJ_CHECK(all.find("api_key") == std::string::npos);
    }
    {
        std::ifstream u(home / ".config/systemd/user/vegajet.service");
        std::string line, all;
        while (std::getline(u, line)) all += line + "\n";
        VJ_CHECK(all.find("ExecStart=") != std::string::npos);
    }
    const fs::perms cache_perms = fs::status(home / ".cache/vegajet").permissions();
    VJ_CHECK((cache_perms & fs::perms::owner_all) == fs::perms::owner_all);
    VJ_CHECK((cache_perms & fs::perms::group_all) == fs::perms::none);
    VJ_CHECK(p.pending_root > 0);
    VJ_CHECK(!p.ok());  // a root-level fix is still pending
    const std::string text = doctor_fix::format_text(p, rep);
    VJ_CHECK(text.find("applied:") != std::string::npos);
    const std::string json = doctor_fix::to_json(p, rep);
    VJ_CHECK(json.find("\"schema\": \"vegajet-doctor-fix/1\"") != std::string::npos);
    VJ_CHECK(json.find("VJ-E0002") != std::string::npos);
    VJ_CHECK(json.find("\"applied\": true") != std::string::npos);

    // Idempotent: a second plan has no user-level fix left, and existing files are not rewritten.
    const auto rep2 = rules(f, {});
    auto p2 = doctor_fix::plan(rep2, o);
    VJ_CHECK(find_fix(p2, "user.config") == nullptr);
    VJ_CHECK(find_fix(p2, "user.cache") == nullptr);
    VJ_CHECK(find_fix(p2, "user.unit") == nullptr);
    doctor_fix::apply(p2, o);
}

void test_xdg_paths_are_respected() {
    Fixture f;
    ScopedEnv config("XDG_CONFIG_HOME", "/var/lib/vegajet-test/xdg-config");
    ScopedEnv cache("XDG_CACHE_HOME", "/var/lib/vegajet-test/xdg-cache");
    auto o = denied_options(f);
    o.apply = true;
    auto p = doctor_fix::plan(rules(f, {}), o);
    VJ_CHECK(doctor_fix::apply(p, o) >= 3);
    VJ_CHECK(fs::exists(f.root / "var/lib/vegajet-test/xdg-config/vegajet/vegajet.toml"));
    VJ_CHECK(fs::exists(f.root / "var/lib/vegajet-test/xdg-config/systemd/user/vegajet.service"));
    VJ_CHECK(fs::is_directory(f.root / "var/lib/vegajet-test/xdg-cache/vegajet"));
    VJ_CHECK(!fs::exists(f.root / "var/lib/vegajet-test/userdir/.config"));
}

void test_default_without_allow_root_explains_flag_and_never_runs() {
    Fixture f;
    const auto rep = rules(f, {});
    auto o = denied_options(f);
    o.apply = true;
    o.allow_root = false;
    int calls = 0;
    o.root_runner = [&](const doctor_fix::Fix&, std::string&) {
        ++calls;
        return true;
    };
    auto p = doctor_fix::plan(rep, o);
    doctor_fix::apply(p, o);
    VJ_CHECK(calls == 0);
    VJ_CHECK(p.pending_root > 0);
    VJ_CHECK(!p.root_consent_granted);
    const std::string text = doctor_fix::format_text(p, rep);
    VJ_CHECK(text.find("run as root: sudo modprobe amdgpu") != std::string::npos);
    VJ_CHECK(text.find("--allow-root") != std::string::npos);
}

void test_allow_root_refuses_on_no_empty_eof_and_non_tty() {
    struct Case {
        const char* input;
        bool is_tty;
    };
    const Case cases[] = {
        {"n\n", true},
        {"NO\n", true},
        {"\n", true},
        {"maybe\n", true},
        {"", true},      // EOF
        {"y\n", false},  // non-TTY without --yes must refuse
    };
    for (const auto& tc : cases) {
        Fixture f;
        const auto rep = rules(f, {});
        auto o = denied_options(f);
        o.apply = false;
        o.allow_root = true;
        o.is_tty = tc.is_tty;
        std::istringstream in(tc.input);
        std::ostringstream out;
        o.prompt_in = &in;
        o.prompt_out = &out;
        int calls = 0;
        o.root_runner = [&](const doctor_fix::Fix&, std::string&) {
            ++calls;
            return true;
        };
        auto p = doctor_fix::plan(rep, o);
        const int applied = doctor_fix::apply(p, o);
        VJ_CHECK(applied == 0);
        VJ_CHECK(calls == 0);
        VJ_CHECK(!p.root_consent_granted);
        VJ_CHECK(p.pending_root > 0);
        VJ_CHECK(out.str().find("sudo modprobe amdgpu") != std::string::npos);
        if (tc.is_tty) {
            VJ_CHECK(p.root_consent_prompted);
            VJ_CHECK(out.str().find("Apply root fixes? [y/N]: ") != std::string::npos);
        } else {
            VJ_CHECK(!p.root_consent_prompted);
            VJ_CHECK(out.str().find("Non-interactive") != std::string::npos);
        }
        const std::string text = doctor_fix::format_text(p, rep);
        VJ_CHECK(text.find("declined") != std::string::npos);
    }
}

void test_allow_root_yes_tty_approves_and_invokes_runner() {
    Fixture f;
    const auto rep = rules(f, {});
    auto o = denied_options(f);
    o.apply = false;
    o.allow_root = true;
    o.is_tty = true;
    std::istringstream in("y\n");
    std::ostringstream out;
    o.prompt_in = &in;
    o.prompt_out = &out;
    std::vector<std::string> executed;
    o.root_runner = [&](const doctor_fix::Fix& fix, std::string&) {
        executed.push_back(fix.command);
        return true;
    };
    auto p = doctor_fix::plan(rep, o);
    const int applied = doctor_fix::apply(p, o);
    VJ_CHECK(applied == 1);
    VJ_CHECK(p.root_consent_prompted);
    VJ_CHECK(p.root_consent_granted);
    VJ_CHECK(p.pending_root == 0);
    VJ_CHECK(executed.size() == 1);
    VJ_CHECK(executed[0] == "sudo modprobe amdgpu");
    VJ_CHECK(out.str().find("Apply root fixes? [y/N]: ") != std::string::npos);
    const std::string text = doctor_fix::format_text(p, rep);
    VJ_CHECK(text.find("applied (root): sudo modprobe amdgpu") != std::string::npos);
}

void test_allow_root_with_yes_flag_approves_non_tty() {
    Fixture f;
    const auto rep = rules(f, {});
    auto o = denied_options(f);
    o.apply = true;       // --yes
    o.allow_root = true;  // --allow-root
    o.is_tty = false;
    std::ostringstream out;
    o.prompt_out = &out;
    std::vector<std::string> executed;
    o.root_runner = [&](const doctor_fix::Fix& fix, std::string&) {
        executed.push_back(fix.command);
        return true;
    };
    auto p = doctor_fix::plan(rep, o);
    const int applied = doctor_fix::apply(p, o);
    VJ_CHECK(applied >= 4);  // 3 user fixes + 1 root fix
    VJ_CHECK(!p.root_consent_prompted);
    VJ_CHECK(p.root_consent_granted);
    VJ_CHECK(p.pending_root == 0);
    VJ_CHECK(executed.size() == 1);
    VJ_CHECK(executed[0] == "sudo modprobe amdgpu");
}

}  // namespace

int main() {
    ScopedEnv config("XDG_CONFIG_HOME", nullptr);
    ScopedEnv cache("XDG_CACHE_HOME", nullptr);
    test_missing_node_prints_root_fix();
    test_group_fix_prints_usermod();
    test_udev_rule_when_group_bits_absent();
    test_unsafe_cmdline_is_manual_only();
    test_yes_applies_user_level_files_only();
    test_xdg_paths_are_respected();
    test_default_without_allow_root_explains_flag_and_never_runs();
    test_allow_root_refuses_on_no_empty_eof_and_non_tty();
    test_allow_root_yes_tty_approves_and_invokes_runner();
    test_allow_root_with_yes_flag_approves_non_tty();
    std::printf("test_doctor_fix: device-node/group/udev fixes, cmdline manual-only, user-level apply, root consent OK\nPASS\n");
    return 0;
}

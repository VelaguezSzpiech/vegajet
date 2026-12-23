// SPDX-License-Identifier: AGPL-3.0-only
#include "core/rig_safety_armor.hpp"
#include "core/kfd_device.hpp"
#include "core/quiesce.hpp"
#include <cstdio>
#include <sys/wait.h>
#include <unistd.h>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #x); return 1; } } while (0)

int main() {
    using namespace vegajet;
    using namespace armor;
    const char* waiver = "VJ_I_ACCEPT_CARD48_FREEZE";
    unsetenv(waiver);
    double gib = 0;
    CHECK(arena_request(true, nullptr, gib).empty());
    CHECK(gib * kGiB == (kCapBytes / kBo) * kBo);
    CHECK(arena_request(true, "30.2", gib).empty() && gib <= 30.2);
    CHECK(arena_request(true, "4", gib).empty() && gib == 4);
    CHECK(arena_request(false, nullptr, gib).empty() && gib == 30.2);
    CHECK(!slab_ok(0) && slab_ok(kCapBytes) && !slab_ok(kCapBytes + 1));
    for (auto s : {"30.200001", "30.8", "nan", "inf", "30.2GB", "", "0", "-3"})
        CHECK(!arena_request(true, s, gib).empty());
    setenv(waiver, "true", 1);
    CHECK(!arena_request(true, "30.8", gib).empty());
    setenv(waiver, "1", 1);
    CHECK(arena_request(true, "30.8", gib).empty() && gib == 30.8 && slab_ok(kCapBytes + 1));
    CHECK(!arena_request(true, "nan", gib).empty() && !slab_ok(0));

    const std::string ok = "Other: 8\nSwapFree: 12 kB\nMemAvailable:\t41943040 kB\nSwapTotal: 12 kB\n";
    auto host = [](const std::string& mem, const std::string& status = "VmSwap: 0 kB\n") {
        std::istringstream m(mem), s(status);
        return host_check(m, s);
    };
    CHECK(host(ok).empty());
    CHECK(host("MemAvailable: 99999999 kB\nSwapTotal: 0 kB\nSwapFree: 0 kB\n").empty());
    CHECK(!host("MemAvailable: 41943039 kB\nSwapTotal: 0 kB\nSwapFree: 0 kB\n").empty());
    CHECK(!host("MemAvailable: 41943040 kB\nSwapTotal: 1 kB\nSwapFree: 0 kB\n").empty());
    CHECK(!host("MemAvailable: 41943040 kB\nSwapTotal: 0 kB\nSwapFree: 1 kB\n").empty());
    CHECK(!host("").empty() && !host(ok + "SwapTotal: 12 kB\n").empty());
    CHECK(!host("MemAvailable: 41943040 kB\nSwapTotal: 0 kB\n").empty());
    for (auto s : {"", "VmSwap: -1 kB", "VmSwap: 1 kB", "VmSwap: 0 MB", "VmSwap: 0 kB junk",
                   "VmSwap: 18446744073709551616 kB", "VmSwap: 0 kB\nVmSwap: 0 kB"}) CHECK(!host(ok, s).empty());
    std::istringstream bad(ok), status("VmSwap: 0 kB");
    bad.setstate(std::ios::badbit);
    CHECK(!host_check(bad, status).empty());

    vmplan::TokenPlan plan;
    plan.launches.emplace_back().kernel = vmplan::Kernel::Ds41Aux;
    plan.n_layers = 2;
    setenv("VJ_ALLOW_QUARANTINED", "1", 1);
    for (auto value : {"1", "on", "yes", "true", "unexpected"}) {
        setenv(ds41_dspark_q2::kQ2ExpertsEnv, value, 1);
        CHECK(!check_plan(&plan).empty() && !check_plan(nullptr).empty());
    }
    unsetenv(ds41_dspark_q2::kQ2ExpertsEnv);
    CHECK(check_plan(&plan).empty());
    plan.launches.front().attrs["dspark_q2_experts"] = 1;
    CHECK(!check_plan(&plan).empty());
    plan.launches.front().attrs.clear();
    plan.fast_prefill = true;
    plan.launches.front().attrs = {{"mtp_stage", 1}, {"fast_prefill_moe_q3", 1}};
    CHECK(check_plan(&plan).empty());
    plan.n_layers = 40;
    CHECK(check_plan(&plan).find("FAST_PREFILL") != std::string::npos);
    plan.launches.front().kernel = vmplan::Kernel::Attn;
    CHECK(check_plan(&plan).empty());

    // Separate children exercise each signal without adding a latch-reset API.
    for (int sig : {SIGINT, SIGTERM, SIGUSR1}) {
        pid_t child = fork();
        CHECK(child >= 0);
        if (!child) {
            vj_install_quiesce_signals();
            CHECK(!kfd::Device::drain_requested());
            CHECK(std::raise(sig) == 0 && quiesce::requested() && kfd::Device::drain_requested());
            _exit(0);
        }
        int result = 0;
        CHECK(waitpid(child, &result, 0) == child && WIFEXITED(result) && WEXITSTATUS(result) == 0);
    }
    std::puts("PASS: arena + alignment, proc fail-closed, Q2/FAST_PREFILL quarantine, three drain signals");
}

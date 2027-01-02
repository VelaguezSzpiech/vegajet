// SPDX-License-Identifier: AGPL-3.0-only
#include "tools/m5n/m5n_heat.hpp"
#include <cstdio>
#include <cstdlib>
#include <filesystem>
int main() {
    namespace fs = std::filesystem;
    using namespace std::chrono_literals;
    char t[] = "/tmp/m5n_heat_XXXXXX";
    const std::string root = mkdtemp(t);
    int bad = 0;
    const auto ok = [&](bool c, const char* n) { if (!c) std::printf("FAIL %s\n", n), ++bad; };
    const auto put = [&](int i, const char* f, const std::string& v) {
        const std::string d = root + "/0000:0" + std::to_string(i) + ":00.0/hwmon/hwmon" + std::to_string(i);
        fs::create_directories(d);
        std::ofstream(d + "/x") << v;
        fs::rename(d + "/x", d + "/" + f);
    };
    const auto limits = vegajet::m5n::HeatGuard::policy(root + "/no-site-override");
    ok(limits.junction == 88 && limits.junction_ok == 78 && limits.hbm == 71 && limits.hbm_ok == 64,
       "published default policy; never read this machine's configuration in a fixture");
    for (int i : {3, 5}) put(i, "temp2_input", "60000"), put(i, "temp3_input", "50000");
    fs::create_directories(root + "/module");  // not a card
    {
        vegajet::m5n::HeatGuard g(root, limits);
        ok(g.cards() == 2 && !g.hot() && g.wait(), "cool");
        put(5, "temp2_input", "88000"); std::this_thread::sleep_for(300ms);
        ok(g.hot() && !g.wait(100ms) && g.paused_ms() >= 99, "junction");
        put(5, "temp2_input", "79000"); std::this_thread::sleep_for(300ms);
        ok(g.hot(), "stays paused until cool");
        put(5, "temp2_input", "78000"); ok(g.wait(2s), "resumes");
        put(3, "temp3_input", "71000"); std::this_thread::sleep_for(300ms);
        ok(g.hot(), "memory");
        put(3, "temp3_input", "65000"); std::this_thread::sleep_for(300ms);
        ok(g.hot(), "memory stays paused above resume");
        put(3, "temp3_input", "64000"); ok(g.wait(2s), "memory resumes");
        put(5, "temp2_input", "-1000"); std::this_thread::sleep_for(300ms);
        ok(g.hot() && !g.wait(50ms), "invalid powered-card temperature counts as hot");
        put(5, "temp2_input", "60000"); ok(g.wait(2s), "recovers on a valid sample");
        fs::remove(root + "/0000:0" "3:00.0/hwmon/hwmon3/temp2_input"); std::this_thread::sleep_for(300ms);
        ok(g.hot(), "unreadable sensor counts as hot");
    }
    put(3, "temp2_input", "60000"), fs::create_directories(root + "/0000:0" "7:00.0");
    { vegajet::m5n::HeatGuard g(root, limits); ok(g.cards() == 3 && g.hot(), "a card without sensors counts as hot"); }
    { vegajet::m5n::HeatGuard g(root + "/none", limits); ok(g.hot() && !g.wait(50ms), "no cards"); }
    fs::remove_all(root);
    std::puts(bad ? "m5n heat: FAIL" : "m5n heat: PASS");
    return bad != 0;
}

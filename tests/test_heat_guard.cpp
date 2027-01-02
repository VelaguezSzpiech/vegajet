// SPDX-License-Identifier: AGPL-3.0-only
#include "core/heat_guard.hpp"
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <sstream>
int main() {
    namespace fs = std::filesystem;
    using namespace std::chrono_literals;
    auto t = (fs::temp_directory_path() / "vj_heat_XXXXXX").string();
    if (!mkdtemp(t.data())) return 1;
    const std::string root = t;
    setenv("HOME", root.c_str(), 1);
    unsetenv("VJ_VRMEM1_PAUSE"); unsetenv("VJ_VRMEM1_RESUME");
    int bad = 0;
    const auto ok = [&](bool c, const char* n) { if (!c) std::printf("FAIL %s\n", n), ++bad; };
    using G=vegajet::HeatGuard;
    auto parse = [](const char* text) { std::istringstream in(text); return G::vrmem_read(in, 100); };
    ok(parse("126 90\n") == 126 && parse("132 89") == -1 && parse("132 101") == -1, "freshness");
    ok(parse("132") == -1 && parse("132 99x") == -1 && parse("bad 100") == -1, "malformed");
    for (auto v:{"87","89","88\nJUNCTION_PAUSE=88","xx"}) {
        std::ofstream(root+"/test") << "JUNCTION_PAUSE=" << v << "\nJUNCTION_RESUME=78\nHBM_PAUSE=71\nHBM_RESUME=64\n";
        try { ok(G::policy(root+"/test").junction==87 && std::string(v)=="87","policy"); }
        catch(const std::runtime_error&) { ok(std::string(v)!="87","invalid policy"); }
    }
    const auto put = [&](int i, const char* f, const std::string& v) {
        const std::string d = root + "/0000:0" + std::to_string(i) + ":00.0/hwmon/hwmon" + std::to_string(i);
        fs::create_directories(d);
        std::ofstream(d + "/x") << v;
        fs::rename(d + "/x", d + "/" + f);
    };
    for (int i : {3, 5}) put(i, "temp2_input", "60000"), put(i, "temp3_input", "50000");
    fs::create_directories(root + "/module");  // not a card
    fs::create_directories(root + "/local-ai/run");
    const auto vr = [&](int raw, int age = 0) {
        std::ofstream(root + "/sample") << raw << ' ' << std::time(nullptr) - age << '\n';
        fs::rename(root + "/sample", G::vrmem_path());
        std::this_thread::sleep_for(250ms);
    };
    {
        G g(root, {});
        ok(!g.hot(), "missing VrMem1");
        vr(126); ok(g.hot() && !g.hard_stop(), "VrMem1 pause");
        vr(121); ok(g.hot(), "VrMem1 hysteresis");
        vr(120); ok(!g.hot(), "VrMem1 resume");
        vr(132, 11); ok(!g.hot(), "stale VrMem1");
        vr(132); vr(110); ok(g.hard_stop() && !g.wait(2s) && g.paused_ms() < 100, "latched hard stop");
    }
    setenv("VJ_VRMEM1_PAUSE", "124", 1); setenv("VJ_VRMEM1_RESUME", "118", 1);
    {
        G g(root, {});
        vr(124); ok(g.hot(), "custom pause");
        vr(119); ok(g.hot(), "custom hysteresis");
        vr(118); ok(!g.hot(), "custom resume");
    }
    unsetenv("VJ_VRMEM1_PAUSE"); unsetenv("VJ_VRMEM1_RESUME");
    {
        vegajet::HeatGuard g(root);
        ok(g.cards() == 2 && !g.hot() && g.wait(), "cool");
        put(5, "temp2_input", "87000"); put(3, "temp3_input", "70000"); std::this_thread::sleep_for(300ms);
        ok(!g.hot(), "below pause thresholds"); put(3, "temp3_input", "64000");
        put(5, "temp2_input", "88000"); std::this_thread::sleep_for(300ms);
        ok(g.hot() && !g.wait(100ms) && g.paused_ms() >= 99, "junction");
        put(5, "temp2_input", "79000"); std::this_thread::sleep_for(300ms);
        ok(g.hot(), "stays paused until cool");
        put(5, "temp2_input", "78000"); ok(g.wait(2s), "resumes");
        put(3, "temp3_input", "71000"); std::this_thread::sleep_for(300ms);
        ok(g.hot(), "memory");
        put(3, "temp3_input", "64000"); ok(g.wait(2s), "memory resumes");
        fs::remove(root + "/0000:03:00.0/hwmon/hwmon3/temp2_input"); std::this_thread::sleep_for(300ms);
        ok(g.hot(), "unreadable sensor counts as hot");
    }
    put(3, "temp2_input", "60000"), fs::create_directories(root + "/0000:07:00.0");
    { vegajet::HeatGuard g(root); ok(g.cards() == 3 && g.hot(), "a card without sensors counts as hot"); }
    { vegajet::HeatGuard g(root + "/none"); ok(g.hot() && !g.wait(50ms), "no cards"); }
    fs::remove_all(root);
    std::puts(bad ? "heat guard: FAIL" : "heat guard: PASS");
    return bad != 0;
}

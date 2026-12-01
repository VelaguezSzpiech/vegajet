// SPDX-License-Identifier: AGPL-3.0-only
// Auto defaults (VJ-219): the planner fills only what the user left open. Covers the card-count TP choice, the
// context/KV tier from the model budget, the batch tier, measured-acceptance speculation, and the precedence
// flag > VEGAJET_* > auto. Pure CPU: estimated inventory, no sysfs probe, no device.
#include "core/auto_defaults.hpp"
#include "tests/test_common.hpp"

#include <cstdlib>
#include <string>

using namespace vegajet;

namespace {

planning::ModelBudget dense_30b() {
    planning::ModelBudget m;
    m.name = "synthetic-30B";
    m.total_billion = 30;
    m.active_billion = 30;
    m.layers = 48;
    m.kv_kib_per_token = 96;
    m.source_max_bpw = 99;
    return m;
}

hw::Profile cards(const char* spec) {
    hw::Profile p;
    std::string err;
    VJ_CHECK(planning::inventory(spec, p).code == status::ErrorCode::None);
    return p;
}

void clear_env() {
    for (const char* n : {"VEGAJET_TP", "VEGAJET_CTX", "VEGAJET_BATCH", "VEGAJET_KV", "VEGAJET_SPEC"}) ::unsetenv(n);
}

} // namespace

int main() {
    clear_env();
    const hw::Profile hw3 = cards("mi50-32:3");
    const auto model = dense_30b();

    // Auto: one card per same-ISA device; the planner keeps a 32k context and q8_0 KV with room to spare.
    {
        const auto d = autodef::pick(autodef::Mode::Bench, hw3, 128, &model);
        VJ_CHECK(d.tp == 3);
        VJ_CHECK(d.ctx == 32768);
        VJ_CHECK(d.batch == 1024);
        VJ_CHECK(d.kv == "q8_0");
        VJ_CHECK(d.spec == "off");
        VJ_CHECK(d.any_auto);
        VJ_CHECK(d.why_tp.find("3 same-ISA") != std::string::npos);
        VJ_CHECK(d.why_ctx.find("auto: planner") != std::string::npos);
        VJ_CHECK(autodef::format(d).find("\n  ctx=") != std::string::npos);
    }

    // Serve base is smaller and one sequence, still planned against the same profile.
    {
        const auto d = autodef::pick(autodef::Mode::Serve, hw3, 128, &model);
        VJ_CHECK(d.ctx == 8192);
        VJ_CHECK(d.batch == 1);
    }

    // No card visible: stay on the documented defaults instead of planning against an empty profile.
    {
        const auto d = autodef::pick(autodef::Mode::Bench, hw::Profile{}, 128, &model);
        VJ_CHECK(d.tp == 1);
        VJ_CHECK(d.ctx == 32768);
        VJ_CHECK(d.kv == "f16");
        VJ_CHECK(d.why_tp.find("no gfx906 card") != std::string::npos);
    }

    // Explicit flags win over everything, including environment values.
    {
        ::setenv("VEGAJET_TP", "2", 1);
        autodef::Explicit ex;
        ex.tp = 1;
        ex.ctx = 4096;
        ex.batch = 256;
        ex.kv = std::string("q4_0");
        ex.spec = std::string("suffix");
        const auto d = autodef::pick(autodef::Mode::Bench, hw3, 128, &model, ex);
        VJ_CHECK(d.tp == 1);
        VJ_CHECK(d.ctx == 4096);
        VJ_CHECK(d.batch == 256);
        VJ_CHECK(d.kv == "q4_0");
        VJ_CHECK(d.spec == "suffix");
        VJ_CHECK(!d.any_auto);
        VJ_CHECK(d.why_tp.find("flag: --tp") != std::string::npos);
        clear_env();
    }

    // Environment is next: it beats the planner but loses to a flag.
    {
        ::setenv("VEGAJET_TP", "2", 1);
        ::setenv("VEGAJET_CTX", "4096", 1);
        ::setenv("VEGAJET_BATCH", "256", 1);
        ::setenv("VEGAJET_KV", "q4_0", 1);
        ::setenv("VEGAJET_SPEC", "suffix", 1);
        const auto d = autodef::pick(autodef::Mode::Bench, hw3, 128, &model);
        VJ_CHECK(d.tp == 2);
        VJ_CHECK(d.ctx == 4096);
        VJ_CHECK(d.batch == 256);
        VJ_CHECK(d.kv == "q4_0");
        VJ_CHECK(d.spec == "suffix");
        VJ_CHECK(d.why_ctx.find("env VEGAJET_CTX=4096") != std::string::npos);
        clear_env();
    }

    // A measured acceptance rate >= 60% turns suffix speculation on; below it stays off.
    {
        const auto on = autodef::pick(autodef::Mode::Bench, hw3, 128, &model, {}, 75);
        VJ_CHECK(on.spec == "suffix");
        const auto off = autodef::pick(autodef::Mode::Bench, hw3, 128, &model, {}, 40);
        VJ_CHECK(off.spec == "off");
    }

    // Planner refusal shrinks the context instead of handing back an impossible one.
    {
        const auto d = autodef::pick(autodef::Mode::Bench, cards("mi50-16:1"), 128, &model);
        VJ_CHECK(d.ctx >= 2048);
        VJ_CHECK(d.ctx <= 32768);
    }

    clear_env();
    std::printf("test_auto_defaults: OK\n");
    return 0;
}

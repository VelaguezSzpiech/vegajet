// SPDX-License-Identifier: AGPL-3.0-only
#include "core/vm_lower_ds41.hpp"

#include <cstdio>
#include <cstdlib>
#include <fstream>

namespace vegajet::vmplan {

int ds41_plan_cli(const std::vector<std::string>& args) {
    std::string model, layers = "all", mtp = "all", json_out;
    Ds41Recipe recipe = Ds41Recipe::BTrunkW4;
    uint32_t tp = 3, kept = 160;
    bool quiet = false;
    for (size_t i = 0; i < args.size(); ++i) {
        const std::string& a = args[i];
        const auto val = [&](std::string* dst) {
            if (i + 1 >= args.size()) { std::fprintf(stderr, "plan-only: %s needs a value\n", a.c_str()); return false; }
            *dst = args[++i];
            return true;
        };
        std::string v;
        if (a == "--plan-only" || a == "--ds41") continue;
        else if (a == "--quiet") quiet = true;
        else if (a == "--layers") { if (!val(&layers)) return 2; }
        else if (a == "--mtp") { if (!val(&mtp)) return 2; }
        else if (a == "--plan-json") { if (!val(&json_out)) return 2; }
        else if (a == "--slice") {
            if (!val(&v)) return 2;
            if (v == "realslice") { layers = "0,2-9"; mtp = "none"; }
            else if (v == "mini13") { layers = "0,1,2,3,14,19,20,21,24,39"; mtp = "all"; }
            else { std::fprintf(stderr, "plan-only: unknown slice '%s' (realslice | mini13)\n", v.c_str()); return 2; }
        } else if (a == "--recipe") {
            if (!val(&v)) return 2;
            if (!parse_recipe(v, &recipe)) { std::fprintf(stderr, "plan-only: --recipe verbatim|b|b-trunk-w4\n"); return 2; }
        } else if (a == "--tp") { if (!val(&v)) return 2; tp = static_cast<uint32_t>(std::atoi(v.c_str())); }
        else if (a == "--kept-experts") { if (!val(&v)) return 2; kept = static_cast<uint32_t>(std::atoi(v.c_str())); }
        else if (!a.empty() && a[0] != '-' && model.empty()) model = a;
        else if (a == "--gpus" || a == "--vram" || a == "--ctx") { ++i; }  // rig flags are accepted and ignored here
    }
    if (model.empty() || tp < 1) { std::fprintf(stderr, "usage: plan-only <checkpoint dir> [--slice realslice|mini13] [--layers L] [--mtp L] [--recipe R] [--tp N] [--plan-json F]\n"); return 2; }
    SafetensorsSet set;
    if (!set.open(model)) { std::fprintf(stderr, "plan-only: cannot open %s: %s\n", model.c_str(), set.error().c_str()); return 2; }
    Ds41Spec spec;
    std::string err;
    spec.model = model;
    if (!load_ds41_spec(set, layers, mtp, spec, &err)) { std::fprintf(stderr, "plan-only: %s\n", err.c_str()); return 2; }
    spec.model = model;
    const TokenPlan plan = lower_ds41(spec, recipe, tp);
    const Ds41Report r = analyze_ds41(spec, plan, recipe, tp, kept);
    if (!quiet) {
        std::printf("loader name map: %llu tensors, %llu classified (%llu vision/aligner), %zu unknown; %llu / %llu .scale companions resolve to a weight\n",
                    static_cast<unsigned long long>(spec.n_tensors), static_cast<unsigned long long>(spec.n_classified),
                    static_cast<unsigned long long>(spec.n_vision), spec.unknown.size(),
                    static_cast<unsigned long long>(spec.n_scales_resolved), static_cast<unsigned long long>(spec.n_scales));
        for (const auto& u : spec.unknown) std::printf("  unknown tensor: %s\n", u.c_str());
        std::fputs(report_text(r).c_str(), stdout);
    }
    if (!json_out.empty()) {
        std::ofstream f(json_out);
        f << report_json(r);
        if (!f) { std::fprintf(stderr, "plan-only: cannot write %s\n", json_out.c_str()); return 2; }
    }
    return r.lowered_all() && spec.unknown.empty() ? 0 : 1;
}

}  // namespace vegajet::vmplan

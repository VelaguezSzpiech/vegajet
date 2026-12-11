// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

#include "core/hw_profile.hpp"
#include "core/json_lite.hpp"
#include "core/universal_executor.hpp"
#include "core/vj_error.hpp"
#include "core/vm_plan_audit.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <limits>
#include <string>
#include <vector>

namespace vegajet::cli {

// Old calibration files have timing data but no schema or inventory capacities. Read them as
// calibration only; do not make a malformed versioned inventory look like a legacy calibration.
inline bool plan_audit_roofline(const std::string& path, quant::HardwareRooflineProfile& out) {
    std::ifstream in(path);
    if (!in) return false;
    const std::string text((std::istreambuf_iterator<char>(in)), {});
    json::Value root;
    if (!json::Parser(text).parse(root) || !root.is_object() || root.get("schema")) return false;
    const auto* gpus = root.get("gpus");
    if (!gpus || !gpus->is_array() || gpus->arr.empty() || gpus->arr.size() > hw::kMaxGpus) return false;
    quant::HardwareRooflineProfile profile;
    for (const auto& dev : gpus->arr) {
        const auto positive = [&](const char* key) {
            const auto* v = dev.get(key);
            return v && v->is_number() && std::isfinite(v->num) && v->num > 0.0 ? v->num : 0.0;
        };
        const double cu = positive("n_cu");
        quant::GpuRooflineInfo g;
        g.sclk_ghz = positive("sclk_ghz");
        g.mclk_mhz = positive("mclk_mhz");
        g.bw_hbm_gbs = positive("bw_hbm_gbs");
        g.eta = dev.get("eta") ? positive("eta") : g.eta;
        if (cu < 1.0 || cu > 512.0 || std::floor(cu) != cu || !g.sclk_ghz || !g.mclk_mhz ||
            !g.bw_hbm_gbs || !g.eta || g.eta > 1.0) return false;
        g.n_cu = static_cast<uint32_t>(cu);
        profile.gpus.push_back(g);
    }
    out = std::move(profile);
    return true;
}

inline int run_plan_audit(const std::vector<std::string>& args) {
    universal::ExecutorOptions opt;
    const char* env = vmaudit::output_path();
    std::string path = env ? env : "";
    for (size_t i = 0; i < args.size(); ++i) {
        const auto& a = args[i];
        const auto value = [&]() -> const std::string& {
            if (++i == args.size() || args[i].empty() || args[i][0] == '-')
                throw Error(ErrorCode::Usage, "Missing value for " + a);
            return args[i];
        };
        const auto number = [&](uint32_t max) {
            const auto& text = value();
            uint32_t n = 0;
            const auto r = std::from_chars(text.data(), text.data() + text.size(), n);
            if (r.ec != std::errc() || r.ptr != text.data() + text.size() || !n || n > max)
                throw Error(ErrorCode::Usage, "Invalid positive integer for " + a + ": " + text);
            return n;
        };
        if (a == "--help" || a == "-h") {
            std::puts("vegajet plan --model PATH --audit-json PATH [--tp N] [--ctx N] [--vram-gib N]\n"
                      "Metadata-only VM plan audit (no GPU); VJ_PLAN_AUDIT_JSON sets the default JSON path.");
            return 0;
        }
        if (a == "--audit-json") path = value();
        else if (a == "--tp") opt.tp = number(4);
        else if (a == "--ctx" || a == "--context") opt.ctx = number(std::numeric_limits<uint32_t>::max());
        else if (a == "--vram-gib") opt.vram_budget_bytes = uint64_t(number(std::numeric_limits<uint32_t>::max())) << 30;
        else if ((a == "--model" || a == "-m") && opt.artifact.empty()) opt.artifact = value();
        else if (!a.empty() && a[0] != '-' && opt.artifact.empty()) opt.artifact = a;
        else throw Error(ErrorCode::Usage, "Unknown or duplicate plan audit argument: " + a);
    }
    if (path.empty() || opt.artifact.empty())
        throw Error(ErrorCode::Usage, "plan audit requires a model and an --audit-json output path");
    hw::Profile profile;
    const auto forced = hw::forced_profile_path();
    const auto profile_path = forced.empty() ? hw::default_path() : forced;
    std::string why;
    const bool inventory = hw::load(profile_path, profile, &why);
    quant::HardwareRooflineProfile roofline;
    const bool compact = !inventory && plan_audit_roofline(profile_path, roofline);
    if (!inventory && !compact && !forced.empty())
        throw Error(ErrorCode::Config, "Cannot use pinned plan audit hardware profile: " + why);
    if (inventory) {
        for (const auto& g : profile.gpus) {
            quant::GpuRooflineInfo r;
            r.n_cu = g.cu;
            r.sclk_ghz = g.sclk_ghz;
            r.bw_hbm_gbs = g.bw_gbs;
            r.eta = g.eta;
            roofline.gpus.push_back(r);
        }
        opt.policy.format_bw_gbs = profile.format_bw_gbs;
    }
    if (!roofline.gpus.empty()) {
        opt.policy.i_star = roofline.min_i_star();
        opt.policy.hbm_gbs = std::min_element(roofline.gpus.begin(), roofline.gpus.end(),
            [](const auto& a, const auto& b) { return a.bw_hbm_gbs < b.bw_hbm_gbs; })->bw_hbm_gbs;
    }
    if (!opt.tp) opt.tp = roofline.gpus.empty() ? 3 : static_cast<uint32_t>(std::min<size_t>(3, roofline.gpus.size()));
    const uint64_t reference_vram = 32ull << 30;
    if (compact)
        std::fprintf(stderr, "[vegajet] plan audit: loaded compact roofline calibration (TP=%u)%s\n", opt.tp,
                     opt.vram_budget_bytes ? "" : "; VRAM absent, estimating 32 GiB per rank before context reserve");
    else if (!inventory && !opt.vram_budget_bytes)
        std::fprintf(stderr, "[vegajet] plan audit: no usable hardware profile (%s); estimating TP=%u with 32 GiB per rank\n",
                     why.c_str(), opt.tp);
    if (!opt.vram_budget_bytes) {
        // Never let open_executor probe sysfs for a missing/changed profile. Price the context from
        // GGUF metadata and pass the already-net weight budget, as an explicit offline caller.
        GgufFile file;
        blueprint::Description desc;
        if (!open_split_set(opt.artifact, file, &why) || !blueprint::describe(file, desc, &why))
            throw Error(ErrorCode::Io, "Cannot plan audit model metadata: " + why);
        const auto cap = std::min(inventory ? profile.min_vram_bytes() : reference_vram,
                                  headroom::kTotalHbmCapBytes / opt.tp);
        const auto reserve = headroom::context_reserve(desc, opt.ctx ? opt.ctx : 4096, opt.tp);
        if (reserve.total() >= cap)
            throw Error(ErrorCode::Config, "Plan audit context reserve exceeds the per-rank VRAM budget");
        opt.vram_budget_bytes = cap - reserve.total();
    }
    const auto ex = universal::open_executor(opt, &why);
    if (!ex) throw Error(ErrorCode::Io, why);
    if (!ex->ok()) throw Error(ErrorCode::Config, ex->refusal().describe());
    if (!vmaudit::write_static(*ex, opt.tp, path, &why)) throw Error(ErrorCode::Io, why);
    return 0;
}

} // namespace vegajet::cli

// SPDX-License-Identifier: AGPL-3.0-only
#include "core/auto_defaults.hpp"

#include "core/gpu_family.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unistd.h>

namespace vegajet::autodef {
namespace {
constexpr double kDefaultRamBwGbs = 40.0;
constexpr uint32_t kMinCtx = 2048;

bool parse_u32(const char* text, uint32_t lo, uint32_t hi, uint32_t& out) {
    if (!text || !*text) return false;
    char* end = nullptr;
    const unsigned long v = std::strtoul(text, &end, 10);
    if (!end || *end || v < lo || v > hi) return false;
    out = static_cast<uint32_t>(v);
    return true;
}

const char* env_literal(const char* name) {
    // Literal getenv names keep the CLI reference's environment audit exhaustive.
    if (std::strcmp(name, "VEGAJET_TP") == 0) return std::getenv("VEGAJET_TP");
    if (std::strcmp(name, "VEGAJET_CTX") == 0) return std::getenv("VEGAJET_CTX");
    if (std::strcmp(name, "VEGAJET_BATCH") == 0) return std::getenv("VEGAJET_BATCH");
    if (std::strcmp(name, "VEGAJET_KV") == 0) return std::getenv("VEGAJET_KV");
    if (std::strcmp(name, "VEGAJET_SPEC") == 0) return std::getenv("VEGAJET_SPEC");
    return nullptr;
}

std::string env_value(const char* name) {
    const char* v = env_literal(name);
    return v ? std::string(v) : std::string();
}

// First `tp` cards, with the planner's bandwidth/vram accounting intact. Copy, never mutate the caller's profile.
hw::Profile first_cards(const hw::Profile& hw, uint32_t tp) {
    hw::Profile out = hw;
    if (tp >= out.gpus.size()) return out;
    out.gpus.resize(tp);
    for (auto& g : out.gpus) g.p2p.clear();
    return out;
}

struct PlanView {
    planning::Plan plan;
    bool ok = false;
    double headroom = 0;
};

PlanView solve_at(const planning::ModelBudget& model, const hw::Profile& hw, double ram_gb, uint32_t tp,
                  uint32_t ctx) {
    PlanView v;
    planning::Options o;
    o.ram_gb = ram_gb > 0 ? ram_gb : 128.0;
    o.ram_bw_gbs = kDefaultRamBwGbs;
    o.context_tokens = ctx;
    v.plan = planning::solve(model, first_cards(hw, tp), o);
    v.ok = v.plan.meets_estimated_targets();
    if (v.plan.prediction && v.plan.usable_vram_gb > 0)
        v.headroom = (v.plan.usable_vram_gb - v.plan.prediction->vram_used) / v.plan.usable_vram_gb;
    return v;
}

const char* planner_note(const PlanView& v) {
    if (!v.ok) return v.plan.error.message.c_str();
    return v.plan.prediction ? v.plan.prediction->quant.c_str() : "no prediction";
}
} // namespace

hw::Profile resolve_profile(const std::string& forced_path, std::string* source_kind,
                            std::string* why, bool* ok) {
    if (ok) *ok = true;
    const std::string pinned = hw::forced_profile_path(forced_path);
    if (!pinned.empty()) {
        if (source_kind) *source_kind = "forced";
        hw::Profile forced;
        std::string load_err;
        if (hw::load(pinned, forced, &load_err) && forced.valid(&load_err)) {
            forced.source = "forced";
            if (why) *why = "forced hw_profile: " + pinned;
            return forced;
        }
        if (why) *why = "forced hw_profile failed (" + pinned + "): " + load_err;
        if (ok) *ok = false;
        return hw::Profile{};
    }

    hw::Profile cached;
    std::string cache_err;
    if (hw::load(hw::default_path(), cached, &cache_err) && cached.valid(&cache_err)) {
        if (source_kind) *source_kind = cached.measured ? "probed" : "default";
        if (why) *why = "cached hw_profile.json";  // calibrated: trust measured bandwidth
        cached.source = "cached";
        return cached;
    }
    const auto det = gpu_family::detect("/");
    hw::Profile out;
    out.arch = det.cards.empty() ? "gfx906" : det.cards.front().capabilities.isa;
    out.source = "estimated";
    out.host_ram_gb = hw::probe_host_ram_gb();
    for (const auto& c : det.cards) {
        hw::Gpu g;
        g.index = c.actual.index;
        g.id = "gpu" + std::to_string(g.index);
        g.cu = c.actual.cu;
        g.vram_bytes = c.actual.vram_bytes;
        g.bw_gbs = c.family ? c.family->hbm_gbs : 790.0;
        g.mem = hw::MemKind::HBM2;
        out.gpus.push_back(g);
    }
    if (source_kind) *source_kind = det.cards.empty() ? "default" : "probed";
    if (why) {
        if (det.cards.empty())
            *why = cache_err.empty() ? "no gfx906 card in the KFD topology" : "no cached profile and no card: " + cache_err;
        else
            *why = "estimated from " + std::to_string(det.cards.size()) + " detected card(s)";
    }
    return out;
}

hw::Profile detected_profile(std::string* why) {
    return resolve_profile({}, nullptr, why, nullptr);
}

double host_ram_gb() {
    const long pages = sysconf(_SC_PHYS_PAGES);
    const long page = sysconf(_SC_PAGESIZE);
    if (pages <= 0 || page <= 0) return 128.0;
    return double(pages) * double(page) / 1e9;
}

Decision pick(Mode mode, const hw::Profile& hw, double ram_gb, const planning::ModelBudget* model,
              const Explicit& ex, double spec_acceptance_pct) {
    Decision d;
    const uint32_t base_ctx = mode == Mode::Bench ? 32768u : 8192u;

    // tp: explicit flag > VEGAJET_TP > same-ISA card count the planner can satisfy.
    uint32_t env_tp = 0;
    if (ex.tp) {
        d.tp = *ex.tp;
        d.why_tp = "flag: --tp " + std::to_string(d.tp);
    } else if (parse_u32(env_value("VEGAJET_TP").c_str(), 1, hw::kMaxGpus, env_tp)) {
        d.tp = env_tp;
        d.why_tp = "env VEGAJET_TP=" + std::to_string(d.tp);
    } else {
        d.any_auto = true;
        d.tp = std::max<size_t>(1, std::min<size_t>(hw.gpus.size(), hw::kMaxGpus));
        std::string why = hw.gpus.empty() ? "no gfx906 card in the hardware profile; pass --tp N after installing one"
                                          : std::to_string(hw.gpus.size()) + " same-ISA card(s) detected";
        if (model && !hw.gpus.empty()) {
            while (d.tp > 1 && !solve_at(*model, hw, ram_gb, d.tp, base_ctx).ok) --d.tp;
            const auto v = solve_at(*model, hw, ram_gb, d.tp, base_ctx);
            why += v.ok ? std::string("; planner keeps ") + planner_note(v)
                        : std::string("; planner refuses (") + planner_note(v) + ")";
        }
        d.why_tp = "auto: " + why;
    }
    if (d.tp > hw::kMaxGpus) d.tp = hw::kMaxGpus;

    // ctx: explicit flag > VEGAJET_CTX > largest power-of-two tier the planner fits.
    uint32_t env_ctx = 0;
    if (ex.ctx) {
        d.ctx = *ex.ctx;
        d.why_ctx = "flag: --ctx " + std::to_string(d.ctx);
    } else if (parse_u32(env_value("VEGAJET_CTX").c_str(), 256, 1u << 20, env_ctx)) {
        d.ctx = env_ctx;
        d.why_ctx = "env VEGAJET_CTX=" + std::to_string(d.ctx);
    } else if (!model || hw.gpus.empty()) {
        d.any_auto = true;
        d.ctx = base_ctx;
        d.why_ctx = std::string("auto: ") +
                    (hw.gpus.empty() ? "no gfx906 card in the hardware profile; " : "no model metadata; ") +
                    std::to_string(base_ctx) + "-token default";
    } else {
        d.any_auto = true;
        PlanView chosen;
        uint32_t ctx = base_ctx;
        for (; ctx >= kMinCtx; ctx /= 2) {
            chosen = solve_at(*model, hw, ram_gb, d.tp, ctx);
            if (chosen.ok) break;
        }
        if (!chosen.ok) ctx = kMinCtx;
        d.ctx = ctx;
        char head[64];
        std::snprintf(head, sizeof head, "%.1f%%", std::max(0.0, chosen.headroom) * 100.0);
        d.why_ctx = "auto: planner " + std::string(chosen.ok ? "fits " : "refuses (") + planner_note(chosen) +
                    (chosen.ok ? "; " + std::to_string(ctx) + " tokens, " + head + " VRAM headroom at TP=" +
                                     std::to_string(d.tp)
                               : ")");
    }

    // batch: explicit flag > VEGAJET_BATCH > a prefill chunk sized by the context tier (serve: one sequence).
    uint32_t env_batch = 0;
    if (ex.batch) {
        d.batch = *ex.batch;
        d.why_batch = "flag: " + std::to_string(d.batch);
    } else if (parse_u32(env_value("VEGAJET_BATCH").c_str(), 1, 1024, env_batch)) {
        d.batch = env_batch;
        d.why_batch = "env VEGAJET_BATCH=" + std::to_string(d.batch);
    } else {
        d.any_auto = true;
        if (mode == Mode::Serve) {
            d.batch = 1;
            d.why_batch = "auto: one sequence until --slots asks for more";
        } else {
            d.batch = std::min<uint32_t>(1024, std::max<uint32_t>(128, d.ctx / 16));
            if (d.batch > 512) d.batch = 1024;
            else if (d.batch > 256) d.batch = 512;
            else if (d.batch > 128) d.batch = 256;
            d.why_batch = "auto: prefill chunk for the " + std::to_string(d.ctx) + "-token context";
        }
    }

    // KV dtype: explicit flag > VEGAJET_KV > q8_0, q4_0 when the planner leaves < 10% VRAM headroom.
    const std::string env_kv = env_value("VEGAJET_KV");
    if (ex.kv) {
        d.kv = *ex.kv;
        d.why_kv = "flag: --kv-type " + d.kv;
    } else if (env_kv == "f16" || env_kv == "q8_0" || env_kv == "q4_0") {
        d.kv = env_kv;
        d.why_kv = "env VEGAJET_KV=" + d.kv;
    } else if (!model || hw.gpus.empty()) {
        d.any_auto = true;
        d.kv = "f16";
        d.why_kv = std::string("auto: ") +
                   (hw.gpus.empty() ? "no gfx906 card in the hardware profile; " : "no model metadata; ") + "keep f16 KV";
    } else {
        d.any_auto = true;
        const auto v = solve_at(*model, hw, ram_gb, d.tp, d.ctx);
        d.kv = v.ok && v.headroom < 0.10 ? "q4_0" : "q8_0";
        char pct[32];
        std::snprintf(pct, sizeof pct, "%.1f%%", std::max(0.0, v.headroom) * 100.0);
        d.why_kv = std::string("auto: planner leaves ") + pct + " VRAM headroom (" +
                   (d.kv == "q4_0" ? "tight: q4_0" : "q8_0 default") + ")";
    }

    // Speculation: explicit flag > VEGAJET_SPEC > on only with a measured acceptance rate >= 60%.
    const std::string env_spec = env_value("VEGAJET_SPEC");
    if (ex.spec) {
        d.spec = *ex.spec;
        d.why_spec = "flag: " + d.spec;
    } else if (env_spec == "off" || env_spec == "suffix" || env_spec == "auto") {
        d.spec = env_spec;
        d.why_spec = "env VEGAJET_SPEC=" + d.spec;
    } else {
        d.any_auto = true;
        d.spec = spec_acceptance_pct >= 60.0 ? "suffix" : "off";
        d.why_spec = d.spec == "suffix"
                         ? "auto: measured acceptance " + std::to_string(static_cast<int>(spec_acceptance_pct)) + "% >= 60%"
                         : "auto: no measured acceptance >= 60%; run bench, then VEGAJET_SPEC=suffix to force it";
    }
    return d;
}

std::string format(const Decision& d) {
    char b[512];
    std::string s;
    std::snprintf(b, sizeof b, "  tp=%-2u %s\n", d.tp, d.why_tp.c_str());
    s += b;
    std::snprintf(b, sizeof b, "  ctx=%-5u %s\n", d.ctx, d.why_ctx.c_str());
    s += b;
    std::snprintf(b, sizeof b, "  batch=%-4u %s\n", d.batch, d.why_batch.c_str());
    s += b;
    std::snprintf(b, sizeof b, "  kv=%-5s %s\n", d.kv.c_str(), d.why_kv.c_str());
    s += b;
    std::snprintf(b, sizeof b, "  spec=%-6s %s", d.spec.c_str(), d.why_spec.c_str());
    s += b;
    return s;
}

} // namespace vegajet::autodef

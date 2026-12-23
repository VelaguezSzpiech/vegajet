// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "core/dspark_shortlist.hpp"

#include <charconv>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <string_view>
#include <vector>

namespace vegajet {

// Only explicit CLI values belong here. In particular, bench/run --raw affects
// prompt formatting, not the engine. A config's implicit spec=off is not an opt-out.
struct Ds41PackOptions {
    uint32_t tp = 0, ctx = 0, selected = 0, slots = 1;
    bool raw_engine = false, host_logits = false, dump_logits = false;
    std::string explicit_spec;
    bool no_fast_prefill = false;
    std::string dspark_p_min;
};

struct Ds41PackPolicy {
    uint32_t tp = 0, ctx = 0, slots = 1;
    bool applied = false, verify_defaulted = false, cascade_defaulted = false, vram_kernarg_defaulted = false;
    std::string shortlist, summary, error;
};

namespace ds41_policy {
inline bool on(std::string_view s) { return s == "1" || s == "on" || s == "true" || s == "yes"; }
inline bool off(std::string_view s) { return s == "0" || s == "off" || s == "false" || s == "no"; }
inline bool number(std::string_view s, uint32_t& n) {
    const auto r = std::from_chars(s.data(), s.data() + s.size(), n);
    return r.ec == std::errc{} && r.ptr == s.data() + s.size();
}
inline bool probability(std::string_view s) {
    double p = 0;
    const auto r = std::from_chars(s.data(), s.data() + s.size(), p);
    return r.ec == std::errc{} && r.ptr == s.data() + s.size() && p >= 0 && p <= 1;
}

// Collect changes before publishing anything to legacy getenv readers. Bad
// requests must not leave a half-promoted environment behind.
struct Changes {
    struct Write { const char* key; std::string value; bool replace; };
    std::vector<Write> writes;
    std::string error;
    void reject(const std::string& msg) { if (error.empty()) error = msg; }
    void set(const char* key, const std::string& value = "1") {
        const char* v = std::getenv(key);
        if (!v) writes.push_back({key, value, false});
        else if (!*v) reject(std::string(key) + " is empty");
    }
    void replace(const char* key, const char* value) { writes.push_back({key, value, true}); }
    bool flag(const char* key, bool fallback = false) {
        const char* v = std::getenv(key);
        if (!v) return fallback;
        if (!on(v) && !off(v)) reject(std::string(key) + " needs a boolean");
        return on(v);
    }
    bool choose(const char* key, bool inject, bool fallback) {
        if (inject) set(key, fallback ? "1" : "0");
        return flag(key, inject && fallback);
    }
};

// Lowering ORs V4 -> V3 -> Ultra -> Straight. An absent parent can be
// implied by an explicit child, but a disabled one must never be resurrected.
inline void draft_defaults(Changes& env, bool inject, bool fast_eligible, bool shortlist_off) {
    auto child = [&](const char* key, bool allowed, bool promote) {
        const bool enabled = env.flag(key, inject && allowed && promote);
        if (enabled && !allowed) env.reject(std::string(key) + " conflicts with a disabled draft parent");
        if (inject && allowed && promote) env.set(key);
        return enabled;
    };
    const bool fast = child("VJ_DS41_DSPARK_FAST_DRAFT", !shortlist_off, fast_eligible);
    const bool straight = child("VJ_DS41_DSPARK_STRAIGHT", true, fast);
    const bool straight_ok = straight || !std::getenv("VJ_DS41_DSPARK_STRAIGHT");
    const bool ultra = child("VJ_DS41_DSPARK_ULTRA_DRAFT", straight_ok, straight);
    const bool ultra_ok = straight_ok && (ultra || !std::getenv("VJ_DS41_DSPARK_ULTRA_DRAFT"));
    child("VJ_DS41_DSPARK_ULTRA_V2", ultra_ok, ultra);
    const bool v3 = child("VJ_DS41_DSPARK_ULTRA_V3", ultra_ok, ultra);
    child("VJ_DS41_DSPARK_V4", ultra_ok && (v3 || !std::getenv("VJ_DS41_DSPARK_ULTRA_V3")), false);
}

// Only independent promotions live in these lists. Parent-dependent choices
// (head, width, draft, prefill) are resolved separately, never by write order.
inline void promote(Changes& env, bool verify, bool lean, bool dspark) {
    for (const char* key : {
        "VJ_DS41_ENGRAM_T0", "VJ_DS41_ENGRAM_ASYNC_STAGE", "VJ_DS41_WOA_FP8", "VJ_DS41_WOA_TP3",
        "VJ_DS41_K7_MOE", "VJ_DS41_ROUTER_DPP", "VJ_DS41_TRUNK_GEMV", "VJ_DS41_TRUNK_ULTRA",
        "VJ_DS41_HC_FUSED", "VJ_DS41_ROUTER_GEMV", "VJ_DS41_RMS_QUANT", "VJ_DS41_CSA_SPLITKV",
        "VJ_DS41_CSA_OLORA_ULTRA", "VJ_DS41_RMS_PAIR_FAST", "VJ_DS41_HC_PRE_FAST",
        "VJ_DS41_K7_HC_POST", "VJ_DS41_RING_FUSE", "VJ_DS41_ROPE_FUSE", "VJ_DS41_FUSE_QKV",
        "VJ_DS41_FUSE_ROPE_RING", "VJ_AQL_PREBAKED", "VJ_DS41_K7_FUSE_Q",
        "VJ_DS41_FUSE_WO_Q", "VJ_DS41_FUSE_BOUNDARY", "VJ_DS41_FAST_MISC", "VJ_DS41_SHARD_ATTN_TP3",
        "VJ_DS41_TRUNK_ALL_W4", "VJ_DS41_SCRATCH_ALIAS", "VJ_DS41_HC_MEGA",
        "VJ_DS41_OLORA_W4_V2", "VJ_DS41_HC_PRE_V2", "VJ_DS41_CSA_FAST", "VJ_VRAM_KERNARG",
        "VJ_DS41_SHARD_ENGRAM_KV", "VJ_DS41_RAW_WOB_MEGA_FUSE", "VJ_DS41_RAW_IDX_FUSE",
        "VJ_DS41_SHARD_ATTN_24_16_24", "VJ_DS41_SKIP_IDX_SHORT", "VJ_AQL_RAW_BAR0_AGENT"}) env.set(key);
    // Measured regressors stay off. MACRO_FUSED and MACRO_FUSE have different consumers.
    for (const char* key : {
        "VJ_DS41_RAW_CSA_WOA_FUSE", "VJ_DS41_WOA_37V", "VJ_DS41_VERIFY_DENSE_TILE_FUSE",
        "VJ_DS41_VERIFY_MACRO_FUSED", "VJ_DS41_VERIFY_LAUNCH_COLLAPSE", "VJ_DS41_VERIFY_FLAT_FUSE",
        "VJ_DS41_VERIFY_COMBINE_RQ_FUSE", "VJ_DS41_VERIFY_DENSE_PAIR", "VJ_DS41_VERIFY_SHORT",
        "VJ_DS41_VERIFY_ENGRAM_FAST", "VJ_DS41_VERIFY_TREE", "VJ_DS41_DSPARK_V4",
        "VJ_DS41_DSPARK_DYN_SHORTLIST"}) env.set(key, "0");
    env.set("VJ_FAST_LOAD_THREADS", "4");
    if (verify) {
        for (const char* key : {"VJ_DS41_FAST_VERIFY", "VJ_DS41_VERIFY_MOE_V2", "VJ_DS41_VERIFY_HOST_FAST",
            "VJ_DS41_VERIFY_DENSE_V3", "VJ_DS41_VERIFY_DENSE_V4", "VJ_DS41_VERIFY_TEMPLATE_CACHE",
            "VJ_DS41_VERIFY_GU_WOA_V3", "VJ_DS41_VERIFY_GU_V5", "VJ_DS41_VERIFY_GU_V6", "VJ_DS41_VERIFY_GU_COMPACT", "VJ_DS41_VERIFY_SOL_V2",
            "VJ_DS41_VERIFY_AR_POST_SPLIT", "VJ_DS41_VERIFY_BATCH_ATTN", "VJ_DS41_VERIFY_BATCH_ATTN_LONG",
            "VJ_DS41_VERIFY_ROUTER_V3", "VJ_DS41_VERIFY_DOWN_V3",
            "VJ_DS41_VERIFY_HEAD_BATCH", "VJ_DS41_VERIFY_QKV_DUAL",
            "VJ_DS41_VERIFY_HC_FUSED", "VJ_DS41_VERIFY_IDX_BATCH", "VJ_DS41_VERIFY_MICRO_BATCH",
            "VJ_DS41_VERIFY_PMC_KILL", "VJ_DS41_VERIFY_MACRO_FUSE", "VJ_DS41_VERIFY_AR_V5",
            "VJ_AQL_VERIFY_BAR0_AGENT", "VJ_DS41_VERIFY_ZERO_HOST", "VJ_DS41_VERIFY_COMPACT_SEED",
            "VJ_DS41_VERIFY_COMBINE_V5", "VJ_DS41_VERIFY_ONE_SUBMIT",
            "VJ_DS41_VERIFY_ENGRAM_WARM", "VJ_DS41_VERIFY_AR_OPT",
            "VJ_DS41_VERIFY_AR_V6", "VJ_DS41_VERIFY_MOE_PREP_FUSE", "VJ_DS41_VERIFY_MEGA_FUSE",
            "VJ_DS41_VERIFY_HOST_ZERO", "VJ_DS41_VERIFY_LEAN_M2", "VJ_DS41_VERIFY_M2_ULTRA",
            "VJ_DS41_VERIFY_M1_K0", "VJ_DS41_SPEC_SPLICE"}) env.set(key);
        // Preserve the legacy pair default without opting into the macro pipeline.
        env.set("VJ_DS41_VERIFY_ROUTER_V2", "legacy");
        env.set("VJ_DS41_VERIFY_REG_TILE", "0");
        env.set("VJ_DS41_VERIFY_DENSE_V6", "0");
        env.set("VJ_DS41_VERIFY_WOA_V4", "0");
    }
    // Opt-in for long-lived draft+verify servers. The scale copy spends part of
    // the row LRU at open; the embedding mapping stays reclaimable. Allow A/B
    // of each component, including explicit opt-outs of the older prefetches.
    if (verify && dspark && env.flag("VJ_DS41_LOW_LATENCY_IO")) {
        env.set("VJ_DS41_ENGRAM_OVERLAP_DRAFT");
        env.set("VJ_DS41_ENGRAM_PRELOAD_SCALES");
        env.set("VJ_DS41_ENGRAM_SECTOR_WEIGHTS");
        env.set("VJ_DS41_DSPARK_WARM_EMBED");
    }
    if (dspark) {
        env.set("VJ_DS41_DSPARK_DYN_DEPTH");
        env.set("VJ_DS41_DSPARK_K_MIN", lean ? "1" : "2");
        env.set("VJ_DS41_DEPTH_GOV");
        // FIXED_COST and PROBE are derived by depth_gov_from_env; do not pin them here.
        env.set("VJ_DS41_DEPTH_GOV_RAW_STEP", "0");
        env.set("VJ_DS41_DSPARK_SMART_EXIT");
        env.set("VJ_DS41_DSPARK_MARKOV_CONF");
    }
}
} // namespace ds41_policy

// Opt-in multi-slot continuous batching gate for DS4.1 (default OFF).
inline bool ds41_multi_slot_enabled() {
    const char* v = std::getenv("VJ_DS41_MULTI_SLOT");
    return v && ds41_policy::on(v);
}

inline bool ds41_multi_slot_spec_enabled() {
    const char* v = std::getenv("VJ_DS41_MULTI_SLOT_SPEC");
    return ds41_multi_slot_enabled() && v && std::string_view(v) == "1";
}

// Opt-in slot-aware batched attention/rope/indexer for committed multi-slot
// decode (VJ_DS41_MULTISLOT_BATCH_OPT=1, default OFF). Replaces M token-inner
// launches per layer with one slot-aware batched launch; disabled keeps the
// exact W33/RC1 packet stream.
inline bool ds41_multislot_batch_opt_enabled() {
    const char* v = std::getenv("VJ_DS41_MULTISLOT_BATCH_OPT");
    return ds41_multi_slot_enabled() && v && (std::string_view(v) == "1" || std::string_view(v) == "on" ||
           std::string_view(v) == "true" || std::string_view(v) == "yes");
}

// Check the override even for an explicit --slots 1: the VM reads it independently.
// Preserves the exact --slots 1 refusal unless VJ_DS41_MULTI_SLOT=1 is explicitly exported.
inline const char* ds41_slot_error(uint32_t slots) {
    const char* value = std::getenv("VEGAJET_BATCH_SLOTS");
    uint32_t env_slots = 1;
    const bool env_set = value && *value;
    if (env_set && (!ds41_policy::number(value, env_slots) || env_slots == 0))
        return "VEGAJET_BATCH_SLOTS must be a positive integer.";
    const uint32_t effective = std::max(slots, env_slots);
    if (!ds41_multi_slot_enabled()) {
        if (effective > 1)
            return "DS4.1 supports only --slots 1 (VEGAJET_BATCH_SLOTS=1); independent KV/verify state is unavailable. "
                   "Use --max-queue to serialize concurrent requests (or opt in with VJ_DS41_MULTI_SLOT=1).";
        return nullptr;
    }
    if (effective > 8)
        return "DS4.1 VJ_DS41_MULTI_SLOT=1 supports --slots 1..8 (VEGAJET_BATCH_SLOTS=1..8).";
    return nullptr;
}

// Non-CLI consumers also use these accessors when injection is disabled.
inline bool ds41_m12_requested() {
    const char* v = std::getenv("VJ_DS41_VERIFY_M12");
    const char* tree = std::getenv("VJ_DS41_DSPARK_M12_TREE");
    return (v && ds41_policy::on(v)) || (tree && std::string_view(tree) == "1");
}
inline const char* ds41_verify_setting() {
    const char* v = std::getenv("VEGAJET_DS41_VERIFY");
    if (v) return ds41_policy::off(v) ? "0" : v;
    return ds41_m12_requested() ? "12" : nullptr;
}

// One startup transaction, before planning or starting worker threads. This
// describes the effective *policy*, not allocation success or a per-rank M guarantee.
inline Ds41PackPolicy resolve_ds41_pack_options(const std::string& dir, const Ds41PackOptions& opt,
                                                bool promoted_only = false) {
    Ds41PackPolicy out;
    if (!promoted_only) {
        if (const char* error = ds41_slot_error(opt.slots)) {
            out.error = error;
            return out;
        }
        uint32_t env_slots = 1;
        if (const char* sv = std::getenv("VEGAJET_BATCH_SLOTS"); sv && *sv) {
            ds41_policy::number(sv, env_slots);
        }
        out.slots = std::max<uint32_t>(1u, std::max(opt.slots, env_slots));
    }
    ds41_policy::Changes env;
    const bool escape = env.flag("VJ_DS41_NO_DEFAULTS");
    const bool spec_off = opt.explicit_spec == "off";
    if (!opt.explicit_spec.empty() && !spec_off) env.reject("DS4.1 packs support only --spec off");
    const bool inject = !escape && !opt.raw_engine && !spec_off;
    const bool pack_defaults = inject && !promoted_only;
    auto dimension = [&](uint32_t cli, const char* key, uint32_t fallback, uint32_t lo, uint32_t hi) {
        uint32_t n = cli;
        const char* value = promoted_only ? nullptr : std::getenv(key);
        if (!cli && !value) n = fallback;
        if ((!cli && value && !ds41_policy::number(value, n)) || n < lo || n > hi)
            env.reject(std::string(key) + " out of range");
        return n;
    };
    out.tp = dimension(opt.tp, "VEGAJET_TP", opt.selected ? opt.selected : 1, 1, 8);
    // Do not assume a certified 1M profile from the pack architecture alone.
    out.ctx = dimension(opt.ctx, "VEGAJET_CTX", 8192, 64, 1u << 20);
    if (opt.selected && opt.selected != out.tp) env.reject("--tp does not match the selected GPU count");

    const char* dump = std::getenv("VEGAJET_LOGITS_DUMP");
    const bool scalar = opt.host_logits;
    const bool full = scalar || opt.dump_logits || (dump && *dump) || env.flag("VJ_DS41_SPEC_SAMPLED");
    const bool dspark = env.flag("VJ_DS41_DSPARK");
    env.flag("VJ_DS41_DSPARK_M12_TREE");
    const char* width = ds41_verify_setting();
    if (!std::getenv("VEGAJET_DS41_VERIFY")) env.flag("VJ_DS41_VERIFY_M12");
    uint32_t rows = pack_defaults && !scalar ? 12 : 0;
    if (width && (!ds41_policy::number(width, rows) || rows == 1 || rows > 12))
        env.reject("VEGAJET_DS41_VERIFY needs 0 or 2..12");
    const bool multi = out.slots > 1u;
    const bool cascade = env.flag("VEGAJET_SPEC_CASCADE", pack_defaults && !scalar && !multi);
    if (multi && (std::getenv("VEGAJET_BATCH_VERIFY_OFF") || std::getenv("VEGAJET_BATCH_PREFILL_OFF")))
        env.reject("DS4.1 multi-slot requires batch verify and prefill enabled");
    if (multi && env.flag("VJ_DS41_VERIFY_BAR0_INT8"))
        env.reject("DS4.1 slots require a slot-aware collective layout; INT8 verify wire is linear-only");
    if (multi && (cascade || dspark || env.flag("VJ_DS41_DUAL_PLAN_RAW") ||
                  env.flag("VJ_DS41_ROUND_POLICY_V2") || env.flag("VJ_DS41_PROMPT_SEED_BATCH") ||
                  env.flag("VJ_DS41_TTFT_VERIFY_M1") || env.flag("VJ_DS41_SMART_EXIT_V2")))
        env.reject("DS4.1 multi-slot requires committed greedy generation without speculation or dual raw");
    const bool lean = env.flag("VJ_DS41_VERIFY_LEAN_M2", inject && rows >= 2);
    const bool gov = env.flag("VJ_DS41_DEPTH_GOV", inject && dspark);
    if (scalar && (rows || cascade || dspark))
        env.reject("host logits conflict with explicit verify, cascade or DSpark");
    if (out.slots > 1u && full)
        env.reject("DS4.1 VJ_DS41_MULTI_SLOT=1 conflicts with full/host logits mode");
    if (multi && rows < out.slots)
        env.reject("VEGAJET_DS41_VERIFY width must be >= --slots when VJ_DS41_MULTI_SLOT=1");
    if (pack_defaults) {
        out.verify_defaulted = !width;
        out.cascade_defaulted = !std::getenv("VEGAJET_SPEC_CASCADE");
        env.set("VEGAJET_DS41_VERIFY", std::to_string(rows));
        // Some downstream readers require literal 0/1, not boolean spellings.
        const char* value = cascade ? "1" : "0";
        if (out.cascade_defaulted) env.set("VEGAJET_SPEC_CASCADE", value);
        else if (std::string_view(std::getenv("VEGAJET_SPEC_CASCADE")) != value)
            env.replace("VEGAJET_SPEC_CASCADE", value);
    }

    // ZERO_VM_BLOCKS also selects the pair head, even if FAST_HEAD itself is off.
    const bool fast = env.choose("VJ_DS41_FAST_HEAD", inject, !full);
    const bool zero = env.choose("VJ_DS41_ZERO_VM_BLOCKS", inject, fast);
    const bool screen = env.flag("VJ_DS41_HEAD_Q2_SCREEN");
    if (full && (fast || zero || screen)) env.reject("full logits conflict with explicit fast/zero-VM/screen head");
    if (!fast && zero && std::getenv("VJ_DS41_FAST_HEAD"))
        env.reject("VJ_DS41_ZERO_VM_BLOCKS requires VJ_DS41_FAST_HEAD");
    if (inject && full) env.set("VJ_DS41_HEAD_Q2_SCREEN", "0");
    const bool sol = env.choose("VJ_DS41_RAW_SOL_V2", inject, !scalar);
    const bool overlap = env.choose("VJ_DS41_RAW_WOB_AR_OVERLAP", inject, sol);
    const bool replay = env.choose("VJ_DS41_RAW_FAST_REPLAY", inject, !scalar);
    if (!sol && overlap && std::getenv("VJ_DS41_RAW_SOL_V2"))
        env.reject("VJ_DS41_RAW_WOB_AR_OVERLAP requires VJ_DS41_RAW_SOL_V2");
    if (scalar && (sol || overlap || replay)) env.reject("host logits conflict with explicit raw replay");

    // Explicit CLI > canonical env > read-only alias > eligible default.
    const bool alias = !std::getenv("VJ_DS41_FAST_PREFILL") && std::getenv("VEGAJET_DS41_FAST_PREFILL");
    const bool prefill = !opt.no_fast_prefill && env.flag(alias ? "VEGAJET_DS41_FAST_PREFILL" : "VJ_DS41_FAST_PREFILL");
    if (multi && prefill) env.reject("DS4.1 multi-slot does not support fast prefill");
    if (opt.no_fast_prefill) env.replace("VJ_DS41_FAST_PREFILL", "0");
    else if (inject && !alias) env.set("VJ_DS41_FAST_PREFILL", "0");
    // Signed T3 normally uses the committed verify body. In the opt-in fast
    // walker DSpark still needs the actual taps and stores for its final window.
    // Leave scalar/logit references alone; prompt_seed_plan checks every rank.
    const auto literal_one = [](const char* key) {
        const char* v = std::getenv(key);
        return v && std::string_view(v) == "1";  // match FITQ loader and kernel binding
    };
    const bool fitq_wide = prefill && literal_one("VJ_DS41_FITQ_FAST_PREFILL") && literal_one("VJ_DS41_FITQ_T3");
    if (fitq_wide && inject) env.set("VJ_DS41_BATCH_TRUNK");
    if (fitq_wide && inject && dspark && rows >= 2 && literal_one("VJ_DS41_FITQ_VERIFY_BATCH") &&
        !literal_one("VJ_DS41_DUAL_PLAN_RAW")) env.set("VJ_DS41_PREFILL_CED_CONE");
    if (!multi && inject && rows >= 2 && !full && (!prefill || (fitq_wide && dspark)) && !opt.no_fast_prefill &&
        !std::getenv("VEGAJET_BATCH_PREFILL_OFF") && literal_one("VJ_DS41_FITQ_T3") &&
        literal_one("VJ_DS41_FITQ_VERIFY_BATCH"))
        env.set("VJ_DS41_PROMPT_SEED_BATCH");
    const char* pmin = opt.dspark_p_min.empty() ? std::getenv("VEGAJET_DSPARK_P_MIN") : opt.dspark_p_min.c_str();
    if (pmin && !ds41_policy::probability(pmin) && !(opt.dspark_p_min.empty() && ds41_policy::off(pmin)))
        env.reject("VEGAJET_DSPARK_P_MIN needs 0..1");
    if (!opt.dspark_p_min.empty()) env.replace("VEGAJET_DSPARK_P_MIN", pmin);
    else if (inject && dspark && !pmin) {
        pmin = "0.20";
        env.set("VEGAJET_DSPARK_P_MIN", pmin);
    }

    const auto shortlist = dspark::resolve_path(dir, pack_defaults && dspark);
    out.shortlist = shortlist.path;
    if (pack_defaults && !out.shortlist.empty()) env.set(dspark::kEnvVar, out.shortlist.c_str());
    if (shortlist.env_key && !*std::getenv(shortlist.env_key)) env.reject(std::string(shortlist.env_key) + " is empty");
    if (dspark) ds41_policy::draft_defaults(env, inject, promoted_only || (out.tp == 3 && !out.shortlist.empty()),
                                             shortlist.env_key && out.shortlist.empty());
    const char* kernarg = std::getenv("VJ_VRAM_KERNARG");
    if (kernarg) {
        const std::string_view mode(kernarg);
        if (!ds41_policy::off(mode) && mode != "1" && mode != "2" && mode != "uc" && mode != "nc")
            env.reject("VJ_VRAM_KERNARG needs 0, 1/uc or 2/nc");
    }
    out.vram_kernarg_defaulted = inject && !kernarg;
    if (inject) ds41_policy::promote(env, rows >= 2, lean, dspark);
    if (!env.error.empty()) { out.error = env.error; return out; }

    const char* reason = escape ? "no-defaults" : opt.raw_engine ? "raw" : spec_off ? "spec-off" :
                         scalar ? "host-logits" : full ? "full-logits" : "auto";
    const auto requested = [](uint32_t n) { return n ? std::to_string(n) : "auto"; };
    const uint32_t ctx_per_slot = out.slots > 1u ? (out.ctx / out.slots) : out.ctx;
    out.summary = std::string("DS4.1 policy requested: mode=") + reason + " tp=" + requested(opt.tp) +
        " ctx=" + requested(opt.ctx) + " slots=" + std::to_string(opt.slots) + " verify=" + (width ? width : "auto") +
        " effective: tp=" + std::to_string(out.tp) + " ctx=" + std::to_string(out.ctx) +
        " slots=" + std::to_string(out.slots) +
        (out.slots > 1u ? (" ctx_per_slot=" + std::to_string(ctx_per_slot)) : std::string()) + " verify=" +
        (width || pack_defaults ? std::to_string(rows) : "native") + " cascade=" +
        (multi || pack_defaults || std::getenv("VEGAJET_SPEC_CASCADE") ? (cascade ? "1" : "0") : "native") +
        " vram_kernarg=" + (kernarg ? kernarg : inject ? "1" : "native") + " head=" +
        (screen ? "screen" : (fast || zero) ? "fast" : "logits") + " prefill=" + (multi ? "committed-slot" : prefill ? "fast" : "native") +
        " draft=" + (dspark ? "dspark" : "off") +
        " shortlist=" + (out.shortlist.empty() ? "off" : shortlist.auto_discovered ? "pack" : "env") +
        " governor=" + (dspark && gov ? "1" : "0") + (pmin ? std::string(" p_min=") + pmin : "");
    for (const auto& [key, value, replace] : env.writes) {
        if (::setenv(key, value.c_str(), replace) != 0) { out.error = std::string("cannot set ") + key; return out; }
    }
    out.applied = inject;
    return out;
}

// Existing CPU plan/oracle callers promote children without requesting a width.
inline void apply_ds41_promoted_defaults() { resolve_ds41_pack_options({}, {}, true); }
using Ds41ServeDefaults = Ds41PackPolicy;
inline Ds41PackPolicy apply_ds41_serve_defaults(const std::string& dir, bool raw, bool spec_off) {
    Ds41PackOptions opt;
    opt.raw_engine = raw;
    if (spec_off) opt.explicit_spec = "off";
    return resolve_ds41_pack_options(dir, opt);
}
inline Ds41PackPolicy apply_ds41_cli_defaults(const std::string& dir) { return resolve_ds41_pack_options(dir, {}); }

} // namespace vegajet

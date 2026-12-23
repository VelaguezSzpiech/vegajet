// SPDX-License-Identifier: AGPL-3.0-only
// CPU regression for DeepSeek V4.1 promoted toggles and zero-flag `vegajet serve` defaults.
// Covers: VJ_DS41_NO_DEFAULTS, explicit-env precedence, --raw/--spec-off opt-out, verify/cascade/VRAM defaults,
// promoted sub-toggles armed from VEGAJET_DS41_VERIFY, and shortlist auto-detection / opt-out.
#include "core/ds41_defaults.hpp"
#include "core/ds41_dispatch_hot.hpp"
#include "core/dspark_shortlist.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

int failures = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #c); ++failures; } } while (0)

// This dedicated process neither spawns children nor needs the caller's environment.
// Clear even future promotions, aliases and externally supplied experiment knobs.
void clear_env() { CHECK(::clearenv() == 0); }

std::vector<std::string> snapshot() {
    std::vector<std::string> values;
    for (char** v = ::environ; v && *v; ++v) values.emplace_back(*v);
    return values;
}

bool env_is(const char* k, const char* v) {
    const char* cur = std::getenv(k);
    return cur && std::strcmp(cur, v) == 0;
}

std::string make_shortlist_dir() {
    char tmpl[] = "vj_ds41_shortlist_XXXXXX";
    char* d = ::mkdtemp(tmpl);
    if (!d) return std::string();
    std::ofstream f(std::string(d) + "/ds41_fr_spec_32k.bin", std::ios::binary);
    f << "shortlist";
    return d;
}

}  // namespace

int main() {
    {
        using vegajet::vmengine::ds41hot::ds41_dspark_mri_on;
        clear_env();
        CHECK(!ds41_dspark_mri_on());
        ::setenv("VJ_DSPARK_MRI", "1", 1);
        CHECK(ds41_dspark_mri_on());
        ::setenv("VJ_DS41_DSPARK_MRI", "0", 1);
        CHECK(!ds41_dspark_mri_on());
        ::setenv("VJ_DSPARK_MRI", "0", 1);
        ::setenv("VJ_DS41_DSPARK_MRI", "1", 1);
        CHECK(ds41_dspark_mri_on());
        clear_env();
    }
    // Do not silently clamp a pack to one slot or inject defaults on a refused request.
    clear_env();
    {
        vegajet::Ds41PackOptions opt;
        opt.slots = 2;
        CHECK(vegajet::resolve_ds41_pack_options({}, opt).error.find("--slots 1") != std::string::npos);
        CHECK(!std::getenv("VEGAJET_DS41_VERIFY"));
        opt.slots = 1;
        opt.raw_engine = true;
        ::setenv("VEGAJET_BATCH_SLOTS", "2", 1);
        CHECK(vegajet::resolve_ds41_pack_options({}, opt).error.find("VEGAJET_BATCH_SLOTS") != std::string::npos);
        ::setenv("VEGAJET_BATCH_SLOTS", "1", 1);
        CHECK(vegajet::resolve_ds41_pack_options({}, opt).error.empty());
    }
    // ---- promoted defaults only: NO_DEFAULTS + explicit env wins + verify>=2 sub-toggles
    clear_env();
    ::setenv("VJ_DS41_NO_DEFAULTS", "1", 1);
    ::unsetenv("VJ_DS41_OLORA_W4_V2");
    vegajet::apply_ds41_promoted_defaults();
    CHECK(std::getenv("VJ_DS41_OLORA_W4_V2") == nullptr);
    clear_env();
    ::setenv("VJ_DS41_HC_PRE_V2", "0", 1);
    ::setenv("VEGAJET_DS41_VERIFY", "2", 1);
    ::unsetenv("VJ_DS41_VERIFY_HOST_ZERO");
    vegajet::apply_ds41_promoted_defaults();
    CHECK(env_is("VJ_DS41_OLORA_W4_V2", "1"));
    CHECK(env_is("VJ_DS41_HC_PRE_V2", "0"));
    CHECK(env_is("VJ_DS41_VERIFY_MOE_V2", "1"));
    CHECK(env_is("VJ_DS41_VERIFY_HOST_ZERO", "1"));
    CHECK(env_is("VJ_DS41_RMS_PAIR_FAST", "1"));
    CHECK(env_is("VJ_VRAM_KERNARG", "1"));
    CHECK(env_is("VJ_DS41_FAST_PREFILL", "0"));
    // Proven verify speedups promoted when verify is armed; explicit env still wins.
    CHECK(env_is("VJ_AQL_VERIFY_BAR0_AGENT", "1"));
    CHECK(env_is("VJ_DS41_VERIFY_ZERO_HOST", "1"));
    CHECK(env_is("VJ_DS41_VERIFY_COMPACT_SEED", "1"));
    CHECK(env_is("VJ_DS41_VERIFY_COMBINE_V5", "1"));
    CHECK(env_is("VJ_DS41_VERIFY_ONE_SUBMIT", "1"));
    CHECK(env_is("VJ_DS41_VERIFY_DENSE_V6", "0"));
    CHECK(env_is("VJ_DS41_VERIFY_WOA_V4", "0"));
    // W83/W84 live-verified verify winners promoted under verify>=2; regressors stay explicitly OFF.
    CHECK(env_is("VJ_DS41_VERIFY_ENGRAM_WARM", "1"));
    CHECK(env_is("VJ_DS41_VERIFY_AR_OPT", "1"));
    CHECK(env_is("VJ_DS41_VERIFY_DENSE_TILE_FUSE", "0"));
    CHECK(env_is("VJ_DS41_VERIFY_MACRO_FUSED", "0"));
    CHECK(env_is("VJ_DS41_VERIFY_LAUNCH_COLLAPSE", "0"));
    // Dense selection is a per-pass snapshot, not a process-static default.
    {
        using vegajet::vmengine::ds41hot::ds41_dense_switches;
        const auto m2 = ds41_dense_switches(2);
        CHECK(m2.sol && m2.ultra && m2.lean_m2 && m2.qkv_dual);
        CHECK(!m2.tile_fuse && !m2.pair_stream && !m2.dense_v6);
        ::setenv("VJ_DS41_VERIFY_M2_ULTRA", "0", 1);
        ::setenv("VJ_DS41_VERIFY_DENSE_PAIR", "1", 1);
        ::setenv("VJ_DS41_VERIFY_DENSE_TILE_FUSE", "1", 1);
        ::setenv("VJ_DS41_VERIFY_DENSE_V6", "1", 1);
        const auto next = ds41_dense_switches(2);
        CHECK(!next.ultra && next.lean_m2 && next.pair_stream && next.tile_fuse && !next.dense_v6);
        CHECK(ds41_dense_switches(6).dense_v6);
        clear_env();
        CHECK(!ds41_dense_switches(6).sol && !ds41_dense_switches(6).qkv_dual);
        const auto wide = ds41_dense_switches(12);
        CHECK(wide.sol && wide.qkv_dual && !wide.tile_fuse && !wide.dense_v6 && !wide.ultra);
    }
    // Grouped signed FITQ may seed prompts with or without DSpark. Q3,
    // scalar runs, explicit opt-outs and logit references keep their old path.
    for (std::string_view m : {"giga", "no-draft", "q3", "scalar", "no-groups", "off", "dump", "no-defaults",
                               "batch-off", "cli-off", "unbound"}) {
        clear_env();
        ::setenv("VEGAJET_DS41_VERIFY", m == "scalar" ? "0" : "12", 1);
        ::setenv("VJ_DS41_DSPARK", m == "no-draft" || m == "scalar" ? "0" : "1", 1);
        ::setenv("VJ_DS41_FITQ_T3", m == "q3" ? "0" : "1", 1);
        if (m != "no-groups") ::setenv("VJ_DS41_FITQ_VERIFY_BATCH", m == "unbound" ? "on" : "1", 1);
        if (m == "batch-off") ::setenv("VEGAJET_BATCH_PREFILL_OFF", "0", 1); // presence disables
        if (m == "off") ::setenv("VJ_DS41_PROMPT_SEED_BATCH", "0", 1);
        if (m == "no-defaults") ::setenv("VJ_DS41_NO_DEFAULTS", "1", 1);
        vegajet::Ds41PackOptions opt;
        opt.tp = 3;
        opt.dump_logits = m == "dump";
        opt.no_fast_prefill = m == "cli-off";
        CHECK(vegajet::resolve_ds41_pack_options({}, opt).error.empty());
        CHECK(env_is("VJ_DS41_PROMPT_SEED_BATCH", "1") == (m == "giga" || m == "no-draft"));
        if (m == "off") CHECK(env_is("VJ_DS41_PROMPT_SEED_BATCH", "0"));
        CHECK(!env_is("VJ_DS41_FAST_PREFILL", "1"));
    }
    // Raw M=1 defaults are untouched when verify is not armed (and explicit verify overrides win).
    clear_env();
    vegajet::apply_ds41_promoted_defaults();
    CHECK(env_is("VJ_DS41_RAW_FAST_REPLAY", "1"));
    CHECK(env_is("VJ_DS41_RAW_WOB_AR_OVERLAP", "1"));
    CHECK(env_is("VJ_AQL_RAW_BAR0_AGENT", "1"));
    CHECK(env_is("VJ_DS41_RAW_CSA_WOA_FUSE", "0"));
    CHECK(env_is("VJ_DS41_FAST_PREFILL", "0"));
    CHECK(env_is("VJ_DS41_VERIFY_DENSE_TILE_FUSE", "0"));
    CHECK(env_is("VJ_DS41_VERIFY_MACRO_FUSED", "0"));
    CHECK(env_is("VJ_DS41_VERIFY_LAUNCH_COLLAPSE", "0"));
    CHECK(std::getenv("VJ_AQL_VERIFY_BAR0_AGENT") == nullptr);
    CHECK(std::getenv("VJ_DS41_VERIFY_ZERO_HOST") == nullptr);
    CHECK(std::getenv("VJ_DS41_VERIFY_DENSE_V6") == nullptr);
    CHECK(std::getenv("VJ_DS41_VERIFY_WOA_V4") == nullptr);
    CHECK(std::getenv("VJ_DS41_VERIFY_ENGRAM_WARM") == nullptr);
    CHECK(std::getenv("VJ_DS41_VERIFY_AR_OPT") == nullptr);
    CHECK(std::getenv("VJ_DS41_DSPARK_MARKOV_CONF") == nullptr);
    clear_env();
    ::setenv("VEGAJET_DS41_FAST_PREFILL", "1", 1);
    vegajet::apply_ds41_promoted_defaults();
    CHECK(env_is("VEGAJET_DS41_FAST_PREFILL", "1"));
    CHECK(std::getenv("VJ_DS41_FAST_PREFILL") == nullptr);
    clear_env();
    ::setenv("VEGAJET_DS41_VERIFY", "2", 1);
    ::setenv("VJ_DS41_VERIFY_DENSE_V6", "1", 1);
    ::setenv("VJ_DS41_VERIFY_WOA_V4", "1", 1);
    ::setenv("VJ_DS41_VERIFY_ONE_SUBMIT", "0", 1);
    vegajet::apply_ds41_promoted_defaults();
    CHECK(env_is("VJ_DS41_VERIFY_DENSE_V6", "1"));
    CHECK(env_is("VJ_DS41_VERIFY_WOA_V4", "1"));
    CHECK(env_is("VJ_DS41_VERIFY_ONE_SUBMIT", "0"));
    CHECK(env_is("VJ_DS41_VERIFY_COMBINE_V5", "1"));
    CHECK(env_is("VJ_DS41_VERIFY_ENGRAM_WARM", "1"));
    CHECK(env_is("VJ_DS41_VERIFY_AR_OPT", "1"));
    // Explicit 0 kill switches for the promoted winners always win (and regressors stay 0).
    clear_env();
    ::setenv("VEGAJET_DS41_VERIFY", "2", 1);
    ::setenv("VJ_DS41_VERIFY_ENGRAM_WARM", "0", 1);
    ::setenv("VJ_DS41_VERIFY_AR_OPT", "0", 1);
    ::setenv("VJ_DS41_VERIFY_DENSE_TILE_FUSE", "0", 1);
    ::setenv("VJ_DS41_VERIFY_MACRO_FUSED", "0", 1);
    ::setenv("VJ_DS41_VERIFY_LAUNCH_COLLAPSE", "0", 1);
    vegajet::apply_ds41_promoted_defaults();
    CHECK(env_is("VJ_DS41_VERIFY_ENGRAM_WARM", "0"));
    CHECK(env_is("VJ_DS41_VERIFY_AR_OPT", "0"));
    CHECK(env_is("VJ_DS41_VERIFY_DENSE_TILE_FUSE", "0"));
    CHECK(env_is("VJ_DS41_VERIFY_MACRO_FUSED", "0"));
    CHECK(env_is("VJ_DS41_VERIFY_LAUNCH_COLLAPSE", "0"));

    // Server I/O profile is opt-in and subordinate to explicit leaf controls.
    for (int mode : {0, 1, 2, 3}) {
        clear_env();
        ::setenv("VEGAJET_DS41_VERIFY", "12", 1);
        if (mode != 3) ::setenv("VJ_DS41_DSPARK", "1", 1);
        if (mode) ::setenv("VJ_DS41_LOW_LATENCY_IO", "1", 1);
        if (mode == 2) ::setenv("VJ_DS41_ENGRAM_PRELOAD_SCALES", "0", 1);
        vegajet::apply_ds41_promoted_defaults();
        for (auto k : {"VJ_DS41_ENGRAM_OVERLAP_DRAFT", "VJ_DS41_ENGRAM_SECTOR_WEIGHTS",
                       "VJ_DS41_DSPARK_WARM_EMBED", "VJ_DS41_ENGRAM_PRELOAD_SCALES"}) {
            if (!mode || mode == 3) CHECK(!std::getenv(k));
            else CHECK(env_is(k, mode == 2 && !std::strcmp(k, "VJ_DS41_ENGRAM_PRELOAD_SCALES") ? "0" : "1"));
        }
    }
    // ---- DSpark confidence-gated dynamic draft depth defaults (promoted only when VJ_DS41_DSPARK=1) ----
    clear_env();
    vegajet::apply_ds41_promoted_defaults();
    CHECK(std::getenv("VJ_DS41_DSPARK_DYN_DEPTH") == nullptr);
    CHECK(std::getenv("VJ_DS41_DSPARK_K_MIN") == nullptr);
    CHECK(std::getenv("VEGAJET_DSPARK_P_MIN") == nullptr);
    CHECK(std::getenv("VJ_DS41_DEPTH_GOV") == nullptr);
    CHECK(std::getenv("VJ_DS41_DSPARK_MARKOV_CONF") == nullptr);
    clear_env();
    ::setenv("VJ_DS41_DSPARK", "1", 1);
    vegajet::apply_ds41_promoted_defaults();
    CHECK(env_is("VJ_DS41_DSPARK_DYN_DEPTH", "1"));
    CHECK(env_is("VJ_DS41_DSPARK_K_MIN", "2"));
    CHECK(env_is("VEGAJET_DSPARK_P_MIN", "0.20"));
    CHECK(env_is("VJ_DS41_DEPTH_GOV", "1"));
    CHECK(env_is("VJ_DS41_DEPTH_GOV_RAW_STEP", "0"));
    CHECK(std::getenv("VJ_DS41_DEPTH_GOV_FIXED_COST") == nullptr);
    CHECK(env_is("VJ_DS41_DSPARK_MARKOV_CONF", "1"));
    // Explicit values (including the kill switch and p_min=0) always win.
    clear_env();
    ::setenv("VJ_DS41_DSPARK", "1", 1);
    ::setenv("VJ_DS41_DSPARK_DYN_DEPTH", "0", 1);
    ::setenv("VJ_DS41_DSPARK_K_MIN", "3", 1);
    ::setenv("VEGAJET_DSPARK_P_MIN", "0", 1);
    ::setenv("VJ_DS41_DEPTH_GOV", "0", 1);
    ::setenv("VJ_DS41_DEPTH_GOV_RAW_STEP", "1", 1);
    ::setenv("VJ_DS41_DEPTH_GOV_FIXED_COST", "0", 1);
    ::setenv("VJ_DS41_DSPARK_MARKOV_CONF", "0", 1);
    vegajet::apply_ds41_promoted_defaults();
    CHECK(env_is("VJ_DS41_DSPARK_DYN_DEPTH", "0"));
    CHECK(env_is("VJ_DS41_DSPARK_K_MIN", "3"));
    CHECK(env_is("VEGAJET_DSPARK_P_MIN", "0"));
    CHECK(env_is("VJ_DS41_DEPTH_GOV", "0"));
    CHECK(env_is("VJ_DS41_DEPTH_GOV_RAW_STEP", "1"));
    CHECK(env_is("VJ_DS41_DEPTH_GOV_FIXED_COST", "0"));
    CHECK(env_is("VJ_DS41_DSPARK_MARKOV_CONF", "0"));
    // VJ_DS41_NO_DEFAULTS=1 keeps the entire block off.
    clear_env();
    ::setenv("VJ_DS41_DSPARK", "1", 1);
    ::setenv("VJ_DS41_NO_DEFAULTS", "1", 1);
    vegajet::apply_ds41_promoted_defaults();
    CHECK(std::getenv("VJ_DS41_DSPARK_DYN_DEPTH") == nullptr);
    CHECK(std::getenv("VJ_DS41_DSPARK_K_MIN") == nullptr);
    CHECK(std::getenv("VEGAJET_DSPARK_P_MIN") == nullptr);
    CHECK(std::getenv("VJ_DS41_DEPTH_GOV") == nullptr);
    CHECK(std::getenv("VJ_DS41_DSPARK_MARKOV_CONF") == nullptr);

    // ---- serve defaults: zero-flag activation of the promoted lossless DS4.1 stack
    clear_env();
    {
        const vegajet::Ds41ServeDefaults d = vegajet::apply_ds41_serve_defaults("", /*raw=*/false, /*spec_off=*/false);
        CHECK(d.applied);
        CHECK(d.verify_defaulted && d.cascade_defaulted && d.vram_kernarg_defaulted);
        CHECK(env_is("VEGAJET_DS41_VERIFY", "12"));
        CHECK(env_is("VEGAJET_SPEC_CASCADE", "1"));
        // Per-step M=12 suffix arena + zero-tax cascade are the zero-flag default.
        CHECK(vegajet::ds41_m12_requested() == false);  // explicit VJ_DS41_VERIFY_M12 shorthand is not needed
        CHECK(env_is("VJ_VRAM_KERNARG", "1"));
        CHECK(env_is("VJ_DS41_OLORA_W4_V2", "1"));
        CHECK(env_is("VJ_DS41_HC_PRE_V2", "1"));
        CHECK(env_is("VJ_DS41_TRUNK_ALL_W4", "1"));
        CHECK(env_is("VJ_DS41_WOA_37V", "0"));
        CHECK(env_is("VJ_DS41_VERIFY_DENSE_V4", "1"));
        CHECK(env_is("VJ_DS41_VERIFY_GU_V6", "1"));
        CHECK(env_is("VJ_DS41_VERIFY_ENGRAM_WARM", "1"));
        CHECK(env_is("VJ_DS41_VERIFY_AR_OPT", "1"));
        CHECK(env_is("VJ_DS41_VERIFY_DENSE_TILE_FUSE", "0"));
        CHECK(env_is("VJ_DS41_VERIFY_MACRO_FUSED", "0"));
        CHECK(env_is("VJ_DS41_VERIFY_LAUNCH_COLLAPSE", "0"));
        CHECK(std::getenv("VJ_DS41_DSPARK_MARKOV_CONF") == nullptr);
        CHECK(env_is("VJ_DS41_FAST_PREFILL", "0"));
        CHECK(d.shortlist.empty());
    }

    // Explicit environment values always win (including 0/off and a shortlist path).
    clear_env();
    ::setenv("VEGAJET_DS41_VERIFY", "2", 1);
    ::setenv("VEGAJET_SPEC_CASCADE", "0", 1);
    ::setenv("VJ_VRAM_KERNARG", "off", 1);
    ::setenv("VEGAJET_DSPARK_SHORTLIST", "/tmp/explicit-shortlist.bin", 1);
    ::setenv("VJ_DS41_HC_PRE_V2", "0", 1);
    {
        const vegajet::Ds41ServeDefaults d = vegajet::apply_ds41_serve_defaults("", false, false);
        CHECK(d.applied && !d.verify_defaulted && !d.cascade_defaulted && !d.vram_kernarg_defaulted);
        CHECK(env_is("VEGAJET_DS41_VERIFY", "2"));
        CHECK(env_is("VEGAJET_SPEC_CASCADE", "0"));
        CHECK(env_is("VJ_VRAM_KERNARG", "off"));
        CHECK(env_is("VJ_DS41_HC_PRE_V2", "0"));
        CHECK(env_is("VEGAJET_DSPARK_SHORTLIST", "/tmp/explicit-shortlist.bin"));
        CHECK(d.shortlist == "/tmp/explicit-shortlist.bin");
        CHECK(env_is("VJ_DS41_VERIFY_MOE_V2", "1"));  // verify=2 still arms the promoted verify sub-toggles
    }

    // --raw, explicit --spec off, and VJ_DS41_NO_DEFAULTS=1 each opt out completely.
    for (int mode = 0; mode < 3; ++mode) {
        clear_env();
        if (mode == 2) ::setenv("VJ_DS41_NO_DEFAULTS", "1", 1);
        const vegajet::Ds41ServeDefaults d =
            vegajet::apply_ds41_serve_defaults("", mode == 0, mode == 1);
        CHECK(!d.applied);
        CHECK(std::getenv("VEGAJET_DS41_VERIFY") == nullptr);
        CHECK(std::getenv("VEGAJET_SPEC_CASCADE") == nullptr);
        CHECK(std::getenv("VJ_VRAM_KERNARG") == nullptr);
        CHECK(std::getenv("VJ_DS41_OLORA_W4_V2") == nullptr);
        CHECK(std::getenv("VJ_DS41_TRUNK_ALL_W4") == nullptr);
    }

    // Compare the entire environment, both clean and with DSpark explicitly armed.
    for (bool draft : {false, true}) {
        clear_env();
        if (draft) ::setenv("VJ_DS41_DSPARK", "1", 1);
        const auto cli = vegajet::apply_ds41_cli_defaults("");
        const auto expected = snapshot();
        clear_env();
        if (draft) ::setenv("VJ_DS41_DSPARK", "1", 1);
        const auto srv = vegajet::apply_ds41_serve_defaults("", false, false);
        CHECK(cli.applied && srv.applied && cli.summary == srv.summary && snapshot() == expected);
        if (!draft) continue;
        CHECK(env_is("VEGAJET_DS41_VERIFY", "12"));
        CHECK(env_is("VJ_DS41_DEPTH_GOV", "1"));
        CHECK(env_is("VJ_DS41_DSPARK_K_MIN", "1"));
        CHECK(env_is("VJ_DS41_DSPARK_SMART_EXIT", "1"));
        CHECK(env_is("VJ_DS41_VERIFY_M1_K0", "1"));
        CHECK(env_is("VJ_DS41_DEPTH_GOV_RAW_STEP", "0"));
        CHECK(env_is("VJ_DS41_DSPARK_MARKOV_CONF", "1"));
        CHECK(env_is("VJ_DS41_VERIFY_ENGRAM_WARM", "1"));
        CHECK(env_is("VJ_DS41_VERIFY_AR_OPT", "1"));
        // NO_DEFAULTS opt-out keeps both entry points identical (no env set).
        clear_env();
        ::setenv("VJ_DS41_NO_DEFAULTS", "1", 1);
        CHECK(!vegajet::apply_ds41_cli_defaults("").applied);
        CHECK(std::getenv("VEGAJET_DS41_VERIFY") == nullptr);
        CHECK(std::getenv("VEGAJET_SPEC_CASCADE") == nullptr);
        CHECK(std::getenv("VJ_DS41_DEPTH_GOV") == nullptr);
    }

    using vegajet::Ds41PackOptions;
    using vegajet::resolve_ds41_pack_options;
    // A real zero-flag environment must not acquire Stage 3 experiments or DSpark.
    const char* experiments[] = {"VJ_DS41_IKEY_MXFP4", "VJ_DS41_COMPACT_VERIFY_ARENA", "VJ_DS41_TIGHT_ROUTER",
        "VJ_DS41_DEPTH_GOV_FIXED_COST", "VJ_DS41_PREFILL_CED_CONE", "VJ_DS41_SPEC_SAMPLED",
        "VJ_AQL_DIRTY_WORD_PATCH", "VJ_LOOP_GUARD"};
    for (const char* value : {"", "0", "1"}) {
        clear_env();
        if (*value) for (const auto key : experiments) ::setenv(key, value, 1);
        const auto d = resolve_ds41_pack_options("", {});
        CHECK(d.applied && d.error.empty() && !std::getenv("VJ_DS41_DSPARK"));
        for (const auto key : experiments) CHECK(*value ? env_is(key, value) : !std::getenv(key));
        CHECK(env_is("VEGAJET_DS41_VERIFY", "12") && env_is("VEGAJET_SPEC_CASCADE", "1"));
        CHECK(env_is("VJ_DS41_FAST_HEAD", *value == '1' ? "0" : "1"));
        CHECK(d.summary.find("requested:") != std::string::npos && d.summary.find("effective:") != std::string::npos);
        CHECK(d.summary.find('\n') == std::string::npos);
    }
    for (const char* width : {"0", "6"}) {
        clear_env();
        ::setenv("VEGAJET_DS41_VERIFY", width, 1);
        ::setenv("VJ_DS41_VERIFY_M12", "1", 1);
        ::setenv("VJ_DS41_DSPARK", "yes", 1);
        const auto d = resolve_ds41_pack_options("", {});
        CHECK(d.applied && !d.verify_defaulted && env_is("VEGAJET_DS41_VERIFY", width));
        CHECK(env_is("VJ_DS41_DSPARK_K_MIN", *width == '0' ? "2" : "1"));
        CHECK(bool(std::getenv("VJ_DS41_VERIFY_LEAN_M2")) == (*width != '0'));
    }
    clear_env();
    ::setenv("VJ_DS41_VERIFY_M12", "0", 1);
    ::setenv("VEGAJET_DS41_FAST_PREFILL", "1", 1);
    ::setenv("VJ_DS41_FAST_PREFILL", "0", 1);
    CHECK(resolve_ds41_pack_options("", {}).verify_defaulted);
    CHECK(env_is("VEGAJET_DS41_VERIFY", "12") && env_is("VJ_DS41_FAST_PREFILL", "0"));
    clear_env();
    ::setenv("VJ_DS41_NO_DEFAULTS", "1", 1);
    ::setenv("VJ_DS41_VERIFY_M12", "1", 1);
    ::setenv("VEGAJET_SPEC_CASCADE", "0", 1);
    ::setenv("VJ_DS41_DSPARK", "1", 1);
    const auto before = snapshot();
    const auto escaped = resolve_ds41_pack_options("", {});
    CHECK(snapshot() == before);
    CHECK(!escaped.applied && escaped.error.empty() && escaped.summary.find("no-defaults") != std::string::npos);
    CHECK(!std::getenv("VEGAJET_DS41_VERIFY") && vegajet::ds41_verify_setting() &&
          std::string(vegajet::ds41_verify_setting()) == "12");
    CHECK(env_is("VEGAJET_SPEC_CASCADE", "0") && !std::getenv("VJ_DS41_VERIFY_LEAN_M2"));
    CHECK(env_is("VJ_DS41_DSPARK", "1") && !std::getenv("VJ_DS41_DEPTH_GOV"));
    clear_env();
    ::setenv("VEGAJET_TP", "2", 1);
    ::setenv("VEGAJET_CTX", "4096", 1);
    ::setenv("VEGAJET_DSPARK_P_MIN", "0.9", 1);
    ::setenv("VJ_DS41_FAST_PREFILL", "1", 1);
    Ds41PackOptions cli;
    cli.tp = cli.selected = 3;
    cli.dspark_p_min = "0";
    cli.no_fast_prefill = true;
    const auto overrides = resolve_ds41_pack_options("", cli);
    CHECK(overrides.applied && overrides.tp == 3 && overrides.ctx == 4096);
    CHECK(env_is("VEGAJET_DSPARK_P_MIN", "0") && env_is("VJ_DS41_FAST_PREFILL", "0"));
    clear_env();
    ::setenv("VJ_DS41_DSPARK", "1", 1);
    ::setenv("VJ_DS41_DSPARK_STRAIGHT", "0", 1);
    CHECK(resolve_ds41_pack_options("", {}).applied);
    CHECK(!std::getenv("VJ_DS41_DSPARK_ULTRA_DRAFT") && !std::getenv("VJ_DS41_DSPARK_ULTRA_V3"));
    clear_env();
    ::setenv("VJ_DS41_DSPARK", "1", 1);
    ::setenv("VJ_DS41_DSPARK_ULTRA_DRAFT", "0", 1);
    ::setenv("VJ_DS41_DSPARK_ULTRA_V3", "1", 1);
    CHECK(!resolve_ds41_pack_options("", {}).error.empty());
    CHECK(!std::getenv("VEGAJET_DS41_VERIFY") && env_is("VJ_DS41_DSPARK_ULTRA_V3", "1"));
    for (const char* key : {"VEGAJET_DS41_VERIFY", "VEGAJET_SPEC_CASCADE", "VEGAJET_DSPARK_SHORTLIST",
                            "VJ_DS41_FAST_PREFILL", "VJ_DS41_DSPARK", "VJ_VRAM_KERNARG"}) {
        clear_env();
        ::setenv(key, "", 1);
        CHECK(resolve_ds41_pack_options("", {}).error.find(key) != std::string::npos);
        CHECK(env_is(key, "") && !std::getenv("VJ_DS41_RMS_PAIR_FAST"));
    }
    for (const char* bad : {"2abc", "-1", "13"}) {
        clear_env();
        ::setenv("VEGAJET_DS41_VERIFY", bad, 1);
        CHECK(!resolve_ds41_pack_options("", {}).error.empty());
    }
    clear_env();
    Ds41PackOptions capture;
    capture.dump_logits = true;
    CHECK(resolve_ds41_pack_options("", capture).applied);
    CHECK(env_is("VJ_DS41_FAST_HEAD", "0") && env_is("VJ_DS41_ZERO_VM_BLOCKS", "0"));
    clear_env();
    ::setenv("VJ_DS41_FAST_HEAD", "1", 1);
    CHECK(!resolve_ds41_pack_options("", capture).error.empty() && env_is("VJ_DS41_FAST_HEAD", "1"));

    // Only armed DSpark auto-discovers a shortlist; explicit paths/off take priority.
    clear_env();
    const std::string sdir = make_shortlist_dir();
    CHECK(!sdir.empty());
    if (!sdir.empty()) {
        {
            CHECK(resolve_ds41_pack_options(sdir, {}).shortlist.empty());
            CHECK(!std::getenv("VJ_DS41_DSPARK") && !std::getenv("VEGAJET_DSPARK_SHORTLIST"));
            clear_env();
            ::setenv("VJ_DS41_DSPARK", "1", 1);
            const auto d = resolve_ds41_pack_options(sdir, cli);
            CHECK(env_is("VJ_DS41_DSPARK_FAST_DRAFT", "1"));
            const std::string want = sdir + "/ds41_fr_spec_32k.bin";
            CHECK(d.applied && d.shortlist == want);
            CHECK(env_is("VEGAJET_DSPARK_SHORTLIST", want.c_str()));
            CHECK(env_is("VJ_DS41_DSPARK_ULTRA_V3", "1"));
            clear_env();
            ::setenv("VJ_DS41_DSPARK", "1", 1);
            ::setenv("VJ_DS41_DSPARK_ULTRA_DRAFT", "0", 1);
            CHECK(resolve_ds41_pack_options(sdir, cli).applied);
            CHECK(env_is("VJ_DS41_DSPARK_STRAIGHT", "1") && !std::getenv("VJ_DS41_DSPARK_ULTRA_V3"));
        }
        clear_env();
        ::setenv("VJ_DS41_SHORTLIST", "off", 1);
        {
            const vegajet::Ds41ServeDefaults d = vegajet::apply_ds41_serve_defaults(sdir, false, false);
            CHECK(d.applied && d.shortlist.empty());
            CHECK(env_is("VJ_DS41_SHORTLIST", "off"));
            CHECK(std::getenv("VEGAJET_DSPARK_SHORTLIST") == nullptr);
        }
        clear_env();
        ::setenv("VJ_DS41_DSPARK_SHORTLIST", "/tmp/env-shortlist.bin", 1);
        {
            const vegajet::Ds41ServeDefaults d = vegajet::apply_ds41_serve_defaults(sdir, false, false);
            CHECK(d.applied && d.shortlist == "/tmp/env-shortlist.bin");
            CHECK(env_is("VEGAJET_DSPARK_SHORTLIST", "/tmp/env-shortlist.bin"));
        }
        // DSpark shortlist resolve_path: only auto-discovers when MTP is armed; explicit env/off wins.
        clear_env();
        CHECK(vegajet::dspark::resolve_path(sdir, true).path.empty());   // MTP off -> no auto arm
        ::setenv("VJ_DS41_DSPARK", "1", 1);
        {
            const auto sp = vegajet::dspark::resolve_path(sdir, true);
            CHECK(sp.path == sdir + "/ds41_fr_spec_32k.bin" && sp.auto_discovered && !sp.explicit_env);
            CHECK(vegajet::dspark::armed_path(sdir, true) == sp.path);
            CHECK(vegajet::dspark::armed_path().empty());               // legacy no-arg call is explicit-env only
            CHECK(vegajet::dspark::resolve_path("", true).path.empty());
        }
        clear_env();
        ::setenv("VJ_DS41_DSPARK", "1", 1);
        ::setenv("VEGAJET_DSPARK_SHORTLIST", "/tmp/explicit-shortlist.bin", 1);
        {
            const auto sp = vegajet::dspark::resolve_path(sdir, true);
            CHECK(sp.path == "/tmp/explicit-shortlist.bin" && sp.explicit_env && !sp.auto_discovered);
        }
        clear_env();
        ::setenv("VJ_DS41_DSPARK", "1", 1);
        ::setenv("VJ_DS41_SHORTLIST", "off", 1);
        CHECK(vegajet::dspark::resolve_path(sdir, true).path.empty());  // explicit off disables auto
        CHECK(resolve_ds41_pack_options(sdir, cli).shortlist.empty());
        CHECK(!std::getenv("VJ_DS41_DSPARK_FAST_DRAFT"));
        clear_env();
        ::setenv("VEGAJET_DSPARK_SHORTLIST", "off", 1);
        ::setenv("VJ_DS41_SHORTLIST", "ignored", 1);
        CHECK(resolve_ds41_pack_options(sdir, {}).shortlist.empty());
        clear_env();
        std::error_code ec;
        std::filesystem::remove_all(sdir, ec);
    }
    clear_env();

    if (failures) {
        std::printf("test_ds41_defaults: %d FAILED\n", failures);
        return 1;
    }
    std::puts("test_ds41_defaults: promoted toggles + zero-flag serve defaults PASS");
    return 0;
}

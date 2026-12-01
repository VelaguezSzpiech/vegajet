// SPDX-License-Identifier: AGPL-3.0-only
#include "cli/reference_plan.hpp"
#include "core/autopack/cache.hpp"
#include "core/plan_report.hpp"
#include "core/autopack/placement.hpp"
#include "core/auto_defaults.hpp"
#include "core/json_lite.hpp"
#include "core/vj_error.hpp"
#include "vegajet/autocut.hpp"
#include <algorithm>
#include <charconv>
#include <cmath>
#include <iostream>
#include <limits>
#include <sstream>

namespace vegajet::cli {
namespace {
[[noreturn]] void usage(const std::string& msg) {
    throw Error(ErrorCode::Usage, msg);
}
uint32_t integer(const std::string& text) {
    uint32_t v = 0;
    auto r = std::from_chars(text.data(), text.data() + text.size(), v);
    if (r.ec != std::errc() || r.ptr != text.data() + text.size() || !v) usage("Expected a positive integer");
    return v;
}
using planreport::model_budget;
using planreport::plan_json;
const char* kv_name(kv::KvTier t) {
    switch (t) {
    case kv::KvTier::F16:
        return "f16";
    case kv::KvTier::Q8_0:
        return "q8_0";
    case kv::KvTier::Q4_0:
        return "q4_0";
    case kv::KvTier::TQ3:
        return "tq3";
    }
    return "f16";
}
} // namespace

bool reference_plan_args(const std::vector<std::string>& args) {
    // Retain legacy dry-run/rig modes; the plain positional-model path is the CPU solver.
    for (const auto& a : args) {
        if (a == "--cards" || a == "--json" || a == "--context" || a == "--write-pack" || a == "--batch" ||
            a == "--kv-type" || a == "--sub4")
            return true;
    }
    for (const auto& a : args) {
        if (!a.empty() && a[0] == '-') return false;
    }
    return true;
}
int run_reference_plan(const std::string& command, const std::vector<std::string>& args) {
    bool cut = command == "autocut", explain = false, as_json = false;
    bool cards_given = false, context_given = false, batch_given = false, kv_given = false;
    std::string model, catalog, cards = "mi50-32:3", write_pack, score_file;
    pack::Sub4Mode sub4_mode = pack::Sub4Mode::Off;
    pack::PlacementOptions placement_options;
    planning::Options options;
    for (size_t j = 0; j < args.size(); ++j) {
        const auto& a = args[j];
        auto value = [&]() {
            if (++j == args.size() || args[j].empty() || args[j][0] == '-') usage("Missing value for " + a);
            return args[j];
        };
        if (a == "--help" || a == "-h") {
            std::cout << "vegajet plan <model> [--cards mi50-32:3] [--json] [--context N] [--batch N] [--kv-type "
                         "f16|q8_0|q4_0|tq3] [--sub4 q3|q2-capacity] [--write-pack FILE]\n"
                      << "  --sub4  VJQ3_DOT8/VJQ2_DOT8 on routed experts when source bytes overflow; q2-capacity "
                         "prints capacity mode.\n"
                      << "vegajet autocut --explain [<model> | --model catalog-key] [--cards SKU:count] [--score FILE] "
                         "[--json]\n"
                      << "CPU metadata/reference estimate only; without --cards: calibrated profile or read-only "
                         "probe, estimated mi50-32:3 fallback.\n"
                      << "AutoCut without a model uses the explicitly labelled ornith-122b catalog example.\n";
            return 0;
        }
        if (a == "--cards") {
            cards = value();
            cards_given = true;
        } else if (a == "--context") {
            options.context_tokens = integer(value());
            context_given = true;
        } else if (a == "--batch") {
            placement_options.batch = integer(value());
            batch_given = true;
        } else if (a == "--kv-type") {
            const auto v = value();
            kv_given = true;
            if (v == "f16")
                placement_options.kv_type = kv::KvTier::F16;
            else if (v == "q8_0")
                placement_options.kv_type = kv::KvTier::Q8_0;
            else if (v == "q4_0")
                placement_options.kv_type = kv::KvTier::Q4_0;
            else if (v == "tq3")
                placement_options.kv_type = kv::KvTier::TQ3;
            else
                usage("Unknown KV type");
        } else if (a == "--sub4") {
            if (cut) usage("--sub4 applies to plan, not autocut");
            const auto v = value();
            if (v == "off")
                sub4_mode = pack::Sub4Mode::Off;
            else if (v == "q3")
                sub4_mode = pack::Sub4Mode::Q3;
            else if (v == "q2-capacity")
                sub4_mode = pack::Sub4Mode::Q2Capacity;
            else
                usage("Unknown sub4 mode (q3|q2-capacity|off)");
        } else if (a == "--write-pack" && !cut)
            write_pack = value();
        else if (a == "--model" && cut)
            catalog = value();
        else if (a == "--score" && cut) {
            score_file = value();
            if (score_file.empty()) usage("--score requires a nonempty file path");
        } else if (a == "--json")
            as_json = true;
        else if (a == "--explain" && cut)
            explain = true;
        else if (!a.empty() && a[0] != '-' && model.empty())
            model = a;
        else
            usage("Unknown planner argument: " + a);
    }
    if (cut && !explain && score_file.empty())
        usage("autocut requires --explain or --score; no pruning or offload backend is enabled");
    if (!catalog.empty() && !model.empty()) usage("Choose a model file or a catalog model, not both");
    GgufFile file;
    planning::ModelBudget budget;
    std::string model_hash;
    if (!model.empty()) {
        if (!file.open(model)) throw Error(ErrorCode::Io, "Cannot read model metadata: " + file.error());
        budget = model_budget(file);
        model_hash = pack::cache::model_identity(file);
    } else if (cut) {
        if (catalog.empty()) catalog = "ornith-122b";
        const auto m = planning::catalog_model(catalog);
        if (!m) usage("Unknown planner catalog model: " + catalog);
        budget = *m;
    } else
        usage("plan requires a model file (metadata only)");
    HwProfile hw;
    if (cards_given || cut) {
        if (auto error = planning::inventory(cards, hw)) usage(error.message);
    } else {
        // No explicit inventory: use the calibrated profile or the read-only family probe; fall back to the
        // documented estimated rig only when no card is visible (CPU-only host).
        std::string why;
        hw = autodef::detected_profile(&why);
        if (hw.gpus.empty() && planning::inventory(cards, hw))
            usage("No detectable card and the fallback inventory is invalid");
    }
    autodef::Decision defaults;
    {
        autodef::Explicit ex;
        if (context_given) ex.ctx = options.context_tokens;
        if (batch_given) ex.batch = placement_options.batch;
        if (kv_given) ex.kv = kv_name(placement_options.kv_type);
        defaults = autodef::pick(autodef::Mode::Bench, hw, autodef::host_ram_gb(), &budget, ex);
        if (!context_given) options.context_tokens = defaults.ctx;
        if (!batch_given) placement_options.batch = defaults.batch;
        if (!kv_given) {
            const std::string& k = defaults.kv;
            placement_options.kv_type = k == "q8_0"   ? kv::KvTier::Q8_0
                                        : k == "q4_0" ? kv::KvTier::Q4_0
                                                      : kv::KvTier::F16;
        }
    }
    if (!as_json)
        std::cout << "Auto defaults (profile + RAM + GGUF metadata + planner):\n" << autodef::format(defaults) << '\n';
    std::optional<cut::MeasuredQualityCurve> measured;
    if (!score_file.empty()) {
        cut::MeasuredQualityCurve curve;
        if (auto error = cut::read_score(score_file, curve)) usage(error.message);
        measured = std::move(curve);
    }
    const auto autocut = cut ? cut::solve(budget, hw, options, measured) : cut::SolveResult{};
    const auto result = cut ? autocut.plan : planning::solve(budget, hw, options);
    placement_options.context = options.context_tokens;
    pack::Placement placement;
    const bool materialize = !cut && !model.empty();
    if (materialize) placement = pack::place(file, hw, result, placement_options);
    // Per-tensor sub-4-bit fallback: offered only when the source-byte placement overflows, and every
    // unpacksable class or an unclosed gap is reported instead of being passed through.
    const bool want_sub4 = materialize && sub4_mode != pack::Sub4Mode::Off;
    const auto sub4 = want_sub4 ? pack::plan_sub4(placement, sub4_mode) : pack::Sub4Plan{};
    if (!write_pack.empty()) {
        if (!placement.fits && !(sub4.applied && sub4.fits))
            throw Error(ErrorCode::Config, "Cannot write pack: " + (want_sub4 ? sub4.error : placement.error));
        pack::cache::Pack envelope;
        envelope.placement_json = placement.to_json(sub4.applied ? &sub4 : nullptr);
        envelope.identity = {model_hash, pack::cache::hardware_identity(hw), plan_json(result),
                             pack::cache::kPlannerVersion, pack::cache::digest(envelope.placement_json)};
        for (size_t r = 0; r < hw.gpus.size(); ++r) {
            hw::Profile card;
            card.arch = hw.arch;
            card.gpus = {hw.gpus[r]};
            envelope.ranks.push_back({pack::cache::hardware_identity(card), hw.arch, {}});
        }
        pack::cache::write(write_pack, envelope);
        pack::cache::Pack check;
        std::string why;
        if (pack::cache::read(write_pack, envelope.identity, check, why) != pack::cache::Lookup::Hit)
            throw Error(ErrorCode::Io, "Pack read-back failed: " + why);
    }
    if (as_json) {
        std::cout << "{\"planner_version\":" << pack::cache::kPlannerVersion << ",\"model_identity_kind\":"
                  << json::quote(model.empty() ? "catalog-example" : "metadata-and-tensor-table-not-content")
                  << ",\"model_hash\":" << json::quote(model_hash) << ",\"catalog\":" << json::quote(catalog)
                  << ",\"hardware_hash\":" << json::quote(pack::cache::hardware_identity(hw))
                  << ",\"cards_estimated\":true,\"plan\":" << plan_json(result) << ",\"autocut\":";
        if (cut) {
            std::cout << "{\"quality_source\":"
                      << json::quote(autocut.quality_source == cut::QualitySource::Measured ? "measured" : "estimate")
                      << ",\"model_id\":" << json::quote(measured ? measured->model_id : "")
                      << ",\"explanation\":" << json::quote(autocut.explain())
                      << ",\"quality_first\":" << plan_json(autocut.quality_first)
                      << ",\"speed_first\":" << plan_json(autocut.speed_first) << '}';
        } else
            std::cout << "null";
        std::cout << ",\"placement\":" << (materialize ? placement.to_json() : "null")
                  << ",\"sub4\":" << (want_sub4 ? sub4.to_json() : "null") << "}\n";
    } else {
        if (model.empty()) std::cout << "Catalog example: " << catalog << '\n';
        if (measured) std::cout << "Measured curve model.id (unverified provenance): " << measured->model_id << '\n';
        std::cout << "CPU-only reference estimate; estimated card inventory; solver uses FP16 KV, placement uses "
                     "selected KV type.\n"
                  << (cut ? autocut.explain() : result.explain()) << '\n';
        if (materialize) std::cout << placement.table();
        if (want_sub4) std::cout << sub4.table();
        if (!write_pack.empty()) std::cout << "Wrote metadata-only placement envelope: " << write_pack << '\n';
    }
    return result.meets_estimated_targets() && (!materialize || placement.fits || sub4.applied) ? 0 : 1;
}
} // namespace vegajet::cli
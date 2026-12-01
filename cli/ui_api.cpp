// SPDX-License-Identifier: AGPL-3.0-only
#include "cli/ui_api.hpp"

#include "core/auto_defaults.hpp"
#include "core/autopack/placement.hpp"
#include "core/gpu_family.hpp"
#include "core/json_lite.hpp"
#include "core/log.hpp"
#include "core/plan_report.hpp"
#include "core/vj_error.hpp"
#include "vegajet/planner.hpp"

#include <algorithm>
#include <exception>
#include <sstream>
#include <utility>

namespace vegajet::cli {
namespace {

serve::UiBody error_body(int status, const std::string& message, const char* type) {
    return serve::UiBody{status, "{\"error\":{\"message\":" + json::quote(message) + ",\"type\":" + json::quote(type) +
                                     ",\"param\":null,\"code\":null}}"};
}

std::string number(double value) {
    std::ostringstream s;
    s.precision(17);
    s << value;
    return s.str();
}

const char* const kPlanWarnings =
    "[\"CPU metadata estimate: card inventory is a SKU estimate, not a probe\","
    "\"placement is metadata-only: source quant bytes, nothing repacked or measured\"]";

constexpr uint32_t kPlanContextDefault = 32768; // planning::Options default: the GET/POST default when `ctx` is absent
constexpr uint32_t kPlanContextMin = 512;
constexpr uint32_t kPlanContextMax = 1048576;
constexpr size_t kAdvisorLimitDefault = 20;

// The `cards` and `ctx` the planner runs with, from a query string or a checked POST body.
struct PlanTarget {
    std::string cards;
    uint32_t context = kPlanContextDefault;
};

// Shared by GET and POST /vj/v1/plan so the two cannot drift and the Plan page has one renderer.
serve::UiBody plan_body(const std::string& model_path, const std::string& model_id, const PlanTarget& target) {
    if (model_path.empty()) {
        return error_body(404,
                          "no model loaded: this server runs with --mock or without a model file, so there is no "
                          "metadata to plan. Run `vegajet plan <model> --cards <spec> --json` or restart "
                          "`vegajet serve` with the model file.",
                          "not_found");
    }
    HwProfile hw;
    {
        const auto inventory_error = planning::inventory(target.cards, hw);
        if (inventory_error) return error_body(400, inventory_error.message, "invalid_request_error");
    }
    GgufFile file;
    if (!file.open(model_path))
        return error_body(422, "cannot read the model metadata: " + file.error(), "invalid_request_error");
    planning::ModelBudget budget;
    try {
        budget = planreport::model_budget(file);
    } catch (const Error& e) {
        return error_body(422, e.what(), "invalid_request_error");
    } catch (const std::exception& e) {
        return error_body(422, e.what(), "invalid_request_error");
    }
    planning::Options options;
    options.context_tokens = target.context;
    const planning::Plan plan = planning::solve(budget, hw, options);
    pack::PlacementOptions placement_options;
    placement_options.context = options.context_tokens;
    // A refused plan has no placement (place() throws): report the plan and null, not a 500.
    pack::Placement placement;
    bool placed = false;
    std::string placement_error;
    try {
        placement = pack::place(file, hw, plan, placement_options);
        placed = true;
    } catch (const std::exception& e) {
        placement_error = e.what();
    }

    std::string body =
        "{\"model\":" + json::quote(model_id) + ",\"cards\":" + json::quote(target.cards) +
        ",\"cards_estimated\":true,\"estimated\":true,\"measured\":false,\"model_facts\":{" +
        "\"total_billion\":" + number(budget.total_billion) + ",\"active_billion\":" + number(budget.active_billion) +
        ",\"layers\":" + std::to_string(budget.layers) + ",\"experts\":" + std::to_string(budget.experts) +
        ",\"kv_kib_per_token\":" + number(budget.kv_kib_per_token) +
        ",\"context_tokens\":" + std::to_string(options.context_tokens) + "}" +
        ",\"plan\":" + planreport::plan_json(plan) + ",\"placement\":";
    if (!placed) {
        body += "null";
    } else {
        body += "{\"fits\":" + std::string(placement.fits ? "true" : "false") +
                ",\"error\":" + json::quote(placement.error) + ",\"ram_bytes\":" + std::to_string(placement.ram_bytes) +
                ",\"context\":" + std::to_string(placement.options.context) +
                ",\"kv_type\":" + json::quote(kv::tier_name(placement.options.kv_type)) + ",\"cards\":[";
        for (size_t r = 0; r < placement.cards.size(); ++r) {
            if (r) body += ',';
            const auto& c = placement.cards[r];
            body += "{\"rank\":" + std::to_string(r) + ",\"capacity\":" + std::to_string(c.capacity) +
                    ",\"weights\":" + std::to_string(c.weights) + ",\"kv\":" + std::to_string(c.kv) +
                    ",\"activations\":" + std::to_string(c.activations) +
                    ",\"workspace\":" + std::to_string(c.workspace) + ",\"reserve\":" + std::to_string(c.reserve) +
                    ",\"total\":" + std::to_string(c.total) + "}";
        }
        body += "]}";
    }
    body += ",\"warnings\":" + std::string(kPlanWarnings);
    if (!placed) body += ",\"placement_error\":" + json::quote(placement_error);
    body += "}";
    return serve::UiBody{200, std::move(body)};
}

// Read `cards` and `ctx` from a query string, defaulting and bounding both.
bool plan_target_from_query(std::string_view query, std::string default_cards, PlanTarget& out, serve::UiBody& bad) {
    out.cards = serve::query_param(query, "cards");
    if (out.cards.empty()) out.cards = std::move(default_cards);
    out.context = kPlanContextDefault;
    const std::string raw = serve::query_param(query, "ctx");
    if (!raw.empty()) {
        if (raw.size() > 7 || raw.find_first_not_of("0123456789") != std::string::npos) {
            bad = error_body(400,
                             "\"ctx\" must be an integer between " + std::to_string(kPlanContextMin) + " and " +
                                 std::to_string(kPlanContextMax),
                             "invalid_request_error");
            return false;
        }
        const unsigned long v = std::stoul(raw);
        out.context = static_cast<uint32_t>(
            std::min<unsigned long>(std::max<unsigned long>(v, kPlanContextMin), kPlanContextMax));
    }
    return true;
}

// The catalog the advisor ranks: the reference list in planner/catalog.cpp. Keep in sync with that file —
// tests/python/test_advisor_catalog.py fails when the two lists drift.
const char* const kAdvisorCatalog[] = {"ornith-122b",  "qwen3-235b-a22b", "deepseek-v3-671b", "glm-4.5-air",
                                       "gpt-oss-120b", "qwen3-30b-a3b",   "llama-3.3-70b",    "qwen3-32b"};

struct AdvisorRow {
    const char* key = "";
    planning::ModelBudget budget;
    planning::Plan plan;
    bool fits = false;
    std::string why;
};

} // namespace

serve::UiHandler rig_handler(std::string sysfs_root, std::string model_id) {
    return
        [sysfs_root = std::move(sysfs_root), model_id = std::move(model_id)](const serve::UiRequest&) -> serve::UiBody {
            // doctor --report JSON: schema_version, host, cards, warnings. Inventory only, no device is opened.
            return serve::UiBody{200, gpu_family::doctor_report_json(sysfs_root, model_id)};
        };
}

serve::UiHandler plan_handler(std::string model_path, std::string model_id, std::string default_cards) {
    return [model_path = std::move(model_path), model_id = std::move(model_id),
            default_cards = std::move(default_cards)](const serve::UiRequest& req) -> serve::UiBody {
        PlanTarget target;
        serve::UiBody bad;
        if (!plan_target_from_query(req.query, default_cards, target, bad)) return bad;
        return plan_body(model_path, model_id, target);
    };
}

serve::PlanPostHandler plan_post_handler(std::string model_path, std::string model_id, std::string default_cards) {
    return [model_path = std::move(model_path), model_id = std::move(model_id),
            default_cards = std::move(default_cards)](const serve::PlanRequest& req) -> serve::UiBody {
        PlanTarget target;
        target.cards = req.cards.empty() ? default_cards : req.cards;
        target.context = req.context ? req.context : kPlanContextDefault;
        return plan_body(model_path, model_id, target);
    };
}

serve::UiHandler advisor_handler(std::string default_cards) {
    return [default_cards = std::move(default_cards)](const serve::UiRequest& req) -> serve::UiBody {
        PlanTarget target;
        serve::UiBody bad;
        if (!plan_target_from_query(req.query, default_cards, target, bad)) return bad;
        size_t limit = kAdvisorLimitDefault;
        const std::string raw_limit = serve::query_param(req.query, "limit");
        if (!raw_limit.empty() && raw_limit.size() <= 3 &&
            raw_limit.find_first_not_of("0123456789") == std::string::npos) {
            limit = std::min<size_t>(std::max<size_t>(std::stoul(raw_limit), 1), kAdvisorLimitDefault);
        }
        HwProfile hw;
        if (const auto inventory_error = planning::inventory(target.cards, hw))
            return error_body(400, inventory_error.message, "invalid_request_error");

        planning::Options options;
        options.context_tokens = target.context;
        options.ram_gb = autodef::host_ram_gb();

        std::vector<AdvisorRow> rows;
        for (const char* key : kAdvisorCatalog) {
            AdvisorRow row;
            row.key = key;
            const auto budget = planning::catalog_model(key);
            if (!budget) continue; // catalog and planner disagree: skipped, never invented
            row.budget = *budget;
            row.plan = planning::solve(row.budget, hw, options);
            row.fits = row.plan.meets_estimated_targets();
            if (row.fits) {
                const auto& p = *row.plan.prediction;
                std::ostringstream why;
                why.precision(3);
                // The table already shows quant/vram/offload/tok/s, so the explanation says why this entry sits
                // where it does: the quality it trades, and whether anything had to leave the card.
                why << "quality " << p.quality * 100.0 << "% at " << options.context_tokens << " ctx";
                if (p.offload > 0)
                    why << ", " << p.offload << " GB of weights spill to host RAM";
                else
                    why << ", fully in VRAM";
                if (p.prune > 0) why << ", " << p.prune * 100.0 << "% of tensors pruned";
                why << " (reference estimate, not measured)";
                row.why = why.str();
            } else {
                row.why = "no plan on " + target.cards + ": " +
                          (row.plan.error ? row.plan.error.message : std::string("solver refused"));
            }
            rows.push_back(std::move(row));
        }
        // Fitting entries first, best estimated quality then speed; refused entries after, by name.
        std::stable_sort(rows.begin(), rows.end(), [](const AdvisorRow& a, const AdvisorRow& b) {
            if (a.fits != b.fits) return a.fits;
            if (!a.fits) return a.budget.name < b.budget.name;
            const auto& pa = *a.plan.prediction;
            const auto& pb = *b.plan.prediction;
            if (pa.quality != pb.quality) return pa.quality > pb.quality;
            if (pa.tok_s != pb.tok_s) return pa.tok_s > pb.tok_s;
            return pa.size < pb.size;
        });

        std::string body = "{\"source\":\"planner/catalog.cpp reference list ranked by the CPU planner; not the "
                           "VJ-214 signed catalog (no file sizes, scores or provenance)\","
                           "\"estimated\":true,\"measured\":false,\"scores_measured\":false,\"context\":" +
                           std::to_string(options.context_tokens) +
                           ",\"hardware\":{\"cards\":" + json::quote(target.cards) +
                           ",\"arch\":" + json::quote(hw.arch) + ",\"gpus\":" + std::to_string(hw.size()) +
                           ",\"vram_bytes\":" + std::to_string(hw.total_vram_bytes()) +
                           ",\"aggregate_bw_gbs\":" + number(hw.aggregate_bw_gbs()) +
                           ",\"ram_gb\":" + number(options.ram_gb) + ",\"source\":\"estimated\"},\"entries\":[";
        const size_t shown = std::min(limit, rows.size());
        for (size_t i = 0; i < shown; ++i) {
            const AdvisorRow& row = rows[i];
            if (i) body += ',';
            body += std::string("{\"rank\":") + std::to_string(i + 1) + ",\"id\":" + json::quote(row.key) +
                    ",\"family\":" + json::quote(row.budget.name) + ",\"fits\":" + (row.fits ? "true" : "false");
            if (row.fits) {
                const auto& p = *row.plan.prediction;
                body += ",\"quant\":" + json::quote(p.quant) + ",\"prune\":" + number(p.prune) +
                        ",\"quality\":" + number(p.quality) + ",\"speed\":" + number(p.speed) +
                        ",\"size_gb\":" + number(p.size) + ",\"vram_gb\":" + number(p.vram_used) +
                        ",\"offload_gb\":" + number(p.offload) + ",\"kv_gb\":" + number(p.kv_gb) +
                        ",\"tok_s\":" + number(p.tok_s);
            } else {
                body += ",\"error\":" + json::quote(row.plan.error ? row.plan.error.message : "solver refused");
            }
            body += ",\"why\":" + json::quote(row.why) + "}";
        }
        body += "],\"recommended\":";
        body += rows.empty() || !rows.front().fits ? "null" : json::quote(rows.front().key);
        body += ",\"warnings\":[\"every number is a CPU reference estimate over SKU tables; nothing was probed, "
                "downloaded or measured\",\"the VJ-214 signed catalog (file sizes, score provenance, source dates) "
                "is still the authority for measured scores\"]}";
        return serve::UiBody{200, std::move(body)};
    };
}

} // namespace vegajet::cli

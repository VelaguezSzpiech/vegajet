// SPDX-License-Identifier: AGPL-3.0-only
#include "cli/ui_api.hpp"

#include "core/autopack/placement.hpp"
#include "core/gpu_family.hpp"
#include "core/json_lite.hpp"
#include "core/log.hpp"
#include "core/plan_report.hpp"
#include "core/vj_error.hpp"
#include "vegajet/planner.hpp"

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

} // namespace

serve::UiHandler rig_handler(std::string sysfs_root, std::string model_id) {
    return [sysfs_root = std::move(sysfs_root), model_id = std::move(model_id)](std::string_view) -> serve::UiBody {
        // doctor --report JSON: schema_version, host, cards, warnings. Inventory only, no device is opened.
        return serve::UiBody{200, gpu_family::doctor_report_json(sysfs_root, model_id)};
    };
}

serve::UiHandler plan_handler(std::string model_path, std::string model_id) {
    return [model_path = std::move(model_path),
            model_id = std::move(model_id)](std::string_view query) -> serve::UiBody {
        if (model_path.empty()) {
            return error_body(404,
                              "no model loaded: this server runs with --mock or without a model file, so there is no "
                              "metadata to plan. Run `vegajet plan <model> --cards <spec> --json` or restart "
                              "`vegajet serve` with the model file.",
                              "not_found");
        }
        std::string cards = serve::query_param(query, "cards");
        if (cards.empty()) cards = "mi50-32:3";
        HwProfile hw;
        {
            const auto inventory_error = planning::inventory(cards, hw);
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
        const planning::Options options;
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

        std::string body = "{\"model\":" + json::quote(model_id) + ",\"cards\":" + json::quote(cards) +
                           ",\"cards_estimated\":true,\"estimated\":true,\"measured\":false,\"model_facts\":{" +
                           "\"total_billion\":" + number(budget.total_billion) + ",\"active_billion\":" +
                           number(budget.active_billion) + ",\"layers\":" + std::to_string(budget.layers) +
                           ",\"experts\":" + std::to_string(budget.experts) + ",\"kv_kib_per_token\":" +
                           number(budget.kv_kib_per_token) + ",\"context_tokens\":" +
                           std::to_string(options.context_tokens) + "}" + ",\"plan\":" + planreport::plan_json(plan) +
                           ",\"placement\":";
        if (!placed) {
            body += "null";
        } else {
            body += "{\"fits\":" + std::string(placement.fits ? "true" : "false") +
                    ",\"error\":" + json::quote(placement.error) + ",\"ram_bytes\":" +
                    std::to_string(placement.ram_bytes) + ",\"context\":" +
                    std::to_string(placement.options.context) + ",\"kv_type\":" +
                    json::quote(kv::tier_name(placement.options.kv_type)) + ",\"cards\":[";
            for (size_t r = 0; r < placement.cards.size(); ++r) {
                if (r) body += ',';
                const auto& c = placement.cards[r];
                body += "{\"rank\":" + std::to_string(r) + ",\"capacity\":" + std::to_string(c.capacity) +
                        ",\"weights\":" + std::to_string(c.weights) + ",\"kv\":" + std::to_string(c.kv) +
                        ",\"activations\":" + std::to_string(c.activations) + ",\"workspace\":" +
                        std::to_string(c.workspace) + ",\"reserve\":" + std::to_string(c.reserve) + ",\"total\":" +
                        std::to_string(c.total) + "}";
            }
            body += "]}";
        }
        body += ",\"warnings\":" + std::string(kPlanWarnings);
        if (!placed) body += ",\"placement_error\":" + json::quote(placement_error);
        body += "}";
        return serve::UiBody{200, std::move(body)};
    };
}

} // namespace vegajet::cli

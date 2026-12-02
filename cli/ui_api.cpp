// SPDX-License-Identifier: AGPL-3.0-only
#include "cli/ui_api.hpp"

#include "core/auto_defaults.hpp"
#include "core/autopack/placement.hpp"
#include "core/gpu_family.hpp"
#include "core/hsaco_bundle.hpp"
#include "core/json_lite.hpp"
#include "core/log.hpp"
#include "core/plan_report.hpp"
#include "core/vj_error.hpp"
#include "vegajet/planner.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iterator>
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
        ",\"fixed_state_kib\":" + number(budget.fixed_state_kib) +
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
    std::string key;
    planning::ModelBudget budget;
    planning::Plan plan;
    bool fits = false;
    bool scores_measured = false;
    std::string status;
    std::string why;
};

struct CatalogItem {
    std::string id;
    planning::ModelBudget budget;
    bool scores_measured = false;
    std::string status;
};

constexpr size_t kMaxCatalogBytes = 4u << 20;

std::string env_catalog_path() {
    const char* v = std::getenv("VEGAJET_CATALOG_PATH");
    return (v && v[0]) ? std::string(v) : std::string();
}

bool read_bounded_file(const std::string& path, std::string& out, std::string& why) {
    std::ifstream in(path, std::ios::binary);
    if (!in.is_open()) {
        why = "cannot open catalog file";
        return false;
    }
    in.seekg(0, std::ios::end);
    const std::streamoff sz = in.tellg();
    if (sz < 0 || static_cast<size_t>(sz) > kMaxCatalogBytes) {
        why = "catalog file exceeds 4 MiB limit";
        return false;
    }
    in.seekg(0, std::ios::beg);
    out.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    if (out.size() > kMaxCatalogBytes) {
        why = "catalog file exceeds 4 MiB limit";
        return false;
    }
    return true;
}

bool is_hex64(const std::string& s) {
    if (s.size() != 64) return false;
    for (unsigned char c : s) {
        if (!std::isxdigit(c)) return false;
    }
    return true;
}

std::string to_lower_ascii(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

bool parse_manifest_digest(const std::string& manifest_text, const std::string& catalog_name, std::string& want_hex) {
    json::Value doc;
    if (json::parse(manifest_text, doc) && doc.is_object()) {
        const auto* files = doc.get("files");
        if (files && files->is_object()) {
            const json::Value* entry = files->get(catalog_name);
            if (!entry) entry = files->get("*");
            if (entry && entry->is_string() && is_hex64(entry->str)) {
                want_hex = to_lower_ascii(entry->str);
                return true;
            }
            return false;
        }
    }
    std::istringstream iss(manifest_text);
    std::string tok;
    while (iss >> tok) {
        if (is_hex64(tok)) {
            want_hex = to_lower_ascii(tok);
            return true;
        }
    }
    return false;
}

bool verify_sha256_manifest(const std::string& catalog_path, const std::string& bytes, bool& verified,
                            std::string& why) {
    verified = false;
    const std::string manifest_path = catalog_path + ".sha256";
    std::error_code ec;
    if (!std::filesystem::exists(manifest_path, ec)) return true;
    std::string mtext;
    if (!read_bounded_file(manifest_path, mtext, why)) {
        why = "cannot read catalog manifest";
        return false;
    }
    const std::string base = std::filesystem::path(catalog_path).filename().string();
    std::string want_hex;
    if (!parse_manifest_digest(mtext, base, want_hex)) {
        why = "catalog SHA-256 manifest has no digest for " + base;
        return false;
    }
    const auto digest = bundle::sha256(reinterpret_cast<const uint8_t*>(bytes.data()), bytes.size());
    const std::string actual = bundle::to_hex(digest);
    if (actual != want_hex) {
        why = "catalog SHA-256 mismatch";
        return false;
    }
    verified = true;
    return true;
}

bool read_pos_num(const json::Value& obj, const char* key, double& out) {
    const auto* v = obj.get(key);
    if (!v || !v->is_number() || !std::isfinite(v->num) || v->num <= 0.0) return false;
    out = v->num;
    return true;
}

bool read_nonneg_num(const json::Value& obj, const char* key, double& out) {
    const auto* v = obj.get(key);
    if (!v || !v->is_number() || !std::isfinite(v->num) || v->num < 0.0) return false;
    out = v->num;
    return true;
}

bool read_u32(const json::Value& obj, const char* key, uint32_t& out) {
    const auto* v = obj.get(key);
    if (!v || !v->is_number() || !std::isfinite(v->num) || v->num < 0.0 || v->num > 1e9 || std::floor(v->num) != v->num)
        return false;
    out = static_cast<uint32_t>(v->num);
    return true;
}

bool entry_has_measured_scores(const json::Value& entry) {
    if (const auto* cv = entry.get("community_vj_eval"); cv && cv->is_array() && !cv->arr.empty()) return true;
    if (const auto* scores = entry.get("scores"); scores && scores->is_object()) {
        for (const char* k : {"coding", "reasoning", "chat"}) {
            const auto* s = scores->get(k);
            const auto* kind = s && s->is_object() ? s->get("kind") : nullptr;
            if (kind && kind->is_string() && kind->str == "measured") return true;
        }
    }
    return false;
}

bool model_budget_from_json(const json::Value& entry, const std::string& id, planning::ModelBudget& out) {
    if (const auto known = planning::catalog_model(id)) {
        out = *known;
        if (const auto* dn = entry.get("display_name"); dn && dn->is_string() && !dn->str.empty())
            out.name = dn->str;
        return true;
    }
    planning::ModelBudget b;
    if (const auto* dn = entry.get("display_name"); dn && dn->is_string() && !dn->str.empty())
        b.name = dn->str;
    else
        b.name = id;
    if (!read_pos_num(entry, "params_total_b", b.total_billion)) return false;
    if (!read_pos_num(entry, "params_active_b", b.active_billion) || b.active_billion > b.total_billion) return false;
    if (!read_u32(entry, "layers", b.layers) || b.layers == 0) return false;
    if (!read_nonneg_num(entry, "kv_kib_per_token_q8", b.kv_kib_per_token)) return false;
    uint32_t experts = 0;
    if (entry.get("experts") && !read_u32(entry, "experts", experts)) return false;
    b.experts = experts;
    if (b.experts > 0) {
        if (!read_u32(entry, "top_k", b.topk) || b.topk == 0 || b.topk > b.experts) return false;
        if (!read_pos_num(entry, "routed_expert_fraction", b.expert_fraction) || b.expert_fraction > 1.0) return false;
    } else {
        b.topk = 0;
        b.expert_fraction = 0.0;
    }
    b.source_max_bpw = 99.0;
    if (const auto* sp = entry.get("source_precision"); sp && sp->is_string() && to_lower_ascii(sp->str) == "mxfp4")
        b.source_max_bpw = 4.25;
    out = std::move(b);
    return true;
}

// A goal filter is a case-insensitive substring match on the model id or family name ("coding", "chat",
// "general", "reasoning", or a model key). Empty means every entry. An unseen goal is refused, not widened.
bool goal_matches(const std::string& goal, const CatalogItem& item) {
    if (goal.empty()) return true;
    const std::string g = to_lower_ascii(goal);
    return to_lower_ascii(item.id).find(g) != std::string::npos ||
           to_lower_ascii(item.budget.name).find(g) != std::string::npos;
}

bool load_external_catalog(const std::string& path, std::vector<CatalogItem>& items, bool& verified,
                           std::string& generated_at, bool& any_scores_measured, std::string& why) {
    items.clear();
    verified = false;
    generated_at.clear();
    any_scores_measured = false;
    std::string text;
    if (!read_bounded_file(path, text, why)) return false;
    if (!verify_sha256_manifest(path, text, verified, why)) return false;

    json::Value root;
    if (!json::parse(text, root) || !root.is_object()) {
        why = "catalog is not a JSON object";
        return false;
    }
    if (const auto* schema = root.get("schema")) {
        if (!schema->is_string() || schema->str != "vegajet-catalog/1") {
            why = "unsupported catalog schema";
            return false;
        }
    }
    if (const auto* ga = root.get("generated_at"); ga && ga->is_string()) generated_at = ga->str;
    const auto* models = root.get("models");
    if (!models || !models->is_array()) {
        why = "catalog has no \"models\" array";
        return false;
    }
    for (const auto& entry : models->arr) {
        if (!entry.is_object()) continue;
        const auto* idv = entry.get("id");
        if (!idv || !idv->is_string() || idv->str.empty()) continue;
        CatalogItem item;
        item.id = idv->str;
        if (!model_budget_from_json(entry, item.id, item.budget)) continue;
        item.scores_measured = entry_has_measured_scores(entry);
        if (item.scores_measured) any_scores_measured = true;
        if (const auto* st = entry.get("status"); st && st->is_string()) item.status = st->str;
        items.push_back(std::move(item));
    }
    if (items.empty()) {
        why = "external catalog has no plannable models";
        return false;
    }
    return true;
}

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

serve::UiHandler advisor_handler(std::string default_cards, std::string catalog_path) {
    return [default_cards = std::move(default_cards),
            catalog_path = std::move(catalog_path)](const serve::UiRequest& req) -> serve::UiBody {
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

        const std::string effective_path = !catalog_path.empty() ? catalog_path : env_catalog_path();
        std::vector<CatalogItem> catalog;
        bool is_external = false;
        bool catalog_verified = false;
        bool any_scores_measured = false;
        std::string catalog_generated_at;
        std::string fallback_warning;
        if (!effective_path.empty()) {
            std::string load_why;
            if (load_external_catalog(effective_path, catalog, catalog_verified, catalog_generated_at,
                                      any_scores_measured, load_why)) {
                is_external = true;
            } else {
                catalog.clear();
                fallback_warning =
                    "external catalog unavailable (" + load_why + "); using built-in reference catalog";
                log(LogLevel::Warn, fallback_warning);
            }
        }
        if (!is_external) {
            for (const char* key : kAdvisorCatalog) {
                const auto budget = planning::catalog_model(key);
                if (!budget) continue; // catalog and planner disagree: skipped, never invented
                CatalogItem item;
                item.id = key;
                item.budget = *budget;
                catalog.push_back(std::move(item));
            }
        }

        // Goal filter (B5 step 6): applied before ranking, so the table and the recommended entry agree.
        const std::string goal = to_lower_ascii(serve::query_param(req.query, "goal"));
        if (!goal.empty()) {
            std::vector<CatalogItem> filtered;
            for (auto& item : catalog)
                if (goal_matches(goal, item)) filtered.push_back(std::move(item));
            catalog = std::move(filtered);
            if (catalog.empty() && !is_external)
                return error_body(400,
                                  "\"goal\" matched no catalog entry (\"" + serve::query_param(req.query, "goal") +
                                      "\"); use a model key or a family name",
                                  "invalid_request_error");
        }

        std::vector<AdvisorRow> rows;
        for (const auto& item : catalog) {
            AdvisorRow row;
            row.key = item.id;
            row.budget = item.budget;
            row.scores_measured = item.scores_measured;
            row.status = item.status;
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
                why << (is_external ? " (VJ-214 catalog estimate, not measured)"
                                    : " (reference estimate, not measured)");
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

        const std::string source_desc =
            is_external ? std::string("VJ-214 external catalog ranked by the CPU planner") +
                              (catalog_verified ? " (SHA-256 manifest verified)" : " (unverified)")
                        : std::string("planner/catalog.cpp reference list ranked by the CPU planner; not the "
                                      "VJ-214 signed catalog (no file sizes, scores or provenance)");
        std::string body = "{\"source\":" + json::quote(source_desc) + ",\"catalog_source\":" +
                           json::quote(is_external ? "external" : "builtin") +
                           ",\"goal\":" + json::quote(goal) +
                           ",\"catalog_verified\":" + (catalog_verified ? "true" : "false") +
                           ",\"estimated\":true,\"measured\":false,\"scores_measured\":" +
                           (any_scores_measured ? "true" : "false") + ",\"context\":" +
                           std::to_string(options.context_tokens) +
                           ",\"hardware\":{\"cards\":" + json::quote(target.cards) +
                           ",\"arch\":" + json::quote(hw.arch) + ",\"gpus\":" + std::to_string(hw.size()) +
                           ",\"vram_bytes\":" + std::to_string(hw.total_vram_bytes()) +
                           ",\"aggregate_bw_gbs\":" + number(hw.aggregate_bw_gbs()) +
                           ",\"ram_gb\":" + number(options.ram_gb) + ",\"source\":\"estimated\"},\"entries\":[";
        if (is_external && !catalog_generated_at.empty()) {
            const size_t pos = body.rfind(",\"entries\":[");
            body.insert(pos, ",\"catalog_generated_at\":" + json::quote(catalog_generated_at));
        }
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
            if (is_external) {
                body += ",\"scores_measured\":" + std::string(row.scores_measured ? "true" : "false");
                if (!row.status.empty()) body += ",\"status\":" + json::quote(row.status);
            }
            body += ",\"why\":" + json::quote(row.why) + "}";
        }
        body += "],\"recommended\":";
        body += rows.empty() || !rows.front().fits ? "null" : json::quote(rows.front().key);
        body += ",\"warnings\":[\"every number is a CPU reference estimate over SKU tables; nothing was probed, "
                "downloaded or measured\"";
        if (!is_external) {
            body += ",\"the VJ-214 signed catalog (file sizes, score provenance, source dates) is still the "
                    "authority for measured scores\"";
        }
        if (!fallback_warning.empty()) {
            body += "," + json::quote(fallback_warning);
        }
        body += "]}";
        return serve::UiBody{200, std::move(body)};
    };
}

// ---- VJ-215: /vj/v1/advisor/jobs bounded in-memory job store ----

AdvisorJobStore::AdvisorJobStore(std::string default_cards, size_t max_jobs)
    : default_cards_(std::move(default_cards)), max_jobs_(std::max<size_t>(1, max_jobs)) {}

AdvisorJobStore::AdvisorJobStore(std::string default_cards, MockAdvisorJobs mock, size_t max_jobs)
    : default_cards_(std::move(default_cards)), max_jobs_(std::max<size_t>(1, max_jobs)), mock_(std::move(mock)) {}

size_t AdvisorJobStore::size() const {
    std::lock_guard<std::mutex> lk(mu_);
    return jobs_.size();
}

std::string AdvisorJobStore::job_to_json(const AdvisorJob& j) {
    return "{\"id\":" + json::quote(j.id) + ",\"action\":" + json::quote(j.action) +
           ",\"model_id\":" + json::quote(j.model_id) + ",\"status\":" + json::quote(j.status) +
           ",\"created_ms\":" + std::to_string(j.created_ms) + ",\"result\":" + j.result_json + "}";
}

serve::UiBody AdvisorJobStore::handle(const serve::UiRequest& req) {
    constexpr std::string_view kBase = "/vj/v1/advisor/jobs";
    if (req.path == kBase) {
        if (req.method == "POST") return create_job(req.body);
        if (req.method == "GET" || req.method == "HEAD") return list_jobs();
        return error_body(405, "method not allowed", "invalid_request_error");
    }
    if (req.path.size() > kBase.size() + 1 && req.path.rfind("/vj/v1/advisor/jobs/", 0) == 0) {
        const std::string_view id = req.path.substr(kBase.size() + 1);
        if (id.find('/') != std::string_view::npos)
            return error_body(404, "advisor job not found", "not_found");
        if (req.method == "GET" || req.method == "HEAD") return get_job(id);
        if (req.method == "DELETE") return delete_job(id);
        return error_body(405, "method not allowed", "invalid_request_error");
    }
    return error_body(404, "not found", "not_found");
}

serve::UiBody AdvisorJobStore::create_job(std::string_view body) {
    constexpr size_t kJobBodyLimit = 4096;
    if (body.size() > kJobBodyLimit) {
        return error_body(413, "advisor job request body is larger than 4096 bytes", "invalid_request_error");
    }
    if (body.empty() || body.find_first_not_of(" \t\r\n") == std::string_view::npos) {
        return error_body(400, "advisor job request body is empty", "invalid_request_error");
    }
    json::Value root;
    if (!json::parse(body, root) || !root.is_object()) {
        return error_body(400, "advisor job request body must be a valid JSON object", "invalid_request_error");
    }

    std::string action;
    std::string model_id;
    std::string cards = default_cards_;
    uint32_t context = kPlanContextDefault;
    bool cards_set = false;
    bool context_set = false;

    auto parse_context_val = [&](const json::Value& v, uint32_t& out) -> bool {
        if (!v.is_number() || !std::isfinite(v.num) || v.num < static_cast<double>(kPlanContextMin) ||
            v.num > static_cast<double>(kPlanContextMax) || std::floor(v.num) != v.num)
            return false;
        out = static_cast<uint32_t>(v.num);
        return true;
    };

    for (const auto& field : root.obj) {
        const std::string& k = field.first;
        const json::Value& v = field.second;
        if (k == "action") {
            if (!v.is_string()) return error_body(400, "\"action\" must be a string", "invalid_request_error");
            action = v.str;
        } else if (k == "model_id") {
            if (!v.is_string() || v.str.empty() || v.str.size() > 128)
                return error_body(400, "\"model_id\" must be a non-empty string (<= 128 chars)", "invalid_request_error");
            for (unsigned char c : v.str) {
                if (c < 0x20 || c == 0x7f)
                    return error_body(400, "\"model_id\" contains invalid control characters", "invalid_request_error");
            }
            model_id = v.str;
        } else if (k == "cards") {
            if (!v.is_string() || v.str.empty() || v.str.size() > 96)
                return error_body(400, "\"cards\" must be a non-empty card spec string", "invalid_request_error");
            cards = v.str;
            cards_set = true;
        } else if (k == "context") {
            if (!parse_context_val(v, context)) {
                return error_body(400,
                                  "\"context\" must be an integer between " + std::to_string(kPlanContextMin) +
                                      " and " + std::to_string(kPlanContextMax),
                                  "invalid_request_error");
            }
            context_set = true;
        } else if (k == "params") {
            if (!v.is_object()) return error_body(400, "\"params\" must be a JSON object", "invalid_request_error");
            if (!cards_set) {
                if (const auto* pc = v.get("cards"); pc && !pc->is_null()) {
                    if (!pc->is_string() || pc->str.empty() || pc->str.size() > 96)
                        return error_body(400, "\"params.cards\" must be a non-empty card spec string",
                                          "invalid_request_error");
                    cards = pc->str;
                }
            }
            if (!context_set) {
                if (const auto* pctx = v.get("context"); pctx && !pctx->is_null()) {
                    if (!parse_context_val(*pctx, context)) {
                        return error_body(400,
                                          "\"params.context\" must be an integer between " +
                                              std::to_string(kPlanContextMin) + " and " +
                                              std::to_string(kPlanContextMax),
                                          "invalid_request_error");
                    }
                }
            }
        } else {
            return error_body(400, "unknown field \"" + k + "\" in advisor job request", "invalid_request_error");
        }
    }

    if (action != "plan" && action != "pull" && action != "bench") {
        return error_body(400, "\"action\" must be one of \"plan\", \"pull\", or \"bench\"", "invalid_request_error");
    }
    if (model_id.empty()) {
        return error_body(400, "\"model_id\" is required", "invalid_request_error");
    }

    std::string status = "queued";
    std::string result_json = "null";

    if (action == "plan") {
        HwProfile hw;
        if (const auto inv_err = planning::inventory(cards, hw)) {
            return error_body(400, inv_err.message, "invalid_request_error");
        }
        const auto budget = planning::catalog_model(model_id);
        if (budget) {
            planning::Options options;
            options.context_tokens = context;
            options.ram_gb = autodef::host_ram_gb();
            const planning::Plan plan = planning::solve(*budget, hw, options);
            status = "completed";
            result_json = "{\"model_id\":" + json::quote(model_id) + ",\"cards\":" + json::quote(cards) +
                          ",\"context\":" + std::to_string(context) +
                          ",\"estimated\":true,\"measured\":false,\"plan\":" + planreport::plan_json(plan) + "}";
        } else {
            status = "failed";
            result_json = "{\"error\":" + json::quote("unknown catalog model_id: " + model_id) + "}";
        }
    } else if (action == "pull" && mock_) {
        // --mock: no network, no cache write. The job goes straight to the terminal "served" state so the UI's
        // download row can be exercised on a CPU-only box; the details come from the catalog when it has them.
        status = "served";
        bool listed = false;
        if (!mock_->catalog_path.empty()) {
            std::string why;
            std::vector<CatalogItem> items;
            bool verified = false, measured = false;
            std::string generated;
            if (load_external_catalog(mock_->catalog_path, items, verified, generated, measured, why)) {
                for (const auto& item : items) listed = item.id == model_id || listed;
            }
        }
        result_json = "{\"model_id\":" + json::quote(model_id) + ",\"simulated\":true,\"verified\":false" +
                      ",\"catalog_listed\":" + (listed ? "true" : "false") +
                      ",\"dest\":" + json::quote(mock_->model_dir) + "}";
    } else if (action == "pull") {
        status = "failed";
        result_json = "{\"error\":" + json::quote("download is not available in this build: run `vegajet models pull " +
                                                  model_id + "` (signed-catalog pull with resume and SHA-256)") +
                      ",\"cli\":\"vegajet models pull\"}";
    }

    const int64_t now_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                               std::chrono::system_clock::now().time_since_epoch())
                               .count();

    AdvisorJob job;
    {
        std::lock_guard<std::mutex> lk(mu_);
        job.id = "advjob-" + std::to_string(next_seq_++);
        job.action = std::move(action);
        job.model_id = std::move(model_id);
        job.status = std::move(status);
        job.created_ms = now_ms;
        job.result_json = std::move(result_json);
        if (jobs_.size() >= max_jobs_) jobs_.pop_front();
        jobs_.push_back(job);
    }
    return serve::UiBody{202, job_to_json(job)};
}

serve::UiBody AdvisorJobStore::list_jobs() const {
    std::lock_guard<std::mutex> lk(mu_);
    std::string out = "{\"jobs\":[";
    for (size_t i = 0; i < jobs_.size(); ++i) {
        if (i) out += ',';
        out += job_to_json(jobs_[i]);
    }
    out += "]}";
    return serve::UiBody{200, std::move(out)};
}

serve::UiBody AdvisorJobStore::get_job(std::string_view id) const {
    std::lock_guard<std::mutex> lk(mu_);
    for (const auto& j : jobs_) {
        if (j.id == id) return serve::UiBody{200, job_to_json(j)};
    }
    return error_body(404, "advisor job not found", "not_found");
}

serve::UiBody AdvisorJobStore::delete_job(std::string_view id) {
    std::lock_guard<std::mutex> lk(mu_);
    for (auto it = jobs_.begin(); it != jobs_.end(); ++it) {
        if (it->id == id) {
            AdvisorJob removed = std::move(*it);
            jobs_.erase(it);
            removed.status = "cancelled";
            std::string body = "{\"id\":" + json::quote(removed.id) + ",\"action\":" + json::quote(removed.action) +
                               ",\"model_id\":" + json::quote(removed.model_id) +
                               ",\"status\":\"cancelled\",\"deleted\":true}";
            return serve::UiBody{200, std::move(body)};
        }
    }
    return error_body(404, "advisor job not found", "not_found");
}

serve::UiHandler advisor_jobs_handler(std::string default_cards, std::shared_ptr<AdvisorJobStore> store) {
    if (!store) store = std::make_shared<AdvisorJobStore>(std::move(default_cards));
    return [store = std::move(store)](const serve::UiRequest& req) -> serve::UiBody {
        return store->handle(req);
    };
}

serve::UiHandler advisor_jobs_handler(std::string default_cards, MockAdvisorJobs mock) {
    auto store = std::make_shared<AdvisorJobStore>(std::move(default_cards), std::move(mock));
    return [store = std::move(store)](const serve::UiRequest& req) -> serve::UiBody {
        return store->handle(req);
    };
}

} // namespace vegajet::cli

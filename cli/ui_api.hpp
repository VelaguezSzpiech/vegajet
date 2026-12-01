// SPDX-License-Identifier: AGPL-3.0-only
// VJ-215 step 3: JSON bodies for the web UI pages that need hardware/planner data (Rig, Plan, Advisor). The core
// server routes, authenticates and frames the requests; this file owns the data so vegajet_core stays free of a
// planner/hardware dependency (test targets that link vegajet_core must not pull vj_planner or vj_gpu_family).
#pragma once

#include "core/server.hpp"

#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

namespace vegajet::cli {

// GET /vj/v1/rig: `vegajet doctor --report` JSON for `sysfs_root` (gpusel::sysfs_root(): VJ_SYSFS_ROOT or "/"),
// with the served model id spliced in. Inventory only: no temperature, power or ECC telemetry.
serve::UiHandler rig_handler(std::string sysfs_root, std::string model_id);

// GET /vj/v1/plan?cards=SPEC: the CPU planner result for `model_path`'s GGUF metadata plus the metadata-only
// placement (no payload read, nothing probed). `model_path` empty (a --mock server): 404 "no model loaded".
// `default_cards` (and GET's optional `ctx`) fill a request that names neither.
serve::UiHandler plan_handler(std::string model_path, std::string model_id, std::string default_cards);

// POST /vj/v1/plan: the same object for an explicit {"cards","context","tp"} body. The core server parses and
// validates that body (unknown fields are a 400) and calls this handler only with checked values.
serve::PlanPostHandler plan_post_handler(std::string model_path, std::string model_id, std::string default_cards);

// GET /vj/v1/advisor?cards=SPEC&ctx=N&limit=N: ranks the external VJ-214 catalog when configured
// (`catalog_path` or `VEGAJET_CATALOG_PATH`), falling back to the built-in reference catalog
// (planner/catalog.cpp) when unset or unreadable. Exposes `catalog_source` ("external" vs "builtin").
// Everything is an estimate: no download, no measurement, no provenance claim beyond optional manifest check.
serve::UiHandler advisor_handler(std::string default_cards, std::string catalog_path = {});

// VJ-215: Thread-safe bounded in-memory store for `/vj/v1/advisor/jobs` (POST/GET/list/DELETE).
struct AdvisorJob {
    std::string id;
    std::string action;     // "plan" | "pull" | "bench"
    std::string model_id;
    std::string status;     // "completed" | "queued" | "failed" | "cancelled"
    int64_t created_ms = 0;
    std::string result_json = "null"; // JSON value string ("null" or object)
};

class AdvisorJobStore {
public:
    explicit AdvisorJobStore(std::string default_cards, size_t max_jobs = 64);

    serve::UiBody handle(const serve::UiRequest& req);
    size_t size() const;

private:
    serve::UiBody create_job(std::string_view body);
    serve::UiBody list_jobs() const;
    serve::UiBody get_job(std::string_view id) const;
    serve::UiBody delete_job(std::string_view id);
    static std::string job_to_json(const AdvisorJob& j);

    std::string default_cards_;
    size_t max_jobs_ = 64;
    mutable std::mutex mu_;
    uint64_t next_seq_ = 1;
    std::deque<AdvisorJob> jobs_;
};

serve::UiHandler advisor_jobs_handler(std::string default_cards,
                                      std::shared_ptr<AdvisorJobStore> store = nullptr);

} // namespace vegajet::cli

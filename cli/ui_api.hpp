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
// `goal` (optional) filters the ranking by family (a substring match on the model id or family name, e.g.
// coding|chat|general|reasoning); an unknown goal is a 400 so a typo cannot silently widen the list.
// Everything is an estimate: no download, no measurement, no provenance claim beyond optional manifest check.
serve::UiHandler advisor_handler(std::string default_cards, std::string catalog_path = {});

// VJ-215: Thread-safe bounded in-memory store for `/vj/v1/advisor/jobs` (POST/GET/list/DELETE).
struct AdvisorJob {
    std::string id;
    std::string action;     // "plan" | "pull" | "bench"
    std::string model_id;
    // "served" (a pull finished: the file is here and verified) is the terminal success state.
    std::string status;     // "served" | "downloading" | "completed" | "queued" | "failed" | "cancelled"
    int64_t created_ms = 0;
    std::string result_json = "null"; // JSON value string ("null" or object)
};

// Where a --mock job store gets its models: "served" without any network or file write.
struct MockAdvisorJobs {
    std::string model_dir;          // where a pull would land (result only, nothing is written)
    std::string catalog_path;       // VJ-214 catalog file: fills the details when it names the artifact
};

class AdvisorJobStore {
public:
    explicit AdvisorJobStore(std::string default_cards, size_t max_jobs = 64);
    // --mock: a pull job reaches "served" without a network or a file write, so the CPU tests and a mock
    // server can show the whole download flow.
    AdvisorJobStore(std::string default_cards, MockAdvisorJobs mock, size_t max_jobs = 64);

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
    std::optional<MockAdvisorJobs> mock_;
    mutable std::mutex mu_;
    uint64_t next_seq_ = 1;
    std::deque<AdvisorJob> jobs_;
};

serve::UiHandler advisor_jobs_handler(std::string default_cards,
                                      std::shared_ptr<AdvisorJobStore> store = nullptr);
// --mock variant: pulls are simulated (no network, no cache write) and reach the "served" state.
serve::UiHandler advisor_jobs_handler(std::string default_cards, MockAdvisorJobs mock);

} // namespace vegajet::cli

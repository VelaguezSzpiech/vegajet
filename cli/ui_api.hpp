// SPDX-License-Identifier: AGPL-3.0-only
// VJ-215 step 3: JSON bodies for the web UI pages that need hardware/planner data (Rig, Plan, Advisor). The core
// server routes, authenticates and frames the requests; this file owns the data so vegajet_core stays free of a
// planner/hardware dependency (test targets that link vegajet_core must not pull vj_planner or vj_gpu_family).
#pragma once

#include "core/server.hpp"

#include <string>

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

// GET /vj/v1/advisor?cards=SPEC&ctx=N&limit=N: the built-in reference catalog (planner/catalog.cpp) ranked by the
// same CPU solver the Plan page uses. `default_cards` is the detected profile's spec, or the reference 3x MI50-32
// inventory when no gfx906 card is visible. Everything is an estimate: no download, no measurement, no provenance
// claim (the VJ-214 signed catalog is still the source for measured scores).
serve::UiHandler advisor_handler(std::string default_cards);

} // namespace vegajet::cli

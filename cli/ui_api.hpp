// SPDX-License-Identifier: AGPL-3.0-only
// VJ-215 step 3: JSON bodies for the web UI pages that need hardware/planner data (Rig, Plan). The core server
// routes, authenticates and frames the requests; this file owns the data so vegajet_core stays free of a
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
serve::UiHandler plan_handler(std::string model_path, std::string model_id);

} // namespace vegajet::cli

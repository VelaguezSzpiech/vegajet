// SPDX-License-Identifier: AGPL-3.0-only
// Automatic serve/bench defaults chosen from the detected GPU family profile, host RAM and the model's GGUF
// metadata through the reference planner. Explicit flags, then VEGAJET_* environment values, always win; the
// planner only fills the fields the user left open. The decision carries one "why" line per field so
// `vegajet plan` / `vegajet serve --dry-run` can show the reasoning instead of a bare number.
#pragma once
#include "core/hw_profile.hpp"
#include "vegajet/planner.hpp"

#include <cstdint>
#include <optional>
#include <string>

namespace vegajet::autodef {

enum class Mode { Serve, Bench };

struct Explicit {
    std::optional<uint32_t> tp, ctx, batch;
    std::optional<std::string> kv, spec;
};

struct Decision {
    uint32_t tp = 1, ctx = 8192, batch = 1;
    std::string kv = "f16", spec = "off";
    std::string why_tp, why_ctx, why_batch, why_kv, why_spec;
    bool any_auto = false;
};

// spec_acceptance_pct < 0 = not measured yet (speculation stays off until a bench reports >= 60%).
Decision pick(Mode mode, const hw::Profile& hw, double ram_gb, const planning::ModelBudget* model,
             const Explicit& explicit_values = {}, double spec_acceptance_pct = -1.0);

// Five aligned "field value -- why" lines, no trailing newline.
std::string format(const Decision& d);

// $HOME/.config/vegajet/hw_profile.json when it loads, else the read-only gpu_family probe. Empty profile
// plus `why` when no gfx906 card is visible; never opens a device.
hw::Profile detected_profile(std::string* why = nullptr);

// Resolve hardware profile with explicit pinning (--hw-profile / VEGAJET_HW_PROFILE).
// Sets *source_kind to "forced", "probed", or "default". When pinned and unreadable/invalid,
// bypasses probing and sets *ok = false (fail-closed).
hw::Profile resolve_profile(const std::string& forced_path, std::string* source_kind,
                            std::string* why = nullptr, bool* ok = nullptr);
double host_ram_gb();

} // namespace vegajet::autodef

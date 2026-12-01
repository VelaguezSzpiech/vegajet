// SPDX-License-Identifier: AGPL-3.0-only
// Where `vegajet serve --spec slimspec` gets its head file and loop policy.
//
// Precedence is flag > environment > config file, resolved per field, so an operator can
// pin a file in `vegajet.toml`, let a deployment override it with VJ_SLIMSPEC_WEIGHTS and
// still win on the command line with --spec-slimspec. The default stays off: nothing here
// enables a drafter unless `--spec slimspec` was selected and a weights file resolves.
#pragma once

#include "core/slim_drafter.hpp"

#include <cstdint>
#include <string>

namespace vegajet::draft {

// One source's values. An empty string means "not given at this layer".
struct SlimSpecChoice {
    std::string weights; // head sidecar path
    std::string mode;    // slim | slim_dspark | slim_dloop (empty = default)
};

struct SlimSpecLayers {
    SlimSpecChoice flag, env, file;
};

enum class SlimSpecSource : uint8_t { kNone = 0, kFlag = 1, kEnv = 2, kFile = 3 };
const char* slim_spec_source_name(SlimSpecSource);

struct SlimSpecConfig {
    bool enabled = false;
    std::string weights;
    HeadMode mode = HeadMode::kSlim;
    SlimSpecSource weights_source = SlimSpecSource::kNone;
    SlimSpecSource mode_source = SlimSpecSource::kNone;
};

// False with `error` set when a layer names an unknown mode, or when SlimSpec is selected
// without any weights file. Never throws; `out` is only meaningful when this returns true.
bool resolve_slim_spec(const SlimSpecLayers&, SlimSpecConfig& out, std::string* error = nullptr);

} // namespace vegajet::draft

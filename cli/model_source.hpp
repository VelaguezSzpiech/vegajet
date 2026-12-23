// SPDX-License-Identifier: AGPL-3.0-only
// Which container a path holds, and the summary a planner needs from it. Shared by `inspect` and `plan` so
// both agree on what they are reading; the detection is structural (what the path is), never a name match.
#pragma once

#include "core/rig_planner.hpp"
#include "core/vjpack_manifest.hpp"

#include <string>
#include <vector>

namespace vegajet::cli {

enum class ModelKind { Gguf, Safetensors, Pack };

const char* model_kind_name(ModelKind k);

// A directory with a pack manifest, a directory or file of safetensors shards, or anything else (a
// single-file container, which the existing readers then validate by magic).
ModelKind sniff_model(const std::string& path);

// Fills a planner summary from whichever container the path holds.
bool summarize_model(const std::string& path, rig::ModelSummary& out, std::string* err);

// A pack is already native: one entry per pattern, storage bytes as converted, no repack decisions.
bool summarize_pack(const vjpack::manifest::Manifest& m, rig::ModelSummary& out, std::string* err);

}  // namespace vegajet::cli

// SPDX-License-Identifier: AGPL-3.0-only
// Lowers a checkpoint or a converted pack into the planner's descriptor.
//
// Every field is evidence: a block's mixer is decided by the projections the block actually carries (a
// compressor means compressed-token attention, an indexer or a latent KV projection means latent attention,
// otherwise a plain grouped-query block), hyper-connections by the presence of a hyper-connection mapping,
// the output head's part count by the ranges table the head ships with. No architecture name is consulted, so
// a checkpoint this build has never seen lowers the same way as one it has.
#pragma once

#include "core/rig_planner.hpp"
#include "core/safetensors_reader.hpp"
#include "core/vjpack_manifest.hpp"
#include "ops/layer_plan.hpp"

#include <string>
#include <vector>

namespace vegajet::desc {

// The projections a block carries decide how it mixes across the sequence.
ops::MixerKind mixer_from_tensors(const std::vector<std::string>& block_tensors);

// The planner descriptor for a safetensors checkpoint (config sidecar + declared tensor names).
bool from_safetensors(const SafetensorsSet& s, ops::ModelDesc& out, std::string* err = nullptr);
// The planner descriptor for a converted pack, from the structure its manifest recorded.
bool from_manifest(const vjpack::manifest::Manifest& m, ops::ModelDesc& out, std::string* err = nullptr);

}  // namespace vegajet::desc

// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "vegajet/planner.hpp"
namespace vegajet::pack {
// VJ-201 schema contract only: no reader/writer implemented here.
struct RankBlob {
    std::string card_unique_id, isa, filename;
    uint64_t bytes = 0;
};
struct PackFormat {
    uint32_t schema = 1;
    std::string gguf_sha256, plan_hash, vegajet_version;
    std::vector<RankBlob> ranks; // rank order, identity attached to each blob
    std::vector<planning::TensorPlacement> tensors;
};
constexpr uint64_t kBlobAlignment = 2ull << 20;
constexpr uint64_t kUploadChunk = 4ull << 20;
} // namespace vegajet::pack

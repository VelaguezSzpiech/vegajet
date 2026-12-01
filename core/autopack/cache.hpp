// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "core/gguf_reader.hpp"
#include "core/hw_profile.hpp"
#include <string>
#include <vector>

namespace vegajet::pack::cache {
// CPU cache envelope, not the PackFormat materialization/serve ABI.
constexpr uint32_t kVersion = 2;
constexpr uint32_t kPlannerVersion = 20001;
constexpr uint64_t kAlignment = 2ull << 20;
constexpr uint64_t kMaxFileBytes = 256ull << 20;
struct Identity {
    std::string model_hash, hardware_hash, plan_json;
    uint32_t planner_version = kPlannerVersion;
    std::string placement_hash = {}; // empty only for envelopes without placement
};
struct Shard {
    std::string card_digest, isa;
    std::vector<uint8_t> bytes;
};
struct Pack {
    Identity identity;
    std::vector<Shard> ranks;
    // Canonical metadata placement, not weight blobs or an executable serving ABI.
    std::string placement_json = "{}";
};
enum class Lookup { Hit, Miss, Stale, Corrupt, IoError };
std::string digest(const std::string& bytes);
// Hashes every raw metadata/table byte, including skipped tokenizer arrays; no weights.
// This is NOT a full model content digest; payload-only changes are not detected.
std::string model_identity(const GgufFile& file);
// Includes ordered cards and links; excludes paths, timestamps and presentation labels.
std::string hardware_identity(const hw::Profile& profile);
std::string key(const Identity& identity);
// Explicit override > VEGAJET_CACHE_DIR > XDG_CACHE_HOME > HOME/.cache; throws if absent.
std::string directory(const std::string& override_dir = {});
std::string path(const Identity&, const std::string& override_dir = {});
// Bounded in-memory CPU envelope. Large streaming weight packs are a future backend.
// Throws core/vj_error.hpp Error on invalid input or I/O; no partial publication.
void write(const std::string& path, const Pack& pack);
Lookup read(const std::string& path, const Identity& expected, Pack& out, std::string& why);
// CPU inspection only: validates the envelope without authorizing any hardware/plan.
// A materializer must additionally compare model_identity before touching weights.
Lookup inspect(const std::string& path, Pack& out, std::string& why);
// Performs identical validation without returning shard ownership.
Lookup validate(const std::string& path, const Identity& expected, std::string& why);
} // namespace vegajet::pack::cache

// SPDX-License-Identifier: AGPL-3.0-only
// Zero-payload reader for the Hugging Face safetensors container, its multi-shard index and its config
// sidecar.
//
// The container is a 8-byte little-endian header length followed by a JSON object of one entry per tensor
// ({"dtype":..,"shape":[..],"data_offsets":[begin,end]}); payloads follow contiguously and are never read
// here. Everything this reader exposes is either declared by the container or inferred from declared
// geometry, so a checkpoint is described without materialising a byte of it - a 300 GiB shard set costs a
// few MB of heap.
//
// Two things are deliberately generic:
//   * a dtype is mapped to a ggml type id only when this build models that storage format, and the id is
//     used for bit-per-weight accounting; an unmapped dtype keeps its declared byte count instead;
//   * blockwise quantisation geometry comes from the config's own declaration when present and is
//     otherwise inferred from the weight/scale shape ratio, so no checkpoint layout is hardcoded.
#pragma once

#include "core/json_lite.hpp"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace vegajet {

inline constexpr uint32_t kUnknownDiskType = 0xFFFFFFFFu;

// One tensor as the container declares it. `n_bytes` is the declared storage size, which is authoritative
// even for a dtype this build cannot decode.
struct StTensor {
    std::string name;
    std::string dtype;
    uint32_t n_dims = 0;
    uint64_t ne[4] = {1, 1, 1, 1};
    uint64_t offset = 0;  // absolute file offset of the payload
    uint64_t n_bytes = 0;
    uint32_t shard = 0;
    uint32_t disk_type = kUnknownDiskType;  // ggml id, or kUnknownDiskType
    uint64_t n_elems() const;
    uint32_t elem_bytes() const;  // 0 when the dtype is not a fixed-width scalar
};

// Declared blockwise-quantisation geometry (one scale element per `block` weights).
struct BlockQuant {
    bool present = false;
    bool declared = false;    // geometry came from the config, not from a shape ratio
    std::string fmt;          // e.g. "e4m3"
    std::string scale_fmt;    // e.g. "ue8m0"
    uint64_t block[2] = {0, 0};  // weights per scale element: rows, cols
};

class SafetensorsSet {
public:
    ~SafetensorsSet();
    SafetensorsSet() = default;
    SafetensorsSet(const SafetensorsSet&) = delete;
    SafetensorsSet& operator=(const SafetensorsSet&) = delete;

    // Accepts a shard file, the index file, or the directory that holds them.
    bool open(const std::string& path);
    // Strict directory scan: never let an index hide a replacement or a duplicate key.
    bool open_overlay_dir(const std::string& path);
    // Strict single-file overlay; no index or config discovery. Require dense payload coverage.
    bool open_overlay_file(const std::string& path, uint64_t& file_size);

    const std::string& error() const { return err_; }
    const std::string& root() const { return root_; }
    const std::vector<std::string>& shards() const { return shard_paths_; }
    const std::vector<StTensor>& tensors() const { return tensors_; }
    const StTensor* tensor(const std::string& name) const;

    // The scale companion of a weight tensor, or nullptr. The suffixes are probed in a fixed documented
    // order because checkpoints disagree on the name.
    const StTensor* scale_of(const std::string& weight, bool* ambiguous = nullptr) const;

    const BlockQuant& block_quant() const { return bq_; }
    // Block geometry implied by a weight/scale pair. False when the ratio is not exact.
    static bool infer_block(const StTensor& weight, const StTensor& scale, uint64_t block[2]);

    // Sidecar config, or nullptr when the checkpoint ships none.
    const json::Value* config() const { return has_config_ ? &cfg_ : nullptr; }
    // Look up a key with the same top-level/text_config precedence as the typed readers.
    const json::Value* config_value(const std::string& key) const;
    // Typed convenience reads. Reject fractional/out-of-int64 entries without returning a partial array.
    bool config_num(const std::string& key, double& out) const;
    bool config_int_array(const std::string& key, std::vector<int64_t>& out) const;

    bool read(const StTensor& t, void* dst) const;
    bool read_range(const StTensor& t, uint64_t byte_offset, void* dst, uint64_t n) const;

    // File name of a shard, as the index or the directory listing spelled it.
    const std::string& shard_name(uint32_t i) const;

private:
    bool discover_shards(const std::string& path, bool overlay = false);
    bool load_shard(uint32_t index, bool strict = false, uint64_t* overlay_size = nullptr);
    bool read_config();

    std::string root_, err_;
    std::vector<std::string> shard_paths_;
    std::vector<int> fds_;
    std::vector<StTensor> tensors_;
    std::unordered_map<std::string, size_t> by_name_;
    BlockQuant bq_;
    json::Value cfg_;
    bool has_config_ = false;
};

}  // namespace vegajet

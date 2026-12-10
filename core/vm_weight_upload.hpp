// SPDX-License-Identifier: AGPL-3.0-only
// Weight images for the universal VM engine: disk rows of a GGUF tensor -> the device bytes of its settled native
// format, exactly as the repacker produces them, planes concatenated in a fixed order:
//   VJ_Q8_DP4A   qs (int8 [rows*cols]) | ds (fp16 [rows*cols/32])
//   VJ_Q4_DOT8   qs (u32 [rows*cols/8]) | ds (fp16)
//   VJ_Q4_A8     qs (strided bytes)     | dm (u32)
//   VJ_Q3/Q2_DOT8 qs (u32, incl. guard) | dm (u32)
//   VJ_IQ_PACKED scale | sign | index planes for IQ sources (repack_to_vj_iq, lossless); other sources are
//                streamed as stored (the format is "the disk blocks", which is why it is lossless)
//   vectors / non-projection tensors: FP32 (decoded rows; F32 sources copied as stored)
// plane_off[i] is the byte offset of plane i inside the image; the engine binds plane 0 to a GEMV's weight pointer
// and plane 1 to its scale pointer.
//
// WeightStreamer reads each tensor's rank rows through core/host_tiering's StreamReader (io_uring + O_DIRECT,
// preadv fallback) and hands the image to the caller in 4 MiB chunks out of two alternating staging buffers, so
// the next chunk is filled while the previous one is being uploaded.
#pragma once

#include "core/gguf_reader.hpp"
#include "core/quant_repacker.hpp"

#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <thread>
#include <string>
#include <vector>

namespace vegajet::vmengine {

constexpr uint64_t kStagingChunk = 4ull << 20;

struct TensorImage {
    std::vector<uint8_t> bytes;
    std::vector<uint64_t> plane_off;
};

// rows x cols of `disk_type` at `src` (whole disk rows) -> device image. projection = false: FP32 vector image.
// Optional diag_gamma folds W_tilde = W * diag(gamma) losslessly into the decoded FP32 rows prior to native repacking.
bool device_image(quant::NativeFormat fmt, uint32_t disk_type, const uint8_t* src, uint64_t rows, uint64_t cols,
                  bool projection, TensorImage* out, std::string* why, const float* diag_gamma = nullptr,
                  uint64_t diag_gamma_len = 0, uint64_t diag_gamma_off = 0);

// Bytes of one disk row (0: unsupported type or unaligned).
uint64_t disk_row_bytes(uint32_t disk_type, uint64_t cols);
// K slice [c0, c1) of a `cols`-wide row for a `fmt` image built from `disk_type` rows: nonempty, inside the row and
// on whole quant::native_k_unit boundaries (the planner cuts on the same unit). [0, 0) means "no slice".
bool k_slice_ok(quant::NativeFormat fmt, uint32_t disk_type, uint64_t cols, uint64_t c0, uint64_t c1, std::string* why);

struct StreamStats {
    uint64_t tensors = 0, image_bytes = 0, disk_bytes = 0, chunks = 0, staging_swaps = 0;
    double expert_seconds = 0;  // wall time spent inside image_experts (routed-expert repacks)
    std::string reader;         // StreamReader backend of the last shard read
};

class WeightStreamer {
public:
    // Opens the split set of `artifact` (tensor infos + every shard's data offset).
    bool open(const std::string& artifact, std::string* why);
    const GgufTensorInfo* find(const std::string& name) const;
    // File and absolute byte offset of a tensor's payload (for host-mapped tables).
    bool locate(const std::string& name, std::string* path, uint64_t* offset) const;
    // Reads rows [r0, r1) of `name` (rows = all dims past the first, folded) and builds the image. Columns
    // [c0, c1) unless both are 0 (a reduction-dimension slice for a K-split projection): k_slice_ok() must hold;
    // whole disk blocks are compacted in place, other unit-aligned slices are cut from the decoded rows.
    bool image(const std::string& name, quant::NativeFormat fmt, bool projection, uint64_t r0, uint64_t r1,
               TensorImage* out, std::string* why, uint64_t c0 = 0, uint64_t c1 = 0,
               const float* diag_gamma = nullptr, uint64_t diag_gamma_len = 0);
    // Routed experts of a 3-D tensor [cols, per, experts]: the same per-expert images as calling image() on each
    // expert slice of rows [r0, r1) and concatenating them plane by plane, built in parallel with `threads`
    // workers (0 = hardware_concurrency, capped at 16). At most ~2x threads part images are alive at once.
    bool image_experts(const std::string& name, quant::NativeFormat fmt, uint64_t experts, uint64_t per, uint64_t r0,
                       uint64_t r1, TensorImage* out, std::string* why, unsigned threads = 0, uint64_t c0 = 0,
                       uint64_t c1 = 0, const float* diag_gamma = nullptr, uint64_t diag_gamma_len = 0);
    // Reads the whole payload of `name` into host memory with parallel large reads; until release_preload() (or the
    // next preload), image() / image_experts() of that tensor cut their rows from this copy instead of the disk, so a
    // tensor sliced for several ranks is read once.
    bool preload(const std::string& name, std::string* why);
    // Starts reading `name` in the background into the second buffer; the next preload(name) waits for it and swaps
    // it in, so the disk read of tensor i+1 overlaps the repack and upload of tensor i.
    void prefetch(const std::string& name);
    void release_preload();
    WeightStreamer() = default;
    ~WeightStreamer();
    WeightStreamer(const WeightStreamer&) = delete;
    WeightStreamer& operator=(const WeightStreamer&) = delete;
    // Delivers `img` in kStagingChunk pieces through two alternating staging buffers.
    bool stage(const TensorImage& img, const std::function<bool(uint64_t off, const void* p, size_t n)>& put,
               std::string* why);
    const StreamStats& stats() const { return st_; }

private:
    GgufFile file_;
    std::vector<std::string> shard_path_;
    std::vector<uint64_t> shard_data_;
    std::map<std::string, size_t> idx_;
    std::unique_ptr<uint8_t, void (*)(void*)> staging_{nullptr, nullptr};
    struct Buffer {
        std::unique_ptr<uint8_t, void (*)(void*)> p{nullptr, std::free};
        uint64_t cap = 0;
    };
    bool read_whole(const std::string& name, Buffer& into, uint64_t* bytes, std::string* why);
    Buffer front_, back_;  // front_ = the preloaded tensor, back_ = the prefetch target
    std::string pre_name_;
    uint64_t pre_bytes_ = 0;
    std::thread pf_thread_;
    std::string pf_name_, pf_err_;
    uint64_t pf_bytes_ = 0;
    bool pf_ok_ = false;
    StreamStats st_;
    mutable std::mutex st_mu_;  // stats are updated from several worker threads by image_experts
};

}  // namespace vegajet::vmengine

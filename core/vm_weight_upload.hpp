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
#include "core/vjpack_manifest.hpp"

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
                  uint64_t diag_gamma_len = 0, uint64_t diag_gamma_off = 0,
                  const size_t* src_bytes = nullptr);  // null: caller guarantees the full extent; it cannot be inferred

// Bytes of one disk row (0: unsupported type or unaligned).
uint64_t disk_row_bytes(uint32_t disk_type, uint64_t cols);
// K slice [c0, c1) of a `cols`-wide row for a `fmt` image built from `disk_type` rows: nonempty, inside the row and
// on whole quant::native_k_unit boundaries (the planner cuts on the same unit). [0, 0) means "no slice".
bool k_slice_ok(quant::NativeFormat fmt, uint32_t disk_type, uint64_t cols, uint64_t c0, uint64_t c1, std::string* why);

// Exact packed bytes of one full or rank-local projection, including s_row; zero on invalid geometry.
uint64_t fitq_image_bytes(uint32_t format, uint64_t rows, uint64_t cols);

struct StreamStats {
    uint64_t tensors = 0, image_bytes = 0, disk_bytes = 0, chunks = 0, staging_swaps = 0;
    double expert_seconds = 0;  // wall time spent inside image_experts (routed-expert repacks)
    std::string reader;         // StreamReader backend of the last shard read
};

class WeightStreamer {
public:
    // Opens the split set of `artifact` (tensor infos + every shard's data offset). An artifact that is a converted
    // pack directory is served through open_pack instead, so one seam covers both containers.
    bool open(const std::string& artifact, std::string* why);
    // Opens a converted pack (`pack.json` + `pack.idx` + payload shards): every tensor's byte range and settled
    // native geometry come from the index, so a tensor is located instead of decoded. Verbatim tensors keep the
    // ordinary disk path; a sub-4-bit tensor is served by pack_sub4_image (its planes are already the layout the
    // kernels bind).
    bool open_pack(const std::string& dir, std::string* why);
    bool pack_mode() const { return pack_mode_; }
    const std::map<int, uint32_t>& fitq_layers() const { return fitq_layers_; }
    bool fitq_signed() const { return fitq_signed_; }
    bool fitq_bank(const std::string& alias, uint64_t experts, uint64_t r0, uint64_t r1,
                   uint64_t c0, uint64_t c1, TensorImage* out, std::string* why);
    // VJ_DS41_Q2_ROUTED_OVERLAY: the expert count of a signed FITQ bank alias and a fingerprint of its
    // source records, in bank order: every expert's index entry (name, offset, bytes, geometry, format)
    // and, with `content`, the record's own bytes at its end (last H128 ring + all s_row scales, one
    // small read per expert, source overrides honoured), so a re-converted or re-calibrated pack with
    // the same layout does not match. Without `content` only the index is hashed (no payload I/O).
    bool fitq_bank_source(const std::string& alias, uint64_t* experts, uint64_t* fingerprint, bool content,
                          std::string* why = nullptr);
    // Opt-in VJ_DS41_MOE_EP3=1: upload only experts [e0, e0 + count) with unsharded full I.
    bool fitq_bank_ep3(const std::string& alias, uint64_t e0, uint64_t count, uint64_t total,
                       TensorImage* out, std::string* why);
    // One named expert, not a concatenated blk alias. Down K-shards retain ALL row scales.
    bool fitq_image(const std::string& name, uint64_t r0, uint64_t r1, uint64_t c0, uint64_t c1,
                    TensorImage* out, float* unit, std::string* why);
    // A converted pack tensor is read straight from its payload range, so it is never preloaded into a host buffer:
    // its bytes are already the layout the binder wants, and a GGUF-shaped whole-tensor read has no row geometry for
    // them. False outside pack mode, and for a pack's verbatim tensors (those keep the ordinary read path).
    bool pack_converted(const std::string& name) const;

    // The format a converted pack tensor's planes are stored in, as the packer recorded it. False when the name has
    // no converted entry (outside pack mode, or a verbatim tensor, which keeps its source dtype).
    bool pack_format(const std::string& name, quant::NativeFormat* fmt) const;
    const vjpack::manifest::IndexEntry* pack_entry(const std::string& name) const;
    // HF-name companion of a pack FP8-block tensor (its UE8M0 scale grid), resolved through any blk.<N>.<role> alias.
    bool pack_scale_name(const std::string& name, std::string* scale_name) const;
    const vjpack::manifest::Index& pack_index() const { return pack_index_; }
    // Whole checkpoint bytes served instead of the pack's (possibly truncated) range, keyed by HF or blk.<N>.<role> name.
    void set_source_override(const std::string& name, std::vector<uint8_t> bytes);
    void add_source_override(const std::string& name, std::vector<uint8_t> bytes) { set_source_override(name, std::move(bytes)); }
    void set_source_overrides(const std::vector<std::pair<std::string, std::vector<uint8_t>>>& all);
    void clear_source_overrides();
    const GgufTensorInfo* find(const std::string& name) const;
    // File and absolute byte offset of a tensor's payload (for host-mapped tables).
    bool locate(const std::string& name, std::string* path, uint64_t* offset) const;
    // Reads rows [r0, r1) of `name` (rows = all dims past the first, folded) and builds the image. Columns
    // [c0, c1) unless both are 0 (a reduction-dimension slice for a K-split projection): k_slice_ok() must hold;
    // whole disk blocks are compacted in place, other unit-aligned slices are cut from the decoded rows.
    bool image(const std::string& name, quant::NativeFormat fmt, bool projection, uint64_t r0, uint64_t r1,
               TensorImage* out, std::string* why, uint64_t c0 = 0, uint64_t c1 = 0,
               const float* diag_gamma = nullptr, uint64_t diag_gamma_len = 0);
    // Rows [r0, r1) of `name` exactly as stored on disk (one plane, no decode or repack): the LatentAttention Q8_0
    // value operand, decoded at use by the kernel.
    // `len` bytes at `byte_off` inside tensor `name`'s payload, whatever its dtype (the O_DIRECT alignment is handled here).
    bool read_range(const std::string& name, uint64_t byte_off, uint64_t len, std::vector<uint8_t>* out, std::string* why);
    // Rows [r0, r1) of a block-scaled FP8 (E4M3 + UE8M0 grid) projection as a bf16 [r1 - r0][cols] image (plane 0): the
    // grouped output projection reads bf16, not the FP8 -> Q8 trunk repack. `scale_name` is the grid tensor
    // [ceil(rows / br)][ceil(cols / bc)]; a pack serves both from its verbatim payload ranges.
    bool fp8_block_bf16(const std::string& name, const std::string& scale_name, uint64_t br, uint64_t bc, uint64_t r0,
                        uint64_t r1, TensorImage* out, std::string* why);
    // The whole FP8-block tensor verbatim: E4M3 codes [rows][cols] ++ UE8M0 grid [ceil(rows/br)][ceil(cols/bc)] in one plane
    // (the native grouped wo_a image, half the bf16 one). Whole tensor only (r0 == 0, r1 == rows); refuses a non-finite scale.
    bool fp8_block_native(const std::string& name, const std::string& scale_name, uint64_t br, uint64_t bc, uint64_t r0,
                          uint64_t r1, TensorImage* out, std::string* why);
    // VJ_DS41_WOA_W4=1: the same FP8-block rows [r0, r1) (whole tensor or whole 32-row strips) dequantised exactly to
    // FP32 and transcoded to the native VJ_Q4_DOT8 two-plane image: nibble words [rows][cols/2] then FP16 group-32
    // scales [rows][cols/32] (plane_off = {0, rows * cols / 2}). Refuses a non-finite UE8M0 scale or off-block row range.
    bool fp8_block_w4(const std::string& name, const std::string& scale_name, uint64_t br, uint64_t bc, uint64_t r0,
                      uint64_t r1, TensorImage* out, std::string* why);
    // VJ_DS41_DSPARK_HEAD_Q2=1: build the zero-LUT VJ_Q2_DOT8 (group 64, no FWHT) planar image for rows [r0, r1)
    // of `name` (the global output head): code plane [rows][cols/32][2 u32] ++ 16 zero guard bytes then metadata
    // plane [rows][cols/64][1 u32]. Works from a converted pack (Q2 passthrough; Q4/Q3/Q8 transcoded through a
    // streaming FP32 repack) or from any verbatim disk tensor with a CPU decoder. Never touches the source image.
    bool q2_head_image(const std::string& name, uint64_t r0, uint64_t r1, TensorImage* out, std::string* why);
    // Rows [r0, r1) (columns [c0, c1), whole row when both 0) of an FP8-block projection dequantised exactly to FP32 and
    // packed into `fmt` (the trunk Q8 / W4 image). Same grid semantics as fp8_block_bf16.
    bool fp8_block_image(const std::string& name, const std::string& scale_name, uint64_t br, uint64_t bc,
                         quant::NativeFormat fmt, uint64_t r0, uint64_t r1, uint64_t c0, uint64_t c1, TensorImage* out,
                         std::string* why, const float* diag_gamma = nullptr, uint64_t diag_gamma_len = 0);
    // Rows [r0, r1) of `name` exactly as stored on disk (one plane, no decode or repack): the LatentAttention Q8_0
    // value operand, decoded at use by the kernel.
    bool stored_rows(const std::string& name, uint64_t r0, uint64_t r1, TensorImage* out, std::string* why);
    // Routed experts of a 3-D tensor [cols, per, experts]: the same per-expert images as calling image() on each
    // expert slice of rows [r0, r1) and concatenating them plane by plane, built in parallel with `threads`
    // workers (0 = hardware_concurrency, capped at 16). At most ~2x threads part images are alive at once.
    // q3_to_q2 takes a group-64 Q3 source format and converts each slab in place before assembling the Q2 bank.
    bool image_experts(const std::string& name, quant::NativeFormat fmt, uint64_t experts, uint64_t per, uint64_t r0,
                       uint64_t r1, TensorImage* out, std::string* why, unsigned threads = 0, uint64_t c0 = 0,
                       uint64_t c1 = 0, const float* diag_gamma = nullptr, uint64_t diag_gamma_len = 0,
                       bool q3_to_q2 = false);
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
    bool pack_mode_ = false;
    bool fitq_signed_ = false;
    std::map<int, uint32_t> fitq_layers_;
    vjpack::manifest::Index pack_index_;
    std::vector<GgufTensorInfo> pack_tensors_;  // one synthesized info per index entry (stable addresses)
    std::vector<std::string> pack_shard_path_;
    std::vector<uint64_t> pack_shard_base_;  // payload offset of every shard
    std::unique_ptr<uint8_t, void (*)(void*)> staging_{nullptr, nullptr};
    struct Buffer {
        std::unique_ptr<uint8_t, void (*)(void*)> p{nullptr, std::free};
        uint64_t cap = 0;
    };
    bool read_whole(const std::string& name, Buffer& into, uint64_t* bytes, std::string* why);
    struct PackAlias {
        enum class Kind : uint8_t { Single, Experts, Rows };
        Kind kind = Kind::Single;
        size_t entry = 0;                 // Single / Rows: pack_index_.entries index
        std::vector<size_t> experts;      // Experts: per-stored-expert entry indices, 0..n-1
        std::vector<uint64_t> rows;       // Rows: selected source row indices for each stored row (router pruning)
        uint64_t per = 0, cols = 0;       // Experts: rows per expert / columns
    };
    std::unordered_map<std::string, PackAlias> pack_alias_;
    std::unordered_map<std::string, std::vector<uint8_t>> overrides_;
    std::unordered_map<std::string, GgufTensorInfo> override_infos_;
    uint64_t pack_n_layer_ = 0;
    uint32_t pack_block_br_ = 0, pack_block_bc_ = 0;
    // Resolves a blk.<N>.<role> / global name to its pack entry: Single -> entry, Experts -> per-expert list.
    const PackAlias* find_alias(const std::string& name) const;
    const vjpack::manifest::IndexEntry* resolve_entry(const std::string& name) const;
    const std::vector<uint8_t>* override_bytes(const std::string& name) const;
    void rebuild_override_info(const std::string& canonical);
    bool pack_sub4_image(const std::string& name, const vjpack::manifest::IndexEntry& e, quant::NativeFormat fmt,
                         bool projection, uint64_t r0, uint64_t r1, TensorImage* out, std::string* why, uint64_t c0,
                         uint64_t c1);
    // Shard that holds the payload byte range [off, off+len) of the concatenated pack payload.
    bool pack_span(uint64_t off, uint64_t len, std::string* path, uint64_t* at, std::string* why) const;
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

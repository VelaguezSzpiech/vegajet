// vj_engram_iouring.hpp -- async O_DIRECT engram prefetcher for DeepSeek-V4.1-Flash Engram layers.
//
// WHAT THIS IS
//   The n-gram hash tables of the two engram layers (layer 1 and layer 14) live on NVMe as
//   ~202.8 GB of fp8 rows.  Every generated position needs 2 layers x 24 hash rows = 48 random
//   row fetches of 264 B each.  They are useless to the model until layer 1 starts, which is
//   after layer 0 has finished, so there is a GPU compute window to hide them in.  This header
//   turns those 48 lookups into one batched io_uring O_DIRECT submission, issued ahead of the
//   block loop, and hands back pointers to the rows in place (no copy, no staging memcpy).
//
// DESIGN NOTES
//   * No liburing dependency.  The kernel UAPI header <linux/io_uring.h> supplies the ABI and we
//     drive it with syscall(__NR_io_uring_{setup,enter,register}).  If VJ_HAVE_LIBURING is
//     defined at build time AND <liburing.h> exists the .cpp uses liburing instead; the choice is
//     reported by EngramStreamer::backend_name() and is purely mechanical.
//   * O_DIRECT + plain IORING_OP_READ into an aligned pool (one slot per read). Registered buffers and
//     IORING_OP_READ_FIXED are NOT used and not implemented: the Engram volume is ntfs3, where READ_FIXED
//     fails with -EFAULT on kernel 7.0.0-44 while O_DIRECT works.  Rows are fetched through their covering aligned
//     window, so a 264 B row costs one 512 B (or 4096 B) device read; the returned pointer is
//     payload-into-slot and the row may legally span the two halves of its window.
//   * Fallback: if io_uring is unavailable (ENOSYS, seccomp, io_uring_disabled), or the target
//     filesystem rejects O_DIRECT, the same API is served by a preadv thread pool.  The
//     benchmark binary measures both so the caller knows what it is paying.
//
// ON-DISK LAYOUTS (w19)
//   The checkpoint does NOT store 264-byte interleaved rows.  DeepSeek-V4.1-Flash-1214 keeps the
//   fp8 payload and its E8M0 scales in two separate tensors per layer, so there are two layouts:
//
//   interleaved (single region, historical / repacked files)
//     row r at  data_offset + r*264,  bytes [0..255] = fp8, [256..263] = scales.
//     One read per row; needs a 203 GB repack of the real checkpoint to exist at all.
//
//   split tensor (two regions, what the real shards contain)
//     row r payload at  weight_offset + r*256   (F8_E4M3)
//     row r scales  at  scale_offset  + r*8     (F8_E8M0)
//     Two reads per row, each still O_DIRECT aligned, and the 264-byte entry is assembled in host
//     RAM.  Scale rows are 8 B, so 64 consecutive rows share one 512 B sector: adjacent scale
//     windows are coalesced into a single read, and the weight windows of 2 rows (512 B) or 16
//     rows (4096 B) are shared the same way.  Consumers still see 264-byte rows through
//     assemble_row_at()/row_assembled(); row_at() returns the fp8 payload half in this mode.
//
// TYPICAL USE (Genesis v2 decode step, M positions at once)
//
//   vj::HashTables tables;
//   tables.load("engram_hash_tables.bin", &err);
//
//   vj::EngramStreamer streamer;
//   // Real checkpoint: two tensors per layer, offsets straight out of the shard header
//   // (real_schema.json data_offsets + 8 + header_len).
//   streamer.open({ vj::TableSource::two_region("model-00047-of-00048.safetensors", 1,
//                                               /*weight*/ 0ull, /*scale*/ 98305579008ull,
//                                               384006168, /*header_len=*/656),
//                   vj::TableSource::two_region("model-00048-of-00048.safetensors", 14,
//                                               0ull, 98308270592ull, 384016682, 664) },
//                 tables, {}, &err);
//
//   // issue BEFORE the block loop: overlaps layer 0 + layers 2..13
//   uint64_t ticket;
//   streamer.prefetch(input_ids, /*n_pos=*/M, start_pos, /*token_mask=*/nullptr, &ticket, &err);
//
//   ... layer 0 compute ...
//   if (layer_id == 1) {
//     streamer.wait(ticket, &err);            // ~us if the window was long enough
//     for (size_t p = 0; p < M; ++p)
//       for (size_t c = 0; c < 24; ++c) {
//         const uint8_t* row; size_t len; int layer_slot;
//         streamer.row(ticket, p, /*layer_index=*/0, c, &row, &len);
//         gpu_upload(embed_row_dst(p, c), row, len);   // fp8 payload at row[0..255]
//       }
//   }
//   streamer.release(ticket);
//
//   // Split-tensor consumers that want the whole 264-byte entry instead:
//   uint8_t row264[264];
//   streamer.row_assembled(ticket, p, /*layer_slot=*/0, c, row264, sizeof(row264), &err);
//
// THREADING
//   One EngramStreamer per ring.  prefetch/wait/release must be called from the same thread as
//   open() (single-threaded producer); the pread fallback's worker threads are internal.

#ifndef VJ_ENGRAM_IOURING_HPP
#define VJ_ENGRAM_IOURING_HPP

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace vj {

inline constexpr size_t kMaxLayers = 4;     // .bin is fixed at 4 layer slots
inline constexpr size_t kMaxHashCols = 32;  // .bin is fixed at 32 columns per layer
inline constexpr size_t kMaxNgram = 8;

// ---------------------------------------------------------------------------- hash tables

// Loads engram_hash_tables.bin: compressed token map, per-(layer,column) bucket modulus and
// offset, per-(layer,lookback) hash multiplier.  Immutable after load() and safe to share
// read-only across threads.
class HashTables {
 public:
  HashTables() = default;
  ~HashTables();
  HashTables(const HashTables&) = delete;
  HashTables& operator=(const HashTables&) = delete;

  // Maps the file read-only.  Verifies magic/version/section CRCs and the structural
  // invariants the hashing depends on (col count, multiplier bound, bucket tiling).
  bool load(const std::string& path, std::string* err);

  bool loaded() const { return map_ != nullptr; }

  uint32_t n_layers() const { return n_layers_; }
  uint32_t n_hash_cols() const { return n_hash_cols_; }   // (max_ngram_size-1)*n_heads
  uint32_t max_ngram_size() const { return max_ngram_size_; }
  uint32_t n_heads() const { return n_heads_; }
  uint32_t head_dim() const { return head_dim_; }
  uint32_t tokenizer_vocab_size() const { return tokenizer_vocab_size_; }
  uint32_t engram_vocab_size() const { return engram_vocab_size_; }   // prime search origin
  uint32_t compressed_vocab_size() const { return compressed_vocab_size_; }
  uint32_t row_bytes() const { return row_bytes_; }        // 256 fp8 + 8 e8m0 scales = 264
  uint32_t emb_bytes() const { return emb_bytes_; }        // fp8 payload only = 256
  uint32_t pad_compressed_id() const { return pad_compressed_id_; }
  uint32_t layer_id(uint32_t li) const { return layer_ids_[li]; }
  uint32_t n_rows(uint32_t li) const { return num_embeddings_[li]; }
  uint32_t token_map_crc32() const { return crc32_; }

  // token -> compressed id.  Returns 0 for out-of-range ids (caller validates via size()).
  uint32_t token_map(uint32_t token_id) const {
    return token_id < tokenizer_vocab_size_ ? token_map_[token_id] : 0u;
  }
  uint64_t multiplier(uint32_t li, uint32_t lookback) const {
    return multipliers_[li * kMaxNgram + lookback];
  }
  uint32_t col_prime(uint32_t li, uint32_t col) const { return col_prime_[li * kMaxHashCols + col]; }
  uint32_t col_offset(uint32_t li, uint32_t col) const { return col_offset_[li * kMaxHashCols + col]; }

 private:
  void* map_ = nullptr;
  size_t map_bytes_ = 0;
  const uint32_t* token_map_ = nullptr;
  const uint32_t* col_prime_ = nullptr;
  const uint32_t* col_offset_ = nullptr;
  const uint64_t* multipliers_ = nullptr;
  uint32_t n_layers_ = 0, n_hash_cols_ = 0, max_ngram_size_ = 0, n_heads_ = 0, head_dim_ = 0;
  uint32_t tokenizer_vocab_size_ = 0, compressed_vocab_size_ = 0, pad_compressed_id_ = 0;
  uint32_t engram_vocab_size_ = 0;
  uint32_t row_bytes_ = 0, emb_bytes_ = 0, crc32_ = 0;
  uint32_t layer_ids_[kMaxLayers] = {};
  uint32_t num_embeddings_[kMaxLayers] = {};
};

// --------------------------------------------------------------- hash planner (the math port)

// Bit-exact C++ port of inference/engram.py:NgramHashState.forward.  Holds the compressed-id
// history cache across the prefill/decode split, exactly like the torch module does, so ids
// computed here are identical to the reference implementation's (verified by
// tools/verify_hash_parity.sh against int64 tensors produced by the real module).
class HashPlanner {
 public:
  static constexpr int32_t kDead = -1;

  // max_seq_len must cover the longest sequence the caller will hash.
  bool init(const HashTables& tables, size_t max_seq_len, std::string* err);

  // Forget all history (new request).  Keeps the allocation.
  void reset() {
    for (auto& v : cache_) v = 0;
    have_ = 0;
  }

  // Compute hash ids for n_pos positions starting at start_pos.
  //   input_ids  [n_pos]           raw tokenizer ids
  //   token_mask [n_pos] or null,  0 = position takes no part in an n-gram (image spans)
  //   out_ids    [n_pos][n_layers][n_hash_cols] row indices into each layer's table
  // Positions must be fed in non-decreasing start_pos order (decode order); the cache is
  // written for [start_pos, start_pos+n_pos) as the reference implementation does.
  void plan(const uint32_t* input_ids, size_t n_pos, size_t start_pos, const uint8_t* token_mask,
            uint32_t* out_ids);

  // Writes the compressed-id history of [start_pos, start_pos+n_pos) WITHOUT computing ids.  Used after a
  // prefix-KV-cache restore: the KV of those positions came from the cache, but the n-gram lookback of the
  // first re-planned position must still see their tokens (otherwise it reads whatever an earlier,
  // unrelated request left at those positions and the Engram rows diverge from an uncached run).
  void seed(const uint32_t* input_ids, size_t n_pos, size_t start_pos, const uint8_t* token_mask);

  size_t max_seq_len() const { return cache_.size(); }

  // Tree verify: packed ancestor masks (legacy or triangular, see ops/kernels/vj_ds41_verify_tree.hpp).
  // Row i sits at start_pos + depth(i); its n-gram
  // lookback walks its own ancestors, then the committed history. Only the root (row 0, always committed) is
  // written to the positional cache; seed() the accepted path at start_pos + 1 after acceptance.
  void plan_tree(const uint32_t* input_ids, size_t n_rows, size_t start_pos, uint64_t anc, uint32_t* out_ids);

 private:
  const HashTables* t_ = nullptr;
  std::vector<int32_t> cache_;
  size_t have_ = 0;
};

// ------------------------------------------------------------------------- streamer

// One engram layer table inside a (sharded) safetensors file.
//
// Two layouts are supported, and the streamer picks per source:
//   * interleaved (two_region == false): rows of row_bytes (264) at data_offset.  This is a
//     *repacked* file; the real checkpoint does not contain one.
//   * split tensor (two_region == true): the fp8 payload tensor and the E8M0 scale tensor that the
//     real shard actually holds, addressed independently.  Nothing is rewritten; the 256 B payload
//     and the 8 B scales are read with two aligned O_DIRECT reads and stitched in host RAM.
struct TableSource {
  std::string path;        // shard path
  uint32_t layer_id = 0;   // model layer id (1 or 14)
  uint64_t data_offset = 0;  // absolute byte offset of row 0 (interleaved layout only)
  uint64_t n_rows = 0;
  uint64_t row_bytes = 264;  // 4-bit repacked tables: 136
  bool packed4 = false;      // informational; the streamer is layout-agnostic

  // ---- [w19] split-tensor layout (DeepSeek-V4.1-Flash-1214 on-disk reality)
  bool two_region = false;
  uint64_t weight_offset = 0;       // absolute file offset of weight row 0
  uint64_t scale_offset = 0;        // absolute file offset of scale row 0
  uint32_t weight_row_bytes = 256;  // F8_E4M3 payload
  uint32_t scale_row_bytes = 8;     // F8_E8M0 scales

  // Builds a split-tensor source from a safetensors shard: the header's data_offsets are relative
  // to the end of the header, so the file offset is 8 + header_len + data_offset.
  static TableSource two_region_from_safetensors(const std::string& shard_path, uint32_t layer_id,
                                                 uint64_t weight_data_off, uint64_t scale_data_off,
                                                 uint64_t n_rows, uint64_t header_len,
                                                 uint64_t row_bytes_ = 264);
};

// Decodes `dim` elements from one assembled row: [0, dim) is the E4M3 payload and
// [dim, dim + ceil(dim / block)) the E8M0 block scales. Each element is
//     bf16_rne(float(e4m3_payload) * 2^(e8m0_scale - 127))
// matching the reference lookup dequantisation bit for bit (NaN -> bf16 0xffff, inf preserved).
// Returns false on null operands, zero geometry or a row shorter than the payload + scales.
bool decode_row_bf16(const uint8_t* row, size_t row_bytes, uint16_t* out, size_t dim,
                     uint32_t block = 32);

struct StreamStats {
  uint64_t batches = 0;         // prefetch() calls
  uint64_t reads = 0;           // individual row reads issued
  uint64_t bytes_requested = 0; // sum of aligned window lengths
  uint64_t bytes_payload = 0;   // sum of row_bytes (what the model actually consumes)
  uint64_t submits = 0;         // io_uring_enter / worker dispatches
  uint64_t waves = 0;           // submit/wait rounds inside one batch
  double submit_us = 0, wait_us = 0, total_us = 0;  // cumulative
  double last_total_us = 0;     // most recent batch, end to end
  double last_wait_us = 0;
  uint64_t max_batch_reads = 0;
  uint64_t completions = 0;      // completions reaped
  uint64_t stale_completions = 0;  // completions for a released ticket (should stay 0)
  uint64_t io_errors = 0;        // failed or short reads: the batch must be treated as failed
  int32_t first_error = 0;       // negative errno of the first failure
  uint64_t eof_short_reads = 0;  // aligned window tail past EOF; the payload was still complete
  // [w19] split-tensor mode: the batch is split into payload reads and scale reads.
  uint64_t weight_reads = 0;     // payload-region reads issued
  uint64_t scale_reads = 0;      // scale-region reads issued
  uint64_t scale_sector_hits = 0;  // scale rows served from a sector already being read
  uint64_t weight_window_hits = 0; // payload rows served from a window already being read
};

class EngramStreamer {
 public:
  enum class Backend { Auto, IoUring, Pread };

  struct Config {
    Backend backend = Backend::Auto;
    size_t queue_depth = 512;     // slots in the pool; also the ring size request
    size_t align = 0;             // 0 = probe (4096 then 512); else force e.g. 512
    bool direct_io = true;        // false = buffered (for filesystems without O_DIRECT)
    bool kernel_side_poll = false;   // IORING_SETUP_SQPOLL (needs privileges; off by default)
    size_t pread_threads = 8;     // fallback only
    // Only for benchmarks / synthetic row stores: let TableSource::n_rows disagree with the row
    // count baked into the .bin.  The layer_id check is still enforced.
    bool allow_row_count_mismatch = false;
    bool verbose = false;
    bool sort_by_lba = true;      // [w9] prefetch_rows(): ascending (file, offset) submission + window sharing
    // [w19] alignment for the split-tensor scale region.  8 B rows pack 64 to a 512 B sector and 512
    // to a 4096 B one, so this granule decides the scale-side read count and read amplification; 0 =
    // the payload alignment.  Probed against a buffered reference read at open(); if the
    // device/filesystem refuses it the open falls back to Config::align.
    size_t scale_align = 512;
  };

  EngramStreamer();
  ~EngramStreamer();
  EngramStreamer(const EngramStreamer&) = delete;
  EngramStreamer& operator=(const EngramStreamer&) = delete;

  bool open(const std::vector<TableSource>& sources, const HashTables& tables, const Config& cfg,
            std::string* err);
  void close();
  bool is_open() const;

  // Fire-and-forget prefetch of one batch of positions.  Returns a ticket to be passed to
  // wait()/row()/release().  Submission is non-blocking; nothing is waited for here.
  bool prefetch(const uint32_t* input_ids, size_t n_pos, size_t start_pos,
                const uint8_t* token_mask, uint64_t* ticket, std::string* err);

  // Update this streamer's position-addressed planner without submitting I/O. The returned row IDs
  // are valid until the next planning call; T0 and the streamer can use one history across route changes.
  const uint32_t* plan_ids(const uint32_t* input_ids, size_t n_pos, size_t start_pos,
                          const uint8_t* token_mask, std::string* err);
  // Seeds the planner history for [start_pos, start_pos+n_pos) without planning or I/O (prefix-cache restore).
  bool seed_history(const uint32_t* input_ids, size_t n_pos, size_t start_pos, std::string* err);
  // W88 tree verify: plan_ids for a token tree (HashPlanner::plan_tree; only the root row is cached).
  const uint32_t* plan_tree_ids(const uint32_t* input_ids, size_t n_rows, size_t start_pos, uint64_t anc,
                                std::string* err);

  // Same, but from already-computed hash ids instead of token ids:
  //   ids [n_pos][n_layers][n_hash_cols], i.e. exactly what batch_ids() returned for a ticket or
  //   what a hash cache holds.  Also the entry point benchmarks use to feed a synthetic id
  //   distribution through the real submit path.
  bool prefetch_ids(const uint32_t* ids, size_t n_pos, uint64_t* ticket, std::string* err);

  // [w9] Explicit-row batch (already deduplicated, cache hits removed by the caller).  Submitted in
  // ascending (file, window offset) order when Config::sort_by_lba.  Fetch payloads with row_at()
  // using the index of the key in this call.
  //
  // [w19] For a two_region source every key expands to a payload read AND a scale read.  Scale
  // windows are coalesced: 64 consecutive scale rows live in one 512 B sector, so all keys that
  // land in the same sector share one read (and `scale_sector_hits` counts them).
  struct RowKey {
    uint32_t layer_slot;  // index into the sources passed to open()
    uint32_t row_id;      // row index inside that table (already folded for synthetic test files)
  };
  bool prefetch_rows(const RowKey* keys, size_t n, uint64_t* ticket, std::string* err);
  // Key-ordered row pointer.  Single-region: the 264 B row.  Two-region: the 256 B payload half
  // (use row_at_split()/assemble_row_at() when the scales are needed too).
  bool row_at(uint64_t ticket, size_t i, const uint8_t** data, size_t* len) const;
  // Both halves of a two-region row (the scale half is null in single-region mode).
  bool row_at_split(uint64_t ticket, size_t i, const uint8_t** weight, size_t* weight_len,
                    const uint8_t** scale, size_t* scale_len) const;
  // Copies the (payload, scales) pair into dst as one contiguous row_bytes (264) entry.  This is
  // the assembly step; in single-region mode it is a single memcpy of the already-contiguous row.
  bool assemble_row_at(uint64_t ticket, size_t i, uint8_t* dst, size_t dst_bytes) const;

  // Block until every read of the batch has landed.  Idempotent.
  bool wait(uint64_t ticket, std::string* err);

  // Non-blocking: true when the batch is complete (drives the CQ without sleeping).
  bool ready(uint64_t ticket, std::string* err);

  // Row pointer for (position, layer slot, column).  Only valid after wait()/ready()==true and
  // before release().  len is the payload length (row_bytes, or emb_bytes if payload_only).
  bool row(uint64_t ticket, size_t pos, size_t layer_slot, size_t col, const uint8_t** data,
           size_t* len, std::string* err) const;

  // Convenience: copy one position/layer's 24 rows into dst [n_hash_cols][row_bytes].
  bool copy_rows(uint64_t ticket, size_t pos, size_t layer_slot, uint8_t* dst,
                 size_t dst_stride) const;

  // [w19] Same indexing as row(), but always the full row_bytes entry, assembled in host RAM when
  // the source is a split tensor.  This is the drop-in for consumers that cannot take two pointers.
  bool row_assembled(uint64_t ticket, size_t pos, size_t layer_slot, size_t col, uint8_t* dst,
                     size_t dst_bytes, std::string* err) const;

  // Decodes one assembled row (payload followed by block scales) to dim BF16 values, bit-identical
  // to the checkpoint reference dequantisation (e4m3 code * 2^(e8m0 - 127), rounded to nearest even).
  bool row_bf16(uint64_t ticket, size_t pos, size_t layer_slot, size_t col, uint16_t* out,
                size_t dim, std::string* err) const;

  // Hash ids the batch was built from: [pos][layer_slot][col].
  const uint32_t* batch_ids(uint64_t ticket) const;

  void release(uint64_t ticket);

  // fetch = prefetch + wait + (caller reads rows) ; returns immediately-readable ticket.
  bool fetch(const uint32_t* input_ids, size_t n_pos, size_t start_pos,
             const uint8_t* token_mask, uint64_t* ticket, std::string* err);

  // Chosen I/O path, e.g. "io_uring(O_DIRECT,READ)|align=4096|slot=8192|direct=1|registered=0".
  bool io_path(std::string* out) const;

  const StreamStats& stats() const;
  void reset_stats();
  const char* backend_name() const;
  size_t align() const;
  size_t scale_align() const;
  size_t slot_bytes() const;
  const std::string& last_error() const;

  // Recomputes the (file, offset, window) for one hash id; exposed for tests.
  struct RowAddress {
    uint32_t file_index;  // index into sources
    uint64_t payload_off; // absolute file offset of row byte 0
    uint64_t window_off;  // aligned covering window
    uint32_t window_len;
    uint32_t in_slot;     // payload offset inside the window
  };
  bool address(size_t layer_slot, uint32_t row_id, RowAddress* out, std::string* err) const;

  // [w19] Both regions of one row of a split-tensor source.
  struct SplitAddress {
    uint32_t file_index;
    uint64_t weight_payload_off, weight_window_off;
    uint32_t weight_window_len, weight_in_slot;
    uint64_t scale_payload_off, scale_window_off;
    uint32_t scale_window_len, scale_in_slot;
  };
  bool is_two_region(size_t layer_slot) const;
  bool split_address(size_t layer_slot, uint32_t row_id, SplitAddress* out, std::string* err) const;

 private:
  struct Impl;
  Impl* p_ = nullptr;
};

// Process-wide helper: does this kernel/filesystem support what we need?
struct ProbeResult {
  bool io_uring_available = false;  // io_uring_setup() succeeded
  std::string io_uring_error;
  size_t odirect_align = 0;         // 0 if O_DIRECT was refused
  std::string odirect_error;
};
ProbeResult probe(const std::string& path_for_odirect_test);

const char* version_string();

}  // namespace vj

#endif  // VJ_ENGRAM_IOURING_HPP

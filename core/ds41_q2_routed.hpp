// SPDX-License-Identifier: AGPL-3.0-only
// DS4.1 TP3 Raw M=1: VJ_Q2G64 2.25-bpw routed experts in place of the FITQ T3 banks
// (BOUNDED-QUALITY, opt-in; unset = the stock RC2 program and uploads, byte for byte).
//
//   VJ_DS41_Q2_ROUTED_OVERLAY=<file|dir>  read pre-built Q2 bank images from an overlay file
//                                          (<dir>/vj_q2_routed.ovl for a directory) built by
//                                          `vj_q2_overlay`; the pack on disk is never written.
//   VJ_DS41_Q2_REPACK_AT_LOAD=1           transcode each T3 bank to Q2 on the CPU while the model
//                                          is uploaded (live-test path, no disk write).
//   VJ_DS41_Q2_LAYERS=a-b[,c,...]         optional layer filter (default: every FITQ layer).
//   VJ_DS41_Q2_REPACK_THREADS=N           optional CPU workers for the repack (default: all).
//
// Exactly one of OVERLAY / REPACK_AT_LOAD may be set. Malformed values are configuration errors,
// never a silent fallback. Both sources produce the same device image (the overlay builder runs
// the same transcode), see ops/kernels/vj_ds41_q2_ffn.hpp for the format and the kernels.
#pragma once
#include "ops/kernels/vj_ds41_q2_ffn.hpp"

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace ds41q2 {
using U = uint32_t;

struct Config {
    bool enabled = false;
    bool repack = false;          // VJ_DS41_Q2_REPACK_AT_LOAD=1
    std::string overlay;          // resolved overlay file (empty when repacking)
    std::vector<std::pair<int, int>> layers; // inclusive ranges; empty = every FITQ layer
    unsigned threads = 0;         // 0 = hardware_concurrency
    std::string error;            // non-empty: refuse to load
    bool layer_on(int layer) const;
};
Config parse(const char* overlay, const char* repack, const char* layers, const char* threads);
Config from_env();
const Config& config(); // one setting for every rank, binding and template build
std::string describe(const Config& c);

// ---------------------------------------------------------------- TP3 bank geometry
enum Kind : U { kGate = 0, kUp = 1, kDown = 2 };
constexpr uint64_t kSignTail = 1472; // gi 640 + go 96 + di 96 + dout 640 (WeightStreamer::fitq_bank)
bool kind_of(const std::string& bank, U* kind);   // blk.L.ffn_{gate,up,down}_exps.weight
U rows_of(U kind);                                // rank slice rows per expert (768 / 5120)
U cols_of(U kind);                                // rank slice K (5120 / 768)
uint64_t t3_expert_bytes(U kind);
uint64_t q2_expert_bytes(U kind);
uint64_t q2_bank_bytes(U kind, uint64_t experts); // + sign tail for down
// The rank slice WeightStreamer::fitq_bank is called with (r0, r1, c0, c1; c1 == 0: all columns).
void rank_slice(U kind, U rank, uint64_t* r0, uint64_t* r1, uint64_t* c0, uint64_t* c1);

// ---------------------------------------------------------------- T3 -> Q2 (exact, deterministic)
// Signed FITQ T3/32 record (rows x cols, H128 kernel basis) -> FP32 weights
// ((q - 32347/256) * unit) * s_row, the rounding of tools/repack_t3_to_q2.py t3_rotated.
void decode_t3_rows(const uint8_t* rec, U rows, U cols, U r0, U nrows, float* w);
// Global symmetric SSE optimum of one 64-weight group with the FP16 scale rounding (the "opt"
// quantiser of tools/repack_t3_to_q2.py quantize_q2_opt, bit-identical): codes 0..3, scale bits.
void quantize_group(const float* w, uint8_t* codes, uint16_t* scale);
uint16_t f16_rne(double x); // x finite, 0 <= x <= 65504
// One T3 expert record -> one VJ_Q2G64 expert record (q2_expert_bytes(kind)).
void transcode_expert(const uint8_t* t3, U kind, uint8_t* q2);
// A whole rank bank (experts x T3 record [+ sign tail]) -> Q2 bank [+ the same sign tail].
bool transcode_bank(const std::vector<uint8_t>& t3, U kind, uint64_t experts, std::vector<uint8_t>* q2,
                    unsigned threads, std::string* why);

// ---------------------------------------------------------------- overlay file (VJQ2OVL1)
constexpr char kOverlayFile[] = "vj_q2_routed.ovl";
// v2: source_fp also hashes each T3 record's last ring + s_row bytes (WeightStreamer::fitq_bank_source).
constexpr U kOverlayVersion = 2, kQuantOpt = 1;
struct OverlayHeader {
    char magic[8];                // "VJQ2OVL1"
    U version, abi, quantizer, count;
    uint64_t index_offset, data_offset, file_bytes, reserved[2];
};
struct OverlayEntry {
    char name[64];                // bank alias, e.g. blk.3.ffn_gate_exps.weight
    int32_t layer;
    U rank, kind, experts;
    U r0, r1, c0, c1;             // the fitq_bank slice (c1 == 0: all columns)
    uint64_t source_fp;           // WeightStreamer::fitq_bank_source fingerprint of the T3 records
    uint64_t offset, bytes;       // payload: the exact device image (q2_bank_bytes)
    uint64_t checksum;
};
static_assert(sizeof(OverlayHeader) == 64 && sizeof(OverlayEntry) == 128);
uint64_t checksum(const uint8_t* p, size_t n);

class Overlay {
public:
    bool open(const std::string& path, std::string* why);
    const OverlayEntry* find(const std::string& name, U rank) const;
    // Reads and verifies one entry against the engine's own slice and source fingerprint.
    bool read(const std::string& name, U rank, int layer, U experts, uint64_t r0, uint64_t r1, uint64_t c0,
              uint64_t c1, uint64_t source_fp, std::vector<uint8_t>* out, std::string* why) const;
    const std::string& path() const { return path_; }
    size_t size() const { return entries_.size(); }
private:
    std::string path_;
    OverlayHeader head_{};
    std::vector<OverlayEntry> entries_;
};
// The configured overlay, opened once (nullptr + why on failure).
const Overlay* overlay(std::string* why);

// Overlay writer (vj_q2_overlay): entries are appended in order, payload 4 KiB aligned; the file
// is written to <path>.partial and renamed only after the index is complete.
class OverlayWriter {
public:
    bool open(const std::string& path, U expected_entries, std::string* why);
    bool add(OverlayEntry e, const std::vector<uint8_t>& payload, std::string* why);
    bool finish(std::string* why);
    ~OverlayWriter();
private:
    std::string path_, tmp_;
    int fd_ = -1;
    U expected_ = 0;
    uint64_t pos_ = 0;
    std::vector<OverlayEntry> entries_;
};
} // namespace ds41q2

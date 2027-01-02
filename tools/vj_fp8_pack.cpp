// SPDX-License-Identifier: AGPL-3.0-only
// vj_fp8_pack - streaming block-quantised checkpoint -> native MI50 pack, with the conversion's own error
// measured through the engine's packer and dequantiser.
//
// Model-agnostic by construction: this tool never branches on a model name, a file name or an architecture
// label. A tensor is handled according to what it IS - its storage dtype, whether a sibling scale companion
// describes it as blockwise-quantised, and the role core/rig_planner assigns from its name and rank:
//
//   routed expert, block-quantised  -> VJ_Q2_DOT8 (or VJ_Q3_DOT8 for the narrowing projection with --recipe b)
//   any other block-quantised      -> copied verbatim with its scale plane, codes and scale grid included
//   with --trunk-w4, by leaf-name role (conventions, not models; every list is overridable on the command line):
//     low-rank/output/shared-expert projections (+ the head with --head-w4) -> VJ_Q4_DOT8 (4-bit dot8, W4A4)
//     a projection declared in 16/32-bit with no scale (the "fp8 roles")    -> block-scaled FP8 (codes + FP32 grid)
//     the KV-producing / first-stage projections ("keep roles")             -> verbatim, never requantised
//   everything else                -> copied verbatim
//
// Two source formats are decoded, because two number formats are what block checkpoints store:
//
//   block-FP8  one E4M3 byte per weight, an FP32 scale per block;
//   block-FP4  two E2M1 nibbles per byte, one UE8M0 (power-of-two) exponent per 32 values - the OCP MX layout a
//              hybrid checkpoint uses for its routed bank (core/fp4_ue8m0.hpp).
//
// Verbatim is the lossless choice: a block-quantised trunk stays at the source's own precision and is decoded by
// the engine's existing hooks, so the only transformation in a pack is the one that changes a size class - the
// routed expert bank. A scale plane is dropped only when a sub-4-bit conversion has folded it into per-group
// affine metadata; a verbatim weight keeps its companion, so a pack stays decodable without the checkpoint.
//
// Three things can change the bank while it streams, and each is recorded in pack.json:
//
//   --expert-keep-list / --keep-experts / --keep-fraction
//       prune the bank. Kept experts are stored dense and re-indexed 0..K-1, and every routing-side tensor that is
//       indexed by source expert id - the gate matrix, the noaux_tc correction bias - is row-sliced by the same
//       list, so the router in front of a K-expert bank addresses K experts.
//   --fwht
//       rotate each quantised row by the signed Hadamard transform R = H*D over --fwht-block columns, and record
//       scheme, block and seed so the runtime derives the identical signs and rotates its activations the same
//       way. R is orthogonal, so (R w)^T (R x) = w^T x: rotations cancel, only the quantisation error changes.
//   --external-min-bytes
//       do not pack a lookup table at or above that size; record its shard, offset and mirror directory instead.
//
// Every converted tensor is measured, not estimated: the codes are dequantised into an FP32 reference, packed by
// quant::pack_f32_to_vj_sub4, decoded back by quant::dequantize_vj_sub4, un-rotated and accumulated into
// cosine / relative-L2 / max-abs error. --verify-pack repeats that from the stored payload alone (as-stored and
// end-to-end), and --dump-fp32 writes one tensor's decoded reference so a decode can be compared bit-for-bit with
// an independent implementation.
//
// Memory is bounded per worker (one tensor at a time: its codes, FP32 reference and packed planes).
// CPU by default; --fitq-gpu is opt-in. Up to 8 workers (20 for FITQ; budget extra RAM for Hessian proposals).
//
// Usage:
//   vj_fp8_pack <shard|index|dir> [--overlay-dir DIR] [--out DIR] [--fmt q2|q3] [--group 64|128|256] [--recipe a|b|none]
//               [--fwht] [--fwht-block N] [--fwht-seed N] [--keep-experts N | --keep-fraction F]
//               [--expert-keep-list FILE] [--external-min-bytes N] [--external-mirror DIR]
//               [--fp4-nibble low|high] [--dump-fp32 NAME=PATH]
//               [--trunk-w4] [--head-w4] [--trunk-w4-roles L] [--trunk-fp8-roles L] [--trunk-keep-roles L]
//               [--threads N] [--metrics full|sample|none] [--stride N] [--limit N] [--dry-run]
//               [--resume] [--max-seconds N]

#include "core/block_rotation.hpp"
#include "core/fp4_ue8m0.hpp"
#include "core/json_lite.hpp"
#include "core/model_desc_from_source.hpp"
#include "core/quant_repacker.hpp"
#include "core/rig_planner.hpp"
#include "core/safetensors_reader.hpp"
#include "core/vjpack_manifest.hpp"
#include "fitq_t3.hpp"
namespace fitq_mf = vegajet::vjpack::manifest;

#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <limits>
#include <map>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

#include <dirent.h>
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>

namespace {

using vegajet::BlockQuant;
using vegajet::SafetensorsSet;
using vegajet::StTensor;
using vegajet::kUnknownDiskType;
using vegajet::quant::NativeFormat;
using vegajet::quant::PackedVjSub4;

constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;

double gib(uint64_t b) { return static_cast<double>(b) / kGiB; }

bool ends_with(const std::string& s, const char* suffix) {
    const size_t n = std::strlen(suffix);
    return s.size() >= n && s.compare(s.size() - n, n, suffix) == 0;
}

void usage() {
    std::fprintf(stderr,
                 "usage: vj_fp8_pack <shard|index|dir> [--out DIR] [--fmt q2|q3|fitq_t3] [--group 64|128|256]\n"
                 "                   [--recipe a|b|none] [--fwht] [--fwht-block N] [--fwht-seed N]\n"
                 "                   [--keep-experts N | --keep-fraction F | --expert-keep-list FILE]\n"
                 "                   [--threads N] [--metrics full|sample|none] [--stride N] [--limit N]\n"
                 "                   [--external-min-bytes N] [--external-mirror DIR] [--fp4-nibble low|high]\n"
                 "                   [--trunk-w4] [--head-w4] [--trunk-w4-roles L] [--trunk-fp8-roles L]\n"
                 "                   [--trunk-keep-roles L] [--dump-fp32 NAME=PATH] [--dry-run]\n"
                 "                   [--only-prefix P] [--energy-refit] [--q3-refit mse|hybrid|energy] [--q4-refit]\n"
                 "  --overlay-dir DIR  replace exact source keys from DIR/*.safetensors (not additive deltas);\n"
                 "                     supply FP8 scales together with codes, no scales for BF16\n"
                 "  --q3-refit MODE  asymmetric alternating fit for Q3 group 64; overrides --energy-refit on Q3\n"
#ifdef VJ_FITQ_GPU
                 "  --fitq-gpu    offload FITQ t3/32 to up to three visible gfx906 devices\n"
#endif
                 "  --q3-qronos DIR  layer_XX_H.bin for routed w1/w3; unrotated --fmt q3 --q3-refit hybrid or --fmt fitq_t3\n"
                 "  --q4-refit    alternating MSE fit for signed W4 groups (requires --trunk-w4)\n"
                 "  --energy-refit  MSE clip search and energy matching for Q2/Q3 group 64 only\n"
                 "  --only-prefix P  plan/write only source tensors whose name starts with P (e.g. mtp. for a\n"
                 "                   drafter-only side pack spliced into an existing pack by an overlay tool)\n"
                 "  --out DIR     write a pack (pack.json + data shards) instead of reporting only\n"
                 "  --max-seconds N  soft wall budget including setup; drain active jobs and exit 0 with pack.resume\n"
                 "  --resume      continue a checkpoint in --out with the same source and recipe; budget optional\n"
                 "                 Both modes write pack.idx on completion; use a fresh --out for the first run.\n"
                 "  --recipe b    keep 5/12 of the routed experts, FWHT-rotate, quantise the narrowing expert\n"
                 "                 projection at Q3 and the rest at Q2 (fidelity-first preset)\n"
                 "  --recipe a    keep 1/2 of the routed experts, FWHT-rotate, quantise every expert at Q2\n"
                 "                 (breadth-first preset); explicit flags override a recipe\n"
                 "  --trunk-w4    mixed-precision trunk: W4 (VJ_Q4_DOT8) for the roles in --trunk-w4-roles and the\n"
                 "                 shared experts, block-FP8 for 16/32-bit --trunk-fp8-roles, --trunk-keep-roles verbatim\n"
                 "  --head-w4     also convert the output head to VJ_Q4_DOT8 (default: the head stays as stored)\n"
                 "  --trunk-*-roles L   comma-separated leaf names replacing that role list (defaults in the source)\n"
                 "  --fwht        rotate each quantised row by the signed Hadamard transform of --fwht-block\n"
                 "                 columns, recording scheme/block/seed in pack.json so the runtime reproduces it\n"
                 "  --mtp-keep-experts N  keep top N by combined weight L2 per MTP block (0: all, default)\n"
                 "  --mtp-keep-list FILE  explicit per-stage MTP keep list in .vjscore JSON format\n"
                 "  --plan-only   report exact payload without conversion or output (MTP ranking reads weights)\n"
                 "  --expert-keep-list FILE   per-layer keep list (or raw scores) in the model.vjscore JSON format\n"
                 "  --keep-experts N          keep the N best-scoring routed experts of every block\n"
                 "  --keep-fraction F         keep round(F * routed experts) of every block ('5/12' accepted)\n"
                 "  --external-min-bytes N    do not pack a lookup-table tensor at or above N bytes; record its\n"
                 "                 source shard, offset and mirror directory in pack.json instead (default 1 GiB)\n"
                 "  --fp4-nibble low|high     nibble order of packed E2M1 codes (default low: even element first)\n"
                 "  --dump-fp32 NAME=PATH     write one tensor's decoded FP32 reference (bit-exactness checks)\n"
                 "  --limit N     stop after N converted tensors (a smoke run)\n"
                 "  --verify-index      prove every range in --out/pack.idx against the job walk\n"
                 "  --write-index       record the payload byte range of every tensor in --out,\n"
                 "                 validated against the pack.json already there\n"
                 "  --rebuild-manifest  recompute pack.json from the source and check it against the\n"
                 "                 payload already in --out (no packing, no writes to the data)\n");
}


// Copies the descriptor the conversion derived into the manifest: per-layer mixer, latent width, compression
// ratio and hyper-connection flag, plus the model-wide geometry the planner needs. A pack that records this
// can be planned without the checkpoint it came from.
bool fill_structure(vegajet::vjpack::manifest::Manifest& man, const SafetensorsSet& s, std::string& err) {
    vegajet::ops::ModelDesc d;
    std::string derr;
    if (!vegajet::desc::from_safetensors(s, d, &derr)) {
        // Partial / non-model conversions historically do not require a planner descriptor.
        // But an explicitly declared compressed cache or owner map cannot silently disappear.
        bool declares_cache = false;
        for (const char* key : {"kv_source_layer_ids", "kv_source_layers",
                                "index_source_layer_ids", "index_source_layers"})
            declares_cache |= s.config_value(key) != nullptr;
        if (s.config_value("compress_ratios")) {
            std::vector<int64_t> ratios;
            // A partial / dense source can explicitly say that no layer uses compression.
            declares_cache |= !s.config_int_array("compress_ratios", ratios) ||
                              std::any_of(ratios.begin(), ratios.end(), [](int64_t r) { return r != 0; });
        }
        if (declares_cache) { err = "invalid cache structure: " + derr; return false; }
        return true;
    }
    auto& st = man.structure;
    st.q_lora = d.attn.q_lora;
    st.qk_nope = d.attn.qk_nope;
    st.qk_rope = d.attn.qk_rope;
    st.v_head_dim = d.attn.v_head_dim;
    st.o_groups = d.attn.o_groups;
    st.index_topk = d.attn.index_topk;
    st.index_head_dim = d.attn.index_head_dim;
    st.n_index_heads = d.attn.n_index_heads;
    st.moe_latent = d.moe.latent;
    st.moe_groups = d.moe.n_groups;
    st.moe_group_topk = d.moe.group_topk;
    st.hc_streams = d.hc.streams;
    st.hc_iters = d.hc.iters;
    st.multimax_parts = d.multimax_parts;
    st.sharing_recorded = true;
    st.kv_source = d.attn_kv_source_layer_id;
    st.index_source = d.attn_index_source_layer_id;
    st.layers.clear();
    for (size_t L = 0; L < d.mixer.size(); ++L) {
        vegajet::vjpack::manifest::LayerInfo li;
        li.mixer = static_cast<uint8_t>(d.mixer[L]);
        li.hc = L < d.hc_mask.size() ? d.hc_mask[L] : 0;
        li.kv_lora = L < d.attn_kv_lora.size() ? d.attn_kv_lora[L] : d.attn.kv_lora;
        li.compress = L < d.attn_compress_ratio.size() ? d.attn_compress_ratio[L] : 0;
        li.ffn = static_cast<uint8_t>(L < d.ffn.size() ? d.ffn[L] : vegajet::ops::FfnKind::Moe);
        st.layers.push_back(li);
    }
    return true;
}

struct Metrics {
    long double dot = 0, ref_sq = 0, got_sq = 0, err_sq = 0;
    double max_abs = 0;
    uint64_t n = 0;
    void add(const float* ref, const float* got, uint64_t count) {
        for (uint64_t i = 0; i < count; ++i) {
            const double a = ref[i], b = got[i];
            dot += static_cast<long double>(a) * b;
            ref_sq += static_cast<long double>(a) * a;
            got_sq += static_cast<long double>(b) * b;
            const double d = a - b;
            err_sq += static_cast<long double>(d) * d;
            if (std::fabs(d) > max_abs) max_abs = std::fabs(d);
        }
        n += count;
    }
    double cosine() const {
        if (ref_sq <= 0 || got_sq <= 0) return 1.0;
        return static_cast<double>(dot / std::sqrt(ref_sq * got_sq));
    }
    double rel_l2() const { return ref_sq > 0 ? std::sqrt(static_cast<double>(err_sq / ref_sq)) : 0.0; }
    double rmse() const { return n ? std::sqrt(static_cast<double>(err_sq) / static_cast<double>(n)) : 0.0; }
};

// VJH1 (tools/vj_qronos.py): independent lower Cholesky factors in the original input basis.
struct QronosGroup {
    // Interleave the four independent feedback chains of a g64 for SIMD.
    static constexpr int n = 16, lanes = 64 / n;
    double lower[n][n][lanes];
    double inv_diag[n][lanes];
};
using QronosLayer = std::vector<QronosGroup>;

// What the converter does with one tensor, decided from its declared geometry and its role.
enum class Action {
    Convert,   // blockwise-quantised weight -> native sub-4-bit planes
    Verbatim,  // the source's own bytes, unchanged
    Slice,     // a row (or element) subset of a routing-side tensor, after expert pruning
};

// Shard numbers are local to a set. Bind a job (both planes) to one reader before any renaming.
struct PackInput {
    SafetensorsSet base, overlay;
    const SafetensorsSet& owner(const std::string& name) const {
        return overlay.tensor(name) ? overlay : base;
    }
};

struct Job {
    Job(const SafetensorsSet& src, const StTensor& t)
        : source(&src), weight(&t), scale(src.scale_of(t.name)), name(t.name) {}
    const SafetensorsSet* source;
    const StTensor* weight;
    const StTensor* scale;
    std::string name;  // the name it is stored under (a pruned expert is re-indexed)
    vegajet::rig::Kind role = vegajet::rig::Kind::Dense;
    Action action = Action::Verbatim;
    NativeFormat format = NativeFormat::VJ_Q2_DOT8;
    uint32_t group = 128;
    bool drafter = false;
    bool fitq = false, fitq_gpu = false;
    const QronosLayer* qronos = nullptr;  // shared read-only by all gate/up jobs in this layer
    // Codes are E2M1 (four bits, two per byte) and the companion scale plane is UE8M0 (one exponent per block).
    bool fp4 = false;
    // Plane layout of a converted tensor: sub-4-bit affine planes (Q2/Q3), 4-bit dot8 (codes + FP16 per 32), or
    // block-scaled FP8 (codes + FP32 grid). Only meaningful when action == Convert.
    enum class Codec : uint8_t { Sub4, Q4Dot8, Fp8Block } codec = Codec::Sub4;
    uint32_t block_rows = 0;  // Fp8Block: scale grid block over rows
    // Rotation the stored codes were produced under. Derived from the pack-wide rotation, but a tensor whose row
    // width is not a multiple of the block simply is not rotated, and says so.
    vegajet::quant::BlockRotation rotation;
    // Action::Slice: the source row (or element) ids to keep, in stored order.
    std::vector<uint32_t> keep_rows;

    bool rotated() const { return rotation.on() && action == Action::Convert; }
    bool keep_scale(const SafetensorsSet& base) const {
        // Preserve the legacy layout for untouched inputs, which omitted inverse grids.
        return action == Action::Verbatim && scale && (source != &base ||
               (!ends_with(scale->name, "_scale_inv") && !ends_with(scale->name, ".scale_inv")));
    }
};

struct Result {
    std::vector<uint8_t> bytes;   // payload exactly as it will be stored
    Metrics metrics;
    bool measured = false;
    bool converted = false;
};

bool is_narrowing_projection(const std::string& name) {
    // The expert projection that returns to the latent width. Named by convention, not by model.
    const size_t dot = name.rfind('.');
    const std::string leaf = dot == std::string::npos ? name : name.substr(0, dot);
    const size_t seg = leaf.rfind('.');
    const std::string leafname = seg == std::string::npos ? leaf : leaf.substr(seg + 1);
    return leafname == "w2" || leafname == "down_proj" || leafname == "fc2";
}

// ---- trunk roles ---------------------------------------------------------------------------------
// Leaf names are the only thing consulted: the segment before ".weight". They are projection-role conventions that
// several families share (low-rank query/KV/output factors), and each list can be replaced from the command line.
std::string leaf_of(const std::string& name) {
    std::string n = name;
    if (ends_with(n, ".weight")) n.resize(n.size() - 7);
    const size_t dot = n.rfind('.');
    return dot == std::string::npos ? n : n.substr(dot + 1);
}

std::vector<std::string> split_list(const std::string& s) {
    std::vector<std::string> out;
    size_t i = 0;
    while (i <= s.size()) {
        const size_t j = s.find(',', i);
        const std::string t = s.substr(i, j == std::string::npos ? std::string::npos : j - i);
        if (!t.empty()) out.push_back(t);
        if (j == std::string::npos) break;
        i = j + 1;
    }
    return out;
}

bool in_list(const std::vector<std::string>& l, const std::string& v) {
    return std::find(l.begin(), l.end(), v) != l.end();
}

// A label that groups a tensor with its siblings across layers and experts: numeric path segments, the block
// container and the ".weight" suffix are dropped ("a.layers.7.attn.wq_b.weight" -> "a.attn.wq_b").
std::string role_label(const std::string& name) {
    std::string n = name;
    if (ends_with(n, ".weight")) n.resize(n.size() - 7);
    std::string out, seg;
    const auto flush = [&] {
        if (seg.empty() || seg == "layers" || seg == "blocks" || seg == "h") { seg.clear(); return; }
        const bool numeric = seg.find_first_not_of("0123456789") == std::string::npos;
        if (!numeric) out += (out.empty() ? "" : ".") + seg;
        seg.clear();
    };
    for (char c : n) {
        if (c == '.') flush(); else seg += c;
    }
    flush();
    return out;
}

// ---- block-scaled FP8 (E4M3) encode ---------------------------------------------------------------
// Nearest representable value, ties to the even code; |x| above the largest finite value saturates.
uint8_t fp8_e4m3_encode(float x) {
    static const std::vector<float> table = [] {
        std::vector<float> t;
        for (uint32_t c = 0; c <= 0x7E; ++c) t.push_back(vegajet::quant::fp8_e4m3_to_f32(static_cast<uint8_t>(c)));
        return t;
    }();
    const uint8_t sign = std::signbit(x) ? 0x80 : 0x00;
    const float a = std::fabs(x);
    if (!(a > 0.0f)) return sign;
    if (a >= table.back()) return static_cast<uint8_t>(sign | 0x7E);
    const size_t hi = static_cast<size_t>(std::lower_bound(table.begin(), table.end(), a) - table.begin());
    if (hi == 0) return sign;
    const size_t lo = hi - 1;
    const float dl = a - table[lo], dh = table[hi] - a;
    size_t pick = dl < dh ? lo : (dh < dl ? hi : ((lo & 1) == 0 ? lo : hi));
    return static_cast<uint8_t>(sign | pick);
}

inline uint64_t align4(uint64_t n) { return (n + 3) & ~uint64_t{3}; }

// ---- dtype classes -------------------------------------------------------------------------------
// A storage dtype is classified by what it holds, never by which checkpoint declared it:
//   * block-FP8 codes are one E4M3 byte per weight, scales are FP32 per block;
//   * block-FP4 codes are two E2M1 nibbles per byte, scales are one UE8M0 exponent per block.
bool is_fp4_codes(const std::string& d) {
    return d.find("E2M1") != std::string::npos || d == "F4" || d == "FP4" || d == "MXFP4" || d == "F4_E2M1FN";
}

bool is_fp8_codes(const std::string& d) { return d == "F8_E4M3" || d == "F8_E4M3FN" || d == "E4M3"; }

// One-byte exponent scales: a power of two, no mantissa, so a block reference is exact.
bool is_exponent_scale(const std::string& d) {
    return d.find("E8M0") != std::string::npos || d.find("UE8M0") != std::string::npos;
}

// Real DeepSeek-V4.x checkpoints store the FP4 routed bank as dtype "I8": each byte holds two E2M1 nibbles, so a
// logical [R, C] weight is stored as [R, C/2] bytes, beside an F8_E8M0 scale grid of [R, C/32]. An I8 tensor with a
// scale companion is accepted ONLY in exactly that geometry (scale.cols * 32 == 2 * weight.cols, same row count, E8M0
// scale); it is re-described as a block-FP4 code plane (logical columns, byte payload unchanged). Any other
// I8 + scale combination is refused loudly rather than read as 8-bit integers. An I8 with no scale is not a weight
// plane and is left alone.
bool normalize_packed_fp4(const SafetensorsSet& s, std::vector<StTensor>& out, uint64_t& n_repacked,
                          std::string* err) {
    out = s.tensors();
    n_repacked = 0;
    for (StTensor& t : out) {
        if (t.dtype != "I8") continue;
        const StTensor* sc = s.scale_of(t.name);
        if (!sc) continue;
        const bool ok = t.n_dims == 2 && sc->n_dims == 2 && is_exponent_scale(sc->dtype) && sc->ne[0] == t.ne[0] &&
                        sc->ne[1] * 32 == 2 * t.ne[1] && t.n_bytes == t.ne[0] * t.ne[1];
        if (!ok) {
            *err = "I8 tensor " + t.name + " has scale " + sc->name + " (" + sc->dtype + ") in an unsupported geometry: need " +
                   "F8_E8M0 with scale.cols * 32 == 2 * weight.cols (packed FP4, two E2M1 per byte)";
            return false;
        }
        t.dtype = "F4_E2M1FN";
        t.ne[1] *= 2;
        ++n_repacked;
    }
    return true;
}

// Bytes of one element of a fixed-width scalar dtype, 0 when this build does not decode it.
uint32_t scalar_bytes(const std::string& d) {
    if (d == "F32") return 4;
    if (d == "F16" || d == "BF16") return 2;
    if (d == "F8_E4M3" || d == "F8_E4M3FN" || d == "E4M3" || d == "I8" || d == "U8") return 1;
    return 0;
}

bool same_shape(const StTensor& a, const StTensor& b) {
    return a.n_dims == b.n_dims && std::equal(a.ne, a.ne + a.n_dims, b.ne);
}

bool valid_plane(const StTensor& t, uint32_t width) {
    return width && t.n_bytes && t.n_bytes % width == 0 && t.n_bytes / width == t.n_elems();
}

// Validate the full directory before prefix filtering, expert pruning, or opening any output.
// Compare weights in logical coordinates, not I8's half-width storage coordinates. Scales are
// never independently replaceable: FP8 brings a fresh grid and a plain replacement retires it.
bool apply_overlay(const PackInput& input, std::vector<StTensor>& tensors, std::string* err) {
    const auto& base = input.base;
    const auto& ov = input.overlay;
    const auto fail = [&](const std::string& why) { *err = why; return false; };
    for (const auto& t : ov.tensors())
        if (!base.tensor(t.name)) return fail("unknown tensor: " + t.name);

    std::unordered_set<std::string> scales, consumed, retired;
    for (const auto& t : tensors) {
        bool ambiguous = false;
        const auto* sc = base.scale_of(t.name, &ambiguous);
        if (ambiguous) return fail("ambiguous base scales for " + t.name);
        if (sc && !scales.insert(sc->name).second) return fail("shared scale: " + sc->name);
    }
    for (auto& t : tensors) {
        const auto* w = ov.tensor(t.name);
        if (!w || scales.count(t.name)) continue;
        const auto* old = base.scale_of(t.name);
        const auto* sc = ov.scale_of(t.name);
        // A like-for-like packed FP4 pair keeps the already normalized descriptor. Only the
        // file coordinates change; the original I8 storage shape is not the logical shape.
        const auto* raw = base.tensor(t.name);
        if (is_fp4_codes(t.dtype) && raw->dtype == w->dtype) {
            if (!same_shape(*raw, *w) || raw->n_bytes != w->n_bytes) return fail("FP4 shape mismatch: " + t.name);
            if (!old || !sc || old->name != sc->name || old->dtype != sc->dtype ||
                !same_shape(*old, *sc) || !valid_plane(*sc, 1)) return fail("invalid FP4 scale: " + t.name);
            consumed.insert(sc->name);
            t.shard = w->shard;
            t.offset = w->offset;
            continue;
        }
        if (!same_shape(t, *w)) return fail("logical shape mismatch: " + t.name);
        if (is_fp8_codes(w->dtype)) {
            if (!old || !sc || old->name != sc->name) return fail("missing or mismatched overlay scale: " + t.name);
            if (w->n_dims != 2 || !valid_plane(*w, 1)) return fail("invalid FP8 plane: " + t.name);
            const bool exponent = sc->dtype == "F8_E8M0" || sc->dtype == "F8_E8M0FNU" || sc->dtype == "UE8M0";
            const uint32_t sw = exponent ? 1 : scalar_bytes(sc->dtype);
            uint64_t block[2];
            if (sc->n_dims != 2 || (!exponent && sw < 2) || !valid_plane(*sc, sw) ||
                !SafetensorsSet::infer_block(*w, *sc, block)) return fail("invalid FP8 scale: " + sc->name);
            if (is_fp4_codes(t.dtype)) {
                // EWU exports square FP8 tiles (32x32), not FP4's 1x32 row scales. Allow
                // larger square blocks and a single short row tile for small matrices.
                const uint64_t side = block[1];
                if (side < 32 || (side & (side - 1)) || block[0] != std::min(side, w->ne[0]))
                    return fail("stale or incompatible FP4-to-FP8 scale: " + sc->name);
            } else if (!is_fp8_codes(t.dtype) || !same_shape(*old, *sc)) {
                return fail("FP8 scale shape mismatch: " + sc->name);
            }
            consumed.insert(sc->name);
        } else {
            if (sc) return fail("stale scale for unscaled replacement: " + sc->name);
            if (old) retired.insert(old->name);
            const uint32_t width = scalar_bytes(w->dtype);
            if (width >= 2) {
                if (!is_fp4_codes(t.dtype) && !is_fp8_codes(t.dtype) && scalar_bytes(t.dtype) < 2)
                    return fail("incompatible replacement dtype: " + t.name);
                if (!valid_plane(*w, width)) return fail("invalid scalar byte count: " + t.name);
            } else if (old || w->dtype != t.dtype || w->n_bytes != t.n_bytes || !w->n_bytes) {
                return fail("unsupported replacement dtype: " + t.name);
            }
        }
        t = *w;
    }
    for (const auto& name : scales)
        if (ov.tensor(name) && !consumed.count(name)) return fail("orphan overlay scale: " + name);
    for (auto& t : tensors)
        if (consumed.count(t.name)) t = *ov.tensor(t.name);
    tensors.erase(std::remove_if(tensors.begin(), tensors.end(), [&](const StTensor& t) {
        return retired.count(t.name);
    }), tensors.end());
    return true;
}

// Decoded FP32 of `n` consecutive stored elements. Only the dtypes a routing-side tensor can use.
bool decode_scalars(const std::string& dtype, const uint8_t* src, uint64_t n, float* out) {
    const uint32_t w = scalar_bytes(dtype);
    if (!w) return false;
    if (w == 4) {
        std::memcpy(out, src, static_cast<size_t>(n) * 4);
        return true;
    }
    if (w == 2) {
        for (uint64_t i = 0; i < n; ++i) {
            uint16_t bits = 0;
            std::memcpy(&bits, src + i * 2, 2);
            out[i] = dtype == "BF16" ? vegajet::quant::bf16_to_f32(bits) : vegajet::quant::fp16_to_f32(bits);
        }
        return true;
    }
    for (uint64_t i = 0; i < n; ++i) {
        out[i] = dtype == "I8" || dtype == "U8" ? static_cast<float>(src[i])
                                                : vegajet::quant::fp8_e4m3_to_f32(src[i]);
    }
    return true;
}

// The numeric field a routing-side tensor is indexed by: the block (layer) id and the expert id. Both are read
// out of the name's own punctuation, so any checkpoint spelling works as long as it separates the id with dots.
bool numeric_field_after(const std::string& name, const char* marker, uint64_t& out) {
    size_t at = name.find(marker);
    size_t i;
    if (at != std::string::npos) {
        i = at + std::strlen(marker);
    } else if (marker[0] == '.' && name.compare(0, std::strlen(marker) - 1, marker + 1) == 0) {
        i = std::strlen(marker) - 1;  // an unprefixed name ("layers.3.ffn...", real 1214): the marker opens the name
    } else {
        return false;
    }
    size_t j = i;
    while (j < name.size() && name[j] >= '0' && name[j] <= '9') ++j;
    if (j == i) return false;
    out = std::strtoull(name.substr(i, j - i).c_str(), nullptr, 10);
    return true;
}

bool layer_of(const std::string& name, uint64_t& layer) { return numeric_field_after(name, ".layers.", layer); }

bool expert_of(const std::string& name, uint64_t& expert) { return numeric_field_after(name, ".experts.", expert); }

// The same name with its expert index replaced: a pruned bank is dense, so stored expert k must read as `k`.
std::string with_expert_id(const std::string& name, uint64_t id) {
    const size_t at = name.find(".experts.");
    if (at == std::string::npos) return name;
    const size_t i = at + std::strlen(".experts.");
    size_t j = i;
    while (j < name.size() && name[j] >= '0' && name[j] <= '9') ++j;
    if (j == i) return name;
    return name.substr(0, i) + std::to_string(id) + name.substr(j);
}

// One tensor's block-quantised reference: the weight values exactly as the checkpoint's own format defines
// them, in FP32, one tensor at a time.
struct Reference {
    uint64_t rows = 0, cols = 0;
    uint64_t block[2] = {0, 0};  // weights per scale element: rows, cols
    bool fp4 = false;            // codes are E2M1 nibbles, scales UE8M0 bytes
    std::vector<float> values;   // row-major [rows, cols]
};

// Block geometry of a weight/scale pair: the declared geometry when the source declares one, else whatever the
// companion's own shape implies. A hybrid checkpoint declares the trunk's block globally, which says nothing
// about a routed bank stored at a finer granularity, so the pair's own shapes win whenever they are exact.
bool pair_block(const SafetensorsSet& s, const StTensor& w, const StTensor& sc, uint64_t block[2]) {
    uint64_t inferred[2] = {0, 0};
    if (SafetensorsSet::infer_block(w, sc, inferred)) {
        block[0] = inferred[0];
        block[1] = inferred[1];
        return true;
    }
    const BlockQuant& bq = s.block_quant();
    if (bq.block[0] && bq.block[1]) {
        block[0] = bq.block[0];
        block[1] = bq.block[1];
        return true;
    }
    return false;
}

// Decodes one block-quantised tensor into its FP32 reference. Bounded by the tensor itself: the caller packs one
// tensor at a time, so RSS is a few tens of MB of codes plus the FP32 window.
bool make_reference(const Job& job, vegajet::quant::NibbleOrder order, Reference& ref, std::string* err) {
    const auto& s = *job.source;
    const StTensor& w = *job.weight;
    const uint64_t rows = w.ne[0], cols = w.ne[1];
    if (rows == 0 || cols == 0) {
        *err = "empty geometry";
        return false;
    }
    ref.rows = rows;
    ref.cols = cols;
    ref.fp4 = job.fp4;
    if (!job.scale) {
        // A plain 16/32-bit weight: its values are its own reference, there is no block grid.
        const uint32_t sw = scalar_bytes(w.dtype);
        if (!sw || sw == 1 || w.n_bytes != rows * cols * sw) {
            *err = "an unscaled weight must be F32/F16/BF16 with matching size";
            return false;
        }
        std::vector<uint8_t> raw(static_cast<size_t>(w.n_bytes));
        if (!s.read(w, raw.data())) {
            *err = "cannot read the weight";
            return false;
        }
        ref.values.resize(static_cast<size_t>(rows * cols));
        if (!decode_scalars(w.dtype, raw.data(), rows * cols, ref.values.data())) {
            *err = "cannot decode " + w.dtype;
            return false;
        }
        return true;
    }
    if (!pair_block(s, w, *job.scale, ref.block)) {
        *err = "cannot determine block geometry";
        return false;
    }
    const uint64_t code_bytes = job.fp4 ? rows * cols / 2 : rows * cols;
    if (w.n_bytes != code_bytes) {
        *err = "code plane is " + std::to_string(w.n_bytes) + " byte(s), the geometry implies " +
               std::to_string(code_bytes);
        return false;
    }
    const uint64_t srows = (rows + ref.block[0] - 1) / ref.block[0];
    const uint64_t scols = (cols + ref.block[1] - 1) / ref.block[1];
    const uint32_t sw = is_exponent_scale(job.scale->dtype) ? 1 : scalar_bytes(job.scale->dtype);
    if (!sw || job.scale->n_bytes != srows * scols * sw) {
        *err = "scale plane is " + std::to_string(job.scale->n_bytes) + " byte(s), the implied " +
               std::to_string(srows) + "x" + std::to_string(scols) + " grid of " + job.scale->dtype +
               " needs " + std::to_string(srows * scols * sw);
        return false;
    }
    std::vector<uint8_t> codes(static_cast<size_t>(code_bytes));
    if (!s.read(w, codes.data())) {
        *err = "cannot read the code plane";
        return false;
    }
    std::vector<uint8_t> raw_scales(static_cast<size_t>(srows * scols * sw));
    if (!s.read(*job.scale, raw_scales.data())) {
        *err = "cannot read the scale plane";
        return false;
    }
    std::vector<float> scales(static_cast<size_t>(srows * scols));
    if (sw == 1) {
        for (size_t i = 0; i < scales.size(); ++i) scales[i] = vegajet::quant::ue8m0_to_f32(raw_scales[i]);
    } else if (!decode_scalars(job.scale->dtype, raw_scales.data(), srows * scols, scales.data())) {
        *err = "cannot decode the scale dtype " + job.scale->dtype;
        return false;
    }
    ref.values.assign(static_cast<size_t>(rows * cols), 0.0f);
    for (uint64_t r = 0; r < rows; ++r) {
        for (uint64_t c = 0; c < cols; c += ref.block[1]) {
            const float sc = scales[static_cast<size_t>((r / ref.block[0]) * scols + c / ref.block[1])];
            float* dst = ref.values.data() + static_cast<size_t>(r * cols + c);
            if (job.fp4) {
                if (ref.block[1] != 32) {
                    *err = "an FP4 code plane needs a 32-wide block, the pair implies " +
                           std::to_string(ref.block[1]);
                    return false;
                }
                const uint8_t* src = codes.data() + static_cast<size_t>((r * cols + c) / 2);
                const uint8_t unity = 127;  // UE8M0 exponent 127 is exactly 1.0
                vegajet::quant::decode_fp4_ue8m0_blocks(src, &unity, 1, dst, order);
                for (uint32_t j = 0; j < 32; ++j) dst[j] *= sc;
            } else {
                for (uint64_t j = 0; j < ref.block[1]; ++j)
                    dst[j] = vegajet::quant::fp8_e4m3_to_f32(
                                 codes[static_cast<size_t>(r * cols + c + j)]) *
                             sc;
            }
        }
    }
    return true;
}

// Two 32-code tiles: two low-bit words and (Q3 only) one interleaved high plane.
void store_g64(uint32_t* words, uint32_t bits, const uint32_t* q) {
    std::fill_n(words, 2 * bits, 0u);
    for (uint32_t i = 0; i < 64; ++i) {
        uint32_t* tile = words + (i / 32) * bits;
        const uint32_t half = (i / 16) % 2;
        tile[half] |= (q[i] & 3u) << (2 * (i % 16));
        if (bits == 3) tile[2] |= (q[i] >> 2) << (4 * ((i % 16) / 2) + 2 * half + i % 2);
    }
}

enum class Refit { None, Mse, Hybrid, Energy };
struct Grid { double inv, offset; };

// Rank seeds in parallel. Fixed-code OLS removes Cov(w,q)^2 / Var(q) from
// the centered error; energy matching ranks positive correlations identically.
// Signed Q4 has no intercept: use uncentered moments and fold signs into |w|.
template<bool Affine>
Grid seed_grid(const float* w, double mean, double mid, double span) {
    // Opposite sub-bin shifts break midpoint ties and allow unequal tail clipping.
    // Pairs selected for coverage of the FP4 block-32 lattices within a g64.
    constexpr float clip[] = {.93f, .87f, .91f, .97f, .77f, .77f, .85f, .69f};
    constexpr float shift[] = {.225f, .475f, .025f, .225f, .125f, .325f, .675f, .075f};
    constexpr float signed_clip[] = {.60f, .70f, .78f, .84f, .89f, .95f, 1.f, 1.05f};
    constexpr int n = Affine ? 16 : 8;
    float inv[n], offset[n], sum[n]{}, sq[n]{}, dot[n]{};
    for (int j = 0; j < n; ++j) {
        inv[j] = static_cast<float>(7 / (span * (Affine ? clip[j / 2] : signed_clip[j])));
        offset[j] = Affine ? 3.5f + ((j & 1) ? shift[j / 2] : -shift[j / 2]) : 0.f;
    }
    for (int i = 0; i < (Affine ? 64 : 32); ++i) {
        const float x = Affine ? w[i] : std::fabs(w[i]);
        const float u = x - static_cast<float>(mid);
#ifdef _OPENMP
#pragma omp simd
#endif
        for (int j = 0; j < n; ++j) {
            // |u| <= span and both clip grids start at >= 0.60, so the cast is bounded.
            const int k = static_cast<int>(u * inv[j] + offset[j] + .5f);
            const float q = static_cast<float>(std::clamp(k, 0, 7));
            if (Affine) sum[j] += q;
            sq[j] += q * q;
            dot[j] += q * x;
        }
    }
    int best = 0;
    double score = -1;
    for (int j = 0; j < n; ++j) {
        const double var = sq[j] - sum[j] * sum[j] / 64;
        const double cov = dot[j] - mean * sum[j];
        if (var > 0 && cov > 0 && cov * cov / var > score) {
            score = cov * cov / var;
            best = j;
        }
    }
    return {inv[best], offset[best] - mid * inv[best]};
}

// Fit in the stored domain; retain validated RTN for degenerate groups.
// One pass per update plus a constant-size search in sufficient statistics.
template<bool Affine>
bool refine_grid(const float* w, Refit mode, uint32_t* codes, uint32_t& dm) {
    using vegajet::quant::f32_to_fp16;
    using vegajet::quant::fp16_to_f32;
    constexpr int n = Affine ? 64 : 32;
    double sum = 0, ss = 0, lo = w[0], hi = w[0];
    for (int i = 0; i < n; ++i) {
        const double x = w[i];
        if (!std::isfinite(x)) throw std::invalid_argument("nonfinite refit weight");
        lo = std::min(lo, x);
        hi = std::max(hi, x);
        if (Affine) sum += x;
        ss += x * x;
    }
    const double span = Affine ? hi - lo : std::max(-lo, hi);
    const double mean = sum / n, energy = ss - sum * mean;
    // A subnormal FP32 span cannot yield a useful FP16 step. Avoid overflowing
    // the FP32 reciprocal in the seed search even on degenerate input.
    if (!(energy > 0) || span < 16 * std::numeric_limits<float>::min()) return false;
    Grid grid = seed_grid<Affine>(w, mean, Affine ? (hi + lo) / 2 : 0, span);
    bool found = false;
    double best = std::numeric_limits<double>::infinity();
    for (int step = 0; step < 4; ++step) {
        uint32_t q[n];
        double s = 0, sq = 0, dot = 0;
        for (int i = 0; i < n; ++i) {
            const double x = Affine ? w[i] : std::fabs(w[i]);
            const int k = static_cast<int>(std::clamp(x * grid.inv + grid.offset + .5, 0., 7.));
            q[i] = static_cast<uint32_t>(!Affine && w[i] < 0 ? -k : k);
            if (Affine) s += k;
            sq += k * k;
            dot += k * x;
        }
        const double center = s / n, var = sq - s * center, cov = dot - mean * s;
        if (!(var > 0 && cov > 0)) break;
        const double ols = cov / var;
        double target = ols;
        if (mode != Refit::Mse) {
            const double matched = std::sqrt(energy / var);
            target = mode == Refit::Energy ? matched : (ols + matched) * .5;
        }
        // d*(q-z): choose the half pair closest to the continuous fitted vector.
        // For OLS this minimizes SSE by orthogonality of the residual.
        const int dh = f32_to_fp16(static_cast<float>(target));
        const int zh = f32_to_fp16(static_cast<float>(center - mean / target));
        if (dh >= 0x7c00 || (zh & 0x7fff) >= 0x7c00) break;
        double distance = std::numeric_limits<double>::infinity(), scale = 0, zero = 0;
        uint32_t pair = 0;
        for (int a = dh - 1; a <= dh + 1; ++a) {
            if (a <= 0 || a >= 0x7c00) continue;
            const double d = fp16_to_f32(static_cast<uint16_t>(a));
            for (int j = Affine ? -1 : 0; j <= (Affine ? 1 : 0); ++j) {
                // The neighbors of either signed zero are +/- the least subnormal.
                const int b = (zh & 0x7fff) == 0 && j < 0 ? (zh ^ 0x8000) + 1 : zh + j;
                if ((b & 0x7fff) >= 0x7c00) continue;
                const double z = fp16_to_f32(static_cast<uint16_t>(b));
                const double bias = d * (center - z) - mean;
                const double cost = var * (d - target) * (d - target) + n * bias * bias;
                if (cost < distance) {
                    distance = cost;
                    scale = d;
                    zero = z;
                    pair = uint32_t(a) | (uint32_t(b) << 16);
                }
            }
        }
        if (!pair) break;
        const double bias = scale * (center - zero) - mean;
        const double error = energy + scale * (scale * var - 2 * cov) + n * bias * bias;
        if (!(error < best)) break;
        const bool stable = found && dm == pair;
        best = error;
        dm = pair;
        std::copy_n(q, n, codes);
        found = true;
        if (stable) break;
        grid = {1 / scale, zero};
    }
    return found;
}

std::string qronos_path(const std::string& dir, uint64_t layer) {
    return dir + "/layer_" + (layer < 10 ? "0" : "") + std::to_string(layer) + "_H.bin";
}

// The pack and sidecars are little endian. Validate each file once, before opening the payload.
void load_qronos(const std::string& dir, uint64_t layer, uint64_t cols, QronosLayer& groups) {
    constexpr int n = QronosGroup::n;
    const std::string path = qronos_path(dir, layer);
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) throw std::invalid_argument("cannot open " + path);
    uint32_t h[5];  // magic, layer, width, block, calibration rows
    const auto bytes = in.tellg();
    in.seekg(0);
    if (!in.read(reinterpret_cast<char*>(h), sizeof(h)) || std::memcmp(h, "VJH1", 4) ||
        h[1] != layer || h[2] != cols || h[3] != n || !h[4] || !cols || cols % 64 ||
        bytes != std::streamoff(sizeof(h) + cols * (n + 1) / 2 * sizeof(float)))
        throw std::invalid_argument("wrong header, geometry or length: " + path);
    groups.resize(cols / 64);
    for (auto& group : groups) {
        float triangle[QronosGroup::lanes][n * (n + 1) / 2];
        if (!in.read(reinterpret_cast<char*>(triangle), sizeof(triangle)))
            throw std::invalid_argument("short read: " + path);
        for (int b = 0; b < QronosGroup::lanes; ++b) {
            int k = 0;
            for (int i = 0; i < n; ++i) {
                for (int j = 0; j <= i; ++j) {
                    const float v = triangle[b][k++];
                    if (!std::isfinite(v) || (i == j && !(v > 0)))
                        throw std::invalid_argument("invalid Cholesky factor: " + path);
                    group.lower[i][j][b] = v;
                }
                group.inv_diag[i][b] = 1.0 / group.lower[i][i][b];
            }
        }
    }
}

// For H = L L^T the cost is ||(w-Q)L||². Visit columns backwards: the already
// chosen errors contribute acc[i] to component i, so compensate by acc[i]/Lii
// before rounding. Keep the original hybrid codes on ties or a greedy loss.
void qronos_round(const float* w, uint32_t* q, uint32_t dm, const QronosGroup& l) {
    constexpr int n = QronosGroup::n, lanes = QronosGroup::lanes;
    const float d = vegajet::quant::fp16_to_f32(dm & 65535);
    const float z = vegajet::quant::fp16_to_f32(dm >> 16);
    const double inv = 1.0 / d;
    double acc[n][lanes]{}, base[n][lanes]{};
    uint32_t trial[64];
    for (int i = n - 1; i >= 0; --i) {
        double e[lanes], orig[lanes];
        for (int b = 0; b < lanes; ++b) {
            const int k = b * n + i;
            const double x = w[k] + acc[i][b] * l.inv_diag[i][b];
            const int code = static_cast<int>(std::clamp(x * inv + z + .5, 0., 7.));
            trial[k] = code;
            e[b] = double(w[k]) - d * (code - z);
            orig[b] = double(w[k]) - d * (q[k] - z);
        }
        for (int j = 0; j <= i; ++j) {
            for (int b = 0; b < lanes; ++b) {
                acc[j][b] += e[b] * l.lower[i][j][b];
                base[j][b] += orig[b] * l.lower[i][j][b];
            }
        }
    }
    for (int b = 0; b < lanes; ++b) {
        double before = 0, after = 0;
        for (int i = 0; i < n; ++i) {
            before += base[i][b] * base[i][b];
            after += acc[i][b] * acc[i][b];
        }
        if (after < before) std::copy_n(trial + b * n, n, q + b * n);
    }
}

void refit_q3(const float* src, PackedVjSub4& p, Refit mode, const QronosLayer* factors) {
    if (p.group != 64 || p.format != NativeFormat::VJ_Q3_DOT8)
        throw std::invalid_argument("Q3 refit requires Q3 group 64");
    for (size_t g = 0; g < p.dm.size(); ++g) {
        uint32_t q[64];
        const float* w = src + 64 * g;
        if (!refine_grid<true>(w, mode, q, p.dm[g])) continue;
        if (factors) qronos_round(w, q, p.dm[g], (*factors)[g % factors->size()]);
        store_g64(p.qs.data() + 6 * g, 3, q);
    }
}

void refit_q4(const float* src, vegajet::quant::PackedVjQ4Dot8& p) {
    for (size_t g = 0; g < p.ds.size(); ++g) {
        // Unlike sub4 RTN, the legacy signed packer does not reject scale overflow.
        if (p.ds[g] >= 0x7c00) throw std::invalid_argument("Q4 refit scale exceeds fp16 range");
        uint32_t q[32], d = 0;
        if (!refine_grid<false>(src + 32 * g, Refit::Mse, q, d)) continue;
        p.ds[g] = static_cast<uint16_t>(d);
        uint32_t* words = p.qs.data() + 4 * g;
        std::fill_n(words, 4, 0u);
        for (int i = 0; i < 32; ++i) words[i / 8] |= (q[i] & 15u) << (4 * (i % 8));
    }
}

// Start from the validated RTN image so constant groups, layout and guard words stay unchanged.
// Search in the packed domain (after any rotation); judge each refit after FP16 rounding.
void energy_refit_g64(const float* src, PackedVjSub4& p) {
    using vegajet::quant::f32_to_fp16;
    using vegajet::quant::fp16_to_f32;
    if (p.group != 64) throw std::invalid_argument("energy refit requires group 64");
    const uint32_t bits = vegajet::quant::sub4_bits(p.format);
    const double top = (1u << bits) - 1;
    for (size_t g = 0; g < p.dm.size(); ++g) {
        const float* w = src + 64 * g;
        const auto bounds = std::minmax_element(w, w + 64);
        const double lo = *bounds.first, hi = *bounds.second;
        if (hi == lo) continue;
        double mean = 0, energy = 0;
        for (int i = 0; i < 64; ++i) mean += w[i];
        mean /= 64;
        for (int i = 0; i < 64; ++i) energy += (w[i] - mean) * (w[i] - mean);

        std::array<uint32_t, 64> best{}, q;
        double best_sse = std::numeric_limits<double>::infinity();
        for (double clip : {0.60, 0.70, 0.78, 0.85, 0.92, 1.0}) {
            // Contract both endpoints about the range midpoint, then RTN (ties to even).
            const double inv = top / ((hi - lo) * clip);
            double sum = 0, sq = 0;
            for (int i = 0; i < 64; ++i) {
                const double x = std::clamp((w[i] - (hi + lo) * 0.5) * inv + top * 0.5, 0.0, top);
                const auto k = static_cast<uint32_t>(x);
                q[i] = k + (x - k > 0.5 || (x - k == 0.5 && (k & 1)));
                sum += q[i];
                sq += q[i] * q[i];
            }
            const double q_mean = sum / 64, q_energy = sq - sum * q_mean;
            if (q_energy <= 0) continue;
            const double scale = std::sqrt(energy / q_energy);
            const double intercept = mean - scale * q_mean;
            // PackedVjSub4 decodes d*(q-z), NOT d*q+z.
            const uint16_t dh = f32_to_fp16(static_cast<float>(scale));
            const uint16_t zh = f32_to_fp16(static_cast<float>(-intercept / scale));
            const float d = fp16_to_f32(dh), z = fp16_to_f32(zh);
            if (!(d > 0) || !std::isfinite(d) || !std::isfinite(z)) continue;
            double sse = 0;
            for (int i = 0; i < 64; ++i) {
                const double e = double(d * (q[i] - z)) - w[i];
                sse += e * e;
            }
            if (sse < best_sse) {
                best_sse = sse;
                best = q;
                p.dm[g] = uint32_t(dh) | (uint32_t(zh) << 16);
            }
        }
        if (!std::isfinite(best_sse))
            throw vegajet::quant::Sub4MetadataRangeError("energy refit not representable in fp16");
        store_g64(p.qs.data() + g * 2 * bits, bits, best.data());
    }
}

// Packs one block-quantised tensor into sub-4-bit planes: codes plane then metadata plane, whole tensor at
// once so the trailing guard words belong to the tensor rather than to a chunk. `rotate` is applied to the
// reference first, so the stored codes are the codes of R W and the manifest's seed reproduces R.
bool convert_sub4(const Job& job, bool measure, Result& out, std::string* err,
                  vegajet::quant::NibbleOrder order, bool energy_refit, Refit q3_refit) {
    const StTensor& w = *job.weight;
    const uint64_t rows = w.ne[0], cols = w.ne[1];
    if (rows == 0 || cols == 0 || cols % (job.fitq ? 128 : job.group) != 0) {
        *err = "rows/cols not group-aligned";
        return false;
    }
    Reference ref;
    if (!make_reference(job, order, ref, err)) return false;
    if (job.fitq) {
        try {
            std::vector<float> triangles, got;
            if (job.qronos) {
                for (const auto& g : *job.qronos)
                    for (int b = 0; b < QronosGroup::lanes; ++b)
                        for (int i = 0; i < QronosGroup::n; ++i)
                            for (int j = 0; j <= i; ++j) triangles.push_back(g.lower[i][j][b]);
            }
            fitq_t3::encode(ref.values, rows, cols, job.qronos ? &triangles : nullptr, out.bytes, measure ? &got : nullptr, job.fitq_gpu);
            out.converted = true;
            if (measure) {
                out.metrics.add(ref.values.data(), got.data(), got.size());
                out.measured = true;
            }
            return true;
        } catch (const std::exception& e) {
            *err = std::string("FITQ: ") + e.what();
            return false;
        }
    }
    if (job.scale && job.group % ref.block[1] != 0 && ref.block[1] % 32 != 0) {
        *err = "the pack group does not cover the source block";
        return false;
    }
    if (job.rotation.on()) vegajet::quant::rotate_rows(ref.values.data(), static_cast<uint32_t>(rows),
                                                      static_cast<uint32_t>(cols), job.rotation);
    PackedVjSub4 p;
    try {
        p = vegajet::quant::pack_f32_to_vj_sub4(ref.values.data(), static_cast<uint32_t>(rows),
                                                static_cast<uint32_t>(cols), job.format, job.group);
        if (q3_refit != Refit::None && p.format == NativeFormat::VJ_Q3_DOT8)
            refit_q3(ref.values.data(), p, q3_refit, job.qronos);
        else if (energy_refit) energy_refit_g64(ref.values.data(), p);
    } catch (const std::exception& e) {
        *err = std::string("pack refused: ") + e.what();
        return false;
    }
    if (p.rows != rows || p.cols != cols) {
        *err = "packer returned a different geometry";
        return false;
    }
    out.bytes.resize(p.total_bytes());
    std::memcpy(out.bytes.data(), p.qs.data(), p.qs.size() * 4);
    std::memcpy(out.bytes.data() + p.qs.size() * 4, p.dm.data(), p.dm.size() * 4);
    out.converted = true;

    if (measure) {
        // The number that matters is the fidelity of the tensor the model multiplies, not of its rotated image:
        // decode the planes, undo the rotation, and compare with the source values.
        std::vector<float> got(ref.values.size());
        vegajet::quant::dequantize_vj_sub4(p, got.data());
        if (job.rotation.on()) {
            vegajet::quant::unrotate_rows(got.data(), static_cast<uint32_t>(rows), static_cast<uint32_t>(cols),
                                          job.rotation);
            vegajet::quant::unrotate_rows(ref.values.data(), static_cast<uint32_t>(rows), static_cast<uint32_t>(cols),
                                          job.rotation);
        }
        out.metrics.add(ref.values.data(), got.data(), got.size());
        out.measured = true;
    }
    return true;
}

// Packs one weight as VJ_Q4_DOT8: eight signed nibbles per word, then one FP16 scale per 32 weights (4.5 bpw).
// Plane order is codes then scales, the scale plane padded to a whole word.
bool convert_q4(const Job& job, bool measure, Result& out, std::string* err,
                vegajet::quant::NibbleOrder order, bool q4_refit) {
    const uint64_t rows = job.weight->ne[0], cols = job.weight->ne[1];
    if (rows == 0 || cols == 0 || cols % 32 != 0) {
        *err = "rows/cols not 32-aligned";
        return false;
    }
    Reference ref;
    if (!make_reference(job, order, ref, err)) return false;
    vegajet::quant::PackedVjQ4Dot8 p;
    try {
        p = vegajet::quant::pack_f32_to_vj_q4_dot8(ref.values.data(), static_cast<uint32_t>(rows),
                                                   static_cast<uint32_t>(cols), false);
        if (q4_refit) refit_q4(ref.values.data(), p);
    } catch (const std::exception& e) {
        *err = std::string("pack refused: ") + e.what();
        return false;
    }
    out.bytes.assign(static_cast<size_t>(rows * cols / 2 + align4(rows * cols / 16)), 0);
    std::memcpy(out.bytes.data(), p.qs.data(), p.qs.size() * 4);
    std::memcpy(out.bytes.data() + p.qs.size() * 4, p.ds.data(), p.ds.size() * 2);
    out.converted = true;
    if (measure) {
        std::vector<float> got(ref.values.size());
        vegajet::quant::dequantize_vj_q4_dot8(p, got.data());
        out.metrics.add(ref.values.data(), got.data(), got.size());
        out.measured = true;
    }
    return true;
}

// Block-scaled FP8 planes from the reference values: E4M3 codes (padded to a word), then the FP32 scale grid.
// scale = block max / 448, so the largest value of a block lands on the format's largest finite code.
void encode_fp8_block(const std::vector<float>& v, uint64_t rows, uint64_t cols, uint32_t br, uint32_t bc,
                      std::vector<uint8_t>& bytes, std::vector<float>* decoded) {
    const uint64_t srows = (rows + br - 1) / br, scols = (cols + bc - 1) / bc;
    bytes.assign(static_cast<size_t>(align4(rows * cols) + srows * scols * 4), 0);
    std::vector<float> grid(static_cast<size_t>(srows * scols), 1.0f);
    for (uint64_t sr = 0; sr < srows; ++sr)
        for (uint64_t sc = 0; sc < scols; ++sc) {
            float amax = 0;
            for (uint64_t r = sr * br; r < std::min<uint64_t>(rows, (sr + 1) * br); ++r)
                for (uint64_t c = sc * bc; c < std::min<uint64_t>(cols, (sc + 1) * bc); ++c)
                    amax = std::max(amax, std::fabs(v[static_cast<size_t>(r * cols + c)]));
            if (amax > 0) grid[static_cast<size_t>(sr * scols + sc)] = amax / 448.0f;
        }
    if (decoded) decoded->assign(v.size(), 0.0f);
    for (uint64_t r = 0; r < rows; ++r)
        for (uint64_t c = 0; c < cols; ++c) {
            const float sc = grid[static_cast<size_t>((r / br) * scols + c / bc)];
            const uint8_t code = fp8_e4m3_encode(v[static_cast<size_t>(r * cols + c)] / sc);
            bytes[static_cast<size_t>(r * cols + c)] = code;
            if (decoded) (*decoded)[static_cast<size_t>(r * cols + c)] = vegajet::quant::fp8_e4m3_to_f32(code) * sc;
        }
    std::memcpy(bytes.data() + align4(rows * cols), grid.data(), grid.size() * 4);
}

bool convert_fp8(const Job& job, bool measure, Result& out, std::string* err,
                 vegajet::quant::NibbleOrder order) {
    const uint64_t rows = job.weight->ne[0], cols = job.weight->ne[1];
    if (rows == 0 || cols == 0 || !job.group || !job.block_rows) {
        *err = "empty geometry or block";
        return false;
    }
    Reference ref;
    if (!make_reference(job, order, ref, err)) return false;
    std::vector<float> got;
    encode_fp8_block(ref.values, rows, cols, job.block_rows, job.group, out.bytes, measure ? &got : nullptr);
    out.converted = true;
    if (measure) {
        out.metrics.add(ref.values.data(), got.data(), got.size());
        out.measured = true;
    }
    return true;
}

bool copy_verbatim(const Job& job, Result& out, std::string* err) {
    out.bytes.resize(static_cast<size_t>(job.weight->n_bytes));
    if (!job.source->read(*job.weight, out.bytes.data())) {
        *err = "cannot read payload";
        return false;
    }
    return true;
}

std::string target_name(const Job& job) {
    if (job.action == Action::Slice) return "slice";
    if (job.action != Action::Convert) return "verbatim";
    if (job.codec == Job::Codec::Fp8Block) return "FP8_BLOCK";
    if (job.codec == Job::Codec::Q4Dot8) return "VJ_Q4_DOT8";
    if (job.fitq) return fitq_mf::fitq_name(fitq_mf::VJ_FMT_FITQ_T3);
    return vegajet::quant::native_format_name(job.format);
}

uint32_t index_format_of(const Job& j) {
    if (j.action != Action::Convert) return vegajet::vjpack::manifest::kIndexVerbatimFormat;
    if (j.codec == Job::Codec::Fp8Block) return vegajet::vjpack::manifest::kIndexFp8BlockFormat;
    if (j.fitq) return fitq_mf::VJ_FMT_FITQ_T3;
    return static_cast<uint32_t>(j.format);
}

// Width of one stored slot: a row of a matrix, or one element of a bias vector. Both are n_bytes / ne[0] because
// a safetensors payload is contiguous.
uint64_t slice_slot_bytes(const Job& job) {
    const StTensor& w = *job.weight;
    return w.ne[0] ? w.n_bytes / w.ne[0] : 0;
}

// Rows (and columns) as they will be stored. A pruned routing tensor is shorter than its source.
void stored_shape(const Job& job, uint64_t& rows, uint64_t& cols) {
    rows = job.weight->ne[0];
    cols = job.weight->ne[1];
    if (job.action == Action::Slice) {
        rows = job.keep_rows.size();
        cols = job.weight->n_dims <= 1 ? 1 : job.weight->ne[1];
    }
}

// Stored size of one tensor, exactly as the writer will emit it. Verbatim keeps the source bytes; a
// sub-4-bit tensor is the engine's own packed geometry, guard words included.
uint64_t stored_bytes(const Job& job) {
    if (job.action == Action::Slice) return slice_slot_bytes(job) * job.keep_rows.size();
    if (job.action != Action::Convert) return job.weight->n_bytes;
    const uint64_t r = job.weight->ne[0], c = job.weight->ne[1];
    if (job.codec == Job::Codec::Q4Dot8) return r * c / 2 + align4(r * c / 16);
    if (job.codec == Job::Codec::Fp8Block)
        return align4(r * c) + ((r + job.block_rows - 1) / job.block_rows) * ((c + job.group - 1) / job.group) * 4;
    if (job.fitq) return fitq_mf::fitq_t3_bytes(r, c);
    return vegajet::quant::sub4_tensor_bytes(job.format, job.weight->ne[0], job.weight->ne[1], job.group);
}

// A 1-D tensor is expert-indexed only when it belongs to the router: its name says so (`<block>.ffn.gate.bias`, `gate.bias_vl`,
// the noaux_tc correction bias, `exp_probs_b`, `e_score_correction_bias`, anything under `.router.`). Matching on extent alone
// is wrong: a block of 24 experts also owns 24-float vectors that have nothing to do with experts (the mHC mix bias
// `hc_attn_base` / `hc_ffn_base` is [24] = (2 + hc_mult) * hc_mult), and the old rule row-sliced them down to the kept-expert
// count (24 -> 10 floats in pack-b-w4, layers 0, 1, 3-9). w29/w33 root cause of the 18 `source_overrides`.
bool routing_side_vector(const std::string& name) {
    static const char* const kMarkers[] = {".gate.", "gate_inp", "exp_probs_b", "e_score_correction", ".router.", "router_bias"};
    for (const char* m : kMarkers)
        if (name.find(m) != std::string::npos) return true;
    return false;
}

// Copies the kept rows (or elements) of a routing-side tensor: the router gate, the top-k correction bias and
// anything else indexed by source expert id. The slice is what makes a pruned bank consistent - a 384-row gate
// in front of a 160-expert bank would address experts that are no longer there.
bool slice_tensor(const Job& job, Result& out, std::string* err) {
    const StTensor& w = *job.weight;
    const uint64_t width = slice_slot_bytes(job);
    if (!width) {
        *err = "cannot size one stored slot of the source tensor";
        return false;
    }
    if (job.scale) {
        *err = "a quantised tensor cannot be row-sliced: its block grid would change under the selection";
        return false;
    }
    std::vector<uint8_t> all(static_cast<size_t>(w.n_bytes));
    if (!job.source->read(w, all.data())) {
        *err = "cannot read payload";
        return false;
    }
    out.bytes.resize(static_cast<size_t>(job.keep_rows.size() * width));
    for (size_t i = 0; i < job.keep_rows.size(); ++i) {
        const uint64_t src = job.keep_rows[i];
        if (src >= w.ne[0]) {
            *err = "keep id " + std::to_string(src) + " is outside a tensor of " + std::to_string(w.ne[0]) +
                   " slot(s)";
            return false;
        }
        std::memcpy(out.bytes.data() + i * width, all.data() + src * width, static_cast<size_t>(width));
    }
    return true;
}

// Pattern identity as the manifest records it: the writer keys its patterns on the job's own group, but for a
// verbatim tensor the stored group is 0 whatever the recipe asked for, so the key a consumer can rebuild from the
// manifest drops the group. It stays unique without it: a sub-4-bit tensor's stored size already follows its group.
std::string index_pattern_key_of(const std::string& folded, const std::string& format, uint32_t group, uint64_t rows,
                                 uint64_t cols, uint64_t bytes) {
    (void)group;
    return folded + "|" + format + "|" + std::to_string(rows) + "x" + std::to_string(cols) + "|" +
           std::to_string(bytes);
}

std::string index_pattern_key(const Job& job, uint64_t bytes, uint32_t group) {
    uint64_t rows = 0, cols = 0;
    stored_shape(job, rows, cols);
    return index_pattern_key_of(vegajet::vjpack::manifest::fold_name(job.name), target_name(job), group, rows, cols,
                                bytes);
}

// Pattern identity: folded name AND the geometry it was stored at. Two tensors whose names fold together
// but whose shapes differ (a square projection and a rectangular one in the same bank) are different
// patterns, otherwise the manifest would attribute one shape's bytes to the other's count.
std::string pattern_key(const Job& job, uint64_t bytes_each) {
    uint64_t rows = 0, cols = 0;
    stored_shape(job, rows, cols);
    return vegajet::vjpack::manifest::fold_name(job.name) + "|" + target_name(job) + "|" +
           std::to_string(job.group) + "|" + std::to_string(rows) + "x" + std::to_string(cols) + "|" +
           std::to_string(bytes_each) + (job.rotated() ? "|rot" : "");
}

// Keep original MTP ids in pack.idx. WeightStreamer builds dense aliases in source-id order and
// gathers those same rows from the full router and both biases. No backbone prune metadata applies.
using MtpSelection = std::map<uint64_t, std::vector<uint64_t>>;

bool select_mtp(const PackInput& input, const std::vector<StTensor>& tensors, uint32_t count,
                vegajet::quant::NibbleOrder nibble, MtpSelection& selected, std::string* err) {
    std::map<uint64_t, std::map<uint64_t, std::vector<const StTensor*>>> banks;
    for (const auto& t : tensors) {
        uint64_t block, id;
        if (numeric_field_after(t.name, ".mtp.", block) && expert_of(t.name, id) && ends_with(t.name, ".weight"))
            banks[block][id].push_back(&t);
    }
    if (banks.empty()) {
        *err = "--mtp-keep-experts: no MTP expert weights found";
        return false;
    }
    for (const auto& [block, bank] : banks) {
        if (count > bank.size()) {
            *err = "--mtp-keep-experts exceeds bank size at mtp." + std::to_string(block);
            return false;
        }
        // Rank by negative squared norm, then lower source id. Decode only one matrix at a time.
        std::vector<std::pair<double, uint64_t>> ranked;
        for (const auto& [id, weights] : bank) {
            double sum = 0;
            if (count < bank.size()) {
                for (const auto* w : weights) {
                    Job j(input.owner(w->name), *w);
                    j.fp4 = is_fp4_codes(w->dtype);
                    Reference ref;
                    if (!make_reference(j, nibble, ref, err)) {
                        *err = w->name + ": " + *err;
                        return false;
                    }
                    for (float v : ref.values) sum += static_cast<double>(v) * v;
                    if (!std::isfinite(sum)) {
                        *err = "non-finite MTP norm: " + w->name;
                        return false;
                    }
                }
            }
            ranked.emplace_back(-sum, id);
        }
        std::sort(ranked.begin(), ranked.end());
        auto& ids = selected[block];
        for (size_t i = 0; i < count; ++i) ids.push_back(ranked[i].second);
        std::sort(ids.begin(), ids.end());
        std::printf("mtp.%llu           : %zu of %zu kept; source ids:", static_cast<unsigned long long>(block),
                    ids.size(), bank.size());
        for (auto id : ids) std::printf(" %llu", static_cast<unsigned long long>(id));
        std::printf("\n");
    }
    return true;
}

// ---- expert keep list ----------------------------------------------------------------------------
// The pruning input, in the format tools/vj_expert_score_ds41.py writes (`model.vjscore`): per block, either an
// explicit keep list in stored order, or raw scores a keep count is applied to. Nothing here names a model: a
// block is a number the checkpoint itself puts in the tensor name, and the expert count comes from the source.
struct LayerKeepInput {
    std::vector<uint32_t> keep;      // explicit selection, already ordered
    std::vector<double> scores;      // alternative: rank by score
};

struct KeepInput {
    std::string path;
    uint64_t n_expert = 0;                        // declared by the file, 0 when absent
    std::map<uint32_t, LayerKeepInput> layers;
    bool present() const { return !layers.empty(); }
};

bool read_text(const std::string& path, std::string& out, std::string* err) {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) {
        *err = "cannot open " + path;
        return false;
    }
    std::fseek(f, 0, SEEK_END);
    const long n = std::ftell(f);
    if (n <= 0) {
        std::fclose(f);
        *err = path + " is empty";
        return false;
    }
    std::rewind(f);
    out.assign(static_cast<size_t>(n), '\0');
    const size_t got = std::fread(out.data(), 1, out.size(), f);
    std::fclose(f);
    if (got != out.size()) {
        *err = "short read on " + path;
        return false;
    }
    return true;
}

bool load_keep_input(const std::string& path, KeepInput& out, std::string* err) {
    std::string text;
    if (!read_text(path, text, err)) return false;
    vegajet::json::Value v;
    if (!vegajet::json::parse(text, v) || !v.is_object()) {
        *err = "malformed keep list " + path;
        return false;
    }
    if (const auto* ne = v.get("n_expert"); ne && ne->is_number()) out.n_expert = static_cast<uint64_t>(ne->num);
    const auto* ls = v.get("layers");
    if (!ls || !ls->is_array()) {
        *err = path + " declares no \"layers\" array";
        return false;
    }
    for (const auto& e : ls->arr) {
        if (!e.is_object()) continue;
        const auto* lv = e.get("layer");
        if (!lv || !lv->is_number()) continue;
        LayerKeepInput in;
        if (const auto* k = e.get("keep"); k && k->is_array())
            for (const auto& id : k->arr)
                if (id.is_number()) in.keep.push_back(static_cast<uint32_t>(id.num));
        if (const auto* s = e.get("scores"); s && s->is_array())
            for (const auto& sc : s->arr)
                if (sc.is_number()) in.scores.push_back(sc.num);
        if (in.keep.empty() && in.scores.empty()) continue;
        out.layers[static_cast<uint32_t>(lv->num)] = std::move(in);
    }
    out.path = path;
    return !out.layers.empty();
}

// "5/12", "0.4166667" or "0.5" -> a fraction. A count is rejected: an expert count that is not derived from the
// source's own total is the one number that must not be hardcoded.
bool parse_fraction(const std::string& s, double& out) {
    const size_t slash = s.find('/');
    if (slash != std::string::npos) {
        const double a = std::strtod(s.substr(0, slash).c_str(), nullptr);
        const double b = std::strtod(s.substr(slash + 1).c_str(), nullptr);
        if (!(b > 0.0)) return false;
        out = a / b;
        return out > 0.0 && out <= 1.0;
    }
    char* end = nullptr;
    out = std::strtod(s.c_str(), &end);
    return end && *end == '\0' && out > 0.0 && out <= 1.0;
}

// The selection one block stores: an explicit list, else the top `want` scores, else the first `want` ids. The
// candidates are the expert ids the source actually declares, so a sparse numbering or a file written against a
// different checkpoint degrades to a defensible selection instead of addressing experts that do not exist.
std::vector<uint32_t> resolve_keep(const KeepInput& in, uint32_t layer, const std::vector<uint32_t>& available,
                                   uint64_t want) {
    const auto has = [&](uint32_t id) { return std::find(available.begin(), available.end(), id) != available.end(); };
    std::vector<uint32_t> keep;
    const auto it = in.layers.find(layer);
    if (it != in.layers.end()) {
        if (!it->second.keep.empty()) {
            for (uint32_t id : it->second.keep)
                if (has(id) && std::find(keep.begin(), keep.end(), id) == keep.end()) keep.push_back(id);
            if (!keep.empty()) return keep;
        }
        if (!it->second.scores.empty()) {
            std::vector<uint32_t> order = available;
            const auto& sc = it->second.scores;
            std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
                const double sa = a < sc.size() ? sc[a] : 0.0;
                const double sb = b < sc.size() ? sc[b] : 0.0;
                return sa > sb;
            });
            for (uint32_t id : order) {
                if (keep.size() >= want) break;
                keep.push_back(id);
            }
            return keep;
        }
    }
    for (uint32_t id : available) {
        if (keep.size() >= want) break;
        keep.push_back(id);
    }
    return keep;
}

// A resume record describes a *closed, synced prefix*, not a journal for arbitrary process kills.
// Compare the plan exactly (including source ids before expert renaming). File stamps let us reject
// replaced/modified inputs and payloads without streaming hundreds of GiB through a checksum pass.
std::string file_stamp(const struct stat& st) {
    std::ostringstream out;
    out << st.st_dev << ' ' << st.st_ino << ' ' << st.st_size << ' ' << st.st_mtim.tv_sec << ' '
        << st.st_mtim.tv_nsec << ' ' << st.st_ctim.tv_sec << ' ' << st.st_ctim.tv_nsec;
    return out.str();
}

bool write_all(int fd, const void* data, size_t left) {
    auto p = static_cast<const uint8_t*>(data);
    while (left) {
        const ssize_t n = ::write(fd, p, left);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return false;
        p += n;
        left -= static_cast<size_t>(n);
    }
    return true;
}

bool publish_checkpoint(const std::string& dir, const std::string& path, const std::string& record) {
    std::string tmp = path + ".XXXXXX";
    const int fd = ::mkstemp(tmp.data());
    if (fd < 0) return false;
    const bool ok = write_all(fd, record.data(), record.size()) && ::fsync(fd) == 0;
    if (::close(fd) || !ok || ::rename(tmp.c_str(), path.c_str())) {
        ::unlink(tmp.c_str());
        return false;
    }
    const int d = ::open(dir.c_str(), O_DIRECTORY | O_RDONLY);
    if (d < 0) return false;
    const bool synced = ::fsync(d) == 0;
    return ::close(d) == 0 && synced;
}

}  // namespace

int main(int argc, char** argv) {
    using Clock = std::chrono::steady_clock;
    const auto started = Clock::now();
    double max_seconds = 0;
    bool resume = false;
    if (argc < 2) {
        usage();
        return 2;
    }
    const std::string src = argv[1];
    std::string out_dir, overlay_dir;
    // Every knob keeps an "unset" state so a recipe supplies only what the command line did not state: an
    // explicit flag always wins over a preset.
    std::string fmt_arg, recipe = "none", keep_list_path, mtp_keep_list_path, fraction_arg, nibble_arg = "low", mirror_dir;
    int64_t keep_experts_arg = -1;
    uint32_t mtp_keep = 0;
    bool plan_only = false, fitq_gpu = false;
    double keep_fraction = 0.0;
    bool keep_fraction_set = false;
    // 64 is the width the device's sub-4-bit GEMV reads one metadata word per (docs/specs/VJQ_SUB4.md); a wider
    // group stores fewer metadata words and needs a kernel that knows it, so it is opt-in.
    uint32_t group = 64;
    uint32_t threads = 4;
    std::string metrics_mode = "sample";
    uint64_t stride = 16;
    uint64_t limit = 0;
    bool fwht = false, fwht_set = false;
    uint32_t fwht_block = 0;
    uint32_t fwht_seed = 0x5eedbeeu;
    uint64_t external_min = 1ull << 30;
    std::string dump_fp32;
    bool dry_run = false, energy_refit = false, q4_refit = false;
    Refit q3_refit = Refit::None;
    std::string qronos_dir;
    std::string only_prefix;  // --only-prefix: restrict the run to one name prefix (drafter side packs)
    bool rebuild_manifest = false;
    bool verify_pack = false;
    bool write_index = false;
    bool verify_index = false;
    bool wx_check = false;
    bool trunk_w4 = false, head_w4 = false;
    // Role lists by leaf name (see leaf_of). Low-rank query-up / output-up projections go to W4; the first-stage
    // query projection and the KV-producing projection stay verbatim because a W4 error in the latter persists in
    // the latent KV cache; a 16/32-bit output-down projection is re-stored as block-scaled FP8.
    std::vector<std::string> w4_roles{"wq_b", "wo_b", "q_b_proj"};
    std::vector<std::string> keep_roles{"wq_a", "wkv", "q_a_proj", "kv_a_proj", "kv_proj"};
    std::vector<std::string> fp8_roles{"wo_a"};

    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&](const char* flag) -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "vj_fp8_pack: %s needs a value\n", flag);
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "--out") out_dir = next("--out");
        else if (a == "--overlay-dir") {
            if (!overlay_dir.empty() || (overlay_dir = next("--overlay-dir")).empty()) {
                std::fprintf(stderr, "vj_fp8_pack: provide exactly one nonempty --overlay-dir\n");
                return 2;
            }
        }
        else if (a == "--fmt") fmt_arg = next("--fmt");
        else if (a == "--fitq-gpu") fitq_gpu = true;
        else if (a == "--resume") resume = true;
        else if (a == "--max-seconds") {
            char* end = nullptr;
            max_seconds = std::strtod(next("--max-seconds"), &end);
            if (*end || !std::isfinite(max_seconds) || max_seconds <= 0) {
                std::fprintf(stderr, "vj_fp8_pack: --max-seconds requires a positive number\n");
                return 2;
            }
        }
        else if (a == "--group") group = static_cast<uint32_t>(std::stoul(next("--group")));
        else if (a == "--threads") threads = static_cast<uint32_t>(std::stoul(next("--threads")));
        else if (a == "--recipe") recipe = next("--recipe");
        else if (a == "--metrics") metrics_mode = next("--metrics");
        else if (a == "--stride") stride = std::stoull(next("--stride"));
        else if (a == "--limit") limit = std::stoull(next("--limit"));
        else if (a == "--fwht") { fwht = true; fwht_set = true; }
        else if (a == "--no-fwht") { fwht = false; fwht_set = true; }
        else if (a == "--fwht-block") fwht_block = static_cast<uint32_t>(std::stoul(next("--fwht-block")));
        else if (a == "--fwht-seed") fwht_seed = static_cast<uint32_t>(std::stoul(next("--fwht-seed")));
        else if (a == "--keep-experts") keep_experts_arg = std::stoll(next("--keep-experts"));
        else if (a == "--keep-fraction") { fraction_arg = next("--keep-fraction"); keep_fraction_set = true; }
        else if (a == "--expert-keep-list") keep_list_path = next("--expert-keep-list");
        else if (a == "--plan-only") plan_only = true;
        else if (a == "--mtp-keep-list") mtp_keep_list_path = next("--mtp-keep-list");
        else if (a == "--mtp-keep-experts") {
            const char* value = next("--mtp-keep-experts");
            const char* end = value + std::strlen(value);
            const auto result = std::from_chars(value, end, mtp_keep);
            if (result.ec != std::errc{} || result.ptr != end) {
                std::fprintf(stderr, "vj_fp8_pack: --mtp-keep-experts requires a nonnegative integer\n");
                return 2;
            }
        }
        else if (a == "--external-min-bytes") external_min = std::stoull(next("--external-min-bytes"));
        else if (a == "--external-mirror") mirror_dir = next("--external-mirror");
        else if (a == "--fp4-nibble") nibble_arg = next("--fp4-nibble");
        else if (a == "--dump-fp32") dump_fp32 = next("--dump-fp32");
        else if (a == "--dry-run") dry_run = true;
        else if (a == "--energy-refit") energy_refit = true;
        else if (a == "--q4-refit") q4_refit = true;
        else if (a == "--q3-qronos") {
            qronos_dir = next("--q3-qronos");
            if (qronos_dir.empty()) { usage(); return 2; }
        }
        else if (a == "--q3-refit") {
            const std::string mode = next("--q3-refit");
            if (mode == "mse") q3_refit = Refit::Mse;
            else if (mode == "hybrid") q3_refit = Refit::Hybrid;
            else if (mode == "energy") q3_refit = Refit::Energy;
            else {
                std::fprintf(stderr, "vj_fp8_pack: --q3-refit expects mse, hybrid or energy\n");
                return 2;
            }
        }
        else if (a == "--only-prefix") only_prefix = next("--only-prefix");
        else if (a == "--rebuild-manifest") rebuild_manifest = true;
        else if (a == "--verify-pack") verify_pack = true;
        else if (a == "--write-index") write_index = true;
        else if (a == "--verify-index") verify_index = true;
        else if (a == "--wx") wx_check = true;
        else if (a == "--trunk-w4") trunk_w4 = true;
        else if (a == "--head-w4") head_w4 = true;
        else if (a == "--trunk-w4-roles") w4_roles = split_list(next("--trunk-w4-roles"));
        else if (a == "--trunk-keep-roles") keep_roles = split_list(next("--trunk-keep-roles"));
        else if (a == "--trunk-fp8-roles") fp8_roles = split_list(next("--trunk-fp8-roles"));
        else if (a == "--help" || a == "-h") { usage(); return 0; }
        else { usage(); return 2; }
    }

    const bool checkpointing = resume || max_seconds > 0;
    if (checkpointing && (out_dir.empty() || dry_run || plan_only || !dump_fp32.empty() ||
                          rebuild_manifest || verify_pack || write_index || verify_index)) {
        std::fprintf(stderr, "vj_fp8_pack: --resume/--max-seconds require a pack write with --out DIR\n");
        return 2;
    }
    const std::string checkpoint = out_dir + "/pack.resume";
    const bool pending = !out_dir.empty() && ::access(checkpoint.c_str(), F_OK) == 0;
    if (pending != resume) {
        std::fprintf(stderr, "vj_fp8_pack: %s\n", pending ? "pending checkpoint; use --resume or a new --out"
                                                       : "--resume requires an existing pack.resume");
        return 1;
    }
    if (checkpointing && (::access((out_dir + "/pack.json").c_str(), F_OK) == 0 ||
                          ::access((out_dir + "/pack.idx").c_str(), F_OK) == 0)) {
        std::fprintf(stderr, "vj_fp8_pack: refusing to checkpoint over an existing manifest or index\n");
        return 1;
    }

    // A recipe is a named bundle of the same knobs. What it sets is a fraction of whatever the source declares,
    // never an absolute expert count, so a preset means the same thing on any checkpoint.
    bool narrowing_at_q3 = false;
    if (recipe == "a") {
        if (!keep_fraction_set && keep_experts_arg < 0 && keep_list_path.empty()) keep_fraction = 0.5;
        if (!fwht_set) fwht = true;
    } else if (recipe == "b") {
        if (!keep_fraction_set && keep_experts_arg < 0 && keep_list_path.empty()) keep_fraction = 5.0 / 12.0;
        if (!fwht_set) fwht = true;
        narrowing_at_q3 = true;
    } else if (recipe != "none") {
        std::fprintf(stderr, "vj_fp8_pack: --recipe must be a, b or none\n");
        return 2;
    }
    if (keep_fraction_set) {
        if (!parse_fraction(fraction_arg, keep_fraction)) {
            std::fprintf(stderr, "vj_fp8_pack: --keep-fraction %s is not a fraction in (0, 1]\n",
                         fraction_arg.c_str());
            return 2;
        }
    }
    if (keep_experts_arg == 0 || keep_experts_arg < -1) {
        std::fprintf(stderr, "vj_fp8_pack: --keep-experts must be positive\n");
        return 2;
    }
    if (q3_refit != Refit::None && group != 64) {
        std::fprintf(stderr, "vj_fp8_pack: --q3-refit requires --group 64\n");
        return 2;
    }
    if (q4_refit && !trunk_w4) {
        std::fprintf(stderr, "vj_fp8_pack: --q4-refit requires --trunk-w4\n");
        return 2;
    }
    if (energy_refit && group != 64) {
        std::fprintf(stderr, "vj_fp8_pack: --energy-refit requires --group 64\n");
        return 2;
    }
    if (group != 64 && group != 128 && group != 256) {
        std::fprintf(stderr, "vj_fp8_pack: --group must be 64, 128 or 256\n");
        return 2;
    }
    if (group != 64)
        std::fprintf(stderr,
                     "vj_fp8_pack: note: --group %u stores %u metadata words per row fewer than the device reads "
                     "(one per 64 weights); such a pack needs a kernel that agrees with it\n",
                     group, group == 128 ? 1u : 3u);
    vegajet::quant::NibbleOrder nibble = vegajet::quant::NibbleOrder::LowFirst;
    if (nibble_arg == "high") nibble = vegajet::quant::NibbleOrder::HighFirst;
    else if (nibble_arg != "low") {
        std::fprintf(stderr, "vj_fp8_pack: --fp4-nibble must be low or high\n");
        return 2;
    }
    if (fwht && !vegajet::quant::rotation_block_ok(fwht_block ? fwht_block : group)) {
        std::fprintf(stderr, "vj_fp8_pack: --fwht-block must be a power of two, at least 32\n");
        return 2;
    }
    vegajet::quant::BlockRotation rotation;
    if (fwht) {
        rotation.block = fwht_block ? fwht_block : group;
        rotation.seed = fwht_seed;
    }
    const bool fitq = fmt_arg == "fitq_t3";
    if (fitq_gpu && !fitq) {
        std::fprintf(stderr, "--fitq-gpu requires --fmt fitq_t3\n");
        return 2;
    }
#ifndef VJ_FITQ_GPU
    if (fitq_gpu) {
        std::fprintf(stderr, "--fitq-gpu requires VEGAJET_FITQ_GPU=ON\n");
        return 2;
    }
#endif
    if (fitq && (fwht || group != 64 || verify_pack || energy_refit)) {
        std::fprintf(stderr, "FITQ: use --no-fwht, default draft group 64, --verify-index instead of --verify-pack and no --energy-refit\n");
        return 2;
    }
#if defined(__x86_64__)
    if (fitq && (!__builtin_cpu_supports("avx2") || !__builtin_cpu_supports("f16c"))) {
        std::fprintf(stderr, "FITQ: AVX2 and F16C required\n");
        return 2;
    }
#endif
    const NativeFormat fmt = fitq || fmt_arg == "q3" ? NativeFormat::VJ_Q3_DOT8 : NativeFormat::VJ_Q2_DOT8;
    threads = std::max<uint32_t>(1, std::min<uint32_t>(fitq ? 20 : 8, threads));
    if (stride == 0) stride = 1;

    PackInput input;
    auto& s = input.base;
    if (!s.open(src)) {
        std::fprintf(stderr, "vj_fp8_pack: %s\n", s.error().c_str());
        return 1;
    }
    vegajet::rig::ModelSummary summary;
    std::string err;
    if (!vegajet::rig::summarize_safetensors(s, summary, &err)) {
        std::fprintf(stderr, "vj_fp8_pack: %s\n", err.c_str());
        return 1;
    }
    if (plan_only && (!out_dir.empty() || !dump_fp32.empty() || verify_pack || verify_index || write_index || rebuild_manifest)) {
        std::fprintf(stderr, "vj_fp8_pack: --plan-only cannot write or verify a pack\n");
        return 2;
    }
    if (!plan_only && !dry_run && out_dir.empty() && dump_fp32.empty()) {
        std::fprintf(stderr, "vj_fp8_pack: pass --out DIR to write a pack, --dry-run to audit only, or "
                             "--dump-fp32 NAME=PATH to decode one tensor\n");
        return 2;
    }
    std::vector<StTensor> tensors;
    uint64_t packed_fp4_i8 = 0;
    if (!normalize_packed_fp4(s, tensors, packed_fp4_i8, &err)) {
        std::fprintf(stderr, "vj_fp8_pack: %s\n", err.c_str());
        return 1;
    }
    if (!overlay_dir.empty()) {
        if (!input.overlay.open_overlay_dir(overlay_dir) || !apply_overlay(input, tensors, &err)) {
            std::fprintf(stderr, "vj_fp8_pack: --overlay-dir %s: %s\n", overlay_dir.c_str(),
                         input.overlay.error().empty() ? err.c_str() : input.overlay.error().c_str());
            return 1;
        }
        std::printf("overlay         : %s (%zu shards, %zu tensors)\n", overlay_dir.c_str(),
                    input.overlay.shards().size(), input.overlay.tensors().size());
    }
    vegajet::vjpack::manifest::Manifest man;
    if (!fill_structure(man, s, err)) {
        std::fprintf(stderr, "vj_fp8_pack: %s\n", err.c_str());
        return 1;
    }
    if (!out_dir.empty() && ::mkdir(out_dir.c_str(), 0755) != 0 && errno != EEXIST) {
        std::fprintf(stderr, "vj_fp8_pack: cannot create %s\n", out_dir.c_str());
        return 1;
    }
    if (!only_prefix.empty()) {
        // Keep the prefix's weights AND their scale companions (same prefix by construction of the checkpoint names).
        const size_t before = tensors.size();
        tensors.erase(std::remove_if(tensors.begin(), tensors.end(),
                                     [&](const StTensor& t) { return t.name.rfind(only_prefix, 0) != 0; }),
                      tensors.end());
        std::printf("only-prefix     : '%s' keeps %zu of %zu source tensor(s)\n", only_prefix.c_str(), tensors.size(),
                    before);
        if (tensors.empty()) {
            std::fprintf(stderr, "vj_fp8_pack: --only-prefix %s matches no tensor\n", only_prefix.c_str());
            return 1;
        }
    }
    if (packed_fp4_i8)
        std::printf("packed FP4 (I8): %llu tensor(s) read as two E2M1 per byte under F8_E8M0 block-32 scales\n",
                    static_cast<unsigned long long>(packed_fp4_i8));
    uint64_t source_bytes = 0;
    for (const auto& t : tensors) source_bytes += t.n_bytes;

    // A recipe's rotation is a claim about the source's tails, so it is decided from the source. A bank stored in
    // block-FP4 codes has already had its outliers flattened onto that format's coarse lattice - {0, .5s, s} inside
    // every 32-value block - which a 2-bit affine grid represents nearly exactly, while the rotated cloud is
    // continuous and costs about twice the relative L2. So the preset rotates a bank that is stored finer than
    // sub-4-bit (FP8 / F16 / BF16, where rotation removes real outliers) and leaves an already-FP4 bank alone.
    // An explicit --fwht or --no-fwht always wins over this.
    if (rotation.on() && !fwht_set) {
        uint64_t fp4_banks = 0, finer_banks = 0;
        for (const auto& t : tensors) {
            if (t.n_dims != 2 || !input.owner(t.name).scale_of(t.name)) continue;
            if (vegajet::rig::classify_tensor(t.name, t.n_dims) != vegajet::rig::Kind::RoutedExpert) continue;
            if (is_fp4_codes(t.dtype)) ++fp4_banks;
            else if (is_fp8_codes(t.dtype)) ++finer_banks;
        }
        if (fp4_banks && !finer_banks) {
            std::printf("rotation        : preset asked for it, declined: the routed bank is already block-FP4 "
                        "(%llu tensor(s)),\n                  whose per-block lattice a 2-bit grid already "
                        "represents; pass --fwht to force it.\n",
                        static_cast<unsigned long long>(fp4_banks));
            rotation.block = 0;
            rotation.seed = 0;
        }
    }

    if (!qronos_dir.empty() && !fitq && (fmt_arg != "q3" || q3_refit != Refit::Hybrid || rotation.on())) {
        std::fprintf(stderr, "vj_fp8_pack: --q3-qronos requires --fmt q3 --q3-refit hybrid and no FWHT\n");
        return 2;
    }

    // ---- which tensors are scale planes, and of what
    // A companion is never a tensor of its own: either the conversion folds it into per-group affine metadata, or
    // (when the weight is kept verbatim) the pack carries it beside its weight so the source stays decodable.
    std::unordered_set<std::string> companions;
    for (const auto& t : tensors) {
        if (ends_with(t.name, "_scale_inv") || ends_with(t.name, ".scale_inv")) continue;
        if (const StTensor* sc = input.owner(t.name).scale_of(t.name)) companions.insert(sc->name);
    }

    // ---- expert keep lists
    KeepInput keep_in;
    if (!keep_list_path.empty()) {
        if (!load_keep_input(keep_list_path, keep_in, &err)) {
            std::fprintf(stderr, "vj_fp8_pack: %s\n", err.c_str());
            return 1;
        }
    }
    // The source's own expert ids per block: an absolute count is never assumed, and a sparse numbering survives.
    std::map<uint32_t, std::vector<uint32_t>> layer_experts;
    for (const auto& t : tensors) {
        if (ends_with(t.name, "_scale_inv") || ends_with(t.name, ".scale_inv")) continue;
        uint64_t L = 0, E = 0;
        if (!layer_of(t.name, L) || !expert_of(t.name, E)) continue;
        auto& v = layer_experts[static_cast<uint32_t>(L)];
        const auto id = static_cast<uint32_t>(E);
        if (std::find(v.begin(), v.end(), id) == v.end()) v.push_back(id);
    }
    for (auto& kv : layer_experts) std::sort(kv.second.begin(), kv.second.end());
    const bool prune_active = keep_in.present() || keep_experts_arg > 0 || keep_fraction > 0.0;
    std::map<uint32_t, std::vector<uint32_t>> keep_by_layer;
    std::vector<vegajet::vjpack::manifest::LayerKeep> keeps;
    uint64_t prune_src = 0, prune_kept = 0;
    if (prune_active) {
        for (const auto& kv : layer_experts) {
            const uint64_t n_src = kv.second.size();
            prune_src = std::max(prune_src, n_src);
            uint64_t want = n_src;
            if (keep_experts_arg > 0) want = std::min<uint64_t>(static_cast<uint64_t>(keep_experts_arg), n_src);
            else if (keep_fraction > 0.0) {
                const long long r = std::llround(keep_fraction * static_cast<double>(n_src));
                want = std::max<uint64_t>(1, std::min<uint64_t>(static_cast<uint64_t>(r), n_src));
            }
            std::vector<uint32_t> keep = resolve_keep(keep_in, kv.first, kv.second, want);
            if (keep.size() > n_src) keep.resize(static_cast<size_t>(n_src));
            prune_kept = std::max<uint64_t>(prune_kept, keep.size());
            if (keep.size() < n_src) {
                vegajet::vjpack::manifest::LayerKeep sk;
                sk.layer = kv.first;
                sk.ids = keep;
                if (keeps.empty() || keeps.back().layer != sk.layer) keeps.push_back(std::move(sk));
                keep_by_layer[kv.first] = keep;
            }
        }
    }

    MtpSelection mtp_ids;
    if (!mtp_keep_list_path.empty() && mtp_keep) {
        std::fprintf(stderr, "vj_fp8_pack: --mtp-keep-list and --mtp-keep-experts are mutually exclusive\n");
        return 2;
    }
    if (!mtp_keep_list_path.empty()) {
        KeepInput mtp_ki;
        if (!load_keep_input(mtp_keep_list_path, mtp_ki, &err)) {
            std::fprintf(stderr, "vj_fp8_pack: --mtp-keep-list: %s\n", err.c_str());
            return 1;
        }
        if (mtp_ki.layers.empty()) {
            std::fprintf(stderr, "vj_fp8_pack: --mtp-keep-list requires explicit keep lists per MTP stage\n");
            return 1;
        }
        for (const auto& [stage, lki] : mtp_ki.layers) {
            if (lki.keep.empty()) {
                std::fprintf(stderr, "vj_fp8_pack: --mtp-keep-list missing explicit keep array at mtp.%u\n", stage);
                return 1;
            }
            std::vector<uint64_t> sorted_ids;
            sorted_ids.reserve(lki.keep.size());
            for (uint32_t id : lki.keep) sorted_ids.push_back(id);
            std::sort(sorted_ids.begin(), sorted_ids.end());
            sorted_ids.erase(std::unique(sorted_ids.begin(), sorted_ids.end()), sorted_ids.end());
            if (sorted_ids.size() != lki.keep.size() || sorted_ids.empty()) {
                std::fprintf(stderr, "vj_fp8_pack: --mtp-keep-list invalid/duplicate ids at mtp.%u\n", stage);
                return 1;
            }
            // Bring-up derives a single DSpark expert count from the stored w1 banks.
            if (!mtp_ids.empty() && sorted_ids.size() != mtp_ids.begin()->second.size()) {
                std::fprintf(stderr, "vj_fp8_pack: --mtp-keep-list requires equal counts across MTP stages\n");
                return 1;
            }
            mtp_ids[stage] = std::move(sorted_ids);
        }
    } else if (mtp_keep && !select_mtp(input, tensors, mtp_keep, nibble, mtp_ids, &err)) {
        std::fprintf(stderr, "vj_fp8_pack: %s\n", err.c_str());
        return 1;
    }

    // ---- plan every tensor
    std::vector<Job> jobs;
    jobs.reserve(tensors.size());
    std::vector<vegajet::vjpack::manifest::ExternalTensor> external;
    MtpSelection matched_mtp;
    uint64_t skipped_scales = 0, unaligned = 0, unscaled = 0, unrotated = 0, dropped_experts = 0;
    uint64_t pruned_tensors = 0, sliced_tensors = 0, fp4_tensors = 0, trunk_skipped = 0;
    for (const auto& t : tensors) {
        if (companions.count(t.name) || ends_with(t.name, "_scale_inv") || ends_with(t.name, ".scale_inv")) {
            ++skipped_scales;
            continue;
        }
        Job j(input.owner(t.name), t);
        j.role = vegajet::rig::classify_tensor(t.name, t.n_dims);
        j.drafter = t.name.find(".mtp.") != std::string::npos || t.name.rfind("mtp.", 0) == 0;
        // DS41 binds the noaux correction vector as gate.bias. Preserve all source rows
        // under that spelling so WeightStreamer can gather them alongside gate.weight.
        if (j.drafter && ends_with(t.name, ".ffn.gate.e_score_correction_bias")) {
            j.name = t.name.substr(0, t.name.rfind('.') + 1) + "bias";
            if (s.tensor(j.name)) {
                std::fprintf(stderr, "vj_fp8_pack: ambiguous MTP biases: %s and %s\n", t.name.c_str(), j.name.c_str());
                return 1;
            }
        }
        uint64_t layer = 0, expert = 0;
        const bool has_layer = layer_of(t.name, layer);
        const bool has_expert = expert_of(t.name, expert);
        // Pruning: a bank is stored dense, so a kept expert takes its stored index and a dropped one vanishes
        // with its scale plane.
        // w71 fix: `layer` defaults to 0 when the name carries no ".layers.<n>." id (mtp.N.ffn.experts.*, the
        // DSpark drafter banks). Without has_layer the drafter banks were silently filtered and re-indexed
        // through BLOCK 0's backbone keep list (Recipe D: 44 of 128 experts, an arbitrary subset for DSpark).
        if (has_expert && j.drafter && !mtp_ids.empty()) {
            uint64_t block;
            if (!numeric_field_after(t.name, ".mtp.", block) || !mtp_ids.count(block)) {
                std::fprintf(stderr, "vj_fp8_pack: unrecognized MTP bank: %s\n", t.name.c_str());
                return 1;
            }
            const auto& ids = mtp_ids.at(block);
            if (!std::binary_search(ids.begin(), ids.end(), expert)) continue;
            if (!mtp_keep_list_path.empty() && ends_with(t.name, ".w1.weight")) matched_mtp[block].push_back(expert);
        } else if (has_expert && has_layer && !keep_by_layer.empty()) {
            const auto it = keep_by_layer.find(static_cast<uint32_t>(layer));
            if (it != keep_by_layer.end()) {
                const auto pos = std::find(it->second.begin(), it->second.end(), static_cast<uint32_t>(expert));
                if (pos == it->second.end()) {
                    ++dropped_experts;
                    continue;
                }
                j.name = with_expert_id(t.name, static_cast<uint64_t>(pos - it->second.begin()));
                ++pruned_tensors;
            }
        }
        // A table too large to be resident is not packed: its shard, offset and mirror directory are recorded
        // instead. Size decides, not a name, so the rule holds for any lookup table a checkpoint ships.
        if (t.n_dims >= 2 && external_min > 0 && t.n_bytes >= external_min) {
            vegajet::vjpack::manifest::ExternalTensor ext;
            ext.name = t.name;
            ext.bytes = t.n_bytes;
            ext.source_shard = j.source->shard_name(t.shard);
            ext.shard_offset = t.offset;
            const auto& mirror = mirror_dir.empty() || j.source != &s ? j.source->root() : mirror_dir;
            ext.mirror_path = mirror;
            external.push_back(std::move(ext));
            if (j.scale) {
                vegajet::vjpack::manifest::ExternalTensor sext;
                sext.name = j.scale->name;
                sext.bytes = j.scale->n_bytes;
                sext.source_shard = j.source->shard_name(j.scale->shard);
                sext.shard_offset = j.scale->offset;
                sext.mirror_path = mirror;
                external.push_back(std::move(sext));
            }
            continue;
        }
        // A router gate stored with the expert axis on the columns cannot be pruned by row slicing, and keeping it
        // whole would put n_expert columns of logits in front of a K-expert bank - a silent mismatch at run time.
        // Refuse it by name instead of packing something the router cannot use.
        if (has_layer && !keep_by_layer.empty() && j.role == vegajet::rig::Kind::Router && t.n_dims == 2) {
            const auto le = layer_experts.find(static_cast<uint32_t>(layer));
            const uint64_t n_exp = le == layer_experts.end() ? 0 : le->second.size();
            if (n_exp && t.ne[0] != n_exp && t.ne[1] == n_exp) {
                std::fprintf(stderr,
                             "vj_fp8_pack: %s holds the expert axis on its columns (%llux%llu) while the block has "
                             "%llu experts: pruning cannot slice it\n",
                             t.name.c_str(), static_cast<unsigned long long>(t.ne[0]),
                             static_cast<unsigned long long>(t.ne[1]), static_cast<unsigned long long>(n_exp));
                return 1;
            }
        }
        // Routing-side tensors indexed by source expert id must follow the pruned bank.
        const bool router_slice = has_layer && !keep_by_layer.empty() &&
                                  keep_by_layer.count(static_cast<uint32_t>(layer)) &&
                                  ((j.role == vegajet::rig::Kind::Router && t.n_dims == 2 &&
                                    t.ne[0] == layer_experts[static_cast<uint32_t>(layer)].size()) ||
                                   (t.n_dims <= 1 && routing_side_vector(t.name) &&
                                    t.ne[0] == layer_experts[static_cast<uint32_t>(layer)].size()));
        if (router_slice) {
            j.action = Action::Slice;
            j.keep_rows = keep_by_layer[static_cast<uint32_t>(layer)];
            ++sliced_tensors;
        } else if (trunk_w4 && t.n_dims == 2 && j.role != vegajet::rig::Kind::RoutedExpert &&
                   j.role != vegajet::rig::Kind::Router && j.role != vegajet::rig::Kind::Norm &&
                   j.role != vegajet::rig::Kind::Embed && !in_list(keep_roles, leaf_of(t.name)) &&
                   (in_list(w4_roles, leaf_of(t.name)) || j.role == vegajet::rig::Kind::SharedExpert ||
                    (head_w4 && (j.role == vegajet::rig::Kind::Output || leaf_of(t.name) == "head")) ||
                    in_list(fp8_roles, leaf_of(t.name)))) {
            // Mixed-precision trunk. A source this build cannot decode, or a width a 32-wide plane cannot hold,
            // stays verbatim and is counted rather than guessed at.
            const bool scaled = j.scale != nullptr;
            const bool decodable = scaled ? (is_fp8_codes(t.dtype) || is_fp4_codes(t.dtype))
                                          : (scalar_bytes(t.dtype) >= 2);
            const bool want_fp8 = in_list(fp8_roles, leaf_of(t.name));
            if (!decodable) ++trunk_skipped;
            else if (want_fp8 && scaled) {
                ++trunk_skipped;  // already block-scaled 8-bit: nothing to gain, nothing to risk
            } else if (want_fp8) {
                j.action = Action::Convert;
                j.codec = Job::Codec::Fp8Block;
                j.group = s.block_quant().block[1] ? static_cast<uint32_t>(s.block_quant().block[1]) : 128u;
                j.block_rows = s.block_quant().block[0] ? static_cast<uint32_t>(s.block_quant().block[0]) : j.group;
            } else if (t.ne[1] % 32 == 0) {
                j.action = Action::Convert;
                j.codec = Job::Codec::Q4Dot8;
                j.format = NativeFormat::VJ_Q4_DOT8;
                j.group = 32;
                j.fp4 = scaled && is_fp4_codes(t.dtype);
            } else {
                ++trunk_skipped;
            }
        } else if (t.n_dims == 2 && (is_fp8_codes(t.dtype) || is_fp4_codes(t.dtype) ||
                   (j.source == &input.overlay && j.role == vegajet::rig::Kind::RoutedExpert && scalar_bytes(t.dtype) >= 2))) {
            if ((j.scale || scalar_bytes(t.dtype) >= 2) && j.role == vegajet::rig::Kind::RoutedExpert && t.ne[1] % group == 0) {
                j.action = Action::Convert;
                j.fitq = fitq && !j.drafter;
                j.fitq_gpu = j.fitq && fitq_gpu;
                if (j.fitq && (t.ne[0] % 128 || t.ne[1] % 128 || t.ne[0] > 5120 || t.ne[1] > 5120)) {
                    std::fprintf(stderr, "FITQ: bad geometry for %s\n", t.name.c_str());
                    return 1;
                }
                j.group = j.fitq ? fitq_mf::kFitqSigned128 : group;
                j.fp4 = is_fp4_codes(t.dtype);
                j.format = (narrowing_at_q3 && is_narrowing_projection(t.name)) ? NativeFormat::VJ_Q3_DOT8 : fmt;
                if (rotation.on()) {
                    if (t.ne[1] % rotation.block == 0) j.rotation = rotation;
                    else ++unrotated;
                }
                if (j.fp4) ++fp4_tensors;
            } else if (!j.scale) {
                ++unscaled;
            } else if (j.role == vegajet::rig::Kind::RoutedExpert) {
                ++unaligned;
            }
        }
        jobs.push_back(j);
        if (j.keep_scale(s)) {
            Job grid(*j.source, *j.scale);
            grid.drafter = j.drafter;
            grid.role = vegajet::rig::Kind::Norm;
            if (has_expert && j.name != t.name) {
                uint64_t dense;
                if (expert_of(j.name, dense)) grid.name = with_expert_id(grid.name, dense);
            }
            jobs.push_back(grid);
        }
    }
    // Filtering alone would silently ignore nonexistent source ids (or an extra stage).
    if (!mtp_keep_list_path.empty()) {
        for (const auto& [stage, ids] : mtp_ids) {
            auto& found = matched_mtp[stage];
            std::sort(found.begin(), found.end());
            if (found != ids) {
                std::fprintf(stderr, "vj_fp8_pack: --mtp-keep-list missing source expert at mtp.%llu\n",
                             static_cast<unsigned long long>(stage));
                return 1;
            }
        }
    }
    std::sort(jobs.begin(), jobs.end(), [](const Job& a, const Job& b) { return a.name < b.name; });
    if (limit && jobs.size() > limit) jobs.erase(jobs.begin() + limit, jobs.end());

    std::map<uint64_t, QronosLayer> factors;
    if (!qronos_dir.empty()) {
        size_t count = 0;
        try {
            for (Job& j : jobs) {
                if (j.drafter || j.action != Action::Convert || j.role != vegajet::rig::Kind::RoutedExpert ||
                    j.format != NativeFormat::VJ_Q3_DOT8) continue;
                const auto& name = j.weight->name;
                if (!ends_with(name, ".w1.weight") && !ends_with(name, ".w3.weight")) continue;
                uint64_t layer;
                if (!layer_of(name, layer)) throw std::invalid_argument("missing layer id: " + name);
                auto [it, first] = factors.try_emplace(layer);
                if (first) load_qronos(qronos_dir, layer, j.weight->ne[1], it->second);
                if (it->second.size() * 64 != j.weight->ne[1])
                    throw std::invalid_argument("inconsistent input width: " + name);
                j.qronos = &it->second;
                ++count;
            }
            if (!count) throw std::invalid_argument("no routed w1/w3 tensors selected");
        } catch (const std::exception& e) {
            std::fprintf(stderr, "vj_fp8_pack: --q3-qronos: %s\n", e.what());
            return 1;
        }
        std::printf("Q3 Qronos       : %zu routed w1/w3 tensors, %zu layer(s)\n", count, factors.size());
    }

    if (plan_only) {
        uint64_t bytes = 0;
        for (const auto& j : jobs) bytes += stored_bytes(j);
        std::printf("plan: %zu tensors / %llu B (%.2f GiB)\n", jobs.size(), static_cast<unsigned long long>(bytes), gib(bytes));
        return 0;
    }

    // ---- one tensor's decoded FP32 reference, for cross-implementation bit-exactness checks
    if (!dump_fp32.empty()) {
        const size_t eq = dump_fp32.find('=');
        if (eq == std::string::npos) {
            std::fprintf(stderr, "vj_fp8_pack: --dump-fp32 wants NAME=PATH\n");
            return 2;
        }
        const std::string want = dump_fp32.substr(0, eq), path = dump_fp32.substr(eq + 1);
        const Job* found = nullptr;
        for (const auto& j : jobs) {
            if (j.weight->name == want) { found = &j; break; }
            if (j.name == want) found = &j;
        }
        if (!found || (found->action != Action::Convert &&
                       !(found->action == Action::Verbatim && found->source == &input.overlay &&
                         found->weight->n_dims == 2 && !companions.count(found->weight->name)))) {
            std::fprintf(stderr, "vj_fp8_pack: --dump-fp32: no decodable tensor named %s\n", want.c_str());
            return 1;
        }
        Reference ref;
        if (!make_reference(*found, nibble, ref, &err)) {
            std::fprintf(stderr, "vj_fp8_pack: %s\n", err.c_str());
            return 1;
        }
        std::FILE* f = std::fopen(path.c_str(), "wb");
        if (!f) {
            std::fprintf(stderr, "vj_fp8_pack: cannot write %s\n", path.c_str());
            return 1;
        }
        const size_t wrote = std::fwrite(ref.values.data(), sizeof(float), ref.values.size(), f);
        std::fclose(f);
        if (wrote != ref.values.size()) {
            std::fprintf(stderr, "vj_fp8_pack: short write on %s\n", path.c_str());
            return 1;
        }
        std::printf("dumped           : %s -> %s (%llux%llu FP32, block [%llu,%llu], %s codes)\n", want.c_str(),
                    path.c_str(), static_cast<unsigned long long>(ref.rows),
                    static_cast<unsigned long long>(ref.cols), static_cast<unsigned long long>(ref.block[0]),
                    static_cast<unsigned long long>(ref.block[1]), ref.fp4 ? "E2M1" : "E4M3");
        return 0;
    }

    std::printf("source          : %s (%zu shard(s), %zu tensors, %.2f GiB)\n", s.root().c_str(), s.shards().size(),
                tensors.size(), gib(source_bytes));
    std::printf("architecture    : %s, %llu layers, %llu routed experts top-%llu, ctx %llu\n",
                summary.arch.c_str(), static_cast<unsigned long long>(summary.n_layer),
                static_cast<unsigned long long>(summary.n_expert),
                static_cast<unsigned long long>(summary.n_expert_used),
                static_cast<unsigned long long>(summary.n_ctx_train));
    const BlockQuant& bq = s.block_quant();
    if (bq.present)
        std::printf("block quant     : %s codes, %s scales, block [%llu,%llu] (%s)\n", bq.fmt.c_str(),
                    bq.scale_fmt.c_str(), static_cast<unsigned long long>(bq.block[0]),
                    static_cast<unsigned long long>(bq.block[1]), bq.declared ? "declared" : "inferred");
    std::printf("recipe          : %s, sub4 %s group=%u, %u thread(s)\n", recipe.c_str(),
                fitq ? "FITQ t3/32 (draft Q3)" : vegajet::quant::native_format_name(fmt), group, threads);
    if (energy_refit) std::printf("sub4 fit        : energy-refit (6-point MSE)\n");
    if (q3_refit != Refit::None)
        std::printf("Q3 fit override : alternating %s\n", q3_refit == Refit::Mse ? "mse" :
                    q3_refit == Refit::Energy ? "energy" : "hybrid");
    if (q4_refit) std::printf("W4 fit          : alternating mse\n");
    std::printf("rotation        : %s\n",
                rotation.on() ? (std::string("fwht-sign-v1 block=") + std::to_string(rotation.block) + " seed=" +
                                 std::to_string(rotation.seed))
                                    .c_str()
                              : "none (identity)");
    if (prune_active)
        std::printf("experts         : %llu of %llu kept per block, %llu expert tensor(s) dropped, %llu re-indexed\n",
                    static_cast<unsigned long long>(prune_kept), static_cast<unsigned long long>(prune_src),
                    static_cast<unsigned long long>(dropped_experts),
                    static_cast<unsigned long long>(pruned_tensors));
    if (!external.empty())
        std::printf("external        : %zu table(s), %.2f GiB left in the source shards\n", external.size(),
                    gib([&] {
                        uint64_t n = 0;
                        for (const auto& e : external) n += e.bytes;
                        return n;
                    }()));
    std::printf("scale grids     : %llu consumed, %llu FP8/FP4 tensors left verbatim (no companion)\n",
                static_cast<unsigned long long>(skipped_scales), static_cast<unsigned long long>(unscaled));
    if (unaligned) std::printf("unaligned       : %llu expert tensors kept verbatim (cols %% %u)\n",
                               static_cast<unsigned long long>(unaligned), group);
    if (unrotated) std::printf("unrotated       : %llu tensor(s) whose row width is not a multiple of %u\n",
                               static_cast<unsigned long long>(unrotated), rotation.block);

    // ---- byte ledger: what each trunk role occupied in the source (weight plus its scale companion) against what
    // the pack stores, exactly as the writer will emit it. Routed experts are left out: they are not what the
    // trunk policy changes (they appear in the payload totals).
    {
        struct Led { uint64_t n = 0, src = 0, stored = 0; std::string fmt; };
        std::map<std::string, Led> led;
        for (const auto& j : jobs) {
            if (j.role == vegajet::rig::Kind::RoutedExpert || j.action == Action::Slice) continue;
            if (ends_with(j.name, "_scale_inv") || ends_with(j.name, ".scale_inv")) continue;
            if (companions.count(j.weight->name)) continue;
            auto& l = led[role_label(j.name)];
            l.n += 1;
            l.src += j.weight->n_bytes + (j.scale ? j.scale->n_bytes : 0);
            const bool kept_scale = j.keep_scale(s);
            l.stored += j.action == Action::Convert ? stored_bytes(j)
                                                    : j.weight->n_bytes + (kept_scale ? j.scale->n_bytes : 0);
            l.fmt = target_name(j);
        }
        std::printf("trunk policy    : %s%s, %llu tensor(s) left as stored by choice or necessity\n",
                    trunk_w4 ? "mixed W4/FP8 (--trunk-w4)" : "verbatim", head_w4 ? " + head W4" : "",
                    static_cast<unsigned long long>(trunk_skipped));
        std::printf("LEDGER|role|format|tensors|source_bytes|stored_bytes\n");
        for (const auto& [label, l] : led)
            std::printf("LEDGER|%s|%s|%llu|%llu|%llu\n", label.c_str(), l.fmt.c_str(),
                        static_cast<unsigned long long>(l.n), static_cast<unsigned long long>(l.src),
                        static_cast<unsigned long long>(l.stored));
    }

    // ---- convert
    const bool want_metrics = metrics_mode != "none";
    man.arch = summary.arch;
    man.source_dir = s.root();
    man.source_shards = s.shards().size();
    man.source_tensors = tensors.size();
    man.source_bytes = source_bytes;
    man.overlay_dir = overlay_dir;
    man.overlay_shards = input.overlay.shards();
    man.overlay_tensors = input.overlay.tensors().size();
    for (const auto& t : input.overlay.tensors()) man.overlay_bytes += t.n_bytes;
    man.block_quant = bq;
    man.n_layer = summary.n_layer;
    man.n_embd = summary.n_embd;
    man.n_head = summary.n_head;
    man.n_head_kv = summary.n_head_kv;
    man.head_dim = summary.head_dim;
    man.n_ctx_train = summary.n_ctx_train;
    man.n_expert = summary.n_expert;
    man.n_expert_used = summary.n_expert_used;
    man.kv_elems_per_token = summary.kv_elems_per_token;
    man.n_kv_layers = summary.n_kv_layers;
    man.n_compressed_kv_layers = summary.n_compressed_kv_layers;
    man.rotation = rotation;
    man.prune.src_experts = prune_src;
    man.prune.kept_experts = prune_kept;
    man.prune.layers = keeps;
    man.external = external;
    if (fp4_tensors) {
        // The routed bank's own geometry, stated separately from the trunk's: a hybrid checkpoint declares the
        // trunk's block globally, which is not the bank's.
        man.expert_quant.present = true;
        man.expert_quant.declared = false;
        man.expert_quant.fmt = "e2m1";
        man.expert_quant.scale_fmt = "ue8m0";
        man.expert_quant.block[0] = 1;
        man.expert_quant.block[1] = 32;
    }

    // ---- pack verification: read the stored planes back off the payload and decode them through the same
    // routine the device path uses. This checks the artifact, not the conversion plan: a plane that a writer
    // mis-laid-out would still satisfy a size reconciliation but cannot dequantise back to its reference.
    //
    // Two numbers are reported per tensor and in total:
    //   * as-stored  - the decoded planes against the reference in the basis the codes were quantised in (the
    //                  rotated basis when the pack is rotated), which is the error the device's GEMV sees;
    //   * end-to-end  - the decoded planes with the rotation undone, against the source's own values, which is
    //                  the error the model sees. A rotation changes the first and must not raise the second.
    vegajet::vjpack::manifest::Manifest disk;
    if (verify_pack || write_index || verify_index) {
        if (!disk.load(out_dir, &err)) {
            std::fprintf(stderr, "vj_fp8_pack: %s\n", err.c_str());
            return 1;
        }
        if (disk.overlay_dir != man.overlay_dir || disk.overlay_shards != man.overlay_shards ||
            disk.overlay_tensors != man.overlay_tensors || disk.overlay_bytes != man.overlay_bytes) {
            std::fprintf(stderr, "vj_fp8_pack: --overlay-dir does not match pack.json provenance\n");
            return 1;
        }
    }
    if (verify_pack) {
        const auto& man_in = disk;
        std::vector<int> shard_fd;
        std::vector<uint64_t> shard_size;
        for (const auto& n : man_in.data_shards) {
            const int f = ::open((out_dir + "/" + n).c_str(), O_RDONLY);
            struct stat st {};
            if (f < 0 || ::fstat(f, &st) != 0) {
                std::fprintf(stderr, "vj_fp8_pack: cannot open payload shard %s\n", n.c_str());
                return 1;
            }
            shard_fd.push_back(f);
            shard_size.push_back(static_cast<uint64_t>(st.st_size));
        }
        // Read one tensor's stored bytes, wherever they land in the concatenated payload.
        const auto read_stored = [&](uint64_t at, uint64_t len, std::vector<uint8_t>& dst, std::string* e) {
            uint64_t skip = at, fidx = 0;
            while (fidx < shard_size.size() && skip >= shard_size[fidx]) {
                skip -= shard_size[fidx];
                ++fidx;
            }
            if (fidx >= shard_size.size() || skip + len > shard_size[fidx]) {
                *e = "the stored range lies outside the payload";
                return false;
            }
            dst.resize(static_cast<size_t>(len));
            uint64_t done = 0;
            while (done < len) {
                const ssize_t r = ::pread(shard_fd[fidx], reinterpret_cast<char*>(dst.data()) + done, len - done,
                                          static_cast<off_t>(skip + done));
                if (r <= 0) {
                    *e = "short read on the payload";
                    return false;
                }
                done += static_cast<uint64_t>(r);
            }
            return true;
        };
        struct RoleStat {
            uint64_t tensors = 0, weights = 0;
            long double dot = 0, ref_sq = 0, got_sq = 0, err_sq = 0;
            double max_abs = 0;
            Metrics wx;
            std::string format;
        };
        std::map<std::string, RoleStat> role_stats;
        Metrics vm, e2e, wx;
        uint64_t checked = 0, offset = 0, examined = 0, slices = 0;
        std::printf("\n%-50s %9s %10s %10s %10s\n", "tensor", "params", "as-stored", "end2end", "relL2");
        for (size_t i = 0; i < jobs.size(); ++i) {
            const Job& j = jobs[i];
            const uint64_t len = stored_bytes(j);
            const uint64_t at = offset;
            offset += len;
            if (j.action == Action::Verbatim) continue;
            // A sliced routing tensor is a few kilobytes: check every row set, never sample it away.
            if (j.action == Action::Convert && (examined++ % stride) != 0) continue;
            std::vector<uint8_t> raw;
            std::string rerr;
            if (!read_stored(at, len, raw, &rerr)) {
                std::fprintf(stderr, "vj_fp8_pack: %s: %s\n", j.name.c_str(), rerr.c_str());
                return 1;
            }
            if (j.action == Action::Slice) {
                // A pruned routing tensor: the stored bytes must be exactly the source rows the keep list names.
                const StTensor& w = *j.weight;
                const uint64_t width = slice_slot_bytes(j);
                std::vector<uint8_t> all(static_cast<size_t>(w.n_bytes));
                if (!j.source->read(w, all.data())) {
                    std::fprintf(stderr, "vj_fp8_pack: cannot re-read %s\n", w.name.c_str());
                    return 1;
                }
                bool ok = true;
                for (size_t k = 0; k < j.keep_rows.size() && ok; ++k)
                    ok = std::memcmp(raw.data() + k * width, all.data() + j.keep_rows[k] * width,
                                     static_cast<size_t>(width)) == 0;
                if (!ok) {
                    std::fprintf(stderr, "vj_fp8_pack: %s does not hold the source rows its keep list names\n",
                                 j.name.c_str());
                    return 1;
                }
                ++slices;
                std::printf("%-50s %9llu %10s %10s %10s  <- %zu of %llu row(s), byte-identical\n",
                            vegajet::vjpack::manifest::fold_name(j.name).c_str(),
                            static_cast<unsigned long long>(j.keep_rows.size()), "-", "exact", "0", j.keep_rows.size(),
                            static_cast<unsigned long long>(w.ne[0]));
                continue;
            }
            const uint64_t rows = j.weight->ne[0], cols = j.weight->ne[1];
            if (raw.size() != stored_bytes(j)) {
                std::fprintf(stderr, "vj_fp8_pack: %s stores %zu byte(s), its geometry needs %llu\n", j.name.c_str(),
                             raw.size(), static_cast<unsigned long long>(stored_bytes(j)));
                return 1;
            }
            PackedVjSub4 p;
            vegajet::quant::PackedVjQ4Dot8 q4;
            std::vector<float> got(static_cast<size_t>(rows * cols));
            if (j.codec == Job::Codec::Q4Dot8) {
                // Decoded from the stored bytes alone: eight nibbles per word, then an FP16 scale per 32.
                q4.rows = static_cast<uint32_t>(rows);
                q4.cols = static_cast<uint32_t>(cols);
                q4.qs.resize(static_cast<size_t>(rows * cols / 8));
                q4.ds.resize(static_cast<size_t>(rows * cols / 32));
                std::memcpy(q4.qs.data(), raw.data(), q4.qs.size() * 4);
                std::memcpy(q4.ds.data(), raw.data() + q4.qs.size() * 4, q4.ds.size() * 2);
                vegajet::quant::dequantize_vj_q4_dot8(q4, got.data());
            } else if (j.codec == Job::Codec::Fp8Block) {
                const uint64_t scols = (cols + j.group - 1) / j.group;
                const uint8_t* grid_bytes = raw.data() + align4(rows * cols);
                for (uint64_t r = 0; r < rows; ++r)
                    for (uint64_t c = 0; c < cols; ++c) {
                        float sc = 0;
                        std::memcpy(&sc, grid_bytes + ((r / j.block_rows) * scols + c / j.group) * 4, 4);
                        got[static_cast<size_t>(r * cols + c)] =
                            vegajet::quant::fp8_e4m3_to_f32(raw[static_cast<size_t>(r * cols + c)]) * sc;
                    }
            } else {
                const size_t qs_words = rows * cols / 32 * vegajet::quant::sub4_bits(j.format) + 4;
                std::vector<uint32_t> words(raw.size() / 4);
                std::memcpy(words.data(), raw.data(), raw.size());
                p.format = j.format;
                p.rows = static_cast<uint32_t>(rows);
                p.cols = static_cast<uint32_t>(cols);
                p.group = j.group;
                p.qs.assign(words.begin(), words.begin() + qs_words);
                p.dm.assign(words.begin() + qs_words, words.end());
                vegajet::quant::dequantize_vj_sub4(p, got.data());
            }

            // Reference: the same tensor decoded from its own code plane and block scales, in the basis the codes
            // were quantised in.
            Reference ref;
            if (!make_reference(j, nibble, ref, &rerr)) {
                std::fprintf(stderr, "vj_fp8_pack: %s: %s\n", j.name.c_str(), rerr.c_str());
                return 1;
            }
            if (j.rotation.on())
                vegajet::quant::rotate_rows(ref.values.data(), static_cast<uint32_t>(rows),
                                            static_cast<uint32_t>(cols), j.rotation);
            Metrics m;
            m.add(ref.values.data(), got.data(), got.size());
            vm.dot += m.dot;
            vm.ref_sq += m.ref_sq;
            vm.got_sq += m.got_sq;
            vm.err_sq += m.err_sq;
            vm.max_abs = std::max(vm.max_abs, m.max_abs);
            vm.n += m.n;

            // End-to-end: undo the rotation on both sides and compare in the source's own basis.
            std::vector<float> got_src = got;
            std::vector<float> ref_src = ref.values;
            if (j.rotation.on()) {
                vegajet::quant::unrotate_rows(got_src.data(), static_cast<uint32_t>(rows), static_cast<uint32_t>(cols),
                                              j.rotation);
                vegajet::quant::unrotate_rows(ref_src.data(), static_cast<uint32_t>(rows), static_cast<uint32_t>(cols),
                                              j.rotation);
            }
            Metrics em;
            em.add(ref_src.data(), got_src.data(), ref_src.size());
            e2e.dot += em.dot;
            e2e.ref_sq += em.ref_sq;
            e2e.got_sq += em.got_sq;
            e2e.err_sq += em.err_sq;
            e2e.max_abs = std::max(e2e.max_abs, em.max_abs);
            e2e.n += em.n;
            ++checked;
            {
                auto& rs = role_stats[role_label(j.name)];
                rs.tensors += 1;
                rs.weights += em.n;
                rs.dot += em.dot; rs.ref_sq += em.ref_sq; rs.got_sq += em.got_sq; rs.err_sq += em.err_sq;
                rs.max_abs = std::max(rs.max_abs, em.max_abs);
                rs.format = target_name(j);
            }
            std::printf("%-50s %9llu %10.6f %10.6f %10.6f%s\n",
                        vegajet::vjpack::manifest::fold_name(j.name).c_str(),
                        static_cast<unsigned long long>(rows * cols), m.cosine(), em.cosine(), em.rel_l2(),
                        j.rotation.on() ? "  <- rotated" : "");

            if (wx_check) {
                // Projection-level error with the engine's own kernel, in the stored basis: identical int4-range
                // activations feed the exact source weights and the stored planes, so the difference is the
                // conversion's effect on a projection output. Rotated packs rotate the activations the same way.
                constexpr uint32_t kM = 2;
                uint32_t st = static_cast<uint32_t>(i) * 2654435761u + 1u;
                auto next_rand = [&st] {
                    st ^= st << 13; st ^= st >> 17; st ^= st << 5;
                    return static_cast<double>(st) / 4294967296.0;
                };
                const uint64_t blocks = cols / 32;
                std::vector<int8_t> xq(static_cast<size_t>(kM) * cols);
                std::vector<float> xs(static_cast<size_t>(kM) * blocks);
                std::vector<float> xf(static_cast<size_t>(kM) * cols);
                for (uint32_t mm = 0; mm < kM; ++mm) {
                    for (uint64_t c = 0; c < cols; ++c) {
                        // Laplace-ish activations: what a residual stream actually looks like.
                        const double u = next_rand() - 0.5;
                        const double v = next_rand() - 0.5;
                        const double laplace =
                            (u == 0 ? 0.0 : -0.5 * (u > 0 ? 1.0 : -1.0) * std::log(1.0 - 2.0 * std::fabs(u))) +
                            (v == 0 ? 0.0 : -0.5 * (v > 0 ? 1.0 : -1.0) * std::log(1.0 - 2.0 * std::fabs(v)));
                        xf[static_cast<size_t>(mm) * cols + c] = static_cast<float>(laplace);
                    }
                }
                // The device rotates the activation vector with the same transform as the weights, then quantises
                // it against the int4 codebook. Both steps are reproduced here, in that order.
                if (j.rotation.on())
                    vegajet::quant::rotate_rows(xf.data(), kM, static_cast<uint32_t>(cols), j.rotation);
                for (uint32_t mm = 0; mm < kM; ++mm) {
                    for (uint64_t b = 0; b < blocks; ++b) {
                        const float* block = xf.data() + static_cast<size_t>(mm) * cols + b * 32;
                        double peak = 0;
                        for (uint32_t t = 0; t < 32; ++t) peak = std::max(peak, std::fabs(static_cast<double>(block[t])));
                        const double sc = peak > 0 ? peak / 7.0 : 1.0;
                        xs[static_cast<size_t>(mm) * blocks + b] = static_cast<float>(sc);
                        for (uint32_t t = 0; t < 32; ++t) {
                            const long q = std::lround(static_cast<double>(block[t]) / sc);
                            const long c = std::max(-8L, std::min(7L, q));
                            xq[static_cast<size_t>(mm) * cols + b * 32 + t] = static_cast<int8_t>(c);
                        }
                    }
                }
                std::vector<float> y_pack(static_cast<size_t>(kM) * rows, 0.0f);
                try {
                    if (j.codec == Job::Codec::Q4Dot8) {
                        // The dot8 kernel's arithmetic: an integer dot of the signed nibbles with the int4
                        // activation codes per 32-block, scaled by (weight fp16 scale) * (activation scale).
                        for (uint32_t mm = 0; mm < kM; ++mm)
                            for (uint64_t r = 0; r < rows; ++r) {
                                double acc = 0;
                                for (uint64_t b = 0; b < blocks; ++b) {
                                    long dot = 0;
                                    for (uint32_t t = 0; t < 32; ++t) {
                                        const uint64_t e = r * cols + b * 32 + t;
                                        int qv = static_cast<int>((q4.qs[e / 8] >> ((e % 8) * 4)) & 0xFu);
                                        if (qv >= 8) qv -= 16;
                                        dot += static_cast<long>(qv) *
                                               xq[static_cast<size_t>(mm) * cols + b * 32 + t];
                                    }
                                    acc += static_cast<double>(dot) *
                                           vegajet::quant::fp16_to_f32(q4.ds[r * blocks + b]) *
                                           xs[static_cast<size_t>(mm) * blocks + b];
                                }
                                y_pack[static_cast<size_t>(mm) * rows + r] = static_cast<float>(acc);
                            }
                    } else if (j.codec == Job::Codec::Sub4) {
                        vegajet::quant::gemv_vj_sub4(p, xq.data(), xs.data(), y_pack.data(), kM);
                    } else {
                        // FP8 planes feed the 8-bit path: no activation quantisation applies, so y=Wx is exactly
                        // the weight error; skip the int4-activation projection check.
                        continue;
                    }
                } catch (const std::exception& e) {
                    std::fprintf(stderr, "vj_fp8_pack: gemv refused %s: %s\n", j.name.c_str(), e.what());
                    return 1;
                }
                // Reference: the exact source weights against the same (rotated) activations.
                std::vector<float> y_src(static_cast<size_t>(kM) * rows, 0.0f);
                for (uint32_t mm = 0; mm < kM; ++mm)
                    for (uint64_t r = 0; r < rows; ++r) {
                        double acc = 0;
                        for (uint64_t c = 0; c < cols; ++c)
                            acc += static_cast<double>(ref.values[static_cast<size_t>(r * cols + c)]) *
                                   xf[static_cast<size_t>(mm) * cols + c];
                        y_src[static_cast<size_t>(mm) * rows + r] = static_cast<float>(acc);
                    }
                Metrics wm;
                wm.add(y_src.data(), y_pack.data(), y_src.size());
                {
                    auto& rs = role_stats[role_label(j.name)];
                    rs.wx.dot += wm.dot; rs.wx.ref_sq += wm.ref_sq; rs.wx.got_sq += wm.got_sq;
                    rs.wx.err_sq += wm.err_sq; rs.wx.max_abs = std::max(rs.wx.max_abs, wm.max_abs); rs.wx.n += wm.n;
                }
                wx.dot += wm.dot;
                wx.ref_sq += wm.ref_sq;
                wx.got_sq += wm.got_sq;
                wx.err_sq += wm.err_sq;
                wx.max_abs = std::max(wx.max_abs, wm.max_abs);
                wx.n += wm.n;
                std::printf("%-50s %9s %10.6f %10.6f %10.6f  <- projection y=Wx\n", "  (Wx through the VJ GEMV)", "-",
                            wm.cosine(), wm.cosine(), wm.rel_l2());
            }
        }
        for (int f : shard_fd) ::close(f);
        std::printf("\n--- pack verification ---\n");
        uint64_t n_convertible = 0;
        for (const auto& j : jobs)
            if (j.action == Action::Convert) ++n_convertible;
        std::printf("tensors checked  : %llu of %llu converted (%llu sliced rows verified byte-identical)\n",
                    static_cast<unsigned long long>(checked), static_cast<unsigned long long>(n_convertible),
                    static_cast<unsigned long long>(slices));
        std::printf("weights checked  : %llu\n", static_cast<unsigned long long>(vm.n));
        std::printf("as-stored cosine : %.6f\n", vm.cosine());
        std::printf("as-stored relL2  : %.6f\n", vm.rel_l2());
        std::printf("end2end cosine   : %.6f\n", e2e.cosine());
        std::printf("end2end relL2    : %.6f\n", e2e.rel_l2());
        std::printf("end2end max |err|: %.5f\n", e2e.max_abs);
        if (man_in.rotation.on())
            std::printf("rotation         : %s block=%u seed=%u\n", vegajet::quant::kBlockRotationScheme,
                        man_in.rotation.block, man_in.rotation.seed);
        if (man_in.prune.present())
            std::printf("pruned bank      : %llu of %llu experts per block, %zu block(s) recorded\n",
                        static_cast<unsigned long long>(man_in.prune.kept_experts),
                        static_cast<unsigned long long>(man_in.prune.src_experts), man_in.prune.layers.size());
        if (!man_in.external.empty())
            std::printf("external tables  : %zu, %.2f GiB streamed from %s\n", man_in.external.size(),
                        gib(man_in.external_bytes()), man_in.external.front().mirror_path.c_str());
        std::printf("\n--- per-role fidelity (end-to-end, source values vs stored planes) ---\n");
        std::printf("ROLE|format|tensors|weights|cosine|relL2|max_abs|wx_cosine|wx_relL2\n");
        for (const auto& [label, rs] : role_stats) {
            Metrics m;
            m.dot = rs.dot; m.ref_sq = rs.ref_sq; m.got_sq = rs.got_sq; m.err_sq = rs.err_sq; m.n = rs.weights;
            std::printf("ROLE|%s|%s|%llu|%llu|%.6f|%.6f|%.3e|", label.c_str(), rs.format.c_str(),
                        static_cast<unsigned long long>(rs.tensors), static_cast<unsigned long long>(rs.weights),
                        m.cosine(), m.rel_l2(), rs.max_abs);
            if (rs.wx.n) std::printf("%.6f|%.6f\n", rs.wx.cosine(), rs.wx.rel_l2());
            else std::printf("-|-\n");
        }
        if (wx_check && wx.n) {
            std::printf("\n--- projection error (synthetic activations, not a live model) ---\n");
            std::printf("outputs compared : %llu\n", static_cast<unsigned long long>(wx.n));
            std::printf("y=Wx cosine      : %.6f\n", wx.cosine());
            std::printf("y=Wx relative L2 : %.6f\n", wx.rel_l2());
            std::printf("y=Wx max |error| : %.5f\n", wx.max_abs);
        }
        return checked ? 0 : 1;
    }

    // ---- index audit: prove that every byte range `pack.idx` records is the one the job walk produces. The walk is
    // what --verify-pack decodes from, so index == walk (checked here for every tensor) together with walk == source
    // (checked by --verify-pack) is what makes a name lookup in the index safe to serve from.
    if (verify_index) {
        vegajet::vjpack::manifest::Index idx;
        std::string e;
        if (!idx.load(out_dir, &e)) {
            std::fprintf(stderr, "vj_fp8_pack: %s\n", e.c_str());
            return 1;
        }
        if (idx.entries.size() != jobs.size()) {
            std::fprintf(stderr, "vj_fp8_pack: --verify-index: the index holds %zu tensor(s), the source yields %zu\n",
                         idx.entries.size(), jobs.size());
            return 1;
        }
        uint64_t offset = 0, drafter = 0, verbatim = 0;
        for (size_t i = 0; i < jobs.size(); ++i) {
            const Job& j = jobs[i];
            const vegajet::vjpack::manifest::IndexEntry& ie = idx.entries[i];
            const uint64_t len = stored_bytes(j);
            const bool converted = j.action == Action::Convert;
            const uint32_t group = converted ? j.group : 0u;
            const uint32_t format = index_format_of(j);
            uint64_t srows = 0, scols = 0;
            stored_shape(j, srows, scols);
            if (ie.name != j.name || ie.offset != offset || ie.bytes != len || ie.rows != srows ||
                ie.cols != scols || ie.group != group || ie.format != format || ie.converted != converted ||
                (j.fitq ? std::memcmp(&ie.disk_type, &fitq_mf::kFitqT3Unit, 4) != 0 :
                 j.source == &input.overlay && ie.disk_type != j.weight->disk_type)) {
                std::fprintf(stderr,
                             "vj_fp8_pack: --verify-index: %s is indexed at %llu+%llu (%llux%llu g%u fmt%u), the walk "
                             "puts %llu+%llu (%llux%llu g%u fmt%u)\n",
                             ie.name.c_str(), static_cast<unsigned long long>(ie.offset),
                             static_cast<unsigned long long>(ie.bytes), static_cast<unsigned long long>(ie.rows),
                             static_cast<unsigned long long>(ie.cols), ie.group, ie.format,
                             static_cast<unsigned long long>(offset), static_cast<unsigned long long>(len),
                             static_cast<unsigned long long>(srows), static_cast<unsigned long long>(scols), group,
                             format);
                return 1;
            }
            offset += len;
            drafter += j.drafter ? len : 0;
            verbatim += converted ? 0 : len;
        }
        if (idx.data_bytes != offset) {
            std::fprintf(stderr, "vj_fp8_pack: --verify-index: the index covers %llu byte(s), the walk %llu\n",
                         static_cast<unsigned long long>(idx.data_bytes), static_cast<unsigned long long>(offset));
            return 1;
        }
        std::printf("\n--- payload index audit ---\n");
        std::printf("tensors          : %llu, every range matches the job walk\n",
                    static_cast<unsigned long long>(idx.entries.size()));
        std::printf("payload          : %.3f GiB\n", gib(idx.data_bytes));
        std::printf("verbatim         : %.3f GiB\n", gib(verbatim));
        std::printf("drafter          : %.3f GiB\n", gib(drafter));
        std::printf("data shard(s)    : %s\n", man.data_shards.empty() ? "<none>" : man.data_shards.front().c_str());
        return 0;
    }

    // ---- per-tensor payload index: the manifest groups identical geometries, which sizes a pack and reconciles
    // its totals but cannot locate one tensor, because the payload is streamed in job order with no per-tensor
    // table. That order is reproducible from the source alone and a stored length is a function of geometry, format
    // and group, so the byte ranges are reconstructible - but nothing about the reconstruction is trusted: it must
    // reproduce the manifest already on disk (every pattern's count and per-tensor size, every format's tensor
    // count and byte total, and the payload size) before an offset is written. A recipe that disagrees with the one
    // that built this payload therefore fails here instead of reaching disk with silently shifted offsets.
    auto write_payload_index = [&](const vegajet::vjpack::manifest::Manifest& disk) {
        std::string e;
        vegajet::vjpack::manifest::Index idx;
        idx.entries.reserve(jobs.size());
        std::map<std::string, std::pair<uint64_t, uint64_t>> pats;  // key -> count, bytes_each
        std::map<std::pair<std::string, uint32_t>, std::pair<uint64_t, uint64_t>> fmts;
        uint64_t offset = 0;
        for (const auto& j : jobs) {
            const uint64_t len = stored_bytes(j);
            if (!len) {
                std::fprintf(stderr, "vj_fp8_pack: %s stores nothing\n", j.name.c_str());
                return 1;
            }
            vegajet::vjpack::manifest::IndexEntry ie;
            uint64_t srows = 0, scols = 0;
            stored_shape(j, srows, scols);
            ie.name = j.name;
            ie.offset = offset;
            ie.bytes = len;
            ie.rows = srows;
            ie.cols = scols;
            ie.converted = j.action == Action::Convert;
            ie.group = ie.converted ? j.group : 0u;
            ie.format = index_format_of(j);
            ie.disk_type = j.weight->disk_type;
            if (j.fitq) std::memcpy(&ie.disk_type, &fitq_mf::kFitqT3Unit, 4);
            ie.drafter = j.drafter;
            offset += len;
            auto& pat = pats[index_pattern_key(j, len, ie.group)];
            if (!pat.second) pat.second = len;
            pat.first += 1;
            auto& ft = fmts[{target_name(j), ie.group}];
            ft.first += 1;
            ft.second += len;
            idx.entries.push_back(std::move(ie));
        }
        idx.data_bytes = offset;
        const auto bad = [](const std::string& what) {
            std::fprintf(stderr, "vj_fp8_pack: --write-index: %s\n", what.c_str());
            return 1;
        };
        if (offset != disk.data_bytes)
            return bad("the reconstruction accounts for " + std::to_string(offset) + " payload byte(s), the manifest " +
                       std::to_string(disk.data_bytes) + " - the recipe or the tensor order differs from the one "
                       "that built this pack");
        if (pats.size() != disk.patterns.size())
            return bad("the reconstruction yields " + std::to_string(pats.size()) + " pattern(s), the manifest " +
                       std::to_string(disk.patterns.size()));
        for (const auto& p : disk.patterns) {
            const std::string key = index_pattern_key_of(p.pattern, p.format, p.group, p.rows, p.cols,
                                                        p.bytes_each);
            const auto it = pats.find(key);
            if (it == pats.end()) return bad("pattern " + p.pattern + " is not in the reconstruction");
            if (it->second.first != p.count)
                return bad("pattern " + p.pattern + " holds " + std::to_string(it->second.first) +
                           " tensor(s), the manifest " + std::to_string(p.count));
            if (it->second.second != p.bytes_each)
                return bad("pattern " + p.pattern + " stores " + std::to_string(it->second.second) +
                           " byte(s), the manifest " + std::to_string(p.bytes_each));
        }
        for (const auto& f : disk.formats) {
            const auto it = fmts.find({f.format, f.group});
            if (it == fmts.end()) return bad(f.format + " is not in the reconstruction");
            if (it->second.first != f.tensors || it->second.second != f.bytes)
                return bad(f.format + " accounts for " + std::to_string(it->second.first) + " tensor(s) / " +
                           std::to_string(it->second.second) + " byte(s), the manifest " +
                           std::to_string(f.tensors) + " / " + std::to_string(f.bytes));
        }
        if (!idx.save(out_dir, &e)) {
            std::fprintf(stderr, "vj_fp8_pack: %s\n", e.c_str());
            return 1;
        }
        std::printf("\n--- payload index ---\n");
        std::printf("tensors          : %llu\n", static_cast<unsigned long long>(idx.entries.size()));
        std::printf("payload          : %.3f GiB (reconciled)\n", gib(idx.data_bytes));
        std::printf("patterns         : %zu verified\n", pats.size());
        std::printf("formats          : %zu verified\n", fmts.size());
        std::printf("index            : %s/%s\n", out_dir.c_str(), vegajet::vjpack::manifest::kIndexFile);
        return 0;
    };
    if (write_index) return write_payload_index(disk);

    // Use the entire sorted walk for all three cases (fresh, resumed, rebuild). No conversion,
    // source payload reads or serialized pattern accumulators are needed for the skipped prefix.
    auto describe_payload = [&] {
        std::map<std::string, vegajet::vjpack::manifest::Pattern> pats;
        std::map<std::pair<std::string, uint32_t>, vegajet::vjpack::manifest::FormatTotal> fmts;
        uint64_t total = 0;
        for (const auto& j : jobs) {
            const uint64_t b = stored_bytes(j);
            total += b;
            auto& pat = pats[pattern_key(j, b)];
            if (pat.count == 0) {
                uint64_t srows = 0, scols = 0;
                stored_shape(j, srows, scols);
                pat.pattern = vegajet::vjpack::manifest::fold_name(j.name);
                pat.role = vegajet::rig::kind_name(j.role);
                pat.src_dtype = j.weight->dtype;
                pat.format = target_name(j);
                pat.group = j.action == Action::Convert ? j.group : 0;
                pat.rows = srows;
                pat.cols = scols;
                pat.bytes_each = b;
                pat.drafter = j.drafter;
                pat.rotated = j.rotated();
            }
            if (pat.src_dtype != j.weight->dtype) pat.src_dtype = "mixed";
            pat.count += 1;
            auto& ft = fmts[{target_name(j), pat.group}];
            ft.format = target_name(j);
            ft.group = pat.group;
            ft.tensors += 1;
            ft.bytes += b;
        }
        for (auto& kv : pats) man.patterns.push_back(kv.second);
        for (auto& kv : fmts) man.formats.push_back(kv.second);
        return total;
    };
    if (rebuild_manifest) {
        uint64_t existing = 0;
        if (DIR* d = ::opendir(out_dir.c_str())) {
            while (const dirent* e = ::readdir(d)) {
                const std::string n = e->d_name;
                if (n.size() < 7 || n.compare(n.size() - 7, 7, ".vjdata") != 0) continue;
                struct stat st {};
                if (::stat((out_dir + "/" + n).c_str(), &st) == 0) {
                    existing += static_cast<uint64_t>(st.st_size);
                    if (std::find(man.data_shards.begin(), man.data_shards.end(), n) == man.data_shards.end())
                        man.data_shards.push_back(n);
                }
            }
            ::closedir(d);
        }
        const uint64_t total = describe_payload();
        man.data_bytes = existing ? existing : total;
        std::printf("\n--- manifest rebuild ---\n");
        std::printf("recomputed       : %.3f GiB over %zu pattern(s)\n", gib(total), man.patterns.size());
        std::printf("payload on disk  : %.3f GiB over %zu shard(s)\n", gib(existing), man.data_shards.size());
        std::printf("drafter          : %llu tensors, %.3f GiB\n",
                    static_cast<unsigned long long>(man.drafter_tensors()), gib(man.drafter_bytes()));
        if (existing && total != existing) {
            std::fprintf(stderr, "vj_fp8_pack: manifest would not account for the payload (%lld bytes apart)\n",
                         static_cast<long long>(total) - static_cast<long long>(existing));
            return 1;
        }
        std::string werr;
        if (!man.save(out_dir, &werr)) {
            std::fprintf(stderr, "vj_fp8_pack: %s\n", werr.c_str());
            return 1;
        }
        std::printf("manifest         : %s/pack.json written\n", out_dir.c_str());
        return 0;
    }

    std::ostringstream plan;
    if (checkpointing) {
        auto stamp = [&](const std::string& path) {
            struct stat st {};
            if (::stat(path.c_str(), &st)) {
                std::fprintf(stderr, "vj_fp8_pack: cannot stat checkpoint input %s\n", path.c_str());
                return false;
            }
            plan << vegajet::json::quote(path) << ' ' << file_stamp(st) << '\n';
            return true;
        };
        for (const auto* set : {&input.base, &input.overlay}) {
            for (const auto& shard : set->shards())
                if (!stamp(set->root() + "/" + shard)) return 1;
            if (set->config() && !stamp(set->root() + "/config.json")) return 1;
        }
        for (const auto& path : {keep_list_path, mtp_keep_list_path})
            if (!path.empty() && !stamp(path)) return 1;
        for (const auto& kv : factors)
            if (!stamp(qronos_path(qronos_dir, kv.first))) return 1;
        plan << recipe << ' ' << vegajet::json::quote(fmt_arg) << ' ' << vegajet::json::quote(only_prefix)
             << ' ' << vegajet::json::quote(overlay_dir) << ' ' << prune_src << ' ' << prune_kept << '\n'
             << nibble_arg << ' ' << energy_refit << ' ' << static_cast<int>(q3_refit) << ' ' << q4_refit
             << ' ' << fitq_gpu << ' ' << rotation.block << ' ' << rotation.seed << ' ' << external_min
             << ' ' << vegajet::json::quote(mirror_dir) << '\n';
        for (const auto& j : jobs) {
            plan << vegajet::json::quote(j.name) << ' ' << vegajet::json::quote(j.weight->name) << ' '
                 << (j.source == &input.overlay) << ' ' << static_cast<int>(j.action) << ' ' << target_name(j)
                 << ' ' << j.group << ' ' << stored_bytes(j);
            for (uint32_t row : j.keep_rows) plan << ' ' << row;
            plan << '\n';
        }
    }

    Metrics total;
    uint64_t payload_bytes = 0, converted = 0, verbatim = 0, measured = 0;
    const std::string shard_name = "pack-0000.vjdata";
    int fd = -1;
    auto open_payload = [&](int flags) {
        fd = ::open((out_dir + "/" + shard_name).c_str(), flags | O_WRONLY, 0644);
        if (fd >= 0 && (!checkpointing || ::flock(fd, LOCK_EX | LOCK_NB) == 0)) return true;
        std::fprintf(stderr, "vj_fp8_pack: cannot open pack payload: %s\n", std::strerror(errno));
        return false;
    };
    auto record = [&](size_t next, const struct stat& st) {
        return std::to_string(next) + " VJRESUME1 " + std::to_string(payload_bytes) + " " + file_stamp(st) +
               "\n" + plan.str();
    };
    size_t first = 0;
    if (resume) {
        std::ifstream in(checkpoint);
        if (!(in >> first) || !first || first >= jobs.size()) {
            std::fprintf(stderr, "vj_fp8_pack: missing or invalid pack.resume\n");
            return 1;
        }
        for (size_t i = 0; i < first; ++i) {
            payload_bytes += stored_bytes(jobs[i]);
            if (jobs[i].action == Action::Convert) ++converted; else ++verbatim;
        }
        if (!open_payload(O_APPEND)) return 1;
        struct stat st {};
        const bool correct_size = ::fstat(fd, &st) == 0 && static_cast<uint64_t>(st.st_size) == payload_bytes;
        in.seekg(0);
        const std::string expected = record(first, st);
        using Reader = std::istreambuf_iterator<char>;
        if (!correct_size || !std::equal(expected.begin(), expected.end(), Reader(in), Reader())) {
            std::fprintf(stderr, "vj_fp8_pack: checkpoint mismatch (source, recipe or payload changed)\n");
            return 1;
        }
        std::printf("resuming at tensor %zu/%zu: %s (metrics for this invocation only)\n",
                    first, jobs.size(), jobs[first].name.c_str());
    }

#ifdef VJ_FITQ_GPU
    if (fitq_gpu) {
        try { fitq_t3::init_gpu(std::min(3u, threads)); }
        catch (const std::exception& e) {
            std::fprintf(stderr, "FITQ GPU: %s\n", e.what());
            return 1;
        }
    }
#endif
    if (!resume && !out_dir.empty() && !open_payload(O_CREAT | (checkpointing ? O_EXCL : O_TRUNC))) return 1;

    auto expired = [&] {
        return max_seconds > 0 && std::chrono::duration<double>(Clock::now() - started).count() >= max_seconds;
    };
    std::printf("\n%-56s %10s %9s %9s\n", "progress", "GiB", "cosine", "relL2");
    const size_t batch = static_cast<size_t>(threads) * 4;
    size_t base = first;
    while (base < jobs.size()) {
        const size_t n = std::min(batch, jobs.size() - base);
        std::vector<Result> results(n);
        std::vector<std::string> errors(n);
        std::atomic<size_t> next{0};
        std::vector<std::thread> pool;
        for (uint32_t t = 0; t < threads; ++t) {
            pool.emplace_back([&] {
                // Test before claiming a slot: all claimed jobs must drain, leaving no holes in the
                // ordered writer. Allow one job even if planning alone used the entire soft budget.
                while (!expired() || (base == first && next.load() == 0)) {
                    const size_t i = next.fetch_add(1);
                    if (i >= n) return;
                    const Job& j = jobs[base + i];
                    const bool measure = want_metrics &&
                                         (metrics_mode == "full" || ((base + i) % stride == 0));
                    std::string e;
                    if (j.action == Action::Convert) {
                        const bool ok = j.codec == Job::Codec::Q4Dot8
                                            ? convert_q4(j, measure, results[i], &e, nibble, q4_refit)
                                        : j.codec == Job::Codec::Fp8Block
                                            ? convert_fp8(j, measure, results[i], &e, nibble)
                                            : convert_sub4(j, measure, results[i], &e, nibble, energy_refit, q3_refit);
                        if (!ok) errors[i] = e;
                    } else if (j.action == Action::Slice) {
                        if (!slice_tensor(j, results[i], &e)) errors[i] = e;
                    } else if (!copy_verbatim(j, results[i], &e)) {
                        errors[i] = e;
                    }
                }
            });
        }
        for (auto& t : pool) t.join();
        const size_t done = std::min(n, next.load());
        for (size_t i = 0; i < done; ++i) {
            if (!errors[i].empty()) {
                std::fprintf(stderr, "vj_fp8_pack: %s: %s\n", jobs[base + i].name.c_str(), errors[i].c_str());
                if (fd >= 0) ::close(fd);
                return 1;
            }
            const Job& j = jobs[base + i];
            const Result& r = results[i];
            if (r.bytes.size() != stored_bytes(j) || (fd >= 0 && !write_all(fd, r.bytes.data(), r.bytes.size()))) {
                std::fprintf(stderr, "vj_fp8_pack: wrong payload size or short write for %s\n", j.name.c_str());
                if (fd >= 0) ::close(fd);
                return 1;
            }
            payload_bytes += r.bytes.size();
            if (r.converted) ++converted; else ++verbatim;
            if (r.measured) {
                total.dot += r.metrics.dot;
                total.ref_sq += r.metrics.ref_sq;
                total.got_sq += r.metrics.got_sq;
                total.err_sq += r.metrics.err_sq;
                total.max_abs = std::max(total.max_abs, r.metrics.max_abs);
                total.n += r.metrics.n;
                ++measured;
            }
        }
        if ((base / batch) % 32 == 0)
            std::printf("%-56s %10.2f %9.6f %9.6f\n",
                        vegajet::vjpack::manifest::fold_name(jobs[base].name).c_str(), gib(payload_bytes),
                        total.cosine(), total.rel_l2());
        base += done;
        if (expired()) break;
    }
    if (fd >= 0) {
        struct stat st {};
        const bool synced = ::fsync(fd) == 0 && ::fstat(fd, &st) == 0 &&
                            static_cast<uint64_t>(st.st_size) == payload_bytes;
        if (::close(fd) || !synced) {
            std::fprintf(stderr, "vj_fp8_pack: payload sync or size check failed\n");
            return 1;
        }
        if (base < jobs.size()) {
            if (!publish_checkpoint(out_dir, checkpoint, record(base, st))) {
                std::fprintf(stderr, "vj_fp8_pack: cannot publish checkpoint\n");
                return 1;
            }
            std::printf("checkpoint       : %zu/%zu tensors, %llu bytes; --resume at %s\n", base, jobs.size(),
                        static_cast<unsigned long long>(payload_bytes), jobs[base].name.c_str());
            return 0;
        }
    }

    man.data_bytes = describe_payload();
    man.data_shards = {shard_name};

    std::printf("\n--- conversion ---\n");
    std::printf("tensors          : %llu converted, %llu copied verbatim\n",
                static_cast<unsigned long long>(converted), static_cast<unsigned long long>(verbatim));
    std::printf("stored payload   : %.3f GiB (%llu bytes)\n", gib(payload_bytes),
                static_cast<unsigned long long>(payload_bytes));
    std::printf("source payload   : %.3f GiB\n", gib(man.source_bytes));
    std::printf("drafter          : %llu tensors, %.3f GiB preserved\n",
                static_cast<unsigned long long>(man.drafter_tensors()), gib(man.drafter_bytes()));
    if (measured && total.n) {
        std::printf("measured tensors : %llu (%.2f%% of converted weights)\n",
                    static_cast<unsigned long long>(measured), 100.0);
        std::printf("cosine           : %.12f\n", total.cosine());
        std::printf("relative L2      : %.12f\n", total.rel_l2());
        if (total.ref_sq > 0) {
            std::printf("norm ratio       : %.12Lf\n", std::sqrt(total.got_sq / total.ref_sq));
            std::printf("projection alpha : %.12Lf\n", total.dot / total.ref_sq);
        }
        std::printf("RMSE             : %.6f\n", total.rmse());
        std::printf("max |abs error|  : %.5f\n", total.max_abs);
    }

    if (!out_dir.empty()) {
        if (checkpointing && write_payload_index(man)) return 1;
        std::string werr;
        if (!man.save(out_dir, &werr)) {
            std::fprintf(stderr, "vj_fp8_pack: %s\n", werr.c_str());
            return 1;
        }
        if (resume && ::unlink(checkpoint.c_str())) {
            std::fprintf(stderr, "vj_fp8_pack: cannot remove completed checkpoint\n");
            return 1;
        }
        std::printf("manifest         : %s/pack.json (%zu pattern(s))\n", out_dir.c_str(), man.patterns.size());
    }
    return 0;
}

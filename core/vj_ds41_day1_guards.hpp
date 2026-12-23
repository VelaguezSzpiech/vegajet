// vj_ds41_day1_guards.hpp
//
// Day-1 landmine guards for DeepSeek-V4.1-Flash-1214 (header-only, host C++17, no GPU access).
//
//   L5  / L6  BAR0 flag aliasing: ar_tiles = ceil(M * d_model / tile_rows) must be <= 64, because the
//             flag index is [peer][tile & 63]. Tile 64 aliases tile 0. DS41 hidden 5120 = 20 tiles of 256
//             per token, so M=3 -> 60 and M=6 -> 120 (aliasing) at tile_rows=256.
//             L6 rx sizing: rx must hold M * 2 * tp * d_model * wire_bytes (the M=1 sizing overruns).
//   Item 3    Straight-path coverage: never fall back silently. Classifies all 43 DS41 layers (40 backbone
//             + 3 DSpark MTP) into MLA program shapes and reports which shapes have a straight program.
//   L12       Numerics: config.json values that a loader can silently default away (route_scale 1.5,
//             swiglu_limit 10.0, norm_eps 1e-20, norm_topk_prob true, YaRN, Mixer::Mla on MTP layers).
//
// Sources: config.json and inference/model.py of the 1214 checkpoint,
// vm_engine.cpp batch_ar_tile_rows (L113-123) and try_k straight-kernel list (L2544-2554).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <ostream>
#include <sstream>
#include <string>
#include <vector>

namespace ds41::guards {

// ---------------------------------------------------------------- constants
inline constexpr uint32_t kArFlagTiles = 64;       // flag index is tile & 63
inline constexpr uint32_t kFusedArTileRows = 256;  // vm_engine: fused AR+HcPost verify needs exactly 256 rows
inline constexpr uint32_t kTileWideMin = 512;      // L5 fix: tile_rows >= 512 for M > 3
inline constexpr uint32_t kDs41Hidden = 5120;

enum class Mixer : uint8_t { Gqa = 0, Swa = 1, Mla = 2, Gdn = 3 };

inline const char* mixer_name(Mixer m) {
    switch (m) {
        case Mixer::Gqa: return "Gqa";
        case Mixer::Swa: return "Swa";
        case Mixer::Mla: return "Mla";
        case Mixer::Gdn: return "Gdn";
    }
    return "?";
}

// ---------------------------------------------------------------- config (subset used by the guards)
struct Ds41Config {
    uint32_t n_layers = 0;
    uint32_t n_mtp_layers = 0;
    uint32_t dim = 0;
    uint32_t dspark_block_size = 0;
    uint32_t window_size = 0;
    uint32_t rope_head_dim = 0;
    uint32_t original_seq_len = 0;
    uint32_t beta_fast = 0;
    uint32_t beta_slow = 0;
    double rope_theta = 0.0;
    double compress_rope_theta = 0.0;
    double rope_factor = 0.0;
    double route_scale = 0.0;   // "routed_scaling_factor" in the checklist
    double swiglu_limit = 0.0;
    double norm_eps = 0.0;      // "rms_norm_eps" in the checklist
    bool norm_topk_prob = false;
    bool norm_topk_prob_present = false;  // config.json does not carry this key: ModelArgs default is used
    std::string score_func;
    std::vector<int> compress_ratios;      // length n_layers + n_mtp_layers
    std::vector<int> kv_source_layers;
    std::vector<int> index_source_layers;
};

// The 7 MLA program shapes. Partition key = (compress_ratio, kv-source, index-source, DSpark MTP).
// The checklist's five overlapping classes map onto these: window-only = W, ratio-2 non-source = R2,
// kv-source = KV2 + KV1, index-source = KV2 + KV1 + IX1, ratio-1 = KV1 + R1 + IX1.
enum class MlaShape : uint8_t {
    WindowOnly = 0,       // ratio 0, backbone (L0-1)
    Ratio2NonSource,      // ratio 2, not kv-source
    Ratio2KvSource,       // ratio 2, kv-source (+ index-source)
    Ratio1KvIdxSource,    // ratio 1, kv-source and index-source (L20)
    Ratio1NonSource,      // ratio 1, neither
    Ratio1IndexOnly,      // ratio 1, index-source only
    DsparkMtpWindow,      // MTP layers n_layers..n_layers+n_mtp-1 (DSparkAttention, ratio 0)
    Count
};
inline constexpr std::size_t kMlaShapeCount = static_cast<std::size_t>(MlaShape::Count);

inline const char* shape_name(MlaShape s) {
    switch (s) {
        case MlaShape::WindowOnly: return "window-only";
        case MlaShape::Ratio2NonSource: return "ratio-2 non-source";
        case MlaShape::Ratio2KvSource: return "ratio-2 kv-source";
        case MlaShape::Ratio1KvIdxSource: return "ratio-1 kv+index";
        case MlaShape::Ratio1NonSource: return "ratio-1 non-source";
        case MlaShape::Ratio1IndexOnly: return "ratio-1 index-only";
        case MlaShape::DsparkMtpWindow: return "dspark-mtp window";
        case MlaShape::Count: break;
    }
    return "?";
}

inline bool contains(const std::vector<int>& v, int x) { return std::find(v.begin(), v.end(), x) != v.end(); }

// Returns -1 for an unsupported combination (kv-source with ratio 0, index-source with ratio 0,
// or index-only / kv-only with ratio 2). The validator reports those as errors.
inline int classify_layer(const Ds41Config& c, int layer) {
    if (layer < 0) return -1;
    if (layer >= static_cast<int>(c.n_layers)) return static_cast<int>(MlaShape::DsparkMtpWindow);
    if (static_cast<std::size_t>(layer) >= c.compress_ratios.size()) return -1;
    const int ratio = c.compress_ratios[static_cast<std::size_t>(layer)];
    const bool kv = contains(c.kv_source_layers, layer);
    const bool ix = contains(c.index_source_layers, layer);
    if (ratio == 0) return (kv || ix) ? -1 : static_cast<int>(MlaShape::WindowOnly);
    if (ratio == 2) {
        if (kv) return static_cast<int>(MlaShape::Ratio2KvSource);
        if (ix) return -1;
        return static_cast<int>(MlaShape::Ratio2NonSource);
    }
    if (ratio == 1) {
        if (kv && ix) return static_cast<int>(MlaShape::Ratio1KvIdxSource);
        if (kv) return -1;
        if (ix) return static_cast<int>(MlaShape::Ratio1IndexOnly);
        return static_cast<int>(MlaShape::Ratio1NonSource);
    }
    return -1;
}

// ---------------------------------------------------------------- findings
struct Finding {
    bool error = false;  // false = warning
    std::string msg;
};

inline bool near(double a, double b, double rel = 1e-12) {
    return std::fabs(a - b) <= rel * std::max(std::fabs(a), std::fabs(b)) + 1e-300;
}

// L12: numerics that must come from config.json, plus DSpark MTP mixer and layer-table consistency.
// `mixers` is the engine blueprint (one per layer, n_layers + n_mtp_layers entries).
inline std::vector<Finding> validate_config(const Ds41Config& c, const std::vector<Mixer>& mixers) {
    std::vector<Finding> f;
    auto err = [&](const std::string& m) { f.push_back({true, m}); };
    auto warn = [&](const std::string& m) { f.push_back({false, m}); };
    const std::size_t total = static_cast<std::size_t>(c.n_layers) + c.n_mtp_layers;

    if (!near(c.route_scale, 1.5)) err("route_scale (routed_scaling_factor) = " + std::to_string(c.route_scale) + ", want 1.5");
    if (!near(c.swiglu_limit, 10.0)) err("swiglu_limit = " + std::to_string(c.swiglu_limit) + ", want 10.0 (ModelArgs default 0.0 disables the clamp)");
    if (!near(c.norm_eps, 1e-20)) err("norm_eps (rms_norm_eps) = " + std::to_string(c.norm_eps) + ", want 1e-20");
    if (c.norm_topk_prob_present) {
        if (!c.norm_topk_prob) err("norm_topk_prob = false, want true");
    } else {
        warn("norm_topk_prob absent from config.json: effective value is the model.py ModelArgs default (True)");
    }
    if (c.score_func != "sqrtsoftplus") err("score_func = '" + c.score_func + "', want 'sqrtsoftplus'");

    // YaRN / rope (checklist L12: rope YaRN factor 16 / 65,536 original)
    if (c.rope_head_dim == 0 || c.rope_head_dim % 2) err("rope_head_dim must be even and > 0");
    if (!near(c.rope_theta, 10000.0)) err("rope_theta = " + std::to_string(c.rope_theta) + ", want 10000");
    if (!near(c.compress_rope_theta, 160000.0)) err("compress_rope_theta = " + std::to_string(c.compress_rope_theta) + ", want 160000 (ModelArgs default 40000)");
    if (!near(c.rope_factor, 16.0)) err("rope_factor = " + std::to_string(c.rope_factor) + ", want 16 (ModelArgs default 40)");
    if (c.original_seq_len != 65536) err("original_seq_len = " + std::to_string(c.original_seq_len) + ", want 65536 (ModelArgs default 0 disables YaRN)");
    if (c.beta_fast != 32 || c.beta_slow != 1) err("beta_fast/beta_slow must be 32/1");

    // layer table and DSpark
    if (c.n_layers != 40) err("n_layers = " + std::to_string(c.n_layers) + ", want 40");
    if (c.n_mtp_layers != 3) err("n_mtp_layers = " + std::to_string(c.n_mtp_layers) + ", want 3");
    if (c.dspark_block_size != 5) err("dspark_block_size = " + std::to_string(c.dspark_block_size) + ", want 5");
    if (c.compress_ratios.size() != total) err("compress_ratios has " + std::to_string(c.compress_ratios.size()) + " entries, want " + std::to_string(total));
    if (mixers.size() != total) err("mixer blueprint has " + std::to_string(mixers.size()) + " entries, want " + std::to_string(total));

    for (std::size_t l = 0; l < std::min(total, c.compress_ratios.size()); ++l) {
        const int r = c.compress_ratios[l];
        if (r != 0 && r != 1 && r != 2) err("layer " + std::to_string(l) + " compress_ratio " + std::to_string(r) + " not in {0,1,2}");
    }
    auto ratio_at = [&](int l) -> int {
        if (l < 0 || static_cast<std::size_t>(l) >= c.compress_ratios.size()) return -1;
        return c.compress_ratios[static_cast<std::size_t>(l)];
    };
    for (int l : c.kv_source_layers)
        if (static_cast<uint32_t>(std::max(l, 0)) >= c.n_layers || ratio_at(l) <= 0)
            err("kv_source layer " + std::to_string(l) + " is not a compressed backbone layer");
    for (int l : c.index_source_layers)
        if (static_cast<uint32_t>(std::max(l, 0)) >= c.n_layers || ratio_at(l) <= 0)
            err("index_source layer " + std::to_string(l) + " is not a compressed backbone layer");
    for (std::size_t l = 0; l < std::min(total, c.compress_ratios.size()); ++l)
        if (classify_layer(c, static_cast<int>(l)) < 0) err("layer " + std::to_string(l) + " has an unsupported (ratio, kv, index) combination");

    // L12 mixer: every layer, DSpark MTP especially, must be Mla. Gqa is never a valid DS41 mixer here.
    for (std::size_t l = 0; l < std::min(total, mixers.size()); ++l) {
        if (mixers[l] != Mixer::Mla) {
            const std::string where = l >= c.n_layers ? "DSpark MTP layer " : "backbone layer ";
            err(where + std::to_string(l) + " mixer = Mixer::" + mixer_name(mixers[l]) + ", want Mixer::Mla");
        }
    }
    return f;
}

// L12 wiring: the engine's per-layer expert clamp vector (vm_engine swiglu_clamp_exp) must carry the
// config value on every MoE layer. A zero means the clamp is not wired: silent numeric error.
inline std::vector<Finding> validate_swiglu_wiring(const std::vector<float>& clamp_per_moe_layer, double config_limit) {
    std::vector<Finding> f;
    for (std::size_t l = 0; l < clamp_per_moe_layer.size(); ++l) {
        if (!near(static_cast<double>(clamp_per_moe_layer[l]), config_limit, 1e-6))
            f.push_back({true, "MoE layer " + std::to_string(l) + " swiglu clamp = " + std::to_string(clamp_per_moe_layer[l]) + ", want " + std::to_string(config_limit) + " (unwired)"});
    }
    return f;
}

inline bool has_errors(const std::vector<Finding>& f) {
    for (const auto& x : f)
        if (x.error) return true;
    return false;
}

// ---------------------------------------------------------------- L5 / L6 BAR0 AR tile planning
enum class ArMode : uint8_t { Tile256 = 0, TileWide = 1, BatchKernelUnverified = 2, Reject = 3 };

inline const char* ar_mode_name(ArMode m) {
    switch (m) {
        case ArMode::Tile256: return "tile256";
        case ArMode::TileWide: return "tile-wide";
        case ArMode::BatchKernelUnverified: return "ar-batch(UNVERIFIED)";
        case ArMode::Reject: return "REJECT";
    }
    return "?";
}

struct ArPlan {
    ArMode mode = ArMode::Reject;
    uint32_t tile_rows = 0;
    uint64_t ar_tiles = 0;  // ceil(M * d_model / tile_rows) under the chosen tiling
    bool alias_free = false;
    std::string why;
};

inline uint64_t ar_tiles_for(uint32_t M, uint32_t d_model, uint32_t tile_rows) {
    if (tile_rows == 0) return 0;
    const uint64_t rows = uint64_t(M) * uint64_t(d_model);
    return (rows + tile_rows - 1) / tile_rows;
}

// flag slot used by BAR0 for a tile: [peer][tile & 63] * 16 bytes
inline uint32_t flag_slot(uint64_t tile) { return static_cast<uint32_t>(tile & (kArFlagTiles - 1)); }

// Choose the AR tiling for M verify rows.
//   fused_required: straight fused AR+HcPost is in use (vm_engine requires exactly 256-row tiles).
//   batch_enabled:  VJ_BAR0_AR_BATCH is set. That kernel has never run on silicon.
// Never silently picks a tile that breaks the fused straight path: if 256 is required and aliases, it
// returns BatchKernelUnverified (when enabled) or Reject. Phase 3 must decide which.
inline ArPlan plan_ar_tiles(uint32_t M, uint32_t d_model, bool fused_required, bool batch_enabled) {
    ArPlan p;
    if (M == 0 || d_model == 0) {
        p.why = "M or d_model is zero";
        return p;
    }
    const uint64_t t256 = ar_tiles_for(M, d_model, kFusedArTileRows);
    if (t256 <= kArFlagTiles) {
        p.mode = ArMode::Tile256;
        p.tile_rows = kFusedArTileRows;
        p.ar_tiles = t256;
        p.alias_free = true;
        p.why = "256-row tiles, ar_tiles=" + std::to_string(t256) + " <= 64";
        return p;
    }
    if (!fused_required) {
        for (uint32_t t = kTileWideMin; t != 0 && t <= uint32_t(1) << 30; t *= 2) {
            const uint64_t n = ar_tiles_for(M, d_model, t);
            if (n <= kArFlagTiles) {
                p.mode = ArMode::TileWide;
                p.tile_rows = t;
                p.ar_tiles = n;
                p.alias_free = true;
                p.why = "tile_rows=" + std::to_string(t) + " (smallest power of two >= 512) gives ar_tiles=" + std::to_string(n);
                return p;
            }
        }
    }
    p.tile_rows = kFusedArTileRows;
    p.ar_tiles = t256;
    p.alias_free = false;
    if (batch_enabled) {
        p.mode = ArMode::BatchKernelUnverified;
        p.why = "256-row tiling aliases (ar_tiles=" + std::to_string(t256) + " > 64); VJ_BAR0_AR_BATCH selected but has never run on silicon: run it once before use";
    } else {
        p.mode = ArMode::Reject;
        p.why = std::string("256-row tiling aliases (ar_tiles=") + std::to_string(t256) + " > 64)" +
                (fused_required ? " and the fused straight AR+HcPost needs 256-row tiles" : "") +
                "; set VJ_BAR0_AR_BATCH or change the tiling in Phase 3";
    }
    return p;
}

// L6: rx buffer must hold every row's peer payloads. model: M * 2 * tp * d_model * wire_bytes.
struct RxCheck {
    bool fits = false;
    uint64_t need_bytes = 0;
    uint64_t capacity_bytes = 0;
};

inline RxCheck rx_fits(uint32_t M, uint32_t tp, uint32_t d_model, uint32_t wire_bytes, uint64_t capacity_bytes) {
    RxCheck r;
    r.need_bytes = uint64_t(M) * 2ull * tp * d_model * wire_bytes;
    r.capacity_bytes = capacity_bytes;
    r.fits = r.need_bytes <= capacity_bytes;
    return r;
}

// ---------------------------------------------------------------- Item 3 straight-path coverage
struct StraightRegistry {
    // bit i set = MlaShape i has a straight program built and wired. Phase 3 fills this in.
    uint32_t mask = 0;
    void add(MlaShape s) { mask |= (1u << static_cast<uint32_t>(s)); }
    bool has(MlaShape s) const { return (mask >> static_cast<uint32_t>(s)) & 1u; }
};

struct CoverageSummary {
    uint32_t layers_total = 0;
    uint32_t layers_straight = 0;
    uint32_t per_shape_total[kMlaShapeCount] = {};
    uint32_t per_shape_straight[kMlaShapeCount] = {};
    bool all_straight() const { return layers_straight == layers_total && layers_total > 0; }
};

inline std::string layer_list(const std::vector<int>& layers) {
    std::ostringstream os;
    for (std::size_t i = 0; i < layers.size(); ++i) os << (i ? "," : "") << layers[i];
    return os.str();
}

// Prints `straight coverage rank0: mla S/T layers straight` plus one line per shape and a WARNING for
// every shape running the generic fallback. The ffn pre/post counts are not evaluated here.
inline CoverageSummary straight_coverage_report(const Ds41Config& c, const StraightRegistry& reg, std::ostream& out) {
    CoverageSummary s;
    std::vector<std::vector<int>> members(kMlaShapeCount);
    const uint32_t total = c.n_layers + c.n_mtp_layers;
    for (uint32_t l = 0; l < total; ++l) {
        const int sh = classify_layer(c, static_cast<int>(l));
        if (sh < 0) continue;
        members[static_cast<std::size_t>(sh)].push_back(static_cast<int>(l));
        s.per_shape_total[sh] += 1;
        s.layers_total += 1;
        if (reg.has(static_cast<MlaShape>(sh))) {
            s.per_shape_straight[sh] += 1;
            s.layers_straight += 1;
        }
    }
    out << "straight coverage rank0: mla " << s.layers_straight << "/" << s.layers_total
        << " layers straight (" << kMlaShapeCount << " program shapes, " << __builtin_popcount(reg.mask)
        << " registered); ffn pre/post not evaluated here\n";
    for (std::size_t i = 0; i < kMlaShapeCount; ++i) {
        const bool all = s.per_shape_total[i] == s.per_shape_straight[i] && s.per_shape_total[i] > 0;
        out << "  " << shape_name(static_cast<MlaShape>(i)) << " [" << layer_list(members[i]) << "] "
            << s.per_shape_straight[i] << "/" << s.per_shape_total[i] << (all ? " straight" : " FALLBACK") << "\n";
        if (!all && s.per_shape_total[i] > 0)
            out << "WARNING: generic fallback for " << shape_name(static_cast<MlaShape>(i)) << " (layers "
                << layer_list(members[i]) << "): risk +2,200 to +3,400 us/tok (checklist item 3)\n";
    }
    return s;
}

// Strict mode: VJ_DS41_STRICT_STRAIGHT=1 makes any fallback a hard stop in the caller.
inline bool strict_straight_enabled() {
    const char* v = std::getenv("VJ_DS41_STRICT_STRAIGHT");
    return v && v[0] == '1';
}

}  // namespace ds41::guards

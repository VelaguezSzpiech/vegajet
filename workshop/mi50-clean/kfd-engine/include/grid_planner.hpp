#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace vegajet {
namespace planner {

// ============================================================================
// Priority 2: Vega 20 (gfx906) Occupancy Granule Calculator
// (4 SIMDs/CU, 256 VGPRs/SIMD in 4-VGPR granules, 800 SGPRs/SIMD in 16-SGPR granules, 64 KiB LDS/CU)
// ============================================================================
struct OccupancyInfo {
    uint32_t waves_per_simd_vgpr = 10;
    uint32_t waves_per_simd_sgpr = 10;
    uint32_t waves_per_simd      = 10;
    uint32_t wgs_per_cu_lds      = 40;
    uint32_t resident_wgs_per_cu = 10;
    uint32_t resident_wgs_total  = 600;
};

OccupancyInfo compute_gfx906_occupancy(uint32_t vgpr_count,
                                       uint32_t sgpr_count,
                                       uint32_t lds_bytes,
                                       uint32_t wg_threads,
                                       uint32_t n_cu = 60u);

// ============================================================================
// Deterministic CU-Aware 2D Split-K GEMV Grid Planner
// (Refs: Stream-K arXiv:2212.08964, FlashInfer determinism — ZERO global FP atomics)
// ============================================================================
struct SplitKPlan {
    uint32_t N = 0;
    uint32_t K = 0;
    uint32_t n_cu = 60;
    uint32_t rows_per_wg = 4;
    uint32_t wgs_1d = 0;
    uint32_t split_k = 1;
    uint32_t total_wgs = 0;
    uint32_t k_chunk_elems = 0; // multiple of 32 (b=32 quant block aligned!)
    double   cu_eff_1d = 0.0;
    double   cu_eff_splitk = 0.0;
    double   predicted_speedup = 1.0;
};

// Selects optimal Split-K factor S* (K/S >= 256, ~1.2% reduction overhead/split)
// to eliminate tail-wave quantization on skinny GEMVs (achieves >= 85% CU efficiency on 60-CU MI50).
SplitKPlan plan_gemv_splitk(uint32_t N,
                            uint32_t K,
                            uint32_t n_cu = 60u,
                            uint32_t rows_per_wg = 4u,
                            double   reduce_overhead_per_split = 0.012);

// ============================================================================
// WaveTune Piecewise Bilinear Prefill Tile Cost Model
// T(G, L) = a * G * L + b * G + c * L + d  (Ref: WaveTune arXiv:2604.10187)
// Keyed by (pci_id, M, N, K) and persisted to ~/.config/vegajet/wavetune_cache.json
// ============================================================================
struct PrefillTileConfig {
    uint32_t bm = 32;
    uint32_t bn = 32;
    uint32_t bk = 128;
    uint32_t split_k = 1;
    double   measured_us = 0.0;
};

struct BilinearSample {
    double G = 0.0; // grid wave / tile work units
    double L = 0.0; // inner K-loop iterations
    double time_us = 0.0;
};

struct BilinearModel {
    double a = 0.0, b = 0.0, c = 0.0, d = 0.0;
    bool   fitted = false;

    double predict(double G, double L) const {
        return a * G * L + b * G + c * L + d;
    }
    bool fit(const std::vector<BilinearSample>& samples);
};

class WaveTuneCache {
public:
    static std::string default_cache_path();
    static std::string make_key(const std::string& pci_id, uint32_t M, uint32_t N, uint32_t K);

    bool load(const std::string& path = default_cache_path());
    bool save(const std::string& path = default_cache_path()) const;

    void put(const std::string& key, const PrefillTileConfig& cfg);
    bool get(const std::string& key, PrefillTileConfig& out) const;

private:
    std::unordered_map<std::string, PrefillTileConfig> entries_;
};

} // namespace planner
} // namespace vegajet

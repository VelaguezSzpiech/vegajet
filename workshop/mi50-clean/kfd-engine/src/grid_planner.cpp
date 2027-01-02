#include "grid_planner.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>

namespace vegajet {
namespace planner {

static uint32_t align_up_u32(uint32_t v, uint32_t a) {
    return (v + a - 1u) & ~(a - 1u);
}

OccupancyInfo compute_gfx906_occupancy(uint32_t vgpr_count,
                                       uint32_t sgpr_count,
                                       uint32_t lds_bytes,
                                       uint32_t wg_threads,
                                       uint32_t n_cu) {
    OccupancyInfo info{};
    // Vega 20 (gfx906): 4 SIMDs/CU, 256 VGPRs/SIMD allocated in 4-VGPR granules -> max 10 waves/SIMD
    const uint32_t vgpr_alloc = align_up_u32(std::max<uint32_t>(4u, vgpr_count), 4u);
    info.waves_per_simd_vgpr  = std::min<uint32_t>(10u, 256u / vgpr_alloc);

    // 800 SGPRs/SIMD allocated in 16-SGPR granules (+6 reserved for VCC/XNACK/FLAT_SCRATCH)
    const uint32_t sgpr_alloc = align_up_u32(std::max<uint32_t>(16u, sgpr_count + 6u), 16u);
    info.waves_per_simd_sgpr  = std::min<uint32_t>(10u, 800u / sgpr_alloc);

    info.waves_per_simd = std::min(info.waves_per_simd_vgpr, info.waves_per_simd_sgpr);

    const uint32_t waves_per_wg = std::max<uint32_t>(1u, (wg_threads + 63u) / 64u);
    const uint32_t wgs_by_waves = (info.waves_per_simd * 4u) / waves_per_wg;

    // 64 KiB LDS per CU (allocated in 256 B granules)
    const uint32_t lds_alloc = (lds_bytes == 0u) ? 0u : align_up_u32(lds_bytes, 256u);
    info.wgs_per_cu_lds      = (lds_alloc == 0u) ? 40u : std::max<uint32_t>(0u, 65536u / lds_alloc);

    info.resident_wgs_per_cu = std::min(wgs_by_waves, info.wgs_per_cu_lds);
    info.resident_wgs_total  = info.resident_wgs_per_cu * n_cu;
    return info;
}

static double calc_cu_efficiency(uint32_t wgs, uint32_t n_cu) {
    if (wgs == 0u || n_cu == 0u) return 0.0;
    const uint32_t waves = (wgs + n_cu - 1u) / n_cu;
    return static_cast<double>(wgs) / static_cast<double>(waves * n_cu);
}

SplitKPlan plan_gemv_splitk(uint32_t N,
                            uint32_t K,
                            uint32_t n_cu,
                            uint32_t rows_per_wg,
                            double   reduce_overhead_per_split) {
    SplitKPlan plan{};
    plan.N = N;
    plan.K = K;
    plan.n_cu = std::max<uint32_t>(1u, n_cu);
    plan.rows_per_wg = std::max<uint32_t>(1u, rows_per_wg);
    plan.wgs_1d = (N + plan.rows_per_wg - 1u) / plan.rows_per_wg;
    plan.cu_eff_1d = calc_cu_efficiency(plan.wgs_1d, plan.n_cu);
    plan.split_k = 1u;
    plan.total_wgs = plan.wgs_1d;
    plan.k_chunk_elems = K;
    plan.cu_eff_splitk = plan.cu_eff_1d;
    plan.predicted_speedup = 1.0;

    if (K < 512u || plan.wgs_1d == 0u) return plan;

    // Evaluate candidate K-splits S in [1..16] with K/S >= 256 and b=32 block alignment
    double best_score = plan.cu_eff_1d;
    const uint32_t max_s = std::min<uint32_t>(16u, K / 256u);
    for (uint32_t s = 2u; s <= max_s; ++s) {
        const uint32_t chunk32 = ((K / s) / 32u) * 32u;
        if (chunk32 < 256u) continue;
        const uint32_t wgs = plan.wgs_1d * s;
        const double eff   = calc_cu_efficiency(wgs, plan.n_cu);
        const double penalty = 1.0 + reduce_overhead_per_split * static_cast<double>(s - 1u);
        const double score = eff / penalty;
        if (score > best_score + 1e-4) {
            best_score             = score;
            plan.split_k           = s;
            plan.total_wgs         = wgs;
            plan.k_chunk_elems     = align_up_u32((K + s - 1u) / s, 32u);
            plan.cu_eff_splitk     = eff;
            plan.predicted_speedup = score / std::max(1e-6, plan.cu_eff_1d);
        }
    }
    return plan;
}

bool BilinearModel::fit(const std::vector<BilinearSample>& samples) {
    if (samples.size() < 4) return false;
    // Solve 4x4 normal equations (X^T X) theta = X^T y via partial-pivot Gaussian elimination
    double A[4][5] = {};
    for (const auto& s : samples) {
        double x[4] = {s.G * s.L, s.G, s.L, 1.0};
        for (int r = 0; r < 4; ++r) {
            for (int c = 0; c < 4; ++c) A[r][c] += x[r] * x[c];
            A[r][4] += x[r] * s.time_us;
        }
    }
    // Tiny ridge regularization to avoid singular matrix on degenerate grids
    for (int i = 0; i < 4; ++i) A[i][i] += 1e-9;

    for (int col = 0; col < 4; ++col) {
        int piv = col;
        for (int r = col + 1; r < 4; ++r) {
            if (std::fabs(A[r][col]) > std::fabs(A[piv][col])) piv = r;
        }
        if (std::fabs(A[piv][col]) < 1e-12) return false;
        if (piv != col) {
            for (int c = col; c < 5; ++c) std::swap(A[col][c], A[piv][c]);
        }
        const double inv = 1.0 / A[col][col];
        for (int c = col; c < 5; ++c) A[col][c] *= inv;
        for (int r = 0; r < 4; ++r) {
            if (r == col) continue;
            const double f = A[r][col];
            for (int c = col; c < 5; ++c) A[r][c] -= f * A[col][c];
        }
    }
    a = A[0][4];
    b = A[1][4];
    c = A[2][4];
    d = A[3][4];
    fitted = true;
    return true;
}

std::string WaveTuneCache::default_cache_path() {
    const char* home = std::getenv("HOME");
    if (!home || !home[0]) return "/tmp/vegajet_wavetune_cache.json";
    return std::string(home) + "/.config/vegajet/wavetune_cache.json";
}

std::string WaveTuneCache::make_key(const std::string& pci_id, uint32_t M, uint32_t N, uint32_t K) {
    char buf[128];
    std::snprintf(buf, sizeof(buf), "%s:%u:%u:%u", pci_id.c_str(), M, N, K);
    return std::string(buf);
}

void WaveTuneCache::put(const std::string& key, const PrefillTileConfig& cfg) {
    entries_[key] = cfg;
}

bool WaveTuneCache::get(const std::string& key, PrefillTileConfig& out) const {
    auto it = entries_.find(key);
    if (it == entries_.end()) return false;
    out = it->second;
    return true;
}

bool WaveTuneCache::save(const std::string& path) const {
    namespace fs = std::filesystem;
    std::error_code ec;
    fs::path p(path);
    if (p.has_parent_path()) fs::create_directories(p.parent_path(), ec);
    std::ofstream ofs(path);
    if (!ofs.is_open()) return false;
    ofs << "{\n  \"tiles\": [\n";
    size_t idx = 0;
    for (const auto& [k, v] : entries_) {
        ofs << "    {\"key\": \"" << k
            << "\", \"bm\": " << v.bm
            << ", \"bn\": " << v.bn
            << ", \"bk\": " << v.bk
            << ", \"split_k\": " << v.split_k
            << ", \"us\": " << v.measured_us
            << "}" << (++idx < entries_.size() ? "," : "") << "\n";
    }
    ofs << "  ]\n}\n";
    return ofs.good();
}

bool WaveTuneCache::load(const std::string& path) {
    std::ifstream ifs(path);
    if (!ifs.is_open()) return false;
    entries_.clear();
    std::string line;
    auto extract_num = [](const std::string& s, const char* key, double& val) -> bool {
        auto p = s.find(key);
        if (p == std::string::npos) return false;
        p = s.find(':', p);
        if (p == std::string::npos) return false;
        val = std::atof(s.c_str() + p + 1);
        return true;
    };
    while (std::getline(ifs, line)) {
        auto kp = line.find("\"key\"");
        if (kp == std::string::npos) continue;
        auto q1 = line.find('"', kp + 5);
        if (q1 == std::string::npos) continue;
        auto q2 = line.find('"', q1 + 1);
        if (q2 == std::string::npos) continue;
        std::string key = line.substr(q1 + 1, q2 - q1 - 1);
        PrefillTileConfig cfg{};
        double tmp = 0.0;
        if (extract_num(line, "\"bm\"", tmp))      cfg.bm = static_cast<uint32_t>(tmp);
        if (extract_num(line, "\"bn\"", tmp))      cfg.bn = static_cast<uint32_t>(tmp);
        if (extract_num(line, "\"bk\"", tmp))      cfg.bk = static_cast<uint32_t>(tmp);
        if (extract_num(line, "\"split_k\"", tmp)) cfg.split_k = static_cast<uint32_t>(tmp);
        if (extract_num(line, "\"us\"", tmp))      cfg.measured_us = tmp;
        entries_[key] = cfg;
    }
    return !entries_.empty();
}

} // namespace planner
} // namespace vegajet

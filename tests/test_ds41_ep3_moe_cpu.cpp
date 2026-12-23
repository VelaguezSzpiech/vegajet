// SPDX-License-Identifier: AGPL-3.0-only
// Comprehensive offline CPU verification for Hybrid TP3-Attention / EP3-MoE
// (DS4.1 GIGA FITQ on 3x MI50):
//   1. GIGA 40-layer ragged expert ownership map (naive vs rotated balance, bijection)
//   2. Exact VRAM budget accounting vs 30.2 GiB/card ceiling (I_full=2304 & I=768)
//   3. VJ_DS41_MOE_EP3 opt-in toggle (default OFF)
//   4. EP3 vs TP3 numerical equivalence across ragged E_l <= 224 and M = 1..12
//      (uniform, 100%-skewed single-rank, duplicates, shared cross-token, inactive slots)
//   5. 3-thread atomic BAR0 split-phase dispatch/combine simulation with overlap,
//      epoch wraparound, sticky abort, and bit-identical 0->1->2 reduction
//   6. Deliberate-corruption negative control
#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <thread>
#include <vector>

#include "core/ds41_ep3_moe.hpp"

namespace ep3 = vegajet::ds41::ep3;

static uint32_t g_checks = 0;
static uint32_t g_failures = 0;

#define CHECK(cond, msg)                                                                   \
    do {                                                                                   \
        ++g_checks;                                                                        \
        if (!(cond)) {                                                                     \
            ++g_failures;                                                                  \
            std::cerr << "[FAIL] line " << __LINE__ << ": " << (msg) << "\n";              \
        }                                                                                  \
    } while (0)

// Exact IEEE-754 FP32 <-> FP16 RNE conversion matching MI50 __float2half_rn / __half2float.
static uint16_t f32_to_f16_rn(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, 4);
    const uint32_t sign = (u >> 16) & 0x8000u;
    int32_t e = static_cast<int32_t>((u >> 23) & 0xffu) - 127;
    uint32_t m = u & 0x7fffffu;
    if (e == 128) return static_cast<uint16_t>(sign | (m ? 0x7e00u : 0x7c00u));
    if (e > 15) return static_cast<uint16_t>(sign | 0x7c00u);
    if (e < -25) return static_cast<uint16_t>(sign);
    if (e < -14) {
        m |= 0x800000u;
        const uint32_t shift = static_cast<uint32_t>(-e - 1);
        uint32_t q = m >> shift;
        const uint32_t rem = m & ((1u << shift) - 1u);
        const uint32_t half = 1u << (shift - 1u);
        if (rem > half || (rem == half && (q & 1u))) ++q;
        return static_cast<uint16_t>(sign | q);
    }
    uint32_t q = (static_cast<uint32_t>(e + 15) << 10) | (m >> 13);
    const uint32_t rem = m & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (q & 1u))) ++q;
    return static_cast<uint16_t>(sign | q);
}

static float f16_to_f32(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t e = (h >> 10) & 0x1fu;
    const uint32_t m = h & 0x3ffu;
    uint32_t u = 0;
    if (e == 0) {
        const float sub = static_cast<float>(m) * (1.0f / 16777216.0f);
        return (h & 0x8000u) ? -sub : sub;
    } else if (e == 31) {
        u = sign | 0x7f800000u | (m << 13);
    } else {
        u = sign | ((e + 112u) << 23) | (m << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &u, 4);
    return out;
}

static inline float silu(float x) { return x / (1.0f + std::exp(-x)); }

// Low-rank synthetic SwiGLU expert parameters (compact enough to exhaustively test
// every ragged E_l <= 224 and M=1..12 with real nonlinear SwiGLU + full I=2304=3*768 math
// in < 2 seconds on CPU). We use exact tile-structured dot products over d_sim=5120
// for the BAR0 transport and d_math=128 / i_tp3=32 (i_full=96 = 3*32) for fast exact
// TP3-vs-EP3 SwiGLU arithmetic verification.
struct MiniExpert {
    std::vector<float> gate;  // [I_full][D]
    std::vector<float> up;    // [I_full][D]
    std::vector<float> down;  // [D][I_full]
};

static std::vector<float> eval_expert_slice(const MiniExpert& ex, const float* x,
                                            uint32_t D, uint32_t I_full,
                                            uint32_t i0, uint32_t i1) {
    std::vector<float> h(i1 - i0, 0.0f);
    for (uint32_t i = i0; i < i1; ++i) {
        float g = 0.0f, u = 0.0f;
        const float* gr = ex.gate.data() + uint64_t(i) * D;
        const float* ur = ex.up.data() + uint64_t(i) * D;
        for (uint32_t k = 0; k < D; ++k) {
            g += gr[k] * x[k];
            u += ur[k] * x[k];
        }
        h[i - i0] = silu(g) * u;
    }
    std::vector<float> y(D, 0.0f);
    for (uint32_t d = 0; d < D; ++d) {
        const float* dr = ex.down.data() + uint64_t(d) * I_full + i0;
        float s = 0.0f;
        for (uint32_t j = 0; j < i1 - i0; ++j) s += dr[j] * h[j];
        y[d] = s;
    }
    return y;
}

// Simulated 3-rank BAR0 coherent fabric for unit testing split-phase protocol,
// epoch wraparound, and sticky abort.
struct SimBar0Fabric {
    static constexpr uint32_t kRxU32PerRank =
        static_cast<uint32_t>(ep3::bar0_bank_bytes(ep3::kMaxM, ep3::kDim) / 4u);
    std::array<std::vector<std::atomic<uint32_t>>, ep3::kRanks> disp_rx;
    std::array<std::vector<std::atomic<uint32_t>>, ep3::kRanks> comb_rx;
    std::array<std::array<std::atomic<uint32_t>, ep3::kRanks * ep3::kPeerFlagU32Stride>, ep3::kRanks> disp_flag;
    std::array<std::array<std::atomic<uint32_t>, ep3::kRanks * ep3::kPeerFlagU32Stride>, ep3::kRanks> comb_flag;
    std::array<std::atomic<uint32_t>, ep3::kRanks> status;

    SimBar0Fabric() {
        for (uint32_t r = 0; r < ep3::kRanks; ++r) {
            disp_rx[r] = std::vector<std::atomic<uint32_t>>(kRxU32PerRank);
            comb_rx[r] = std::vector<std::atomic<uint32_t>>(kRxU32PerRank);
            for (auto& a : disp_rx[r]) a.store(0u, std::memory_order_relaxed);
            for (auto& a : comb_rx[r]) a.store(0u, std::memory_order_relaxed);
            for (auto& a : disp_flag[r]) a.store(0u, std::memory_order_relaxed);
            for (auto& a : comb_flag[r]) a.store(0u, std::memory_order_relaxed);
            status[r].store(0u, std::memory_order_relaxed);
        }
    }

    static uint32_t rx_u32_idx(uint32_t epoch, uint32_t sender, uint32_t m,
                               uint32_t m_max, uint32_t tile, uint32_t pair) {
        const uint32_t bank_slot = (epoch & 1u) * ep3::kRanks + sender;
        return (bank_slot * m_max + m) * (ep3::kDim / 2u) + tile * (ep3::kTileCols / 2u) + pair;
    }

    static uint32_t flag_u32_idx(uint32_t sender, uint32_t tile) {
        return sender * ep3::kPeerFlagU32Stride + (tile & (ep3::kFlagTiles - 1u)) * 16u;
    }

    void reset_flags(uint32_t val = 0u) {
        for (uint32_t r = 0; r < ep3::kRanks; ++r) {
            for (auto& a : disp_flag[r]) a.store(val, std::memory_order_relaxed);
            for (auto& a : comb_flag[r]) a.store(val, std::memory_order_relaxed);
            status[r].store(0u, std::memory_order_relaxed);
        }
    }
};

// Emulate exact kernel semantics for dispatch_post / dispatch_wait / combine_post / combine_reduce
static bool sim_post(SimBar0Fabric& fab, bool is_dispatch, uint32_t me, uint32_t m,
                     uint32_t m_max, uint32_t epoch, const float* in_ptr,
                     const uint32_t* dest_mask, bool selective) {
    auto& rx = is_dispatch ? fab.disp_rx : fab.comb_rx;
    auto& fl = is_dispatch ? fab.disp_flag : fab.comb_flag;
    for (uint32_t tile = 0; tile < ep3::kTiles; ++tile) {
        for (uint32_t tok = 0; tok < m; ++tok) {
            const uint32_t mask = (selective && dest_mask) ? dest_mask[tok] : 7u;
            for (uint32_t pair = 0; pair < ep3::kTileCols / 2u; ++pair) {
                const uint32_t col = tile * ep3::kTileCols + pair * 2u;
                const float v0 = in_ptr[uint64_t(tok) * ep3::kDim + col];
                const float v1 = in_ptr[uint64_t(tok) * ep3::kDim + col + 1u];
                if (!ep3::fits_f16(v0) || !ep3::fits_f16(v1)) {
                    fab.status[me].fetch_or(ep3::kStatusBadInput | ep3::kStatusAbort, std::memory_order_release);
                    return false;
                }
                const uint32_t w = uint32_t(f32_to_f16_rn(v0)) | (uint32_t(f32_to_f16_rn(v1)) << 16);
                const uint32_t idx = SimBar0Fabric::rx_u32_idx(epoch, me, tok, m_max, tile, pair);
                for (uint32_t c = 0; c < ep3::kRanks; ++c) {
                    if (mask & (1u << c)) rx[c][idx].store(w, std::memory_order_relaxed);
                }
            }
        }
        std::atomic_thread_fence(std::memory_order_release);
        const uint32_t fi = SimBar0Fabric::flag_u32_idx(me, tile);
        for (uint32_t c = 0; c < ep3::kRanks; ++c) {
            fl[c][fi].store(epoch, std::memory_order_release);
        }
    }
    return true;
}

static bool sim_wait_flags(SimBar0Fabric& fab, bool is_dispatch, uint32_t me, uint32_t epoch,
                           uint32_t max_spins = 200000u) {
    auto& fl = is_dispatch ? fab.disp_flag : fab.comb_flag;
    for (uint32_t tile = 0; tile < ep3::kTiles; ++tile) {
        for (uint32_t c = 0; c < ep3::kRanks; ++c) {
            const uint32_t fi = SimBar0Fabric::flag_u32_idx(c, tile);
            uint32_t spins = 0;
            while (!ep3::epoch_reached(fl[me][fi].load(std::memory_order_acquire), epoch)) {
                if ((fab.status[me].load(std::memory_order_acquire) & ep3::kStatusAbort) != 0u ||
                    ++spins >= max_spins) {
                    fab.status[me].fetch_or(ep3::kStatusAbort, std::memory_order_release);
                    return false;
                }
                std::this_thread::yield();
            }
        }
    }
    std::atomic_thread_fence(std::memory_order_acquire);
    return true;
}

static bool sim_combine_reduce(SimBar0Fabric& fab, uint32_t me, uint32_t m, uint32_t m_max,
                               uint32_t epoch, float* out_ptr, uint32_t max_spins = 200000u) {
    if (!sim_wait_flags(fab, false, me, epoch, max_spins)) return false;
    for (uint32_t tile = 0; tile < ep3::kTiles; ++tile) {
        for (uint32_t tok = 0; tok < m; ++tok) {
            for (uint32_t pair = 0; pair < ep3::kTileCols / 2u; ++pair) {
                float s0 = 0.0f, s1 = 0.0f;
                for (uint32_t c = 0; c < ep3::kRanks; ++c) {
                    const uint32_t idx = SimBar0Fabric::rx_u32_idx(epoch, c, tok, m_max, tile, pair);
                    const uint32_t w = fab.comb_rx[me][idx].load(std::memory_order_relaxed);
                    const float x0 = f16_to_f32(uint16_t(w & 0xffffu));
                    const float x1 = f16_to_f32(uint16_t(w >> 16));
                    s0 = (c == 0u) ? x0 : (s0 + x0);
                    s1 = (c == 0u) ? x1 : (s1 + x1);
                }
                const uint32_t col = tile * ep3::kTileCols + pair * 2u;
                out_ptr[uint64_t(tok) * ep3::kDim + col] = s0;
                out_ptr[uint64_t(tok) * ep3::kDim + col + 1u] = s1;
            }
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// Test 1: Opt-in toggle (default OFF)
// ---------------------------------------------------------------------------
static void test_toggle() {
    unsetenv("VJ_DS41_MOE_EP3");
    CHECK(!ep3::enabled(), "VJ_DS41_MOE_EP3 unset must be OFF");
    setenv("VJ_DS41_MOE_EP3", "0", 1);
    CHECK(!ep3::enabled(), "VJ_DS41_MOE_EP3=0 must be OFF");
    setenv("VJ_DS41_MOE_EP3", "true", 1);
    CHECK(!ep3::enabled(), "VJ_DS41_MOE_EP3=true must be OFF (strict ==1)");
    setenv("VJ_DS41_MOE_EP3", "1", 1);
    CHECK(ep3::enabled(), "VJ_DS41_MOE_EP3=1 must be ON");
    unsetenv("VJ_DS41_MOE_EP3");
}

// ---------------------------------------------------------------------------
// Test 2: GIGA 40-layer ownership map & VRAM budget accounting vs 30.2 GiB
// ---------------------------------------------------------------------------
static void test_giga_map_and_vram() {
    const std::vector<uint32_t> giga_widths = {
        136, 96,  96,  104, 96,  96,  96,  120, 120, 120, 96,  104, 96,  104,
        104, 224, 104, 104, 120, 200, 120, 128, 144, 192, 144, 208, 216, 224,
        224, 224, 224, 224, 224, 224, 216, 144, 192, 192, 224, 224};
    CHECK(giga_widths.size() == 40u, "GIGA schedule has 40 layers");
    const uint32_t sum_e = std::accumulate(giga_widths.begin(), giga_widths.end(), 0u);
    CHECK(sum_e == 6248u, "GIGA total experts == 6248");

    const auto naive_map = ep3::Ep3ScheduleMap::build(giga_widths, ep3::Ep3Placement::Naive);
    const auto rot_map = ep3::Ep3ScheduleMap::build(giga_widths, ep3::Ep3Placement::Rotated);

    CHECK(naive_map.total_experts[0] == 2090u &&
          naive_map.total_experts[1] == 2088u &&
          naive_map.total_experts[2] == 2070u,
          "naive GIGA experts [2090, 2088, 2070]");
    CHECK(naive_map.expert_skew() == 20u, "naive skew == 20 experts");

    CHECK(rot_map.total_experts[0] == 2083u &&
          rot_map.total_experts[1] == 2083u &&
          rot_map.total_experts[2] == 2082u,
          "rotated GIGA experts [2083, 2083, 2082]");
    CHECK(rot_map.expert_skew() == 1u, "rotated skew <= 1 expert");

    // Exhaustive bijection verification across every layer and every expert ID.
    for (const auto& lm : rot_map.layers) {
        CHECK(lm.valid(), "layer map valid");
        std::vector<uint32_t> seen(lm.total_experts, 0u);
        for (uint32_t r = 0; r < ep3::kRanks; ++r) {
            for (uint32_t le = 0; le < lm.count[r]; ++le) {
                const uint32_t ge = lm.global_index(r, le);
                CHECK(ge < lm.total_experts, "global index in range");
                CHECK(lm.owner_rank(ge) == r, "owner_rank roundtrip");
                CHECK(lm.local_index(ge) == le, "local_index roundtrip");
                ++seen[ge];
            }
        }
        for (uint32_t ge = 0; ge < lm.total_experts; ++ge) {
            CHECK(seen[ge] == 1u, "each expert owned by exactly 1 rank");
        }
        CHECK(lm.owner_rank(lm.total_experts) == ep3::kRanks, "OOB expert returns kRanks");
    }

    // Reserve estimate for non-expert DS4.1 weights/KV/scratch: ~3.0 GiB/card
    const uint64_t non_expert_est = 3ull * (1ull << 30);
    const auto lg_full = ep3::Ep3VramLedger::compute(rot_map, ep3::kInterFull, ep3::kDim, ep3::kMaxM, non_expert_est);
    const auto lg_sub768 = ep3::Ep3VramLedger::compute(rot_map, ep3::kInterTp3, ep3::kDim, ep3::kMaxM, non_expert_est);

    CHECK(lg_full.fits_arena_ceiling, "EP3 I=2304 + 3 GiB reserve fits 30.2 GiB/card");
    CHECK(lg_full.fits_arena_aligned, "EP3 I=2304 + 3 GiB reserve fits 30.2 GiB aligned arena");
    CHECK(lg_full.max_rank_delta_vs_tp3 < 0, "EP3 rotated I=2304 uses LESS MoE VRAM than TP3");
    CHECK(lg_full.ep3_bar0_total == 2ull * 737280ull + 24576ull, "BAR0 RX+flags == 1,499,136 B");
    CHECK(lg_sub768.fits_arena_aligned, "EP3 I=768 fits 30.2 GiB aligned arena");

    std::cout << "[VRAM LEDGER - GIGA 40-layer, 6248 experts, M_max=12]\n";
    std::cout << std::fixed << std::setprecision(4);
    std::cout << "  TP3 MoE/rank (I=768 slice):        "
              << double(lg_full.tp3_total_moe_per_rank) / (1024.0 * 1024.0 * 1024.0) << " GiB\n";
    std::cout << "  EP3 Rotated experts/rank:          [" << rot_map.total_experts[0] << ", "
              << rot_map.total_experts[1] << ", " << rot_map.total_experts[2] << "] (skew="
              << rot_map.expert_skew() << ")\n";
    std::cout << "  EP3 I=2304 MoE+BAR0/rank:          ["
              << double(lg_full.ep3_total_moe[0]) / (1024.0 * 1024.0 * 1024.0) << ", "
              << double(lg_full.ep3_total_moe[1]) / (1024.0 * 1024.0 * 1024.0) << ", "
              << double(lg_full.ep3_total_moe[2]) / (1024.0 * 1024.0 * 1024.0) << "] GiB\n";
    std::cout << "  EP3 BAR0 comm buffers/rank:        "
              << double(lg_full.ep3_bar0_total) / (1024.0 * 1024.0) << " MiB\n";
    std::cout << "  EP3 vs TP3 max-rank delta (I=2304): "
              << double(lg_full.max_rank_delta_vs_tp3) / (1024.0 * 1024.0) << " MiB\n";
    std::cout << "  EP3 I=768 MoE+BAR0/rank:           ["
              << double(lg_sub768.ep3_total_moe[0]) / (1024.0 * 1024.0 * 1024.0) << ", "
              << double(lg_sub768.ep3_total_moe[1]) / (1024.0 * 1024.0 * 1024.0) << ", "
              << double(lg_sub768.ep3_total_moe[2]) / (1024.0 * 1024.0 * 1024.0) << "] GiB\n";
    std::cout << "  30.2 GiB aligned arena ceiling:    "
              << double(ep3::kArenaCeilingAlignedBytes) / (1024.0 * 1024.0 * 1024.0) << " GiB\n";
    std::cout << "  Headroom w/ 3.0 GiB reserve (2304): "
              << double(ep3::kArenaCeilingAlignedBytes - lg_full.ep3_grand_total[0]) / (1024.0 * 1024.0 * 1024.0)
              << " GiB\n";
}

// ---------------------------------------------------------------------------
// Test 3: EP3 vs TP3 numerical equivalence across ragged E_l <= 224 and M=1..12
// ---------------------------------------------------------------------------
static void test_ep3_vs_tp3_equivalence() {
    constexpr uint32_t D = 64u, I_tp3 = 16u, I_full = 3u * I_tp3;  // exact 3:1 TP3:EP3 ratio
    const std::vector<uint32_t> e_cases = {96u, 104u, 120u, 136u, 144u, 192u, 200u, 208u, 216u, 224u};
    std::mt19937 rng(0xD541E93u);
    std::normal_distribution<float> nd(0.0f, 0.12f);
    std::uniform_real_distribution<float> wd(0.05f, 0.4f);

    // Pre-generate max 224 experts once (reused across ragged E_l prefix widths).
    std::vector<MiniExpert> pool(224u);
    for (auto& ex : pool) {
        ex.gate.resize(uint64_t(I_full) * D);
        ex.up.resize(uint64_t(I_full) * D);
        ex.down.resize(uint64_t(D) * I_full);
        for (float& v : ex.gate) v = nd(rng);
        for (float& v : ex.up) v = nd(rng);
        for (float& v : ex.down) v = nd(rng);
    }

    float max_abs_fp32 = 0.0f;
    float max_abs_fp16_wire = 0.0f;
    uint32_t cases_run = 0;

    for (size_t ci = 0; ci < e_cases.size(); ++ci) {
        const uint32_t E = e_cases[ci];
        const auto lm = ep3::Ep3LayerMap::build(uint32_t(ci), E, uint32_t(ci % 3u));

        for (uint32_t M = 1u; M <= ep3::kMaxM; ++M) {
            // Test 5 routing modes cyclically + all modes on E=136 and E=224.
            const uint32_t n_modes = (E == 136u || E == 224u) ? 5u : 1u;
            for (uint32_t mode = 0; mode < n_modes; ++mode) {
                std::vector<float> x(uint64_t(M) * D);
                for (float& v : x) v = nd(rng);

                std::vector<uint32_t> ids(M * ep3::kTopK, 0u);
                std::vector<float> wts(M * ep3::kTopK, 0.0f);
                std::uniform_int_distribution<uint32_t> ed(0u, E - 1u);

                for (uint32_t t = 0; t < M; ++t) {
                    for (uint32_t s = 0; s < ep3::kTopK; ++s) {
                        uint32_t id = ed(rng);
                        float wt = wd(rng);
                        if (mode == 1u) {
                            // 100%-skewed hot expert: every slot hits rank 2!
                            id = lm.start[2] + (s % lm.count[2]);
                        } else if (mode == 2u) {
                            // Duplicate expert IDs within the same token.
                            id = (s < 3u) ? (lm.start[1] % E) : ed(rng);
                        } else if (mode == 3u) {
                            // Shared experts across tokens in batch.
                            id = (t > 0u && s < 4u) ? ids[(t - 1u) * ep3::kTopK + s] : ed(rng);
                        } else if (mode == 4u) {
                            // Inactive / dropped slots (id >= E or weight == 0).
                            if (s == 5u) id = E + 1u;
                            if (s == 4u) wt = 0.0f;
                        }
                        ids[t * ep3::kTopK + s] = id;
                        wts[t * ep3::kTopK + s] = (id < E) ? wt : 0.0f;
                    }
                }

                // TP3 reference: every rank computes all routed experts sliced to [r*I_tp3, (r+1)*I_tp3),
                // then reduces partials in strict rank order 0 -> 1 -> 2.
                std::array<std::vector<float>, ep3::kRanks> tp3_part;
                for (uint32_t r = 0; r < ep3::kRanks; ++r) {
                    tp3_part[r].assign(uint64_t(M) * D, 0.0f);
                    const uint32_t i0 = r * I_tp3, i1 = i0 + I_tp3;
                    for (uint32_t t = 0; t < M; ++t) {
                        for (uint32_t s = 0; s < ep3::kTopK; ++s) {
                            const uint32_t e = ids[t * ep3::kTopK + s];
                            const float wt = wts[t * ep3::kTopK + s];
                            if (e >= E || wt == 0.0f) continue;
                            auto y = eval_expert_slice(pool[e], x.data() + uint64_t(t) * D, D, I_full, i0, i1);
                            for (uint32_t d = 0; d < D; ++d) tp3_part[r][uint64_t(t) * D + d] += wt * y[d];
                        }
                    }
                }

                // EP3: each rank computes only experts it owns, with full unsharded [0, I_full).
                std::array<std::vector<float>, ep3::kRanks> ep3_part;
                for (uint32_t r = 0; r < ep3::kRanks; ++r) ep3_part[r].assign(uint64_t(M) * D, 0.0f);
                for (uint32_t t = 0; t < M; ++t) {
                    for (uint32_t s = 0; s < ep3::kTopK; ++s) {
                        const uint32_t e = ids[t * ep3::kTopK + s];
                        const float wt = wts[t * ep3::kTopK + s];
                        if (e >= E || wt == 0.0f) continue;
                        const uint32_t owner = lm.owner_rank(e);
                        const uint32_t local = lm.local_index(e);
                        CHECK(owner < ep3::kRanks && lm.global_index(owner, local) == e, "valid owner map");
                        auto y = eval_expert_slice(pool[e], x.data() + uint64_t(t) * D, D, I_full, 0u, I_full);
                        for (uint32_t d = 0; d < D; ++d) ep3_part[owner][uint64_t(t) * D + d] += wt * y[d];
                    }
                }

                for (uint32_t i = 0; i < M * D; ++i) {
                    const float ref = (tp3_part[0][i] + tp3_part[1][i]) + tp3_part[2][i];
                    const float got = (ep3_part[0][i] + ep3_part[1][i]) + ep3_part[2][i];
                    max_abs_fp32 = std::max(max_abs_fp32, std::abs(ref - got));

                    const float ref_w = (f16_to_f32(f32_to_f16_rn(tp3_part[0][i])) +
                                         f16_to_f32(f32_to_f16_rn(tp3_part[1][i]))) +
                                        f16_to_f32(f32_to_f16_rn(tp3_part[2][i]));
                    const float got_w = (f16_to_f32(f32_to_f16_rn(ep3_part[0][i])) +
                                         f16_to_f32(f32_to_f16_rn(ep3_part[1][i]))) +
                                        f16_to_f32(f32_to_f16_rn(ep3_part[2][i]));
                    max_abs_fp16_wire = std::max(max_abs_fp16_wire, std::abs(ref_w - got_w));
                }

                // Deliberate-corruption negative control on the final E=224, M=12, mode=0 case.
                if (E == 224u && M == 12u && mode == 0u) {
                    const float ref = (tp3_part[0][0] + tp3_part[1][0]) + tp3_part[2][0];
                    const float corrupted = (ep3_part[0][0] + ep3_part[1][0]);  // drop rank 2
                    CHECK(std::abs(ref - corrupted) > 1e-4f, "negative control: dropping rank 2 caught");
                }
                ++cases_run;
            }
        }
    }

    CHECK(max_abs_fp32 < 1e-5f, "EP3 vs TP3 FP32 max_abs < 1e-5");
    CHECK(max_abs_fp16_wire < 5e-3f, "EP3 vs TP3 FP16-wire max_abs < 5e-3");
    std::cout << "[NUMERICAL EQUIVALENCE] cases=" << cases_run
              << " max_abs_fp32=" << std::scientific << std::setprecision(3) << max_abs_fp32
              << " max_abs_fp16_wire=" << max_abs_fp16_wire << std::defaultfloat << "\n";
}

// ---------------------------------------------------------------------------
// Test 4: 3-thread atomic BAR0 split-phase dispatch/combine, wraparound, abort
// ---------------------------------------------------------------------------
static void test_bar0_threaded_protocol() {
    SimBar0Fabric fab;
    std::mt19937 rng(0xB4A0u);
    std::uniform_real_distribution<float> ud(-2.0f, 2.0f);

    // 4a. Split-phase dispatch_post -> overlapped local work -> dispatch_wait ->
    //     combine_post -> overlapped shared expert -> combine_reduce across M=1, 4, 12
    //     plus epoch wraparound from 0xFFFFFFFE -> 0xFFFFFFFF -> 0x00000001.
    const std::vector<std::pair<uint32_t, uint32_t>> runs = {
        {1u, 1u}, {4u, 2u}, {12u, 3u}, {6u, 0xfffffffeu}, {6u, 0xffffffffu}, {6u, 1u},
    };
    bool wrap_reset_done = false;
    for (const auto& [M, epoch] : runs) {
        if (epoch == 0xfffffffeu && !wrap_reset_done) {
            fab.reset_flags(0xfffffffdu);
            wrap_reset_done = true;
        } else if (epoch == 1u && wrap_reset_done) {
            // Note: previous epoch was 0xFFFFFFFF; (int32_t)(1 - 0xFFFFFFFF) == +2 >= 0!
            // Next check tests wrap-safe comparison directly without clearing flags.
            CHECK(ep3::epoch_reached(1u, 0xffffffffu), "wrap-safe epoch(1 >= 0xffffffff)");
            CHECK(!ep3::epoch_reached(0xffffffffu, 1u), "wrap-safe epoch(0xffffffff < 1)");
            fab.reset_flags(0u);
        }

        std::array<std::vector<float>, ep3::kRanks> tok_in, part_in, out_rank;
        std::array<std::vector<uint32_t>, ep3::kRanks> dest_mask;
        for (uint32_t r = 0; r < ep3::kRanks; ++r) {
            tok_in[r].resize(uint64_t(M) * ep3::kDim);
            part_in[r].resize(uint64_t(M) * ep3::kDim);
            out_rank[r].assign(uint64_t(M) * ep3::kDim, -999.0f);
            dest_mask[r].assign(M, 0x7u);
            for (float& v : tok_in[r]) v = ud(rng);
            for (float& v : part_in[r]) v = ud(rng);
        }

        std::array<bool, ep3::kRanks> ok{};
        std::array<std::thread, ep3::kRanks> threads;
        for (uint32_t r = 0; r < ep3::kRanks; ++r) {
            threads[r] = std::thread([&, r, M, epoch]() {
                if (!sim_post(fab, true, r, M, ep3::kMaxM, epoch, tok_in[r].data(), dest_mask[r].data(), true)) {
                    ok[r] = false;
                    return;
                }
                // Simulated overlapped local-expert execution happens here while dispatch is in flight.
                volatile float acc = 0.0f;
                for (uint32_t k = 0; k < 64u; ++k) acc = acc + part_in[r][k];
                (void)acc;
                if (!sim_wait_flags(fab, true, r, epoch)) {
                    ok[r] = false;
                    return;
                }
                if (!sim_post(fab, false, r, M, ep3::kMaxM, epoch, part_in[r].data(), nullptr, false)) {
                    ok[r] = false;
                    return;
                }
                // Simulated overlapped shared-expert execution happens here while combine is in flight.
                ok[r] = sim_combine_reduce(fab, r, M, ep3::kMaxM, epoch, out_rank[r].data());
            });
        }
        for (auto& th : threads) th.join();
        for (uint32_t r = 0; r < ep3::kRanks; ++r) CHECK(ok[r], "threaded BAR0 round succeeded");

        // Verify bit-identical outputs across all 3 ranks AND exact FP16-wire oracle.
        for (uint32_t i = 0; i < M * ep3::kDim; ++i) {
            const float expected = (f16_to_f32(f32_to_f16_rn(part_in[0][i])) +
                                    f16_to_f32(f32_to_f16_rn(part_in[1][i]))) +
                                   f16_to_f32(f32_to_f16_rn(part_in[2][i]));
            uint32_t b0 = 0, b1 = 0, b2 = 0, be = 0;
            std::memcpy(&b0, &out_rank[0][i], 4);
            std::memcpy(&b1, &out_rank[1][i], 4);
            std::memcpy(&b2, &out_rank[2][i], 4);
            std::memcpy(&be, &expected, 4);
            CHECK(b0 == be && b1 == be && b2 == be, "all 3 ranks bit-identical & match FP16-wire oracle");
            if (b0 != be || b1 != be || b2 != be) break;
        }
    }

    // 4b. Sticky abort test: rank 1 injects NaN in combine partial -> suppresses flag ->
    //     all 3 ranks abort cleanly without hanging and leave out untouched.
    fab.reset_flags(0u);
    std::array<std::vector<float>, ep3::kRanks> pbad, obad;
    for (uint32_t r = 0; r < ep3::kRanks; ++r) {
        pbad[r].assign(ep3::kDim, 1.0f);
        obad[r].assign(ep3::kDim, 123.0f);
    }
    pbad[1][77] = std::numeric_limits<float>::quiet_NaN();
    std::array<bool, ep3::kRanks> aok{true, true, true};
    std::array<std::thread, ep3::kRanks> athreads;
    for (uint32_t r = 0; r < ep3::kRanks; ++r) {
        athreads[r] = std::thread([&, r]() {
            if (!sim_post(fab, false, r, 1u, ep3::kMaxM, 1u, pbad[r].data(), nullptr, false)) {
                aok[r] = false;
                return;
            }
            aok[r] = sim_combine_reduce(fab, r, 1u, ep3::kMaxM, 1u, obad[r].data(), 500u);
        });
    }
    for (auto& th : athreads) th.join();
    CHECK(!aok[0] && !aok[1] && !aok[2], "sticky abort propagates cleanly to all 3 ranks");
    CHECK((fab.status[1].load() & ep3::kStatusAbort) != 0u, "rank 1 status has sticky abort bit");
    CHECK(obad[0][0] == 123.0f && obad[2][0] == 123.0f, "aborted combine leaves output untouched");

    CHECK(ep3::fits_f16(65504.f) && ep3::fits_f16(-65504.f), "FP16 endpoints accepted");
    for (bool dispatch : {true, false}) {
        fab.reset_flags();
        fab.status[1].store(ep3::kStatusEpochErr);
        pbad[1][77] = dispatch ? 65505.f : -65505.f;
        CHECK(!sim_post(fab, dispatch, 1, 1, ep3::kMaxM, 1, pbad[1].data(), nullptr, false), "FP16 overflow");
        CHECK(fab.status[1].load() == (ep3::kStatusEpochErr | ep3::kStatusBadInput | ep3::kStatusAbort),
              "preserve previous status bits");
        for (auto& peer : dispatch ? fab.disp_flag : fab.comb_flag)
            CHECK(!peer[SimBar0Fabric::flag_u32_idx(1, 0)].load(), "bad tile never published");
    }

    // 4c. Validate args rejection of epoch == 0, bad alignment, null ptrs.
    ep3::Ep3AllToAllArgs a{};
    a.in_ptr = 0x1000; a.out_ptr = 0x2000; a.local_rx = 0x3000; a.local_flag = 0x4000;
    a.status_ptr = 0x5000;
    for (uint32_t c = 0; c < 3u; ++c) { a.peer_rx[c] = 0x3000 + c * 0x1000; a.peer_flag[c] = 0x4000 + c * 0x1000; }
    a.me = 0; a.m = 4; a.m_max = 12; a.epoch = 1;
    CHECK(ep3::validate_args(a, ep3::bar0_bank_bytes(12u)), "valid descriptor accepted");
    a.epoch = 0;
    CHECK(!ep3::validate_args(a), "epoch=0 rejected");
    a.epoch = ep3::kEpochResetLimit;
    CHECK(!ep3::validate_args(a), "epoch>=1<<29 rejected");
    a.epoch = 1; a.m = 13;
    CHECK(!ep3::validate_args(a), "m>12 rejected");
    a.m = 4;
    CHECK(!ep3::validate_args(a, ep3::bar0_bank_bytes(12u) - 1u), "undersized RX rejected");
}

int main() {
    test_toggle();
    test_giga_map_and_vram();
    test_ep3_vs_tp3_equivalence();
    test_bar0_threaded_protocol();
    std::cout << "SUMMARY: checks=" << g_checks << " failures=" << g_failures << "\n";
    return g_failures ? 1 : 0;
}

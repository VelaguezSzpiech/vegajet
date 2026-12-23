// SPDX-License-Identifier: AGPL-3.0-only
// CPU test for LuckySpec Phase 1 CoPrune (ops/kernels/vj_coprune.hpp, Verify-only VJ_DS41_VERIFY_COPRUNE=1).
//
// Proves, on metadata-driven routing windows shaped like the DS4.1 / HY4-Flash / Qwen4 routers:
//   (a) VJ_DS41_VERIFY_COPRUNE=0 is the bit-identical lossless baseline (weights copied byte-for-byte);
//   (b) every token retains its exact top-k_min core experts (kmin = 2 and 3);
//   (c) window core reuse admits non-core occurrences of E_core at zero extra unique-expert cost;
//   (d) residual E_tail selection matches aggregate normalized utility U(e), w_min and max_unique cap
//       with deterministic smaller-ID tie-break;
//   (e) post-prune per-token weight sums match the original sqrtsoftplus top-k sums within 1e-5;
//   (f) measurable unique-expert reduction across M=4 and M=6 windows (plus larger metadata shapes).
#include "core/spec_cascade.hpp"
#include "ops/kernels/vj_coprune.hpp"
#include "ops/kernels/vj_ds41_verify_m.hip"
#include "tests/test_common.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

using vjcoprune::Config;
using vjcoprune::HostOutput;
using vjcoprune::Stats;

struct Route {
    uint32_t M = 0, n_experts = 0, top_k = 0;
    std::vector<int32_t> ids;
    std::vector<float> w;
    std::vector<float> orig_sum;
};

float softplus_host(float z) { return z > 20.0f ? z : logf(1.0f + expf(z)); }
float sqrtsoftplus_host(float z) { return sqrtf(softplus_host(z)); }

uint32_t hash_u32(uint64_t x) {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdull;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ull;
    x ^= x >> 33;
    return static_cast<uint32_t>(x);
}

// Realistic router window: sqrtsoftplus scores -> top-k ids/weights -> norm_topk_prob * route_scale.
// Three shared experts rotate through the top-3 slots so (1) every token's top-2 core varies, (2) every
// shared expert is in E_core across the window yet appears as a non-core slot for another token, and
// (3) the remaining top_k-3 slots are token-private residual experts.
Route make_sqrtsoftplus_route(uint32_t M, uint32_t n_experts, uint32_t top_k, float route_scale = 1.5f) {
    VJ_CHECK(M >= 2u && top_k >= 4u && n_experts >= 128u);
    VJ_CHECK(64u + M * (top_k - 3u) <= n_experts);
    Route r;
    r.M = M; r.n_experts = n_experts; r.top_k = top_k;
    r.ids.resize(static_cast<size_t>(M) * top_k);
    r.w.resize(static_cast<size_t>(M) * top_k);
    r.orig_sum.assign(M, 0.0f);
    for (uint32_t m = 0; m < M; ++m) {
        std::vector<float> sigma(n_experts);
        for (uint32_t e = 0; e < n_experts; ++e) {
            const uint32_t h = hash_u32(0x9e3779b97f4a7c15ull ^ (uint64_t(e) << 32) ^ (uint64_t(m) << 8) ^ 0xC0FFEEu);
            const float z = -2.0f + 4.0f * (static_cast<float>(h & 0xFFFFFFu) / static_cast<float>(0xFFFFFFu));
            sigma[e] = sqrtsoftplus_host(z);
        }
        // Shared experts 0,1,2: top-3 slots, rotated by token m (rank2 shared expert is non-core reuse).
        const uint32_t s0 = (m + 0u) % 3u, s1 = (m + 1u) % 3u, s2 = (m + 2u) % 3u;
        sigma[s0] = sqrtsoftplus_host(6.0f);
        sigma[s1] = sqrtsoftplus_host(5.0f);
        sigma[s2] = sqrtsoftplus_host(4.0f);
        // Token-private residual experts, all below the shared top-3 and above the noise floor.
        const uint32_t priv_n = top_k - 3u;
        for (uint32_t j = 0; j < priv_n; ++j) {
            const uint32_t e = 64u + m * priv_n + j;
            sigma[e] = sqrtsoftplus_host(3.5f - 0.02f * static_cast<float>(j));
        }
        std::vector<uint32_t> order(n_experts);
        for (uint32_t e = 0; e < n_experts; ++e) order[e] = e;
        std::partial_sort(order.begin(), order.begin() + top_k, order.end(), [&](uint32_t a, uint32_t b) {
            if (sigma[a] != sigma[b]) return sigma[a] > sigma[b];
            return a < b;
        });
        float raw_sum = 0.0f;
        for (uint32_t j = 0; j < top_k; ++j) raw_sum += sigma[order[j]];
        float wsum = 0.0f;
        for (uint32_t j = 0; j < top_k; ++j) {
            const size_t p = static_cast<size_t>(m) * top_k + j;
            r.ids[p] = static_cast<int32_t>(order[j]);
            const float w = (sigma[order[j]] / raw_sum) * route_scale;
            r.w[p] = w;
            wsum += w;
        }
        r.orig_sum[m] = wsum;
    }
    return r;
}

struct RefResult {
    std::vector<uint8_t> admitted, core;
    std::vector<float> w_hat;
    uint32_t unique_before = 0, core_unique = 0, residual_selected = 0, unique_after = 0;
};

// Independent double-precision reference of Eqs. 3-7 (sorted residual list with smaller-id tie-break).
bool reference_select(const std::vector<int32_t>& ids, const std::vector<float>& w,
                      uint32_t M, uint32_t top_k, uint32_t n_experts,
                      uint32_t k_min, uint32_t max_unique, float w_min, RefResult& out) {
    const size_t np = static_cast<size_t>(M) * top_k;
    out.admitted.assign(np, 0u);
    out.core.assign(np, 0u);
    out.w_hat.assign(np, 0.0f);
    std::vector<double> S(M, 0.0);
    for (uint32_t m = 0; m < M; ++m)
        for (uint32_t j = 0; j < top_k; ++j) {
            const size_t p = size_t(m) * top_k + j;
            if (ids[p] >= 0) {
                if (ids[p] >= static_cast<int32_t>(n_experts)) return false;
                S[m] += w[p];
            }
        }
    std::vector<int32_t> experts;
    for (uint32_t m = 0; m < M; ++m)
        for (uint32_t j = 0; j < top_k; ++j) {
            const size_t p = size_t(m) * top_k + j;
            if (ids[p] >= 0 && std::find(experts.begin(), experts.end(), ids[p]) == experts.end())
                experts.push_back(ids[p]);
        }
    out.unique_before = static_cast<uint32_t>(experts.size());
    // Core per token: sort slot indices by double weight descending, tie slot index.
    std::vector<uint8_t> is_core_expert(experts.size(), 0u);
    for (uint32_t m = 0; m < M; ++m) {
        std::vector<uint32_t> slots;
        for (uint32_t j = 0; j < top_k; ++j)
            if (ids[size_t(m) * top_k + j] >= 0) slots.push_back(j);
        std::stable_sort(slots.begin(), slots.end(), [&](uint32_t a, uint32_t b) {
            const float wa = w[size_t(m) * top_k + a], wb = w[size_t(m) * top_k + b];
            if (wa != wb) return wa > wb;
            return a < b;
        });
        for (uint32_t r = 0; r < k_min && r < slots.size(); ++r) {
            const size_t p = size_t(m) * top_k + slots[r];
            out.core[p] = 1u;
            const auto it = std::find(experts.begin(), experts.end(), ids[p]);
            is_core_expert[static_cast<size_t>(it - experts.begin())] = 1u;
        }
    }
    std::vector<double> U(experts.size(), 0.0);
    for (uint32_t m = 0; m < M; ++m)
        for (uint32_t j = 0; j < top_k; ++j) {
            const size_t p = size_t(m) * top_k + j;
            if (ids[p] < 0) continue;
            const auto it = std::find(experts.begin(), experts.end(), ids[p]);
            U[static_cast<size_t>(it - experts.begin())] += static_cast<double>(w[p]) / S[m];
        }
    uint32_t n_core = 0;
    std::vector<std::pair<double, int32_t>> residual;
    for (size_t e = 0; e < experts.size(); ++e) {
        if (is_core_expert[e]) { ++n_core; continue; }
        if (U[e] < static_cast<double>(w_min)) continue;
        residual.push_back({U[e], experts[e]});
    }
    out.core_unique = n_core;
    std::sort(residual.begin(), residual.end(), [](const auto& a, const auto& b) {
        if (a.first != b.first) return a.first > b.first;
        return a.second < b.second;
    });
    const uint32_t m_res = max_unique == 0u ? static_cast<uint32_t>(residual.size())
                                            : (max_unique > n_core ? max_unique - n_core : 0u);
    const size_t take = std::min<size_t>(residual.size(), m_res);
    out.residual_selected = static_cast<uint32_t>(take);
    std::vector<int32_t> kept;
    for (size_t e = 0; e < experts.size(); ++e)
        if (is_core_expert[e]) kept.push_back(experts[e]);
    for (size_t i = 0; i < take; ++i) kept.push_back(residual[i].second);
    out.unique_after = static_cast<uint32_t>(kept.size());
    for (uint32_t m = 0; m < M; ++m) {
        double kept_sum = 0.0;
        for (uint32_t j = 0; j < top_k; ++j) {
            const size_t p = size_t(m) * top_k + j;
            if (ids[p] < 0) continue;
            const bool admit = std::find(kept.begin(), kept.end(), ids[p]) != kept.end();
            out.admitted[p] = admit ? 1u : 0u;
            if (admit) kept_sum += w[p];
        }
        for (uint32_t j = 0; j < top_k; ++j) {
            const size_t p = size_t(m) * top_k + j;
            if (out.admitted[p])
                out.w_hat[p] = static_cast<float>(static_cast<double>(w[p]) * S[m] / kept_sum);
            else
                out.w_hat[p] = 0.0f;
        }
    }
    return true;
}

void check_against_reference(const char* label, const Route& r, const Config& cfg) {
    HostOutput got;
    VJ_CHECK(vjcoprune::select_host(r.ids.data(), r.w.data(), r.n_experts, r.top_k, r.M, cfg, got));
    RefResult ref;
    VJ_CHECK(reference_select(r.ids, r.w, r.M, r.top_k, r.n_experts, cfg.k_min, cfg.max_unique,
                              cfg.w_min, ref));
    for (size_t p = 0; p < r.ids.size(); ++p) {
        VJ_CHECK(got.admitted[p] == ref.admitted[p]);
        VJ_CHECK(got.core[p] == ref.core[p]);
        if (got.admitted[p]) {
            VJ_CHECK(got.w_hat[p] > 0.0f);
            VJ_CHECK(std::fabs(got.w_hat[p] - ref.w_hat[p]) <= 1e-6f + 1e-5f * std::fabs(ref.w_hat[p]));
        } else {
            VJ_CHECK(got.w_hat[p] == 0.0f);
        }
    }
    VJ_CHECK(got.stats.unique_before == ref.unique_before);
    VJ_CHECK(got.stats.core_unique == ref.core_unique);
    VJ_CHECK(got.stats.residual_selected == ref.residual_selected);
    VJ_CHECK(got.stats.unique_after == ref.unique_after);
    // (b) exact top-k_min core retention per token.
    for (uint32_t m = 0; m < r.M; ++m) {
        std::vector<uint32_t> slots;
        for (uint32_t j = 0; j < r.top_k; ++j) {
            if (r.ids[size_t(m) * r.top_k + j] >= 0) slots.push_back(j);
        }
        std::stable_sort(slots.begin(), slots.end(), [&](uint32_t a, uint32_t b) {
            const float wa = r.w[size_t(m) * r.top_k + a], wb = r.w[size_t(m) * r.top_k + b];
            return wa != wb ? wa > wb : a < b;
        });
        for (uint32_t rank = 0; rank < cfg.k_min && rank < slots.size(); ++rank) {
            const size_t p = size_t(m) * r.top_k + slots[rank];
            VJ_CHECK(got.core[p] == 1u);
            VJ_CHECK(got.admitted[p] == 1u);
            // The core expert id must be present in the admitted expert set.
            const int32_t e = r.ids[p];
            bool present = false;
            for (size_t q = 0; q < r.ids.size(); ++q)
                if (got.admitted[q] && r.ids[q] == e) { present = true; break; }
            VJ_CHECK(present);
        }
    }
    // (c) window core reuse: every non-core occurrence of an E_core expert is admitted; E_core experts
    // never increase unique_after beyond core_unique + selected residual.
    std::vector<int32_t> core_experts;
    for (size_t p = 0; p < r.ids.size(); ++p)
        if (got.core[p]) core_experts.push_back(r.ids[p]);
    std::sort(core_experts.begin(), core_experts.end());
    core_experts.erase(std::unique(core_experts.begin(), core_experts.end()), core_experts.end());
    for (size_t p = 0; p < r.ids.size(); ++p) {
        if (r.ids[p] < 0) continue;
        if (std::find(core_experts.begin(), core_experts.end(), r.ids[p]) != core_experts.end())
            VJ_CHECK(got.admitted[p] == 1u);
    }
    VJ_CHECK(got.stats.unique_after == got.stats.core_unique + got.stats.residual_selected);
    // (e) Eq. 6 weight-sum preservation within 1e-5.
    for (uint32_t m = 0; m < r.M; ++m) {
        double sum = 0.0;
        for (uint32_t j = 0; j < r.top_k; ++j) sum += got.w_hat[size_t(m) * r.top_k + j];
        VJ_CHECK(std::fabs(sum - static_cast<double>(r.orig_sum[m])) <= 1e-5);
    }
    (void)label;
}

const char* g_env_name = nullptr;
const char* g_env_val = nullptr;
const char* env_gv(const char* n) {
    return (g_env_name && std::strcmp(n, g_env_name) == 0) ? g_env_val : nullptr;
}

void check_config_and_default() {
    // (a) VJ_DS41_VERIFY_COPRUNE defaults to 0 (lossless) and parses 2|3 / caps / threshold / boundary knobs.
    const auto gv = env_gv;
    g_env_name = nullptr; g_env_val = nullptr;
    Config c = vjcoprune::config_from_env(gv);
    VJ_CHECK(!c.enabled && c.k_min == 2u && c.max_unique == 0u && c.w_min == 0.0f &&
             c.protect_head == 1u && c.protect_tail == 1u);
    g_env_name = "VJ_DS41_VERIFY_COPRUNE"; g_env_val = "0";
    VJ_CHECK(!vjcoprune::config_from_env(gv).enabled);
    g_env_val = "off";
    VJ_CHECK(!vjcoprune::config_from_env(gv).enabled);
    g_env_val = "1";
    VJ_CHECK(vjcoprune::config_from_env(gv).enabled);
    g_env_name = "VJ_DS41_COPRUNE_KMIN"; g_env_val = "3";
    VJ_CHECK(vjcoprune::config_from_env(gv).k_min == 3u);
    g_env_val = "1";
    VJ_CHECK(vjcoprune::config_from_env(gv).k_min == 2u);  // unsupported keeps default 2
    g_env_name = "VJ_DS41_COPRUNE_MAX_UNIQUE"; g_env_val = "14";
    VJ_CHECK(vjcoprune::config_from_env(gv).max_unique == 14u);
    g_env_val = "0";
    VJ_CHECK(vjcoprune::config_from_env(gv).max_unique == 0u);
    g_env_name = "VJ_DS41_COPRUNE_WMIN"; g_env_val = "0.125";
    VJ_CHECK(std::fabs(vjcoprune::config_from_env(gv).w_min - 0.125f) < 1e-7f);
    g_env_val = "-1";
    VJ_CHECK(vjcoprune::config_from_env(gv).w_min == 0.0f);
    g_env_name = "VJ_DS41_COPRUNE_H"; g_env_val = "2";
    VJ_CHECK(vjcoprune::config_from_env(gv).protect_head == 2u);
    g_env_name = "VJ_DS41_COPRUNE_TAIL"; g_env_val = "3";
    VJ_CHECK(vjcoprune::config_from_env(gv).protect_tail == 3u);
    g_env_name = nullptr; g_env_val = nullptr;

    // Boundary-layer policy: only interior layers [h, L - t_tail) prune.
    Config b = vjcoprune::config_from_env(gv);
    VJ_CHECK(b.protect_head == 1u && b.protect_tail == 1u);
    VJ_CHECK(vjcoprune::layer_protected(b, -1, 40u));
    VJ_CHECK(vjcoprune::layer_protected(b, 0, 40u));
    VJ_CHECK(!vjcoprune::layer_protected(b, 1, 40u));
    VJ_CHECK(!vjcoprune::layer_protected(b, 38, 40u));
    VJ_CHECK(vjcoprune::layer_protected(b, 39, 40u));
    VJ_CHECK(vjcoprune::layer_protected(b, 40, 40u));  // MTP / non-backbone id conservatively protected
    b.protect_head = 2u; b.protect_tail = 2u;
    VJ_CHECK(vjcoprune::layer_protected(b, 1, 40u) && !vjcoprune::layer_protected(b, 2, 40u) &&
             !vjcoprune::layer_protected(b, 37, 40u) && vjcoprune::layer_protected(b, 38, 40u));

    // Disabled path (VJ_DS41_VERIFY_COPRUNE=0) is byte-identical to the baseline routing.
    const Route r = make_sqrtsoftplus_route(4u, 384u, 6u);
    Config off;
    HostOutput base;
    VJ_CHECK(vjcoprune::select_host(r.ids.data(), r.w.data(), r.n_experts, r.top_k, r.M, off, base));
    VJ_CHECK(base.w_hat.size() == r.w.size());
    VJ_CHECK(std::memcmp(base.w_hat.data(), r.w.data(), r.w.size() * sizeof(float)) == 0);
    for (size_t p = 0; p < r.ids.size(); ++p)
        VJ_CHECK(base.admitted[p] == (r.ids[p] >= 0 ? 1u : 0u));
    VJ_CHECK(base.stats.unique_before == base.stats.unique_after);
    VJ_CHECK(base.stats.dropped_pairs == 0u);
    // Kernel ABI defaults leave coprune_flags == 0 and carry the host kernarg-byte constants.
    VJ_CHECK(vjverify::kVjVerifyGuM4KernargBytes == sizeof(vjverify::VerifyGuMArgs) &&
             vjverify::kVjVerifyGuM6KernargBytes == sizeof(vjverify::VerifyGuMArgs) &&
             vjverify::kVjVerifyDownM4KernargBytes == sizeof(vjverify::VerifyDownMArgs) &&
             vjverify::kVjVerifyDownM6KernargBytes == sizeof(vjverify::VerifyDownMArgs));
    VJ_CHECK(offsetof(vjverify::VerifyGuMArgs, coprune_flags) == 152 &&
             offsetof(vjverify::VerifyDownMArgs, coprune_flags) == 248);
    VJ_CHECK(sizeof(vjcoprune::Workspace) <= 6144u &&
             vjcoprune::kMaxDevicePairs >= 512u / 32u * 8u);  // covers HY4 top-16 / M=8 window
}

void check_models_and_reduction() {
    // (f) measurable unique-expert reduction on M=4 and M=6 windows (DS4.1 384E/top-6) for kmin 2/3.
    for (uint32_t M : {4u, 6u}) {
        const Route r = make_sqrtsoftplus_route(M, 384u, 6u);
        for (uint32_t m = 0; m < M; ++m) VJ_CHECK(std::fabs(r.orig_sum[m] - 1.5f) <= 1e-5f);
        for (uint32_t kmin : {2u, 3u}) {
            for (uint32_t cap : {10u, 12u, 14u, 16u}) {
                Config cfg;
                cfg.enabled = true; cfg.k_min = kmin; cfg.max_unique = cap; cfg.w_min = 0.0f;
                check_against_reference("ds41", r, cfg);
                HostOutput out;
                VJ_CHECK(vjcoprune::select_host(r.ids.data(), r.w.data(), r.n_experts, r.top_k, r.M, cfg, out));
                const uint32_t expect_after = std::max(out.stats.core_unique,
                                                       std::min(out.stats.unique_before, cap));
                VJ_CHECK(out.stats.unique_after <= expect_after);
                if (cap < out.stats.unique_before)
                    VJ_CHECK(out.stats.unique_after < out.stats.unique_before);
                else
                    VJ_CHECK(out.stats.unique_after == out.stats.unique_before);
                // Core reuse still admits non-core occurrences of E_core experts.
                bool saw_reuse = false;
                for (size_t p = 0; p < r.ids.size(); ++p)
                    if (out.core[p] == 0u && out.admitted[p] == 1u) saw_reuse = true;
                VJ_CHECK(saw_reuse);
                std::printf("coprune reduction         M=%u kmin=%u cap=%u unique %u -> %u core=%u tail=%u: PASS\n",
                            M, kmin, cap, out.stats.unique_before, out.stats.unique_after,
                            out.stats.core_unique, out.stats.residual_selected);
            }
        }
        // Threshold-only mode (max_unique = 0, w_min > 0) also trims low-utility private experts.
        Config thr;
        thr.enabled = true; thr.k_min = 2u; thr.max_unique = 0u; thr.w_min = 0.18f;
        check_against_reference("ds41-thr", r, thr);
        HostOutput out;
        VJ_CHECK(vjcoprune::select_host(r.ids.data(), r.w.data(), r.n_experts, r.top_k, r.M, thr, out));
        VJ_CHECK(out.stats.unique_after < out.stats.unique_before);
    }

    // Transfer test: HY4-Flash (512E/top-16, M=8) and Qwen4-35B-A3B (256E/top-8, M=6).
    struct Model { const char* name; uint32_t n_experts, top_k, M, kmin, cap; };
    for (const Model& md : {Model{"hy4-flash-512e-top16", 512u, 16u, 8u, 3u, 40u},
                            Model{"qwen4-35b-256e-top8", 256u, 8u, 6u, 2u, 16u}}) {
        const Route r = make_sqrtsoftplus_route(md.M, md.n_experts, md.top_k);
        Config cfg;
        cfg.enabled = true; cfg.k_min = md.kmin; cfg.max_unique = md.cap; cfg.w_min = 0.0f;
        check_against_reference(md.name, r, cfg);
        HostOutput out;
        VJ_CHECK(vjcoprune::select_host(r.ids.data(), r.w.data(), r.n_experts, r.top_k, r.M, cfg, out));
        VJ_CHECK(out.stats.unique_before > out.stats.unique_after);
        VJ_CHECK(out.stats.unique_after <= md.cap);
        VJ_CHECK(r.ids.size() <= vjcoprune::kMaxDevicePairs);
        std::printf("coprune transfer          %-22s M=%u topk=%u unique %u -> %u core=%u: PASS\n",
                    md.name, md.M, md.top_k, out.stats.unique_before, out.stats.unique_after,
                    out.stats.core_unique);
    }
}

void check_ties_core_reuse_and_edge_cases() {
    // Deterministic smaller-ID tie-break for equal residual utility: experts 10 and 20 each occur once
    // with the same weight in different tokens; cap = |E_core| + 1 must pick 10.
    const uint32_t M = 2u, top_k = 6u;
    std::vector<int32_t> ids = {
        100, 101, 10, 30, 31, 32,
        102, 103, 20, 40, 41, 42,
    };
    std::vector<float> w = {
        5.0f, 4.0f, 1.0f, 1.0f, 1.0f, 1.0f,
        5.0f, 4.0f, 1.0f, 1.0f, 1.0f, 1.0f,
    };
    Config cfg;
    cfg.enabled = true; cfg.k_min = 2u; cfg.max_unique = 6u; cfg.w_min = 0.0f;  // core=4, residual budget=2
    HostOutput out;
    VJ_CHECK(vjcoprune::select_host(ids.data(), w.data(), 200u, top_k, M, cfg, out));
    VJ_CHECK(out.stats.core_unique == 4u && out.stats.residual_selected == 2u);
    // Equal-utility residual pool: id 10 (w=1 in token 0) and id 20 (w=1 in token 1) both U=1/13.
    // The other residual slots 30..42 also have weight 1 and thus the same U; smaller IDs win:
    // 10 and 20 are the two smallest residual IDs. Test a single-slot budget to isolate 10 vs 20.
    cfg.max_unique = 5u;  // residual budget 1
    VJ_CHECK(vjcoprune::select_host(ids.data(), w.data(), 200u, top_k, M, cfg, out));
    VJ_CHECK(out.stats.residual_selected == 1u);
    bool got10 = false, got20 = false;
    for (size_t p = 0; p < ids.size(); ++p) {
        if (ids[p] == 10u && out.admitted[p]) got10 = true;
        if (ids[p] == 20u && out.admitted[p]) got20 = true;
    }
    VJ_CHECK(got10 && !got20);

    // Hard core budget: max_unique == |E_core| drops every residual expert but still admits all
    // occurrences of E_core at zero extra unique-expert cost (window core reuse).
    const Route r = make_sqrtsoftplus_route(4u, 384u, 6u);
    HostOutput probe;
    Config base;
    base.enabled = true; base.k_min = 2u; base.max_unique = 0u; base.w_min = 0.0f;
    VJ_CHECK(vjcoprune::select_host(r.ids.data(), r.w.data(), r.n_experts, r.top_k, r.M, base, probe));
    Config floor_cap = base;
    floor_cap.max_unique = probe.stats.core_unique;
    check_against_reference("core-floor", r, floor_cap);
    HostOutput capped;
    VJ_CHECK(vjcoprune::select_host(r.ids.data(), r.w.data(), r.n_experts, r.top_k, r.M, floor_cap, capped));
    VJ_CHECK(capped.stats.residual_selected == 0u);
    VJ_CHECK(capped.stats.unique_after == capped.stats.core_unique);
    bool core_reuse = false;
    for (size_t p = 0; p < r.ids.size(); ++p)
        if (capped.core[p] == 0u && capped.admitted[p] == 1u) core_reuse = true;
    VJ_CHECK(core_reuse);

    // Invalid metadata is rejected (id out of range / zero weight sum / bad k_min).
    std::vector<int32_t> bad_ids = {0, 1, 2, 3, 4, 500};
    std::vector<float> bw(6, 1.0f);
    HostOutput bad;
    VJ_CHECK(!vjcoprune::select_host(bad_ids.data(), bw.data(), 384u, 6u, 1u, base, bad));
    std::vector<int32_t> zero_ids = {0, 1, 2, 3, 4, 5};
    std::vector<float> zw(6, 0.0f);
    VJ_CHECK(!vjcoprune::select_host(zero_ids.data(), zw.data(), 384u, 6u, 1u, base, bad));
    Config badk = base; badk.k_min = 0u;
    VJ_CHECK(!vjcoprune::select_host(zero_ids.data(), zw.data(), 384u, 6u, 1u, badk, bad));

    // TOPP / max-experts inactive sentinel slots (id=-1, w=0) stay inactive and contribute no unique expert.
    Route inact = make_sqrtsoftplus_route(4u, 384u, 6u);
    for (uint32_t m = 0; m < inact.M; ++m) {
        inact.ids[size_t(m) * inact.top_k + 5] = -1;
        inact.w[size_t(m) * inact.top_k + 5] = 0.0f;
        float s = 0.0f;
        for (uint32_t j = 0; j < inact.top_k; ++j) s += inact.w[size_t(m) * inact.top_k + j];
        inact.orig_sum[m] = s;
    }
    check_against_reference("inactive-slot", inact, base);
}

void check_dspark_and_chained_suffix_windows() {
    // DSpark draft widths verify as M=2..6 windows; each width keeps core + sums and can trim private tails.
    for (uint32_t M = 2u; M <= 6u; ++M) {
        const Route r = make_sqrtsoftplus_route(M, 384u, 6u);
        Config cfg;
        cfg.enabled = true; cfg.k_min = 2u; cfg.max_unique = 10u; cfg.w_min = 0.0f;
        check_against_reference("dspark", r, cfg);
        HostOutput out;
        VJ_CHECK(vjcoprune::select_host(r.ids.data(), r.w.data(), r.n_experts, r.top_k, r.M, cfg, out));
        VJ_CHECK(out.stats.unique_after <= 10u);
        if (out.stats.unique_before > 10u) VJ_CHECK(out.stats.unique_after < out.stats.unique_before);
    }
    // Chained Suffix Cascade M=8..12 splits into lean m4/m6 pass windows (8=4+4, 10=6+4, 12=6+6).
    // CoPrune is applied independently inside each pass's weight-major expert-union builder.
    for (uint32_t rows : {8u, 10u, 12u}) {
        const auto plan = vegajet::spec_cascade::plan_burst(rows);
        VJ_CHECK(plan.rows == rows && plan.chained());
        uint32_t covered = 0u;
        uint64_t before = 0, after = 0;
        for (uint32_t pass_m : plan.passes) {
            VJ_CHECK(pass_m >= 2u && pass_m <= 6u);  // m4/m6 kernel ceiling
            const Route r = make_sqrtsoftplus_route(pass_m, 384u, 6u);
            Config cfg;
            cfg.enabled = true; cfg.k_min = 2u; cfg.max_unique = 10u; cfg.w_min = 0.0f;
            check_against_reference("suffix-pass", r, cfg);
            HostOutput out;
            VJ_CHECK(vjcoprune::select_host(r.ids.data(), r.w.data(), r.n_experts, r.top_k, r.M, cfg, out));
            VJ_CHECK(out.stats.unique_after <= 10u);
            if (out.stats.unique_before > 10u)
                VJ_CHECK(out.stats.unique_after < out.stats.unique_before);
            before += out.stats.unique_before;
            after += out.stats.unique_after;
            covered += pass_m;
        }
        VJ_CHECK(covered == rows && after < before);
        std::printf("coprune suffix cascade   M=%u passes=%zu unique %llu -> %llu: PASS\n",
                    rows, plan.passes.size(), (unsigned long long)before, (unsigned long long)after);
    }
}

}  // namespace

int main() {
    check_config_and_default();
    check_models_and_reduction();
    check_ties_core_reuse_and_edge_cases();
    check_dspark_and_chained_suffix_windows();
    std::printf("DS41 verify CoPrune CPU test PASS\n");
    return 0;
}

// SPDX-License-Identifier: AGPL-3.0-only
// LuckySpec CoPrune (arXiv:2612.19204v1 Section 3.1, Eqs. 3-7): window-aware, core-anchored expert pruning.
//
// The selector is metadata-driven: it takes (n_experts, top_k, M) and the routing pairs
// {(e_{t,j}, w_{t,j})} for a verification window of M tokens, so the same rule transfers to
// DS4.1 (384E/top-6), HY4-Flash (512E/top-16) and Qwen4-35B-A3B (256E/top-8).
//
// Exact model implemented below:
//   * active pair: e >= 0 in [0, n_experts); weight w >= 0.
//   * per-token total S_t = sum_{j=0}^{k-1} w_{t,j} > 0, w_norm(t,j) = w_{t,j} / S_t.
//   * intra-token rank r(t,j) orders active slots by descending weight, ties by smaller slot index.
//   * Eq. 3: per-token core floor r(t,j) < k_min; E_core = union over tokens of core expert ids.
//   * Eq. 4: U(e) = sum_{t,j: e_{t,j} = e} w_norm(t,j).
//   * Eq. 5: admission = (r < k_min) OR (e in E_core) OR (e in S*) -- core reuse is free, so every
//     occurrence of an E_core expert is kept at zero extra unique-expert cost.
//   * Eq. 7: residual E_tail = U(T) \ E_core; optional threshold U(e) >= w_min; optional hard cap
//     max_unique keeps |E_core| + max(0, max_unique - |E_core|) unique experts, choosing the residual
//     experts with largest U(e) and deterministic smaller-id tie-break.
//   * Eq. 6: per-token renormalization w_hat_{t,j} = w_{t,j} * S_t / sum_{i in K_t} w_{t,i} for
//     admitted slots and 0 for dropped slots, so sum_{j in K_t} w_hat_{t,j} == S_t (within float
//     roundoff; <= 1e-5 for the router sqrtsoftplus top-k sums).
#ifndef VJ_COPRUNE_HPP
#define VJ_COPRUNE_HPP

#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#if !defined(__HIP_DEVICE_COMPILE__)
#include <algorithm>
#include <cmath>
#include <vector>
#endif

#if defined(__HIP_DEVICE_COMPILE__)
#define VJ_COPRUNE_INLINE __device__ __forceinline__
#else
#define VJ_COPRUNE_INLINE inline
#endif
#if defined(__HIP__) || defined(__HIPCC__)
#define VJ_COPRUNE_HD __host__ __device__ __forceinline__
#else
#define VJ_COPRUNE_HD inline
#endif

namespace vjcoprune {

constexpr uint32_t kFlagEnabled = 1u << 0;
// AcceptMoE (arXiv:2608.02989): commitment-weighted self-sizing expert set. Used instead of CoPrune
// when VJ_DS41_ACCEPTMOE=1; shares the Workspace, destination fields and weight-renorm slot.
constexpr uint32_t kFlagAcceptMoe = 1u << 1;

// Device selector workspace bounds cover the speculative verify windows this header is wired into
// (M <= 12, top_k <= 16; DS4.1 verify geometry is M <= 6, top_k = 6 => np <= 36).  Host selection has
// no fixed bound.  The workspace lives over the kernel's existing LDS scratch before first use, so it
// adds no LDS ceiling pressure.
constexpr uint32_t kMaxDeviceM = 12u;
constexpr uint32_t kMaxDeviceTopK = 16u;
constexpr uint32_t kMaxDevicePairs = kMaxDeviceM * kMaxDeviceTopK;  // 192

struct alignas(16) Workspace {
    int32_t id[kMaxDevicePairs];
    float w[kMaxDevicePairs];
    float util[kMaxDevicePairs];
    uint32_t flags[kMaxDevicePairs];
    float tok_sum[kMaxDeviceM];
};

// Flags stored in Workspace::flags per pair:
//   bit 0 active (id >= 0)
//   bit 1 pair is in its token's top-k_min core
//   bit 2 pair is the first occurrence (representative) of its expert id
//   bit 3 representative's expert is in E_core (any occurrence is core)
//   bit 4 representative's expert is selected in the residual set S*
//   bit 5 pair is admitted (expert in E_core union S*)
constexpr uint32_t kPairActive = 1u << 0;
constexpr uint32_t kPairCore = 1u << 1;
constexpr uint32_t kPairRep = 1u << 2;
constexpr uint32_t kPairExpertCore = 1u << 3;
constexpr uint32_t kPairExpertSelected = 1u << 4;
constexpr uint32_t kPairAdmitted = 1u << 5;

struct Config {
    bool enabled = false;       // VJ_DS41_VERIFY_COPRUNE, opt-in default 0
    uint32_t k_min = 2;         // VJ_DS41_COPRUNE_KMIN, default 2 (supports 2|3)
    uint32_t max_unique = 0;    // VJ_DS41_COPRUNE_MAX_UNIQUE, default 0 = unconstrained
    float w_min = 0.0f;         // VJ_DS41_COPRUNE_WMIN, default 0 = no threshold
    uint32_t protect_head = 1;  // first protect_head layers protected (default 1)
    uint32_t protect_tail = 1;  // last protect_tail layers protected (default 1)
    // AcceptMoE (opt-in, default OFF): self-sizing commitment-weighted verifier expert set.
    bool acceptmoe = false;         // VJ_DS41_ACCEPTMOE
    float acceptmoe_beta = 0.5f;    // VJ_DS41_ACCEPTMOE_BETA (paper default beta=0.5)
    float acceptmoe_alpha = 0.75f;  // VJ_DS41_ACCEPTMOE_ALPHA suffix-draft decay alpha^m
};

inline bool env_truthy(const char* v) {
    if (!v || !*v) return false;
    return strcmp(v, "1") == 0 || strcmp(v, "on") == 0 || strcmp(v, "true") == 0 || strcmp(v, "yes") == 0;
}

inline uint32_t parse_u32_env(const char* v, uint32_t dflt, uint32_t lo, uint32_t hi) {
    if (!v || !*v) return dflt;
    char* end = nullptr;
    const unsigned long n = strtoul(v, &end, 10);
    if (end == v) return dflt;
    while (*end == ' ' || *end == '\t' || *end == '\r' || *end == '\n') ++end;
    if (*end != '\0' || n < lo || n > hi) return dflt;
    return static_cast<uint32_t>(n);
}

inline float parse_f32_env(const char* v, float dflt) {
    if (!v || !*v) return dflt;
    char* end = nullptr;
    const float x = strtof(v, &end);
    if (end == v || !isfinite(x) || x < 0.0f) return dflt;
    while (*end == ' ' || *end == '\t' || *end == '\r' || *end == '\n') ++end;
    if (*end != '\0') return dflt;
    return x;
}

inline Config config_from_env(const char* (*gv)(const char*) = nullptr) {
    const auto get = [gv](const char* name) -> const char* {
        return gv ? gv(name) : getenv(name);
    };
    Config c;
    c.enabled = env_truthy(get("VJ_DS41_VERIFY_COPRUNE"));
    // KMIN supports 2 | 3; any other spelling keeps the default 2.
    {
        const uint32_t k = parse_u32_env(get("VJ_DS41_COPRUNE_KMIN"), 2u, 2u, 3u);
        c.k_min = k;
    }
    c.max_unique = parse_u32_env(get("VJ_DS41_COPRUNE_MAX_UNIQUE"), 0u, 0u, 65535u);
    c.w_min = parse_f32_env(get("VJ_DS41_COPRUNE_WMIN"), 0.0f);
    c.protect_head = parse_u32_env(get("VJ_DS41_COPRUNE_H"), 1u, 0u, 4096u);
    if (const char* p = get("VJ_DS41_COPRUNE_PROTECT_HEAD")) c.protect_head = parse_u32_env(p, c.protect_head, 0u, 4096u);
    c.protect_tail = parse_u32_env(get("VJ_DS41_COPRUNE_TAIL"), 1u, 0u, 4096u);
    if (const char* p = get("VJ_DS41_COPRUNE_PROTECT_TAIL")) c.protect_tail = parse_u32_env(p, c.protect_tail, 0u, 4096u);
    c.acceptmoe = env_truthy(get("VJ_DS41_ACCEPTMOE"));
    if (const char* p = get("VJ_DS41_ACCEPTMOE_BETA")) {
        const float b = parse_f32_env(p, c.acceptmoe_beta);
        if (b >= 0.0f && b <= 4.0f) c.acceptmoe_beta = b;
    }
    if (const char* p = get("VJ_DS41_ACCEPTMOE_ALPHA")) {
        const float a = parse_f32_env(p, c.acceptmoe_alpha);
        if (a > 0.0f && a <= 1.0f) c.acceptmoe_alpha = a;
    }
    return c;
}

// Boundary-layer rule for Section 3.1: only interior MoE layers l in [h, L - t_tail) may prune.
// Non-backbone / missing layer ids are conservative (protected).
inline bool layer_protected(const Config& c, int32_t layer, uint32_t n_layers) {
    if (layer < 0) return true;
    const uint32_t l = static_cast<uint32_t>(layer);
    if (l < c.protect_head) return true;
    if (n_layers == 0u) return false;
    if (c.protect_tail == 0u) return l >= n_layers;
    return l >= n_layers || l >= n_layers - (c.protect_tail < n_layers ? c.protect_tail : n_layers);
}

VJ_COPRUNE_HD uint32_t effective_k_min(uint32_t k_min, uint32_t top_k) {
    if (top_k == 0u) return 0u;
    if (k_min == 0u) k_min = 1u;
    return k_min > top_k ? top_k : k_min;
}

// ----------------------------------------------------------------------------------------------------------------
// Device block-cooperative selector over an already-loaded Workspace (id/w/tok_sum populated by the caller
// before the first barrier).  Only threads [0, max(M, np)) do work; every thread in the block must call the
// function because it contains __syncthreads().  Writes per-token Eq. 6 renorm factors to renorm_out[M].
// ----------------------------------------------------------------------------------------------------------------
#if defined(__HIP_DEVICE_COMPILE__)
VJ_COPRUNE_INLINE void device_select_ws(Workspace* ws, uint32_t M, uint32_t top_k,
                                        uint32_t k_min, uint32_t max_unique, float w_min,
                                        float* renorm_out) {
    const uint32_t tid = threadIdx.x;
    const uint32_t np = M * top_k;
    const uint32_t km = effective_k_min(k_min, top_k);

    // Phase 1: per-token core rank (descending weight, slot-index tie-break) and first-occurrence reps.
    if (tid < np) {
        uint32_t fl = ws->flags[tid];
        if (fl & kPairActive) {
            const uint32_t m = tid / top_k;
            const uint32_t s = tid - m * top_k;
            const float wp = ws->w[tid];
            uint32_t rank = 0u;
            for (uint32_t j = 0u; j < top_k; ++j) {
                const uint32_t q = m * top_k + j;
                if (!(ws->flags[q] & kPairActive)) continue;
                const float wq = ws->w[q];
                if (wq > wp || (wq == wp && j < s)) ++rank;
            }
            if (rank < km) fl |= kPairCore;
            const int32_t idp = ws->id[tid];
            bool rep = true;
#pragma unroll 1
            for (uint32_t q = 0u; q < tid; ++q) {
                if ((ws->flags[q] & kPairActive) && ws->id[q] == idp) { rep = false; break; }
            }
            if (rep) fl |= kPairRep;
        }
        ws->flags[tid] = fl;
    }
    __syncthreads();

    // Phase 2: aggregate normalized utility U(e) (Eq. 4) and E_core membership for each representative.
    if (tid < np) {
        uint32_t fl = ws->flags[tid];
        if (fl & kPairRep) {
            const int32_t idp = ws->id[tid];
            float u = 0.0f;
            uint32_t core = 0u;
#pragma unroll 1
            for (uint32_t q = 0u; q < np; ++q) {
                if (!(ws->flags[q] & kPairActive) || ws->id[q] != idp) continue;
                const uint32_t m = q / top_k;
                const float S = ws->tok_sum[m];
                if (S > 0.0f) u += ws->w[q] / S;
                if (ws->flags[q] & kPairCore) core = 1u;
            }
            ws->util[tid] = u;
            if (core) fl |= kPairExpertCore;
            ws->flags[tid] = fl;
        } else {
            ws->util[tid] = 0.0f;
        }
    }
    __syncthreads();

    // Phase 3: residual selection on E_tail = U(T) \ E_core (Eqs. 5/7 threshold + hard unique cap).
    if (tid < np) {
        uint32_t fl = ws->flags[tid];
        if (fl & kPairRep) {
            bool sel = false;
            if (!(fl & kPairExpertCore)) {
                const float up = ws->util[tid];
                const int32_t idp = ws->id[tid];
                if (up >= w_min) {
                    if (max_unique == 0u) {
                        sel = true;
                    } else {
                        uint32_t n_core = 0u;
#pragma unroll 1
                        for (uint32_t q = 0u; q < np; ++q) {
                            if ((ws->flags[q] & (kPairRep | kPairExpertCore)) == (kPairRep | kPairExpertCore))
                                ++n_core;
                        }
                        const uint32_t m_res = max_unique > n_core ? (max_unique - n_core) : 0u;
                        if (m_res > 0u) {
                            uint32_t outrank = 0u;
#pragma unroll 1
                            for (uint32_t q = 0u; q < np; ++q) {
                                if (q == tid) continue;
                                const uint32_t fq = ws->flags[q];
                                if (!(fq & kPairRep) || (fq & kPairExpertCore)) continue;
                                const float uq = ws->util[q];
                                if (uq < w_min) continue;
                                if (uq > up || (uq == up && ws->id[q] < idp)) ++outrank;
                            }
                            if (outrank < m_res) sel = true;
                        }
                    }
                }
            }
            if (sel) fl |= kPairExpertSelected;
            ws->flags[tid] = fl;
        }
    }
    __syncthreads();

    // Phase 4: admission mask per pair: every active occurrence of E_core (zero-cost reuse) or S*.
    if (tid < np) {
        uint32_t fl = ws->flags[tid];
        if (fl & kPairActive) {
            const int32_t idp = ws->id[tid];
#pragma unroll 1
            for (uint32_t q = 0u; q < np; ++q) {
                const uint32_t fq = ws->flags[q];
                if ((fq & kPairRep) && ws->id[q] == idp &&
                    (fq & (kPairExpertCore | kPairExpertSelected))) {
                    fl |= kPairAdmitted;
                    break;
                }
            }
            ws->flags[tid] = fl;
        }
    }
    __syncthreads();

    // Phase 5: Eq. 6 weight-sum-preserving renormalization factor S_t / sum_{K_t} w.
    if (tid < M) {
        float kept = 0.0f;
#pragma unroll 1
        for (uint32_t j = 0u; j < top_k; ++j) {
            const uint32_t p = tid * top_k + j;
            const uint32_t fl = ws->flags[p];
            if ((fl & kPairActive) && (fl & kPairAdmitted)) kept += ws->w[p];
        }
        const float S = ws->tok_sum[tid];
        renorm_out[tid] = (kept > 0.0f) ? (S / kept) : 1.0f;
    }
    __syncthreads();
}

// AcceptMoE commitment-weighted self-sizing selector (arXiv:2608.02989 Eqs. 3-6).
// Token 0 is the lossless anchor: its full top-k expert set A is always admitted (no per-token core floor is
// forced on speculative tokens m >= 1). Residual expert utility is weighted by alpha_m = commitment[m]^beta
// where commitment[m] = prod_{j<m} p_j (or alpha^m for suffix drafts), and the non-anchor eligible count is
// the effective rank ceil(exp(H(q))) of the residual demand distribution, clamped to enforce |S| >= top_k.
// The caller passes beta in coprune_wmin (>= 0) and commitment pointer f32[M].
VJ_COPRUNE_INLINE void device_select_acceptmoe_ws(Workspace* ws, uint32_t M, uint32_t top_k,
                                                  uint32_t /*k_min*/, float beta,
                                                  uint64_t commit_va, float* renorm_out) {
    using VjGpf = const float __attribute__((address_space(1)))*;
    const VjGpf commit = commit_va ? reinterpret_cast<VjGpf>(commit_va) : static_cast<VjGpf>(nullptr);
    const uint32_t tid = threadIdx.x;
    const uint32_t np = M * top_k;
    if (tid < np) {
        uint32_t fl = ws->flags[tid];
        if (fl & kPairActive) {
            const int32_t idp = ws->id[tid];
            bool rep = true;
#pragma unroll 1
            for (uint32_t q = 0u; q < tid; ++q)
                if ((ws->flags[q] & kPairActive) && ws->id[q] == idp) { rep = false; break; }
            if (rep) fl |= kPairRep;
            const uint32_t m = tid / top_k;
            if (m == 0u) fl |= kPairCore;  // whole token-0 row is the anchor (k_min = top_k at pos 0)
            bool anchor = false;
#pragma unroll 1
            for (uint32_t j = 0u; j < top_k; ++j)
                if ((ws->flags[j] & kPairActive) && ws->id[j] == idp) { anchor = true; break; }
            if (anchor) fl |= kPairExpertCore;
        }
        ws->flags[tid] = fl;
        ws->util[tid] = 0.0f;
    }
    __syncthreads();
    // Residual utility U_R(e) = sum_t alpha_t * (w_{t,e} / S_t), only for non-anchor representatives.
    if (tid < np && (ws->flags[tid] & kPairRep) && !(ws->flags[tid] & kPairExpertCore)) {
        const int32_t idp = ws->id[tid];
        float u = 0.0f;
#pragma unroll 1
        for (uint32_t q = 0u; q < np; ++q) {
            if (!(ws->flags[q] & kPairActive) || ws->id[q] != idp) continue;
            const uint32_t m = q / top_k;
            const float S = ws->tok_sum[m];
            if (!(S > 0.0f)) continue;
            float c = commit ? commit[m] : 1.0f;
            if (!(c > 0.0f) || !isfinite(c)) c = 0.0f;
            const float alpha = beta == 0.5f ? sqrtf(c) : (beta == 0.0f ? 1.0f : (beta == 1.0f ? c : (c > 0.0f ? __expf(beta * __logf(c)) : 0.0f)));
            u += alpha * (ws->w[q] / S);
        }
        ws->util[tid] = u;
    }
    __syncthreads();
    // Eligible set self-sizing from residual demand entropy: S = A union Top_{n_er}(U_R).
    if (tid < np && (ws->flags[tid] & kPairRep) && !(ws->flags[tid] & kPairExpertCore)) {
        uint32_t anchor_n = 0u, residual_n = 0u;
        float Z = 0.0f;
#pragma unroll 1
        for (uint32_t q = 0u; q < np; ++q) {
            if (!(ws->flags[q] & kPairRep)) continue;
            if (ws->flags[q] & kPairExpertCore) { ++anchor_n; continue; }
            ++residual_n;
            const float uq = ws->util[q];
            if (uq > 0.0f) Z += uq;
        }
        uint32_t n_er = 0u;
        if (Z > 0.0f) {
            const float invZ = 1.0f / Z;
            float H = 0.0f;
#pragma unroll 1
            for (uint32_t q = 0u; q < np; ++q) {
                if (!(ws->flags[q] & kPairRep) || (ws->flags[q] & kPairExpertCore)) continue;
                const float uq = ws->util[q];
                if (!(uq > 0.0f)) continue;
                const float p = uq * invZ;
                H -= p * __logf(p);
            }
            const float eff = __expf(H);
            n_er = static_cast<uint32_t>(ceilf(eff - 1e-6f));
        }
        const uint32_t min_res = anchor_n < top_k ? top_k - anchor_n : 0u;
        if (n_er < min_res) n_er = min_res;
        if (n_er > residual_n) n_er = residual_n;
        const int32_t idp = ws->id[tid];
        const float up = ws->util[tid];
        uint32_t outrank = 0u;
#pragma unroll 1
        for (uint32_t q = 0u; q < np; ++q) {
            if (q == tid || !(ws->flags[q] & kPairRep) || (ws->flags[q] & kPairExpertCore)) continue;
            const float uq = ws->util[q];
            if (uq > up || (uq == up && ws->id[q] < idp)) ++outrank;
        }
        if (outrank < n_er) ws->flags[tid] |= kPairExpertSelected;
    }
    __syncthreads();
    // Admission: every active occurrence of an anchor or selected residual expert.
    if (tid < np && (ws->flags[tid] & kPairActive)) {
        const int32_t idp = ws->id[tid];
#pragma unroll 1
        for (uint32_t q = 0u; q < np; ++q) {
            const uint32_t fq = ws->flags[q];
            if ((fq & kPairRep) && ws->id[q] == idp &&
                (fq & (kPairExpertCore | kPairExpertSelected))) {
                ws->flags[tid] |= kPairAdmitted;
                break;
            }
        }
    }
    __syncthreads();
    // Weight-sum-preserving per-token renormalization (Eq. 6): token 0 keeps factor 1.0 (all admitted).
    if (tid < M) {
        float kept = 0.0f;
#pragma unroll 1
        for (uint32_t j = 0u; j < top_k; ++j) {
            const uint32_t p = tid * top_k + j;
            const uint32_t fl = ws->flags[p];
            if ((fl & kPairActive) && (fl & kPairAdmitted)) kept += ws->w[p];
        }
        const float S = ws->tok_sum[tid];
        renorm_out[tid] = (kept > 0.0f) ? (S / kept) : 1.0f;
    }
    __syncthreads();
}
#endif

// ----------------------------------------------------------------------------------------------------------------
// Host reference / unit-test selector.  Exact same ordering and arithmetic as device_select_ws, with no
// fixed-size workspace bound.  When cfg.enabled is false it returns the lossless baseline bytes verbatim.
// ----------------------------------------------------------------------------------------------------------------
#if !defined(__HIP_DEVICE_COMPILE__)

struct Stats {
    uint32_t active_pairs = 0;
    uint32_t unique_before = 0;
    uint32_t core_unique = 0;
    uint32_t residual_selected = 0;
    uint32_t unique_after = 0;
    uint32_t dropped_pairs = 0;
};

struct HostOutput {
    std::vector<uint8_t> admitted;  // [M*top_k]
    std::vector<float> w_hat;       // [M*top_k]
    std::vector<uint8_t> core;      // [M*top_k] per-pair top-k_min core flag
    Stats stats;
};

inline bool select_host(const int32_t* ids, const float* weights, uint32_t n_experts, uint32_t top_k, uint32_t M,
                        const Config& cfg, HostOutput& out) {
    if (!ids || !weights || top_k == 0u || M == 0u || n_experts == 0u) return false;
    const size_t np = static_cast<size_t>(M) * top_k;
    out.admitted.assign(np, 0u);
    out.w_hat.assign(weights, weights + np);
    out.core.assign(np, 0u);
    out.stats = Stats{};

    // Count unique active experts before any pruning (lossless baseline statistic).
    {
        std::vector<int32_t> seen;
        seen.reserve(np);
        for (size_t p = 0; p < np; ++p) {
            if (ids[p] < 0) continue;
            if (ids[p] >= static_cast<int32_t>(n_experts)) return false;
            bool dup = false;
            for (int32_t e : seen) if (e == ids[p]) { dup = true; break; }
            if (!dup) seen.push_back(ids[p]);
            ++out.stats.active_pairs;
        }
        out.stats.unique_before = static_cast<uint32_t>(seen.size());
    }
    if (!cfg.enabled) {
        for (size_t p = 0; p < np; ++p) {
            if (ids[p] >= 0) out.admitted[p] = 1u;
            // w_hat stays a bit-identical copy of the input weights.
        }
        out.stats.unique_after = out.stats.unique_before;
        return true;
    }
    if (cfg.k_min == 0u || cfg.k_min > top_k) return false;
    if (!(cfg.w_min >= 0.0f) || !isfinite(cfg.w_min)) return false;

    std::vector<float> S(M, 0.0f);
    for (uint32_t m = 0; m < M; ++m)
        for (uint32_t j = 0; j < top_k; ++j) {
            const size_t p = static_cast<size_t>(m) * top_k + j;
            if (ids[p] < 0) continue;
            if (weights[p] < 0.0f || !isfinite(weights[p])) return false;
            S[m] += weights[p];
        }
    for (uint32_t m = 0; m < M; ++m)
        if (!(S[m] > 0.0f)) return false;

    // Phase 1: core rank and representative flags.
    std::vector<uint32_t> flags(np, 0u);
    std::vector<float> util(np, 0.0f);
    for (size_t p = 0; p < np; ++p) {
        if (ids[p] < 0) continue;
        flags[p] |= kPairActive;
        const uint32_t m = static_cast<uint32_t>(p) / top_k;
        const uint32_t s = static_cast<uint32_t>(p) % top_k;
        const float wp = weights[p];
        uint32_t rank = 0u;
        for (uint32_t j = 0; j < top_k; ++j) {
            const size_t q = static_cast<size_t>(m) * top_k + j;
            if (ids[q] < 0) continue;
            const float wq = weights[q];
            if (wq > wp || (wq == wp && j < s)) ++rank;
        }
        if (rank < cfg.k_min) { flags[p] |= kPairCore; out.core[p] = 1u; }
        bool rep = true;
        for (size_t q = 0; q < p; ++q)
            if (ids[q] == ids[p]) { rep = false; break; }
        if (rep) flags[p] |= kPairRep;
    }

    // Phase 2: U(e) and E_core membership.
    for (size_t p = 0; p < np; ++p) {
        if (!(flags[p] & kPairRep)) continue;
        const int32_t idp = ids[p];
        float u = 0.0f;
        uint32_t core = 0u;
        for (size_t q = 0; q < np; ++q) {
            if (ids[q] != idp) continue;
            const uint32_t m = static_cast<uint32_t>(q) / top_k;
            u += weights[q] / S[m];
            if (flags[q] & kPairCore) core = 1u;
        }
        util[p] = u;
        if (core) flags[p] |= kPairExpertCore;
    }
    for (size_t p = 0; p < np; ++p)
        if (flags[p] & kPairExpertCore) { ++out.stats.core_unique; }

    // Phase 3: residual threshold + hard unique budget.
    for (size_t p = 0; p < np; ++p) {
        if (!(flags[p] & kPairRep)) continue;
        if (flags[p] & kPairExpertCore) continue;
        bool sel = false;
        const float up = util[p];
        if (up >= cfg.w_min) {
            if (cfg.max_unique == 0u) {
                sel = true;
            } else {
                uint32_t n_core = 0u;
                for (size_t q = 0; q < np; ++q)
                    if ((flags[q] & (kPairRep | kPairExpertCore)) == (kPairRep | kPairExpertCore)) ++n_core;
                const uint32_t m_res = cfg.max_unique > n_core ? (cfg.max_unique - n_core) : 0u;
                if (m_res > 0u) {
                    uint32_t outrank = 0u;
                    for (size_t q = 0; q < np; ++q) {
                        if (q == p) continue;
                        if (!(flags[q] & kPairRep) || (flags[q] & kPairExpertCore)) continue;
                        const float uq = util[q];
                        if (uq < cfg.w_min) continue;
                        if (uq > up || (uq == up && ids[q] < ids[p])) ++outrank;
                    }
                    if (outrank < m_res) sel = true;
                }
            }
        }
        if (sel) { flags[p] |= kPairExpertSelected; ++out.stats.residual_selected; }
    }

    // Phase 4: admission per pair (core experts reused at zero cost for every occurrence).
    for (size_t p = 0; p < np; ++p) {
        if (!(flags[p] & kPairActive)) continue;
        for (size_t q = 0; q < np; ++q) {
            if ((flags[q] & kPairRep) && ids[q] == ids[p] &&
                (flags[q] & (kPairExpertCore | kPairExpertSelected))) {
                flags[p] |= kPairAdmitted;
                break;
            }
        }
        if (flags[p] & kPairAdmitted) out.admitted[p] = 1u;
        else ++out.stats.dropped_pairs;
    }

    // Phase 5: Eq. 6 renormalization.
    for (uint32_t m = 0; m < M; ++m) {
        float kept = 0.0f;
        for (uint32_t j = 0; j < top_k; ++j) {
            const size_t p = static_cast<size_t>(m) * top_k + j;
            if ((flags[p] & kPairActive) && (flags[p] & kPairAdmitted)) kept += weights[p];
        }
        const float renorm = (kept > 0.0f) ? (S[m] / kept) : 1.0f;
        for (uint32_t j = 0; j < top_k; ++j) {
            const size_t p = static_cast<size_t>(m) * top_k + j;
            if (flags[p] & kPairAdmitted)
                out.w_hat[p] = weights[p] * renorm;
            else
                out.w_hat[p] = 0.0f;
        }
    }
    // Unique expert counts after pruning.
    {
        std::vector<int32_t> seen;
        seen.reserve(np);
        for (size_t p = 0; p < np; ++p) {
            if (!(flags[p] & kPairAdmitted)) continue;
            bool dup = false;
            for (int32_t e : seen) if (e == ids[p]) { dup = true; break; }
            if (!dup) seen.push_back(ids[p]);
        }
        out.stats.unique_after = static_cast<uint32_t>(seen.size());
    }
    return true;
}

// Host reference of AcceptMoE (arXiv:2608.02989 Eqs. 3-6), exact same ordering/arithmetic as the device selector.
// Token 0 always keeps its complete top-k (`k_min = top_k` for position 0); m >= 1 self-size by commitment-weighted
// residual demand entropy. Returns per-token admitted mask, Eq. 6 renormalized weights, and unique-expert stats.
inline bool select_acceptmoe_host(const int32_t* ids, const float* weights, const float* commit,
                                  uint32_t n_experts, uint32_t top_k, uint32_t M, const Config& cfg,
                                  HostOutput& out) {
    if (!ids || !weights || top_k == 0u || M == 0u || n_experts == 0u) return false;
    const size_t np = static_cast<size_t>(M) * top_k;
    out.admitted.assign(np, 0u);
    out.core.assign(np, 0u);
    out.w_hat.assign(np, 0.0f);
    out.stats = Stats{};
    std::vector<double> S(M, 0.0);
    std::vector<int32_t> experts;
    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t j = 0; j < top_k; ++j) {
            const size_t p = size_t(m) * top_k + j;
            if (ids[p] < 0) continue;
            if (ids[p] >= int32_t(n_experts) || weights[p] < 0.0f || !isfinite(weights[p])) return false;
            S[m] += weights[p];
            ++out.stats.active_pairs;
            if (std::find(experts.begin(), experts.end(), ids[p]) == experts.end()) experts.push_back(ids[p]);
        }
    }
    out.stats.unique_before = static_cast<uint32_t>(experts.size());
    std::vector<int32_t> anchors;
    for (uint32_t j = 0; j < top_k; ++j) {
        const size_t p = j;
        if (ids[p] < 0) continue;
        out.core[p] = 1u;  // token 0 anchor row is never pruned
        if (std::find(anchors.begin(), anchors.end(), ids[p]) == anchors.end()) anchors.push_back(ids[p]);
    }
    out.stats.core_unique = static_cast<uint32_t>(anchors.size());
    const float beta = cfg.acceptmoe_beta;
    std::vector<int32_t> residual;
    std::vector<double> util;
    for (int32_t e : experts) {
        if (std::find(anchors.begin(), anchors.end(), e) != anchors.end()) continue;
        double u = 0.0;
        for (uint32_t m = 0; m < M; ++m) {
            if (!(S[m] > 0.0)) continue;
            double c = commit ? double(commit[m]) : 1.0;
            if (!(c > 0.0) || !isfinite(c)) c = 0.0;
            const double alpha = beta == 0.5f ? std::sqrt(c) : (beta == 0.0f ? 1.0 : (beta == 1.0f ? c : std::pow(c, beta)));
            for (uint32_t j = 0; j < top_k; ++j) {
                const size_t p = size_t(m) * top_k + j;
                if (ids[p] == e) u += alpha * (double(weights[p]) / S[m]);
            }
        }
        residual.push_back(e);
        util.push_back(u);
    }
    double Z = 0.0;
    for (double u : util) if (u > 0.0) Z += u;
    uint32_t n_er = 0u;
    if (Z > 0.0) {
        double H = 0.0;
        for (double u : util) if (u > 0.0) { const double q = u / Z; H -= q * std::log(q); }
        n_er = static_cast<uint32_t>(std::ceil(std::exp(H) - 1e-12));
    }
    const uint32_t min_res = anchors.size() < top_k ? top_k - uint32_t(anchors.size()) : 0u;
    if (n_er < min_res) n_er = min_res;
    if (n_er > residual.size()) n_er = static_cast<uint32_t>(residual.size());
    std::vector<int32_t> selected = anchors;
    std::vector<size_t> order(residual.size());
    for (size_t i = 0; i < order.size(); ++i) order[i] = i;
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        if (util[a] != util[b]) return util[a] > util[b];
        return residual[a] < residual[b];
    });
    for (uint32_t i = 0; i < n_er && i < order.size(); ++i)
        selected.push_back(residual[order[i]]);
    out.stats.residual_selected = n_er;
    for (size_t p = 0; p < np; ++p) {
        if (ids[p] < 0) continue;
        if (std::find(selected.begin(), selected.end(), ids[p]) != selected.end()) {
            out.admitted[p] = 1u;
        } else {
            ++out.stats.dropped_pairs;
        }
    }
    for (uint32_t m = 0; m < M; ++m) {
        double kept = 0.0;
        for (uint32_t j = 0; j < top_k; ++j) {
            const size_t p = size_t(m) * top_k + j;
            if (out.admitted[p]) kept += weights[p];
        }
        const double renorm = (kept > 0.0) ? S[m] / kept : 1.0;
        for (uint32_t j = 0; j < top_k; ++j) {
            const size_t p = size_t(m) * top_k + j;
            out.w_hat[p] = out.admitted[p] ? static_cast<float>(double(weights[p]) * renorm) : 0.0f;
        }
    }
    out.stats.unique_after = static_cast<uint32_t>(selected.size());
    return true;
}
#endif  // !__HIP_DEVICE_COMPILE__

}  // namespace vjcoprune

#endif  // VJ_COPRUNE_HPP

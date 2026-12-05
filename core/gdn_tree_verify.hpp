// SPDX-License-Identifier: AGPL-3.0-only
// TreeWY verify reference for the gated delta rule (one head, FP32 state, CPU only).
//
// The rule the engine runs per GDN head, token t, state S [dk x dv] (rows = key dim, cols = value dim):
//     Sd     = exp(g_t) * S                     decay, g_t in [-0.5, 0] so exp(g_t) in (0, 1]
//     pred   = Sd^T k_t                         prediction out of the decayed state
//     delta  = beta_t * (v_t - pred)            rank-1 update vector
//     S      = Sd + k_t delta^T
//     o_t    = scale * S^T q_t                   output read off the updated state
//
// Two independent evaluations of one verify batch of n tokens:
//
//   gdn_chrono()  the definition, t = 0..n-1 in order, one step per token.
//
//   gdn_tree_wy() the same recurrence in WY form, one pass over the whole batch. With
//                 G_t = exp(g_0 + ... + g_t)   (cumulative decay)
//                 A_ij = beta_i (G_i/G_j) (k_i . k_j)   for j < i   (strictly lower, nilpotent: A^n = 0)
//                   (I + A) U = beta * (V - diag(G) K S0^T)   -> U by forward substitution
//                   (I + A) W = beta * K                       -> W, the delta-rule "w"
//                   S_t = G_t S0 + sum_{j<=t} (G_t/G_j) k_j u_j^T
//                   o_t = scale * ( G_t (S0^T q_t) + sum_{j<=t} (G_t/G_j) (k_j . q_t) u_j )
//                 so every output and every prefix state S_0..S_n of the batch comes out of one chunk
//                 evaluation. u_i depends on j < i only, hence a rejected token never reaches an earlier
//                 prefix: the runtime commits states[a] for the accepted length a and drops the rest
//                 without re-running the recurrence (rollback isolation).
//
// Exactness contract: the FIRST token of a TreeWY batch takes the chronological path verbatim (the same
// step helper gdn_chrono uses), so prefix a = 0 is S0 byte-for-byte and prefix a = 1 -- state and output --
// is bit-identical to gdn_chrono. That covers the usual single-token accept without any rounding argument.
// Prefixes a >= 2 evaluate the WY operator with FP64 accumulation and store FP32: mathematically equal to
// the recurrence (WY is the recurrence, not an approximation), differing from the FP32 chronological pass
// only by rounding, measured <= 1e-5 for n <= 13 and dk = dv in {64, 128}.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace vegajet::spec {

// Widest TreeWY verify batch: the sealed GDN verify widths carry at most 12 drafts plus the verified root.
constexpr uint32_t kGdnTreeWyMaxTokens = 13;

// One head's verify batch. All planes are contiguous; token t occupies q/k rows [t*dk, (t+1)*dk) and the
// v row [t*dv, (t+1)*dv). The state is row-major S[r*dv + c], r over dk, c over dv, and S0 is the committed
// state the batch starts from (unchanged by either evaluation).
struct GdnBatch {
    uint32_t dk = 0;  // key/query width
    uint32_t dv = 0;  // value/output width
    uint32_t n = 0;   // tokens in the verify batch
    std::vector<float> s0;    // dk*dv, row-major
    std::vector<float> q;     // n*dk
    std::vector<float> k;     // n*dk
    std::vector<float> v;     // n*dv
    std::vector<float> g;     // n, log decays (<= 0 for a stable gate)
    std::vector<float> beta;  // n, write strengths in (0, 1)
    float scale = 1.0f;       // output scale (1/sqrt(dk) for the usual GDN head)
};

// Outputs and every prefix state of one batch. states[a] is the state after committing a tokens, so
// states[0] == S0 and states[n] is the state after the whole batch.
struct GdnVerify {
    uint32_t dk = 0, dv = 0, n = 0;
    std::vector<float> out;     // n*dv, row t = o_t
    std::vector<float> states;  // (n+1)*dk*dv, prefix a at offset a*dk*dv
    // TreeWY by-products (empty from gdn_chrono): U = T(beta (v - G S0^T k)) and W = T(beta k), one row
    // per token, FP32. The runtime reuses them for the follow-on projection instead of refetching S.
    std::vector<float> u;  // n*dv
    std::vector<float> w;  // n*dk

    size_t stride() const { return size_t(dk) * size_t(dv); }
    // Prefix state a (a <= n), or nullptr when out of range.
    const float* state(uint32_t a) const {
        return a <= n && states.size() >= size_t(a + 1) * stride() ? states.data() + size_t(a) * stride()
                                                                  : nullptr;
    }
    // Output row t (t < n), or nullptr when out of range.
    const float* output(uint32_t t) const {
        return t < n && out.size() >= size_t(t + 1) * dv ? out.data() + size_t(t) * dv : nullptr;
    }
};

// (a) chronological reference: the recurrence step by step, FP32 state, outputs and states[0..n].
bool gdn_chrono(const GdnBatch& b, GdnVerify* out, std::string* err = nullptr);

// (b) TreeWY: all n outputs and all n prefix states in one chunk evaluation (n <= kGdnTreeWyMaxTokens).
bool gdn_tree_wy(const GdnBatch& b, GdnVerify* out, std::string* err = nullptr);

// ---- Single-write verify + recompute-on-reject: the runtime's GDN verify path (TreeWY above stays as a
// reference). One pass reads S0 once, steps the batch chronologically in scratch (the registers of a GPU
// kernel), emits every output, and keeps only the final state S_n: one state write per verify. Committing
// a == n takes S_n as is; a < n replays a steps from S0 with the recorded per-token inputs (q, k, v, g, beta
// -- the batch itself). Both paths use gdn_chrono's step verbatim, so every output and every committed state
// is bit-identical to the chronological FP32 pass for any accepted length (no reassociation, unlike
// TreeWY a >= 2). Widths up to kGdnSingleWriteMaxTokens (root + 16 drafts, M = 5..16).
// Recorded inputs are kept in FP32: compacting them to FP16 would break the bit-exact contract unless the
// forward pass consumes the same FP16 values.
constexpr uint32_t kGdnSingleWriteMaxTokens = 17;

struct GdnSingleWrite {
    uint32_t dk = 0, dv = 0, n = 0;
    std::vector<float> out;     // n*dv
    std::vector<float> s_full;  // dk*dv, state after all n tokens (the single write)
    uint32_t state_writes = 0;  // state writes the verify pass made (1)
};

bool gdn_single_write_verify(const GdnBatch& b, GdnSingleWrite* out, std::string* err = nullptr);
// State after accepting a tokens. a == n: S_n, no recompute. a < n: replay of a steps from b.s0 (replayed
// steps reported in *replayed). False when a > n or the batch / record disagree; dst untouched then.
bool gdn_single_write_commit(const GdnBatch& b, const GdnSingleWrite& r, uint32_t a, std::vector<float>* dst,
                             uint32_t* replayed = nullptr);

// Commit/rollback primitive: copies the state after accepting a tokens into dst (dk*dv floats). a == 0
// yields S0 unchanged, byte for byte. False when a > n or the result is malformed; dst is left untouched.
bool gdn_commit_prefix(const GdnVerify& r, uint32_t a, std::vector<float>* dst);

}  // namespace vegajet::spec

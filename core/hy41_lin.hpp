// SPDX-License-Identifier: AGPL-3.0-only
// Attention half without the launches "query norm" and "k_b" (ops/kernels/vj_hy41_lin.hip). From q_a to the query of the core everything is
// linear but for one scale s = rsqrt(mean(q_a . x)^2 + eps), so no workgroup ever waits for another one:
//   lin_in4     q8s_in4; the q_a groups also leave D * (q_a . x) and the sum of squares of their own 64 rows
//   lin_qk      group (head, t): 64 rows of q_b on that, times s; t < 3: these 64 values times their 64 columns of k_b, a partial query;
//               t = 3: the rotary part. One more group beside them: the cache row (and qr, for the index scan).
//   lin_beside  vj_hy41_beside that adds the three partial queries while it reads them
// s, qr and the cache row are bit for bit those of vj_hy41_query_norm. q and the query differ in the last bits.
#pragma once
#include <stdint.h>
#include "core/hy41_beside.hpp"
#include "ops/kernels/hy41/vj_hy41_q8s_attn_abi.hpp"
namespace vegajet::hy41 {
constexpr uint32_t kLinRow = 3u * kKvRank + kRot;                 // of one head: partial queries of k_b columns 0, 64, 128, then the rotary part
constexpr uint32_t kLinQd = kQRank + kQRank / 64u;                // D * qa, then the 16 sums of squares of qa
struct LinInKA { Q8sInKA in; uint64_t d, qd; };                   // segment 0 is q_a
struct LinQkKA {
    uint64_t q_b, k_b, qd, rope, part;                            // part f32[nh][kLinRow]
    uint64_t kv, kv_norm, cache, qa, qa_norm, qr;                 // the last group; cache 0: another card owns this position; qr 0: nobody reads it
    uint32_t nh, pos, sparse, pad;
};
static_assert(sizeof(LinQkKA) == 104);
// @core2 (ops/kernels/vj_hy41_core2.hip): one kernel for the window layers and one for the sparse layers
inline bool is_core2(const char* k, bool sparse) { return !__builtin_strcmp(k, sparse ? "vj_hy41_core2_spr" : "vj_hy41_core2_win"); }
inline bool is_lin_core(const char* k) { return !__builtin_strcmp(k, "vj_hy41_lin_beside") || !__builtin_strcmp(k, "vj_hy41_lin_query") || is_core2(k, false) || is_core2(k, true); }   // BesideKA all
template <class Need> inline bool lin_qk_spans(const LinQkKA& a, uint32_t gx, uint64_t cache_bytes, Need need) {
    if (!a.nh || a.nh > 32u || gx != 4u * a.nh + 1u || a.sparse > 1u || (a.sparse && a.pos >= kMirrored)) return false;
    if (!need(a.q_b, uint64_t(a.nh) * kHeadDim * q8_stride(kQRank), "q_b") || !need(a.k_b, uint64_t(a.nh) * kKvRank * q8_stride(kNope), "k_b") ||
        !need(a.qd, kLinQd * 4ull, "qd") || !need(a.rope, kRot * 4ull, "rope") || !need(a.part, uint64_t(a.nh) * kLinRow * 4u, "part")) return false;
    if (!a.qr && (a.qa || a.qa_norm)) return false;
    if (a.qr && (!need(a.qr, kQRank * 4ull, "qr") || !need(a.qa, kQRank * 4ull, "qa") || !need(a.qa_norm, kQRank * 4ull, "qa_norm"))) return false;
    if (!a.cache) return true;
    const uint64_t last = a.sparse ? sparse_at(a.pos, kKvRow - 1u) + 1u : uint64_t(a.pos % kWindowRing + 1u) * kKvRow;
    return last * 2u <= cache_bytes && need(a.cache, last * 2u, "cache") && need(a.kv, kKvRow * 4ull, "kv") && need(a.kv_norm, kKvRank * 4ull, "kv_norm");
}
}  // namespace vegajet::hy41

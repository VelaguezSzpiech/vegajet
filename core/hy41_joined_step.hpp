// SPDX-License-Identifier: AGPL-3.0-only
// Launch lists for the joined attention kernels (ops/kernels/vj_hy41_q8s_struct.hip), on a finished q8s list, with or without beside:
//   head: query_norm + q_b + k_b in one launch, tail: values + out in one launch. No group waits; the last group of a head carries on.
#pragma once
#include "core/hy41_q8s_step.hpp"
#include "ops/kernels/hy41/vj_hy41_q8s_struct_abi.hpp"
#include <cstring>
#include <vector>
namespace vegajet::hy41 {
struct JoinedOpts {
    uint64_t head_done = 0;                   // kQ8sQbKbDoneBytes, zero once
    uint64_t tail_tmp = 0, tail_done = 0;     // kQ8sValOutTmpBytes; kQ8sValOutDoneBytes, zero once
    bool head_win = true, head_spr = true;
    uint32_t tail_win = 0, tail_spr = 0;      // slices per head 2, 3, 4 or 6; 0: values and out stay two launches
};
inline const char* tail_kernel(uint32_t s) {
    return s == 2u ? "vj_hy41_q8s_val_out_s2" : s == 3u ? "vj_hy41_q8s_val_out_s3" : s == 4u ? "vj_hy41_q8s_val_out_s4" : s == 6u ? "vj_hy41_q8s_val_out_s6" : nullptr;
}
template <class KA> inline bool joined_get(const Launch& x, const char* kernel, KA& a) {
    if (!x.kernel || std::strcmp(x.kernel, kernel) || x.bytes != sizeof a || x.gy != 1u) return false;
    std::memcpy(&a, x.ka, sizeof a);
    return true;
}
template <class KA> inline void joined_put(Launch& x, const char* kernel, const char* what, uint32_t gx, uint32_t block, const KA& a) {
    static_assert(sizeof a <= sizeof x.ka);
    x.kernel = kernel; x.what = what; x.gx = gx; x.gy = 1u; x.block = block; x.bytes = sizeof a;
    std::memset(x.ka, 0, sizeof x.ka);
    std::memcpy(x.ka, &a, sizeof a);
}
inline bool joined_head(const Launch& norm, const Launch& qb, const Launch& kb, uint64_t done, Launch& out) {
    QueryNormKA n; Q8sOneKA q; AbsorbKA k;
    if (!done || !joined_get(norm, "vj_hy41_query_norm", n) || !joined_get(qb, "vj_hy41_q8s_one_f8x2", q) || !joined_get(kb, "vj_hy41_q8s_kb_loop", k)) return false;
    if (norm.layer != qb.layer || qb.layer != kb.layer || norm.gx != 1u || !k.nh || k.nh > kMaxHeads || n.sparse > 1u) return false;
    if (q.x != n.qr || q.y != k.q || q.cols != kQRank || q.rows != k.nh * kHeadDim || q.mode != kQ8sStore || q.tmp || k.rope != n.rope) return false;
    out = norm;
    joined_put(out, "vj_hy41_q8s_qnorm_qb_kb", "query norm+q_b+k_b", k.nh * 4u, 512u, Q8sQnormQbKbKA{n, q.w, k.k_b, k.q, k.qh, done, k.nh, 0u});
    return true;
}
inline bool joined_tail(const Launch& val, const Launch& o, uint64_t tmp, uint64_t done, uint32_t s, Launch& out) {
    ValuesKA v; Q8sOneKA m;
    if (!tmp || !done || !tail_kernel(s) || !joined_get(val, "vj_hy41_q8s_val", v)) return false;
    if (!joined_get(o, "vj_hy41_q8s_one_l16", m) && !joined_get(o, "vj_hy41_q8s_one_l8", m)) return false;
    if (val.layer != o.layer || !v.nh || v.nh > kMaxHeads || m.x != v.o || m.cols != v.nh * kHeadDim || m.rows != kDim || m.mode != kQ8sStore || m.tmp) return false;
    out = val;
    joined_put(out, tail_kernel(s), "values+out", v.nh * s, 256u, Q8sValOutKA{v.lat, v.v_b, v.gate, m.w, m.y, tmp, done, v.nh, 0u});
    return true;
}
// The addresses of one joined launch. cache_bytes: what the layer's cache holds. need(va, bytes, name) answers for one span.
template <class Need> inline bool joined_spans(const Launch& x, uint64_t cache_bytes, Need need) {
    Q8sQnormQbKbKA a; Q8sValOutKA b;
    if (joined_get(x, "vj_hy41_q8s_qnorm_qb_kb", a)) {
        const uint64_t nh = a.nh;
        if (!nh || nh > kMaxHeads || a.qn.sparse > 1u || x.gx != nh * 4u || x.block != 512u || a.pad) return false;
        if (a.qn.cache) {
            const uint64_t row = a.qn.sparse ? sparse_at(a.qn.pos, kKvRow - 1u) : uint64_t(a.qn.pos % kWindowRing) * kKvRow + kKvRow - 1u;
            if ((row + 1u) * 2u > cache_bytes || !need(a.qn.cache, cache_bytes, "cache")) return false;
        }
        return need(a.qn.qa, kQRank * 4ull, "qa") && need(a.qn.kv, kKvRow * 4ull, "kv") && need(a.qn.qa_norm, kQRank * 4ull, "qa_norm") &&
               need(a.qn.kv_norm, kKvRank * 4ull, "kv_norm") && need(a.qn.rope, kRot * 4ull, "rope") && need(a.qn.qr, kQRank * 4ull, "qr") &&
               need(a.w_qb, nh * kHeadDim * q8_stride(kQRank), "q_b") && need(a.w_kb, nh * kKvRank * q8_stride(kNope), "k_b") &&
               need(a.q, nh * kHeadDim * 4u, "q") && need(a.qh, nh * kKvRow * 4u, "qh") && need(a.done, kQ8sQbKbDoneBytes, "done");
    }
    for (uint32_t s : {2u, 3u, 4u, 6u}) if (joined_get(x, tail_kernel(s), b)) {
        const uint64_t nh = b.nh;
        return nh && nh <= kMaxHeads && x.gx == nh * s && x.block == 256u && !b.pad && need(b.lat, nh * kKvRank * 4u, "lat") &&
               need(b.v_b, nh * kHeadDim * q8_stride(kKvRank), "v_b") && need(b.gate, nh * kHeadDim * 4u, "gate") &&
               need(b.w_out, uint64_t(kDim) * q8_stride(uint32_t(nh) * kHeadDim), "out") && need(b.partial, kDim * 4ull, "partial") &&
               need(b.tmp, nh * kDim * 4u, "tmp") && need(b.done, kQ8sValOutDoneBytes, "done");
    }
    return false;
}
// Rewrites a complete list (elements .x Launch, .barrier, .covers) or leaves it as it was and returns false.
template <class List> inline bool joined_patch(List& target, uint32_t layers, const JoinedOpts& o) {
    if (!layers || layers > kLayers) return false;
    List out;
    out.reserve(target.size());
    std::vector<uint8_t> head(layers, 0), tail(layers, 0);
    for (size_t i = 0; i < target.size(); ++i) {
        out.push_back(target[i]);
        const Launch& x = target[i].x;
        if (!x.kernel) return false;
        const uint32_t l = x.layer;
        const bool norm = !std::strcmp(x.kernel, "vj_hy41_query_norm"), val = !std::strcmp(x.kernel, "vj_hy41_q8s_val");
        if (!norm && !val) continue;
        if (l >= layers) return false;
        const bool sp = is_sparse(l);
        auto& p = out.back();
        if (norm) {
            if (head[l]++) return false;
            if (!(sp ? o.head_spr : o.head_win)) continue;
            Launch y;
            if (i + 2 >= target.size() || !joined_head(x, target[i + 1].x, target[i + 2].x, o.head_done, y)) return false;
            p.x = y; p.covers += target[i + 1].covers + target[i + 2].covers; p.barrier = true; i += 2;
        } else {
            if (tail[l]++) return false;
            const uint32_t s = sp ? o.tail_spr : o.tail_win;
            if (!s) continue;
            Launch y;
            if (i + 1 >= target.size() || !joined_tail(x, target[i + 1].x, o.tail_tmp, o.tail_done, s, y)) return false;
            p.x = y; p.covers += target[i + 1].covers; p.barrier = true; i += 1;
        }
    }
    for (uint32_t l = 0; l < layers; ++l) if (!head[l] || !tail[l]) return false;
    target = std::move(out);
    return true;
}
}  // namespace vegajet::hy41

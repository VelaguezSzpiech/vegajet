// SPDX-License-Identifier: AGPL-3.0-only
#include "core/vram_headroom.hpp"

#include <algorithm>

namespace vegajet::headroom {
namespace {

uint32_t ceil_share(uint32_t n, uint32_t tp, bool replicated) {
    if (n == 0) return 0;
    if (replicated || tp <= 1) return n;
    return (n + tp - 1) / tp;  // the widest rank of an even head split
}

}  // namespace

Reserve context_reserve(const blueprint::Description& d, uint32_t ctx, uint32_t tp) {
    const blueprint::Dims& D = d.dims;
    tp = std::max(tp, 1u);
    const bool gated_hc = D.hc_streams > 1 && D.hc_rank > 0;  // replicated mixer, dense attention
    Reserve r;
    r.ctx = std::max(ctx, 1u);
    if (gated_hc && D.idx_top_k) r.ctx = std::min(r.ctx, D.idx_top_k);
    const uint64_t c = r.ctx;
    for (uint32_t L = 0; L < D.n_layers && L < d.mixer.size(); ++L) {
        switch (d.mixer[L]) {
            case blueprint::Mixer::Gqa:
            case blueprint::Mixer::Swa: {
                const bool swa = d.mixer[L] == blueprint::Mixer::Swa && D.swa_kv_heads;
                const uint32_t kvh = ceil_share(swa ? D.swa_kv_heads : D.n_kv_heads, tp, gated_hc);
                const uint32_t hd = swa && D.swa_head_dim ? D.swa_head_dim : D.head_dim;
                r.kv_bytes += 2 * c * std::max(kvh, 1u) * hd * 2;  // K + V, FP16 [ctx][kv_heads][dim]
                break;
            }
            case blueprint::Mixer::Mla:
                r.kv_bytes += c * (uint64_t(D.kv_lora) + D.qk_rope) * 2;  // latent + rotary key, FP16
                break;
            case blueprint::Mixer::Kda:  // GDN-shaped state (Dims::gdn_*): [q | k | v] conv ring + [nv, dv, dk]
            case blueprint::Mixer::Gdn: {
                const uint32_t nv = ceil_share(D.gdn_v_heads, tp, gated_hc), nk = ceil_share(D.gdn_k_groups, tp, gated_hc);
                const uint64_t st = uint64_t(nv) * D.gdn_v_dim * D.gdn_k_dim * 4;
                const uint64_t ch = 2ull * nk * D.gdn_k_dim + uint64_t(nv) * D.gdn_v_dim;
                r.fixed_state += st * 17 + ch * std::max(D.conv_kernel, 2u) * 4;  // state + 16-slot rollback + ring
                break;
            }
        }
        if (!gated_hc && L < d.sparse_indexer.size() && d.sparse_indexer[L] && D.idx_dim) {
            const uint64_t ratio = std::max(D.idx_kpool, 1u);
            const uint64_t blocks = (c + ratio - 1) / ratio;
            r.kv_bytes += c * D.idx_dim * 4 * (D.idx_kpool ? 2 : 1) + blocks * D.idx_dim * 4 + blocks * 4 +
                          (blocks + 31) / 32 * 4;
        }
    }
    if (!d.table_layers.empty()) {  // PLE / Engram conv history: (K - 1) * n-gram positions of the hc-wide stream
        const uint64_t wide = uint64_t(std::max(D.hc_streams, 1u)) * D.d_model;
        r.fixed_state += uint64_t(d.table_layers.size()) * 3 * std::max(D.engram_ngram, 1u) * wide * 4;
    }
    return r;
}

uint32_t max_context(const blueprint::Description& d, uint32_t tp, uint64_t per_gpu, uint64_t weights) {
    const auto fits = [&](uint32_t ctx) { return weights + context_reserve(d, ctx, tp).total() <= per_gpu; };
    if (!fits(1)) return 0;
    uint32_t lo = 1, hi = 1u << 20;  // 1M tokens is the largest context the engine is asked for
    if (fits(hi)) return hi;
    while (hi - lo > 1) {
        const uint32_t mid = lo + (hi - lo) / 2;
        (fits(mid) ? lo : hi) = mid;
    }
    return lo;
}

}  // namespace vegajet::headroom

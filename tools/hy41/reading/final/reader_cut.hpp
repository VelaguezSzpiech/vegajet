// SPDX-License-Identifier: AGPL-3.0-only
// This is included from the release prompt reader, after its validated planner.
#pragma once
#include <string_view>

namespace vegajet::hy41::reader_cut {
using Launch = prefill::Launch;
using List = std::vector<Launch>;
using View = std::string_view;

constexpr bool eligible(uint32_t n, uint32_t context, uint32_t way, uint32_t rows,
                        uint32_t restart, bool reset) {
    return n > kTopPositions && n < context && !restart && way == 31u && rows == 128u &&
           (context == 262144u || context == 524288u || context == 1048576u) && reset;
}

// Inspect a full release list, after its original structure, weight-order,
// bounds and expert-stride checks. Keep every byte through layer 41's final
// ordered selection. The ordinary non-final path uses a different KV GEMM.
inline size_t end(const List& list, const prefill::ModelBuffers& b, uint32_t rank,
                  uint32_t pos, uint32_t real, bool bf16) {
    constexpr uint32_t last = kLayers - 1u;
    static_assert(kCards == 3 && kLayers == 42 && kTopPositions == 2048);
    const uint32_t width = real <= 64u ? 64u : 128u;
    if (list.empty() || rank >= kCards || !real || real > 128u || pos % 128u ||
        pos < kTopPositions || pos >= b.context || real >= b.context - pos ||
        b.far_format != (b.context <= 262144u ? far::kFar8 : far::kFar5) ||
        !b.sel || !b.packed[last] || !b.keys[last] || !b.screen[last]) return 0;
    size_t i = list.size();
    while (i && list[i - 1].layer >= last) --i;
    if (!i || list[i - 1].layer != last - 1u) return 0;
    const auto take = [&](View what, size_t count = 1u, uint32_t layer = kLayers - 1u) {
        while (count--) {
            if (i >= list.size() || list[i].layer != layer || !list[i].what ||
                list[i].what != what || list[i].kernel.empty() || !list[i].bytes ||
                list[i].bytes > sizeof(list[i].ka)) return false;
            ++i;
        }
        return true;
    };
    const auto relay = [&](View what) {
        return take(what, 2) && list[i-2].kernel == "vj_hy41_pre_relay_tx" &&
               list[i-1].kernel == "vj_hy41_pre_relay_rx";
    };
    if (!take("site attn", 4) || !take("qa+gate+kv_a") || !take("index k") ||
        !take("query norm") || !take("index store") || !take("far keys") ||
        !take("far pack")) return 0;
    const auto& keys = list[i-2];
    const auto& pack = list[i-1];
    if (keys.kernel != "vj_hy41_pre_far_keys" || keys.bytes != sizeof(far::PreKeysKA) ||
        pack.kernel != "vj_hy41_far_pack" || pack.bytes != sizeof(far::PackKA)) return 0;
    far::PreKeysKA k;
    far::PackKA p;
    std::memcpy(&k, keys.ka, sizeof k);
    std::memcpy(&p, pack.ka, sizeof p);
    if (k.keys != b.keys[last] || k.screen != b.screen[last] || k.pos != pos ||
        k.card != rank || p.packed != b.packed[last] || p.rows != real ||
        p.format != b.far_format || p.pos != pos || p.row) return 0;
    if (!take("q_b") || !take("k_b") || !take("turn") || !take("index q")) return 0;
    for (uint32_t t = 0; t < width / far::kPreRows; ++t)
        if (!take("far query") || !take("far score") || !take("far pick") || !take("far exact"))
            return 0;
    if (!relay("exchange lists") || !take("far merge")) return 0;
    const size_t cut = i;
    const auto& merge = list[i-1];
    if (merge.kernel != "vj_hy41_pre_far_merge" || merge.bytes != sizeof(far::PreMergeKA) ||
        merge.gx != 1 || merge.gy != width || merge.block != 256 || !merge.barrier) return 0;
    far::PreMergeKA m;
    std::memcpy(&m, merge.ka, sizeof m);
    if (m.pos != pos || m.sel != b.sel || m.in != b.reduced || m.pad) return 0;
    // Anything new after that point requires a fresh proof. Do not elide an
    // unknown state producer or one side of an exchange.
    if (!take("far attend") || !take("values") || !take("attn gate") || !take("out") ||
        !relay("exchange attn") || !take("site ffn", 4)) return 0;
    if (bf16 ? !(take("router") && take("rd+sh_gu")) : !take("router+rd+sh_gu")) return 0;
    if (!take("top 16") || !take("shared act") || !take("plan") || !take("gather") ||
        !take("expert up", 4) || !take("expert act") || !take("expert down", 4) ||
        !take("shared down") || !take("combine") || !take("routed up") ||
        !relay("exchange ffn") || !take("site head", 4, kLayers) || !take("head", 1, kLayers) ||
        !take("argmax", 1, kLayers) || i != list.size()) return 0;
    const auto& head = list[i-2];
    const auto& arg = list[i-1];
    if (head.kernel != "vj_hy41_pre_head_last" || head.bytes != sizeof(prefill::PreHeadLastKA) ||
        arg.kernel != "vj_hy41_pre_argmax" || arg.bytes != sizeof(prefill::PreArgmaxKA)) return 0;
    prefill::PreHeadLastKA h;
    prefill::PreArgmaxKA a;
    std::memcpy(&h, head.ka, sizeof h);
    std::memcpy(&a, arg.ka, sizeof a);
    auto vocab = vocab_range(rank);
    if (h.cur != b.cur || h.tok != real - 1u || h.logits != b.logits || a.logits != h.logits ||
        a.best != b.best || a.n != vocab.count || a.first != vocab.begin) return 0;
    return cut;
}

template<class Plan>
bool trim(Plan& x, const std::vector<prefill::ModelBuffers>& b, const std::vector<CardWeights>& w,
          uint32_t pos, uint32_t real, bool parts, uint32_t& retained, uint32_t& omitted) {
    if (!x.error.empty() || x.of.size() != kCards || b.size() != kCards || w.size() != kCards ||
        x.segs.empty() || std::string_view(rp::cut_kernel()) != "vj_hy41_pre_relay_rx")
        return false;
    size_t cut = 0, old = 0;
    for (uint32_t c = 0; c < kCards; ++c) {
        const auto n = end(x.of[c], b[c], c, pos, real, w[c].router_bf16);
        if (!n || (c && (cut != n || old != x.of[c].size())) ||
            x.segs.back().end[c] != x.of[c].size() ||
            rp::next_prefill_tag(x.tag, x.of[c]) != x.next) return false;
        cut = n;
        old = x.of[c].size();
    }
    // Keep every fence and pacing decision. The released TP3 plans end with
    // a segment spanning the merge. Refuse future layouts that would need
    // resegmentation, or that count extra work (e.g. profiling stamps).
    const uint32_t limit = parts ? (real > 64u ? 100u : 200u) : rp::kSegTargetLaunches;
    for (uint32_t c = 0; c < kCards; ++c) {
        size_t prev = 0;
        for (const auto& seg : x.segs) {
            if (seg.begin[c] != prev || prev >= cut || seg.end[c] <= prev || seg.end[c] > old ||
                seg.per_card[c] != seg.end[c] - prev || seg.per_card[c] > limit ||
                (seg.end[c] != old && x.of[c][seg.end[c] - 1].kernel != rp::cut_kernel()))
                return false;
            prev = seg.end[c];
        }
    }
    // Preserve the full plan's successor tag. Both skipped exchanges retire
    // together. The next request clears every inbox before reusing a tag.
    for (uint32_t c = 0; c < kCards; ++c) {
        x.of[c].resize(cut);
        x.segs.back().end[c] = cut;
        x.segs.back().per_card[c] -= uint32_t(old - cut);
    }
    retained = uint32_t(cut);
    omitted = uint32_t(old - cut);
    return true;
}
}  // namespace vegajet::hy41::reader_cut

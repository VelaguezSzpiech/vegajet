// SPDX-License-Identifier: AGPL-3.0-only
// Verify step of k rows from the live one-row lists: launch i of every row, then launch i+1 of every row. Row r is the plain step of position
// a+r with step buffers, inbox and counters of its own; weights and attention caches are shared. Every row runs the plain kernels, so it has the
// bits of plain decoding as soon as the rows before it hold the right tokens. The cache row of a position is written one launch before the first
// launch that reads it (vj_hy41_lin_qk before vj_hy41_lin_beside), so all rows are in the cache before any row reads.
#pragma once
#include "core/hy41_beside.hpp"
#include "core/hy41_step.hpp"
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <iterator>
#include <string>
#include <vector>
namespace vegajet::hy41 {
constexpr uint32_t kSpecRows = 4;
// Bytes from one row to the next in the buffers that a product over several rows reads: input of out ("o") and of ffn out ("lz"). 0: a buffer of its own.
inline uint64_t row_pitch(const char* n) { return !std::strcmp(n, "o") ? kMaxValueCols * 4ull : !std::strcmp(n, "lz") ? (kLatent + kInterShare) * 4ull : 0ull; }
static_assert(kMaxValueCols * 4u == 22528u && (kLatent + kInterShare) * 4u == 8192u);
struct RowOrder { uint16_t launch; uint8_t row; bool barrier; };
// True if this launch closes an index pool, that is, reads raw rows which earlier rows of the same step store in the launches before it.
inline bool row_closes_pool(const Launch& x, uint32_t row) {
    if (!row || std::strcmp(x.kernel, "vj_hy41_lin_beside")) return false;
    BesideKA b; if (x.bytes != sizeof b) return true;
    std::memcpy(&b, x.ka, sizeof b);
    return b.store && b.pos % kPool == kPool - 1u;
}
// lists[r], barrier: the finished list of row r for position a+r, barriers of row 0. False: the lists differ in their launches, or are not of the +lin arm.
inline bool order_rows(const std::vector<const std::vector<Launch>*>& lists, const std::vector<uint8_t>& barrier, std::vector<RowOrder>& out, std::string& err) {
    out.clear();
    const uint32_t k = uint32_t(lists.size());
    if (!k || k > kSpecRows || lists[0]->size() != barrier.size() || lists[0]->size() > 65535u) return err = "rows: number of rows or launches", false;
    const auto& a = *lists[0];
    for (uint32_t r = 1; r < k; ++r) {
        if (lists[r]->size() != a.size()) return err = "rows: lists of different length", false;
        for (size_t i = 0; i < a.size(); ++i)
            if (std::strcmp((*lists[r])[i].kernel, a[i].kernel) || (*lists[r])[i].layer != a[i].layer) return err = "rows: other launch at " + std::to_string(i) + " " + a[i].kernel, false;
    }
    bool cached = false;                                         // the cache row of this layer has been written behind a barrier of its own
    uint32_t cores = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        const std::string n = a[i].kernel;
        for (const char* bad : {"vj_hy41_attend", "vj_hy41_beside", "vj_hy41_sparse", "vj_hy41_window", "vj_hy41_index_store", "vj_hy41_index_pick"})
            if (n == bad) return err = "rows: only for the +lin arm below 2048, not " + n, false;
        if (n == "vj_hy41_lin_qk") cached = true;
        if (n == "vj_hy41_lin_beside") { if (!cached || !barrier[i]) return err = "rows: attention core without its cache rows", false; cached = false; ++cores; }
        for (uint32_t r = 0; r < k; ++r) out.push_back({uint16_t(i), uint8_t(r), r ? row_closes_pool((*lists[r])[i], r) : barrier[i] != 0});
    }
    if (!cores) return err = "rows: no attention core", false;
    return true;
}
// Any address that the lists of two rows share must be weights or caches: shared(va).
template <class ReadOnly> inline bool rows_apart(const std::vector<Launch>& p, const std::vector<Launch>& q, ReadOnly shared, std::string& err) {
    const auto take = [](const std::vector<Launch>& l) {
        std::vector<uint64_t> v;
        for (const Launch& x : l) for (uint32_t o = 0; o + 8u <= x.bytes; o += 8u) { uint64_t w; std::memcpy(&w, x.ka + o, 8); if (w >= (1ull << 32) && w < (1ull << 48)) v.push_back(w); }
        std::sort(v.begin(), v.end()); v.erase(std::unique(v.begin(), v.end()), v.end());
        return v;
    };
    const auto a = take(p), b = take(q);
    std::vector<uint64_t> both; std::set_intersection(a.begin(), a.end(), b.begin(), b.end(), std::back_inserter(both));
    for (uint64_t w : both) if (!shared(w)) { char t[80]; std::snprintf(t, sizeof t, "rows: two rows use the address 0x%llx", (unsigned long long)w); return err = t, false; }
    return true;
}
// The screen of the output head writes one threshold per tile, the pick reads them: every row needs its own (found by lane draft2, run rows3).
// Moves the argument `from` of the two launches to `to`. False unless both launches of the list held it exactly once.
template <class List> inline bool own_thresholds(List& list, uint64_t from, uint64_t to) {
    uint32_t screen = 0, pick = 0;
    for (auto& p : list) {
        Launch& x = p.x;
        const bool a = !std::strcmp(x.kernel, "vj_hy41_head_screen8"), b = !std::strcmp(x.kernel, "vj_hy41_head_pick");
        for (uint32_t o = 0; o + 8u <= x.bytes; o += 8u) {
            uint64_t v; std::memcpy(&v, x.ka + o, 8);
            if (v != from) continue;
            if (!a && !b) return false;                          // another launch uses them: not known here
            std::memcpy(x.ka + o, &to, 8); ++(a ? screen : pick);
        }
    }
    return from && to && screen == 1u && pick == 1u;
}
// Accepted drafts: d[0..k-2] against best[r], the token that row r of the verify step gives.
inline uint32_t accepted_rows(const uint32_t* d, const uint32_t* best, uint32_t k) { uint32_t n = 0; while (n + 1u < k && d[n] == best[n]) ++n; return n; }
// Rows of the next step from the confidences: as many drafts as keep the product at or above t.
inline uint32_t rows_for(const float* conf, uint32_t drafts, float t) { uint32_t n = 0; float p = 1; while (n < drafts && (p *= conf[n]) >= t) ++n; return n + 1u; }
}  // namespace vegajet::hy41

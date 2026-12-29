// SPDX-License-Identifier: AGPL-3.0-only
// A merged list (rows_merge) that is kept and patched instead of merged again for every pass: from one pass to the next only tags, halves of the boxes, epochs and
// positions change, about 700 words of 517 launches. Host code only.
//   learn   finds out once, from merged lists at several positions and tags, where every changing word comes from: a word of the rows' own patched lists, or two halves of 16 bits.
//           What the attention cores make of the position is worked out as rows_merge does it. A word without a source, or another form at the first sample: no plan, the list is merged as before.
//   patch   writes these words. False: at this position rows_merge would take another kernel or grid (rows on both sides of 256, 512 or 1024): merge it.
// Proof: the engine compares patched and merged lists for every position and all tags with VJ_HY41_PATCH_CHECK=1 (CPU replay), and every pass with VJ_HY41_EARLY_CHECK=1.
#pragma once
#include "core/hy41_rows_step.hpp"
#include <functional>
namespace vegajet::hy41 {
class RowsPlan {
    enum Kind : uint8_t { kWord, kHalf, kWhole, kCore, kPlus, kDirect };
    struct Move { uint16_t to, from; uint8_t word, of, row; Kind kind; uint32_t add = 0; };    // kHalf: word counts 16-bit units; kWhole: arguments and groups of a launch as they are; kCore: position fields of an attention core; kPlus: a word plus a constant (boxes moved by site_one_plan)
    std::vector<Move> moves_;
    uint32_t k_ = 0;
    bool rmc_ = false;
    static uint32_t word(const Launch& x, uint32_t w) { uint32_t v; std::memcpy(&v, x.ka + 4u * w, 4); return v; }
    static uint32_t half(const Launch& x, uint32_t w) { uint16_t v; std::memcpy(&v, x.ka + 2u * w, 2); return v; }
    static bool is_core(const char* s) { return is_rmp(s) || !std::strcmp(s, "vj_hy41_rm_core") || !std::strncmp(s, "vj_hy41_rmk_core_k", 18) || !std::strncmp(s, "vj_hy41_rmc_sp_k", 16) || !std::strncmp(s, "vj_hy41_rmc_win_k", 17); }
    static bool core(Launch& x, const Launch& from, uint32_t k, bool rmc) {
        RmCoreKA c; BesideKA b;
        if (!rows_get(x, c) || !rows_get(from, b)) return false;
        if (is_rmp(x.kernel)) {
            c.a = b; c.a.pad = k;
            if (!rmc || !rmp_fits(c,k) || x.gx != rmp_groups(c,k)) return false;
            std::memcpy(x.ka,&c,sizeof c); return true;
        }
        const uint64_t gw = c.a.gate_w, gy = c.a.gate_y; const uint32_t gt = c.a.gate_tiles;      // @kgate has moved the first gate groups into another launch
        c.a = b, c.a.pad = k, c.a.gate_w = gw, c.a.gate_y = gy, c.a.gate_tiles = gt;
        const bool compact = !std::strncmp(x.kernel, "vj_hy41_rmc_", 12);
        if (compact != (rmc && rmc_fits(c, k) && !(c.a.sparse && k < 3u))) return false;
        if (compact) x.gx = rmc_groups(c, k);
        else {
            if (!std::strncmp(x.kernel, "vj_hy41_rmk_", 12)) c.unused = rmk_gate_from(c);
            x.gy = rm_core_groups(c, k);
        }
        std::memcpy(x.ka, &c, sizeof c);
        return true;
    }
public:
    bool ok = false;
    std::vector<RowLaunch> list;
    std::string why;
    using Rows = std::vector<const std::vector<Launch>*>;
    static bool same(const RowLaunch& a, const RowLaunch& b) {
        return !std::strcmp(a.x.kernel, b.x.kernel) && !std::strcmp(a.x.what, b.x.what) && a.x.gx == b.x.gx && a.x.gy == b.x.gy && a.x.block == b.x.block && a.x.bytes == b.x.bytes && a.x.layer == b.x.layer &&
               a.barrier == b.barrier && a.rows == b.rows && a.row == b.row && a.site == b.site && !std::memcmp(a.x.ka, b.x.ka, a.x.bytes);
    }
    // sample(i, rows, out): the rows' lists patched for sample i and what rows_merge makes of them; false behind the last one. patch: that of the rows' lists.
    bool learn(uint32_t k, bool rmc, const std::vector<PatchEnt>& patch, const std::function<bool(uint32_t, Rows&, std::vector<RowLaunch>&)>& sample) {
        ok = false, k_ = k, rmc_ = rmc, moves_.clear(), list.clear(), why.clear();
        std::vector<std::vector<std::vector<Launch>>> src; std::vector<std::vector<RowLaunch>> out;
        for (uint32_t i = 0;; ++i) {
            Rows r; std::vector<RowLaunch> o;
            if (!sample(i, r, o)) break;
            bool form = r.size() == k && (out.empty() || o.size() == out[0].size());
            for (size_t j = 0; form && !out.empty() && j < o.size(); ++j) form = !std::strcmp(o[j].x.kernel, out[0][j].x.kernel) && o[j].x.bytes == out[0][j].x.bytes;
            if (!form) continue;
            src.emplace_back(); for (const auto* l : r) src.back().push_back(*l);
            out.push_back(std::move(o));
        }
        const size_t S = out.size();
        if (S < 6u) { why = "too few samples of one form"; return false; }
        const size_t n = src[0][0].size();
        std::vector<uint8_t> moving(n, 0);                                  // launches with position fields or groups that depend on the position
        for (const PatchEnt& e : patch) if (e.kind == kPatchScanScore || e.kind == kPatchScanPick || e.kind == kPatchSlice || e.kind == kPatchWinEpoch || e.kind == kPatchSparse || e.kind == kPatchBeside || e.kind == kPatchFarScan || e.kind == kPatchFarMerge || e.kind == kPatchFarCore) moving[e.idx] = 1;
        for (size_t j = 0; j < out[0].size(); ++j) {
            const RowLaunch& a = out[0][j];
            const auto fail = [&](const std::string& s) { why = std::string(a.x.kernel) + ": " + s; return false; };
            if (a.site >= n || a.row >= k) return fail("place in the plain list");
            if (is_core(a.x.kernel)) { moves_.push_back({uint16_t(j), uint16_t(a.site), 0, 0, 0, kCore}); continue; }
            if (!std::strcmp(a.x.kernel, "vj_hy41_far_direct")) {
                moves_.push_back({uint16_t(j), uint16_t(a.site), a.rows, 0, a.row, kDirect}); continue;
            }
            if (moving[a.site]) {
                for (size_t s = 0; s < S; ++s) { const Launch &x = out[s][j].x, &y = src[s][a.row][a.site]; if (std::strcmp(x.kernel, y.kernel) || x.bytes != y.bytes || x.gx != y.gx || x.gy != y.gy || std::memcmp(x.ka, y.ka, x.bytes)) return fail("position fields without a rule"); }
                moves_.push_back({uint16_t(j), uint16_t(a.site), 0, 0, a.row, kWhole}); continue;
            }
            for (size_t s = 1; s < S; ++s) if (out[s][j].x.gx != a.x.gx || out[s][j].x.gy != a.x.gy || out[s][j].x.block != a.x.block) return fail("groups change");
            // nearest launches first, the row itself first
            const auto find = [&](uint32_t w, Kind kind) {
                const uint32_t unit = kind == kWord ? 4u : 2u;
                for (uint32_t d = 0; d < 17u; ++d) {
                    const int64_t at = int64_t(a.site) + (d & 1u ? int64_t(d + 1u) / 2 : -int64_t(d / 2u));
                    if (at < 0 || at >= int64_t(n)) continue;
                    for (uint32_t q = 0; q < k; ++q) { const uint32_t m = (a.row + q) % k; const uint32_t words = src[0][m][size_t(at)].bytes / unit;
                        for (uint32_t v = 0; v < words; ++v) {
                            bool hit = true;
                            for (size_t s = 0; hit && s < S; ++s) hit = kind == kWord ? word(out[s][j].x, w) == word(src[s][m][size_t(at)], v) : half(out[s][j].x, w) == half(src[s][m][size_t(at)], v);
                            if (hit) { moves_.push_back({uint16_t(j), uint16_t(at), uint8_t(w), uint8_t(v), uint8_t(m), kind}); return true; }
                        } }
                }
                return false;
            };
            for (uint32_t w = 0; w < a.x.bytes / 4u; ++w) {
                bool still = true; for (size_t s = 1; still && s < S; ++s) still = word(out[s][j].x, w) == word(a.x, w);
                if (still || find(w, kWord)) continue;
                for (uint32_t h = 2u * w; h < 2u * w + 2u; ++h) {
                    if (h == 2u * w && !std::strcmp(a.x.kernel, "vj_hy41_site4_send64_mix")) {     // the low word of a box: that of the same launch plus the shift; a carry into the high word would leave that one without a source
                        const uint32_t add = word(a.x, w) - word(src[0][a.row][a.site], w);
                        bool hit = true; for (size_t s = 0; hit && s < S; ++s) hit = word(out[s][j].x, w) == word(src[s][a.row][a.site], w) + add;
                        if (hit) { moves_.push_back({uint16_t(j), uint16_t(a.site), uint8_t(w), uint8_t(w), a.row, kPlus, add}); break; }
                    }
                    still = true; for (size_t s = 1; still && s < S; ++s) still = half(out[s][j].x, h) == half(a.x, h);
                    if (!still && !find(h, kHalf)) return fail("word " + std::to_string(w) + " without a source");
                }
            }
        }
        list = out[0];
        for (size_t s = 0; s < S; ++s) {                                    // the plan on its own samples
            Rows r; for (const auto& l : src[s]) r.push_back(&l);
            ok = true;
            if (!patch_list(r)) { ok = false, why = "a sample has another form"; return false; }
            for (size_t j = 0; j < list.size(); ++j) if (!same(list[j], out[s][j])) { ok = false, why = std::string("wrong on its own samples: ") + list[j].x.kernel; return false; }
        }
        return true;
    }
    // rows: the rows' lists, patched for the pass. After false the list holds words of two passes: only a later patch that returns true makes it good again.
    bool patch_list(const Rows& rows) {
        if (!ok || rows.size() < k_) return false;
        for (const Move& m : moves_) {
            Launch& x = list[m.to].x; const Launch& y = (*rows[m.row])[m.from];
            if (m.kind == kWord) std::memcpy(x.ka + 4u * m.word, y.ka + 4u * m.of, 4);
            else if (m.kind == kHalf) std::memcpy(x.ka + 2u * m.word, y.ka + 2u * m.of, 2);
            else if (m.kind == kPlus) { const uint32_t v = word(y, m.of) + m.add; std::memcpy(x.ka + 4u * m.word, &v, 4); }
            else if (m.kind == kDirect) {
                if (!far::direct_launch(rows, m.from, m.row, m.word, x)) return false;
            } else if (m.kind == kWhole) {
                if (!std::strcmp(y.kernel, "vj_hy41_stripe_scan") && far::direct_shape(rows, m.from)) return false;
                std::memcpy(x.ka, y.ka, x.bytes), x.gx = y.gx, x.gy = y.gy;
            }
            else if (!core(x, y, k_, rmc_)) return false;
        }
        return true;
    }
    size_t moves() const { return moves_.size(); }
};
}  // namespace vegajet::hy41

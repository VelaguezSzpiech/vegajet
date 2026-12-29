// SPDX-License-Identifier: AGPL-3.0-only
// Per-step patch of a cached launch list (pure host code): position fields of the 1-row kernels, attention epochs,
// slice plan fields, exchange/site tags and the tag-parity half of the cell boxes. A patched list is byte-equal to a
// fresh StepBuilder/fused_arm list; see tests/test_hy41_launch_cache.cpp.
#pragma once
#include "core/hy41_attn_layout.hpp"
#include "core/hy41_site_join.hpp"
#include "core/hy41_site_next_step.hpp"
#include "core/hy41_beside.hpp"
#include "core/hy41_lin.hpp"
#include "core/hy41_far_step.hpp"
#include "core/hy41_slice.hpp"
#include "core/hy41_step.hpp"
#include "core/hy41_split_last_abi.hpp"
#include "core/hy41_engram2_abi.hpp"
#include <cstddef>
#include <cstring>

namespace vegajet::hy41 {
enum PatchKind : uint8_t { kPatchPos, kPatchExchange, kPatchSiteTag, kPatchScanScore, kPatchScanPick, kPatchSlice,
                           kPatchWinEpoch, kPatchSparse, kPatchBeside, kPatchSplitTag, kPatchEn2Tag,
                           kPatchFarStage, kPatchFarScan, kPatchFarMerge, kPatchFarCore };      // off: row (stage)
struct PatchEnt { uint16_t idx, off; uint8_t kind; };
inline void build_launch_patch(const std::vector<Launch>& list, std::vector<PatchEnt>& patch) {
    patch.clear();
    const bool far_list = far::is_far_list(list); uint32_t far_row = 0;
    if (far_list) for (const Launch& x : list) if (!std::strcmp(x.kernel, "vj_hy41_far_pack")) { far::PackKA p; std::memcpy(&p, x.ka, sizeof p); far_row = p.row; break; }
    for (uint16_t i = 0; i < list.size(); ++i) {
        const Launch& x = list[i];
        if (far_list) {
            LinQkKA q; BesideKA c;
            if (!std::strcmp(x.kernel, "vj_hy41_far_pack")) { patch.push_back({i, uint16_t(offsetof(far::PackKA, pos)), kPatchPos}); continue; }
            if (!std::strcmp(x.kernel, "vj_hy41_far_store")) { patch.push_back({i, uint16_t(offsetof(far::StoreKA, pos)), kPatchPos}); continue; }
            if (!std::strcmp(x.kernel, "vj_hy41_stripe_query") || !std::strcmp(x.kernel, "vj_hy41_stripe_scan")) { patch.push_back({i, 0, kPatchFarScan}); continue; }
            if (!std::strcmp(x.kernel, "vj_hy41_far_merge")) { patch.push_back({i, 0, kPatchFarMerge}); continue; }
            if ((!std::strcmp(x.kernel, "vj_hy41_lin_qk") || !std::strcmp(x.kernel, "vj_hy41_lin_qk_t")) && (std::memcpy(&q, x.ka, sizeof q), q.sparse)) { patch.push_back({i, uint16_t(far_row), kPatchFarStage}); continue; }
            if (is_lin_core(x.kernel) && (std::memcpy(&c, x.ka, sizeof c), c.sparse)) { patch.push_back({i, 0, kPatchFarCore}); continue; }
        }
        if (!std::strcmp(x.kernel, "vj_hy41_query_norm")) patch.push_back({i, uint16_t(offsetof(QueryNormKA, pos)), kPatchPos});
        else if (!std::strcmp(x.kernel, "vj_hy41_index_store")) patch.push_back({i, uint16_t(offsetof(IndexStoreKA, pos)), kPatchPos});
        else if (!std::strcmp(x.kernel, "vj_hy41_attend")) patch.push_back({i, uint16_t(offsetof(AttendKA, pos)), kPatchPos});
        else if (!std::strcmp(x.kernel, "vj_hy41_index_score")) patch.push_back({i, 0, kPatchScanScore});
        else if (!std::strcmp(x.kernel, "vj_hy41_index_pick")) patch.push_back({i, 0, kPatchScanPick});
        else if (!std::strcmp(x.kernel, "vj_hy41_slice") || !std::strcmp(x.kernel, "vj_hy41_slice_fold")) patch.push_back({i, 0, kPatchSlice});
        else if (!std::strcmp(x.kernel, "vj_hy41_lin_qk") || !std::strcmp(x.kernel, "vj_hy41_lin_qk_t")) patch.push_back({i, uint16_t(offsetof(LinQkKA, pos)), kPatchPos});
        else if (!std::strcmp(x.kernel, "vj_hy41_beside") || is_lin_core(x.kernel)) patch.push_back({i, 0, kPatchBeside});
        else if (!std::strcmp(x.kernel, "vj_hy41_window")) patch.push_back({i, 0, kPatchWinEpoch});
        else if (!std::strcmp(x.kernel, "vj_hy41_sparse")) patch.push_back({i, 0, kPatchSparse});
        if (!std::strncmp(x.kernel, "vj_hy41_split_first", 19)) patch.push_back({i, uint16_t(offsetof(SplitFirstKA, tag)), kPatchSplitTag});
        if (!std::strncmp(x.kernel, "vj_hy41_split_pick", 18)) patch.push_back({i, uint16_t(offsetof(SplitPickKA, tag)), kPatchSplitTag});
        if (!std::strncmp(x.kernel, "vj_hy41_split_last", 18)) patch.push_back({i, uint16_t(offsetof(SplitLastKA, tag)), kPatchSplitTag});
        if (!std::strncmp(x.kernel, "vj_hy41_split_in", 16)) patch.push_back({i, uint16_t(offsetof(SplitInKA, tag)), kPatchSplitTag});
        if (!std::strncmp(x.kernel, "vj_hy41_split_norm", 18)) {
            patch.push_back({i, uint16_t(offsetof(SplitNormKA, q) + offsetof(QueryNormKA, pos)), kPatchPos});
            patch.push_back({i, uint16_t(offsetof(SplitNormKA, tag)), kPatchSplitTag});
        }
        if (!std::strcmp(x.kernel, "vj_hy41_site_en_kv")) patch.push_back({i, uint16_t(offsetof(En2KvKA, tag)), kPatchEn2Tag});
        if (!std::strncmp(x.kernel, "vj_hy41_site_en_mix", 19)) patch.push_back({i, uint16_t(offsetof(En2MixKA, tag)), kPatchEn2Tag});
        if (!std::strcmp(x.kernel, "vj_hy41_hc_site") || !std::strcmp(x.kernel, "vj_hy41_close_t")) {
            HcSiteKA h; std::memcpy(&h, x.ka, sizeof h);
            if (h.ex.tag) patch.push_back({i, 0, kPatchExchange});
        } else if (!std::strcmp(x.kernel, "vj_hy41_site") || is_site4(x.kernel) || !std::strncmp(x.kernel, "vj_hy41_site_engram", 19) || is_site_join(x.kernel) || is_site_next(x.kernel)) {   // the arguments of a joined launch start with SiteKA
            SiteKA q; std::memcpy(&q, x.ka, sizeof q);
            if (q.s.ex.tag) patch.push_back({i, 0, kPatchExchange});
            patch.push_back({i, uint16_t(offsetof(SiteKA, tag)), kPatchSiteTag});
        }
    }
}
inline void apply_launch_patch(std::vector<Launch>& list, const std::vector<PatchEnt>& patch, uint32_t pos,
                               uint32_t& cur_tag, uint32_t& cur_site, uint32_t& cur_epoch, uint32_t& cur_sepoch) {
    for (const PatchEnt& e : patch) {
        Launch& x = list[e.idx];
        if (e.kind == kPatchPos) *reinterpret_cast<uint32_t*>(x.ka + e.off) = pos;
        else if (e.kind == kPatchFarStage) reinterpret_cast<LinQkKA*>(x.ka)->pos = far::stage_pos(pos, e.off);
        else if (e.kind == kPatchFarScan) far::move(*reinterpret_cast<attn::IndexScanKA*>(x.ka), pos, 0, cur_tag, 0, nullptr);      // the tag of the next exchange: no two passes in a row use the same one
        else if (e.kind == kPatchFarMerge) { auto& m = *reinterpret_cast<attn::IndexMergeKA*>(x.ka); m.own = pos / kPool, m.tag = cur_tag; }
        else if (e.kind == kPatchFarCore) x.gx = beside_move(*reinterpret_cast<BesideKA*>(x.ka), far::near_pos(pos));
        else if (e.kind == kPatchSplitTag) *reinterpret_cast<uint32_t*>(x.ka + e.off) = cur_tag;   // of the next exchange, which counts it up; the box depends on the layer only
        else if (e.kind == kPatchEn2Tag) { uint32_t* t = reinterpret_cast<uint32_t*>(x.ka + e.off); t[0] = tag_after(cur_tag, t[1]); }   // En2KvKA, En2MixKA: tag, ahead
        else if (e.kind == kPatchExchange) {
            HcSiteKA& h = *reinterpret_cast<HcSiteKA*>(x.ka);   // SiteKA starts with HcSiteKA s
            const uint32_t old = h.ex.tag;
            const uint32_t nt = cur_tag;
            cur_tag = cur_tag == 65535u ? 2u : cur_tag + 1u;
            const uint64_t half_old = (old & 1u) * uint64_t(kRows) * kCells * sizeof(Cell);
            const uint64_t half_new = (nt & 1u) * uint64_t(kRows) * kCells * sizeof(Cell);
            const int64_t d = int64_t(half_new) - int64_t(half_old);
            h.ex.tag = nt;
            for (uint32_t p = 0; p < kCards; ++p) {
                if (h.ex.tx[p]) h.ex.tx[p] = uint64_t(int64_t(h.ex.tx[p]) + d);
                if (h.ex.rx[p]) h.ex.rx[p] = uint64_t(int64_t(h.ex.rx[p]) + d);
            }
        } else if (e.kind == kPatchSiteTag) {
            SiteKA& q = *reinterpret_cast<SiteKA*>(x.ka);
            cur_site = cur_site == 65535u ? 1u : cur_site + 1u;
            q.tag = cur_site;
        } else if (e.kind == kPatchScanScore) {
            IndexScoreKA& a = *reinterpret_cast<IndexScoreKA*>(x.ka);
            a.n = pos / kPool;
            x.gx = (a.n + 255u) / 256u;
        } else if (e.kind == kPatchScanPick) {
            IndexPickKA& a = *reinterpret_cast<IndexPickKA*>(x.ka);
            a.n = pos / kPool;
            a.own = a.n;
        } else if (e.kind == kPatchSlice) {
            SliceKA& b = *reinterpret_cast<SliceKA*>(x.ka);
            b.a.pos = pos;
            const uint32_t first = !b.a.sparse && pos >= kWindow ? pos + 1u - kWindow : 0u;
            const uint32_t n = b.a.sel ? kTopPositions - kPool + 1u + pos % kPool : pos + 1u - first;
            const uint32_t tiles = (n + 63u) / 64u;
            b.first = first, b.n = n, b.tiles = tiles;
            if (!std::strcmp(x.kernel, "vj_hy41_slice")) x.gx = b.a.nh * tiles;
        } else if (e.kind == kPatchBeside) {
            x.gx = beside_move(*reinterpret_cast<BesideKA*>(x.ka), pos);
        } else if (e.kind == kPatchWinEpoch) {
            attn::WindowKA& a = *reinterpret_cast<attn::WindowKA*>(x.ka);
            a.pos = pos;
            a.epoch = cur_epoch++;
        } else {
            attn::SparseKA& a = *reinterpret_cast<attn::SparseKA*>(x.ka);
            a.pos = pos;
            a.nsel = attn::selected_pools(pos);
            a.epoch = cur_sepoch++;
        }
    }
}
}  // namespace vegajet::hy41

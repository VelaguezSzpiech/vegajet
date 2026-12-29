// SPDX-License-Identifier: AGPL-3.0-only
// Opt-in adapter for the already scheduled, single-token h1 output launch.
#pragma once
#include "core/hy41_head_plan.hpp"
#include "core/hy41_step.hpp"
#include <array>
#include <functional>
#include <vector>

namespace vegajet::hy41 {
struct HeadSide {
    uint64_t w = 0, q = 0, thr = 0;
    uint32_t rows = 0;
};
inline uint64_t head_side_bytes(uint32_t rows) {
    return uint64_t(head_tiles(rows)) * (kHeadTile + 4u);
}
namespace head_detail {
struct Span { uint64_t va, bytes; };
inline bool disjoint(std::initializer_list<Span> spans) {
    for (auto i = spans.begin(); i != spans.end(); ++i) {
        if (!i->va || !i->bytes || i->va > UINT64_MAX - i->bytes) return false;
        for (auto j = spans.begin(); j != i; ++j)
            if (i->va < j->va + j->bytes && j->va < i->va + i->bytes) return false;
    }
    return true;
}
} // namespace head_detail

// Once per immutable matrix, before timing. The inputs must be readable at every
// download. Do not retain the old binding on any failed transfer or invalid weight.
// download(host, va, bytes), upload(va, host, bytes) are synchronous and return bool.
template<class Download, class Upload>
bool head_stage(HeadSide& side, uint32_t rows, uint64_t w, uint64_t wb,
                uint64_t q, uint64_t capacity, Download download, Upload upload) {
    side = {};
    if (!rows || rows > 40320 || rows % 64 || (w & 15) || (q & 255)) return false;
    const uint64_t weights = uint64_t(rows) * 2 * kHeadCols, need = head_side_bytes(rows);
    if (wb < weights || capacity < need || !head_detail::disjoint({{w,weights},{q,need}})) return false;
    constexpr unsigned batch = 8, elems = 64 * kHeadCols;
    std::vector<uint16_t> src(batch * elems);
    std::vector<uint32_t> dst(batch * kHeadTile / 4);
    const unsigned tiles = head_tiles(rows);
    for (unsigned t = 0; t < tiles; t += batch) {
        const unsigned n = std::min(batch, tiles - t);
        if (!download(src.data(), w + t * elems * 2ull, n * elems * 2u)) return false;
        for (unsigned i = 0; i < n; ++i)
            if (!head_pack_tile(reinterpret_cast<uint8_t*>(dst.data()) + i * kHeadTile,
                                src.data() + i * elems, 64)) return false;
        if (!upload(q + uint64_t(t) * kHeadTile, dst.data(), n * kHeadTile)) return false;
    }
    side = {w,q,q + uint64_t(tiles)*kHeadTile,rows};
    return true;
}

// Only call for a raw top-k request. For full scores use the original launch unchanged.
// Replace exactly one head slot with these two ordered launches and keep argmax.
// Both are labelled head so that the stamps charge the full pair to the output matrix.
inline bool head_pair(const HeadSide& side, uint32_t rank, uint32_t k, const Launch& h1,
                      std::array<Launch,2>& pair) {
    pair = {};
    if (rank >= kCards || !k || k > 64 || !h1.kernel || !h1.what ||
        std::strcmp(h1.what,"head") || std::strcmp(h1.kernel,"vj_hy41_q8_row1_nb12") ||
        h1.bytes != sizeof(Q8Args) || h1.block != 192 || h1.gy != 1 || !h1.gx) return false;
    const auto range = vocab_range(rank);
    const unsigned rows = range.count, tiles = head_tiles(rows);
    const uint64_t wb = uint64_t(rows)*kHeadCols*2, qb = uint64_t(tiles)*kHeadTile;
    Q8Args args{};
    std::memcpy(&args,h1.ka,sizeof args);
    const auto& s = args.s[0];
    if (side.rows != rows || side.w != s.w || side.thr != side.q + qb ||
        args.abi != kQ8Abi || args.nseg != 1 || s.rows != rows || s.wg_end != h1.gx ||
        s.shape != (12u | 1u<<8 | kQ8Store<<16 | kFmtBf16<<24) ||
        h1.gx > rows || s.q != rows/h1.gx || s.rem != rows%h1.gx ||
        (s.q + unsigned(s.rem != 0) + 1u)*12u > kQ8PartFloats ||
        !head_detail::disjoint({{s.w,wb},{side.q,head_side_bytes(rows)},
                                {s.x,kHeadCols*4u},{s.y,rows*4u}})) return false;
    const HeadArgs a{side.q,s.w,s.x,s.y,side.thr,rows,range.begin,k,kHeadAbi,tiles,0};
    if (!head_prove(a,qb,wb,rows*4u,tiles*4u,kHeadCols*4u)) return false;
    for (unsigned i=0;i<2;++i) {
        Launch& x = pair[i];
        x.what = "head";
        x.layer = h1.layer;
        x.kernel = i ? "vj_hy41_head_pick" : "vj_hy41_head_screen8";
        x.gx = tiles; x.gy = 1; x.block = i ? 64 : 512;
        x.bytes = sizeof(a);
        std::memcpy(x.ka,&a,sizeof(a));
    }
    return true;
}

// Outside the timed step, read masked scores first, replay the unchanged h1 using
// the same activation, then read all scores for the original full-logit test.
// Check the local argmax as well as *every* survivor and all ties at the kth score.
inline bool head_check_scores(const float* masked, const float* full, uint32_t rank,
                              uint32_t k, uint32_t token, float best) {
    if (!masked || !full || masked == full || rank >= kCards || !k || k > 64) return false;
    const auto r = vocab_range(rank);
    for (unsigned i=0;i<r.count;++i) if (!std::isfinite(full[i])) return false;
    const float* top = std::max_element(full,full+r.count);
    if (token != r.begin + (top-full) || std::memcmp(&best,top,4)) return false;
    float threshold = *top;
    if (k > 1) {
        std::vector<float> v(full,full+r.count);
        std::nth_element(v.begin(),v.begin()+k-1,v.end(),std::greater<float>());
        threshold = v[k-1];
    }
    for (unsigned i=0;i<r.count;++i) {
        if (masked[i] == -INFINITY) {
            if (full[i] >= threshold) return false;
        } else if (std::memcmp(masked+i,full+i,4)) return false;
    }
    return true;
}
} // namespace vegajet::hy41

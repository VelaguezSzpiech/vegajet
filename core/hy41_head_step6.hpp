// SPDX-License-Identifier: AGPL-3.0-only
// Drop-in integration helper for 6-bit exact screened output matrix v2 (replaces head_step.hpp for synth +screen6).
#pragma once
#include "core/hy41_head_step.hpp"
#include "ops/kernels/hy41/vj_hy41_head_abi6.hpp"

namespace vegajet::hy41 {
struct Head6Side {
    uint64_t w = 0, q = 0, thr = 0;
    uint32_t rows = 0;
};

template <class Download, class Upload>
bool head6_stage(Head6Side& side, uint32_t rows, uint64_t w, uint64_t wb,
                 uint64_t q, uint64_t capacity, Download download, Upload upload) {
    side = {};
    if (!rows || rows > 40320u || (rows % 64u) || (w & 15u) || (q & 255u)) return false;
    const uint64_t weights = uint64_t(rows) * 2u * kHeadCols, need = head6_side_bytes(rows);
    if (wb < weights || capacity < need || !head_detail::disjoint({{w, weights}, {q, need}})) return false;
    constexpr unsigned batch = 8u, elems = 64u * kHeadCols;
    std::vector<uint16_t> src(batch * elems);
    std::vector<uint8_t> dst(batch * kHead6Tile);
    const unsigned tiles = head_tiles(rows);
    for (unsigned t = 0; t < tiles; t += batch) {
        const unsigned n = std::min(batch, tiles - t);
        if (!download(src.data(), w + uint64_t(t) * elems * 2ull, n * elems * 2u)) return false;
        for (unsigned i = 0; i < n; ++i)
            if (!head6_pack_tile(dst.data() + size_t(i) * kHead6Tile, src.data() + size_t(i) * elems, 64u)) return false;
        if (!upload(q + uint64_t(t) * kHead6Tile, dst.data(), size_t(n) * kHead6Tile)) return false;
    }
    side = {w, q, q + uint64_t(tiles) * kHead6Tile, rows};
    return true;
}

inline bool head6_pair(const Head6Side& side, uint32_t rank, uint32_t k, const Launch& h1,
                       std::array<Launch, 2>& pair) {
    pair = {};
    if (rank >= kCards || !k || k > 64u || !h1.kernel || !h1.what ||
        std::strcmp(h1.what, "head") || std::strcmp(h1.kernel, "vj_hy41_q8_row1_nb12") ||
        h1.bytes != sizeof(Q8Args) || h1.block != 192u || h1.gy != 1u || !h1.gx) return false;
    const auto range = vocab_range(rank);
    const unsigned rows = range.count, tiles = head_tiles(rows);
    const unsigned pick_g = std::min(tiles, kHead6PickGroups);
    const uint64_t wb = uint64_t(rows) * kHeadCols * 2u, qb = uint64_t(tiles) * kHead6Tile;
    Q8Args args{};
    std::memcpy(&args, h1.ka, sizeof args);
    const auto& s = args.s[0];
    if (side.rows != rows || side.w != s.w || side.thr != side.q + qb ||
        args.abi != kQ8Abi || args.nseg != 1u || s.rows != rows || s.wg_end != h1.gx ||
        s.shape != (12u | (1u << 8) | (kQ8Store << 16) | (kFmtBf16 << 24)) ||
        h1.gx > rows || s.q != rows / h1.gx || s.rem != rows % h1.gx ||
        (s.q + unsigned(s.rem != 0u) + 1u) * 12u > kQ8PartFloats ||
        !head_detail::disjoint({{s.w, wb}, {side.q, head6_side_bytes(rows)},
                                {s.x, kHeadCols * 4u}, {s.y, rows * 4u}})) return false;
    const Head6Args a0{side.q, s.w, s.x, s.y, side.thr, rows, range.begin, k, kHead6Abi, tiles, 0u};
    const Head6Args a1{side.q, s.w, s.x, s.y, side.thr, rows, range.begin, k, kHead6Abi, pick_g, 0u};
    if (!head6_prove(a0, qb, wb, rows * 4u, head6_thr_bytes(rows), kHeadCols * 4u) ||
        !head6_prove(a1, qb, wb, rows * 4u, head6_thr_bytes(rows), kHeadCols * 4u)) return false;
    for (unsigned i = 0; i < 2u; ++i) {
        Launch& x = pair[i];
        x.what = "head";
        x.layer = h1.layer;
        x.kernel = i ? "vj_hy41_head_pick6" : "vj_hy41_head_screen6";
        x.gx = i ? pick_g : tiles; x.gy = 1u; x.block = i ? 256u : 512u;
        x.bytes = sizeof(Head6Args);
        std::memcpy(x.ka, i ? &a1 : &a0, sizeof(Head6Args));
    }
    return true;
}
}  // namespace vegajet::hy41

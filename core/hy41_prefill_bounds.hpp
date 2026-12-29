// SPDX-License-Identifier: AGPL-3.0-only
// Host-side address proof for a prefill launch list against the actual allocations of ONE card (COMMON.md CRASH OF 2026-12-25 rule 1).
// Every pointer in every launch must be non-zero and fit completely inside a registered allocation of that card; peer inboxes are only
// allowed as tx targets of vj_hy41_pre_ex_tx, never read or written by anything else.
#pragma once
#include "core/hy41_prefill_model.hpp"
#include "core/hy41_prefill_split.hpp"
#include <map>
#include <string>
#include <vector>

namespace vegajet::hy41::prefill {

enum class RegionKind : uint8_t { Weight, Buffer, OwnInbox, PeerInbox };
struct Extent { uint64_t va, bytes; bool write; bool peer_tx = false; };
struct CheckedRegion { uint64_t bytes; std::string name; RegionKind kind; };

inline bool parse_expert_fmt(const std::string& k, uint32_t& fmt, uint32_t& T, bool& is_down, bool& is_v7) {
    is_down = k.rfind("vj_hy41_pre_down_", 0) == 0;
    const bool is_up = k.rfind("vj_hy41_pre_up_", 0) == 0;
    if (!is_down && !is_up) return false;
    const size_t p0 = is_down ? 17 : 15;
    size_t pt = k.rfind("_v7_t"); if (pt == std::string::npos) pt = k.rfind("_v8_t");      // v8: tiles of 16 (pairs) and the tiles of 8 behind them
    if (pt == std::string::npos) pt = k.rfind("_v9_t");      // v9: wide reads of x, arguments and extents of v7
    if (pt == std::string::npos) pt = k.rfind("_i8_t");      // INT8 inputs: arguments and extents of v7
    is_v7 = (pt != std::string::npos && pt > p0);
    std::string fn, tn;
    if (is_v7) {
        fn = k.substr(p0, pt - p0);
        tn = k.substr(pt + 5);
    } else {
        pt = k.rfind("_t");
        if (pt == std::string::npos || pt <= p0) return false;
        fn = k.substr(p0, pt - p0);
        tn = k.substr(pt + 2);
    }
    if (fn == "iq4xs") fmt = kIQ4_XS;
    else if (fn == "iq3s") fmt = kIQ3_S;
    else if (fn == "iq3xxs") fmt = kIQ3_XXS;
    else if (fn == "iq2s") fmt = kIQ2_S;
    else if (fn == "iq2xxs") fmt = kIQ2_XXS;
    else return false;
    if (tn == "16") T = 16; else if (tn == "8") T = 8; else if (tn == "4") T = 4; else if (tn == "2") T = 2; else if (tn == "1") T = 1;
    else return false;
    return true;
}

inline std::vector<Extent> prefill_extents(const Launch& x) {
    std::vector<Extent> e;
    const std::string& k = x.kernel;
    const auto rd = [&](uint64_t va, uint64_t n) { e.push_back({va, n, false, false}); };
    const auto wr = [&](uint64_t va, uint64_t n, bool peer = false) { e.push_back({va, n, true, peer}); };
    const auto refuse = [&](bool bad) { if (bad) e.push_back({0, 1, true, false}); };
    const auto is = [&](const char* name, auto& a) {
        if (k != name) return false;
        refuse(x.bytes != sizeof a);
        if (x.bytes == sizeof a) std::memcpy(&a, x.ka, sizeof a);
        return true;
    };

    if (k == "vj_hy41_pre_gemm_q8" || k == "vj_hy41_pre_gemm_f32" || k == "vj_hy41_pre_gemm_bf16") {
        GemmKA a{}; refuse(x.bytes != sizeof a); std::memcpy(&a, x.ka, sizeof a);
        const uint32_t fmt = k == "vj_hy41_pre_gemm_f32" ? kF32 : k == "vj_hy41_pre_gemm_bf16" ? kBF16 : kQ8_0;
        refuse(!a.rows || !a.cols || !a.groups || !a.mats || !a.chunks || !a.chunk || (a.rows & 63u) || (a.cols & 63u) || (a.chunk & 63u));
        refuse(a.stride != row_bytes(fmt, a.cols) || a.chunks != chunks_of(a.cols, a.chunk));
        refuse(x.gx != a.rows / 64u || x.gy != a.groups * a.chunks || x.block != 64u);
        refuse(a.x_cols < a.cols || a.y_rows < a.rows);
        rd(a.w, uint64_t(a.mats) * a.rows * a.stride);
        rd(a.x, (uint64_t(a.groups - 1u) * a.x_cols + a.cols) * 128ull);
        wr(a.y, (uint64_t(a.groups - 1u) * a.y_rows + a.rows) * 128ull);
        wr(a.scratch, uint64_t(a.groups) * a.rows * a.chunks * 128ull);
        wr(a.count, uint64_t(a.groups) * (a.rows / 64u) * 4ull);
        return e;
    }
    { GemmMultiKA a{}; if (is("vj_hy41_pre_gemm_q8_multi", a)) {
        refuse(!a.cols || !a.groups || !a.chunks || !a.chunk || (a.cols & 63u) || (a.chunk & 63u) || a.n_out < 1u || a.n_out > 3u);
        refuse(a.stride != row_bytes(kQ8_0, a.cols) || a.chunks != chunks_of(a.cols, a.chunk));
        uint32_t tot_rows = 0;
        for (uint32_t i = 0; i < a.n_out; ++i) {
            refuse(!a.rows[i] || (a.rows[i] & 63u));
            rd(a.w[i], uint64_t(a.rows[i]) * a.stride);
            wr(a.y[i], uint64_t(a.groups) * a.rows[i] * 128ull);
            tot_rows += a.rows[i];
        }
        refuse(x.gx != tot_rows / 64u || x.gy != a.groups * a.chunks || x.block != 64u);
        rd(a.x, uint64_t(a.groups) * a.cols * 128ull);
        wr(a.scratch, uint64_t(a.groups) * tot_rows * a.chunks * 128ull);
        wr(a.count, uint64_t(a.groups) * (tot_rows / 64u) * 4ull);
        return e;
    } }
    { DiagKA a{}; if (is("vj_hy41_pre_diag", a)) {
        const bool sane = a.cols && !(a.cols & 63u) && a.groups && a.mats && a.groups % a.mats == 0u && a.x_cols >= a.cols && a.n_out >= 1u && a.n_out <= 4u && x.gy == 1u && x.block == 64u; refuse(!sane); if (!sane) return e;
        uint64_t waves = 0, tiles = 0;
        for (uint32_t i = 0; i < a.n_out; ++i) {
            const bool ok = a.rows[i] && !(a.rows[i] & 63u) && a.chunk[i] && !(a.chunk[i] & 63u) && a.y_rows[i] >= a.rows[i] && a.kind[i] <= 1u; refuse(!ok); if (!ok) return e;
            refuse(a.stride[i] != row_bytes(a.kind[i] ? kQ8_0 : kF32, a.cols));
            rd(a.w[i], uint64_t(a.mats) * a.rows[i] * a.stride[i]); refuse(a.mats > 1u && (a.flags[i] & kTokenMajor));
            wr(a.y[i], a.flags[i] & kTokenMajor ? ((uint64_t(a.groups) * 32u - 1u) * a.y_rows[i] + a.rows[i]) * 4ull : (uint64_t(a.groups - 1u) * a.y_rows[i] + a.rows[i]) * 128ull);
            tiles += uint64_t(a.rows[i] / 64u) * a.groups; waves += uint64_t(a.rows[i] / 64u) * a.groups * chunks_of(a.cols, a.chunk[i]);
        }
        refuse(x.gx != waves); rd(a.x, (uint64_t(a.groups - 1u) * a.x_cols + a.cols) * 128ull);
        wr(a.scratch, waves * 8192ull); wr(a.count, tiles * 4ull);
        return e;
    } }
    // Block moves (core/hy41_prefill_split.hpp). tx: reads own blocks, writes the peers' inboxes. rx: reads the own inbox, writes dst.
    const auto move = [&](const MoveKA& a, bool tx) {
        refuse(a.card >= 3u || !a.n_seg || a.n_seg > 3u || !a.tag || a.tag > 65535u || !a.status);
        if (a.card >= 3u || a.n_seg > 3u) return;
        refuse(a.tx[a.card] || a.rx[a.card]);
        wr(a.status, 4u);
        bool adds = true;                                       // summed segments come first and have one size for all senders
        for (uint32_t i = 0; i < a.n_seg; ++i) {
            const MoveSeg& g = a.seg[i]; const bool add = g.kind & kMoveAdd;
            refuse(add && !adds); adds = add;
            refuse(add && ((g.kind & kMoveBySender) || g.nc[0] != g.nc[1] || g.nc[1] != g.nc[2] || g.c0[0] != g.c0[1] || g.c0[1] != g.c0[2]));
            for (uint32_t p = 0; p < 3u; ++p) {
                refuse(uint64_t(g.c0[p]) + g.nc[p] > g.cols);
                if (p == a.card) continue;
                const uint32_t s = tx ? a.card : p, r = tx ? p : a.card, o = g.kind & kMoveBySender ? s : r;
                if (!g.ng[o] || !g.nc[s]) continue;
                const uint64_t at = uint64_t(g.g0[o]) * g.cols * 128ull, n = uint64_t(g.ng[o]) * g.cols * 128ull;
                if (tx || add) { rd(g.src + at, n); if (g.more) rd(g.more + at, n); }
                if (!tx) wr(g.dst + at, n);
            }
        }
        for (uint32_t p = 0; p < 3u; ++p) if (p != a.card) {
            if (tx) wr(a.tx[p], move_cells(a, a.card, p) * 16ull, true); else rd(a.rx[p], move_cells(a, p, a.card) * 16ull);
        }
    };
    if (k == "vj_hy41_pre_move_tx" || k == "vj_hy41_pre_move_rx") {
        MoveKA a{}; const bool tx = k == "vj_hy41_pre_move_tx"; refuse(x.bytes != sizeof a); std::memcpy(&a, x.ka, sizeof a);
        const bool fits = a.card < 3u && a.n_seg <= 3u; refuse(!fits || x.gy != 1u || x.block != 64u); if (fits) refuse(x.gx != move_blocks(a, !tx));
        move(a, tx); return e;
    }
    if (k == "vj_hy41_pre_gemm_q8_cut" || k == "vj_hy41_pre_gemm_f32_cut" || k == "vj_hy41_pre_gemm_bf16_cut") {
        GemmCutKA c{}; refuse(x.bytes != sizeof c); std::memcpy(&c, x.ka, sizeof c); const GemmKA& a = c.g; const uint32_t fmt = k == "vj_hy41_pre_gemm_f32_cut" ? kF32 : k == "vj_hy41_pre_gemm_bf16_cut" ? kBF16 : kQ8_0;
        const bool sane = a.rows && a.cols && a.groups && a.chunks && a.chunk && a.mats == 1u && !((a.rows | a.cols | a.chunk) & 63u) && c.cut < 64u; refuse(!sane); if (!sane) return e;
        const uint64_t real = a.rows - c.cut;
        refuse(a.stride != row_bytes(fmt, a.cols) || a.chunks != chunks_of(a.cols, a.chunk) || x.gx != a.rows / 64u || x.gy != a.groups * a.chunks || x.block != 64u || a.x_cols < a.cols || a.y_rows < real);
        rd(a.w, real * a.stride); rd(a.x, (uint64_t(a.groups - 1u) * a.x_cols + a.cols) * 128ull);
        wr(a.y, a.flags & kTokenMajor ? ((uint64_t(a.groups) * 32u - 1u) * a.y_rows + real) * 4ull : (uint64_t(a.groups - 1u) * a.y_rows + real) * 128ull);
        wr(a.scratch, uint64_t(a.groups) * a.rows * a.chunks * 128ull); wr(a.count, uint64_t(a.groups) * (a.rows / 64u) * 4ull); return e;
    }
    if (k == "vj_hy41_pre_rows2_q8" || k == "vj_hy41_pre_rows2_f32" || k == "vj_hy41_pre_rows2_bf16") {
        Rows2KA a{}; refuse(x.bytes != sizeof a); std::memcpy(&a, x.ka, sizeof a); const uint32_t fmt = k == "vj_hy41_pre_rows2_f32" ? kF32 : k == "vj_hy41_pre_rows2_bf16" ? kBF16 : kQ8_0; const uint32_t units = rows2_units(a);
        const bool sane = a.rows[0] && a.cols && a.groups && a.mats && a.chunk && a.chunks && !((a.cols | a.chunk) & 31u) && !(a.groups % a.mats) && (a.mats == 1u || (!a.rows[1] && !a.rows[2])); refuse(!sane); if (!sane) return e;
        refuse(a.stride != row_bytes(fmt, a.cols) || a.chunks != chunks_of(a.cols, a.chunk) || x.gx != units || x.gy != 2u * a.groups * a.chunks || x.block != 64u || a.x_cols < a.cols);
        rd(a.x, (uint64_t(a.groups - 1u) * a.x_cols + a.cols) * 128ull); uint64_t all = 0;
        for (uint32_t i = 0; i < 3u; ++i) if (a.rows[i]) {
            all += a.rows[i]; refuse(a.y_rows[i] < a.rows[i]); rd(a.w[i], uint64_t(a.mats) * a.rows[i] * a.stride);
            wr(a.y[i], a.flags[i] & kTokenMajor ? ((uint64_t(a.groups) * 32u - 1u) * a.y_rows[i] + a.rows[i]) * 4ull : (uint64_t(a.groups - 1u) * a.y_rows[i] + a.rows[i]) * 128ull);
        }
        wr(a.scratch, uint64_t(a.groups) * all * a.chunks * 128ull); wr(a.count, 2ull * a.groups * units * 4ull); return e;
    }
    { GemmMultiCutKA a{}; if (is("vj_hy41_pre_gemm_multi_cut", a)) {
        refuse(!a.cols || !a.groups || !a.chunks || !a.chunk || (a.cols & 63u) || (a.chunk & 63u) || a.n_out < 1u || a.n_out > 3u);
        refuse(a.stride != row_bytes(kQ8_0, a.cols) || a.chunks != chunks_of(a.cols, std::max(a.chunk, 1u)));
        uint32_t tot = 0;
        for (uint32_t i = 0; i < 3u; ++i) {
            if (i >= a.n_out) { refuse(a.rows[i] != 0u); continue; }
            refuse(!a.rows[i] || (a.rows[i] & 63u) || a.cut[i] > 63u || a.y_rows[i] < a.rows[i] - a.cut[i]);
            const uint64_t real = a.rows[i] - a.cut[i]; tot += a.rows[i];
            rd(a.w[i], real * a.stride);
            // token major: the last token's row ends far behind the last group of the other layout when the card writes only a part of y_rows
            wr(a.y[i], a.flags[i] & kTokenMajor ? ((uint64_t(a.groups) * 32u - 1u) * a.y_rows[i] + real) * 4ull : (uint64_t(a.groups - 1u) * a.y_rows[i] + real) * 128ull);
        }
        refuse(x.gx != tot / 64u || x.gy != a.tx_rows + a.groups * a.chunks || x.block != 64u);
        rd(a.x, uint64_t(a.groups) * a.cols * 128ull); wr(a.scratch, uint64_t(a.groups) * tot * a.chunks * 128ull); wr(a.count, uint64_t(a.groups) * (tot / 64u) * 4ull);
        if (a.tx_rows) { const bool fits = a.mv.card < 3u && a.mv.n_seg <= 3u; refuse(!fits); if (fits) { refuse(uint64_t(a.tx_rows) * x.gx < move_blocks(a.mv, false)); move(a.mv, true); } }
        return e;
    } }
    { StreamKA a{}; if (is("vj_hy41_pq_stream_f32", a) || is("vj_hy41_pq_stream_r2", a) || is("vj_hy41_pq_stream_w32", a)) {
        const bool f32 = k == "vj_hy41_pq_stream_w32"; const uint32_t RB = a.rb_end[3], ct = a.cols / 64u;
        refuse(!a.cols || (a.cols & 63u) || !a.groups || !a.mats || !RB || !a.workers || a.groups % a.mats || (a.mats > 1u && a.rb_end[0] != RB) || a.stride != row_bytes(f32 ? kF32 : kQ8_0, a.cols));
        if (!a.cols || !RB || !a.groups || !a.workers) return e;
        const bool pairs = k == "vj_hy41_pq_stream_r2"; const uint64_t T = uint64_t(a.groups) * RB * ct / (pairs ? 2u : 1u); uint32_t from = 0;
        refuse(a.workers > T || T * a.workers + a.workers >= (1ull << 32) || a.parts_max < uint64_t(ct) * a.workers / T + 2u || x.gx != a.workers || x.gy != 1u || x.block != (pairs ? 128u : 64u));
        refuse((a.x_cols && a.x_cols < a.cols) || (a.y_rows && a.y_rows < a.rb_end[0] * 64u));
        for (uint32_t i = 0; i < 4 && from < RB; ++i) {
            refuse(a.rb_end[i] < from || a.rb_end[i] > RB || (pairs && a.rb_end[i] % 2u)); const uint32_t rows = (a.rb_end[i] - from) * 64u; if (!rows) { continue; }
            rd(a.w[i], uint64_t(a.mats) * rows * a.stride); wr(a.y[i], (uint64_t(a.groups - 1u) * (a.y_rows ? a.y_rows : rows) + rows) * 128ull); from = a.rb_end[i];
        }
        rd(a.x, (uint64_t(a.groups - 1u) * (a.x_cols ? a.x_cols : a.cols) + a.cols) * 128ull);
        wr(a.scratch, uint64_t(a.groups) * RB * a.parts_max * 8192ull); wr(a.count, uint64_t(a.groups) * RB * 4ull);
        return e;
    } }
    { BeginPreKA a{}; if (is("vj_hy41_pre_begin", a)) {
        refuse(!a.N || (a.N & 31u) || x.gx != 96u * (a.N / 32u) || x.gy != 1u || x.block != 1024u);
        rd(a.emb, uint64_t(a.N) * kDim * 4u);
        wr(a.streams, uint64_t(a.N) * kWide * 4u);
        return e;
    } }
    { PreRelayKA a{}; if (is("vj_hy41_pre_relay_tx", a) || is("vj_hy41_pre_relay_rx", a)) {
        const bool tx = k == "vj_hy41_pre_relay_tx"; const uint64_t half = uint64_t(relay_lines(a.N)) * 64u;
        refuse(!a.N || (a.N & 31u) || a.card >= kCards || x.gy != 1u || x.block != 64u || x.gx != (tx || a.card == 1u ? 2u : 1u) * relay_waves(a.N));
        refuse(!a.tag || !a.status || a.sum_at < half);                                   // the box half is twice sum_at long
        if (a.card >= kCards) return e;
        refuse(a.tx[a.card] != 0 || a.rx[a.card] != 0);
        const bool mid = a.card == 1u; const uint32_t other = 2u - a.card;                 // of cards 0 and 2
        wr(a.status, 4u);
        if (tx) {
            rd(a.part, uint64_t(a.N) * kDim * 4u); if (a.more) rd(a.more, uint64_t(a.N) * kDim * 4u);
            if (mid) wr(a.tx[0], half, true), wr(a.tx[2], half, true);
            else rd(a.rx[1], half), rd(a.rx[other], half), wr(a.tx[other], half, true), wr(a.tx[other] + a.sum_at, half, true), wr(a.tx[1] + a.sum_at, half, true), wr(a.out, uint64_t(a.N) * kDim * 4u);
        } else {
            if (mid) rd(a.rx[0] + a.sum_at, half), rd(a.rx[2] + a.sum_at, half); else rd(a.rx[other] + a.sum_at, half);
            wr(a.out, uint64_t(a.N) * kDim * 4u);
        }
        return e;
    } }
    { PreExKA a{}; if (is("vj_hy41_pre_ex_tx", a) || is("vj_hy41_pre_ex_rx", a)) {
        const bool is_tx = k == "vj_hy41_pre_ex_tx";
        refuse(!a.N || (a.N & 31u) || a.card >= kCards || x.gx != a.N || x.gy != 1u || x.block != 1024u);
        rd(a.part, uint64_t(a.N) * kDim * 4u);
        if (a.more) rd(a.more, uint64_t(a.N) * kDim * 4u);
        if (!is_tx) wr(a.out, uint64_t(a.N) * kDim * 4u);
        if (a.status) wr(a.status, 4u);
        const uint32_t p0 = a.card == 0u ? 1u : 0u, p1 = a.card == 2u ? 1u : 2u;
        refuse(a.tx[a.card] != 0 || a.rx[a.card] != 0);
        refuse((a.tx[p0] == 0) != (a.tx[p1] == 0) || (a.rx[p0] == 0) != (a.rx[p1] == 0));
        if (is_tx && a.tx[p0]) {
            wr(a.tx[p0], uint64_t(a.N) * kCells * sizeof(Cell), true);
            wr(a.tx[p1], uint64_t(a.N) * kCells * sizeof(Cell), true);
        }
        if (!is_tx && a.rx[p0]) {
            rd(a.rx[p0], uint64_t(a.N) * kCells * sizeof(Cell));
            rd(a.rx[p1], uint64_t(a.N) * kCells * sizeof(Cell));
        }
        return e;
    } }
    { PreEngramKA a{}; if (is("vj_hy41_pre_engram_rows", a)) {
        refuse(!a.N || (a.N & 31u) || x.gx != 6u || x.gy != a.N || x.block != 256u);
        rd(a.rows, uint64_t(a.N) * 1536u * 4u); rd(a.norm, 1536u * 4u); wr(a.rn, uint64_t(a.N) * 1536u * 4u);
        return e;
    } if (is("vj_hy41_pre_engram_apply", a)) {
        refuse(!a.N || (a.N & 31u) || x.gx != 1u || x.gy != a.N || x.block != 1024u);
        rd(a.kv, uint64_t(a.N) * 15360u * 4u); rd(a.kv_b, 15360u * 4u);
        rd(a.gate, kWide * 4u); rd(a.scale, kWide * 4u); rd(a.gamma, kDim * 4u);
        wr(a.streams, uint64_t(a.N) * kWide * 4u);
        return e;
    } }
    { PreIndexStoreKA a{}; if (is("vj_hy41_pre_index_store", a) || is("vj_hy41_pre_index_store_s", a)) {
        refuse(!a.N || (a.N & 31u) || (a.pos & 31u) || a.real_n > a.N || x.gx != a.N / kPool || x.gy != 1u || x.block != 256u);
        rd(a.ik, uint64_t(a.N) * kIdxDim * 4u); rd(a.k_norm, kIdxDim * 4u);
        rd(a.value, kIdxDim * kIdxDim * 4u); rd(a.gate, kIdxDim * kIdxDim * 4u);
        rd(a.ape, kPool * kIdxDim * 4u); rd(a.c_norm, kIdxDim * 4u);
        rd(a.pool_rope, uint64_t(a.N / kPool) * kRot * 4u);
        wr(a.raw, kRawRing * 512u);
        const uint32_t first_pool = a.pos / kPool, last_pool = (a.pos + a.N) / kPool - 1u;
        wr(a.keys + uint64_t(key_row(first_pool)) * kIdxDim * 4u, uint64_t(key_row(last_pool) - key_row(first_pool) + 1u) * kIdxDim * 4u);
        return e;
    } }
    { QueryPreKA a{}; if (is("vj_hy41_pre_query", a) || is("vj_hy41_pre_query_s", a)) {
        const bool small = x.block == 256u; const uint32_t N = small ? x.gx * 8u : x.gx * 32u;
        refuse(!x.gx || (N & 31u) || x.gy != 1u || small != is("vj_hy41_pre_query_s", a) || (!small && x.block != 1024u) || (a.pos & 31u));
        rd(a.qa, uint64_t(N) * kQRank * 4u); rd(a.kv, uint64_t(N) * kKvRow * 4u);
        rd(a.qa_norm, kQRank * 4u); rd(a.kv_norm, kKvRank * 4u); rd(a.rope, uint64_t(N) * kRot * 4u);
        wr(a.qr, uint64_t(N) * kQRank * 4u);
        if (a.sparse) {
            refuse(a.pos + N > kMirrored);
            wr(a.cache + uint64_t(a.pos / kPool) * kPool * kCacheRowBytes, uint64_t(N) * kCacheRowBytes);
        } else {
            wr(a.cache, kWindowRing * kCacheRowBytes);
        }
        return e;
    } }
    { TurnKA a{}; if (is("vj_hy41_pre_turn", a)) {
        const uint32_t N = x.gy * 32u;
        refuse(!a.nh || x.gx != a.nh || !x.gy || x.block != 64u);
        rd(a.q, uint64_t(N) * a.nh * kHeadDim * 4u); rd(a.rope, uint64_t(N) * kRot * 4u);
        wr(a.qh, uint64_t(N) * a.nh * kKvRow * 4u);
        return e;
    } }
    { ScoreKA a{}; if (is("vj_hy41_pre_score", a) || is("vj_hy41_pre_score_v2", a) || is("vj_hy41_pre_attend_window", a) || is("vj_hy41_pre_attend_window32", a) || is("vj_hy41_pre_attend_sparse", a)) {
        const std::string ak = x.kernel; const bool half = ak == "vj_hy41_pre_attend_window" || ak == "vj_hy41_pre_attend_sparse";      // 16 tokens a wave: two lines of groups for 32 tokens
        refuse(half && (x.gy & 1u)); if (ak.rfind("vj_hy41_pre_attend_", 0) == 0) refuse((a.sparse != 0u) != (ak == "vj_hy41_pre_attend_sparse"));
        const uint32_t groups = half ? x.gy / 2u : x.gy, N = groups * 32u;
        refuse(!a.nh || !a.W || !x.gy || x.gx != a.nh * a.W || x.block != 64u || (a.pos & 31u));
        refuse(a.sparse && a.pos + N > kTopPositions);
        rd(a.qh, uint64_t(N) * a.nh * kKvRow * 4u); rd(a.sinks, a.nh * 4u);
        rd(a.cache, a.sparse ? uint64_t(a.pos + N) * kCacheRowBytes : kWindowRing * kCacheRowBytes);
        wr(a.e, uint64_t(N) * a.nh * a.W * 64u * 4u);
        wr(a.mz, uint64_t(N) * a.nh * a.W * 2u * 4u);
        wr(a.f, uint64_t(N) * a.nh * a.W * 4u);
        wr(a.count, uint64_t(groups) * a.nh * 4u);
        return e;
    } }
    { PqCacheKA a{}; if (is("vj_hy41_pq_score", a) || is("vj_hy41_pq_values_window", a) || is("vj_hy41_pq_values_sparse", a)) {
        const bool score = k == "vj_hy41_pq_score"; const uint32_t N = a.groups * 32u; const uint64_t rows = uint64_t(a.groups) * a.nh * (score ? a.W : 8u), T = rows * a.units;
        refuse((!score && (a.sparse != 0u) != (k == "vj_hy41_pq_values_sparse")) || !a.nh || !a.W || !a.groups || !a.workers || !a.units || (a.pos & 31u) || x.gx != a.workers || x.gy != 1u || x.block != 64u || a.workers > T);
        if (!T || !a.workers) return e;
        refuse(T * a.workers + a.workers >= (1ull << 32) || a.parts_max < uint64_t(a.units) * a.workers / T + 2u || a.W != score_waves(a.sparse, a.pos, N));
        refuse(a.units != (score ? kScoreUnits : values_units(a.sparse, a.pos, N)) || (a.sparse && a.pos + N > kTopPositions));
        rd(a.cache, a.sparse ? uint64_t(a.pos + N) * kCacheRowBytes : kWindowRing * kCacheRowBytes);
        const uint64_t eb = uint64_t(N) * a.nh * a.W * 64u * 4u, fb = uint64_t(N) * a.nh * a.W * 4u;
        if (score) { rd(a.qh, uint64_t(N) * a.nh * kKvRow * 4u); rd(a.sinks, a.nh * 4u); wr(a.e, eb); wr(a.mz, fb * 2u); wr(a.f, fb); wr(a.count, uint64_t(a.groups) * a.nh * 4u); }
        else { rd(a.e, eb); rd(a.f, fb); wr(a.lat, uint64_t(N) * a.nh * kKvRank * 4u); }
        wr(a.scratch, rows * a.parts_max * 8192ull); wr(a.cnt, rows * 4u);
        return e;
    } }
    { LatentKA a{}; if (is("vj_hy41_pre_values", a)) {
        const uint32_t N = x.gy * 32u;
        refuse(!a.nh || !a.W || !x.gy || x.gx != a.nh * 8u || x.block != 64u || (a.pos & 31u));
        rd(a.cache, a.sparse ? uint64_t(a.pos + N) * kCacheRowBytes : kWindowRing * kCacheRowBytes);
        rd(a.e, uint64_t(N) * a.nh * a.W * 64u * 4u);
        rd(a.f, uint64_t(N) * a.nh * a.W * 4u);
        wr(a.lat, uint64_t(N) * a.nh * kKvRank * 4u);
        return e;
    } }
    { LatentV2KA a{}; if (is("vj_hy41_pre_vals_wparts", a) || is("vj_hy41_pre_vals_sparse", a)) {      // chunk_w: positions of a piece
        refuse(!a.nh || !a.W || !a.chunks || !a.chunk_w || a.chunk_w % 64u || x.gy % a.chunks != 0u || a.sparse != uint32_t(std::string(x.kernel) == "vj_hy41_pre_vals_sparse"));
        const uint32_t G = x.gy / a.chunks, N = G * 32u, seen = a.sparse ? a.pos + N : std::min(a.pos + N, kWindow + 32u);
        refuse(!G || x.gx != a.nh * 8u || x.block != 64u || (a.pos & 31u) || seen > a.W * 64u || a.chunks != (seen + a.chunk_w - 1u) / a.chunk_w);
        rd(a.cache, a.sparse ? uint64_t(a.pos + N) * kCacheRowBytes : kWindowRing * kCacheRowBytes);
        rd(a.e, uint64_t(N) * a.nh * a.W * 64u * 4u);
        rd(a.f, uint64_t(N) * a.nh * a.W * 4u);
        wr(a.lat, uint64_t(N) * a.nh * kKvRank * 4u);
        wr(a.scratch, uint64_t(N) * a.nh * kKvRank * a.chunks * 4u);
        wr(a.count, uint64_t(G) * a.nh * 8u * 4u);
        return e;
    } }
    { LatentV2KA a{}; if (is("vj_hy41_pre_values_v2", a)) {
        refuse(!a.nh || !a.W || !a.chunks || !a.chunk_w || a.chunks != chunks_of(a.W, a.chunk_w) || (x.gy % a.chunks) != 0);
        const uint32_t G = x.gy / a.chunks, N = G * 32u;
        refuse(!G || x.gx != a.nh * 2u || x.block != 256u || (a.pos & 31u));
        rd(a.cache, a.sparse ? uint64_t(a.pos + N) * kCacheRowBytes : kWindowRing * kCacheRowBytes);
        rd(a.e, uint64_t(N) * a.nh * a.W * 64u * 4u);
        rd(a.f, uint64_t(N) * a.nh * a.W * 4u);
        wr(a.lat, uint64_t(N) * a.nh * kKvRank * 4u);
        if (a.chunks > 1u) {
            wr(a.scratch, uint64_t(N) * a.nh * kKvRank * a.chunks * 4u);
            wr(a.count, uint64_t(G) * a.nh * 8u * 4u);
        }
        return e;
    } }
    { LatentV2KA a{}; if (is("vj_hy41_pre_same_vals_window", a) || is("vj_hy41_pre_same_vals_sparse", a)) {      // chunk_w: positions of a piece; scratch and count are used with one piece as well
        const bool sane = a.nh && a.W && a.chunks && a.chunk_w && !(a.chunk_w & 63u) && a.chunks == chunks_of(a.W, a.chunk_w / 64u) && x.gy && x.gy % a.chunks == 0u && x.gx == a.nh * 8u && x.block == 64u && !(a.pos & 31u)
            && (a.sparse != 0u) == (x.kernel == std::string("vj_hy41_pre_same_vals_sparse"));
        refuse(!sane); if (!sane) return e;
        const uint32_t G = x.gy / a.chunks, N = G * 32u; refuse(a.sparse ? a.pos + N > kTopPositions || a.W * 64u < a.pos + N : a.W != 9u);
        rd(a.cache, a.sparse ? uint64_t(a.pos + N) * kCacheRowBytes : kWindowRing * kCacheRowBytes);
        rd(a.e, uint64_t(N) * a.nh * a.W * 64u * 4u); rd(a.f, uint64_t(N) * a.nh * a.W * 4u);
        wr(a.lat, uint64_t(N) * a.nh * kKvRank * 4u); wr(a.scratch, uint64_t(N) * a.nh * kKvRank * a.chunks * 4u); wr(a.count, uint64_t(G) * a.nh * 8u * 4u);
        return e;
    } }
    { GateKA a{}; if (is("vj_hy41_pre_gate", a)) {
        const uint64_t bytes = uint64_t(x.gx) * 1024u * 4u;
        refuse(!x.gx || x.gy != 1u || x.block != 256u);
        rd(a.v, bytes); rd(a.gate, bytes); wr(a.o, bytes);
        return e;
    } }
    { SiteKA a{}; if (is("vj_hy41_pre_site", a)) {
        const uint32_t N = x.gx * 32u;
        refuse(!x.gx || x.gy != 1u || x.block != 512u || (a.mixes != 0u && a.mixes != 4u && a.mixes != 8u));
        wr(a.streams, uint64_t(N) * kWide * 4u);
        bool has_part = false;
        for (int i = 0; i < 3; ++i) {
            if (a.part[i]) { has_part = true; rd(a.part[i], uint64_t(N) * kDim * 4u); }
            if (a.more[i]) { has_part = true; rd(a.more[i], uint64_t(N) * kDim * 4u); }
        }
        if (has_part) { rd(a.post_norm, kDim * 4u); rd(a.post, uint64_t(N) * 16u); }
        if (a.mixes) {
            rd(a.fn, uint64_t(a.mixes) * kWide * 4u);
            rd(a.scale, a.mixes == 4u ? 4u : 8u);
            rd(a.base, a.mixes == 4u ? 16u : 32u);
            rd(a.next_norm, kDim * 4u);
            wr(a.out, uint64_t(N) * kDim * 4u);
            if (a.mixes == 8u) wr(a.post, uint64_t(N) * 16u);
        }
        return e;
    } }
    { SiteParKA a{}; if (is("vj_hy41_pre_site_part", a) || is("vj_hy41_pre_site_part_v1", a) || is("vj_hy41_pre_site_mix", a) || is("vj_hy41_pre_site_mix_v1", a) || is("vj_hy41_pre_site_out", a) || is("vj_hy41_pre_site_out_v1", a) || is("vj_hy41_pre_site_norm", a)
        || is("vj_hy41_pre_site_part_v2", a) || is("vj_hy41_pre_site_mix_v2", a) || is("vj_hy41_pre_site_out_v2", a) || is("vj_hy41_pre_site_norm_v2", a)) {
        const uint32_t G = x.gy, N = G * 32u;
        refuse(!G || a.chunks != kSiteChunks || x.gx != kSiteChunks || x.block != 256u || (a.mixes != 0u && a.mixes != 4u && a.mixes != 8u));
        refuse(k.size() > 3u && k.compare(k.size() - 3u, 3u, "_v2") == 0 && (a.mixes != 8u || a.part[1] || a.part[2] || a.more[0] || a.more[1] || a.more[2]));
        wr(a.scratch, site_par_scratch_words(N) * 4u);
        wr(a.count, uint64_t(G) * 3u * 4u);
        bool has_part = false;
        for (int i = 0; i < 3; ++i) {
            if (a.part[i]) { has_part = true; rd(a.part[i], uint64_t(N) * kDim * 4u); }
            if (a.more[i]) { has_part = true; rd(a.more[i], uint64_t(N) * kDim * 4u); }
        }
        if (k == "vj_hy41_pre_site_part" || k == "vj_hy41_pre_site_part_v1" || k == "vj_hy41_pre_site_part_v2") {
            refuse(!has_part);
            return e;
        }
        if (k == "vj_hy41_pre_site_mix" || k == "vj_hy41_pre_site_mix_v1" || k == "vj_hy41_pre_site_mix_v2") {
            wr(a.streams, uint64_t(N) * kWide * 4u);
            if (has_part) { rd(a.post_norm, kDim * 4u); rd(a.post, uint64_t(N) * 16u); }
            if (a.mixes) {
                rd(a.fn, uint64_t(a.mixes) * kWide * 4u);
                rd(a.scale, a.mixes == 4u ? 4u : 8u);
                rd(a.base, a.mixes == 4u ? 16u : 32u);
                if (a.mixes == 8u) wr(a.post, uint64_t(N) * 16u);
            }
            return e;
        }
        refuse(!a.mixes);
        if (k == "vj_hy41_pre_site_out" || k == "vj_hy41_pre_site_out_v1" || k == "vj_hy41_pre_site_out_v2") {
            rd(a.streams, uint64_t(N) * kWide * 4u);
            wr(a.out, uint64_t(N) * kDim * 4u);
            return e;
        }
        rd(a.next_norm, kDim * 4u);
        wr(a.out, uint64_t(N) * kDim * 4u);
        return e;
    } }
    { ActKA a{}; if (is("vj_hy41_pre_act", a)) {
        refuse(!x.gx || x.gy != 1u || x.block != 256u);
        const uint64_t bytes = a.count ? uint64_t(x.gx) * 1024u * 4u : uint64_t(x.gx) * 1024u * 4u;
        if (a.count) rd(a.count, 4u);
        // Note: odd T1 tasks have x.gx rounded up to 1024 floats, while a.count bounds live floats to count * per <= cap * per.
        const uint64_t check_bytes = a.count ? uint64_t(a.per) * 4u : bytes;
        rd(a.g, check_bytes); rd(a.v, check_bytes); wr(a.y, check_bytes);
        return e;
    } }
    { ActAllKA a{}; if (is("vj_hy41_pre_act_all", a)) {
        refuse(!x.gx || x.gx != a.stride || x.gy != 1u || x.block != 256u);
        rd(a.count, kClasses4 * 4u);
        for (uint32_t c = 0; c < kClasses4; ++c) {
            const uint64_t half = uint64_t(a.cap[c]) * class4_tokens(c) * kInterShare * 4u;
            rd(a.d[c], half * 2u);
            wr(a.a[c], half);
        }
        return e;
    } }
    { MoeKA a{}; if (is("vj_hy41_pre_router", a) || is("vj_hy41_pre_router_v2", a) || is("vj_hy41_pre_router_s", a)) {
        refuse(!a.N || (a.N & 31u) || x.gx != a.N || x.gy != 1u || x.block != 64u);
        rd(a.logits, uint64_t(a.N) * kExperts * 4u); rd(a.bias, kExperts * 4u);
        wr(a.ids, uint64_t(a.N) * kTopK * 4u); wr(a.w, uint64_t(a.N) * kTopK * 4u);
        wr(a.bitmap, uint64_t(kExperts) * (a.N / 32u) * 4u);
        return e;
    } if (is("vj_hy41_pre_plan", a)) {
        refuse(!a.N || (a.N & 31u) || x.gx != 1u || x.gy != 1u || x.block != 512u);
        wr(a.bitmap, uint64_t(kExperts) * (a.N / 32u) * 4u);
        rd(a.ids, uint64_t(a.N) * kTopK * 4u);
        wr(a.count, kClasses * 4u); wr(a.map, uint64_t(a.N) * kTopK * 4u);
        for (uint32_t c = 0; c < kClasses; ++c) {
            refuse(a.cap[c] != class_cap(c, a.N));
            wr(a.expert[c], uint64_t(a.cap[c]) * 4u);
            wr(a.token[c], uint64_t(a.cap[c]) * class_tokens(c) * 4u);
        }
        return e;
    } if (is("vj_hy41_pre_plan_v2", a) || is("vj_hy41_pre_plan_v3", a) || is("vj_hy41_pre_plan_s", a)) {
        const bool small = is("vj_hy41_pre_plan_s", a);
        refuse(!a.N || (a.N & 31u) || x.gx != 1u || x.gy != 1u || x.block != (small ? 1024u : 512u) || (small && a.N > 128u));
        wr(a.bitmap, uint64_t(kExperts) * (a.N / 32u) * 4u);
        rd(a.ids, uint64_t(a.N) * kTopK * 4u);
        wr(a.count, kClasses * 4u); wr(a.map, uint64_t(a.N) * kTopK * 4u);
        for (uint32_t c = 0; c < kClasses4; ++c) {
            refuse(a.cap[c] != class4_cap(c, a.N));
            wr(a.expert[c], uint64_t(a.cap[c]) * 4u);
            wr(a.token[c], uint64_t(a.cap[c]) * class4_tokens(c) * 4u);
        }
        return e;
    } if (is("vj_hy41_pre_plan_mix", a) || is("vj_hy41_pre_plan_keep", a)) {      // 128 rows only
        const bool keep = is("vj_hy41_pre_plan_keep", a); const uint32_t cap[4] = {409u, 512u, keep ? 1024u : 512u, 512u};
        refuse(a.N != 128u || x.gx != 1u || x.gy != 1u || x.block != 1024u);
        wr(a.bitmap, uint64_t(kExperts) * 16u); rd(a.ids, 128ull * kTopK * 4u); wr(a.count, kClasses * 4u); wr(a.map, 128ull * kTopK * 4u);
        for (uint32_t c = 0; c < kClasses4; ++c) { refuse(a.cap[c] != cap[c]); wr(a.expert[c], uint64_t(cap[c]) * 4u); wr(a.token[c], uint64_t(cap[c]) * class4_tokens(c) * 4u); }
        return e;
    } if (is("vj_hy41_pre_gather_all", a)) {
        refuse(!a.cls || x.gx != a.cls * 6u || x.gy != 1u || x.block != 256u);
        rd(a.count, kClasses4 * 4u);
        rd(a.u, uint64_t(a.N) * kLatent * 4u);
        for (uint32_t c = 0; c < kClasses4; ++c) {
            const uint32_t T = class4_tokens(c);
            rd(a.token[c], uint64_t(a.cap[c]) * T * 4u);
            wr(a.x[c], uint64_t(a.cap[c]) * T * kLatent * 4u);
        }
        return e;
    } if (k.rfind("vj_hy41_pre_gather_t", 0) == 0) {
        refuse(x.bytes != sizeof a); std::memcpy(&a, x.ka, sizeof a);
        refuse(a.cls >= kClasses || x.gx != a.cap[a.cls] * 6u || x.gy != 1u || x.block != 256u);
        const uint32_t T = class_tokens(a.cls);
        rd(a.count + a.cls * 4u, 4u);
        rd(a.token[a.cls], uint64_t(a.cap[a.cls]) * T * 4u);
        rd(a.u, uint64_t(a.N) * kLatent * 4u);
        wr(a.x[a.cls], uint64_t(a.cap[a.cls]) * T * kLatent * 4u);
        return e;
    } if (is("vj_hy41_pre_combine", a)) {
        refuse(!a.N || (a.N & 31u) || x.gx != 6u || x.gy != a.N / 32u || x.block != 256u);
        rd(a.map, uint64_t(a.N) * kTopK * 4u); rd(a.w, uint64_t(a.N) * kTopK * 4u);
        for (uint32_t c = 0; c < kClasses; ++c) rd(a.d[c], uint64_t(a.cap[c]) * class_tokens(c) * kLatent * 4u);
        wr(a.out, uint64_t(a.N) * kLatent * 4u);
        return e;
    } if (is("vj_hy41_pre_combine_v2", a)) {
        refuse(!a.N || (a.N & 31u) || x.gx != 6u || x.gy != (a.N / 32u) * 8u || x.block != 256u);
        rd(a.map, uint64_t(a.N) * kTopK * 4u); rd(a.w, uint64_t(a.N) * kTopK * 4u);
        for (uint32_t c = 0; c < kClasses4; ++c) rd(a.d[c], uint64_t(a.cap[c]) * class4_tokens(c) * kLatent * 4u);
        wr(a.out, uint64_t(a.N) * kLatent * 4u);
        return e;
    } }
    if (k.rfind("vj_hy41_pq_up_", 0) == 0 || k.rfind("vj_hy41_pq_down_", 0) == 0) {
        const bool down = k.rfind("vj_hy41_pq_down_", 0) == 0; const size_t p = down ? 16 : 14, q = k.rfind("_t"); uint32_t fmt = 0; const uint32_t T = uint32_t(k.back() - '0');
        for (uint32_t g : {uint32_t(kIQ4_XS), uint32_t(kIQ3_S), uint32_t(kIQ3_XXS), uint32_t(kIQ2_S), uint32_t(kIQ2_XXS)}) if (k.substr(p, q - p) == fmt_name(g)) fmt = g;
        PqExpertKA a{}; refuse(x.bytes != sizeof a || !fmt || q + 3 != k.size() || (T != 8 && T != 4 && T != 2 && T != 1)); std::memcpy(&a, x.ka, sizeof a);
        const uint64_t cap = a.n_tasks; refuse(!cap || x.gx * 4u != a.waves || !x.gx || x.gy != 1u || x.block != 256u || cap * (down ? 48u : a.up ? 96u : 48u) * a.waves + a.waves >= (1ull << 32));
        rd(a.count, 4u); rd(a.tasks, cap * 4u); if (fmt != kIQ4_XS) rd(a.table, uint64_t(prefill_table(fmt).size()) * 4u);
        refuse(a.gate_stride != (down ? expert_down_stride(fmt) : expert_gate_stride(fmt)) || (a.up && (down || a.up_stride != a.gate_stride)));
        rd(a.gate, uint64_t(kExperts) * a.gate_stride); if (a.up) { rd(a.up, uint64_t(kExperts) * a.up_stride); wr(a.y2, cap * T * kInterShare * 4u); }
        rd(a.x, cap * T * (down ? kInterShare : kLatent) * 4u); wr(a.y, cap * T * (down ? kLatent : kInterShare) * 4u);
        wr(a.scratch, uint64_t(a.waves) * 2u * 64u * T * 4u); wr(a.cnt, uint64_t(a.waves) * 8u);
        return e;
    }
    { QuantKA a{}; if (is("vj_hy41_pre_quant_u", a)) {
        refuse(!a.N || x.gx != a.N || x.gy != 1u || x.block != 256u);
        wr(a.u, uint64_t(a.N) * kLatent * 4u);
        return e;
    } }
    { GatherI8KA a{}; if (is("vj_hy41_pre_gather_i8", a)) {
        refuse(!a.stride || x.gx != a.stride * 2u || x.gy != 1u || x.block != 256u || !a.N);
        rd(a.count, kClasses4 * 4u); rd(a.u, uint64_t(a.N) * kLatent * 4u);
        for (uint32_t c = 0; c < kClasses4; ++c) { const uint64_t n = uint64_t(class4_cap(c, a.N)) * class4_tokens(c); rd(a.token[c], n * 4u); wr(a.x[c], n * kLatent * 4u); }
        return e;
    } }
    { uint32_t fmt = 0, T = 0; bool is_down = false, is_v7 = false; if (parse_expert_fmt(k, fmt, T, is_down, is_v7)) {
        ExpertKA a{}; refuse(x.bytes != sizeof a); std::memcpy(&a, x.ka, sizeof a);
        refuse(x.gy != 1u || x.block != 256u);
        const bool v8 = k.rfind("_v8_t") != std::string::npos; refuse(v8 && !a.count); refuse(k.rfind("_i8_t") != std::string::npos && (is_down || T == 16u)); refuse(k.rfind("_v9_t") != std::string::npos && (!has_wide(is_down, fmt) || T == 16u));
        if (a.count) rd(a.count, v8 && T == 8u ? 20u : 4u);
        uint64_t cap = 0;
        if (is_v7) {
            refuse(!x.gx || x.gx != a.pad || !a.n_tasks);
            cap = a.n_tasks;
        } else {
            cap = is_down ? x.gx / 6u : x.gx / (a.up ? 4u : 2u);
            refuse(!cap || (is_down ? x.gx != cap * 6u : x.gx != cap * (a.up ? 4u : 2u)));
        }
        rd(a.tasks, cap * (v8 && T == 16u ? 8u : 4u));
        if (!is_v7 || fmt != kIQ4_XS) rd(a.table, uint64_t(prefill_table(fmt).size()) * 4u);
        if (is_down) {
            refuse(a.gate_stride != expert_down_stride(fmt));
            rd(a.gate, uint64_t(kExperts) * a.gate_stride);
            rd(a.x, cap * T * kInterShare * 4u);
            wr(a.y, cap * T * kLatent * 4u);
        } else {
            refuse(a.gate_stride != expert_gate_stride(fmt));
            rd(a.gate, uint64_t(kExperts) * a.gate_stride);
            if (a.up) { refuse(a.up_stride != a.gate_stride); rd(a.up, uint64_t(kExperts) * a.up_stride); wr(a.y2, cap * T * kInterShare * 4u); }
            rd(a.x, cap * T * kLatent * 4u);
            wr(a.y, cap * T * kInterShare * 4u);
        }
        return e;
    } }
    { PreHeadLastKA a{}; if (is("vj_hy41_pre_head_last", a)) {
        refuse(!a.rows || !a.cols || x.gx != (a.rows + 7u) / 8u || x.gy != 1u || x.block != 256u);
        rd(a.w, uint64_t(a.rows) * a.cols * 2u);
        rd(a.cur, uint64_t(a.tok / 32u + 1u) * 32u * a.cols * 4u);
        wr(a.logits, uint64_t(a.rows) * 4u);
        return e;
    } }
    { PreArgmaxKA a{}; if (is("vj_hy41_pre_argmax", a)) {
        refuse(!a.n || !x.gy || x.gx != 1u || x.block != 1024u);
        rd(a.logits, uint64_t(x.gy) * a.n * 4u);
        wr(a.best, uint64_t(x.gy) * 8u);
        return e;
    } }
    // ---- context over 2048: core/hy41_far_pre.hpp
    const auto batch = [](uint32_t pos, uint32_t N) { return N == far::kPreRows && !(pos % far::kPreRows) && pos + N <= kMaxContext; };
    // Only row-local stores, merge and attention may span a pair. Search
    // (including its scan_part proof below) remains strictly 64 rows.
    const auto whole = [&](uint32_t pos, uint32_t N) {
        return batch(pos, N) || (rows128 && N == 128u && !(pos % N) && pos <= kMaxContext - N);
    };
    const auto part = [](uint32_t pos, uint32_t card, uint32_t t0, uint32_t n0, uint32_t t1, uint32_t n) { if (card >= kCards) return false; const attn::ScanPart p = attn::scan_part((pos + far::kPreRows - 1u) / kPool, card); return p.t0 == t0 && p.n0 == n0 && p.t1 == t1 && p.n == n && n; };
    { far::PreKeysKA a{}; if (is("vj_hy41_pre_far_keys", a)) {
        const uint32_t N = x.gx * kPool; refuse(!whole(a.pos, N) || x.gy != 1u || x.block != 256u || a.card >= kCards); if (!whole(a.pos, N)) return e;
        rd(a.from, uint64_t(x.gx) * kIdxDim * 4u); const uint64_t t0 = key_row(a.pos / kPool), t1 = key_row((a.pos + N) / kPool - 1u) + 1ull;
        wr(a.keys + t0 * kIdxDim * 4u, (t1 - t0) * kIdxDim * 4u); wr(a.screen + t0 * kScreenBytes, (t1 - t0) * kScreenBytes); return e;
    } }
    { far::PackKA a{}; if (is("vj_hy41_far_pack", a)) {
        const uint32_t N = x.gx * kPool; refuse(!whole(a.pos, N) || a.pos < kTopPositions || !a.rows || a.rows > N || a.row || a.format > far::kFar5 || x.gy != 1u || x.block != 256u); if (a.pos < kTopPositions) return e;
        rd(a.stage, uint64_t(N) * kCacheRowBytes); wr(a.packed + uint64_t(a.pos / kPool - far::kFirstPool) * far::record(a.format), uint64_t(x.gx) * far::record(a.format)); return e;
    } }
    { far::PreQueryKA a{}; if (is("vj_hy41_pre_far_query", a)) {
        refuse(a.N != far::kPreRows || x.gx != 1u || x.gy != a.N || x.block != 1024u);
        rd(a.w, uint64_t(kIdxHeads) * kDim * 4u); rd(a.cur, uint64_t(a.N) * kDim * 4u); rd(a.rope, uint64_t(a.N) * kRot * 4u);
        rd(a.iq, uint64_t(a.N) * kIdxHeads * kIdxDim * 4u); wr(a.iq, uint64_t(a.N) * kIdxHeads * kIdxDim * 4u); wr(a.iw, uint64_t(a.N) * kIdxHeads * 4u); wr(a.q8, far::q8_bytes(a.N)); return e;
    } }
    { far::PreScoreKA a{}; if (is("vj_hy41_pre_far_score", a)) {
        const bool sane = batch(a.pos, a.N) && a.pos >= kTopPositions && part(a.pos, a.card, a.t0, a.n0, a.t1, a.n) && a.stride >= a.n; refuse(!sane || x.gx != (a.n + 255u) / 256u || x.gy * far::kScoreRows != a.N || x.block != 256u); if (!sane) return e;
        rd(a.q8, far::q8_bytes(a.N)); rd(a.screen + uint64_t(a.t0) * kScreenBytes, uint64_t(a.n0) * kScreenBytes);
        if (a.n > a.n0) rd(a.screen + uint64_t(a.t1) * kScreenBytes, uint64_t(a.n - a.n0) * kScreenBytes);
        wr(a.score, (uint64_t(a.N - 1u) * a.stride + a.n) * 4u); return e;
    } }
    { far::PrePickKA a{}; if (is("vj_hy41_pre_far_pick", a)) {
        const bool sane = batch(a.pos, x.gy) && a.pos >= kTopPositions && part(a.pos, a.card, a.t0, a.n0, a.t1, a.n) && a.stride >= a.n && a.n <= 90112u; refuse(!sane || x.gx != 1u || x.block != 256u); if (!sane) return e;
        rd(a.score, (uint64_t(x.gy - 1u) * a.stride + a.n) * 4u); wr(a.out, uint64_t(x.gy) * kDim * 4u); return e;
    } }
    { far::PreExactKA a{}; if (is("vj_hy41_pre_far_exact", a)) {
        const bool sane = batch(a.pos, x.gy) && a.pos >= kTopPositions && a.card < kCards; refuse(!sane || x.gx != 2u || x.block != 256u); if (!sane) return e;
        const attn::ScanPart p = attn::scan_part((a.pos + x.gy - 1u) / kPool, a.card); rd(a.iq, uint64_t(x.gy) * kIdxHeads * kIdxDim * 4u); rd(a.iw, uint64_t(x.gy) * kIdxHeads * 4u); rd(a.keys + uint64_t(p.t0) * kIdxDim * 4u, uint64_t(p.n0) * kIdxDim * 4u);
        if (p.n > p.n0) rd(a.keys + uint64_t(p.t1) * kIdxDim * 4u, uint64_t(p.n - p.n0) * kIdxDim * 4u);
        rd(a.keys, kIdxDim * 4u); rd(a.cells, uint64_t(x.gy) * kDim * 4u); wr(a.cells, uint64_t(x.gy) * kDim * 4u); return e;
    } }
    { far::PreMergeKA a{}; if (is("vj_hy41_pre_far_merge", a)) {
        refuse(!whole(a.pos, x.gy) || a.pos < kTopPositions || x.gx != 1u || x.block != 256u); rd(a.in, uint64_t(x.gy) * kDim * 4u); wr(a.sel, uint64_t(x.gy) * kTopPools * 4u); return e;
    } }
    { far::PreAttendKA a{}; if (is("vj_hy41_pre_far_attend8", a) || is("vj_hy41_pre_far_attend6", a) || is("vj_hy41_pre_far_attend5", a)) {
        const uint32_t N = x.gy, last = (a.pos + N - 1u) / kPool; const bool sane = whole(a.pos, N) && a.pos >= kTopPositions && a.nh && a.nh <= kMaxHeads && a.pools > last - far::kFirstPool;
        refuse(!sane || a.format != (is("vj_hy41_pre_far_attend5", a) ? far::kFar5 : is("vj_hy41_pre_far_attend6", a) ? far::kFar6 : far::kFar8) || x.gx != far::attend_groups(a.nh) || x.block != 512u); if (!sane) return e;
        rd(a.qh, uint64_t(N) * a.nh * kKvRow * 4u); rd(a.home, uint64_t(far::kFirstPool) * far::kTileBytes); rd(a.packed, uint64_t(last - far::kFirstPool + 1u) * far::record(a.format)); rd(a.sinks, uint64_t(a.nh) * 4u);
        rd(a.sel, uint64_t(N) * kTopPools * 4u); wr(a.lat, uint64_t(N) * a.nh * kKvRank * 4u); return e;
    } }
    refuse(true);
    return e;
}

class PrefillBounds {
public:
    std::string error;
    std::map<uint64_t, CheckedRegion> regions;

    void add(uint64_t va, uint64_t bytes, const std::string& name, RegionKind kind) {
        if (!va || !bytes) return;
        regions[va] = {bytes, name, kind};
    }

    bool check(const std::vector<Launch>& list) {
        error.clear();
        for (size_t i = 0; i < list.size(); ++i) {
            const auto ex = prefill_extents(list[i]);
            if (ex.empty()) { error = "launch " + std::to_string(i) + " (" + list[i].kernel + "): no extents"; return false; }
            for (const Extent& e : ex) {
                const auto say = [&](const std::string& m) {
                    error = "launch " + std::to_string(i) + " (" + list[i].kernel + " / " + list[i].what + ", layer " + std::to_string(list[i].layer) + "): " + m;
                    return false;
                };
                if (!e.va || !e.bytes) return say("null or empty extent (bad grid/stride/arg or zero pointer)");
                if (e.va + e.bytes < e.va) return say("address wrap");
                auto r = regions.upper_bound(e.va);
                if (r == regions.begin()) return say("address 0x" + hex(e.va) + " outside every registered allocation");
                --r;
                if (e.va + e.bytes > r->first + r->second.bytes) return say("extent leaves " + r->second.name);
                if (e.write && r->second.kind == RegionKind::Weight) return say("writes into weight " + r->second.name);
                if (r->second.kind == RegionKind::PeerInbox && !e.peer_tx) return say("non-tx access to peer inbox " + r->second.name);
                if (e.peer_tx && r->second.kind != RegionKind::PeerInbox) return say("peer tx points outside peer inbox (" + r->second.name + ")");
            }
        }
        return true;
    }

private:
    static std::string hex(uint64_t v) { char b[32]; std::snprintf(b, sizeof b, "%llx", (unsigned long long)v); return b; }
};

}  // namespace vegajet::hy41::prefill

// SPDX-License-Identifier: AGPL-3.0-only
// vj_subwave_planar_repack.hpp -- upload-time planar -> row-interleaved repack that lets w12's
// sub-wave GEMV family (vj_subwave_dot8_k768.hip, 100 % lane utilisation at 8/16 lanes per row)
// consume `.vjpack` payloads without a second stored copy.
//
// THE MISMATCH (w14 INTEGRATION_REPORT.md finding #7)
//   .vjpack v2 writes the native image *planar* (core/quant_repacker.cpp):
//       q4a8:  all rows' 16 B code blocks, then all rows' fp16 scales      (no guard words)
//       sub4:  all rows' 12 B (Q3) / 8 B (Q2) code blocks, 4 zero guard words at the end of the
//              code plane, then all rows' {fp16 scale | fp16 zero} group words
//   w12's kernels walk a *row-interleaved* image: a row is `code_bytes(F,K)` of codes immediately
//   followed by its own `meta_bytes(F,K)` of scale words, so one row is one contiguous 336 B (Q3
//   K=768) / 432 B (W4 K=768) / 720 B (W4 K=1280) stream and `lane_partial` needs no per-row base
//   arithmetic beyond `row_image + row * row_bytes`.
//
// WHAT THIS DOES
//   A pure layout transform: two memcpy per row, no arithmetic, no re-quantisation, so the repacked
//   image carries the *same bytes* the planar planes carry (the guard words are simply not copied,
//   they exist for 16 B vector loads of the final block inside the engine's own row walker).  The
//   column window `[c0, c0+K)` selects the TP shard; because a native K split is byte-identical at
//   `native_k_unit()` granularity (64 weights for sub4, 32 for Q4) both planes stay row-contiguous
//   inside the window, which is why the whole row slice is one memcpy per plane.
//
// GEOMETRY CONTRACT
//   * Q3 (VJ_Q3_DOT8) is repacked for the engine's group-64 metadata only, because that is the only
//     sub-4 metadata geometry whose 4 B word covers 64 weights -- exactly w12's `meta_bytes = K/16`.
//     (A group-32 Q3 image would need K/8 metadata bytes per row and has no w12 instantiation.)
//   * W4 (VJ_Q4_DOT8) stores one fp16 scale per 32-weight block, again exactly w12's `K/16`.
//   * `K % 256 == 0` for W4 and `K % 128 == 0` for Q3 (vjsw::layout_ok) is re-checked here, and
//     `c0 % group == 0` / `cols % group == 0` is required for the metadata walk.
#pragma once

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include <atomic>
#include <thread>
#include <vector>

#include "core/vj_subwave_dot8_common.hpp"

namespace vjswp {

using vjsw::Fmt;
using vjsw::kQ3;
using vjsw::kW4;

// ================================================================================================
// .vjpack planar geometry (mirrors PackedVjSub4 / PackedVjQ4Dot8 in core/quant_repacker.hpp)
// ================================================================================================
// Words of codes per 32-weight block: Q3 packs 2 + 1 bits in 3 words, Q4 packs 4 bytes/weight-byte
// worth into 4 words (16 B) of signed nibbles.
inline constexpr int words_per_block(Fmt f) { return f == kQ3 ? 3 : 4; }
// VJ_Q2/Q3 close the code plane with four zero words so the final block can be loaded 16 B wide.
inline constexpr size_t planar_guard_words(Fmt f) { return f == kQ3 ? 4u : 0u; }
// Metadata words per block: Q3 keeps one 4 B word per `group` weights, Q4 one 2 B fp16 per 32.
inline constexpr size_t planar_dm_words(Fmt f, uint32_t rows, uint32_t cols, uint32_t group = 64) {
    return f == kQ3 ? (size_t)rows * (cols / group) : (size_t)rows * (cols / 32) / 2;
}

struct PlanarView {
    Fmt fmt = kQ3;
    uint32_t rows = 0;      // stored rows
    uint32_t cols = 0;      // stored (= logical) columns of the packed tensor, before the K split
    uint32_t group = 64;    // sub4 metadata group (unused for W4)
    const uint8_t* qs = nullptr;  // code plane
    const uint8_t* dm = nullptr;  // metadata plane
};

inline constexpr size_t planar_qs_bytes(Fmt f, uint32_t rows, uint32_t cols) {
    return ((size_t)rows * (cols / 32) * words_per_block(f) + planar_guard_words(f)) * 4;
}

inline constexpr size_t planar_bytes(Fmt f, uint32_t rows, uint32_t cols, uint32_t group = 64) {
    return planar_qs_bytes(f, rows, cols) + planar_dm_words(f, rows, cols, group) * 4;
}

inline PlanarView planar_view(Fmt f, uint32_t rows, uint32_t cols, const uint8_t* base,
                              uint32_t group = 64) {
    PlanarView v;
    v.fmt = f;
    v.rows = rows;
    v.cols = cols;
    v.group = group;
    v.qs = base;
    v.dm = base + planar_qs_bytes(f, rows, cols);
    return v;
}

// A column window of the planar image: the TP shard `[c0, c0+K)` of w12's geometry.
struct Slice {
    uint32_t c0 = 0;
    uint32_t K = 0;
};

inline bool slice_ok(const PlanarView& v, Slice s) {
    if (!v.qs || !v.dm || !v.rows || !s.K) return false;
    if ((uint64_t)s.c0 + s.K > v.cols) return false;
    if (!vjsw::layout_ok(v.fmt, (int)s.K)) return false;
    const uint32_t unit = v.fmt == kQ3 ? v.group : 32u;
    return (s.c0 % unit) == 0 && (v.cols % unit) == 0;
}

// Bytes of one row-interleaved row = w12's own definition, not a copy of it.
inline size_t row_image_bytes(Fmt f, Slice s) { return (size_t)vjsw::row_bytes(f, (int)s.K); }
inline size_t image_bytes(const PlanarView& v, Slice s) { return (size_t)v.rows * row_image_bytes(v.fmt, s); }

// ================================================================================================
// Per-unit accessors into the planar planes (the test's layout twin walks these, so the parity check
// never has to rebuild a row image to read a block).
// ================================================================================================
// `u` is the 32-weight block index inside the window, identical to w12's work-unit index.
inline const void* planar_block(const PlanarView& v, Slice s, uint32_t row, uint32_t u) {
    if (v.fmt == kQ3) {
        const uint32_t* q = reinterpret_cast<const uint32_t*>(v.qs);
        return q + ((size_t)row * (v.cols / 32) + s.c0 / 32 + u) * 3;
    }
    return v.qs + ((size_t)row * (v.cols / 32) + s.c0 / 32 + u) * 16;
}

// Q3: the 4 B {fp16 scale | fp16 zero} word of `u`'s group; Q4: the 2 B fp16 scale of block `u`.
inline const void* planar_meta(const PlanarView& v, Slice s, uint32_t row, uint32_t u) {
    if (v.fmt == kQ3) {
        const uint32_t* d = reinterpret_cast<const uint32_t*>(v.dm);
        return d + (size_t)row * (v.cols / v.group) + s.c0 / v.group + u / 2;
    }
    const uint16_t* d = reinterpret_cast<const uint16_t*>(v.dm);
    return d + (size_t)row * (v.cols / 32) + s.c0 / 32 + u;
}

// ================================================================================================
// The repack itself: one row image = code bytes of the row slice, then its metadata words.
// ================================================================================================
inline void repack_row(const PlanarView& v, Slice s, uint32_t row, uint8_t* out_row) {
    const size_t cb = (size_t)vjsw::code_bytes(v.fmt, (int)s.K);
    if (v.fmt == kQ3) {
        memcpy(out_row, planar_block(v, s, row, 0), cb);
        const uint32_t* d = reinterpret_cast<const uint32_t*>(planar_meta(v, s, row, 0));
        memcpy(out_row + cb, d, (size_t)s.K / 64 * 4);
    } else {
        memcpy(out_row, planar_block(v, s, row, 0), cb);
        const uint16_t* d = reinterpret_cast<const uint16_t*>(planar_meta(v, s, row, 0));
        memcpy(out_row + cb, d, (size_t)s.K / 32 * 2);
    }
}

inline void repack_rows(const PlanarView& v, Slice s, uint32_t r0, uint32_t r1, uint8_t* out) {
    const size_t rb = row_image_bytes(v.fmt, s);
    for (uint32_t r = r0; r < r1; ++r) repack_row(v, s, r, out + (size_t)r * rb);
}

// `threads <= 1` runs in-line; otherwise rows are split into contiguous bands (each thread writes
// its own disjoint row range, so the transform needs no synchronisation).
inline void repack(const PlanarView& v, Slice s, uint8_t* out, int threads = 1) {
    if (!slice_ok(v, s)) return;
    if (threads <= 1 || v.rows < 2) {
        repack_rows(v, s, 0, v.rows, out);
        return;
    }
    const uint32_t nt = (uint32_t)threads < v.rows ? (uint32_t)threads : v.rows;
    std::vector<std::thread> pool;
    pool.reserve(nt);
    const uint32_t band = (v.rows + nt - 1) / nt;
    for (uint32_t t = 0; t < nt; ++t) {
        const uint32_t r0 = t * band;
        const uint32_t r1 = (r0 + band < v.rows) ? r0 + band : v.rows;
        if (r0 >= r1) break;
        pool.emplace_back([&v, s, r0, r1, out]() { repack_rows(v, s, r0, r1, out); });
    }
    for (auto& t : pool) t.join();
}

// ================================================================================================
// Upload path: one call per rank, many tensors.  Threads are created once for the whole bank
// (creating a pool per tensor costs more than a 1.7 MB image's repack) and the work queue is a
// single atomic counter, because the jobs are far from uniform (a wq_b image is 19x a shared w2).
// ================================================================================================
struct Job {
    PlanarView view;
    Slice slice;
    uint8_t* out = nullptr;
};

inline void repack_bank(const Job* jobs, size_t n, int threads) {
    if (!jobs || !n) return;
    if (threads <= 1) {
        for (size_t i = 0; i < n; ++i)
            if (jobs[i].out) repack_rows(jobs[i].view, jobs[i].slice, 0, jobs[i].view.rows, jobs[i].out);
        return;
    }
    std::atomic<size_t> next(0);
    auto worker = [&jobs, n, &next]() {
        for (;;) {
            const size_t i = next.fetch_add(1, std::memory_order_relaxed);
            if (i >= n) return;
            if (jobs[i].out)
                repack_rows(jobs[i].view, jobs[i].slice, 0, jobs[i].view.rows, jobs[i].out);
        }
    };
    const size_t nt = size_t(threads) < n ? size_t(threads) : n;
    std::vector<std::thread> pool;
    pool.reserve(nt > 1 ? nt - 1 : 0);
    for (size_t t = 1; t < nt; ++t) pool.emplace_back(worker);
    worker();
    for (auto& t : pool) t.join();
}

// ================================================================================================
// Geometry self-check for one loaded tensor (the test calls it before touching bytes).
// ================================================================================================
inline bool geometry_matches(const PlanarView& v, size_t stored_bytes) {
    return v.cols % (v.fmt == kQ3 ? v.group : 32u) == 0 && v.cols % 32 == 0 &&
           planar_bytes(v.fmt, v.rows, v.cols, v.group) == stored_bytes;
}

}  // namespace vjswp

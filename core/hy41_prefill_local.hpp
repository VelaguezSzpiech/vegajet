#pragma once
// Layer-local check of a prefill: every checked layer gets exactly the state that token-by-token decoding had there (streams, x of the attention, mixing
// weights) and the cache rows decoding stored, and every output of that one layer is compared. An error is seen where it happens, before 42 layers of
// rounding cover it. Values that end in an FP16 cell are compared twice: before the rounding like everything else, after it by the FP16 rule (one step).
// This header: where to record and to replace values in both launch lists, the layout of the records, the comparison. Pure host code.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <set>
#include <string>
#include <tuple>
#include <type_traits>
#include <vector>

#include "core/hy41_prefill_model.hpp"
#include "core/hy41_step.hpp"

namespace vegajet::hy41::local {

// Cap of the limit for every kind of output, set before the first run (coordinator, 2026-12-26): the smallest error that must be found is 1e-4.
// If a sound prefill needs more than this for some kind, that is a finding, not a new cap.
// The limits below were computed in the emulator from these sources (hash of kernel source, recipe and compiler, work/modcheck.py hash). The engine refuses the layer check
// when a module it loads was built from another one. Change a hash only after the limits were computed again (local.sh), never to make a run start.
struct LimitSource { const char *module, *source; };
constexpr LimitSource kLimitSource[] = {
    {"vj_hy41_step", "70aee2798b624ae4d8515c4a78d94bb206d7167abc27f1a0c04688396ff28200"},
    {"vj_hy41_prefill_attn", "04738a8f25de345eee006ef923d6bd7015fd39aeefd65fc915848bf9acc0cec8"},
    {"vj_hy41_prefill_gemm", "d8d2467fd625e9f3c031a7f0a4992e725d10dcd98e2149cc6d23ec0b3363d5ba"},
    {"vj_hy41_prefill_expert", "fa81fdc9c5f88cece358676201a843cdb7d4f0c6ccce9a00c92fef1d74d56f4a"},
    {"vj_hy41_prefill_moe", "eebea0641492c21cb0066550d3478592529f67d31e829ca2fc0944f276b5cfbd"},
    {"vj_hy41_prefill_step", "ca6bb7e688aebcf4fe1a1fb6886e32e71fc95808510c7bcefe69bc6d77ee6a84"},
};
constexpr double kCap = 1e-5;

// One record per checked layer and row, in floats. Records of a prefill hold the same fields for N rows, in the prefill's own order:
// [group][column][32 rows], or [row][column] for index input, router values, ids and weights.
constexpr uint32_t kIn = 0, kInCur = kIn + kWide, kInPost = kInCur + kDim, kState = kInPost + 4u;             // state in front of the layer
constexpr uint32_t kKv = kState, kIk = kKv + kKvRow, kAttn = kIk + kIdxDim, kFfnIn = kAttn + kDim, kRouter = kFfnIn + kDim, kIds = kRouter + kExperts, kW = kIds + kTopK,
                   kFfn = kW + kTopK, kFfn2 = kFfn + kDim, kOut = kFfn2 + kDim, kOutCur = kOut + kWide, kOutPost = kOutCur + kDim, kWords = kOutPost + 4u;
struct Copy { uint64_t dst, src; uint32_t words; };
struct Tap { size_t at; std::vector<Copy> copies; };             // to run in front of launch `at`, in this order
struct Plan {
    std::vector<Tap> taps;
    std::vector<std::pair<size_t, size_t>> parts;                // launches [a, b) that make up the checked layers
    bool inside(size_t i) const { for (const auto& p : parts) if (i >= p.first && i < p.second) return true; return false; }
};
// Cache rows 0 .. n-1 of a layer lie at the start of its buffer, n rounded up to whole pools (contexts below kMirrored).
inline uint32_t cache_words(uint32_t n) { return (n + kPool - 1u) / kPool * kPool * (kKvRow / 2u); }

// pick: the checked layers, ascending. rec, inj: address of the records and of the replacing states of one card (0: none), both in the order of pick.
// text_rows of text start at position pos, a multiple of 32. own / theirs: per checked layer where the prefill's cache rows go, and the rows of decoding (from position 0 on) that replace them
// (empty: caches stay as they are).
template <class L, class B> Plan plan(const std::vector<L>& list, const B& b, const std::vector<uint32_t>& pick, uint32_t rows, uint64_t rec, uint64_t inj,
                                      const std::vector<uint64_t>& own = {}, const std::vector<uint64_t>& theirs = {}, uint32_t text_rows = 0, uint32_t pos = 0) {
    Plan out; constexpr bool pre = std::is_same_v<B, prefill::ModelBuffers>; int l = -1, k = -1; bool attn = false, ffn = false; size_t from = 0;
    const auto at = [&](uint32_t field) { return rec + (uint64_t(k) * kWords + field) * rows * 4u; };
    const auto state = [&](uint32_t field) { return inj + (uint64_t(k) * kState + field) * rows * 4u; };
    const auto is = [&](size_t i, const char* n) { return i < list.size() && std::string(list[i].what) == n; };
    const std::array<std::tuple<uint32_t, uint64_t, uint32_t>, 3> fields{{{0u, b.streams, kWide}, {kInCur, b.cur, kDim}, {kInPost, b.post, 4u}}};
    for (size_t i = 0; i < list.size(); ++i) {
        const bool open = is(i, "site attn") || is(i, "site head");
        if (rec && k >= 0 && attn && !ffn && (is(i, "exchange ffn") || is(i, "close") || open)) {      // the FFN is done, its parts are not added yet
            ffn = true; Tap t{i, {}};
            if constexpr (pre) { t.copies.push_back({at(kFfn), b.part, kDim * rows}); if (l) t.copies.push_back({at(kFfn2), b.part2, kDim * rows}); }
            else t.copies.push_back({at(kFfn), b.partial, kDim});
            out.taps.push_back(t);
        }
        if (open && !(is(i + 1, "site attn") || is(i + 1, "site head"))) {          // last launch that opens layer l + 1
            Tap t{i + 1, {}};
            if (k >= 0) { if (rec) for (const auto& [f, p, n] : fields) t.copies.push_back({at(kOut + f), p, n * rows}); out.parts.push_back({from, i + 1}); }
            ++l; attn = ffn = false; const auto q = std::find(pick.begin(), pick.end(), uint32_t(l)); k = q == pick.end() || is(i, "site head") ? -1 : int(q - pick.begin()); from = i + 1;
            if (k >= 0 && inj) for (const auto& [f, p, n] : fields) t.copies.push_back({p, state(f), n * rows});
            if (k >= 0 && rec) for (const auto& [f, p, n] : fields) t.copies.push_back({at(f), p, n * rows});
            if (!t.copies.empty()) out.taps.push_back(t);
        }
        if (k < 0) continue;
        if (is(i, "query norm")) {
            uint64_t kv, cache = is_sparse(l) ? b.sparse[l] : b.window[l]; if constexpr (pre) kv = b.attn.kv; else kv = b.kv;
            const uint64_t skip = uint64_t(pos) * kCacheRowBytes; cache += skip;
            if (rec) out.taps.push_back({i, {{at(kKv), kv, kKvRow * rows}}});
            Tap t{i + 1, {}}; if (!own.empty()) t.copies.push_back({own[k], cache, cache_words(text_rows)});
            if (!theirs.empty()) t.copies.push_back({cache, theirs[k] + skip, cache_words(text_rows)});
            if (!t.copies.empty()) out.taps.push_back(t);
        }
        if (!rec) continue;
        if (is(i, "index store")) out.taps.push_back({i, {{at(kIk), b.ik, kIdxDim * rows}}});
        if (!attn && (is(i, "exchange attn") || is(i, "site ffn"))) {
            attn = true; uint64_t p; if constexpr (pre) p = b.part; else p = b.partial;
            out.taps.push_back({i, {{at(kAttn), p, kDim * rows}}});
        }
        if (is(i, "site ffn") && !is(i + 1, "site ffn")) out.taps.push_back({i + 1, {{at(kFfnIn), b.cur, kDim * rows}}});
        if (is(i, "top 16")) {
            uint64_t g, d, w; if constexpr (pre) g = b.ffn.logits, d = b.ffn.ids, w = b.ffn.w; else g = b.logits_r, d = b.ids, w = b.w;
            out.taps.push_back({i + 1, {{at(kRouter), g, kExperts * rows}, {at(kIds), d, kTopK * rows}, {at(kW), w, kTopK * rows}}});
        }
    }
    std::stable_sort(out.taps.begin(), out.taps.end(), [](const Tap& x, const Tap& y) { return x.at < y.at; });
    return out;
}

// One row of a field out of a record of `rows` rows; k: place of the layer in pick.
inline void row_of(const float* rec, uint32_t rows, uint32_t k, uint32_t field, uint32_t n, uint32_t row, float* to) {
    const float* p = rec + (uint64_t(k) * kWords + field) * rows;
    if (rows == 1u) { std::memcpy(to, p, n * 4u); return; }
    if (field == kIk || field == kRouter || field == kIds || field == kW) { std::memcpy(to, p + uint64_t(row) * n, n * 4u); return; }
    for (uint32_t i = 0; i < n; ++i) to[i] = p[(uint64_t(row / 32u) * n + i) * 32u + row % 32u];
}
inline void put_state(float* img, uint32_t rows, uint32_t k, uint32_t row, const float* from) {                 // from: a record's state of one row
    for (const auto& [f, n] : {std::pair{0u, kWide}, std::pair{kInCur, kDim}, std::pair{kInPost, 4u}}) {
        float* p = img + (uint64_t(k) * kState + f) * rows;
        if (rows == 1u) std::memcpy(p, from + f, n * 4u); else for (uint32_t i = 0; i < n; ++i) p[(uint64_t(row / 32u) * n + i) * 32u + row % 32u] = from[f + i];
    }
}

// Kinds of output of one layer. Per layer the worst row and card count, so a single bad row cannot hide behind the others.
enum Kind : uint32_t { kv_in, ik_in, attn_out, ffn_in, router, weights, ffn_out, streams, next_in, mixing, keys, kKinds };
constexpr const char* kKindName[kKinds] = {"cache values", "index values", "attention out", "x of the FFN", "router values", "expert weights", "FFN out", "streams", "x of next layer", "mixing", "index keys"};
// Limit per kind of output: 3 x the worst row between two legal orders of sums on the CPU (small model; text tool, 31 rows, real weights of layers 0, 1, 9, 17, 20, 36, 41;
// never text de, never the cards). prefill/work/local2.log. None may pass kCap: a kind that needs more is a finding, not a new limit.
constexpr std::array<double, kKinds> kLimit = {8.1e-7, 8.8e-7, 4.3e-6, 2.7e-6, 1.4e-6, 2.7e-6, 6.5e-6, 3.1e-6, 2.9e-6, 8.2e-6, 4.2e-7};
constexpr bool limits_ok() { for (double x : kLimit) if (!(x > 0 && x <= kCap)) return false; return true; }
static_assert(limits_ok());
struct Worst { double rel = 0; uint32_t row = 0; };
struct Page { std::array<Worst, kKinds> kind{}; uint32_t other = 0; uint64_t cells = 0, flips = 0, far = 0; };        // other: rows with another choice; FP16 cells
inline double rel(const float* a, const float* b, uint32_t n) {
    double d = 0, q = 0;
    for (uint32_t i = 0; i < n; ++i) { const double u = a[i], v = b[i]; d += (u - v) * (u - v), q += v * v; }
    return d == 0 ? 0.0 : q > 0 && std::isfinite(d) ? std::sqrt(d / q) : INFINITY;
}
inline void note(Worst& w, double r, uint32_t row) { if (!std::isnan(w.rel) && !(r <= w.rel)) w.rel = r, w.row = row; }      // a NaN stays

// a: record of `rows` rows, b: plain decoding, one record per row. card > 0: only the partial results of that card.
inline void compare_row(Page& s, uint32_t l, uint32_t k, uint32_t card, uint32_t row, const float* a, uint32_t rows, const float* b) {
    std::vector<float> x(kWide), y(kWide), z(kDim);
    const auto one = [&](uint32_t f, uint32_t n, Kind g) { row_of(a, rows, k, f, n, row, x.data()); row_of(b, 1, k, f, n, 0, y.data()); note(s.kind[g], rel(x.data(), y.data(), n), row); };
    one(kAttn, kDim, attn_out);
    row_of(a, rows, k, kFfn, kDim, row, x.data());
    if (l && rows > 1u) { row_of(a, rows, k, kFfn2, kDim, row, z.data()); for (uint32_t i = 0; i < kDim; ++i) x[i] += z[i]; }
    row_of(b, 1, k, kFfn, kDim, 0, y.data()); note(s.kind[ffn_out], rel(x.data(), y.data(), kDim), row);
    if (card) return;
    one(kKv, kKvRow, kv_in); if (is_sparse(l)) one(kIk, kIdxDim, ik_in);
    one(kFfnIn, kDim, ffn_in); one(kOut, kWide, streams); one(kOutCur, kDim, next_in); one(kOutPost, 4, mixing);
    if (!l) return;
    one(kRouter, kExperts, router);
    uint32_t i[kTopK], j[kTopK]; float u[kTopK], v[kTopK], p[kTopK], q[kTopK];
    row_of(a, rows, k, kIds, kTopK, row, reinterpret_cast<float*>(i)); row_of(b, 1, k, kIds, kTopK, 0, reinterpret_cast<float*>(j));
    row_of(a, rows, k, kW, kTopK, row, u); row_of(b, 1, k, kW, kTopK, 0, v);
    const auto sorted = [](const uint32_t* id, const float* w, float* o) {
        std::array<uint32_t, kTopK> n; for (uint32_t m = 0; m < kTopK; ++m) n[m] = m;
        std::sort(n.begin(), n.end(), [&](uint32_t g, uint32_t h) { return id[g] < id[h]; });
        for (uint32_t m = 0; m < kTopK; ++m) o[m] = w[n[m]];
    };
    if (std::set<uint32_t>(i, i + kTopK) != std::set<uint32_t>(j, j + kTopK)) { ++s.other; return; }
    sorted(i, u, p), sorted(j, v, q); note(s.kind[weights], rel(p, q, kTopK), row);
}
inline float from_half(uint16_t u) { _Float16 h; std::memcpy(&h, &u, 2); return float(h); }
// FP16 cells of one row: far = more than one step apart although the difference is more than 5e-6 of the row's root mean square (COMMON.md rule).
inline void compare_half(Page& s, const std::vector<uint16_t>& a, const std::vector<uint16_t>& b) {
    double q = 0; for (uint16_t v : b) q += double(from_half(v)) * from_half(v); const double rms = std::sqrt(q / double(b.size()));
    for (size_t i = 0; i < b.size(); ++i) {
        ++s.cells; if (a[i] == b[i]) continue;
        ++s.flips; const bool near = !((a[i] ^ b[i]) & 0x8000u) && std::abs(int(a[i]) - int(b[i])) <= 1;
        s.far += !near && !(std::fabs(double(from_half(a[i])) - from_half(b[i])) <= 5e-6 * rms);
    }
}
inline void join(Page& to, const Page& one) {
    for (uint32_t g = 0; g < kKinds; ++g) note(to.kind[g], one.kind[g].rel, one.kind[g].row);
    to.other += one.other, to.cells += one.cells, to.flips += one.flips, to.far += one.far;
}
// Between limit and cap (rule of the coordinator, 2026-12-26, fixed before the first run): at most kGreyRows rows of a text, each then computed in the emulator. Never a PASS by itself.
constexpr uint32_t kGreyRows = 5;
inline bool page_grey(const Page& p) { for (const Worst& w : p.kind) if (!(w.rel <= kCap)) return false; return !p.far && p.flips * 1024u <= p.cells * 8u; }
inline bool page_ok(const Page& p) {                                  // choices that differ are judged apart (tie or not)
    for (uint32_t g = 0; g < kKinds; ++g) if (!(p.kind[g].rel <= kLimit[g])) return false;
    return !p.far && p.flips * 1024u <= p.cells * 8u;
}
inline std::string page_text(const Page& p, bool all) {
    std::string t; char b[96]; for (uint32_t g = 0; g < kKinds; ++g) if (all || !(p.kind[g].rel <= kLimit[g])) { std::snprintf(b, sizeof b, "%s %s %.2e (row %u)", t.empty() ? "" : ",", kKindName[g], p.kind[g].rel, p.kind[g].row); t += b; }
    std::snprintf(b, sizeof b, " | FP16 cells %llu of %llu one step off, %llu further", (unsigned long long)p.flips, (unsigned long long)p.cells, (unsigned long long)p.far); return t + b;
}
inline std::vector<uint16_t> cache_row_of(const uint16_t* c, bool sparse, uint32_t p) { std::vector<uint16_t> v(kKvRow); for (uint32_t d = 0; d < kKvRow; ++d) v[d] = c[sparse ? sparse_at(p, d) : uint64_t(p) * kKvRow + d]; return v; }
// The pool key that belongs to four stored raw rows (vj_hy41_index_store): a key is judged against the prefill's own raw rows, their FP16 cells apart.
inline std::vector<float> key_of(const uint16_t* const raw[4], const float* ape, const float* norm, const float* rope) {
    std::vector<float> v(kIdxDim), o(kIdxDim); double s = 0;
    for (uint32_t t = 0; t < kIdxDim; ++t) {
        double g[4], top = -INFINITY, z = 0, x = 0; for (uint32_t m = 0; m < 4u; ++m) g[m] = double(from_half(raw[m][t + kIdxDim])) + ape[m * kIdxDim + t], top = std::max(top, g[m]);
        for (uint32_t m = 0; m < 4u; ++m) { const double e = std::exp(g[m] - top); z += e; x += e * from_half(raw[m][t]); }
        v[t] = float(x / z); s += double(v[t]) * v[t];
    }
    const double inv = 1.0 / std::sqrt(s / kIdxDim + kRmsEps); for (uint32_t t = 0; t < kIdxDim; ++t) o[t] = float(v[t] * inv * norm[t]);
    for (uint32_t b = kIdxDim - kRot; b < kIdxDim; b += 2u) { const float *c = rope + (b - (kIdxDim - kRot)), x = o[b], y = o[b + 1u]; o[b] = x * c[0] - y * c[1], o[b + 1u] = y * c[0] + x * c[1]; }
    return o;
}
// Nudge k of a state: lowest bit of about half of all numbers, chosen by a generator seeded with k, layer and row.
inline void nudge_state(float* v, uint32_t n, uint32_t k, uint32_t layer, uint32_t row) {
    std::mt19937_64 g((20261226ull << 20) ^ (uint64_t(k) << 50) ^ (uint64_t(layer) << 10) ^ row); uint64_t bits = 0;
    for (uint32_t i = 0; i < n; ++i) { if (!(i & 63u)) bits = g(); uint32_t u; std::memcpy(&u, v + i, 4); u ^= uint32_t(bits >> (i & 63u)) & 1u; std::memcpy(v + i, &u, 4); }
}
}  // namespace vegajet::hy41::local

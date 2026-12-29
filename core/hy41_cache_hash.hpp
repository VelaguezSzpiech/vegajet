// SPDX-License-Identifier: AGPL-3.0-only
// Numbers for the caches of a card after a prompt of n tokens (a multiple of 4), layer by layer, the same bytes in the prefill engine and in the merged program, as they lie on the card. The state runs on from word to word, so a word counts
// at its place: every step is one to one in the word and in the state, one changed word always changes the number.
//   rows: rows 0 to n-1, or in window layers the whole ring once n is more than its 1024 rows (then with the rows of the filled-up last batch). raw: the raw rows of the last batch up to n-1. keys: the whole pools.
#pragma once
#include "core/hy41_layout.hpp"
#include "core/hy41_step.hpp"
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <vector>
namespace vegajet::hy41 {
struct ByteHash {
    uint64_t h = 0xcbf29ce484222325ull;
    void add(const std::vector<uint8_t>& v) { size_t i = 0; for (; i + 8u <= v.size(); i += 8u) { uint64_t x; std::memcpy(&x, &v[i], 8); h = (h ^ x) * 0x100000001b3ull, h ^= h >> 29; } for (; i < v.size(); ++i) h = (h ^ v[i]) * 0x100000001b3ull; }
};
struct LayerHash { uint64_t rows = 0, raw = 0, keys = 0; bool operator==(const LayerHash&) const = default; };      // raw and keys: 0 in window layers, they have none
// down(dst, va, bytes) reads from the card. B: anything with window, sparse, raw, keys by layer. batch: tokens a batch of the prefill.
template <class B, class D> std::vector<LayerHash> cache_hash(const B& b, uint32_t n, uint32_t batch, const D& down) {
    std::vector<LayerHash> out; if (!n || n % kPool || !batch) return out;
    std::vector<uint8_t> v; const auto get = [&](uint64_t va, uint64_t bytes) { v.resize(bytes); if (bytes) down(v.data(), va, bytes); };
    const uint32_t padded = (n + batch - 1u) / batch * batch, first = padded > kRawRing ? padded - kRawRing : 0u;
    for (uint32_t l = 0; l < kLayers; ++l) {
        LayerHash x; ByteHash rows; get(is_sparse(l) ? b.sparse[l] : b.window[l], uint64_t(is_sparse(l) ? n : std::min(n, kWindowRing)) * kCacheRowBytes); rows.add(v), x.rows = rows.h;
        if (is_sparse(l)) {
            ByteHash keys, raw; get(b.keys[l], uint64_t(n / kPool) * kIdxDim * kIndexKeyBytes), keys.add(v), x.keys = keys.h; get(b.raw[l], uint64_t(kRawRing) * 512u);
            for (uint32_t p = first; p < n; ++p) raw.add({v.begin() + (p % kRawRing) * 512u, v.begin() + (p % kRawRing + 1u) * 512u}); x.raw = raw.h;
        }
        out.push_back(x);
    }
    return out;
}
inline void print_cache_hash(const char* name, uint32_t card, const std::vector<LayerHash>& h) { if (h.empty()) std::printf("HASH case %s card %u: none, the length is no multiple of 4\n", name, card); for (size_t l = 0; l < h.size(); ++l) std::printf("HASH case %s card %u layer %zu: rows %016llx raw %016llx keys %016llx\n", name, card, l, (unsigned long long)h[l].rows, (unsigned long long)h[l].raw, (unsigned long long)h[l].keys); }
}  // namespace vegajet::hy41

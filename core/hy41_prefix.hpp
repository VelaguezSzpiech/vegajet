// SPDX-License-Identifier: AGPL-3.0-only
// Process-private prompt checkpoints. A process has one immutable model, overlay,
// tokenizer, template, context, prefill mode and cache layout. No file importer:
// a restart is always a miss. Only complete 64-row batches are resumed.
#pragma once
#include "core/hy41_far.hpp"
#include <algorithm>
#include <array>
#include <cstring>
#include <string>
#include <vector>

namespace vegajet::hy41 {
class PrefixRam {
public:
    static constexpr uint32_t limit = 32768, minimum = 512;
    static constexpr uint64_t max_entry = 2ull << 30; // two entries + a private staging copy <= 6 GiB
    struct Entry {
        std::string session;
        std::vector<uint32_t> tokens;
        std::vector<uint8_t> bytes;
        uint64_t stamp = 0, checksum = 0;
        uint64_t hash() const {
            uint64_t h = 1469598103934665603ull;
            const auto fold = [&](uint64_t w) { h = (h ^ w) * 1099511628211ull; };
            for (unsigned char c : session) fold(c);
            for (auto v : tokens) fold(v);
            // All device spans are multiples of eight, including packed records.
            for (size_t i = 0; i + 8 <= bytes.size(); i += 8) {
                uint64_t w; std::memcpy(&w, bytes.data() + i, 8); fold(w);
            }
            return h;
        }
    };
    static uint32_t rows(size_t tokens) {
        // Re-run the tail including at least one token to obtain fresh logits and draft inputs.
        return tokens > minimum && tokens <= limit ? (uint32_t(tokens) - 1u) & ~63u : 0;
    }
    template<class Row, class Visit>
    static void spans(const Row& r, uint32_t n, Visit visit) {
        const auto& b = r.b;
        for (uint32_t l = 0; l < kLayers; ++l) {
            if (!is_sparse(l)) { visit(b.window[l], kWindowRing * kCacheRowBytes); continue; }
            visit(b.raw[l], kRawRing * 512u);
            visit(b.sparse[l], std::min(n, kTopPositions) * kCacheRowBytes);
            visit(b.keys[l], uint64_t(n / kPool) * kIdxDim * kIndexKeyBytes);
            if (b.screen[l]) visit(b.screen[l], uint64_t(n / kPool) * kScreenBytes);
            if (far::is_far(n)) {
                const uint64_t bytes = far::packed_bytes(n, r.far.format);
                if (bytes) visit(r.far.packed[l], bytes);
            }
        }
    }
    // The device is not touched until the whole entry has passed integrity checks.
    template<class Size> const Entry* find(const std::string& session, const std::vector<uint32_t>& ids, Size size, uint32_t live = 0) {
        Entry* best = nullptr;
        for (auto& e : slots) {
            const size_t n = e.tokens.size();
            if (n <= live || n >= ids.size() || n > limit || n % 64 || e.session != session ||
                !std::equal(e.tokens.begin(), e.tokens.end(), ids.begin())) continue;
            if (e.bytes.size() != size(n) || e.hash() != e.checksum) { e = {}; continue; }
            if (!best || n > best->tokens.size()) best = &e;
        }
        if (best) best->stamp = ++clock;
        return best;
    }
    template<class Read> bool save(const std::string& session, const std::vector<uint32_t>& ids, uint64_t bytes, Read read) {
        const uint32_t n = rows(ids.size());
        if (!n || session.empty() || session.size() > 64 || !bytes || bytes > max_entry || bytes % 8) return false;
        Entry fresh;
        try {
            fresh.session = session;
            fresh.tokens.assign(ids.begin(), ids.begin() + n);
            fresh.bytes.resize(bytes);
        } catch (const std::bad_alloc&) { return false; }
        if (!read(fresh.bytes)) return false;
        fresh.checksum = fresh.hash(); fresh.stamp = ++clock;
        auto* slot = &slots[0];
        for (auto& e : slots) {
            if (e.session == session && e.tokens == fresh.tokens) { slot = &e; break; }
            if (e.stamp < slot->stamp) slot = &e;
        }
        *slot = std::move(fresh);  // publish only after the last card; server is serial
        return true;
    }
private:
    std::array<Entry, 2> slots{};
    uint64_t clock = 0;
};
} // namespace vegajet::hy41

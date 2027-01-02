// SPDX-License-Identifier: AGPL-3.0-only
#include "checkpoints.hpp"

#include <cassert>
#include <future>
#include <iostream>
#include <numeric>
#include <set>

#ifdef NDEBUG
#error "Checkpoint tests require active assertions."
#endif

using namespace vegajet::hy41;
using namespace vegajet::hy41::slots;
using Ids = std::vector<uint32_t>;

namespace {
const auto running = [] { return false; };
const auto pattern = [](uint32_t rank, NativeSpan span) {
    return uint8_t((37 * rank + span.bytes + (span.offset >> 8)) % 251);
};
const auto read = [](uint32_t rank, NativeSpan span, Output out) {
    assert(out.size() == span.bytes && span.bytes <= 4 * MiB);
    std::ranges::fill(out, pattern(rank, span));
    return true;
};
template<class F> void rejects(F f) {
    try { f(); } catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("invalid layout accepted");
}
void layout() {
    // All byte counts and base addresses come from the engine's own allocators.
    for (uint32_t context : {262144u, 524288u, kMaxContext}) {
        NativeState n(context);
        const auto g = Geometry(context);
        assert(n.bytes() == uint64_t(g.state));
        uint64_t next = 256;
        const auto reserve = [&](const char*, uint64_t bytes) {
            const auto v = next;
            next += aligned(bytes);
            return v;
        };
        RowAlloc rows(reserve, kSiteRowsMax);
        const auto alloc = [&](const char* name, uint64_t bytes) { return rows(name, bytes); };
        const auto b0 = alloc_step(alloc, context, kLayers, false, true);
        const auto f0 = far::alloc(alloc, context, format_for(context), kLayers);
        std::set<uint64_t> bases;
        for (unsigned i = 0; i < 4; ++i) {
            const auto base = n.reserve(reserve);
            auto b = rows.row(b0, i);
            auto f = rows.row(f0, i);
            const auto scratch = b.cur;
            const auto own_region = f.region[25];
            n.bind(b, f, base, n.bytes());
            assert(b.cur == scratch && f.region[25] == own_region);
            const auto check = [&](uint64_t va) {
                assert(va >= base && va < base + n.bytes() && va % 256 == 0 && bases.insert(va).second);
            };
            for (unsigned l = 0; l < kLayers; ++l) {
                if (!is_sparse(l)) {
                    assert(!b.sparse[l] && !f.packed[l]);
                    check(b.window[l]);
                } else {
                    assert(!b.window[l]);
                    check(b.raw[l]);
                    check(b.sparse[l]);
                    check(b.keys[l]);
                    check(b.screen[l]);
                    check(f.packed[l]);
                }
            }
            check(f.stage);
            rejects([&] { n.bind(b, f, base, n.bytes() - 1); });
            rejects([&] { n.bind(b, f, base + 1, n.bytes()); });
            f.format = far::kFar6;
            rejects([&] { n.bind(b, f, base, n.bytes()); });
        }
        assert(bases.size() == n.spans().size() * 4);
        for (uint32_t pos : {1u, 511u, 512u, 513u, 2047u, 2048u, 2049u, 2633u, 3497u,
                             190463u, 190464u, 190465u, 190468u, 190472u, 190476u, context - 1, context}) {
            uint64_t total_keys = 0, total_records = 0, total_near = 0;
            for (unsigned rank = 0; rank < kCards; ++rank) {
                uint64_t prev = 0;
                assert(n.chunks(pos, rank, [&](NativeSpan s) {
                    assert(s.offset >= prev && s.bytes <= 4 * MiB && s.offset + s.bytes <= n.bytes());
                    prev = s.offset + s.bytes;
                    if (s.kind == "sparse") total_near += s.bytes;
                    if (s.kind == "keys") total_keys += s.bytes;
                    if (s.kind == "far packed") total_records += s.bytes;
                    return true;
                }));
            }
            const auto tiled = pos / 4;
            const auto stored = tiled + 2 * std::min(tiled, kMirroredPools);
            assert(total_near == uint64_t(kCards) * kSparseLayers * kTopPositions * kCacheRowBytes);
            assert(total_keys == uint64_t(stored) * kSparseLayers * kIdxDim * 4);
            assert(total_records == uint64_t(kCards) * kSparseLayers * far::packed_bytes(pos, format_for(context)));
        }
        std::cout << "PASS native context=" << context << " private_B=" << n.bytes()
                  << " bound_addresses=" << bases.size() << " 17 cuts x 3 ranks\n";
    }
}
void checkpoints() {
    for (uint32_t ctx : {262144u, kMaxContext}) {
        Checkpoints cache(ctx, 1, 320 * MiB, Retention::lru);
        Pages slots(2, ctx, 128, 0, {8, 8, 8});
        auto a = std::make_shared<Identity>(), b = std::make_shared<Identity>();
        auto h = slots.acquire(0, a), other = slots.acquire(1, b);
        Ids ids(2633);
        std::iota(ids.begin(), ids.end(), 1);
        auto tail = ids;
        tail.push_back(900);
        Anchor anchor;
        anchor.bonus = 312;
        for (unsigned r = 0; r < kCards; ++r)
            anchor.heads_and_regions[r] = Bytes(anchor_bytes(ids.size()), uint8_t(r + 11));
        auto bad = anchor;
        bad.heads_and_regions[1].pop_back();
        assert(!cache.save(a, ids, &bad, 100, read, running));
        bad.heads_and_regions[1].push_back(0);
        bad.best_bits[1] = 0x7f800000u;
        assert(!cache.save(a, ids, &bad, 100, read, running));
        int calls = 0;
        assert(!cache.save(a, ids, nullptr, 100, read, [&] { return ++calls == 5; }));
        assert(!cache.count() && !cache.resident());
        for (const auto mode : {Resume::read_tail, Resume::refresh_last_target, Resume::resume_draft}) {
            const auto cut = mode == Resume::read_tail ? replay_cut(ids.size()) : ids.size();
            const auto* taps = mode == Resume::resume_draft ? &anchor : nullptr;
            const auto prefix = std::span<const uint32_t>(ids).first(cut);
            assert(cache.save(a, prefix, taps, 100, read, running));
            assert(cache.count() == 1 && cache.resident() == cache.payload(cut, taps != nullptr));
            assert(!cache.lookup(b, ids, h));
            assert(!cache.lookup(a, ids, other));
            assert(!cache.lookup(b, ids, other));
            assert(!cache.lookup(a, ids, h, cut));
            ids[cut - 1] ^= 1;
            assert(!cache.lookup(a, ids, h));
            ids[cut - 1] ^= 1;
            auto hit = cache.lookup(a, ids, h);
            assert(hit && hit->mode() == mode && hit->rows() == cut);
            assert(cache.lookup(a, tail, h)->mode() == Resume::read_tail);
            assert(!cache.save(b, ids, nullptr, 1, read, running));
            uint64_t copied = 0;
            int publishes = 0;
            const auto write = [&](Handle dst, unsigned r, NativeSpan span, Input data) {
                assert(dst == h && data.size() == span.bytes);
                const auto expected = pattern(r, span);
                assert(std::ranges::all_of(data, [&](auto byte) { return byte == expected; }));
                copied += data.size();
                return true;
            };
            const auto publish = [&](Handle dst, std::span<const uint32_t> restored, Resume action, const Anchor* fresh) {
                assert(slots.live(dst) && dst == h && std::ranges::equal(restored, prefix) && action == mode);
                assert((fresh != nullptr) == (taps != nullptr));
                if (fresh) {
                    assert(fresh->bonus == anchor.bonus && fresh->heads_and_regions == anchor.heads_and_regions);
                    copied += kCards * (anchor_bytes(cut) + 4) + 4;
                }
                copied += 4 * restored.size();
                ++publishes;
                return true;
            };
            assert(!hit->restore(write, [] { return true; }, publish));
            assert(!hit->restore([](auto...) { return false; }, running, publish));
            assert(publishes == 0);
            auto work = std::async(std::launch::async, [hit, write, publish] { return hit->restore(write, running, publish); });
            assert(work.get() && publishes == 1 && copied == cache.resident());
            std::cout << "PASS context=" << ctx << " cut=" << cut << " restored_B=" << copied
                      << " resume_mode=" << int(mode) << '\n';
        }
        auto lease = cache.lookup(a, ids, h);
        assert(lease && slots.release(h));
        auto reuse = slots.acquire(0, b);
        assert(!lease->restore([](auto...) { return true; }, running, [&](Handle id, auto, auto, auto) {
            return slots.live(id);
        }));
        assert(slots.live(reuse));
    }
}
void eviction() {
    const Ids ids(1024, 42);
    for (auto policy : {Retention::lru, Retention::saved_time_per_byte, Retention::second_use}) {
        Checkpoints cache(262144, 2, 400 * MiB, policy);
        Pages slots(3, 262144, 128, 0, {1, 1, 1});
        Scope keys[3];
        Handle handles[3];
        for (uint32_t i = 0; i < 3; ++i) {
            keys[i] = std::make_shared<Identity>();
            handles[i] = slots.acquire(i, keys[i]);
            if (policy == Retention::second_use)
                assert(!cache.save(keys[i], ids, nullptr, 1, read, running));
            assert(cache.save(keys[i], ids, nullptr, i == 0 ? 100 : 1, read, running));
            assert(cache.count() <= 2 && cache.resident() <= 400 * MiB);
        }
        assert(bool(cache.lookup(keys[0], ids, handles[0])) == (policy == Retention::saved_time_per_byte));
        assert(bool(cache.lookup(keys[1], ids, handles[1])) == (policy != Retention::saved_time_per_byte));
        assert(cache.lookup(keys[2], ids, handles[2]));
        std::cout << "PASS bounded retention policy=" << int(policy) << " resident_B=" << cache.resident() << '\n';
    }
}
}  // namespace
int main() {
    layout();
    checkpoints();
    eviction();
}

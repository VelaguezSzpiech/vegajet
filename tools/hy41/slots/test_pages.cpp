// SPDX-License-Identifier: AGPL-3.0-only
#include "pages.hpp"
#include <cassert>
#include <future>
#include <iostream>
#include <numeric>
#include <random>
#include <string_view>

#ifdef NDEBUG
#error "The slot safety tests require assertions."
#endif

using namespace vegajet::hy41;
using namespace vegajet::hy41::slots;
using Select = Pages::Selection;

namespace {
template<class Fn>
void rejects(Fn fn) {
    try { fn(); }
    catch (const std::logic_error&) { return; }
    throw std::runtime_error("invalid input accepted");
}
Bytes fixture(size_t size, uint64_t seed) {
    Bytes b(size);
    for (size_t i = 0; i < size; i += 8) {
        seed = 6364136223846793005ull * seed + 1442695040888963407ull;
        std::memcpy(&b[i], &seed, std::min<size_t>(8, size - i));
    }
    return b;
}
// Independent decode of logical fields, without copy_lanes() or a floating conversion.
Bytes lane(Input rec, far::Format fmt, unsigned r) {
    Bytes b;
    for (uint32_t j = 0; j < kKvRank; ++j) {
        if (fmt == far::kFar8) b.push_back(rec[4 * j + r]);
        else {
            const unsigned lo = (rec[2 * j + r / 2] >> (4 * (r % 2))) & 15;
            const unsigned hi = (rec[1024 + j / 2] >> (4 * (j % 2) + r)) & 1;
            b.push_back(uint8_t(lo + 16 * hi));
        }
    }
    for (uint32_t j = 0; j < kRot; ++j) b.push_back(rec[(fmt == far::kFar8 ? 2048 : 1280) + 4 * j + r]);
    for (size_t j = rec.size() - 72; j < rec.size(); j += 8) {
        b.push_back(rec[j + 2 * r]);
        b.push_back(rec[j + 2 * r + 1]);
    }
    return b;
}
void lanes() {
    for (const auto f : {far::kFar5, far::kFar8}) {
        for (unsigned trial = 0; trial < 100; ++trial) {
            const Bytes a = fixture(far::record(f), trial), b = fixture(far::record(f), trial + 12345);
            for (unsigned lo = 0; lo < 4; ++lo)
                for (unsigned hi = lo + 1; hi <= 4; ++hi) {
                    Bytes c = a;
                    copy_lanes(c, b, f, lo, hi);
                    for (unsigned r = 0; r < 4; ++r)
                        assert(lane(c, f, r) == lane(r >= lo && r < hi ? b : a, f, r));
                }
            Bytes c = a;
            rejects([&] { copy_lanes(c, b, f, 1, 5); });
            rejects([&] { copy_lanes(c, b, far::kFar6, 0, 4); });
        }
    }
    std::cout << "PASS 8000 independent Q5/Q8 lane checks, including high bits and scales\n";
}
void ring() {
    Window ring;
    for (uint32_t i = 0; i < 2049; ++i) {
        const auto row = fixture(kCacheRowBytes, i);
        ring.append(row);
        const auto first = i + 1 - std::min(i + 1, kWindow);
        assert(std::ranges::equal(ring.at(first), fixture(kCacheRowBytes, first)));
        assert(std::ranges::equal(ring.at(i), row));
        if (first) rejects([&] { ring.at(first - 1); });
        rejects([&] { ring.at(i + 1); });
    }
    auto saved = ring;
    assert(!ring.rewind(1536) && ring.rewind(1537));
    ring.append(fixture(kCacheRowBytes, 42));
    assert(std::ranges::equal(ring.at(1537), fixture(kCacheRowBytes, 42)));
    assert(std::ranges::equal(saved.at(1537), fixture(kCacheRowBytes, 1537)));
    assert(!ring.rewind(1536));
    assert(ring.rewind(0));
    rejects([&] { ring.at(0); });
    std::cout << "PASS 512-token window, 1024-ring wrap, replay required beyond retained history\n";
}
void append(Pages& p, Handle h, uint32_t rows, const Bytes& b) {
    auto w = p.stage(h, rows, b);
    assert(w && p.publish(*w, w->required(), rows));
    assert(!p.publish(*w, w->required(), rows));
}
Bytes fetch(Pages& p, Handle h, uint32_t first, uint32_t n) {
    std::vector<Select> v;
    for (uint32_t i = 0; i < n; ++i) v.push_back({h, first + i});
    auto l = p.prepare(v, 0);
    return p.finish(l, l.fetch()).value();
}
void rollback() {
    unsigned cases = 0;
    for (uint32_t context : {262144u, kMaxContext})
        for (uint32_t page : {64, 128, 256})
            for (uint32_t residue = 0; residue < kPool; ++residue)
                for (uint32_t keep = 0; keep <= 4; ++keep) {
                    const auto fmt = format_for(context);
                    const auto rec = far::record(fmt);
                    const auto start = page - 4 + residue;
                    Pages p(3, context, page, 0, {8, 8, 8});
                    auto scope = std::make_shared<Identity>();
                    auto h = p.acquire(0, scope);
                    auto fork = p.acquire(1, scope);
                    auto other = p.acquire(2, std::make_shared<Identity>());
                    auto original = fixture(page / 4 * rec, 19);
                    original.resize(((start + 3) / 4) * rec);
                    append(p, h, start, original);
                    assert(!p.fork(h, other));
                    assert(p.fork(h, fork) && !p.fork(h, fork));
                    assert(p.used(0) == 1);
                    const auto before = fetch(p, fork, 0, (start + 3) / 4);
                    const auto next = fixture((residue ? 2 : 1) * rec, 20);
                    auto pending = p.stage(h, 4, next);
                    assert(pending && !p.publish(*pending, 0, keep));
                    assert(fetch(p, h, 0, (start + 3) / 4) == before);
                    auto conflict = p.stage(h, 4, next);
                    assert(conflict && p.publish(*pending, pending->required(), keep));
                    assert(!p.publish(*conflict, conflict->required(), keep));
                    assert(fetch(p, fork, 0, (start + 3) / 4) == before);
                    const auto end = start + keep;
                    const auto result = fetch(p, h, 0, (end + 3) / 4);
                    const Bytes zero(rec);
                    for (uint32_t i = page - 4; i < (end + 3) / 4 * 4; ++i) {
                        auto got = lane(Input(result).subspan(i / 4 * rec, rec), fmt, i % 4);
                        Input ref = i < start ? Input(original).subspan(i / 4 * rec, rec) :
                            i < end ? Input(next).subspan((i / 4 - start / 4) * rec, rec) : Input(zero);
                        assert(got == lane(ref, fmt, i % 4));
                    }
                    assert(p.release(h));
                    assert(fetch(p, fork, 0, (start + 3) / 4) == before);
                    ++cases;
                }
    std::cout << "PASS " << cases << " COW/rollback cases, all rejections and alignment residues\n";
}

void churn() {
    Pages p(3, 262144, 64, 0, {3, 1, 1});
    auto key = std::make_shared<Identity>();
    constexpr auto rec = far::record(far::kFar8);
    auto h = p.acquire(0, key);
    auto c = p.acquire(1, key);
    auto x = p.acquire(2, std::make_shared<Identity>());
    auto b = fixture(16 * rec, 22);
    append(p, h, 64, b);
    append(p, x, 64, fixture(b.size(), 23));
    assert(p.fork(h, c));
    {
        const std::vector<Select> q{{h, 12}, {x, 12}, {c, 12}, {h, 6}, {c, 6}};
        auto joined = p.prepare(q, 2), plain = p.prepare(q, 2, false);
        assert(joined.remote_bytes() == 3 * rec && plain.remote_bytes() == 5 * rec);
        const auto a = joined.fetch();
        assert(p.finish(joined, a) == p.finish(plain, plain.fetch()));
        assert(!p.finish(joined, plain.fetch()));
        auto first = p.prepare(std::vector<Select>{{h, 0}}, 0);
        auto second = p.prepare(std::vector<Select>{{x, 0}}, 0);
        assert(!p.finish(first, second.fetch()));
        assert(p.release(h) && !p.finish(joined, a) && p.release(c) && p.release(x));
        assert(p.used(0) == 2);  // two immutable physical records still in flight
    }
    for (unsigned i = 0; i < 1000; ++i) {
        assert(p.used(0) == 0 && p.used(1) == 0 && p.used(2) == 0);
        auto h1 = p.acquire(0, key);
        append(p, h1, 64, b);
        auto l = p.prepare(std::vector<Select>{{h1, 12}}, 0);
        auto pending = p.stage(h1, 64, b);
        assert(pending);
        auto task = std::async(std::launch::async, [l] { return l.fetch(); });
        assert(p.release(h1));
        auto h2 = p.acquire(0, key);
        assert(h1 != h2 && !p.live(h1) && !p.release(h1));
        append(p, h2, 64, b);
        assert(!p.finish(l, task.get()));
        assert(!p.publish(*pending, pending->required(), 64));
        assert(p.rows(h2) == 64 && p.release(h2));
        rejects([&] { p.stage(h1, 1, Bytes(rec)); });
    }
    for (unsigned r = 0; r < 3; ++r) assert(p.used(r) == 0);
    std::cout << "PASS 1000 asynchronous read/cancel/reuse cycles, cross-slot isolation, coalescing\n";
}
void pressure() {
    constexpr auto rec = far::record(far::kFar8);
    auto b = fixture(16 * rec, 14);
    auto key = std::make_shared<Identity>();
    Pages strict(1, 262144, 64, 0, {1, 0, 2});
    auto h = strict.acquire(0, key);
    append(strict, h, 64, b);
    assert(!strict.stage(h, 64, b));
    assert(strict.rows(h) == 64 && strict.used(1) == 0 && fetch(strict, h, 0, 16) == b);
    Pages dynamic(1, 262144, 64, 0, {1, 0, 2}, true);
    auto d = dynamic.acquire(0, key);
    assert(!dynamic.live(h) && !strict.live(d));
    for (unsigned i = 0; i < 3; ++i) append(dynamic, d, 64, b);
    assert(!dynamic.stage(d, 64, b) && dynamic.used(0) == 1 && dynamic.used(2) == 2);
    for (unsigned i = 0; i < 3; ++i) assert(fetch(dynamic, d, 16 * i, 16) == b);
    Pages mirrored(1, 262144, 64, 64, {1, 1, 0});
    auto m = mirrored.acquire(0, key);
    assert(!mirrored.stage(m, 64, b));
    assert(mirrored.used(0) == 0 && mirrored.used(1) == 0);
    Pages crossed(1, 262144, 64, 0, {2, 0, 1});
    auto z = crossed.acquire(0, key);
    append(crossed, z, 63, b);
    assert(!crossed.stage(z, 2, Bytes(2 * rec)) && crossed.used(0) == 1);
    assert(crossed.rows(z) == 63);
    std::cout << "PASS skewed rank budgets, replicated and cross-page exhaustion, reclaim\n";
}
void full(uint32_t c, uint32_t page, uint32_t hot) {
    const auto rec = far::record(format_for(c));
    const auto n = far::pools(c), per = page / kPool;
    const auto count = hot / page + (n - hot / 4 + 3 * per - 1) / (3 * per);
    Pages p(1, c, page, hot, {count, count, count});
    auto h = p.acquire(0, std::make_shared<Identity>());
    // Store every page of one sparse layer, including the final legal position.
    for (uint32_t pool = 0; pool < n; pool += per)
        append(p, h, page, fixture(rec * per, 1229 + pool));
    assert(p.rows(h) == c - kTopPositions);
    rejects([&] { p.stage(h, 1, Bytes(rec)); });
    rejects([&] { fetch(p, h, n, 1); });
    std::mt19937 rng(1229);
    size_t gathered = 0, remote = 0;
    // Shuffle batches of pages and the order of records inside each page.
    // The full reference is regenerated by logical index to bound host memory.
    std::vector<uint32_t> ids(n / per);
    std::iota(ids.begin(), ids.end(), 0);
    std::shuffle(ids.begin(), ids.end(), rng);
    std::vector<uint32_t> order(per);
    std::iota(order.begin(), order.end(), 0);
    for (uint32_t i = 0; i < ids.size();) {
        std::vector<Select> batch;
        Bytes expected;
        const auto rank = (i / (kTopPools / per)) % kCards;
        size_t traffic = 0;
        while (i < ids.size() && batch.size() + per <= kTopPools) {
            const auto first = ids[i++] * per;
            const auto b = fixture(per * rec, 1229 + first);
            std::shuffle(order.begin(), order.end(), rng);
            for (const auto v : order) {
                batch.push_back({h, first + v});
                const auto where = locate(first + v, per, hot / 4);
                assert(where.local_pool < count * per);
                if (where.owner != kCards && where.owner != rank) traffic += rec;
                expected.insert(expected.end(), b.begin() + v * rec, b.begin() + (v + 1) * rec);
            }
        }
        auto lease = p.prepare(batch, rank);
        assert(lease.remote_bytes() == traffic);
        auto result = p.finish(lease, lease.fetch());
        assert(result && *result == expected);
        gathered += expected.size();
        remote += traffic;
    }
    assert(gathered == size_t(n) * rec);
    assert(p.release(h));
    for (unsigned r = 0; r < 3; ++r) assert(!p.used(r));
    std::cout << "PASS layer context=" << c << " page=" << page << " mirrored_far=" << hot
              << " gathered_B=" << gathered << " remote_logical_B=" << remote << '\n' << std::flush;
}
}  // namespace
int main(int argc, char** argv) {
    lanes();
    ring();
    rollback();
    pressure();
    churn();
    if (argc == 2 && std::string_view(argv[1]) == "--full")
        for (uint32_t c : {262144u, 524288u, kMaxContext})
            for (uint32_t page : {64, 128, 256})
                for (uint32_t hot : {0, 32768}) full(c, page, hot);
}

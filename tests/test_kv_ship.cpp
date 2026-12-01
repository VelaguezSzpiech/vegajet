// SPDX-License-Identifier: AGPL-3.0-only
// core/kv_ship: the 48 B manifest (layout, validation, CRC), page shipping over the VJ-311 framed link, and the
// decode-node import into a radix cache. Covered: byte-exact page transfer over the real loopback link, a corrupted
// manifest and a corrupted payload page (both rejected, nothing imported), a suffix-only shipment placed behind an
// already resident prefix (fewer bytes, zero extra blocks), an untrusted-gap rejection, an idempotent re-ship, and
// backpressure on a full outbound ring (Busy is retried; a peer that never drains ends in a Timeout).
#include "core/kv_ship.hpp"
#include "tests/test_common.hpp"

#include <chrono>
#include <cstdio>
#include <cstring>
#include <deque>
#include <string>
#include <thread>
#include <vector>

using namespace vegajet;
using namespace vegajet::kvship;
namespace pp = vegajet::transport::pp;

namespace {

constexpr uint32_t kLayers = 2;
constexpr uint32_t kBlockTokens = 4;
constexpr uint32_t kPromptTokens = 40; // 10 pages
constexpr uint32_t kPrefixTokens = 32; // 8 pages, the reusable system prompt
constexpr uint32_t kSuffixTokens = 24; // second request: 32 shared + 24 new = 56 tokens

Geometry geometry() {
    Geometry g;
    g.block_tokens = kBlockTokens;
    g.n_kv_heads = 2;
    g.head_dim_k = 4;
    g.head_dim_v = 4;
    return g;
}

uint64_t page_bytes() { return geometry().page_bytes(0, kLayers - 1, kv::KvTier::F16); }

void fill_page(uint8_t* page, uint32_t first_token, uint64_t bytes_per_token) {
    for (uint32_t t = 0; t < kBlockTokens; ++t) {
        for (uint64_t i = 0; i < bytes_per_token; ++i) {
            const uint64_t h = 0x9E3779B97F4A7C15ull * (first_token + t + 1) + i * 0x100000001B3ull;
            page[t * bytes_per_token + i] = static_cast<uint8_t>(h >> 33);
        }
    }
}

Header make_header(uint64_t request_id, uint32_t token_first, uint32_t n_pages) {
    Header h;
    h.request_id = request_id;
    h.layer_first = 0;
    h.layer_last = kLayers - 1;
    h.token_first = token_first;
    h.token_count = n_pages * kBlockTokens;
    h.dtype = static_cast<uint32_t>(kv::KvTier::F16);
    h.page_size = static_cast<uint32_t>(page_bytes());
    h.n_pages = n_pages;
    return h;
}

std::vector<uint32_t> pages(uint32_t n, uint32_t first = 0) {
    std::vector<uint32_t> v(n);
    for (uint32_t i = 0; i < n; ++i) v[i] = first + i;
    return v;
}

std::vector<int32_t> prompt(uint32_t n, int32_t start = 1000) {
    std::vector<int32_t> v(n);
    for (uint32_t i = 0; i < n; ++i) v[i] = start + static_cast<int32_t>(i);
    return v;
}

// In-memory Link: frames go straight to the peer's inbound queue, so a test can corrupt a byte the wire CRC would
// otherwise cover (the real link rejects that earlier, which is its own test below).
struct FakeLink final : pp::Link {
    std::deque<pp::Frame> in, out;
    transport::Kind kind() const override { return transport::Kind::Loopback; }
    size_t rank_count() const override { return 2; }
    transport::Capabilities capabilities(int32_t, int32_t) const override { return {}; }
    transport::Submission submit(const transport::Operation&) override { return {{1, 1}, {}}; }
    transport::WaitStatus wait(transport::Ticket, transport::Timeout) override { return {}; }
    transport::Submission send(pp::Frame f) override {
        out.push_back(std::move(f));
        return {{static_cast<uint64_t>(out.size()), 1}, {}};
    }
    transport::WaitStatus poll(pp::Frame& f, transport::Timeout) override {
        if (in.empty()) return {transport::Completion::Pending, {status::ErrorCode::Timeout, "no inbound frame"}};
        f = std::move(in.front());
        in.pop_front();
        return {transport::Completion::Complete, {}};
    }
    pp::LinkStats stats() const override { return {}; }
    uint32_t stage() const override { return 0; }
    bool connected() const override { return true; }
    status::Error register_buffer(uint64_t, void*, uint64_t, transport::DType) override { return {}; }
    void corrupt_next_frame_for_test() override {}
};

// Moves the sender's outbound frames to the receiver, optionally touching one byte of one payload.
void deliver(FakeLink& a, FakeLink& b, int corrupt_frame = -1, size_t corrupt_at = 0) {
    for (size_t i = 0; i < a.out.size(); ++i) {
        pp::Frame f = std::move(a.out[i]);
        if (static_cast<int>(i) == corrupt_frame && corrupt_at < f.payload.size()) f.payload[corrupt_at] ^= 0x5a;
        b.in.push_back(std::move(f));
    }
    a.out.clear();
}

struct DecodeNode {
    prefix::BlockPool pool;
    prefix::RadixCache cache;
    PageStore store;
    explicit DecodeNode(uint32_t pages) : pool(pages), cache(pool, kBlockTokens, 0, false), store(pages, page_bytes()) {}
};

} // namespace

int main() {
    // ---- manifest: exactly 48 B, fields at the offsets the wire assumes
    {
        Header h;
        VJ_CHECK(sizeof(Header) == 48);
        VJ_CHECK(offsetof(Header, magic) == 0 && offsetof(Header, version) == 4 && offsetof(Header, flags) == 6);
        VJ_CHECK(offsetof(Header, request_id) == 8);
        VJ_CHECK(offsetof(Header, layer_first) == 16 && offsetof(Header, layer_last) == 20);
        VJ_CHECK(offsetof(Header, token_first) == 24 && offsetof(Header, token_count) == 28);
        VJ_CHECK(offsetof(Header, dtype) == 32 && offsetof(Header, page_size) == 36);
        VJ_CHECK(offsetof(Header, n_pages) == 40 && offsetof(Header, checksum) == 44);
        VJ_CHECK(h.magic == 0x534B4A56u && h.version == 1);
    }
    // ---- CRC-32C: the standard check value, and agreement with the transport's own implementation
    {
        VJ_CHECK(crc32c(0, "123456789", 9) == 0xE3069283u);
        std::vector<uint8_t> big(4096);
        for (size_t i = 0; i < big.size(); ++i) big[i] = static_cast<uint8_t>(i * 37);
        VJ_CHECK(crc32c(0, big.data(), big.size()) == pp::crc32c(big.data(), big.size()));
        // Incremental use (one page at a time) equals the one-shot value over the concatenation.
        const uint32_t inc = crc32c(crc32c(0, big.data(), 1000), big.data() + 1000, big.size() - 1000);
        VJ_CHECK(inc == crc32c(0, big.data(), big.size()));
    }
    // ---- geometry: pages carry block_tokens x layers x heads x (k+v) elements in the tier's format
    {
        VJ_CHECK(page_bytes() == kBlockTokens * kLayers * 2 * 8 * 2); // F16 = 2 B/element
        VJ_CHECK(geometry().page_bytes(0, 0, kv::KvTier::F16) == kBlockTokens * 2 * 8 * 2);
        VJ_CHECK(geometry().page_bytes(1, 0, kv::KvTier::F16) == 0); // inverted range
    }
    // ---- manifest validation: every field that decides the layout is checked before any page is copied
    {
        const Geometry geo = geometry();
        std::string err;
        const Header h = make_header(7, 12, 3);
        VJ_CHECK(validate(h, geo, kv::KvTier::F16, h.page_size, &err) == Reason::Ok);
        Header bad = h;
        bad.magic = 0xdeadbeef;
        VJ_CHECK(validate(bad, geo, kv::KvTier::F16, 0, &err) == Reason::BadMagic);
        bad = h;
        bad.version = 2;
        VJ_CHECK(validate(bad, geo, kv::KvTier::F16, 0, &err) == Reason::BadVersion);
        bad = h;
        bad.layer_last = 0;
        bad.layer_first = 1;
        VJ_CHECK(validate(bad, geo, kv::KvTier::F16, 0, &err) == Reason::BadRange);
        bad = h;
        bad.dtype = static_cast<uint32_t>(kv::KvTier::Q8_0);
        VJ_CHECK(validate(bad, geo, kv::KvTier::F16, 0, &err) == Reason::BadLayout);
        VJ_CHECK(validate(h, geo, kv::KvTier::Q8_0, 0, &err) == Reason::BadLayout);
        bad = h;
        bad.page_size += 1;
        VJ_CHECK(validate(bad, geo, kv::KvTier::F16, 0, &err) == Reason::BadLayout);
        bad = h;
        bad.token_count = 11; // not 3 pages of 4
        VJ_CHECK(validate(bad, geo, kv::KvTier::F16, 0, &err) == Reason::BadRange);
        bad = h;
        bad.n_pages = 0;
        VJ_CHECK(validate(bad, geo, kv::KvTier::F16, 0, &err) == Reason::BadRange);
        VJ_CHECK(validate(h, geo, kv::KvTier::F16, h.page_size - 1, &err) == Reason::Truncated);
        VJ_CHECK(validate(h, geo, kv::KvTier::F16, h.page_size + 1, &err) == Reason::TooLarge);
        // A layout whose page cannot fit one frame is refused up front.
        Geometry huge = geo;
        huge.block_tokens = 4096;
        huge.n_kv_heads = 64;
        huge.head_dim_k = 128;
        huge.head_dim_v = 128;
        const uint64_t huge_page = huge.page_bytes(0, 0, kv::KvTier::F16);
        VJ_CHECK(huge_page > pp::kMaxFrameBytes);
        Header big = h;
        big.layer_last = 0;
        big.page_size = static_cast<uint32_t>(huge_page);
        big.token_count = big.n_pages * huge.block_tokens;
        VJ_CHECK(validate(big, huge, kv::KvTier::F16, 0, &err) == Reason::TooLarge);
        VJ_CHECK(std::strcmp(reason_name(Reason::BadChecksum), "bad checksum") == 0);
    }
    // ---- payload round trip; a truncated payload is refused, a flipped page byte breaks the manifest CRC
    {
        const Geometry geo = geometry();
        std::vector<uint8_t> page(static_cast<size_t>(page_bytes()));
        fill_page(page.data(), 8, page_bytes() / kBlockTokens);
        Header h = make_header(3, 8, 1);
        h.checksum = crc32c(0, page.data(), page.size());
        const std::vector<uint8_t> payload = encode_payload(h, page.data(), static_cast<uint32_t>(page.size()));
        VJ_CHECK(payload.size() == 48 + page.size());
        Header got;
        const uint8_t* page_out = nullptr;
        std::string err;
        VJ_CHECK(parse_payload(payload.data(), payload.size(), geo, kv::KvTier::F16, got, &page_out, &err) ==
                 Reason::Ok);
        VJ_CHECK(got.request_id == 3 && got.token_first == 8 && got.checksum == h.checksum);
        VJ_CHECK(std::memcmp(page_out, page.data(), page.size()) == 0);
        std::vector<uint8_t> corrupt(payload);
        corrupt[48 + 5] ^= 0xff;
        VJ_CHECK(crc32c(0, corrupt.data() + 48, page.size()) != h.checksum);
        VJ_CHECK(parse_payload(payload.data(), payload.size() - 3, geo, kv::KvTier::F16, got, &page_out, &err) ==
                 Reason::Truncated);
        VJ_CHECK(parse_payload(payload.data(), 20, geo, kv::KvTier::F16, got, &page_out, &err) == Reason::Truncated);
    }
    // ---- ship/receive over the real loopback link: the decode node holds the exact pages, byte for byte
    {
        pp::LoopbackConfig ca;
        ca.stage = 0;
        ca.peer_stage = 1;
        ca.ring_frames = 8;
        pp::LoopbackConfig cb = ca;
        cb.stage = 1;
        cb.peer_stage = 0;
        auto pair = pp::make_loopback_pair(ca, cb);

        const uint64_t pb = page_bytes();
        const uint32_t n_pages = kPromptTokens / kBlockTokens;
        PageStore src(n_pages, pb);
        for (uint32_t i = 0; i < n_pages; ++i) fill_page(src.page(i), i * kBlockTokens, pb / kBlockTokens);

        DecodeNode node(16);
        const auto toks = prompt(kPromptTokens);
        Header hdr = make_header(11, 0, n_pages);
        ShipStats stats;
        std::string err;
        VJ_CHECK(ship(*pair.first, src, pages(hdr.n_pages), hdr, 5000, &stats, &err));
        VJ_CHECK(stats.pages == n_pages && stats.bytes == uint64_t{n_pages} * pb);
        VJ_CHECK(hdr.checksum != 0);

        Header got;
        std::vector<prefix::BlockId> blocks;
        const bool got1 = receive(*pair.second, geometry(), kv::KvTier::F16, node.pool, node.cache, node.store,
                                  toks.data(), kPromptTokens, 5000, &got, &blocks, &err);
        if (!got1) std::fprintf(stderr, "receive failed: %s\n", err.c_str());
        VJ_CHECK(got1);
        VJ_CHECK(got.request_id == 11 && got.token_count == kPromptTokens);
        VJ_CHECK(blocks.size() == n_pages);
        for (uint32_t i = 0; i < n_pages; ++i)
            VJ_CHECK(std::memcmp(src.page(i), node.store.page(static_cast<uint32_t>(blocks[i])), pb) == 0);
        // The radix cache now serves the whole prefix.
        auto m = node.cache.match(toks.data(), kPromptTokens);
        VJ_CHECK(m.tokens == kPromptTokens && m.blocks == blocks);
        node.cache.release(m);
        VJ_CHECK(node.cache.check_invariants());

        // ---- a second request with the same prefix ships only its suffix and allocates only suffix blocks
        auto toks2 = prompt(kPrefixTokens); // same system prompt, different tail
        const auto tail = prompt(kSuffixTokens, 5000);
        toks2.insert(toks2.end(), tail.begin(), tail.end());
        const uint32_t first_page = kPrefixTokens / kBlockTokens;
        const uint32_t suffix_pages = kSuffixTokens / kBlockTokens;
        PageStore src2(suffix_pages, pb);
        for (uint32_t i = 0; i < suffix_pages; ++i)
            fill_page(src2.page(i), kPrefixTokens + i * kBlockTokens, pb / kBlockTokens);
        Header hdr2 = make_header(12, kPrefixTokens, suffix_pages);
        ShipStats stats2;
        VJ_CHECK(ship(*pair.first, src2, pages(hdr2.n_pages), hdr2, 5000, &stats2, &err));
        VJ_CHECK(stats2.pages == suffix_pages && stats2.bytes == uint64_t{suffix_pages} * pb);
        VJ_CHECK(stats2.bytes < stats.bytes);
        const uint32_t free_before = node.pool.free_count();
        Header got2;
        std::vector<prefix::BlockId> blocks2;
        const bool got2ok = receive(*pair.second, geometry(), kv::KvTier::F16, node.pool, node.cache, node.store,
                                    toks2.data(), static_cast<uint32_t>(toks2.size()), 5000, &got2, &blocks2, &err);
        if (!got2ok) std::fprintf(stderr, "suffix receive failed: %s\n", err.c_str());
        VJ_CHECK(got2ok);
        VJ_CHECK(blocks2.size() == (kPrefixTokens + kSuffixTokens) / kBlockTokens);
        VJ_CHECK(node.pool.free_count() + suffix_pages == free_before); // the prefix blocks were reused
        for (uint32_t i = 0; i < first_page; ++i) VJ_CHECK(blocks2[i] == blocks[i]);
        for (uint32_t i = 0; i < suffix_pages; ++i)
            VJ_CHECK(std::memcmp(src2.page(i), node.store.page(static_cast<uint32_t>(blocks2[first_page + i])), pb) ==
                     0);

        // Re-shipping the whole prefix again changes nothing (idempotent) and allocates nothing.
        const uint32_t free_before_again = node.pool.free_count();
        PageStore again(n_pages, pb);
        for (uint32_t i = 0; i < n_pages; ++i) fill_page(again.page(i), i * kBlockTokens, pb / kBlockTokens);
        Header hdr3 = make_header(11, 0, n_pages);
        VJ_CHECK(ship(*pair.first, again, pages(hdr3.n_pages), hdr3, 5000, nullptr, &err));
        VJ_CHECK(receive(*pair.second, geometry(), kv::KvTier::F16, node.pool, node.cache, node.store, toks.data(),
                         kPromptTokens, 5000, &got, &blocks, &err));
        VJ_CHECK(node.pool.free_count() == free_before_again);
        VJ_CHECK(node.cache.check_invariants());
    }
    // ---- FakeLink: a corrupted page byte is caught by the manifest CRC and nothing is imported
    {
        FakeLink a, b;
        const uint64_t pb = page_bytes();
        PageStore src(2, pb);
        for (uint32_t i = 0; i < 2; ++i) fill_page(src.page(i), i * kBlockTokens, pb / kBlockTokens);
        Header hdr = make_header(21, 0, 2);
        std::string err;
        VJ_CHECK(ship(a, src, pages(hdr.n_pages), hdr, 1000, nullptr, &err));
        deliver(a, b, 1, 48 + 3); // second frame, first page byte
        DecodeNode node(8);
        const auto toks = prompt(8);
        Header got;
        std::vector<prefix::BlockId> blocks;
        VJ_CHECK(!receive(b, geometry(), kv::KvTier::F16, node.pool, node.cache, node.store, toks.data(), 8, 1000,
                          &got, &blocks, &err));
        VJ_CHECK(err.find(reason_name(Reason::BadChecksum)) == 0);
        VJ_CHECK(node.pool.free_count() == node.pool.capacity() && node.cache.stats().inserted_blocks == 0);
    }
    // ---- FakeLink: a corrupted manifest is refused before allocation; a gap behind the resident prefix too
    {
        FakeLink a, b;
        const uint64_t pb = page_bytes();
        PageStore src(1, pb);
        fill_page(src.page(0), 0, pb / kBlockTokens);
        Header hdr = make_header(31, 0, 1);
        std::string err;
        VJ_CHECK(ship(a, src, pages(hdr.n_pages), hdr, 1000, nullptr, &err));
        deliver(a, b);
        b.in.front().payload[0] ^= 0x01; // magic
        DecodeNode node(8);
        const auto toks = prompt(4);
        Header got;
        std::vector<prefix::BlockId> blocks;
        VJ_CHECK(!receive(b, geometry(), kv::KvTier::F16, node.pool, node.cache, node.store, toks.data(), 4, 1000,
                          &got, &blocks, &err));
        if (err.find(reason_name(Reason::BadMagic)) != 0) std::fprintf(stderr, "magic case err=%s\n", err.c_str());
        VJ_CHECK(err.find(reason_name(Reason::BadMagic)) == 0);
        VJ_CHECK(node.pool.free_count() == 8);

        // A shipment that starts at token 8 while nothing is resident: a gap, refused, not partially imported.
        Header gap = make_header(32, 8, 1);
        PageStore s2(1, pb);
        fill_page(s2.page(0), 8, pb / kBlockTokens);
        VJ_CHECK(ship(a, s2, pages(gap.n_pages), gap, 1000, nullptr, &err));
        deliver(a, b);
        const auto long_toks = prompt(12);
        VJ_CHECK(!receive(b, geometry(), kv::KvTier::F16, node.pool, node.cache, node.store, long_toks.data(), 12,
                          1000, &got, &blocks, &err));
        VJ_CHECK(err.find(reason_name(Reason::BadRange)) == 0);
        VJ_CHECK(node.pool.free_count() == 8 && node.cache.stats().inserted_blocks == 0);
    }
    // ---- backpressure: a full outbound ring reports Busy; ship retries and times out when nobody drains
    {
        const uint64_t pb = page_bytes();
        PageStore src(6, pb);
        for (uint32_t i = 0; i < 6; ++i) fill_page(src.page(i), i * kBlockTokens, pb / kBlockTokens);
        struct BusyLink final : pp::Link {
            uint32_t accepted = 0;
            transport::Kind kind() const override { return transport::Kind::Loopback; }
            size_t rank_count() const override { return 2; }
            transport::Capabilities capabilities(int32_t, int32_t) const override { return {}; }
            transport::Submission submit(const transport::Operation&) override { return {{1, 1}, {}}; }
            transport::WaitStatus wait(transport::Ticket, transport::Timeout) override { return {}; }
            transport::Submission send(pp::Frame) override {
                if (accepted >= 2) return {{}, {status::ErrorCode::Busy, "outbound ring is full"}};
                ++accepted;
                return {{accepted, 1}, {}};
            }
            transport::WaitStatus poll(pp::Frame&, transport::Timeout) override { return {}; }
            pp::LinkStats stats() const override { return {}; }
            uint32_t stage() const override { return 0; }
            bool connected() const override { return true; }
            status::Error register_buffer(uint64_t, void*, uint64_t, transport::DType) override { return {}; }
            void corrupt_next_frame_for_test() override {}
        } busy;
        Header hdr = make_header(41, 0, 6);
        std::string err;
        ShipStats stats;
        VJ_CHECK(!ship(busy, src, pages(hdr.n_pages), hdr, 40, &stats, &err));
        VJ_CHECK(err.find(reason_name(Reason::Timeout)) == 0);
        VJ_CHECK(busy.accepted == 2);
        VJ_CHECK(stats.pages == 0); // nothing counted: the shipment never completed

        // With a receiver draining a 2-frame ring, the same shipment goes through and retries Busy in between.
        pp::LoopbackConfig ca;
        ca.ring_frames = 2;
        pp::LoopbackConfig cb = ca;
        cb.stage = 1;
        cb.peer_stage = 0;
        auto pair = pp::make_loopback_pair(ca, cb);
        std::vector<pp::Frame> got;
        std::thread drain([&] {
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
            while (got.size() < 6 && std::chrono::steady_clock::now() < deadline) {
                pp::Frame f;
                if (pair.second->poll(f, std::chrono::microseconds(500)).completion == transport::Completion::Complete)
                    got.push_back(std::move(f));
            }
        });
        ShipStats stats2;
        VJ_CHECK(ship(*pair.first, src, pages(hdr.n_pages), hdr, 5000, &stats2, &err));
        drain.join();
        VJ_CHECK(stats2.pages == 6 && got.size() == 6);
        VJ_CHECK(stats2.busy_retries > 0); // a 2-frame ring cannot hold 6 frames: Busy was retried
    }
    // ---- receive refuses a page store that cannot address the pool
    {
        FakeLink a, b;
        const uint64_t pb = page_bytes();
        PageStore src(1, pb);
        fill_page(src.page(0), 0, pb / kBlockTokens);
        Header hdr = make_header(51, 0, 1);
        std::string err;
        VJ_CHECK(ship(a, src, pages(hdr.n_pages), hdr, 1000, nullptr, &err));
        deliver(a, b);
        prefix::BlockPool pool(8);
        prefix::RadixCache cache(pool, kBlockTokens, 0, false);
        PageStore small(4, pb); // smaller than the pool: block ids 4..7 have no page
        const auto toks = prompt(4);
        Header got;
        std::vector<prefix::BlockId> blocks;
        VJ_CHECK(!receive(b, geometry(), kv::KvTier::F16, pool, cache, small, toks.data(), 4, 1000, &got, &blocks,
                          &err));
        VJ_CHECK(err.find(reason_name(Reason::BadLayout)) == 0);
        VJ_CHECK(pool.free_count() == 8);
    }
    std::printf("test_kv_ship: ok (manifest 48 B, crc, validate, ship/receive, reuse, corruption, backpressure)\n");
    return 0;
}

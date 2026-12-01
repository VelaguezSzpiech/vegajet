// SPDX-License-Identifier: AGPL-3.0-only
#include "core/kv_ship.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <thread>

namespace vegajet::kvship {
namespace {

using Clock = transport::pp::Clock;

constexpr std::chrono::milliseconds kPollSlice{10};
constexpr std::chrono::milliseconds kBusyBackoff{1};

struct Polled {
    bool ok = false;
    Reason why = Reason::Timeout;
    std::string err;
};

Polled poll_frame(transport::pp::Link& link, transport::pp::Frame& out, Clock::time_point deadline) {
    for (;;) {
        const auto left = std::chrono::duration_cast<transport::Timeout>(deadline - Clock::now());
        if (left.count() <= 0) return {false, Reason::Timeout, "no frame before the deadline"};
        const auto slice = std::min(left, std::chrono::duration_cast<transport::Timeout>(kPollSlice));
        const transport::WaitStatus st = link.poll(out, slice);
        if (st.completion == transport::Completion::Complete) return {true, Reason::Ok, {}};
        if (st.completion == transport::Completion::Failed)
            return {false, Reason::Transport, st.error.message.empty() ? "link failed" : st.error.message};
    }
}

// Discards up to `count` frames (a rejected shipment must not leave the peer's ring full).
void drain(transport::pp::Link& link, uint32_t count, Clock::time_point deadline) {
    for (uint32_t i = 0; i < count; ++i) {
        transport::pp::Frame f;
        if (!poll_frame(link, f, deadline).ok) return;
    }
}

transport::DType wire_dtype(kv::KvTier tier) {
    switch (tier) {
        case kv::KvTier::F16: return transport::DType::F16;
        case kv::KvTier::Q8_0: return transport::DType::Q8_0;
        case kv::KvTier::Q4_0: return transport::DType::Q4_0;
        case kv::KvTier::TQ3: return transport::DType::U8; // packed 14/32 B per element, no wire code
    }
    return transport::DType::U8;
}

void write_header(uint8_t* out, const Header& h) {
    std::memcpy(out, &h, kHeaderBytes); // trivially copyable, little-endian host (the pp wire is LE too)
}

} // namespace

uint64_t Geometry::page_bytes(uint32_t layer_first, uint32_t layer_last, kv::KvTier tier) const {
    if (layer_last < layer_first || block_tokens == 0) return 0;
    const double elems = static_cast<double>(block_tokens) * (layer_last - layer_first + 1) * n_kv_heads *
                         (head_dim_k + head_dim_v);
    return static_cast<uint64_t>(std::ceil(elems * kv::tier_bytes_per_elem(tier)));
}

PageStore::PageStore(uint32_t n_pages, uint64_t page_bytes)
    : page_bytes_(page_bytes), bytes_(static_cast<size_t>(n_pages) * page_bytes, 0) {}

uint8_t* PageStore::page(uint32_t p) {
    if (p >= n_pages()) return nullptr;
    return bytes_.data() + static_cast<size_t>(p) * page_bytes_;
}

const uint8_t* PageStore::page(uint32_t p) const {
    if (p >= n_pages()) return nullptr;
    return bytes_.data() + static_cast<size_t>(p) * page_bytes_;
}

const char* reason_name(Reason r) {
    switch (r) {
        case Reason::Ok: return "ok";
        case Reason::BadMagic: return "bad magic";
        case Reason::BadVersion: return "bad version";
        case Reason::BadLayout: return "layout mismatch";
        case Reason::BadRange: return "bad range";
        case Reason::BadChecksum: return "bad checksum";
        case Reason::Truncated: return "truncated";
        case Reason::TooLarge: return "too large";
        case Reason::NoBlocks: return "no free pages";
        case Reason::Transport: return "transport error";
        case Reason::Timeout: return "timeout";
    }
    return "unknown";
}

uint32_t crc32c(uint32_t seed, const void* data, size_t bytes) {
    uint32_t c = ~seed;
    const auto* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < bytes; ++i) {
        c ^= p[i];
        for (int k = 0; k < 8; ++k) c = (c >> 1) ^ (0x82F63B78u & (0u - (c & 1u)));
    }
    return ~c;
}

Reason validate(const Header& h, const Geometry& geo, kv::KvTier tier, uint64_t frame_bytes, std::string* err) {
    auto bad = [&](Reason r, const std::string& m) {
        if (err) *err = std::string(reason_name(r)) + ": " + m;
        return r;
    };
    if (h.magic != kMagic) return bad(Reason::BadMagic, "manifest magic is not VJKS");
    if (h.version != kVersion) return bad(Reason::BadVersion, "manifest version " + std::to_string(h.version));
    if (h.layer_last < h.layer_first) return bad(Reason::BadRange, "layer range is inverted");
    if (h.n_pages == 0 || h.token_count == 0) return bad(Reason::BadRange, "empty shipment");
    if (h.dtype != static_cast<uint32_t>(tier))
        return bad(Reason::BadLayout, "shipped kv tier " + std::to_string(h.dtype) + ", this node decodes in " +
                                          std::to_string(static_cast<uint32_t>(tier)));
    const uint64_t want_page = geo.page_bytes(h.layer_first, h.layer_last, tier);
    if (h.page_size == 0 || h.page_size != want_page)
        return bad(Reason::BadLayout, "page size " + std::to_string(h.page_size) + ", this node expects " +
                                          std::to_string(want_page));
    if (h.page_size > transport::pp::kMaxFrameBytes)
        return bad(Reason::TooLarge, "page of " + std::to_string(h.page_size) + " B exceeds the frame limit");
    if (h.token_count != h.n_pages * geo.block_tokens)
        return bad(Reason::BadRange, std::to_string(h.token_count) + " tokens do not fill " +
                                         std::to_string(h.n_pages) + " pages of " + std::to_string(geo.block_tokens));
    if (frame_bytes != h.page_size)
        return bad(frame_bytes < h.page_size ? Reason::Truncated : Reason::TooLarge,
                   "frame carries " + std::to_string(frame_bytes) + " B of payload, one page is " +
                       std::to_string(h.page_size));
    return Reason::Ok;
}

std::vector<uint8_t> encode_payload(const Header& h, const uint8_t* page, uint32_t page_bytes) {
    std::vector<uint8_t> out(kHeaderBytes + page_bytes, 0);
    write_header(out.data(), h);
    if (page && page_bytes) std::memcpy(out.data() + kHeaderBytes, page, page_bytes);
    return out;
}

Reason parse_payload(const uint8_t* data, size_t bytes, const Geometry& geo, kv::KvTier tier, Header& h,
                     const uint8_t** page, std::string* err) {
    if (bytes < kHeaderBytes) {
        if (err) *err = "payload shorter than the 48 B manifest";
        return Reason::Truncated;
    }
    std::memcpy(&h, data, kHeaderBytes);
    const Reason r = validate(h, geo, tier, bytes - kHeaderBytes, err);
    if (r != Reason::Ok) return r;
    if (page) *page = data + kHeaderBytes;
    return Reason::Ok;
}

bool ship(transport::pp::Link& link, const PageStore& src, const std::vector<uint32_t>& pages, Header& hdr,
          uint32_t timeout_ms, ShipStats* stats, std::string* err) {
    auto fail = [&](Reason r, const std::string& m) {
        if (err) *err = std::string(reason_name(r)) + ": " + m;
        return false;
    };
    if (hdr.n_pages == 0) return fail(Reason::BadRange, "nothing to ship");
    if (pages.size() != hdr.n_pages)
        return fail(Reason::BadRange, std::to_string(pages.size()) + " pages listed, the manifest announces " +
                                          std::to_string(hdr.n_pages));
    for (uint32_t p : pages)
        if (p >= src.n_pages())
            return fail(Reason::BadRange, "page " + std::to_string(p) + " is outside the source store of " +
                                              std::to_string(src.n_pages()));
    if (hdr.page_size != src.page_bytes())
        return fail(Reason::BadLayout, "manifest page size does not match the source pages");
    if (hdr.page_size > transport::pp::kMaxFrameBytes) return fail(Reason::TooLarge, "page exceeds the frame limit");

    uint32_t sum = 0;
    for (uint32_t p : pages) sum = crc32c(sum, src.page(p), hdr.page_size);
    hdr.magic = kMagic;
    hdr.version = kVersion;
    hdr.checksum = sum;

    const auto tier = static_cast<kv::KvTier>(hdr.dtype);
    const auto deadline = Clock::now() + std::chrono::milliseconds(timeout_ms);
    uint64_t retries = 0;
    for (uint32_t i = 0; i < hdr.n_pages; ++i) {
        const uint32_t page_bytes = hdr.page_size;
        for (;;) {
            transport::pp::Frame f;
            // Hidden, not Tensor: a Tensor frame is resolved into a pre-registered destination buffer by the
            // transport and never reaches poll(); KV pages are an activation-shaped payload at the stage boundary.
            f.kind = transport::pp::FrameKind::Hidden;
            f.dtype = wire_dtype(tier);
            f.tensor_id = hdr.request_id;
            f.step = i;
            f.token_index = hdr.token_first + uint64_t{i} * (hdr.token_count / hdr.n_pages);
            f.payload = encode_payload(hdr, src.page(pages[i]), page_bytes);
            transport::Submission s = link.send(std::move(f));
            if (!s.error) break;
            if (s.error.code != status::ErrorCode::Busy)
                return fail(Reason::Transport, s.error.message.empty() ? "send failed" : s.error.message);
            ++retries;
            if (Clock::now() >= deadline)
                return fail(Reason::Timeout, "outbound ring stayed full for " + std::to_string(timeout_ms) + " ms");
            std::this_thread::sleep_for(kBusyBackoff);
        }
    }
    if (stats) {
        stats->pages += hdr.n_pages;
        stats->bytes += uint64_t{hdr.n_pages} * hdr.page_size;
        stats->busy_retries += retries;
    }
    return true;
}

bool receive(transport::pp::Link& link, const Geometry& geo, kv::KvTier tier, prefix::BlockPool& pool,
             prefix::RadixCache& cache, PageStore& dst, const int32_t* tokens, uint32_t n_tokens,
             uint32_t timeout_ms, Header* out_hdr, std::vector<prefix::BlockId>* resident, std::string* err) {
    auto fail = [&](Reason r, const std::string& m) {
        if (err) *err = std::string(reason_name(r)) + ": " + m;
        return false;
    };
    const auto deadline = Clock::now() + std::chrono::milliseconds(timeout_ms);
    const uint32_t bt = geo.block_tokens ? geo.block_tokens : 1;

    transport::pp::Frame first;
    Polled p = poll_frame(link, first, deadline);
    if (!p.ok) return fail(p.why, p.err);

    Header hdr;
    const uint8_t* page = nullptr;
    Reason r = parse_payload(first.payload.data(), first.payload.size(), geo, tier, hdr, &page, err);
    if (r != Reason::Ok) {
        // The manifest is untrusted here: drain at most what one ring can hold, never a huge page count.
        const uint32_t rest = hdr.n_pages > 1 && hdr.n_pages <= transport::pp::kMaxRingFrames ? hdr.n_pages - 1 : 0;
        drain(link, rest, deadline);
        return false;
    }
    if (hdr.token_first % bt != 0) {
        drain(link, hdr.n_pages - 1, deadline);
        return fail(Reason::BadRange, "token_first " + std::to_string(hdr.token_first) + " is not block aligned");
    }
    const uint64_t total = uint64_t{hdr.token_first} + hdr.token_count;
    if (total > n_tokens) {
        drain(link, hdr.n_pages - 1, deadline);
        return fail(Reason::BadRange, "shipment covers " + std::to_string(total) + " tokens, the prompt has " +
                                          std::to_string(n_tokens));
    }
    if (dst.n_pages() < pool.capacity()) {
        drain(link, hdr.n_pages - 1, deadline);
        return fail(Reason::BadLayout, "page store holds " + std::to_string(dst.n_pages()) +
                                           " pages, the block pool needs " + std::to_string(pool.capacity()));
    }

    // Place the shipment only at the end of the prefix this node already holds (identity = tokens, not a hash).
    prefix::Match m = cache.match(tokens, n_tokens);
    if (m.tokens >= total) {
        // Everything shipped is already resident (idempotent re-ship): drain and keep the cached blocks.
        std::vector<prefix::BlockId> have(m.blocks.begin(), m.blocks.begin() + static_cast<size_t>(total / bt));
        cache.release(m);
        drain(link, hdr.n_pages - 1, deadline);
        if (out_hdr) *out_hdr = hdr;
        if (resident) *resident = std::move(have);
        return true;
    }
    if (m.tokens != hdr.token_first) {
        const uint32_t have = m.tokens;
        cache.release(m);
        drain(link, hdr.n_pages - 1, deadline);
        return fail(Reason::BadRange, "shipment starts at token " + std::to_string(hdr.token_first) +
                                          " but the longest resident prefix is " + std::to_string(have));
    }
    std::vector<prefix::BlockId> all(m.blocks.begin(), m.blocks.begin() + static_cast<size_t>(hdr.token_first / bt));
    cache.release(m);

    if (pool.free_count() < hdr.n_pages) cache.evict_blocks(hdr.n_pages - pool.free_count());
    std::vector<prefix::BlockId> fresh;
    fresh.reserve(hdr.n_pages);
    while (fresh.size() < hdr.n_pages) {
        const prefix::BlockId b = pool.alloc();
        if (b < 0) break;
        fresh.push_back(b);
    }
    if (fresh.size() != hdr.n_pages) {
        for (prefix::BlockId x : fresh) pool.unref(x);
        drain(link, hdr.n_pages - static_cast<uint32_t>(fresh.size()), deadline);
        return fail(Reason::NoBlocks, "pool has " + std::to_string(pool.free_count()) + " free pages, needs " +
                                          std::to_string(hdr.n_pages));
    }

    uint32_t sum = 0;
    for (uint32_t i = 0; i < hdr.n_pages; ++i) {
        const uint8_t* src = nullptr;
        transport::pp::Frame f; // page i's payload must outlive the copy below
        if (i == 0) {
            src = page;
        } else {
            Polled q = poll_frame(link, f, deadline);
            if (!q.ok) {
                for (prefix::BlockId x : fresh) pool.unref(x);
                return fail(q.why, q.err);
            }
            Header again;
            const uint8_t* again_page = nullptr;
            const Reason rr = parse_payload(f.payload.data(), f.payload.size(), geo, tier, again, &again_page, err);
            if (rr != Reason::Ok) {
                for (prefix::BlockId x : fresh) pool.unref(x);
                return false;
            }
            if (again.request_id != hdr.request_id || again.n_pages != hdr.n_pages ||
                again.token_first != hdr.token_first || again.page_size != hdr.page_size ||
                again.checksum != hdr.checksum || again.dtype != hdr.dtype) {
                for (prefix::BlockId x : fresh) pool.unref(x);
                drain(link, hdr.n_pages - 1 - i, deadline);
                return fail(Reason::BadLayout, "manifest changed within one shipment");
            }
            src = again_page;
        }
        std::memcpy(dst.page(static_cast<uint32_t>(fresh[i])), src, hdr.page_size);
        sum = crc32c(sum, src, hdr.page_size);
    }
    if (sum != hdr.checksum) {
        for (prefix::BlockId x : fresh) pool.unref(x);
        return fail(Reason::BadChecksum, "payload CRC does not match the manifest");
    }

    all.insert(all.end(), fresh.begin(), fresh.end());
    if (all.size() != total / bt) {
        for (prefix::BlockId x : fresh) pool.unref(x);
        return fail(Reason::BadRange, "prefix of " + std::to_string(total / bt) + " blocks assembled from " +
                                          std::to_string(all.size()) + " blocks");
    }
    cache.insert(tokens, static_cast<uint32_t>(total), all.data());
    for (prefix::BlockId x : fresh) pool.unref(x); // the cache node took its own reference
    if (out_hdr) *out_hdr = hdr;
    if (resident) *resident = std::move(all);
    return true;
}

} // namespace vegajet::kvship

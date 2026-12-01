// SPDX-License-Identifier: AGPL-3.0-only
// VJ-402 KV handoff between a prefill node and a decode node.
//
// One shipment = a fixed 48 B manifest followed by whole KV pages, carried as one frame per page over the
// VJ-311 framed link (`transport::pp::Link`, the TCP and loopback endpoints of the Transport contract). The
// contract's Copy face is device/registration based (the destination registers buffers before start()); the
// framed face is the same transports' message channel and is what a CPU node can use for a manifest plus a
// variable number of dynamically allocated destination pages, so it is the one this module rides.
//
// Manifest (little-endian, exactly 48 B, 8-byte aligned; static_assert below):
//   magic, version, flags, request id, layer range (inclusive), token range (first + count), dtype,
//   page size, page count, CRC-32C of the page payload.
//
// Identity is the token stream, never a hash: `receive()` places a shipment only at the end of the prefix the
// decode node's radix cache already holds (`match().tokens == token_first`). A gap or a mismatched page size is
// a hard rejection and the caller falls back to local prefill; a rejected shipment is never partially imported.
#pragma once

#include "core/kv_cache.hpp"
#include "core/prefix_cache.hpp"
#include "core/transport/tcp_transport.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace vegajet::kvship {

inline constexpr uint32_t kMagic = 0x534B4A56u; // 'VJKS' little-endian
inline constexpr uint16_t kVersion = 1;
inline constexpr uint32_t kHeaderBytes = 48;

struct Header {
    uint32_t magic = kMagic;
    uint16_t version = kVersion;
    uint16_t flags = 0;
    uint64_t request_id = 0;
    uint32_t layer_first = 0; // first attention layer in the payload (inclusive)
    uint32_t layer_last = 0;  // last attention layer in the payload (inclusive)
    uint32_t token_first = 0; // sequence position of the first token in the payload
    uint32_t token_count = 0; // tokens covered by the payload (= n_pages * block_tokens)
    uint32_t dtype = 0;       // kv::KvTier the pages are stored in
    uint32_t page_size = 0;   // bytes per page: one block of block_tokens tokens over the layer range
    uint32_t n_pages = 0;     // pages in the payload
    uint32_t checksum = 0;    // CRC-32C over the concatenated pages
};
static_assert(sizeof(Header) == kHeaderBytes, "kv_ship manifest must be exactly 48 bytes");
static_assert(offsetof(Header, request_id) % 8 == 0, "request_id must be 8-byte aligned");
static_assert(offsetof(Header, checksum) == 44, "checksum is the last manifest word");

// One node's KV page layout. The engine knows it; both nodes must agree or the shipment is rejected.
struct Geometry {
    uint32_t block_tokens = 16;
    uint32_t n_kv_heads = 8;
    uint32_t head_dim_k = 128;
    uint32_t head_dim_v = 128;

    // Bytes of one page: block_tokens x layers x kv_heads x (k+v) elements in the tier's storage format.
    uint64_t page_bytes(uint32_t layer_first, uint32_t layer_last, kv::KvTier tier) const;
};

// Flat page arena: page b occupies [b * page_bytes, (b + 1) * page_bytes). Block ids are indices into it.
class PageStore {
public:
    PageStore(uint32_t n_pages, uint64_t page_bytes);
    uint8_t* page(uint32_t p);              // nullptr when p is out of range
    const uint8_t* page(uint32_t p) const;  // nullptr when p is out of range
    uint32_t n_pages() const { return static_cast<uint32_t>(bytes_.size() / page_bytes_); }
    uint64_t page_bytes() const { return page_bytes_; }

private:
    uint64_t page_bytes_;
    std::vector<uint8_t> bytes_;
};

enum class Reason : uint8_t {
    Ok = 0,
    BadMagic = 1,
    BadVersion = 2,
    BadLayout = 3,    // dtype / page size / block size disagree with this node
    BadRange = 4,     // layer or token range, page count, or a prefix gap
    BadChecksum = 5,
    Truncated = 6,
    TooLarge = 7,
    NoBlocks = 8,     // the decode node's page pool is full
    Transport = 9,
    Timeout = 10,
};
const char* reason_name(Reason r);

// Incremental CRC-32C (Castagnoli); crc32c(0, p, n) equals transport::pp::crc32c(p, n).
uint32_t crc32c(uint32_t seed, const void* data, size_t bytes);

// Manifest validation against the receiving node's layout. `frame_bytes` is what follows the manifest in one
// frame, which is exactly one page: every page of the shipment carries the full manifest, so the whole payload is
// n_pages * page_size and a short or long frame is refused on its own.
Reason validate(const Header& h, const Geometry& geo, kv::KvTier tier, uint64_t frame_bytes, std::string* err);

// One shipment payload: 48 B manifest || one page.
std::vector<uint8_t> encode_payload(const Header& h, const uint8_t* page, uint32_t page_bytes);
Reason parse_payload(const uint8_t* data, size_t bytes, const Geometry& geo, kv::KvTier tier, Header& h,
                     const uint8_t** page, std::string* err);

struct ShipStats {
    uint64_t pages = 0, bytes = 0, busy_retries = 0;
};

// Ships the pages listed in `pages` (in order; hdr.n_pages == pages.size()), e.g. a paged-KV block table slice,
// so a non-contiguous table needs no gather copy. Fills hdr.checksum and retries a Busy link (outbound ring
// full) until `timeout_ms`; a Timeout leaves the peer with a partial shipment, which its prefix check rejects.
// Requires hdr.page_size == src.page_bytes() and page_size <= kMaxFrameBytes.
bool ship(transport::pp::Link& link, const PageStore& src, const std::vector<uint32_t>& pages, Header& hdr,
          uint32_t timeout_ms, ShipStats* stats, std::string* err);

// Receives one shipment into `dst`, allocates fresh blocks from `pool`, and inserts the block-aligned prefix
// tokens[0, token_first + token_count) into `cache`. Blocks already cached for tokens[0, token_first) are
// reused, so a second shipment of the same prefix allocates nothing. `tokens`/`n_tokens` is the requester's
// prompt; `resident` receives the block ids of the whole prefix (cached + shipped), not reference-held.
bool receive(transport::pp::Link& link, const Geometry& geo, kv::KvTier tier, prefix::BlockPool& pool,
             prefix::RadixCache& cache, PageStore& dst, const int32_t* tokens, uint32_t n_tokens,
             uint32_t timeout_ms, Header* out_hdr, std::vector<prefix::BlockId>* resident, std::string* err);

} // namespace vegajet::kvship

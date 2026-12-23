// SPDX-License-Identifier: AGPL-3.0-only
#include "core/prefix_cache_12g.hpp"

#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <limits>
#include <map>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace vegajet::prefix12g {

const char* region_kind_name(RegionKind kind) {
    switch (kind) {
        case RegionKind::Window: return "win";
        case RegionKind::Cmp: return "cmp";
        case RegionKind::Ikey: return "ikey";
        case RegionKind::Pool: return "pool";
        case RegionKind::Hidden: return "hidden";
    }
    return "?";
}

namespace {

inline bool is_compressed(RegionKind k) { return k == RegionKind::Cmp || k == RegionKind::Ikey; }
inline bool is_fixed(RegionKind k) {
    return k == RegionKind::Window || k == RegionKind::Pool || k == RegionKind::Hidden;
}

inline uint64_t mix64(uint64_t x) {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdull;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ull;
    x ^= x >> 33;
    return x;
}

// Word-wise 64-bit checksum (payload integrity across restarts; not a cryptographic MAC).
uint64_t checksum_update(uint64_t h, const void* data, size_t n) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        uint64_t w;
        std::memcpy(&w, p + i, 8);
        h = (h ^ w) * 0x100000001b3ull;
        h ^= h >> 29;
    }
    uint64_t tail = 0;
    for (size_t k = 0; i + k < n; ++k) tail |= uint64_t(p[i + k]) << (8 * k);
    h = (h ^ tail ^ (uint64_t(n) << 56)) * 0x100000001b3ull;
    return mix64(h ^ n);
}

}  // namespace

uint64_t exact_policy(const char* opt_in, float temperature, bool sampled, bool needs_logits,
                      const std::string& model_namespace, uint64_t layout, bool spec_off) {
    if (!opt_in || std::strcmp(opt_in, "1") || !(temperature <= 0) || sampled || needs_logits ||
        model_namespace.empty() || !layout) return 0;
    constexpr char policy[] = "ds41:scalar-target:greedy-v1";
    const uint64_t model = checksum_update(layout, model_namespace.data(), model_namespace.size());
    return checksum_update(model ^ uint64_t(spec_off), policy, sizeof policy);
}

bool Layout::has_window() const {
    for (const auto& r : regions)
        if (r.kind == RegionKind::Window) return true;
    return false;
}

bool Layout::validate(std::string* err) const {
    const auto bad = [&](const std::string& m) {
        if (err) *err = m;
        return false;
    };
    if (chunk_tokens == 0) return bad("chunk_tokens is zero");
    for (size_t i = 0; i < regions.size(); ++i) {
        const RegionSpec& r = regions[i];
        if (r.bytes == 0) return bad("region " + std::to_string(i) + " has zero bytes");
        if (r.kind == RegionKind::Window) {
            if (r.win_slots == 0) return bad("window region " + std::to_string(i) + " has zero slots");
            if (r.ratio == 0) return bad("window region " + std::to_string(i) + " has zero ratio");
        } else if (is_compressed(r.kind)) {
            if (r.ratio == 0 || r.row_stride == 0)
                return bad("compressed region " + std::to_string(i) + " has zero ratio/stride");
            if (chunk_tokens % r.ratio != 0)
                return bad("chunk_tokens " + std::to_string(chunk_tokens) + " not divisible by region ratio " +
                           std::to_string(r.ratio));
            const uint64_t slice = uint64_t(chunk_tokens / r.ratio) * r.row_stride;
            if (r.bytes < slice)
                return bad("compressed region " + std::to_string(i) + " allocation " + std::to_string(r.bytes) +
                           " is smaller than one chunk slice " + std::to_string(slice));
        }
    }
    return true;
}

uint64_t Layout::compressed_per_token_bytes() const {
    uint64_t total = 0;
    for (const auto& r : regions) {
        if (!is_compressed(r.kind) || !r.ratio) continue;
        total += r.row_stride / r.ratio;
    }
    return total;
}

uint64_t Layout::fixed_state_bytes() const {
    uint64_t b = 0;
    for (const auto& r : regions)
        if (is_fixed(r.kind)) b += r.bytes;
    return b;
}

uint64_t Layout::bytes_at(uint64_t tokens) const {
    uint64_t b = 0;
    for (const auto& r : regions) {
        if (is_compressed(r.kind)) {
            if (!r.ratio || !r.row_stride) continue;
            const uint64_t rows = tokens / r.ratio;
            b += std::min<uint64_t>(rows * r.row_stride, r.bytes);
        } else {
            b += r.bytes;
        }
    }
    return b;
}

uint64_t Layout::chunk_data_bytes() const {
    uint64_t b = 0;
    for (const auto& r : regions)
        if (is_compressed(r.kind)) b += uint64_t(chunk_tokens / std::max<uint32_t>(r.ratio, 1u)) * r.row_stride;
    return b;
}

uint64_t Layout::window_bytes() const {
    uint64_t b = 0;
    for (const auto& r : regions)
        if (r.kind == RegionKind::Window) b += r.bytes;
    return b;
}

uint64_t Layout::pool_bytes() const {
    uint64_t b = 0;
    for (const auto& r : regions)
        if (r.kind == RegionKind::Pool) b += r.bytes;
    return b;
}

uint64_t Layout::tail_rows_bytes(uint32_t chunk_end, uint32_t pos) const {
    if (pos <= chunk_end) return 0;
    uint64_t b = 0;
    for (const auto& r : regions) {
        if (!is_compressed(r.kind)) continue;
        const uint32_t cr = std::max<uint32_t>(r.ratio, 1u);
        b += uint64_t(pos / cr - chunk_end / cr) * r.row_stride;
    }
    return b;
}

uint64_t Layout::fingerprint() const {
    uint64_t h = mix64(0x5643505245464958ull ^ chunk_tokens);  // "VJPREFIX"
    for (const auto& r : regions) {
        h = mix64(h ^ (uint64_t(r.kind) << 56) ^ (uint64_t(r.layer) << 24) ^ r.ratio);
        h = mix64(h ^ (uint64_t(r.row_stride) << 32) ^ r.win_slots);
        h = mix64(h ^ r.bytes);
    }
    return h;
}

std::string Layout::summary() const {
    uint32_t win = 0, cmp = 0, ikey = 0, pool = 0;
    for (const auto& r : regions) {
        switch (r.kind) {
            case RegionKind::Window: ++win; break;
            case RegionKind::Cmp: ++cmp; break;
            case RegionKind::Ikey: ++ikey; break;
            case RegionKind::Pool: ++pool; break;
            case RegionKind::Hidden: break;
        }
    }
    char buf[384];
    std::snprintf(buf, sizeof(buf),
                  "regions=%zu (win=%u cmp=%u ikey=%u pool=%u) compressed=%llu B/tok fixed=%llu B "
                  "chunk_rows=%llu B anchor=%llu B bytes@128K=%llu B bytes@1M=%llu B",
                  regions.size(), win, cmp, ikey, pool,
                  static_cast<unsigned long long>(compressed_per_token_bytes()),
                  static_cast<unsigned long long>(fixed_state_bytes()),
                  static_cast<unsigned long long>(chunk_data_bytes()),
                  static_cast<unsigned long long>(anchor_state_bytes()),
                  static_cast<unsigned long long>(bytes_at(131072)),
                  static_cast<unsigned long long>(bytes_at(1048576)));
    return std::string(buf);
}

namespace {

struct ChunkKey {
    uint64_t h0 = 0, h1 = 0;
    bool operator<(const ChunkKey& o) const { return h0 != o.h0 ? h0 < o.h0 : h1 < o.h1; }
    bool operator==(const ChunkKey& o) const { return h0 == o.h0 && h1 == o.h1; }
};

ChunkKey hash_chunk(const int32_t* tokens, uint32_t n) {
    // 128-bit FNV-1a-style mix over token ids. Every node stores and compares the exact token bytes, so this hash
    // is an index accelerator, never the identity.
    uint64_t h0 = 0xcbf29ce484222325ull;
    uint64_t h1 = 0x84222325cbf29ce4ull;
    for (uint32_t i = 0; i < n; ++i) {
        const uint32_t x = static_cast<uint32_t>(tokens[i]);
        h0 ^= x;
        h0 *= 0x100000001b3ull;
        h0 ^= h0 >> 29;
        h1 ^= x + 0x9e3779b97f4a7c15ull;
        h1 *= 0x94d049bb133111ebull;
        h1 ^= h1 >> 31;
    }
    h0 ^= (h1 << 1) | (h1 >> 63);
    h1 ^= (h0 >> 7);
    return {h0, h1};
}

// Identity of a chunk: its tokens and the rows stored for it. The same tokens read in another grouping can give other rows; those are
// another chunk with its own descendants, so rows and window of a restored state always come from one and the same run.
ChunkKey content_key(const ChunkKey& toks, const std::vector<uint8_t>& rows) {
    return {toks.h0, mix64(toks.h1 ^ checksum_update(0x3c6ef372fe94f82bull, rows.data(), rows.size()))};
}

// Identity of a whole prefix (parent chain + this chunk): names the persistent spill records.
ChunkKey chain_of(const ChunkKey& parent, const ChunkKey& k) {
    const uint64_t a = mix64(parent.h0 * 0x9e3779b97f4a7c15ull ^ k.h0 ^ 0x243f6a8885a308d3ull);
    const uint64_t b = mix64(parent.h1 ^ (k.h1 + 0x632be59bd9b4e019ull + (a << 6) + (a >> 2)));
    return {a, b};
}

std::string hex64(uint64_t v) {
    char b[17];
    std::snprintf(b, sizeof b, "%016llx", static_cast<unsigned long long>(v));
    return std::string(b);
}

using Blob = std::shared_ptr<const std::vector<uint8_t>>;

struct AnchorRec {
    ExactPrediction exact;  // intentionally absent from FileHeader (including legacy reloads)
    uint32_t pos = 0;  // absolute committed position P
    uint32_t flags = 0;
    uint64_t gen = 0;  // capture generation: a stale write job never marks a newer anchor persisted
    std::vector<int32_t> tail;  // tokens [E, P)
    Blob rows;                  // Cmp/Ikey tail rows [E/r, P/r) (canonical region order); null = not in RAM
    Blob state;                 // Window + Pool regions at P (canonical order); null = not in RAM
    bool on_disk = false;
    std::string file;
    uint64_t disk_size = 0;
    bool in_ram() const { return state != nullptr; }
};

struct Recency {
    uint64_t id = UINT64_MAX;  // tie-break equal restore times by insertion order; turns last
    uint64_t last = 0;
    bool hot = false;
};

// Every turn owns its rows (small next to its 3 MB state): rows borrowed from another turn or chunk could come from another run.
// Spill record of one turn: the file lives exactly as long as the turn (and past the end of the process). Under PrefixCache::mu_.
struct TurnFile {
    uint64_t *disk_bytes = nullptr, *turn_bytes = nullptr;
    const bool* closing = nullptr;
    std::string path;
    uint64_t size = 0;
    TurnFile() = default;
    TurnFile(const TurnFile&) = delete;
    TurnFile& operator=(const TurnFile&) = delete;
    ~TurnFile() {
        if (!size || *closing) return;
        ::unlink(path.c_str());
        *disk_bytes -= std::min(*disk_bytes, size);
        *turn_bytes -= std::min(*turn_bytes, size);
    }
};
struct Turn : Recency {
    std::shared_ptr<TurnFile> disk;
    ExactPrediction exact;
    std::vector<int32_t> tail;
    Blob rows, state;
    uint32_t flags = 0;
    uint64_t ram() const {
        return tail.size() * sizeof(int32_t) + state->size() + (rows ? rows->size() : 0);
    }
};

bool starts_with(const std::vector<int32_t>& ids, const std::vector<int32_t>& prefix) {
    return prefix.size() <= ids.size() && std::equal(prefix.begin(), prefix.end(), ids.begin());
}

struct ChunkNode : Recency {
    ChunkNode* parent = nullptr;
    uint32_t depth = 0;  // chunks from root (root depth 0); node represents chunk depth-1
    ChunkKey key{};
    ChunkKey chain{};
    std::map<ChunkKey, ChunkNode*> children;
    std::vector<int32_t> tokens;
    Blob data;  // Cmp/Ikey rows of this chunk; null = not in RAM
    bool data_on_disk = false;
    std::string data_file;
    uint64_t data_disk_size = 0;
    std::unique_ptr<AnchorRec> anchor;
    std::vector<Turn> turns;
    uint64_t ram = 0;  // accounted RAM bytes
};

std::string trim_copy(const std::string& s) {
    size_t b = 0, e = s.size();
    while (b < e && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
    while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
    return s.substr(b, e - b);
}

std::string lower_copy(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

// ---- persistent record format ------------------------------------------------------------------------------------
constexpr uint32_t kFileVersion = 3;  // 3: chunk identity covers the stored rows
constexpr uint32_t kKindChunk = 1, kKindAnchor = 2, kKindTurn = 3;
struct FileHeader {
    char magic[8];
    uint32_t version;
    uint32_t kind;
    uint64_t layout_fp;
    uint64_t ns;
    uint64_t chain0, chain1;
    uint64_t parent0, parent1;
    uint32_t depth;
    uint32_t chunk_tokens;
    uint32_t pos;
    uint32_t flags;
    uint32_t n_tokens;
    uint32_t reserved0;
    uint64_t rows_bytes;
    uint64_t state_bytes;
    uint64_t payload_sum;
    uint64_t header_sum;
    uint64_t key1;  // ChunkKey::h1 of the node
};
static_assert(sizeof(FileHeader) == 128, "prefix cache spill header must stay 128 bytes");
constexpr char kMagic[8] = {'V', 'J', 'P', 'C', '1', '2', 'G', '\0'};

uint64_t header_checksum(FileHeader h) {
    h.header_sum = 0;
    return checksum_update(0x6a09e667f3bcc909ull, &h, sizeof h);
}

uint64_t payload_checksum(const int32_t* toks, size_t n_toks, const std::vector<uint8_t>* rows,
                          const std::vector<uint8_t>* state) {
    uint64_t h = checksum_update(0xbb67ae8584caa73bull, toks, n_toks * sizeof(int32_t));
    if (rows && !rows->empty()) h = checksum_update(h, rows->data(), rows->size());
    if (state && !state->empty()) h = checksum_update(h, state->data(), state->size());
    return h;
}

bool write_all(int fd, const void* data, size_t n) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    while (n) {
        const ssize_t w = ::write(fd, p, n);
        if (w < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        p += w;
        n -= static_cast<size_t>(w);
    }
    return true;
}

bool read_all(int fd, void* data, size_t n) {
    uint8_t* p = static_cast<uint8_t*>(data);
    while (n) {
        const ssize_t r = ::read(fd, p, n);
        if (r < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (r == 0) return false;
        p += r;
        n -= static_cast<size_t>(r);
    }
    return true;
}

// Atomic publish: unique temp name + rename. Returns the file size or 0 on failure.
uint64_t write_record(const std::string& path, const FileHeader& hdr, const int32_t* toks, size_t n_toks,
                      const std::vector<uint8_t>* rows, const std::vector<uint8_t>* state) {
    static std::atomic<uint64_t> seq{0};
    const std::string tmp = path + ".tmp." + std::to_string(::getpid()) + "." + std::to_string(seq.fetch_add(1));
    const int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
    if (fd < 0) return 0;
    bool ok = write_all(fd, &hdr, sizeof hdr) && write_all(fd, toks, n_toks * sizeof(int32_t));
    if (ok && rows && !rows->empty()) ok = write_all(fd, rows->data(), rows->size());
    if (ok && state && !state->empty()) ok = write_all(fd, state->data(), state->size());
    ok = (::close(fd) == 0) && ok;
    if (!ok || ::rename(tmp.c_str(), path.c_str()) != 0) {
        ::unlink(tmp.c_str());
        return 0;
    }
    return sizeof hdr + n_toks * sizeof(int32_t) + (rows ? rows->size() : 0) + (state ? state->size() : 0);
}

bool read_header(int fd, FileHeader* h) {
    if (!read_all(fd, h, sizeof *h)) return false;
    if (std::memcmp(h->magic, kMagic, sizeof kMagic) != 0 || h->version != kFileVersion) return false;
    return header_checksum(*h) == h->header_sum;
}

constexpr const char* kRankDivergent = "rank-divergent: ";

// Single-copy guard: every rank r in [first, io.ranks) must hold exactly `ref` at (region ri, offset off). Returns
// true when the guard is off (no read_rank / one rank / capture comparison disabled). On a difference `why` names
// the rank, region, `ref_label` (what `ref` is: rank 0's capture or the restore host image) and first byte.
bool ranks_hold(const Layout& L, StateIO& io, uint32_t first, size_t ri, uint64_t off, const uint8_t* ref, size_t n,
                const char* ref_label, bool capture, std::vector<uint8_t>* tmp, std::string* why) {
    if (!io.read_rank || io.ranks <= first || n == 0) return true;
    if (capture && !io.verify_capture) return true;
    tmp->resize(n);
    for (uint32_t r = first; r < io.ranks; ++r) {
        if (!io.read_rank(r, ri, off, tmp->data(), n, why)) return false;
        if (std::memcmp(tmp->data(), ref, n) == 0) continue;
        size_t b = 0;
        while (b < n && (*tmp)[b] == ref[b]) ++b;
        if (why) {
            const RegionSpec& rs = L.regions[ri];
            *why = std::string(kRankDivergent) + "rank " + std::to_string(r) + " region " + std::to_string(ri) + " (" +
                   region_kind_name(rs.kind) + " L" + std::to_string(rs.layer) + ") differs from " + ref_label +
                   " at byte " + std::to_string(off + b) + " of a " + std::to_string(n) + " B range at offset " +
                   std::to_string(off);
        }
        return false;
    }
    return true;
}

bool is_rank_divergence(const std::string& why) { return why.rfind(kRankDivergent, 0) == 0; }

}  // namespace

struct PrefixCacheImpl {
    // ---- immutable after construction
    Layout layout;
    uint64_t capacity = 0;
    std::string dir;  // namespace directory ("" = RAM only)
    uint64_t ns = 0, layout_fp = 0;
    PersistOptions popt;
    std::vector<uint64_t> chunk_off;    // per region: byte offset of its rows inside a chunk blob (compressed only)
    std::vector<uint64_t> chunk_slice;  // per region: bytes of one chunk slice (compressed only)
    std::vector<uint64_t> state_off;    // per region: byte offset inside the anchor state blob (fixed only)
    int lock_fd = -1;

    // ---- guarded by PrefixCache::mu_
    std::mutex* mu = nullptr;
    bool segmented = false;
    uint64_t bytes_used = 0;
    uint64_t clock = 0;
    // A cursor can outlive a clear or encounter a different cache. Never recycle
    // node IDs, including across instances. These IDs are not part of spill identity.
    inline static std::atomic<uint64_t> next_id{1};
    uint64_t anchor_gen = 0;
    bool spill_broken = false;
    uint64_t disk_bytes = 0, disk_cap = 0, turn_bytes = 0;  // turn_bytes: part of disk_bytes
    bool closing = false;  // the process ends: turn files stay
    Stats st;
    std::unordered_map<uint64_t, std::unique_ptr<ChunkNode>> nodes;
    ChunkNode* root = nullptr;

    // ---- background writer
    struct Job {
        uint64_t node_id = 0;
        bool anchor = false;
        uint64_t gen = 0;
        FileHeader hdr{};
        std::vector<int32_t> toks;
        Blob rows, state;
        std::string path;
        std::shared_ptr<TurnFile> turn;
        uint64_t payload_bytes() const {
            return toks.size() * sizeof(int32_t) + (rows ? rows->size() : 0) + (state ? state->size() : 0);
        }
    };
    // Jobs share the cache payload, but can outlive an eviction. Bound even detached in-flight images.
    static constexpr uint64_t kWriterBudget = 32ull << 20;
    static constexpr uint64_t kRestoreBudget = 24ull << 20;
    uint64_t writer_bytes = 0;
    std::deque<Job> jobs;
    std::condition_variable cv, idle_cv;
    std::thread writer;
    bool stop = false;
    size_t busy = 0;

    PrefixCacheImpl() {
        root = new ChunkNode();
        root->id = 0;
        nodes.emplace(0, std::unique_ptr<ChunkNode>(root));
    }

    bool persist_on() const { return !dir.empty() && !spill_broken && disk_cap > 0; }

    // ---- RAM accounting --------------------------------------------------------------------------------------
    static uint64_t compute_ram(const ChunkNode* n) {
        uint64_t b = n->tokens.size() * sizeof(int32_t);
        if (n->data) b += n->data->size();
        for (const Turn& t : n->turns) b += t.ram();
        if (n->anchor) {
            b += n->anchor->tail.size() * sizeof(int32_t);
            if (n->anchor->rows) b += n->anchor->rows->size();
            if (n->anchor->state) b += n->anchor->state->size();
        }
        return b;
    }
    void recount(ChunkNode* n) {
        const uint64_t now = compute_ram(n);
        bytes_used = bytes_used - n->ram + now;
        n->ram = now;
    }

    // A chunk owns its regular anchor; partial turns (even at the root) are independent entries.
    // Charge rows only to their physical owner, never to each borrower or each descendant.
    struct Segment {
        uint64_t entries = 0, hot = 0, bytes = 0;
    };
    template <class Visit>
    Segment segment(Visit visit) const {
        Segment s;
        auto count = [&](Recency& r, uint64_t bytes) {
            ++s.entries;
            if (!r.hot) return;
            ++s.hot;
            s.bytes += bytes;
            visit(r, bytes);
        };
        for (const auto& kv : nodes) {
            ChunkNode* n = kv.second.get();
            uint64_t own = n->ram;
            for (Turn& t : n->turns) {
                own -= t.ram();
                count(t, t.ram());
            }
            if (n != root) count(*n, own);
        }
        return s;
    }

    // Called after promotion and whenever the live entry denominator shrinks. No pointers into
    // turn vectors survive this scan. Demoted entries join the MRU end of probation.
    void balance() {
        if (!segmented) return;
        struct Item { Recency* entry; uint64_t bytes; };
        std::vector<Item> hot;
        Segment s = segment([&](Recency& r, uint64_t b) { hot.push_back({&r, b}); });
        auto over = [&] { return s.hot > s.entries / 2 || s.bytes > capacity / 2; };
        if (!over()) return;
        std::stable_sort(hot.begin(), hot.end(), [](const Item& a, const Item& b) {
            return a.entry->last != b.entry->last ? a.entry->last < b.entry->last : a.entry->id < b.entry->id;
        });
        for (const Item& i : hot) {
            i.entry->hot = false;
            i.entry->last = ++clock;
            --s.hot;
            s.bytes -= i.bytes;
            if (!over()) break;
        }
    }

    // ---- file helpers ----------------------------------------------------------------------------------------
    std::string chunk_path(const ChunkNode* n) const {
        return dir + "/c_" + hex64(n->chain.h0) + hex64(n->chain.h1) + ".vjc";
    }
    std::string anchor_path(const ChunkNode* n) const {
        return dir + "/a_" + hex64(n->chain.h0) + hex64(n->chain.h1) + ".vja";
    }
    void unlink_file(std::string& f, uint64_t& size) {
        if (f.empty()) return;
        ::unlink(f.c_str());
        disk_bytes = disk_bytes >= size ? disk_bytes - size : 0;
        f.clear();
        size = 0;
    }
    void drop_anchor_files(ChunkNode* n) {
        if (!n->anchor) return;
        unlink_file(n->anchor->file, n->anchor->disk_size);
        n->anchor->on_disk = false;
    }
    void drop_data_file(ChunkNode* n) {
        unlink_file(n->data_file, n->data_disk_size);
        n->data_on_disk = false;
    }

    FileHeader make_header(const ChunkNode* n, uint32_t kind) const {
        FileHeader h{};
        std::memcpy(h.magic, kMagic, sizeof kMagic);
        h.version = kFileVersion;
        h.kind = kind;
        h.layout_fp = layout_fp;
        h.ns = ns;
        h.chain0 = n->chain.h0;
        h.chain1 = n->chain.h1;
        if (n->parent && n->parent != root) {
            h.parent0 = n->parent->chain.h0;
            h.parent1 = n->parent->chain.h1;
        }
        h.key1 = n->key.h1;
        h.depth = n->depth;
        h.chunk_tokens = layout.chunk_tokens;
        h.pos = n->depth * layout.chunk_tokens;
        return h;
    }

    void enqueue_chunk(ChunkNode* n) {
        if (!persist_on() || !n->data || n->data_on_disk) return;
        Job j;
        j.node_id = n->id;
        j.hdr = make_header(n, kKindChunk);
        j.hdr.n_tokens = static_cast<uint32_t>(n->tokens.size());
        j.hdr.rows_bytes = n->data->size();
        j.hdr.payload_sum = payload_checksum(n->tokens.data(), n->tokens.size(), n->data.get(), nullptr);
        j.hdr.header_sum = header_checksum(j.hdr);
        j.toks = n->tokens;
        j.rows = n->data;
        j.path = chunk_path(n);
        push_job(std::move(j));
    }
    void enqueue_anchor(ChunkNode* n) {
        if (!persist_on() || !n->anchor || !n->anchor->in_ram() || n->anchor->on_disk) return;
        const AnchorRec& a = *n->anchor;
        Job j;
        j.node_id = n->id;
        j.anchor = true;
        j.gen = a.gen;
        j.hdr = make_header(n, kKindAnchor);
        j.hdr.pos = a.pos;
        j.hdr.flags = a.flags;
        j.hdr.n_tokens = static_cast<uint32_t>(a.tail.size());
        j.hdr.rows_bytes = a.rows ? a.rows->size() : 0;
        j.hdr.state_bytes = a.state->size();
        j.hdr.payload_sum = payload_checksum(a.tail.data(), a.tail.size(), a.rows.get(), a.state.get());
        j.hdr.header_sum = header_checksum(j.hdr);
        j.toks = a.tail;
        j.rows = a.rows;
        j.state = a.state;
        j.path = anchor_path(n);
        push_job(std::move(j));
    }
    // Off-grid turns (chat turns, the end of a prompt). At most half the disk budget; the file goes when the turn goes.
    void enqueue_turn(const ChunkNode* n, Turn& t, uint32_t P, Blob rows) {
        if (!persist_on() || !rows) return;
        Job j;
        j.hdr = make_header(n, kKindTurn);
        j.hdr.pos = P;
        j.hdr.flags = t.flags;
        j.hdr.n_tokens = static_cast<uint32_t>(t.tail.size());
        j.hdr.rows_bytes = rows->size();
        j.hdr.state_bytes = t.state->size();
        j.hdr.payload_sum = payload_checksum(t.tail.data(), t.tail.size(), rows.get(), t.state.get());
        j.hdr.header_sum = header_checksum(j.hdr);
        j.toks = t.tail;
        j.rows = std::move(rows);
        j.state = t.state;
        if (turn_bytes + sizeof(FileHeader) + j.payload_bytes() > disk_cap / 2) return;
        static std::atomic<uint64_t> seq{0};
        const auto now = std::chrono::system_clock::now().time_since_epoch().count();
        j.path = dir + "/t_" + hex64(n->chain.h0) + hex64(uint64_t(now)) + hex64(seq.fetch_add(1)) + ".vjt";
        t.disk = std::make_shared<TurnFile>();
        t.disk->disk_bytes = &disk_bytes, t.disk->turn_bytes = &turn_bytes, t.disk->closing = &closing, t.disk->path = j.path;
        j.turn = t.disk;
        push_job(std::move(j));
    }
    void push_job(Job&& j) {
        if (!popt.async_writer || !writer.joinable() || writer_bytes + j.payload_bytes() > kWriterBudget) {
            // Synchronous write-through (tests / no thread / spill backpressure). Caller holds mu.
            const uint64_t sz = write_record(j.path, j.hdr, j.toks.data(), j.toks.size(), j.rows.get(), j.state.get());
            complete_job_locked(j, sz);
            return;
        }
        writer_bytes += j.payload_bytes();
        jobs.push_back(std::move(j));
        cv.notify_one();
    }

    // Caller holds mu. Marks the record persisted (or discards a stale file).
    void complete_job_locked(const Job& j, uint64_t size) {
        if (size == 0) {
            if (!spill_broken)
                std::fprintf(stderr, "[vegajet] prefix cache: spill write failed under %s; continuing RAM-only\n",
                             dir.c_str());
            spill_broken = true;
            return;
        }
        if (j.turn) {  // an evicted turn's file goes with the job, the last owner
            j.turn->size = size;
            disk_bytes += size;
            turn_bytes += size;
            ++st.persisted_records;
            enforce_disk_cap(nullptr);
            return;
        }
        auto it = nodes.find(j.node_id);
        ChunkNode* n = it == nodes.end() ? nullptr : it->second.get();
        bool attached = false;
        if (n && !j.anchor && !n->data_on_disk) {
            n->data_on_disk = true;
            n->data_file = j.path;
            n->data_disk_size = size;
            attached = true;
        } else if (n && j.anchor && n->anchor && n->anchor->gen == j.gen && !n->anchor->on_disk) {
            n->anchor->on_disk = true;
            n->anchor->file = j.path;
            n->anchor->disk_size = size;
            attached = true;
        } else if (n && ((!j.anchor && n->data_on_disk && n->data_file == j.path) ||
                         (j.anchor && n->anchor && n->anchor->on_disk && n->anchor->file == j.path))) {
            return;  // a synchronous spill already published this exact record under the same name
        }
        if (!attached) {
            ::unlink(j.path.c_str());  // node evicted meanwhile or anchor replaced: never leave orphans
            return;
        }
        disk_bytes += size;
        ++st.persisted_records;
        enforce_disk_cap(n);
    }

    void writer_loop() {
        std::unique_lock<std::mutex> lk(*mu);
        for (;;) {
            cv.wait(lk, [&] { return stop || !jobs.empty(); });
            if (jobs.empty()) {
                if (stop) break;
                continue;
            }
            Job j = std::move(jobs.front());
            jobs.pop_front();
            ++busy;
            lk.unlock();
            const uint64_t sz = write_record(j.path, j.hdr, j.toks.data(), j.toks.size(), j.rows.get(), j.state.get());
            lk.lock();
            complete_job_locked(j, sz);
            writer_bytes -= j.payload_bytes();
            --busy;
            if (jobs.empty() && busy == 0) idle_cv.notify_all();
        }
        idle_cv.notify_all();
    }

    // Disk budget: release the persistent copies of least-recently-used leaves until within the cap. A leaf whose
    // RAM copy is complete only loses its files (it stays cached, RAM-only); a disk-only leaf is dropped. Nodes in
    // `disk_protect` (the tip being extended) and `keep` (the record just written) are skipped.
    // Both RAM and disk delete only leaves. Keeping the tip alive protects all ancestors.
    ChunkNode* disk_protect = nullptr;
    static bool ram_complete(const ChunkNode* n) { return n->data && (!n->anchor || n->anchor->in_ram()); }
    void drop_files(ChunkNode* n) {
        drop_data_file(n);
        drop_anchor_files(n);
    }
    void enforce_disk_cap(ChunkNode* keep) {
        while (disk_bytes > disk_cap) {
            ChunkNode* victim = nullptr;
            for (const auto& kv : nodes) {
                ChunkNode* n = kv.second.get();
                if (n == root || n == keep || !n->children.empty()) continue;
                if (n == disk_protect) continue;
                if (!n->data_on_disk && !(n->anchor && n->anchor->on_disk)) continue;
                if (!victim || std::make_pair(n->hot, n->last) < std::make_pair(victim->hot, victim->last))
                    victim = n;
            }
            if (!victim) {
                if (keep && (keep->data_on_disk || (keep->anchor && keep->anchor->on_disk)) && ram_complete(keep)) {
                    drop_files(keep);
                    ++st.disk_evictions;
                    continue;
                }
                break;  // only interior / protected records remain on disk
            }
            ++st.disk_evictions;
            if (ram_complete(victim)) {
                drop_files(victim);
            } else {
                drop_leaf(victim);
            }
        }
    }

    // ---- loading of a single record (lazy, verified) --------------------------------------------------------
    // No trie pointer crosses an unlock. RAM payloads are immutable; disk snapshots
    // carry the expected identity and geometry, not an open fd per cached chunk.
    struct Pin {
        Blob rows, state;
        std::string file;
        FileHeader expected{};
        std::vector<int32_t> tokens;
    };
    Pin pin(const ChunkNode* n, const AnchorRec* a = nullptr) const {
        Pin p;
        p.rows = a ? a->rows : n->data;
        if (a) p.state = a->state;
        if (a ? bool(p.state) : bool(p.rows)) return p;
        p.file = a ? a->file : n->data_file;
        p.tokens = a ? a->tail : n->tokens;
        auto& e = p.expected;
        e = make_header(n, a ? kKindAnchor : kKindChunk);
        e.rows_bytes = layout.chunk_data_bytes();
        if (a) {
            e.rows_bytes = layout.tail_rows_bytes(e.pos, a->pos);
            e.state_bytes = layout.anchor_state_bytes();
            e.pos = a->pos;
            e.flags = a->flags;
        }
        return p;
    }

    // Unlocked. Validate sizes before allocating and compare seed flags as well as tokens.
    static bool load(Pin& p, std::string* why) {
        if (!p.expected.kind) return true;
        const auto& path = p.file;
        const auto& e = p.expected;
        const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) {
            if (why) *why = "cannot open spill record " + path;
            return false;
        }
        struct Closer { int fd; ~Closer() { ::close(fd); } } closer{fd};
        FileHeader h{};
        if (!read_header(fd, &h) || h.kind != e.kind || h.layout_fp != e.layout_fp || h.ns != e.ns ||
            h.chain0 != e.chain0 || h.chain1 != e.chain1 || h.key1 != e.key1 || h.depth != e.depth || h.pos != e.pos ||
            h.chunk_tokens != e.chunk_tokens || h.n_tokens != p.tokens.size() || h.flags != e.flags ||
            h.rows_bytes != e.rows_bytes || h.state_bytes != e.state_bytes) {
            if (why) *why = "spill record header mismatch " + path;
            return false;
        }
        std::vector<int32_t> toks(h.n_tokens);
        auto rows = std::make_shared<std::vector<uint8_t>>(h.rows_bytes);
        auto state = std::make_shared<std::vector<uint8_t>>(h.state_bytes);
        if (!read_all(fd, toks.data(), toks.size() * sizeof(int32_t)) ||
            (!rows->empty() && !read_all(fd, rows->data(), rows->size())) ||
            (!state->empty() && !read_all(fd, state->data(), state->size()))) {
            if (why) *why = "short spill record " + path;
            return false;
        }
        if (toks != p.tokens || payload_checksum(toks.data(), toks.size(), rows.get(), state.get()) != h.payload_sum) {
            if (why) *why = "spill record checksum mismatch " + path;
            return false;
        }
        if (e.kind == kKindChunk && content_key(hash_chunk(toks.data(), h.n_tokens), *rows).h1 != e.key1) {
            if (why) *why = "spill record holds other rows than its name says " + path;
            return false;
        }
        p.rows = std::move(rows);
        if (e.kind != kKindChunk) p.state = std::move(state);
        return true;
    }

    ChunkNode* find(uint64_t id) const {
        auto it = nodes.find(id);
        return it == nodes.end() ? nullptr : it->second.get();
    }
    // Only the explicit append-only request contract permits skipping a prefix.
    // Never infer lineage from a raw pointer, depth, or hash. Resolve the stable ID
    // under mu on every capture; no trie pointer escapes the lock.
    ChunkNode* resume(SaveCursor* cursor, const int32_t* tokens, uint32_t count, uint32_t max_depth) const {
        if (!cursor || cursor->tokens_.data() != tokens || cursor->tokens_.size() < count) return root;
        auto* n = find(cursor->id_);
        return n && n->depth <= max_depth ? n : root;
    }
    static void remember(SaveCursor* cursor, const int32_t* tokens, uint32_t count, ChunkNode* n) {
        if (cursor && cursor->tokens_.data() == tokens && cursor->tokens_.size() >= count) cursor->id_ = n->id;
    }
    void drop_subtree(uint64_t id) {
        ChunkNode* bad = find(id);
        if (!bad || bad == root) return;
        std::vector<ChunkNode*> all{bad};
        for (size_t i = 0; i < all.size(); ++i)
            for (auto& kv : all[i]->children) all.push_back(kv.second);
        for (auto it = all.rbegin(); it != all.rend(); ++it) drop_leaf(*it);
    }

    bool evict_turn(bool hot) {
        ChunkNode* victim = nullptr;
        size_t index = 0;
        for (const auto& kv : nodes) {
            ChunkNode* n = kv.second.get();  // includes root
            for (size_t i = 0; i < n->turns.size(); ++i) {
                const Turn& t = n->turns[i];
                if (t.hot != hot) continue;
                if (!victim || t.last < victim->turns[index].last) {
                    victim = n;
                    index = i;
                }
            }
        }
        if (!victim) return false;
        victim->turns.erase(victim->turns.begin() + index);
        ++st.evicted_win;
        recount(victim);
        balance();
        return true;
    }

    // ---- eviction ------------------------------------------------------------------------------------------
    void drop_leaf(ChunkNode* n) {
        if (!n || n == root || !n->children.empty() || !n->parent) return;
        bytes_used = bytes_used >= n->ram ? bytes_used - n->ram : 0;
        ++st.evicted_chunks;
        drop_data_file(n);
        drop_anchor_files(n);
        ChunkNode* p = n->parent;
        p->children.erase(n->key);
        const uint64_t id = n->id;
        nodes.erase(id);
        balance();
    }

    // Writes a RAM-resident record synchronously so its RAM copy can be released (spill under pressure).
    bool spill_now(ChunkNode* n, bool anchor) {
        if (!persist_on()) return false;
        Job j;
        j.node_id = n->id;
        if (anchor) {
            if (!n->anchor || !n->anchor->in_ram() || n->anchor->on_disk) return false;
            const AnchorRec& a = *n->anchor;
            j.anchor = true;
            j.gen = a.gen;
            j.hdr = make_header(n, kKindAnchor);
            j.hdr.pos = a.pos;
            j.hdr.flags = a.flags;
            j.hdr.n_tokens = static_cast<uint32_t>(a.tail.size());
            j.hdr.rows_bytes = a.rows ? a.rows->size() : 0;
            j.hdr.state_bytes = a.state->size();
            j.hdr.payload_sum = payload_checksum(a.tail.data(), a.tail.size(), a.rows.get(), a.state.get());
            j.hdr.header_sum = header_checksum(j.hdr);
            j.toks = a.tail;
            j.rows = a.rows;
            j.state = a.state;
            j.path = anchor_path(n);
        } else {
            if (!n->data || n->data_on_disk) return false;
            j.hdr = make_header(n, kKindChunk);
            j.hdr.n_tokens = static_cast<uint32_t>(n->tokens.size());
            j.hdr.rows_bytes = n->data->size();
            j.hdr.payload_sum = payload_checksum(n->tokens.data(), n->tokens.size(), n->data.get(), nullptr);
            j.hdr.header_sum = header_checksum(j.hdr);
            j.toks = n->tokens;
            j.rows = n->data;
            j.path = chunk_path(n);
        }
        const uint64_t sz = write_record(j.path, j.hdr, j.toks.data(), j.toks.size(), j.rows.get(), j.state.get());
        complete_job_locked(j, sz);
        // complete_job_locked may have evicted `n` under the disk cap: re-resolve.
        auto it = nodes.find(j.node_id);
        if (it == nodes.end()) return true;
        n = it->second.get();
        if (!anchor && n->data_on_disk) return true;
        return anchor && n->anchor && n->anchor->on_disk;
    }

    template <class Pred>
    ChunkNode* lru(Pred pred, ChunkNode* exclude, bool hot = false) const {
        ChunkNode* best = nullptr;
        for (const auto& kv : nodes) {
            ChunkNode* n = kv.second.get();
            if (n == root || n == exclude || n->hot != hot || !pred(n)) continue;
            if (!best || n->last < best->last) best = n;
        }
        return best;
    }

    // Frees `need` bytes while keeping the protected prefix chain alive. Eviction policy:
    //   1. release RAM copies already persisted on NVMe (anchors first: they are the largest records);
    //   2. with a live spill, write the LRU RAM-only anchor / chunk to NVMe and release its RAM copy;
    //   3. drop LRU RAM-only anchors (rows stay usable, restore falls back to a shallower anchor);
    //   4. drop LRU leaf nodes not on the protected path.
    // Returns false when the cap cannot be met without destroying the protected path.
    bool reserve(uint64_t need, ChunkNode* protect, ChunkNode* exclude) {
        if (need > capacity) return false;
        struct Guard {
            ChunkNode*& slot;
            ~Guard() { slot = nullptr; }
        } guard{disk_protect};
        disk_protect = protect;
        // Exhaust all eligible probationary classes before touching protected RAM. Restart at
        // probation after each release: dropping a leaf can expose a new candidate or demote one.
        while (bytes_used + need > capacity) {
            if (release_one(false, protect, exclude)) continue;
            if (!segmented || !release_one(true, protect, exclude)) return false;
        }
        return true;
    }

    bool release_one(bool hot, ChunkNode* protect, ChunkNode* exclude) {
        auto oldest = [&](auto pred) { return lru(pred, exclude, hot); };
        if (ChunkNode* a = oldest([](ChunkNode* n) { return n->anchor && n->anchor->in_ram() && n->anchor->on_disk; })) {
            a->anchor->rows.reset();
            a->anchor->state.reset();
            a->anchor->exact = {};  // the v2 spill image cannot attest to a prediction
            recount(a);
            ++st.evicted_win;
            return true;
        }
        if (ChunkNode* d = oldest([](ChunkNode* n) { return n->data && n->data_on_disk; })) {
            d->data.reset();  // rows now live on NVMe only (verified on the next restore)
            recount(d);
            ++st.spilled_chunks;
            return true;
        }
        if (persist_on()) {
            if (ChunkNode* a = oldest([](ChunkNode* n) { return n->anchor && n->anchor->in_ram() && !n->anchor->on_disk; }))
                if (spill_now(a, true)) return true;
            if (ChunkNode* d = oldest([](ChunkNode* n) { return n->data && !n->data_on_disk; }))
                if (spill_now(d, false)) return true;
        }
        if (ChunkNode* a = oldest([](ChunkNode* n) { return n->anchor && n->anchor->in_ram(); })) {
            drop_anchor_files(a);
            a->anchor.reset();
            recount(a);
            ++st.evicted_win;
            return true;
        }
        if (evict_turn(hot)) return true;
        if (ChunkNode* l = oldest([&](ChunkNode* n) {
                if (!n->children.empty() || n == protect) return false;
                if (!segmented) return true;
                // A leaf deletion must not bypass a turn's own eviction priority.
                return n->turns.empty();
            })) {
            drop_leaf(l);
            return true;
        }
        return false;
    }

    static bool same_tokens(const ChunkNode* n, const int32_t* t) {
        return std::memcmp(n->tokens.data(), t, n->tokens.size() * sizeof(int32_t)) == 0;
    }
    // Every cached node whose whole prefix has these tokens, deepest first, newest first within a depth. One token prefix can hold
    // several nodes per depth (rows of different runs).
    std::vector<ChunkNode*> matching(const int32_t* tokens, uint32_t n_tokens) const {
        const uint32_t C = layout.chunk_tokens;
        std::vector<ChunkNode*> all{root};
        uint32_t hashed = 0;
        ChunkKey key{};
        for (size_t i = 0; i < all.size(); ++i) {  // breadth first: depth never falls
            const ChunkNode* n = all[i];
            if (uint64_t(n->depth + 1) * C > n_tokens) break;
            const int32_t* t = tokens + size_t(n->depth) * C;
            if (hashed != n->depth + 1) key = hash_chunk(t, C), hashed = n->depth + 1;
            for (auto it = n->children.lower_bound(ChunkKey{key.h0, 0}); it != n->children.end() && it->first.h0 == key.h0; ++it)
                if (same_tokens(it->second, t)) all.push_back(it->second);
        }
        std::stable_sort(all.begin(), all.end(), [](const ChunkNode* a, const ChunkNode* b) {
            return a->depth != b->depth ? a->depth > b->depth : a->last > b->last;
        });
        return all;
    }

    // The child of `parent` that holds exactly the rows [parent end, + C) now on the cards; null if there is none (`rows` and `key` are
    // then ready for add_node). false: the cards could not be read.
    bool live_child(ChunkNode* parent, const int32_t* t, StateIO& io, ChunkNode** child, ChunkKey* key, std::vector<uint8_t>* rows,
                    std::string* why) {
        const uint32_t C = layout.chunk_tokens, at = parent->depth * C;
        *child = nullptr;
        if (!read_rows(at, at + C, io, rows, why)) return false;
        ++st.save_hashes;
        *key = content_key(hash_chunk(t, C), *rows);
        auto it = parent->children.find(*key);
        if (it == parent->children.end()) return true;
        ChunkNode* n = it->second;
        if (!same_tokens(n, t) || (n->data && *n->data != *rows)) {
            if (why) *why = "chunk hash collision";
            return false;
        }
        n->last = ++clock;
        *child = n;
        return true;
    }

    // Compare IDs, never just depth or hashes. Only the deepest matched node can extend match().
    Turn* longest_turn(ChunkNode* n, const int32_t* tokens, uint32_t count) {
        const uint32_t E = n->depth * layout.chunk_tokens;
        Turn* best = nullptr;
        for (Turn& t : n->turns) {
            if (t.tail.size() <= count - E && (!best || t.tail.size() > best->tail.size()) &&
                std::equal(t.tail.begin(), t.tail.end(), tokens + E)) best = &t;
        }
        if (best) best->last = ++clock;
        return best;
    }
    static bool matches(const AnchorRec& a, const int32_t* tokens, uint32_t count) {
        return a.pos <= count && std::equal(a.tail.begin(), a.tail.end(), tokens + a.pos - a.tail.size());
    }

    // Selection holds mu; nothing in this snapshot points back into mutable trie storage.
    // One anchor (including any lender) survives the transfer. Full rows are pinned by batch.
    struct RestoreSource {
        Pin image;
        uint64_t owner = 0, gen = 0;
        uint32_t rows_end = 0;
        std::vector<uint64_t> ids;
    };
    bool select(const int32_t* tokens, uint32_t count, uint32_t prompt_len, const RestoreRequirements& req,
                RestorePlan& plan, RestoreSource& src) {
        const auto found = matching(tokens, count);
        const uint32_t C = layout.chunk_tokens;
        plan.matched_chunks = found.front()->depth;
        plan.matched_tokens = std::max(plan.matched_tokens, plan.matched_chunks * C);
        const auto prediction = [&](uint32_t p, const ExactPrediction& x) -> int32_t {
            if (count != prompt_len || p != prompt_len || !req.exact_fingerprint ||
                !x.exact_valid || x.exact_n_tokens != p || x.fingerprint != req.exact_fingerprint ||
                x.exact_next_token < 0 || uint64_t(x.exact_next_token) >= req.vocab_size) return -1;
            return x.exact_next_token;
        };
        const auto eligible = [&](uint32_t p, uint32_t flags, const ExactPrediction& x) {
            plan.matched_tokens = std::max(plan.matched_tokens, p);
            return (!req.require_dspark_seed || (flags & kAnchorDsparkSeeded)) &&
                   (prediction(p, x) >= 0 || prompt_len - std::min(p, prompt_len - 1) <= req.max_replay_tokens);
        };
        src = {};
        plan.anchor_tokens = 0;
        for (const ChunkNode* n : found) {
            const uint32_t d = n->depth, base = d * C;
            if (plan.anchor_tokens && d < plan.anchor_chunks) break;  // only the other nodes of this depth can still hold a later one
            // Filtering only longest_turn would miss shorter seeded turns on this same node.
            const Turn* turn = nullptr;
            for (const Turn& t : n->turns) {
                const uint32_t p = base + uint32_t(t.tail.size());
                if (p <= count && std::equal(t.tail.begin(), t.tail.end(), tokens + base) && eligible(p, t.flags, t.exact) &&
                    (!turn || t.tail.size() > turn->tail.size())) turn = &t;
            }
            const AnchorRec* a = n->anchor.get();
            const bool use_a = a && matches(*a, tokens, count) && eligible(a->pos, a->flags, a->exact) &&
                               (!turn || a->pos >= base + turn->tail.size());
            if (!use_a && !turn) continue;
            const uint32_t at = use_a ? a->pos : base + uint32_t(turn->tail.size());
            if (plan.anchor_tokens && at <= plan.anchor_tokens) continue;
            src = {};
            if (use_a) {
                src.image = pin(n, a);
                src.gen = a->gen;
                plan.anchor_tokens = src.rows_end = a->pos;
                plan.anchor_flags = a->flags;
                plan.exact_next_token = prediction(a->pos, a->exact);
            } else {
                src.image.rows = turn->rows;
                src.rows_end = at;
                src.image.state = turn->state;
                plan.anchor_tokens = at;
                plan.anchor_flags = turn->flags;
                plan.exact_next_token = prediction(at, turn->exact);
            }
            src.owner = n->id;
            plan.anchor_chunks = d;
            src.ids.resize(d);
            for (const ChunkNode* k = n; k != root; k = k->parent) src.ids[k->depth - 1] = k->id;
        }
        return plan.anchor_tokens != 0;
    }

    // ---- device reads ----------------------------------------------------------------------------------------
    // Always the rows on the cards, never rows kept from an earlier save: those could come from another run.
    bool read_rows(uint32_t chunk_end, uint32_t pos, StateIO& io, std::vector<uint8_t>* rows,
                   std::string* why) const {
        if (!io.read) {
            if (why) *why = "StateIO::read is unset";
            return false;
        }
        rows->assign(static_cast<size_t>(layout.tail_rows_bytes(chunk_end, pos)), 0u);
        std::vector<uint8_t> tmp;
        size_t off = 0;
        for (size_t ri = 0; ri < layout.regions.size(); ++ri) {
            const RegionSpec& r = layout.regions[ri];
            if (!is_compressed(r.kind)) continue;
            const uint32_t cr = std::max<uint32_t>(r.ratio, 1u);
            const uint64_t first = chunk_end / cr, last = pos / cr;
            if (last <= first) continue;
            const uint64_t len = (last - first) * r.row_stride, row_off = first * r.row_stride;
            if (row_off + len > r.bytes) {
                if (why) *why = "tail rows exceed region allocation";
                return false;
            }
            if (!io.read(ri, row_off, rows->data() + off, static_cast<size_t>(len), why)) return false;
            if (!ranks_hold(layout, io, 1, ri, row_off, rows->data() + off, static_cast<size_t>(len), "rank 0", true,
                            &tmp, why))
                return false;
            off += static_cast<size_t>(len);
        }
        if (off != rows->size()) {
            if (why) *why = "internal tail row layout mismatch";
            return false;
        }
        return true;
    }

    bool read_anchor(uint32_t chunk_end, uint32_t pos, StateIO& io, std::vector<uint8_t>* rows,
                     std::vector<uint8_t>* state, std::string* why) const {
        if (!read_rows(chunk_end, pos, io, rows, why)) return false;
        std::vector<uint8_t> tmp;
        state->assign(static_cast<size_t>(layout.anchor_state_bytes()), 0u);
        for (size_t ri = 0; ri < layout.regions.size(); ++ri) {
            const RegionSpec& r = layout.regions[ri];
            if (!is_fixed(r.kind)) continue;
            if (!io.read(ri, 0, state->data() + state_off[ri], static_cast<size_t>(r.bytes), why)) return false;
            if (!ranks_hold(layout, io, 1, ri, 0, state->data() + state_off[ri], static_cast<size_t>(r.bytes), "rank 0",
                            true, &tmp, why))
                return false;
        }
        return true;
    }

    bool save_turn(ChunkNode* n, const int32_t* tokens, uint32_t P, uint32_t flags, StateIO& io,
                   std::string* why, ExactPrediction exact) {
        const uint32_t E = n->depth * layout.chunk_tokens;
        if (auto* hit = longest_turn(n, tokens, P); hit && hit->tail.size() == P - E) {
            if (!exact.exact_valid) return true;
            // Re-read completed rows too: replay can rewrite the last one.
            std::vector<uint8_t> rows, state;
            std::string rw;
            if (!read_anchor(E, P, io, &rows, &state, &rw)) {
                if (is_rank_divergence(rw)) ++st.rank_mismatches;
                if (why) *why = rw;
                return false;
            }
            if (*hit->rows != rows) {
                hit->exact = {};
                return true;  // keep the entire old replay checkpoint, not a hybrid
            }
            hit->state = std::make_shared<const std::vector<uint8_t>>(std::move(state));
            hit->flags = flags;
            hit->exact = exact;
            return true;
        }
        if (n->anchor && n->anchor->pos == P && matches(*n->anchor, tokens, P)) return true;
        Turn t;
        t.tail.assign(tokens + E, tokens + P);
        const uint64_t need = layout.anchor_state_bytes() + t.tail.size() * sizeof(int32_t) + layout.tail_rows_bytes(E, P);
        if (!reserve(need, n, nullptr)) return true;
        std::vector<uint8_t> rows, state;
        std::string rw;
        if (!read_anchor(E, P, io, &rows, &state, &rw)) {
            if (is_rank_divergence(rw)) ++st.rank_mismatches;
            if (why) *why = rw;
            return false;
        }
        t.rows = std::make_shared<const std::vector<uint8_t>>(std::move(rows));
        t.state = std::make_shared<const std::vector<uint8_t>>(std::move(state));
        t.flags = flags;
        enqueue_turn(n, t, P, t.rows);
        t.exact = exact;
        t.last = ++clock;
        n->turns.push_back(std::move(t));
        recount(n);
        ++st.saved_windows;
        return true;
    }

    // Installs an anchor (caller already reserved RAM). Replaces a late anchor by an exact one, never the reverse.
    void install_anchor(ChunkNode* n, uint32_t pos, uint32_t flags, const int32_t* tail_tokens,
                        std::vector<uint8_t>&& rows, std::vector<uint8_t>&& state, ExactPrediction exact = {}) {
        if (n->anchor) {
            drop_anchor_files(n);
            n->anchor.reset();
        }
        auto a = std::make_unique<AnchorRec>();
        const uint32_t E = n->depth * layout.chunk_tokens;
        a->pos = pos;
        a->flags = flags;
        a->exact = exact;
        a->gen = ++anchor_gen;
        if (pos > E) a->tail.assign(tail_tokens, tail_tokens + (pos - E));
        a->rows = std::make_shared<const std::vector<uint8_t>>(std::move(rows));
        a->state = std::make_shared<const std::vector<uint8_t>>(std::move(state));
        n->anchor = std::move(a);
        n->hot = false;  // a replacement checkpoint has not yet been reused
        recount(n);
        ++st.saved_windows;
        if (pos > E) ++st.saved_late_anchors;
        enqueue_anchor(n);
    }

    ChunkNode* add_node(ChunkNode* parent, const ChunkKey& key, const int32_t* toks, std::vector<uint8_t>&& data) {
        auto fresh = std::unique_ptr<ChunkNode>(new ChunkNode());
        ChunkNode* n = fresh.get();
        n->id = next_id++;
        n->parent = parent;
        n->depth = parent->depth + 1;
        n->key = key;
        n->chain = chain_of(parent == root ? ChunkKey{} : parent->chain, key);
        n->tokens.assign(toks, toks + layout.chunk_tokens);
        n->data = std::make_shared<const std::vector<uint8_t>>(std::move(data));
        n->last = ++clock;
        parent->children.emplace(key, n);
        nodes.emplace(n->id, std::move(fresh));
        recount(parent);
        recount(n);
        ++st.saved_chunks;
        st.saved_tokens += layout.chunk_tokens;
        enqueue_chunk(n);
        return n;
    }

    // ---- persistent reload -----------------------------------------------------------------------------------
    void load_existing() {
        struct Rec {
            std::string path;
            FileHeader h;
            std::vector<int32_t> toks;
            uint64_t size = 0;
            int64_t mtime = 0;
        };
        std::vector<Rec> chunks, anchors, turns;
        std::error_code ec;
        for (const auto& de : std::filesystem::directory_iterator(dir, ec)) {
            const std::string name = de.path().filename().string();
            const bool is_c = name.size() > 6 && name.rfind("c_", 0) == 0 && name.size() >= 4 &&
                              name.compare(name.size() - 4, 4, ".vjc") == 0;
            const bool is_a = name.size() > 6 && name.rfind("a_", 0) == 0 && name.size() >= 4 &&
                              name.compare(name.size() - 4, 4, ".vja") == 0;
            if (name.find(".tmp.") != std::string::npos) {  // torn write of a dead process
                std::filesystem::remove(de.path(), ec);
                continue;
            }
            const bool is_t = name.rfind("t_", 0) == 0 && name.size() > 6 && name.compare(name.size() - 4, 4, ".vjt") == 0;
            if (!is_c && !is_a && !is_t) continue;
            Rec r;
            r.path = de.path().string();
            const int fd = ::open(r.path.c_str(), O_RDONLY | O_CLOEXEC);
            if (fd < 0) continue;
            struct stat sb {};
            const bool ok_hdr = ::fstat(fd, &sb) == 0 && read_header(fd, &r.h) &&
                                r.h.kind == (is_c ? kKindChunk : is_a ? kKindAnchor : kKindTurn) && r.h.layout_fp == layout_fp &&
                                r.h.ns == ns && r.h.chunk_tokens == layout.chunk_tokens && (r.h.depth >= 1 || is_t) &&
                                r.h.n_tokens <= layout.chunk_tokens;
            bool ok = ok_hdr;
            if (ok) {
                r.toks.resize(r.h.n_tokens);
                ok = read_all(fd, r.toks.data(), r.toks.size() * sizeof(int32_t));
            }
            const uint64_t expect = sizeof(FileHeader) + uint64_t(r.h.n_tokens) * 4 + r.h.rows_bytes + r.h.state_bytes;
            ok = ok && uint64_t(sb.st_size) == expect;
            ::close(fd);
            if (!ok) {
                ++st.checksum_failures;
                std::filesystem::remove(de.path(), ec);
                continue;
            }
            r.size = uint64_t(sb.st_size);
            r.mtime = int64_t(sb.st_mtime);
            r.mtime = int64_t(sb.st_mtim.tv_sec) * (is_t ? 1000000000ll : 1) + (is_t ? int64_t(sb.st_mtim.tv_nsec) : 0);
            (is_c ? chunks : is_a ? anchors : turns).push_back(std::move(r));
        }
        std::sort(chunks.begin(), chunks.end(), [](const Rec& a, const Rec& b) {
            return a.h.depth != b.h.depth ? a.h.depth < b.h.depth : a.mtime < b.mtime;
        });
        std::map<ChunkKey, ChunkNode*> by_chain;
        const auto discard = [&](const Rec& r) {
            std::filesystem::remove(r.path, ec);
        };
        for (auto& r : chunks) {
            const ChunkKey chain{r.h.chain0, r.h.chain1};
            const ChunkKey parent_chain{r.h.parent0, r.h.parent1};
            ChunkNode* parent = nullptr;
            if (r.h.depth == 1) {
                parent = (parent_chain == ChunkKey{}) ? root : nullptr;
            } else {
                auto it = by_chain.find(parent_chain);
                if (it != by_chain.end() && it->second->depth + 1 == r.h.depth) parent = it->second;
            }
            if (!parent || r.toks.size() != layout.chunk_tokens || r.h.rows_bytes != layout.chunk_data_bytes()) {
                discard(r);
                continue;
            }
            const ChunkKey key{hash_chunk(r.toks.data(), layout.chunk_tokens).h0, r.h.key1};  // the rows are checked when they are read
            if (!(chain_of(parent == root ? ChunkKey{} : parent->chain, key) == chain) ||
                parent->children.count(key) || by_chain.count(chain)) {
                discard(r);
                continue;
            }
            auto fresh = std::unique_ptr<ChunkNode>(new ChunkNode());
            ChunkNode* n = fresh.get();
            n->id = next_id++;
            n->parent = parent;
            n->depth = r.h.depth;
            n->key = key;
            n->chain = chain;
            n->tokens = std::move(r.toks);
            n->data_on_disk = true;
            n->data_file = r.path;
            n->data_disk_size = r.size;
            n->last = static_cast<uint64_t>(std::max<int64_t>(r.mtime, 0));
            parent->children.emplace(key, n);
            nodes.emplace(n->id, std::move(fresh));
            by_chain.emplace(chain, n);
            recount(n);
            disk_bytes += r.size;
            ++st.loaded_records;
        }
        for (auto& r : anchors) {
            auto it = by_chain.find(ChunkKey{r.h.chain0, r.h.chain1});
            ChunkNode* n = it == by_chain.end() ? nullptr : it->second;
            const uint32_t E = n ? n->depth * layout.chunk_tokens : 0;
            if (!n || r.h.depth != n->depth || r.h.pos < E || r.h.pos >= E + layout.chunk_tokens ||
                r.h.n_tokens != r.h.pos - E || r.h.rows_bytes != layout.tail_rows_bytes(E, r.h.pos) ||
                r.h.state_bytes != layout.anchor_state_bytes() || (n->anchor && n->anchor->pos == E)) {
                discard(r);
                continue;
            }
            if (n->anchor) drop_anchor_files(n);
            auto a = std::make_unique<AnchorRec>();
            a->pos = r.h.pos;
            a->flags = r.h.flags;
            a->gen = ++anchor_gen;
            a->tail = std::move(r.toks);
            a->on_disk = true;
            a->file = r.path;
            a->disk_size = r.size;
            n->anchor = std::move(a);
            recount(n);
            disk_bytes += r.size;
            ++st.loaded_records;
        }
        // Rebase the LRU clock (mtime seconds) to small increasing values.
        std::vector<ChunkNode*> order;
        for (auto& kv : nodes)
            if (kv.second.get() != root) order.push_back(kv.second.get());
        std::sort(order.begin(), order.end(), [](ChunkNode* a, ChunkNode* b) {
            return a->last != b->last ? a->last < b->last : a->id < b->id;
        });
        clock = 0;
        for (ChunkNode* n : order) n->last = ++clock;
        // Turns live in RAM: read them back newest first, up to half the RAM budget; the rest is forgotten.
        std::sort(turns.begin(), turns.end(), [](const Rec& a, const Rec& b) { return a.mtime > b.mtime; });
        std::vector<std::pair<ChunkNode*, Turn>> loaded;
        uint64_t budget = capacity / 2 > bytes_used ? capacity / 2 - bytes_used : 0;
        for (auto& r : turns) {
            auto it = by_chain.find(ChunkKey{r.h.chain0, r.h.chain1});
            ChunkNode* n = r.h.depth == 0 ? root : it == by_chain.end() ? nullptr : it->second;
            const uint32_t E = n ? n->depth * layout.chunk_tokens : 0;
            if (!n || r.h.depth != n->depth || r.h.pos <= E || r.h.pos >= E + layout.chunk_tokens || r.toks.size() != r.h.pos - E ||
                r.h.rows_bytes != layout.tail_rows_bytes(E, r.h.pos) || r.h.state_bytes != layout.anchor_state_bytes() || r.size > budget) {
                discard(r);
                continue;
            }
            Pin p;
            p.file = r.path;
            p.tokens = r.toks;
            p.expected = r.h;
            std::string lw;
            if (!load(p, &lw)) {
                ++st.checksum_failures;
                discard(r);
                continue;
            }
            budget -= r.size;
            Turn t;
            t.tail = std::move(r.toks);
            t.rows = p.rows;
            t.state = p.state;
            t.flags = r.h.flags;
            t.disk = std::make_shared<TurnFile>();
            t.disk->disk_bytes = &disk_bytes, t.disk->turn_bytes = &turn_bytes, t.disk->closing = &closing, t.disk->path = r.path, t.disk->size = r.size;
            disk_bytes += r.size;
            turn_bytes += r.size;
            ++st.loaded_records;
            loaded.emplace_back(n, std::move(t));
        }
        for (auto l = loaded.rbegin(); l != loaded.rend(); ++l) {
            l->second.last = ++clock;
            l->first->turns.push_back(std::move(l->second));
            recount(l->first);
        }
        // The index itself (tokens) must also respect the RAM cap: drop LRU leaves beyond it.
        while (bytes_used > capacity) {
            ChunkNode* l = lru([](ChunkNode* n) { return n->children.empty(); }, nullptr);
            if (!l) break;
            drop_leaf(l);
        }
    }
};

// ------------------------------------------------------------------------------------------------------------------

uint64_t volume_free_bytes(const std::string& dir) {
    if (dir.empty()) return 0;
    std::filesystem::path p(dir);
    std::error_code ec;
    while (!p.empty() && !std::filesystem::exists(p, ec)) {
        const auto parent = p.parent_path();
        if (parent == p) break;
        p = parent;
    }
    struct statvfs sv {};
    if (p.empty() || ::statvfs(p.c_str(), &sv) != 0) return 0;
    return uint64_t(sv.f_bavail) * uint64_t(sv.f_frsize);
}

uint64_t effective_disk_cap(uint64_t requested, uint64_t free_bytes, uint64_t used_bytes, uint64_t reserve) {
    const uint64_t avail = free_bytes + used_bytes;  // our own records can always be reused
    if (avail <= reserve) return 0;
    return std::min(requested, avail - reserve);
}

PrefixCache::PrefixCache(Layout layout, uint64_t capacity_bytes, std::string spill_dir, PersistOptions persist)
    : impl_(new PrefixCacheImpl), layout_(std::move(layout)), capacity_bytes_(clamp_capacity(capacity_bytes)) {
    std::string err;
    if (!layout_.validate(&err)) capacity_bytes_ = 0;
    PrefixCacheImpl& I = *impl_;
    const char* policy = std::getenv("VJ_PREFIX_CACHE_PROTECTED_LRU");
    I.segmented = policy && std::strcmp(policy, "1") == 0;
    I.mu = &mu_;
    I.layout = layout_;
    // Keep the existing headroom for detached writes, concurrent pinned restores and capture scratch.
    I.capacity = std::min<uint64_t>(capacity_bytes_, kHardCapBytes - PrefixCacheImpl::kWriterBudget -
                                                   PrefixCacheImpl::kRestoreBudget - (8ull << 20));
    I.popt = persist;
    I.st.capacity_bytes = capacity_bytes_;
    I.layout_fp = layout_.fingerprint();
    I.chunk_off.assign(layout_.regions.size(), 0);
    I.chunk_slice.assign(layout_.regions.size(), 0);
    I.state_off.assign(layout_.regions.size(), 0);
    uint64_t coff = 0, soff = 0;
    for (size_t ri = 0; ri < layout_.regions.size(); ++ri) {
        const RegionSpec& r = layout_.regions[ri];
        if (is_compressed(r.kind)) {
            I.chunk_off[ri] = coff;
            I.chunk_slice[ri] = uint64_t(layout_.chunk_tokens / std::max<uint32_t>(r.ratio, 1u)) * r.row_stride;
            coff += I.chunk_slice[ri];
        } else if (is_fixed(r.kind)) {
            I.state_off[ri] = soff;
            soff += r.bytes;
        }
    }
    uint64_t tag = 0xcbf29ce484222325ull;
    for (unsigned char c : persist.namespace_tag) tag = (tag ^ c) * 0x100000001b3ull;
    I.ns = mix64(I.layout_fp ^ mix64(tag));
    if (capacity_bytes_ == 0 || spill_dir.empty()) return;

    // Persistent namespace: <root>/<ns>/ guarded by an exclusive flock (a second process on the same pack runs
    // RAM-only instead of racing on the same records).
    const std::string ns_dir = spill_dir + "/" + hex64(I.ns);
    std::error_code ec;
    std::filesystem::create_directories(ns_dir, ec);
    if (!std::filesystem::is_directory(ns_dir, ec)) {
        std::fprintf(stderr, "[vegajet] prefix cache: spill dir %s unavailable; RAM-only\n", ns_dir.c_str());
        return;
    }
    const std::string lock_path = ns_dir + "/.lock";
    I.lock_fd = ::open(lock_path.c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0600);
    if (I.lock_fd < 0 || ::flock(I.lock_fd, LOCK_EX | LOCK_NB) != 0) {
        if (I.lock_fd >= 0) ::close(I.lock_fd);
        I.lock_fd = -1;
        std::fprintf(stderr, "[vegajet] prefix cache: spill dir %s is owned by another process; RAM-only\n",
                     ns_dir.c_str());
        return;
    }
    I.dir = ns_dir;
    I.disk_cap = persist.disk_cap_bytes;  // provisional (load_existing needs persist_on() for nothing)
    if (persist.load_existing) {
        std::lock_guard<std::mutex> lk(mu_);
        I.load_existing();
    } else {
        // Fresh namespace requested: forget previous records.
        for (const auto& de : std::filesystem::directory_iterator(ns_dir, ec)) {
            const std::string name = de.path().filename().string();
            if (name.rfind("c_", 0) == 0 || name.rfind("a_", 0) == 0 || name.rfind("t_", 0) == 0) std::filesystem::remove(de.path(), ec);
        }
    }
    I.disk_cap = effective_disk_cap(persist.disk_cap_bytes, volume_free_bytes(ns_dir), I.disk_bytes,
                                    persist.disk_free_reserve_bytes);
    I.st.disk_cap_bytes = I.disk_cap;
    {
        std::lock_guard<std::mutex> lk(mu_);
        I.enforce_disk_cap(nullptr);
    }
    if (I.disk_cap == 0)
        std::fprintf(stderr, "[vegajet] prefix cache: spill volume of %s has no free headroom (reserve %.0f GiB); "
                             "no new NVMe records (RAM-only)\n", ns_dir.c_str(),
                     double(persist.disk_free_reserve_bytes) / double(kGiB));
    if (persist.async_writer && I.disk_cap > 0) I.writer = std::thread([this] { impl_->writer_loop(); });
}

PrefixCache::~PrefixCache() {
    if (!impl_) return;
    {
        std::lock_guard<std::mutex> lk(mu_);
        impl_->stop = true;
    }
    impl_->cv.notify_all();
    if (impl_->writer.joinable()) impl_->writer.join();
    // Persistent records stay on disk for the next process; only RAM is released here.
    impl_->closing = true;
    if (impl_->lock_fd >= 0) ::close(impl_->lock_fd);
}

std::string PrefixCache::spill_dir() const {
    std::lock_guard<std::mutex> lk(mu_);
    return impl_->persist_on() ? impl_->dir : std::string();
}

bool PrefixCache::persistent() const {
    std::lock_guard<std::mutex> lk(mu_);
    return impl_->persist_on();
}

void PrefixCache::flush() {
    std::unique_lock<std::mutex> lk(mu_);
    impl_->idle_cv.wait(lk, [&] { return (impl_->jobs.empty() && impl_->busy == 0) || !impl_->writer.joinable(); });
}

uint64_t PrefixCache::bytes_used() const {
    std::lock_guard<std::mutex> lk(mu_);
    return impl_->bytes_used;
}

Match PrefixCache::match(const int32_t* tokens, uint32_t n_tokens) {
    std::lock_guard<std::mutex> lk(mu_);
    uint32_t chunks = 0;
    Match m;
    if (capacity_bytes_ > 0 && tokens && n_tokens) {
        ChunkNode* n = impl_->matching(tokens, n_tokens).front();
        chunks = n->depth;
        const uint64_t now = ++impl_->clock;
        for (ChunkNode* k = n; k; k = k->parent) k->last = now;
        m.chunks = chunks;
        m.tokens = chunks * layout_.chunk_tokens;
        if (auto* t = impl_->longest_turn(n, tokens, n_tokens)) m.tokens += uint32_t(t->tail.size());
        if (n->anchor && impl_->matches(*n->anchor, tokens, n_tokens)) m.tokens = std::max(m.tokens, n->anchor->pos);
    }
    ++impl_->st.lookups;
    // Probes describe matches, not usable state. Only committed restores count as hits.
    return m;
}

bool PrefixCache::restore(const int32_t* tokens, uint32_t n_tokens, StateIO& io,
                          const std::function<bool(std::string*)>& before_write, RestorePlan* out,
                          std::string* why, const RestoreRequirements& req, const FinishRestore& finish) {
    PrefixCacheImpl& I = *impl_;
    if (out) *out = RestorePlan{};
    if (capacity_bytes_ == 0 || !tokens || !n_tokens) return true;
    const uint32_t C = layout_.chunk_tokens, N = req.prompt_tokens ? req.prompt_tokens : n_tokens;
    const auto current = [&] {
        return !req.slot_generation || req.slot_generation->load() == req.expected_generation;
    };
    auto fail = [&](const char* msg) {
        if (why) *why = msg;
        return false;
    };
    std::unique_lock<std::mutex> lk(mu_);
    ++I.st.lookups;
    const auto miss = [&](const char* msg) {
        ++I.st.restore_misses;
        I.st.miss_tokens += n_tokens;
        if (why) *why = msg;
        return true;
    };
    if (N < n_tokens || !current() || (req.namespace_tag && *req.namespace_tag != I.popt.namespace_tag) ||
        (req.layout_fingerprint && *req.layout_fingerprint != I.layout_fp)) return miss("incompatible restore target");
    if (!layout_.has_anchor_state()) return miss("layout has no fixed state to anchor");

    // Reserve even shared payloads: every owner could be evicted during a blocked upload.
    // Bound a batch by both bytes and record count (including disk-only metadata).
    const uint64_t chunk_bytes = layout_.chunk_data_bytes(), fixed = layout_.anchor_state_bytes();
    constexpr uint64_t budget = PrefixCacheImpl::kRestoreBudget;
    // Maximum bytes in one zero-copy broadcast/read-back batch. 3 MiB covers the whole
    // 3,012,608 B short-prompt fixed image plus its tail rows in a single round trip
    // while staying below the backend's 4 MiB staging slice (including tile records).
    constexpr uint64_t kMaxBatch = 3ull << 20;
    const uint64_t record = chunk_bytes + uint64_t(C) * sizeof(int32_t) + sizeof(PrefixCacheImpl::Pin);
    if (record > budget || fixed > budget) return miss("restore image exceeds pin budget");
    const uint64_t available = budget - I.st.restore_reserved_bytes;
    const uint64_t path_bytes = uint64_t(n_tokens / C) * sizeof(uint64_t);
    const uint64_t max_slice = *std::max_element(I.chunk_slice.begin(), I.chunk_slice.end());
    uint64_t max_fixed = 0;
    for (const auto& r : layout_.regions) if (is_fixed(r.kind)) max_fixed = std::max(max_fixed, r.bytes);
    // Shrink the coalescing width under pressure rather than rejecting a long prompt
    // merely because another in-flight restore already reserved its own staging space.
    uint32_t batch = std::min<uint64_t>(256, std::max<uint64_t>(1, (8ull << 20) / record));
    uint64_t staging, verify, reserve;
    for (;;) {
        const uint32_t count = chunk_bytes ? std::min(batch, n_tokens / C) : 0;
        staging = max_slice * count;
        if (io.write_batch && chunk_bytes && count) {
            const uint64_t step = std::max<uint64_t>(1, std::min<uint64_t>(count, kMaxBatch / chunk_bytes));
            staging = std::max<uint64_t>(staging, chunk_bytes * step);
        }
        verify = io.verify_restore ? std::max({staging, max_slice, max_fixed,
                                               io.write_batch ? kMaxBatch : uint64_t(0)}) : 0;
        reserve = path_bytes + fixed + record * (1 + count) + staging + verify;
        if (reserve <= available) break;
        if (count <= 1) return miss("restore pin budget busy");
        batch = count / 2;
    }
    I.st.restore_reserved_bytes += reserve;
    struct Reservation {
        std::unique_lock<std::mutex>& lock;
        Stats& stats;
        uint64_t bytes, reads = 0;
        ~Reservation() {
            if (!lock.owns_lock()) lock.lock();
            stats.restore_reserved_bytes -= bytes;
            stats.spill_reads += reads;
        }
    } reservation{lk, I.st, reserve};

    RestorePlan plan;
    PrefixCacheImpl::RestoreSource source;
    // A corrupt spilled anchor is removed by generation, then selection can fall back.
    for (;;) {
        const bool selected = I.select(tokens, n_tokens, N, req, plan, source);
        if (out) {
            out->matched_chunks = plan.matched_chunks;
            out->matched_tokens = plan.matched_tokens;
        }
        if (!selected) return miss("matched prefix has no usable window anchor");
        lk.unlock();
        if (I.load(source.image, nullptr)) {
            if (source.image.expected.kind) ++reservation.reads;
            break;
        }
        lk.lock();
        ++I.st.checksum_failures;
        auto* n = I.find(source.owner);
        if (n && n->anchor && n->anchor->gen == source.gen) {
            I.drop_anchor_files(n);
            n->anchor.reset();
            I.recount(n);
        } else return fail("anchor changed while loading");
    }
    const uint32_t depth = plan.anchor_chunks, E = depth * C, P = plan.anchor_tokens;
    plan.net_skipped_tokens = plan.exact_next_token >= 0 ? N : std::min(P, N - 1);
    plan.replay_tokens = N - plan.net_skipped_tokens;
    plan.has_window_anchor = layout_.has_window();
    if (!io.write || (io.verify_restore && (!io.read_rank || !io.ranks))) return fail("missing restore I/O callback");
    const auto& a_rows = source.image.rows;
    const auto& a_state = source.image.state;
    // Every write goes through here: with io.verify_restore, read the range back from EVERY rank (rank 0 included) and
    // require the exact host image (catches a lost / partial / mis-addressed upload on any rank before decode starts).
    std::vector<uint8_t> vtmp;
    vtmp.reserve(verify);
    const auto prepare = [&]() -> bool {
        if (!current()) return fail("restore slot changed");
        if (!plan.write_calls && before_write && !before_write(why)) return false;
        return current() || fail("restore slot changed during reset");
    };
    const auto read_back = [&](size_t ri, uint64_t off, const uint8_t* src, size_t n) -> bool {
        if (io.verify_restore && io.read_rank &&
            !ranks_hold(layout_, io, 0, ri, off, src, n, "the host image", false, &vtmp, why)) {
            lk.lock();
            ++I.st.restore_verify_failures;
            if (why) *why = "restore read-back mismatch: " + *why;
            return false;
        }
        return true;
    };
    const auto put = [&](size_t ri, uint64_t off, const uint8_t* src, size_t n) -> bool {
        if (!prepare() || !io.write(ri, off, src, n, why)) return false;
        ++plan.write_calls;
        return read_back(ri, off, src, n);
    };
    // Zero-copy multi-range batch: source pointers reference the cached host image
    // (or a assembled chunk buffer) directly; one backend broadcast and one batched
    // per-rank read-back replace one synchronous round trip per region per phase.
    std::vector<RestoreWrite> pending;
    uint64_t pending_bytes = 0;
    const auto flush_batch = [&]() -> bool {
        if (pending.empty()) return true;
        if (!prepare()) return false;
        if (!io.write_batch(layout_, pending.data(), pending.size(), why)) return false;
        ++plan.write_calls;
        if (io.verify_restore && io.read_rank) {
            if (io.read_rank_batch) {
                size_t total = 0;
                for (const auto& w : pending) total += w.bytes;
                std::vector<uint8_t> got(total);
                std::vector<RestoreRead> reads(pending.size());
                size_t at = 0;
                for (size_t i = 0; i < pending.size(); ++i) {
                    reads[i] = {pending[i].region_index, pending[i].offset, got.data() + at, pending[i].bytes};
                    at += pending[i].bytes;
                }
                for (uint32_t r = 0; r < io.ranks; ++r) {
                    if (!current()) return fail("restore slot changed");
                    if (!io.read_rank_batch(r, layout_, reads.data(), reads.size(), why)) {
                        lk.lock();
                        ++I.st.restore_verify_failures;
                        if (why) *why = "restore read-back mismatch: " + *why;
                        return false;
                    }
                    for (size_t i = 0; i < pending.size(); ++i) {
                        const auto& w = pending[i];
                        const uint8_t* ref = w.src;
                        const uint8_t* have = reads[i].dst;
                        if (std::memcmp(have, ref, w.bytes) == 0) continue;
                        size_t b = 0;
                        while (b < w.bytes && have[b] == ref[b]) ++b;
                        lk.lock();
                        ++I.st.restore_verify_failures;
                        if (why) {
                            const RegionSpec& rs = layout_.regions[w.region_index];
                            *why = std::string("restore read-back mismatch: rank-divergent: rank ") + std::to_string(r) +
                                   " region " + std::to_string(w.region_index) + " (" + region_kind_name(rs.kind) +
                                   " L" + std::to_string(rs.layer) + ") differs from the host image at byte " +
                                   std::to_string(w.offset + b) + " of a " + std::to_string(w.bytes) +
                                   " B range at offset " + std::to_string(w.offset);
                        }
                        return false;
                    }
                }
                if (!current()) return fail("restore slot changed");
            } else {
                for (const auto& w : pending)
                    if (!ranks_hold(layout_, io, 0, w.region_index, w.offset, w.src, w.bytes, "the host image", false,
                                    &vtmp, why)) {
                        lk.lock();
                        ++I.st.restore_verify_failures;
                        if (why) *why = "restore read-back mismatch: " + *why;
                        return false;
                    }
            }
        }
        pending.clear();
        pending_bytes = 0;
        return true;
    };
    const auto queue_write = [&](size_t ri, uint64_t off, const uint8_t* src, size_t n) -> bool {
        if (!n) return true;
        if (!io.write_batch) return put(ri, off, src, n);
        if (!pending.empty() && (pending_bytes + n > kMaxBatch || pending.size() >= 512))
            if (!flush_batch()) return false;
        pending.push_back({ri, off, src, n});
        pending_bytes += n;
        return true;
    };
    // 1. chunk rows [0, E): one coalesced write per compressed region per batch of chunks (absolute rows are
    //    contiguous across consecutive chunks). Batches bound the temporary host buffer (~8 MiB per region).
    std::vector<uint8_t> buf;
    buf.reserve(staging);
    const uint64_t chunk_step = (io.write_batch && chunk_bytes)
        ? std::max<uint64_t>(1, std::min<uint64_t>(batch, kMaxBatch / chunk_bytes))
        : batch;
    for (uint32_t c0 = 0; c0 < depth && chunk_bytes; c0 += static_cast<uint32_t>(chunk_step)) {
        const uint32_t c1 = std::min(depth, c0 + static_cast<uint32_t>(chunk_step));
        std::vector<PrefixCacheImpl::Pin> blobs;
        blobs.reserve(c1 - c0);
        lk.lock();
        for (uint32_t c = c0; c < c1; ++c) {
            const auto* n = I.find(source.ids[c]);
            if (!n) return fail("restore path evicted");
            blobs.push_back(I.pin(n));
        }
        lk.unlock();
        for (uint32_t c = c0; c < c1; ++c) {
            auto& pin = blobs[c - c0];
            if (!I.load(pin, why)) {
                lk.lock();
                ++I.st.checksum_failures;
                I.drop_subtree(source.ids[c]);
                return false;
            }
            if (pin.expected.kind) ++reservation.reads;
        }
        if (io.write_batch) {
            // Keep every region buffer alive until this chunk batch is sent.
            std::vector<std::vector<uint8_t>> region_bufs;
            for (size_t ri = 0; ri < layout_.regions.size(); ++ri) {
                const RegionSpec& r = layout_.regions[ri];
                if (!is_compressed(r.kind)) continue;
                const uint64_t slice = I.chunk_slice[ri];
                const uint32_t cr = std::max<uint32_t>(r.ratio, 1u);
                region_bufs.emplace_back(static_cast<size_t>(slice * (c1 - c0)));
                auto& rb = region_bufs.back();
                for (uint32_t c = c0; c < c1; ++c)
                    std::memcpy(rb.data() + size_t(c - c0) * slice, blobs[c - c0].rows->data() + I.chunk_off[ri], slice);
                const uint64_t row_off = uint64_t(c0 * C / cr) * r.row_stride;
                if (!queue_write(ri, row_off, rb.data(), rb.size())) return false;
            }
            if (!flush_batch()) return false;
        } else {
            for (size_t ri = 0; ri < layout_.regions.size(); ++ri) {
                const RegionSpec& r = layout_.regions[ri];
                if (!is_compressed(r.kind)) continue;
                const uint64_t slice = I.chunk_slice[ri];
                const uint32_t cr = std::max<uint32_t>(r.ratio, 1u);
                buf.resize(static_cast<size_t>(slice * (c1 - c0)));
                for (uint32_t c = c0; c < c1; ++c)
                    std::memcpy(buf.data() + size_t(c - c0) * slice, blobs[c - c0].rows->data() + I.chunk_off[ri], slice);
                const uint64_t row_off = uint64_t(c0 * C / cr) * r.row_stride;
                if (!put(ri, row_off, buf.data(), buf.size())) return false;
            }
        }
    }
    // 2. tail rows [E/r, P/r) of a late anchor.
    if (P > E && a_rows) {
        size_t off = 0;
        for (size_t ri = 0; ri < layout_.regions.size(); ++ri) {
            const RegionSpec& r = layout_.regions[ri];
            if (!is_compressed(r.kind)) continue;
            const uint32_t cr = std::max<uint32_t>(r.ratio, 1u);
            const uint64_t first = E / cr, last = P / cr;
            const uint64_t len = (last - first) * r.row_stride;
            if (len && !queue_write(ri, first * r.row_stride, a_rows->data() + off, static_cast<size_t>(len)))
                return false;
            // Borrowed images can be longer than P. Skip their extra rows, never upload them.
            off += static_cast<size_t>((source.rows_end / cr - first) * r.row_stride);
        }
    }
    // 3. anchor state (Window rings + Pools + boundary Hidden at P).
    if (!a_state || a_state->size() != fixed) return fail("invalid fixed restore image");
    if (io.write_batch) {
        for (size_t ri = 0; ri < layout_.regions.size(); ++ri) {
            const RegionSpec& r = layout_.regions[ri];
            if (!is_fixed(r.kind)) continue;
            if (!queue_write(ri, 0, a_state->data() + I.state_off[ri], static_cast<size_t>(r.bytes))) return false;
        }
        if (!flush_batch()) return false;
    } else {
        for (size_t ri = 0; ri < layout_.regions.size();) {
            const auto& r = layout_.regions[ri];
            if (!is_fixed(r.kind)) { ++ri; continue; }
            // Never join across an image, a compressed region or a source gap.
            // Keep each broadcast within the backend's 4 MiB staging window.
            size_t limit = ri + 1;
            uint64_t bytes = r.bytes;
            while (io.write_fixed_run && limit < layout_.regions.size()) {
                const auto& next = layout_.regions[limit];
                if (!is_fixed(next.kind) || I.state_off[limit] != I.state_off[ri] + bytes ||
                    bytes + next.bytes > (4u << 20)) break;
                if (!current()) return fail("restore slot changed");
                bytes += next.bytes;
                ++limit;
            }
            if (limit == ri + 1) {
                if (!put(ri, 0, a_state->data() + I.state_off[ri], r.bytes)) return false;
                ++ri;
                continue;
            }
            // A gap on even one destination rank shortens the run. Read back
            // each original range separately so the verification budget is unchanged.
            while (ri < limit) {
                if (!prepare()) return false;
                const size_t end = io.write_fixed_run(layout_, ri, limit, a_state->data() + I.state_off[ri], why);
                if (!end) return false;
                if (end <= ri || end > limit) return fail("invalid fixed restore run");
                ++plan.write_calls;
                for (; ri < end; ++ri) {
                    if (!current()) return fail("restore slot changed");
                    if (!read_back(ri, 0, a_state->data() + I.state_off[ri], layout_.regions[ri].bytes)) return false;
                }
            }
        }
    }
    if (!current()) return fail("restore slot changed before drain");
    if (finish && !finish(plan, why)) return false;

    // Commit against the same physical checkpoint. IDs/generations never recycle;
    // pinned turn state is itself a unique identity, even after clear + recapture.
    lk.lock();
    ChunkNode* anchor = I.find(source.owner);
    if (!current() || !anchor) return fail("restore invalidated before commit");
    Turn* restored_turn = nullptr;
    if (source.gen) {
        if (!anchor->anchor || anchor->anchor->gen != source.gen) return fail("restore anchor replaced");
    } else {
        for (Turn& t : anchor->turns) if (t.state == a_state) restored_turn = &t;
        if (!restored_turn) return fail("restore turn evicted");
    }
    const uint64_t now = ++I.clock;
    for (ChunkNode* n = anchor; n != I.root; n = n->parent) {
        n->last = now;
        if (I.segmented && (!n->anchor || I.matches(*n->anchor, tokens, P))) n->hot = true;
    }
    if (restored_turn) {
        restored_turn->last = now;
        restored_turn->hot = I.segmented;
    }
    // What a later save may build on without reading it again: the replay writes from net_skipped_tokens on.
    const ChunkNode* line = anchor;
    while (line != I.root && line->depth * C > plan.net_skipped_tokens) line = line->parent;
    plan.lineage = line->id;
    I.balance();
    ++I.st.hits;
    I.st.hit_tokens += P;
    I.st.miss_tokens += n_tokens - P;
    I.st.restored_chunks += depth;
    I.st.restored_tokens += P;
    I.st.net_skipped_tokens += plan.net_skipped_tokens;
    I.st.replay_tokens += plan.replay_tokens;
    if (out) *out = plan;
    return true;
}

bool PrefixCache::save_chunk(const int32_t* prompt, uint32_t prompt_len, uint32_t chunk_start, StateIO& io,
                             bool capture_window, std::string* why, uint32_t anchor_flags, SaveCursor* cursor) {
    std::lock_guard<std::mutex> lk(mu_);
    PrefixCacheImpl& I = *impl_;
    auto fail = [&](const std::string& m) {
        if (why) *why = m;
        return false;
    };
    if (capacity_bytes_ == 0) return true;  // disabled / invalid layout: no-op
    std::string rw;
    const auto fail_read = [&]() {  // device read failed or the single-copy guard refused the capture
        if (is_rank_divergence(rw)) ++I.st.rank_mismatches;
        return fail(rw);
    };
    if (!prompt) return fail("save_chunk: null prompt");
    const uint32_t C = layout_.chunk_tokens;
    if (C == 0 || chunk_start % C != 0) return fail("save_chunk: chunk_start is not chunk aligned");
    if (uint64_t(chunk_start) + C > prompt_len) return fail("save_chunk: chunk exceeds prompt length");

    ChunkNode* const start = I.resume(cursor, prompt, prompt_len, chunk_start / C);
    ChunkNode* parent = start;
    std::vector<uint8_t> data;
    ChunkKey key;
    ChunkNode* n = nullptr;
    // From the last chunk this run is known to stand on: every further one must hold the rows now on the cards.
    for (uint32_t off = parent->depth * C; off < chunk_start; off += C) {
        if (!I.live_child(parent, prompt + off, io, &n, &key, &data, &rw)) return fail_read();
        if (!n) return fail("save_chunk: parent chunk chain is not cached");
        parent = n;
    }
    const uint32_t E = chunk_start + C;
    const bool want_anchor = capture_window && layout_.has_anchor_state();
    if (!I.live_child(parent, prompt + chunk_start, io, &n, &key, &data, &rw)) return fail_read();
    if (n) {
        // Refresh only the prefix just traversed. Consecutive saves have parent == start.
        for (ChunkNode* p = parent; p != start; p = p->parent) p->last = n->last;
    } else {
        const uint64_t need = uint64_t(data.size()) + uint64_t(C) * sizeof(int32_t);
        if (!I.reserve(need, parent, nullptr))
            return fail("prefix cache capacity " + std::to_string(capacity_bytes_) + " cannot hold another chunk");
        n = I.add_node(parent, key, prompt + chunk_start, std::move(data));
    }
    I.remember(cursor, prompt, prompt_len, n);
    if (!want_anchor || (n->anchor && n->anchor->pos == E) || layout_.anchor_state_bytes() > I.capacity) return true;
    // Exact anchor at P == E (replaces a missing or late anchor).
    std::vector<uint8_t> rows, state;
    if (!I.read_anchor(E, E, io, &rows, &state, &rw)) return fail_read();
    const uint64_t old = n->anchor && n->anchor->state ? n->anchor->state->size() : 0;
    const uint64_t need = state.size() > old ? state.size() - old : 0;
    if (!I.reserve(need, n, n)) return true;  // the rows stay cached; this boundary just has no anchor
    I.install_anchor(n, E, anchor_flags, nullptr, std::move(rows), std::move(state));
    return true;
}

bool PrefixCache::save_committed(const int32_t* tokens, uint32_t n_tokens, StateIO& io, uint32_t anchor_flags,
                                 std::string* why, bool turn_boundary, SaveCursor* cursor, ExactPrediction exact) {
    std::lock_guard<std::mutex> lk(mu_);
    PrefixCacheImpl& I = *impl_;
    if (capacity_bytes_ == 0) return true;
    if (!tokens) {
        if (why) *why = "save_committed: null tokens";
        return false;
    }
    const uint32_t C = layout_.chunk_tokens;
    if (!n_tokens || (!turn_boundary && n_tokens < C)) return true;
    std::string rw;
    const auto fail_read = [&]() {
        if (is_rank_divergence(rw)) ++I.st.rank_mismatches;
        if (why) *why = rw;
        return false;
    };
    const uint32_t full = n_tokens / C, P = n_tokens;
    ChunkNode* cur = I.resume(cursor, tokens, n_tokens, full);
    for (uint32_t k = cur->depth; k < full; ++k) {
        const int32_t* t = tokens + size_t(k) * C;
        std::vector<uint8_t> data;
        ChunkKey key;
        ChunkNode* child = nullptr;
        if (!I.live_child(cur, t, io, &child, &key, &data, &rw)) return fail_read();
        if (child) {
            cur = child;
            continue;
        }
        if (!I.reserve(uint64_t(data.size()) + uint64_t(C) * sizeof(int32_t), cur, nullptr)) {
            if (why) *why = "prefix cache capacity cannot hold the committed chain";
            return true;
        }
        cur = I.add_node(cur, key, t, std::move(data));
    }
    I.remember(cursor, tokens, n_tokens, cur);
    if (!layout_.has_anchor_state() || layout_.anchor_state_bytes() > I.capacity) return true;
    const uint32_t E = full * C;
    if (!turn_boundary || !exact.fingerprint || exact.exact_n_tokens != P || exact.exact_next_token < 0) exact = {};
    // Token identity alone cannot attest immutable chunks inherited via the
    // cursor, trie or a promoted partial turn. Compare every completed region
    // with the live execution, including the final row at aligned boundaries.
    if (exact.exact_valid && layout_.chunk_data_bytes()) {
        std::vector<uint8_t> live;
        for (auto* node = cur; node != I.root; node = node->parent) {
            const uint32_t end = node->depth * C;
            if (node->data) {
                if (!I.read_rows(end - C, end, io, &live, &rw)) return fail_read();
                if (live == *node->data) continue;
            }
            // Mismatch or spilled chunk: revoke even an earlier prediction for P.
            if (cur->anchor && cur->anchor->pos == P && I.matches(*cur->anchor, tokens, P))
                cur->anchor->exact = {};
            if (auto* t = I.longest_turn(cur, tokens, P); t && t->tail.size() == P - E) t->exact = {};
            return true;
        }
    }
    // A prior decode may already own this exact tail as a late anchor.
    // Refresh it in place rather than letting it shadow a new turn at the same P.
    const bool replace = exact.exact_valid && cur->anchor && cur->anchor->pos == P &&
                         I.matches(*cur->anchor, tokens, P);
    if (turn_boundary && P > E && !replace) return I.save_turn(cur, tokens, P, anchor_flags, io, why, exact);
    if (cur->anchor && !replace) {
        const AnchorRec& a = *cur->anchor;
        if (a.pos == E) return true;
        // A late anchor that is still a prefix of this conversation keeps serving it; otherwise the newest
        // conversation wins (a stale tail would never match the follow-up turn of this sequence).
        if (P != E && a.pos <= P &&
            std::memcmp(a.tail.data(), tokens + E, size_t(a.pos - E) * sizeof(int32_t)) == 0)
            return true;
    }
    std::vector<uint8_t> rows, state;
    if (!I.read_anchor(E, P, io, &rows, &state, &rw)) return fail_read();
    const uint64_t need = rows.size() + state.size() + uint64_t(P - E) * sizeof(int32_t);
    if ((!replace || !cur->anchor->in_ram()) && !I.reserve(need, cur, cur)) return true;
    I.install_anchor(cur, P, anchor_flags, tokens + E, std::move(rows), std::move(state), exact);
    return true;
}

void PrefixCache::clear() {
    std::unique_lock<std::mutex> lk(mu_);
    PrefixCacheImpl& I = *impl_;
    for (const auto& job : I.jobs) I.writer_bytes -= job.payload_bytes();
    I.jobs.clear();
    I.idle_cv.wait(lk, [&] { return I.busy == 0; });
    for (auto& kv : I.nodes) {
        ChunkNode* n = kv.second.get();
        if (n == I.root) continue;
        I.drop_data_file(n);
        I.drop_anchor_files(n);
    }
    for (auto it = I.nodes.begin(); it != I.nodes.end();) {
        if (it->second.get() == I.root) {
            ++it;
        } else {
            it = I.nodes.erase(it);
        }
    }
    I.root->children.clear();
    I.root->turns.clear();
    I.root->ram = 0;
    I.root->last = 0;
    I.bytes_used = 0;
    I.disk_bytes = 0;
}

uint64_t PrefixCache::rank_mismatches() const {
    std::lock_guard<std::mutex> lk(mu_);
    return impl_->st.rank_mismatches;
}

Stats PrefixCache::stats() const {
    std::lock_guard<std::mutex> lk(mu_);
    const PrefixCacheImpl& I = *impl_;
    Stats s = I.st;
    s.nodes = I.nodes.empty() ? 0u : static_cast<uint32_t>(I.nodes.size() - 1);
    s.data_bytes = 0;
    s.win_bytes = 0;
    for (const auto& kv : I.nodes) {
        const ChunkNode* n = kv.second.get();
        for (const Turn& t : n->turns) {
            if (t.rows) s.data_bytes += t.rows->size();
            s.win_bytes += t.state->size();
        }
        if (n->data) s.data_bytes += n->data->size();
        if (n->anchor && n->anchor->state) s.win_bytes += n->anchor->state->size();
    }
    if (I.segmented) {
        const auto seg = I.segment([](Recency&, uint64_t) {});
        s.protected_entries = seg.hot;
        s.protected_bytes = seg.bytes;
    }
    s.logical_bytes = I.bytes_used;
    s.capacity_bytes = capacity_bytes_;
    s.disk_bytes = I.disk_bytes;
    s.disk_cap_bytes = I.disk_cap;
    return s;
}

bool PrefixCache::check_invariants() const {
    std::lock_guard<std::mutex> lk(mu_);
    const PrefixCacheImpl& I = *impl_;
    if (!I.root || capacity_bytes_ > kHardCapBytes) return false;
    uint64_t sum = 0;
    std::unordered_set<const ChunkNode*> seen;
    seen.insert(I.root);
    const uint32_t C = layout_.chunk_tokens;
    for (const auto& kv : I.nodes) {
        const ChunkNode* n = kv.second.get();
        if (kv.first != n->id) return false;
        for (const Turn& t : n->turns) {
            if (t.tail.empty() || t.tail.size() >= C || !t.state || t.state->size() != layout_.anchor_state_bytes())
                return false;
            if (!t.rows || t.rows->size() != layout_.tail_rows_bytes(0, uint32_t(t.tail.size()))) return false;
        }
        if (PrefixCacheImpl::compute_ram(n) != n->ram) return false;
        sum += n->ram;
        if (n == I.root) {
            if (n->parent || n->depth != 0 || !n->tokens.empty() || n->data || n->anchor) return false;
            continue;
        }
        if (!n->parent || !seen.insert(n).second) return false;
        if (n->tokens.size() != C) return false;
        if (n->depth != n->parent->depth + 1) return false;
        auto it = n->parent->children.find(n->key);
        if (it == n->parent->children.end() || it->second != n) return false;
        const ChunkKey tk = hash_chunk(n->tokens.data(), C);
        if (tk.h0 != n->key.h0 || (n->data && !(content_key(tk, *n->data) == n->key))) return false;
        if (!(chain_of(n->parent == I.root ? ChunkKey{} : n->parent->chain, n->key) == n->chain)) return false;
        if (n->data && n->data->size() != layout_.chunk_data_bytes()) return false;
        if (!n->data && !n->data_on_disk) return false;  // rows must live somewhere
        if (n->data_on_disk && n->data_file.empty()) return false;
        if (n->anchor) {
            const uint32_t E = n->depth * C;
            const auto& a = *n->anchor;
            if (a.pos < E || a.pos >= E + C || a.tail.size() != a.pos - E) return false;
            if (!a.in_ram() && !a.on_disk) return false;
            if (a.state && a.state->size() != layout_.anchor_state_bytes()) return false;
            if (a.in_ram() && (a.rows ? a.rows->size() : 0) != layout_.tail_rows_bytes(E, a.pos)) return false;
        }
    }
    for (const auto& kv : I.nodes) {
        const ChunkNode* n = kv.second.get();
        for (const auto& ch : n->children)
            if (!ch.second || ch.second->parent != n || !(ch.first == ch.second->key)) return false;
    }
    const auto seg = I.segment([](Recency&, uint64_t) {});
    if (seg.hot > seg.entries / 2 || seg.bytes > I.capacity / 2) return false;
    return sum == I.bytes_used && I.bytes_used <= I.capacity && I.writer_bytes <= PrefixCacheImpl::kWriterBudget &&
           I.st.restore_reserved_bytes <= PrefixCacheImpl::kRestoreBudget &&
           I.bytes_used + I.writer_bytes + I.st.restore_reserved_bytes <= kHardCapBytes &&
           (I.disk_cap == 0 || I.disk_bytes <= I.disk_cap);
}

uint64_t parse_cache_gib_bytes(const char* value) {
    if (!value || !*value) return kDefaultCapBytes;
    std::string s = trim_copy(value);
    if (s.empty()) return kDefaultCapBytes;
    errno = 0;
    char* end = nullptr;
    const double gib = std::strtod(s.c_str(), &end);
    if (errno != 0 || end == s.c_str() || !end || *end != '\0' || !(gib > 0.0)) return kDefaultCapBytes;
    const long double bytes = static_cast<long double>(gib) * static_cast<long double>(kGiB);
    if (bytes >= static_cast<long double>(kHardCapBytes)) return kHardCapBytes;
    const uint64_t rounded = static_cast<uint64_t>(bytes);
    return rounded ? rounded : 1ull;
}

std::string parse_spill_dir(const char* value) {
    if (!value || !*value) return {};
    std::string s = trim_copy(value);
    if (s.empty()) return {};
    const std::string low = lower_copy(s);
    if (low == "0" || low == "off" || low == "false" || low == "no") return {};
    if (low == "1" || low == "on" || low == "true" || low == "yes" || low == "auto") return kDefaultSpillDir;
    return s;
}

std::string resolve_spill_dir(const char* vj_prefix_cache_dir, const char* vegajet_prefix_cache_spill) {
    const std::string spill = vegajet_prefix_cache_spill ? trim_copy(vegajet_prefix_cache_spill) : std::string();
    const std::string low = lower_copy(spill);
    if (low == "0" || low == "off" || low == "false" || low == "no") return {};  // explicit opt-out always wins
    const std::string dir = vj_prefix_cache_dir ? trim_copy(vj_prefix_cache_dir) : std::string();
    if (!dir.empty()) {
        const std::string dlow = lower_copy(dir);
        if (dlow == "0" || dlow == "off" || dlow == "false" || dlow == "no") return {};
        return dir;
    }
    if (spill.empty()) return kDefaultSpillDir;  // zero-flag default: persistent spill ON
    return parse_spill_dir(spill.c_str());
}

size_t prefill_span(const int32_t* ids, size_t n, size_t pos, size_t limit) {
    if (pos >= n) return 0;
    limit = std::min({limit, n - pos, kChunkTokens - pos % kChunkTokens});
    for (size_t i = 1; i < limit; ++i)
        if (turn_boundary(ids, n, pos + i)) return i;
    return limit;
}

bool record_accepted(std::vector<int32_t>* lineage, int32_t token, int32_t eos, const std::vector<int32_t>& stop) {
    if (lineage) lineage->push_back(token);
    return token == eos || std::find(stop.begin(), stop.end(), token) != stop.end();
}

size_t committed_count(const int32_t* ids, size_t accepted, int32_t eos, const std::vector<int32_t>& stop) {
    for (size_t i = 0; i < accepted; ++i)
        if (record_accepted(nullptr, ids[i], eos, stop)) return i + 1;
    return accepted;
}

ResumePoint resume_after_restore(const RestorePlan& plan, const int32_t* prompt, uint32_t prompt_len,
                                 bool dspark_plan) {
    ResumePoint rp;
    if (plan.anchor_tokens == 0 || prompt_len == 0 || !prompt) return rp;
    rp.prefix_start = plan.anchor_tokens >= prompt_len ? prompt_len - 1u : plan.anchor_tokens;
    if (plan.exact_next_token >= 0 && plan.matched_tokens == prompt_len && plan.anchor_tokens == prompt_len &&
        plan.net_skipped_tokens == prompt_len && !plan.replay_tokens) {
        rp.prefix_start = prompt_len;
        rp.exact_next_token = plan.exact_next_token;
    }
    rp.seed_dspark = dspark_plan && (plan.anchor_flags & kAnchorDsparkSeeded) && rp.prefix_start > 0;
    if (rp.seed_dspark) {
        rp.dspark_end = rp.prefix_start;
        rp.dspark_consumed = prompt[rp.prefix_start - 1];
    }
    return rp;
}

}  // namespace vegajet::prefix12g

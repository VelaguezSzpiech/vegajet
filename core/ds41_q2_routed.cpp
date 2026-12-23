// SPDX-License-Identifier: AGPL-3.0-only
// VJ_Q2G64 routed-expert overlay / load-time repack (see core/ds41_q2_routed.hpp).
// Compiled with -ffp-contract=off: the T3 decode and the quantiser are bit-exact mirrors of
// tools/repack_t3_to_q2.py (t3_rotated, quantize_q2_opt).
#include "core/ds41_q2_routed.hpp"
#include "core/vjpack_manifest.hpp"
#include "ops/kernels/vj_ds41_fitq_dot4_hdr.hip"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <functional>
#include <limits>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>

namespace ds41q2 {
namespace {
using namespace vjq2ffn;
bool set(std::string* why, const std::string& m) { if (why) *why = m; return false; }

bool parse_uint(const char* s, unsigned long max, unsigned long* out) {
    if (!s || !*s || *s == '-' || *s == '+') return false;
    char* end = nullptr;
    errno = 0;
    const unsigned long v = std::strtoul(s, &end, 10);
    if (*end || errno || v > max) return false;
    *out = v;
    return true;
}

bool parse_layers(const char* s, std::vector<std::pair<int, int>>* out) {
    std::string all(s);
    if (all.empty()) return false;
    size_t pos = 0;
    while (pos <= all.size()) {
        const size_t comma = all.find(',', pos);
        const std::string item = all.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos);
        const size_t dash = item.find('-');
        unsigned long a = 0, b = 0;
        if (dash == std::string::npos) {
            if (!parse_uint(item.c_str(), 4095, &a)) return false;
            b = a;
        } else if (!parse_uint(item.substr(0, dash).c_str(), 4095, &a) ||
                   !parse_uint(item.substr(dash + 1).c_str(), 4095, &b) || b < a) {
            return false;
        }
        out->emplace_back(int(a), int(b));
        if (comma == std::string::npos) break;
        pos = comma + 1;
    }
    return !out->empty();
}

float half_float(uint16_t h) { return vjq2ffn::ref::half_to_float(h); }
} // namespace

bool Config::layer_on(int layer) const {
    if (!enabled || layer < 0) return false;
    if (layers.empty()) return true;
    for (auto [a, b] : layers)
        if (layer >= a && layer <= b) return true;
    return false;
}

Config parse(const char* overlay, const char* repack, const char* layers, const char* threads) {
    Config c;
    const bool rp = repack && !std::strcmp(repack, "1");
    if (repack && !rp && std::strcmp(repack, "0")) {
        c.error = std::string("VJ_DS41_Q2_REPACK_AT_LOAD must be 0 or 1, got '") + repack + "'";
        return c;
    }
    if (overlay && !*overlay) {
        c.error = "VJ_DS41_Q2_ROUTED_OVERLAY is empty";
        return c;
    }
    if (overlay && rp) {
        c.error = "VJ_DS41_Q2_ROUTED_OVERLAY and VJ_DS41_Q2_REPACK_AT_LOAD=1 are exclusive";
        return c;
    }
    if (!overlay && !rp) {
        if (layers || threads) c.error = "VJ_DS41_Q2_LAYERS/REPACK_THREADS require VJ_DS41_Q2_ROUTED_OVERLAY or VJ_DS41_Q2_REPACK_AT_LOAD=1";
        return c;
    }
    if (layers && !parse_layers(layers, &c.layers)) {
        c.error = std::string("VJ_DS41_Q2_LAYERS must be a,b-c,... (0..4095), got '") + layers + "'";
        return c;
    }
    unsigned long t = 0;
    if (threads && (!parse_uint(threads, 1024, &t) || !t)) {
        c.error = std::string("VJ_DS41_Q2_REPACK_THREADS must be 1..1024, got '") + threads + "'";
        return c;
    }
    c.threads = unsigned(t);
    if (overlay) {
        struct stat st{};
        std::string path = overlay;
        if (::stat(overlay, &st) == 0 && S_ISDIR(st.st_mode)) path += std::string("/") + kOverlayFile;
        if (::stat(path.c_str(), &st) != 0 || !S_ISREG(st.st_mode)) {
            c.error = "VJ_DS41_Q2_ROUTED_OVERLAY: no overlay file at '" + path + "'";
            return c;
        }
        c.overlay = path;
    }
    c.repack = rp;
    c.enabled = true;
    return c;
}

Config from_env() {
    return parse(std::getenv("VJ_DS41_Q2_ROUTED_OVERLAY"), std::getenv("VJ_DS41_Q2_REPACK_AT_LOAD"),
                 std::getenv("VJ_DS41_Q2_LAYERS"), std::getenv("VJ_DS41_Q2_REPACK_THREADS"));
}

const Config& config() {
    static const Config c = from_env();
    return c;
}

std::string describe(const Config& c) {
    if (!c.enabled) return "off";
    std::string s = c.repack ? "source=repack-at-load" : "source=overlay:" + c.overlay;
    s += " layers=";
    if (c.layers.empty()) s += "all";
    for (size_t i = 0; i < c.layers.size(); ++i) {
        if (i) s += ",";
        s += std::to_string(c.layers[i].first);
        if (c.layers[i].second != c.layers[i].first) s += "-" + std::to_string(c.layers[i].second);
    }
    return s + " (BOUNDED-QUALITY VJ_Q2G64 2.25 bpw)";
}

// ---------------------------------------------------------------- geometry
bool kind_of(const std::string& bank, U* kind) {
    const auto ends = [&](const char* s) {
        const size_t n = std::strlen(s);
        return bank.size() >= n && !bank.compare(bank.size() - n, n, s);
    };
    if (ends(".ffn_gate_exps.weight")) *kind = kGate;
    else if (ends(".ffn_up_exps.weight")) *kind = kUp;
    else if (ends(".ffn_down_exps.weight")) *kind = kDown;
    else return false;
    return true;
}
U rows_of(U kind) { return kind == kDown ? dim : inter; }
U cols_of(U kind) { return kind == kDown ? inter : dim; }
uint64_t t3_expert_bytes(U kind) { return vegajet::vjpack::manifest::fitq_t3_bytes(rows_of(kind), cols_of(kind)); }
uint64_t q2_expert_bytes(U kind) { return kind == kDown ? dn_expert_bytes : gu_expert_bytes; }
uint64_t q2_bank_bytes(U kind, uint64_t experts) {
    return experts * q2_expert_bytes(kind) + (kind == kDown ? kSignTail : 0);
}
void rank_slice(U kind, U rank, uint64_t* r0, uint64_t* r1, uint64_t* c0, uint64_t* c1) {
    if (kind == kDown) { *r0 = 0; *r1 = dim; *c0 = uint64_t(rank) * inter; *c1 = *c0 + inter; }
    else { *r0 = uint64_t(rank) * inter; *r1 = *r0 + inter; *c0 = 0; *c1 = 0; }
}

// ---------------------------------------------------------------- T3 -> Q2
void decode_t3_rows(const uint8_t* rec, U rows, U cols, U r0, U nrows, float* w) {
    constexpr float centre = 32347.f / 256.f;
    const float unit = vegajet::vjpack::manifest::kFitqT3Unit;
    const uint64_t scales = uint64_t(rows) / 16 * (cols / 16) * 96;
    for (U i = 0; i < nrows; ++i) {
        const U r = r0 + i;
        uint16_t hs;
        std::memcpy(&hs, rec + scales + 2 * uint64_t(r), 2);
        const float s = half_float(hs);
        for (U cb = 0; cb < cols / 16; ++cb) {
            U ring[24];
            std::memcpy(ring, rec + (uint64_t(r / 16) * (cols / 16) + cb) * 96, 96);
            const auto q = fitq_hdr::ring_decode_t3(ring, r % 16);
            const U qs[4] = {q.q0, q.q1, q.q2, q.q3};
            for (U j = 0; j < 16; ++j) {
                const U u = ((qs[j / 4] >> (8 * (j % 4))) & 255u) ^ 0x80u; // unsigned trellis byte
                w[uint64_t(i) * cols + cb * 16 + j] = ((float(u) - centre) * unit) * s;
            }
        }
    }
}

uint16_t f16_rne(double x) {
    if (!(x > 0)) return 0;
    int e = 0;
    (void)std::frexp(x, &e); // x = m 2^e, m in [0.5, 1)
    if (e + 14 >= 1) {
        double r = std::nearbyint(std::ldexp(x, 11 - e)); // [1024, 2048]
        if (r == 2048.0) { r = 1024.0; ++e; }
        const int E = e + 14;
        if (E >= 31) return 0x7c00; // never for x <= 65504
        return uint16_t((E << 10) | (int(r) - 1024));
    }
    return uint16_t(std::nearbyint(std::ldexp(x, 24))); // subnormal (1024 -> the smallest normal)
}

void quantize_group(const float* w, uint8_t* codes, uint16_t* scale) {
    double a[group], v[group], c[group];
    for (U j = 0; j < group; ++j) a[j] = v[j] = std::fabs(double(w[j]));
    std::sort(v, v + group, std::greater<double>());
    double run = 0;
    for (U i = 0; i < group; ++i) { run += v[i]; c[i] = run; }
    const double total = c[group - 1];
    double best_gain = -std::numeric_limits<double>::infinity(), best = 0;
    uint16_t best_bits = 0;
    for (U m = 0; m <= group; ++m) {
        const double prefix = m ? c[m - 1] : 0.0;
        const double n = total + 2.0 * prefix, d = 64.0 + 8.0 * double(m);
        const uint16_t bits = f16_rne(std::min(n / d, 65504.0));
        const double s = double(half_float(bits));
        const double gain = s * (2.0 * n - s * d);
        if (gain > best_gain) { best_gain = gain; best = s; best_bits = bits; }
    }
    for (U j = 0; j < group; ++j) {
        const U outer = a[j] > 2.0 * best ? 1u : 0u;
        codes[j] = uint8_t(w[j] < 0.f ? 1u - outer : 2u + outer);
    }
    *scale = best_bits;
}

void transcode_expert(const uint8_t* t3, U kind, uint8_t* q2) {
    const U rows = rows_of(kind), cols = cols_of(kind), groups = cols / group, packs = (groups + pack - 1) / pack;
    const uint64_t block = uint64_t(lanes) * (groups * 16 + packs * 16);
    std::vector<float> w(uint64_t(lanes) * cols);
    uint8_t codes[group];
    for (U b = 0; b < rows / lanes; ++b) {
        decode_t3_rows(t3, rows, cols, b * lanes, lanes, w.data());
        uint8_t* blk = q2 + b * block;
        std::memset(blk, 0, block);
        for (U lane = 0; lane < lanes; ++lane)
            for (U g = 0; g < groups; ++g) {
                uint16_t s;
                quantize_group(w.data() + uint64_t(lane) * cols + g * group, codes, &s);
                U words[4] = {0, 0, 0, 0};
                for (U j = 0; j < group; ++j) words[j >> 4] |= U(codes[j]) << (8 * (j & 3) + 2 * ((j >> 2) & 3));
                std::memcpy(blk + (uint64_t(g) * lanes + lane) * 16, words, 16);
                std::memcpy(blk + uint64_t(groups) * lanes * 16 + (uint64_t(g / pack) * lanes + lane) * 16 + (g % pack) * 2, &s, 2);
            }
    }
}

bool transcode_bank(const std::vector<uint8_t>& t3, U kind, uint64_t experts, std::vector<uint8_t>* q2,
                    unsigned threads, std::string* why) {
    const uint64_t tail = kind == kDown ? kSignTail : 0, in = t3_expert_bytes(kind), out = q2_expert_bytes(kind);
    if (!q2 || kind > kDown || !experts || experts > 384 || t3.size() != experts * in + tail)
        return set(why, "Q2 repack: T3 bank size/geometry mismatch");
    q2->assign(experts * out + tail, 0);
    if (tail) std::memcpy(q2->data() + experts * out, t3.data() + experts * in, tail);
    unsigned n = threads ? threads : std::max(1u, std::thread::hardware_concurrency());
    n = unsigned(std::min<uint64_t>(n, experts));
    std::atomic<uint64_t> next{0};
    std::atomic<bool> failed{false};
    const auto work = [&]() noexcept {
        try {
            for (uint64_t e; !failed.load(std::memory_order_relaxed) && (e = next.fetch_add(1)) < experts;)
                transcode_expert(t3.data() + e * in, kind, q2->data() + e * out);
        } catch (...) {
            failed = true; // e.g. bad_alloc: reported below, never std::terminate
        }
    };
    std::vector<std::thread> pool;
    try {
        for (unsigned i = 1; i < n; ++i) pool.emplace_back(work);
    } catch (...) {
        // Fewer workers than asked for: the ones that started (and this thread) finish the bank.
    }
    work();
    for (auto& t : pool) t.join();
    if (failed) return set(why, "Q2 repack: transcode failed (host memory?)");
    return true;
}

// ---------------------------------------------------------------- overlay
uint64_t checksum(const uint8_t* p, size_t n) {
    uint64_t h = 0x9E3779B97F4A7C15ull ^ uint64_t(n);
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        uint64_t w;
        std::memcpy(&w, p + i, 8);
        h = (h ^ w) * 0x100000001B3ull;
        h ^= h >> 32;
    }
    for (; i < n; ++i) h = (h ^ p[i]) * 0x100000001B3ull;
    return h ^ (h >> 29);
}

namespace {
bool pread_all(int fd, void* dst, uint64_t n, uint64_t off) {
    auto* p = static_cast<uint8_t*>(dst);
    while (n) {
        const ssize_t r = ::pread(fd, p, size_t(std::min<uint64_t>(n, 1ull << 30)), off_t(off));
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) return false;
        p += r; n -= uint64_t(r); off += uint64_t(r);
    }
    return true;
}
bool pwrite_all(int fd, const void* src, uint64_t n, uint64_t off) {
    const auto* p = static_cast<const uint8_t*>(src);
    while (n) {
        const ssize_t r = ::pwrite(fd, p, size_t(std::min<uint64_t>(n, 1ull << 30)), off_t(off));
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) return false;
        p += r; n -= uint64_t(r); off += uint64_t(r);
    }
    return true;
}
uint64_t align4k(uint64_t x) { return (x + 4095) & ~uint64_t(4095); }
} // namespace

bool Overlay::open(const std::string& path, std::string* why) {
    path_ = path;
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) return set(why, "Q2 overlay: cannot open " + path);
    struct stat st{};
    bool ok = ::fstat(fd, &st) == 0 && pread_all(fd, &head_, sizeof head_, 0);
    ok = ok && !std::memcmp(head_.magic, "VJQ2OVL1", 8) && head_.version == kOverlayVersion &&
         head_.abi == vjq2ffn::abi_v1 && head_.quantizer == kQuantOpt && head_.count && head_.count <= 65536 &&
         head_.index_offset == sizeof head_ && head_.file_bytes == uint64_t(st.st_size) &&
         head_.data_offset >= head_.index_offset + uint64_t(head_.count) * sizeof(OverlayEntry) &&
         head_.data_offset <= head_.file_bytes;
    if (ok) {
        entries_.resize(head_.count);
        ok = pread_all(fd, entries_.data(), entries_.size() * sizeof(OverlayEntry), head_.index_offset);
    }
    ::close(fd);
    if (!ok) return set(why, "Q2 overlay: bad header/index in " + path + " (expected VJQ2OVL1 v" + std::to_string(kOverlayVersion) + ", abi Q2F1, opt quantiser; rebuild older overlays with vj_q2_overlay)");
    for (const auto& e : entries_) {
        U kind = 0;
        if (!std::memchr(e.name, 0, sizeof e.name) || !kind_of(e.name, &kind) || kind != e.kind ||
            e.offset < head_.data_offset || e.bytes != q2_bank_bytes(e.kind, e.experts) ||
            e.offset > head_.file_bytes || e.bytes > head_.file_bytes - e.offset || e.rank > 2)
            return set(why, "Q2 overlay: corrupt entry in " + path);
    }
    return true;
}

const OverlayEntry* Overlay::find(const std::string& name, U rank) const {
    for (const auto& e : entries_)
        if (e.rank == rank && name == e.name) return &e;
    return nullptr;
}

bool Overlay::read(const std::string& name, U rank, int layer, U experts, uint64_t r0, uint64_t r1, uint64_t c0,
                   uint64_t c1, uint64_t source_fp, std::vector<uint8_t>* out, std::string* why) const {
    const auto* e = find(name, rank);
    if (!e) return set(why, "Q2 overlay: no entry for " + name + " rank " + std::to_string(rank));
    if (e->layer != layer || e->experts != experts || e->r0 != r0 || e->r1 != r1 || e->c0 != c0 || e->c1 != c1)
        return set(why, "Q2 overlay: " + name + " rank " + std::to_string(rank) + " geometry differs from this load");
    if (e->source_fp != source_fp)
        return set(why, "Q2 overlay: " + name + " was built from a different T3 pack (source fingerprint)");
    const int fd = ::open(path_.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) return set(why, "Q2 overlay: cannot reopen " + path_);
    out->resize(e->bytes);
    const bool ok = pread_all(fd, out->data(), e->bytes, e->offset);
    ::close(fd);
    if (!ok) return set(why, "Q2 overlay: short read of " + name);
    if (checksum(out->data(), out->size()) != e->checksum)
        return set(why, "Q2 overlay: checksum mismatch for " + name + " rank " + std::to_string(rank));
    return true;
}

const Overlay* overlay(std::string* why) {
    static Overlay ov;
    static std::string err;
    static const bool ok = [] {
        const auto& c = config();
        if (!c.enabled || c.overlay.empty()) { err = "Q2 overlay not configured"; return false; }
        return ov.open(c.overlay, &err);
    }();
    if (!ok) { set(why, err); return nullptr; }
    return &ov;
}

bool OverlayWriter::open(const std::string& path, U expected, std::string* why) {
    if (!expected || expected > 65536) return set(why, "Q2 overlay writer: bad entry count");
    struct stat st{};
    if (::stat(path.c_str(), &st) == 0) return set(why, "Q2 overlay writer: refusing to overwrite " + path);
    path_ = path;
    tmp_ = path + ".partial";
    fd_ = ::open(tmp_.c_str(), O_CREAT | O_EXCL | O_WRONLY | O_CLOEXEC, 0644);
    if (fd_ < 0) return set(why, "Q2 overlay writer: cannot create " + tmp_);
    expected_ = expected;
    pos_ = align4k(sizeof(OverlayHeader) + uint64_t(expected) * sizeof(OverlayEntry));
    return true;
}

bool OverlayWriter::add(OverlayEntry e, const std::vector<uint8_t>& payload, std::string* why) {
    if (fd_ < 0 || entries_.size() >= expected_ || payload.size() != e.bytes ||
        e.bytes != q2_bank_bytes(e.kind, e.experts))
        return set(why, "Q2 overlay writer: bad entry");
    e.offset = pos_;
    e.checksum = checksum(payload.data(), payload.size());
    if (!pwrite_all(fd_, payload.data(), payload.size(), pos_)) return set(why, "Q2 overlay writer: write failed");
    pos_ = align4k(pos_ + payload.size());
    entries_.push_back(e);
    return true;
}

bool OverlayWriter::finish(std::string* why) {
    if (fd_ < 0 || entries_.size() != expected_) return set(why, "Q2 overlay writer: incomplete");
    OverlayHeader h{};
    std::memcpy(h.magic, "VJQ2OVL1", 8);
    h.version = kOverlayVersion;
    h.abi = vjq2ffn::abi_v1;
    h.quantizer = kQuantOpt;
    h.count = expected_;
    h.index_offset = sizeof h;
    h.data_offset = align4k(sizeof h + uint64_t(expected_) * sizeof(OverlayEntry));
    h.file_bytes = pos_;
    bool ok = ::ftruncate(fd_, off_t(pos_)) == 0 &&
              pwrite_all(fd_, entries_.data(), entries_.size() * sizeof(OverlayEntry), sizeof h) &&
              pwrite_all(fd_, &h, sizeof h, 0) && ::fsync(fd_) == 0;
    ok = ::close(fd_) == 0 && ok;
    fd_ = -1;
    if (!ok || ::rename(tmp_.c_str(), path_.c_str()) != 0) return set(why, "Q2 overlay writer: finalize failed");
    return true;
}

OverlayWriter::~OverlayWriter() {
    if (fd_ >= 0) {
        ::close(fd_);
        ::unlink(tmp_.c_str());
    }
}
} // namespace ds41q2

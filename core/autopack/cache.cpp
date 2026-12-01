// SPDX-License-Identifier: AGPL-3.0-only
#include "core/autopack/cache.hpp"
#include "core/hsaco_bundle.hpp"
#include "core/json_lite.hpp"
#include "core/vj_error.hpp"
#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fcntl.h>
#include <iomanip>
#include <limits>
#include <sstream>
#include <sys/stat.h>
#include <unistd.h>

namespace vegajet::pack::cache {
namespace {
constexpr char magic[] = "VJPACK\r\n";
constexpr size_t header_size = 24, checksum_size = 32;
constexpr size_t max_json = 4ull << 20;
struct Fd { int n; ~Fd() { if (n >= 0) ::close(n); } };
[[noreturn]] void invalid(const std::string& s) { throw Error(ErrorCode::Config, s); }
[[noreturn]] void io(const std::string& s) { throw Error(ErrorCode::Io, s); }
std::string hash(const uint8_t* p, size_t n) { return bundle::to_hex(bundle::sha256(p, n)); }
bool hex(const std::string& s) {
    return s.size() == 64 && s.find_first_not_of("0123456789abcdef") == std::string::npos;
}
void put(std::string& s, uint64_t n, unsigned width) {
    for (unsigned i = 0; i < width; ++i) s += char((n >> (8*i)) & 255);
}
uint64_t get(const std::string& s, size_t pos, unsigned width) {
    uint64_t n = 0;
    for (unsigned i = 0; i < width; ++i) n |= uint64_t(uint8_t(s[pos+i])) << (8*i);
    return n;
}
void field(std::string& s, const std::string& v) { put(s, v.size(), 8); s += v; }
void number(std::string& s, double v) {
    static_assert(sizeof(v) == sizeof(uint64_t));
    uint64_t bits; std::memcpy(&bits, &v, sizeof(bits)); put(s, bits, 8);
}
bool bounded_json(std::string_view text, json::Value& out) {
    // json_lite is recursive: bound nesting before invoking it on cache input.
    unsigned depth = 0;
    bool quoted = false, escaped = false;
    for (char c : text) {
        if (quoted) {
            if (escaped) escaped = false;
            else if (c == '\\') escaped = true;
            else if (c == '"') quoted = false;
        } else if (c == '"') quoted = true;
        else if (c == '{' || c == '[') { if (++depth > 64) return false; }
        else if (c == '}' || c == ']') { if (!depth) return false; --depth; }
    }
    return !depth && !quoted && json::parse(text, out);
}
void identity_valid(const Identity& i) {
    json::Value v;
    if (!hex(i.model_hash) || !hex(i.hardware_hash) || i.planner_version != kPlannerVersion ||
        (!i.placement_hash.empty() && !hex(i.placement_hash)) || i.plan_json.size() > max_json || !bounded_json(i.plan_json, v) || !v.is_object())
        invalid("Invalid cache identity, planner version or plan JSON object");
}
const json::Value& member(const json::Value& v, const char* name, json::Value::Type type) {
    const auto* p = v.get(name);
    if (!p || p->type != type) invalid(std::string("Invalid manifest field: ") + name);
    return *p;
}
std::string str(const json::Value& v, const char* name) { return member(v, name, json::Value::Type::String).str; }
uint64_t integer(const json::Value& v, const char* name) {
    double n = member(v, name, json::Value::Type::Number).num;
    if (!std::isfinite(n) || n < 0 || n > kMaxFileBytes || std::floor(n) != n) invalid("Invalid manifest integer");
    return uint64_t(n);
}
uint64_t align(uint64_t n) { return (n + kAlignment - 1) / kAlignment * kAlignment; }
void read_exact(int fd, char* p, size_t n, uint64_t offset) {
    while (n) {
        ssize_t got = ::pread(fd, p, n, off_t(offset));
        if (got < 0 && errno == EINTR) continue;
        if (got <= 0) io("Short cache/source read");
        p += got; n -= size_t(got); offset += uint64_t(got);
    }
}
} // namespace
std::string digest(const std::string& bytes) { return hash(reinterpret_cast<const uint8_t*>(bytes.data()), bytes.size()); }
std::string model_identity(const GgufFile& f) {
    if (!f.data_offset() || f.data_offset() > (64ull << 20)) invalid("Metadata identity exceeds 64 MiB limit");
    Fd fd{::open(f.path().c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW)};
    if (fd.n < 0) io("Cannot open model identity source");
    struct stat st{};
    if (::fstat(fd.n, &st) || uint64_t(st.st_size) != f.file_size()) io("Model changed during metadata read");
    std::string bytes(size_t(f.data_offset()), '\0');
    read_exact(fd.n, bytes.data(), bytes.size(), 0);
    return digest(bytes);
}
std::string hardware_identity(const hw::Profile& p) {
    std::string s = "VJ hardware identity 1";
    put(s, p.schema, 4); field(s, p.arch); put(s, p.measured, 1); put(s, p.gpus.size(), 8);
    for (const auto& g : p.gpus) {
        put(s, g.index, 4); field(s, g.unique_id); put(s, g.cu, 4); put(s, g.vram_bytes, 8);
        put(s, uint64_t(g.mem), 1); put(s, g.bus_bits, 4);
        for (double v : {g.mem_clock_mhz, g.sclk_ghz, g.bw_gbs, g.power_cap_w, g.eta}) number(s, v);
        put(s, g.p2p.size(), 8);
        for (const auto& link : g.p2p) { put(s, uint64_t(link.kind), 1); number(s, link.gbs); number(s, link.latency_us); }
    }
    return digest(s);
}
std::string key(const Identity& i) {
    identity_valid(i);
    std::string s = "VJ cache key";
    put(s, kVersion, 4); put(s, i.planner_version, 4);
    field(s, i.model_hash); field(s, i.hardware_hash); field(s, i.plan_json); field(s, i.placement_hash);
    return digest(s);
}
std::string directory(const std::string& override_dir) {
    auto env = [](const char* p) { return p ? std::string(p) : std::string(); };
    if (!override_dir.empty()) return override_dir;
    auto s = env(std::getenv("VEGAJET_CACHE_DIR")); if (!s.empty()) return s;
    s = env(std::getenv("XDG_CACHE_HOME")); if (!s.empty()) return s + "/vegajet/packs";
    s = env(std::getenv("HOME")); if (!s.empty()) return s + "/.cache/vegajet/packs";
    invalid("No cache directory: set VEGAJET_CACHE_DIR or XDG_CACHE_HOME");
}
std::string path(const Identity& i, const std::string& dir) { return (std::filesystem::path(directory(dir)) / (key(i) + ".vjpack")).string(); }
void write(const std::string& target, const Pack& pack) {
    identity_valid(pack.identity);
    if (pack.ranks.empty() || pack.ranks.size() > hw::kMaxGpus) invalid("Invalid cache rank count");
    json::Value placement;
    if (pack.placement_json.size() > max_json || !bounded_json(pack.placement_json, placement) || !placement.is_object())
        invalid("Invalid placement JSON object");
    if (pack.placement_json == "{}" ? !pack.identity.placement_hash.empty() :
        digest(pack.placement_json) != pack.identity.placement_hash) invalid("Placement identity mismatch");
    using json::quote;
    std::string manifest = "{\"model_hash\":" + quote(pack.identity.model_hash) + ",\"hardware_hash\":" + quote(pack.identity.hardware_hash)
        + ",\"plan_json\":" + quote(pack.identity.plan_json) + ",\"placement_json\":" + quote(pack.placement_json) + ",\"ranks\":[";
    // Fixed first payload boundary leaves space for the bounded manifest.
    uint64_t offset = align(header_size + max_json);
    std::vector<uint64_t> offsets;
    for (const auto& rank : pack.ranks) {
        if (!hex(rank.card_digest) || rank.isa.empty() || rank.isa.size() > 64 || (rank.bytes.empty() && pack.placement_json == "{}") ||
            rank.bytes.size() > kMaxFileBytes - checksum_size || offset > kMaxFileBytes - rank.bytes.size() - checksum_size)
            invalid("Invalid or oversized cache shard");
        offsets.push_back(offset);
        if (offsets.size() > 1) manifest += ',';
        manifest += "{\"card_digest\":" + quote(rank.card_digest) + ",\"isa\":" + quote(rank.isa)
            + ",\"offset\":" + std::to_string(offset) + ",\"bytes\":" + std::to_string(rank.bytes.size())
            + ",\"sha256\":" + quote(hash(rank.bytes.data(), rank.bytes.size())) + '}';
        offset = align(offset + rank.bytes.size());
    }
    manifest += "]}";
    if (manifest.size() > max_json) invalid("Cache manifest too large");
    std::string bytes(magic, 8); put(bytes, kVersion, 4); put(bytes, pack.identity.planner_version, 4); put(bytes, manifest.size(), 8);
    bytes += manifest;
    for (size_t r = 0; r < pack.ranks.size(); ++r) {
        bytes.resize(size_t(offsets[r]), '\0');
        bytes.append(reinterpret_cast<const char*>(pack.ranks[r].bytes.data()), pack.ranks[r].bytes.size());
    }
    const auto checksum = bundle::sha256(reinterpret_cast<const uint8_t*>(bytes.data()), bytes.size());
    bytes.append(reinterpret_cast<const char*>(checksum.data()), checksum.size());
    std::filesystem::path dest(target);
    std::error_code ec;
    const auto parent = dest.has_parent_path() ? dest.parent_path() : std::filesystem::path(".");
    std::filesystem::create_directories(parent, ec);
    if (ec) io("Cannot create cache directory");
    std::string tmp = (parent / (dest.filename().string() + ".tmp.XXXXXX")).string();
    Fd fd{::mkstemp(tmp.data())};
    if (fd.n < 0) io("Cannot create exclusive temporary cache");
    try {
        size_t pos = 0;
        while (pos < bytes.size()) {
            ssize_t n = ::write(fd.n, bytes.data() + pos, bytes.size() - pos);
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) io("Cannot write cache");
            pos += size_t(n);
        }
        if (::fsync(fd.n)) io("Cannot sync cache");
        if (::rename(tmp.c_str(), target.c_str())) io("Cannot publish cache");
        Fd dir{::open(parent.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC)};
        if (dir.n < 0 || ::fsync(dir.n)) io("Cannot sync cache directory");
    } catch (...) { ::unlink(tmp.c_str()); throw; }
}
static Lookup read_impl(const std::string& filename, const Identity* expected, Pack& out, std::string& why) {
    why.clear();
    Fd fd{::open(filename.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW)};
    if (fd.n < 0) { why = "Cannot open cache"; return errno == ENOENT ? Lookup::Miss : Lookup::IoError; }
    try {
        struct stat st{};
        if (::fstat(fd.n, &st)) io("Cannot size cache");
        if (!S_ISREG(st.st_mode) || st.st_size < off_t(header_size + checksum_size) || uint64_t(st.st_size) > kMaxFileBytes)
            invalid("Invalid cache file size/type");
        std::string bytes(size_t(st.st_size), '\0');
        read_exact(fd.n, bytes.data(), bytes.size(), 0);
        if (bytes.compare(0, 8, magic, 8)) invalid("Invalid cache magic");
        const size_t end = bytes.size() - checksum_size;
        const auto checksum = bundle::sha256(reinterpret_cast<const uint8_t*>(bytes.data()), end);
        if (std::memcmp(checksum.data(), bytes.data() + end, checksum_size)) invalid("Cache checksum mismatch");
        if (get(bytes, 8, 4) != kVersion || get(bytes, 12, 4) != (expected ? expected->planner_version : kPlannerVersion)) {
            why = "Cache or planner version mismatch"; return Lookup::Stale;
        }
        const uint64_t len = get(bytes, 16, 8);
        if (len > max_json || len > end - header_size) invalid("Invalid cache manifest length");
        json::Value manifest;
        if (!bounded_json(std::string_view(bytes.data() + header_size, size_t(len)), manifest) || !manifest.is_object()) invalid("Invalid manifest JSON");
        Pack parsed;
        parsed.identity = {str(manifest, "model_hash"), str(manifest, "hardware_hash"), str(manifest, "plan_json"), uint32_t(get(bytes, 12, 4)), {}};
        identity_valid(parsed.identity);
        parsed.placement_json = str(manifest, "placement_json");
        if (parsed.placement_json != "{}") parsed.identity.placement_hash = digest(parsed.placement_json);
        json::Value placement;
        if (!bounded_json(parsed.placement_json, placement) || !placement.is_object()) invalid("Invalid placement JSON object");
        const auto& ranks = member(manifest, "ranks", json::Value::Type::Array).arr;
        if (ranks.empty() || ranks.size() > hw::kMaxGpus) invalid("Invalid manifest rank count");
        uint64_t previous_end = header_size + len;
        for (const auto& rank : ranks) {
            Shard shard{str(rank, "card_digest"), str(rank, "isa"), {}};
            const auto offset = integer(rank, "offset"), size = integer(rank, "bytes");
            if (!hex(shard.card_digest) || shard.isa.empty() || shard.isa.size() > 64 || (!size && parsed.placement_json == "{}") || offset % kAlignment ||
                offset < previous_end || offset > end || size > end - offset) invalid("Invalid shard bounds/identity/alignment");
            if (hash(reinterpret_cast<const uint8_t*>(bytes.data() + offset), size) != str(rank, "sha256")) invalid("Shard checksum mismatch");
            shard.bytes.assign(bytes.begin() + offset, bytes.begin() + offset + size);
            parsed.ranks.push_back(std::move(shard));
            previous_end = offset + size;
        }
        if (previous_end != end) invalid("Trailing cache data");
        if (expected && key(parsed.identity) != key(*expected)) { why = "Model, hardware or plan identity mismatch"; return Lookup::Stale; }
        out = std::move(parsed);
        return Lookup::Hit;
    } catch (const Error& e) { why = e.what(); return e.code() == ErrorCode::Io ? Lookup::IoError : Lookup::Corrupt; }
}
Lookup read(const std::string& filename, const Identity& expected, Pack& out, std::string& why) {
    return read_impl(filename, &expected, out, why);
}
Lookup inspect(const std::string& filename, Pack& out, std::string& why) {
    return read_impl(filename, nullptr, out, why);
}
Lookup validate(const std::string& filename, const Identity& expected, std::string& why) {
    Pack ignored;
    return read(filename, expected, ignored, why);
}
} // namespace vegajet::pack::cache

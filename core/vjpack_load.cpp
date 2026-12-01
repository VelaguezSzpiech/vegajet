// SPDX-License-Identifier: AGPL-3.0-only
// VJ-201 load-time pack hook: selection, validation and call planning for a `.vjpack` (see
// include/vegajet/vjpack_load.hpp). No device, no source decode, no requantization: it reads the pack's manifest
// through the same reader the writer publishes (core/autopack/planes.cpp) and answers questions about it.
#include "vegajet/vjpack_load.hpp"

#include "core/autopack/cache.hpp"
#include "core/autopack/planes.hpp"
#include "core/gguf_reader.hpp"
#include "core/json_lite.hpp"
#include "core/quant_repacker.hpp"

#include "core/hsaco_bundle.hpp"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <exception>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

namespace vegajet::pack::vjload {
namespace {

// Container constants of the writer (core/autopack/planes.cpp): 24-byte header, trailing 32-byte digest, and a
// manifest the writer refuses beyond 64 MiB.
constexpr uint32_t kMaxTp = 8;
constexpr size_t kHeaderBytes = 24;
constexpr size_t kShaBytes = bundle::kSha256Bytes;
constexpr uint64_t kMaxManifestBytes = 64ull << 20;

std::string join_map(const std::vector<uint32_t>& begin, const std::vector<uint32_t>& rows) {
    std::string s;
    for (size_t i = 0; i < begin.size(); ++i) {
        if (i) s += ' ';
        s += std::to_string(begin[i]) + "/" + std::to_string(i < rows.size() ? rows[i] : 0u);
    }
    return s.empty() ? "<none>" : s;
}

// The native row strides the runner's own upload allocates for one call's geometry. VJ_Q4_A8 quantizes the
// column window: raw QS row = ceil(cols/2), TCC selection on that (:486-487). VJ_Q8_DP4A keeps int8 columns:
// raw row = cols, layout stride straight from select_tcc_layout, fp16 scale words are not a U4 nibble sum, so
// the runner takes lay.stride_bytes as is (:629-631). Bytes per row of the dm/ds plane: C/32 x 4 (q4a8) or 2 (q8).
bool native_strides(bool q8, uint64_t cols, uint64_t* qs_stride, uint64_t* dm_stride) {
    if (!cols || cols % 32u != 0u || cols > UINT32_MAX) return false;
    const uint64_t raw = q8 ? cols : (cols + 1u) / 2u;
    const uint64_t stride = quant::select_tcc_layout(uint32_t(raw)).stride_bytes;
    if (!stride) return false;
    *qs_stride = stride;
    *dm_stride = (cols / 32u) * (q8 ? 2u : 4u);
    return true;
}

bool read_at(int fd, void* dst, size_t n, uint64_t offset) {
    uint8_t* p = static_cast<uint8_t*>(dst);
    while (n) {
        const ssize_t got = ::pread(fd, p, n, off_t(offset));
        if (got < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (got == 0) return false;
        p += got;
        n -= size_t(got);
        offset += uint64_t(got);
    }
    return true;
}

} // namespace

std::string resolve_pack_path(const char* env_value, const std::string& flag_value) {
    if (!flag_value.empty()) return flag_value;
    if (!env_value) return std::string();
    const std::string s(env_value);
    if (s.find_first_not_of(" \t\n") == std::string::npos) return std::string();
    return s;
}

bool pack_selection_changed(const char* previous, const char* name) {
    const std::string now = name && name[0] ? name : "";
    const std::string before = previous ? previous : "";
    if (now.empty()) return !before.empty();
    return before != now;
}

const char* skip_name(Skip s) {
    switch (s) {
        case Skip::Ok: return "served";
        case Skip::NotPacked: return "not in pack";
        case Skip::Sub4: return "SUB4/MiLo sidecar active";
        case Skip::TccXor: return "TCC xor layout active";
        case Skip::Fwht: return "FWHT-rotated twin requested";
        case Skip::Dot8Ab: return "--dot8-ab active";
        case Skip::NotIndexed: return "indexed row list";
    }
    return "?";
}

bool usable(const Mode& m) { return !(m.sub4 || m.tcc_xor || m.dot8_ab); }

SplitCheck split_match(const char* what, const std::vector<uint32_t>& pack_begin, const std::vector<uint32_t>& pack_rows,
                       const std::vector<uint32_t>& runner_begin, const std::vector<uint32_t>& runner_rows) {
    const std::string p = join_map(pack_begin, pack_rows), r = join_map(runner_begin, runner_rows);
    SplitCheck c;
    c.ok = pack_begin == runner_begin && pack_rows == runner_rows && !pack_begin.empty();
    c.detail = std::string(what) + ": pack " + p + " vs runner " + r;
    return c;
}

bool bind(const Loaded& p, const LoadMaps& r, const std::string& source_identity, std::string& error) {
    auto refuse = [&](const std::string& why) {
        error = "VJ-201 pack " + p.path + ": " + why;
        return false;
    };
    if (!p.tp || p.tp > kMaxTp) return refuse("pack tp out of range");
    if (!r.tp || r.tp > kMaxTp) return refuse("runner tp out of range");
    if (p.tp != r.tp)
        return refuse("tp mismatch: the pack was written for TP=" + std::to_string(p.tp) + ", this load runs TP=" +
                      std::to_string(r.tp) + " (rewrite the pack at TP=" + std::to_string(r.tp) + ")");
    if (source_identity.empty())
        return refuse("this load has no source identity to compare the pack with");
    if (source_identity != p.model_hash)
        return refuse("model digest mismatch: the pack records model_hash " + p.model_hash + ", this GGUF is " +
                      source_identity);
    for (size_t rank = 0; rank < p.ranks.size(); ++rank) {
        const auto& g = p.ranks[rank];
        uint32_t voc_begin = 0, voc_rows = 0, ff_begin = 0, ff_rows = 0;
        for (const auto& x : g) {
            if (x.tensor == "token_embd.weight" || x.tensor == "output.weight") {
                voc_begin = uint32_t(x.first);
                voc_rows = uint32_t(x.rows);
            } else if (x.tensor.find("ffn_gate_shexp.weight") != std::string::npos) {
                ff_begin = uint32_t(x.first);
                ff_rows = uint32_t(x.rows);
            }
        }
        const std::string where = "rank " + std::to_string(rank);
        if (voc_rows && (rank >= r.voc_begin.size() || voc_begin != r.voc_begin[rank] || voc_rows != r.voc_rows[rank])) {
            const SplitCheck c = split_match("LM-head (vocab) row split", {voc_begin}, {voc_rows},
                                             rank < r.voc_begin.size() ? std::vector<uint32_t>{r.voc_begin[rank]} : std::vector<uint32_t>{},
                                             rank < r.voc_rows.size() ? std::vector<uint32_t>{r.voc_rows[rank]} : std::vector<uint32_t>{});
            return refuse("row split mismatch, " + where + ", " + c.detail +
                          " - refusing rather than loading the wrong rows");
        }
        if (ff_rows && (rank >= r.ff_begin.size() || ff_begin != r.ff_begin[rank] || ff_rows != r.ff_rows[rank])) {
            const SplitCheck c = split_match("shared-expert (ff) row split", {ff_begin}, {ff_rows},
                                             rank < r.ff_begin.size() ? std::vector<uint32_t>{r.ff_begin[rank]} : std::vector<uint32_t>{},
                                             rank < r.ff_rows.size() ? std::vector<uint32_t>{r.ff_rows[rank]} : std::vector<uint32_t>{});
            return refuse("row split mismatch, " + where + ", " + c.detail +
                          " - refusing rather than loading the wrong rows");
        }
        // GDN value map: the pack stores one contiguous run of attn_gate rows per (block, rank); the runner's
        // gdn_v_rows[rank] (ornith_gpu.cpp:1567-1575) is the rank's value-head list at the same width.
        uint32_t pack_v_rows = 0;
        for (const auto& x : g)
            if (x.tensor.find("attn_gate.weight") != std::string::npos)
                pack_v_rows = std::max(pack_v_rows, uint32_t(x.rows));
        if (rank < r.gdn_v_rows.size() && r.gdn_v_rows[rank] &&
            (pack_v_rows == 0 || r.gdn_v_rows[rank] % pack_v_rows != 0))
            return refuse("row split mismatch, " + where + ", GDN value rows: pack run " +
                          std::to_string(pack_v_rows) + " rows vs runner " + std::to_string(r.gdn_v_rows[rank]) +
                          " rows - refusing rather than loading the wrong rows");
    }
    if (p.ranks.size() < r.tp)
        return refuse("pack has " + std::to_string(p.ranks.size()) + " rank blobs, TP=" + std::to_string(r.tp));
    // Rank bandwidths are only the split's input: the per-rank row maps compared above are the split itself, and a
    // profile whose measured numbers moved while the split stayed the same still binds. A split that moved refuses.
    error.clear();
    return true;
}

Plan plan_call(const Loaded& pk, const Mode& m, uint32_t rank, const std::string& tensor, uint64_t first, uint64_t rows,
               uint64_t cb, uint64_t cols, bool q8, bool fwht_twin, bool indexed_rows) {
    Plan p;
    p.pack = nullptr;
    if (m.sub4) return p.skip = Skip::Sub4, p;
    if (m.tcc_xor) return p.skip = Skip::TccXor, p;
    if (m.dot8_ab) return p.skip = Skip::Dot8Ab, p;
    if (fwht_twin) return p.skip = Skip::Fwht, p;
    if (indexed_rows) return p.skip = Skip::NotIndexed, p;
    if (rank >= pk.ranks.size()) return p.skip = Skip::NotPacked, p;
    uint64_t qs_stride = 0, dm_stride = 0;
    if (!native_strides(q8, cols, &qs_stride, &dm_stride)) return p.skip = Skip::NotPacked, p;
    for (const auto& g : pk.ranks[rank]) {
        if (g.tensor != tensor || g.first != first || g.rows != rows || g.cb != cb || g.cols != cols) continue;
        // The pack's plane must be exactly the layout this call allocates: same strides, same plane sizes.
        if (g.qs_stride != qs_stride || g.dm_stride != dm_stride) return p.skip = Skip::NotPacked, p;
        p.skip = Skip::Ok;
        p.rank = rank;
        p.rows = uint32_t(rows);
        p.cols = uint32_t(cols);
        p.qs_stride = qs_stride;
        p.dm_stride = dm_stride;
        p.q8 = q8;
        p.pack = &pk;
        return p;
    }
    return p.skip = Skip::NotPacked, p;
}


// Container + layout identity of one pack: magic/version, manifest JSON (bounded), the rank blobs, and the native
// group directory the writer emitted. `bind` then decides whether it is THIS load's pack.
bool open_pack(const std::string& path, Loaded& out, std::string& error) {
    out = Loaded{};
    out.path = path;
    auto refuse = [&](const std::string& why) {
        error = "VJ-201 pack " + path + ": " + why;
        out = Loaded{};
        return false;
    };
    if (path.empty()) return refuse("empty path");
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) return refuse(std::string("cannot open: ") + std::strerror(errno));
    struct stat st{};
    if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || uint64_t(st.st_size) < kHeaderBytes + kShaBytes) {
        ::close(fd);
        return refuse("not a regular .vjpack file");
    }
    const uint64_t file_size = uint64_t(st.st_size), end = file_size - kShaBytes;
    std::string raw;
    uint8_t hdr[kHeaderBytes];
    bool ok = read_at(fd, hdr, sizeof(hdr), 0);
    uint64_t mlen = 0;
    if (ok) {
        ok = std::memcmp(hdr, "VJPACK\r\n", 8) == 0;
        if (!ok) error = "invalid .vjpack magic";
    }
    if (ok) {
        const uint32_t version = uint32_t(hdr[8] | (hdr[9] << 8) | (hdr[10] << 16) | (uint32_t(hdr[11]) << 24));
        if (version != 2u) { ok = false; error = "unsupported .vjpack version " + std::to_string(version); }
    }
    if (ok) {
        for (unsigned i = 0; i < 8; ++i) mlen |= uint64_t(hdr[16 + i]) << (8u * i);
        if (!mlen || mlen > kMaxManifestBytes || mlen > end - kHeaderBytes) { ok = false; error = "invalid manifest length"; }
    }
    if (ok) {
        raw.assign(size_t(mlen), '\0');
        ok = read_at(fd, raw.data(), raw.size(), kHeaderBytes);
        if (!ok) error = "truncated manifest";
    }
    ::close(fd);
    if (!ok) return refuse(error);

    json::Value man;
    if (!json::parse(raw, man) || !man.is_object()) return refuse("invalid manifest JSON");
    auto str = [&](const json::Value& v, const char* k, std::string& o) {
        const auto* x = v.get(k);
        if (!x || !x->is_string()) return false;
        o = x->str;
        return true;
    };
    auto num = [&](const json::Value& v, const char* k, uint64_t& o) {
        const auto* x = v.get(k);
        if (!x || !x->is_number() || x->num < 0 || std::floor(x->num) != x->num) return false;
        o = uint64_t(x->num);
        return true;
    };
    uint64_t tp = 0;
    if (!str(man, "model_hash", out.model_hash) || !str(man, "layout_hash", out.layout_hash) ||
        !num(man, "tp", tp))
        return refuse("manifest lacks model_hash/layout_hash/tp");
    if (!tp || tp > kMaxTp) return refuse("pack tp out of range");
    out.tp = uint32_t(tp);
    const auto* bw = man.get("rank_bw");
    if (!bw || !bw->is_array() || bw->arr.size() != out.tp) return refuse("manifest rank_bw does not match tp");
    for (const auto& b : bw->arr) {
        if (!b.is_number() || !(b.num > 0)) return refuse("manifest rank_bw entry invalid");
        out.rank_bw.push_back(b.num);
    }
    const auto* ranks = man.get("ranks");
    if (!ranks || !ranks->is_array() || ranks->arr.size() != out.tp) return refuse("manifest ranks do not match tp");
    uint64_t prev_end = kHeaderBytes + mlen;
    uint64_t cursor = (kHeaderBytes + mlen + kBlobAlignmentBytes - 1) / kBlobAlignmentBytes * kBlobAlignmentBytes;
    for (const auto& rv : ranks->arr) {
        uint64_t off = 0, bytes = 0;
        if (!rv.is_object() || !num(rv, "offset", off) || !num(rv, "bytes", bytes))
            return refuse("manifest rank blob entry invalid");
        if (off % kBlobAlignmentBytes || off < prev_end || off > end || bytes > end - off)
            return refuse("rank blob extent invalid");
        prev_end = off + bytes;
        // Every rank blob is padded to the same 2 MiB grid, so a later rank's offset follows its predecessor.
        if (off != cursor) return refuse("rank blob offsets are not the writer's contiguous 2 MiB layout");
        out.rank_offset.push_back(off);
        out.rank_bytes.push_back(bytes);
        cursor = off + ((bytes + kBlobAlignmentBytes - 1) / kBlobAlignmentBytes) * kBlobAlignmentBytes;
        std::vector<Loaded::Group> groups;
        const auto* tensors = rv.get("tensors");
        if (tensors && tensors->is_array()) {
            for (const auto& tv : tensors->arr) {
                Loaded::Group g;
                uint64_t off_g = 0, gbytes = 0;
                if (!tv.is_object() || !str(tv, "tensor", g.tensor) || !num(tv, "offset", off_g) ||
                    !num(tv, "bytes", gbytes) || !num(tv, "first", g.first) || !num(tv, "rows", g.rows) ||
                    !num(tv, "cb", g.cb) || !num(tv, "cols", g.cols) || !num(tv, "qs_stride", g.qs_stride) ||
                    !num(tv, "dm_stride", g.dm_stride) || !str(tv, "sha256", g.sha256))
                    return refuse("native group entry invalid");
                g.payload_offset = off_g;
                if (!g.rows || !g.cols || g.sha256.size() != 64 || off_g > bytes || gbytes > bytes - off_g ||
                    gbytes != g.rows * (g.qs_stride + g.dm_stride))
                    return refuse("native group geometry invalid");
                groups.push_back(std::move(g));
            }
        }
        out.ranks.push_back(std::move(groups));
    }
    return true;
}

uint64_t vram_bytes(const Plan& p) {
    if (p.skip != Skip::Ok) return 0;
    return p.rows * (p.qs_stride + p.dm_stride);
}

uint64_t abs_offset(const Loaded& pk, uint32_t rank, const Loaded::Group& g) {
    return pk.rank_offset.at(rank) + g.payload_offset;
}

bool read_group(const Loaded& pk, uint32_t rank, const Loaded::Group& g, void* dst, uint64_t bytes) {
    if (rank >= pk.rank_offset.size()) return false;
    const uint64_t n = pk.payload_bytes(g);
    if (bytes != n || g.payload_offset > pk.rank_bytes[rank] || n > pk.rank_bytes[rank] - g.payload_offset) return false;
    const int fd = ::open(pk.path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) return false;
    const bool ok = read_at(fd, dst, size_t(n), abs_offset(pk, rank, g));
    ::close(fd);
    return ok;
}

std::string group_digest(const std::string& bytes) {
    return bundle::to_hex(bundle::sha256(reinterpret_cast<const uint8_t*>(bytes.data()), bytes.size()));
}

bool verify_group(const Loaded& pk, uint32_t rank, const Loaded::Group& g, std::string& error) {
    error.clear();
    if (rank >= pk.rank_offset.size()) {
        error = "VJ-201 pack: rank out of range";
        return false;
    }
    const uint64_t n = pk.payload_bytes(g);
    std::string bytes(size_t(n), '\0');
    if (!read_group(pk, rank, g, bytes.data(), n)) {
        error = "VJ-201 pack: group outside its rank blob or unreadable: " + g.tensor;
        return false;
    }
    if (group_digest(bytes) != g.sha256) {
        error = "VJ-201 pack: SHA-256 mismatch (corrupted group) for " + g.tensor + " rank " + std::to_string(rank);
        return false;
    }
    return true;
}

void Report::note(const Plan& p, uint64_t fallback_row_bytes) {
    if (p.skip == Skip::Ok) {
        ++served_calls;
        served_bytes += vram_bytes(p);
    } else {
        ++fallback_calls;
        fallback_bytes += fallback_row_bytes;
    }
}

std::string report_line(const Loaded& pk, const Report& r) {
    char buf[512];
    std::snprintf(buf, sizeof(buf),
                  "[vjpack] pack=%s tp=%u groups_used=%llu/%llu uploaded_from_pack=%.1f MiB repacked=%.1f MiB "
                  "layout=%s",
                  pk.path.c_str(), pk.tp, (unsigned long long)r.served_calls,
                  (unsigned long long)(r.served_calls + r.fallback_calls),
                  double(r.served_bytes) / 1048576.0, double(r.fallback_bytes) / 1048576.0,
                  pk.layout_hash.substr(0, 12).c_str());
    return buf;
}

} // namespace vegajet::pack::vjload
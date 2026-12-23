// SPDX-License-Identifier: AGPL-3.0-only
// VJ-201 load-time pack hook: selection, validation and call planning for a `.vjpack` (see
// include/vegajet/vjpack_load.hpp). No device, no source decode, no requantization: it reads the pack's manifest
// through the same reader the writer publishes (core/autopack/planes.cpp) and answers questions about it.
//
// One pack group serves one upload call. The runner composes a call from its own `sources` (each a tensor plus a
// row run or row list) and one column count; a group records exactly that, segment by segment, so a call is
// served only when its segments and its native strides are the group's own.
#include "vegajet/vjpack_load.hpp"

#include "core/autopack/cache.hpp"
#include "core/autopack/planes.hpp"
#include "core/gguf_reader.hpp"
#include "core/json_lite.hpp"
#include "core/quant_repacker.hpp"

#include "core/hsaco_bundle.hpp"
#include "core/fast_load.hpp"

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

// Container constants of the writer (core/autopack/planes.cpp): 24-byte header, trailing 32-byte digest, format 3,
// and a manifest the writer refuses beyond 64 MiB.
constexpr uint32_t kMaxTp = 8;
constexpr uint32_t kPackFormat = 3;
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
// column window: raw QS row = ceil(cols/2), TCC selection on that (ornith_gpu.cpp:502-505). VJ_Q8_DP4A keeps int8
// columns: raw row = cols, layout stride straight from select_tcc_layout (:683-684). Bytes per row of the dm/ds
// plane: C/32 x 4 (q4a8) or C/32 x 2 (q8).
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
        case Skip::NotPacked: return "not-in-pack";
        case Skip::Sub4: return "SUB4-sidecar";
        case Skip::TccXor: return "TCC-xor";
        case Skip::Fwht: return "FWHT-twin";
        case Skip::Dot8Ab: return "dot8-ab";
        case Skip::NotIndexed: return "explicit-rows";
        case Skip::Segments: return "segments-split";
        case Skip::Stride: return "stride-mismatch";
    }
    return "?";
}

const char* kind_name(Kind k) {
    switch (k) {
        case Kind::Fused: return "fused";
        case Kind::Run: return "run";
        case Kind::List: return "list";
        case Kind::Expert: return "expert";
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
            if (x.kind == "fused") continue;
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
        // GDN value map: the pack's attn_gate segment of the fused gdn_qkv_gab group is the rank's value-row list;
        // its cardinality is the runner's gdn_v_rows[rank] (ornith_gpu.cpp:1552-1572).
        uint32_t pack_v_rows = 0;
        for (const auto& x : g) {
            for (const auto& sg : x.segs)
                if (sg.tensor.find("attn_gate.weight") != std::string::npos) pack_v_rows = std::max(pack_v_rows, uint32_t(sg.rows));
            if (x.segs.size() == 1u && x.tensor.find("attn_gate.weight") != std::string::npos)
                pack_v_rows = std::max(pack_v_rows, uint32_t(x.rows));
        }
        if (rank < r.gdn_v_rows.size() && r.gdn_v_rows[rank] && pack_v_rows && r.gdn_v_rows[rank] != pack_v_rows)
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

namespace {

// Does this segment record the runner's source `s` for a call of `cols` columns? Runs compare the row run;
// lists compare the explicit source rows in upload order.
bool seg_matches(const Loaded::Segment& g, const Source& s, uint64_t cols) {
    if (g.tensor != s.tensor) return false;
    if (!s.list() && g.kind == "list") return false;
    if (s.list()) {
        // A gathered (list) call. The writer records the gather two ways: an explicit list segment, or - for a
        // single-segment group, whose entry has no "calls" array - a run whose rows are exactly those the list
        // names (a contiguous list is the iota range of its first row; a non-contiguous list never matches a run,
        // only an explicit list segment). The planes of a contiguous run are byte-for-byte the planes of its iota
        // list, so serving one with the other keeps the byte identity; anything else is refused.
        if (g.kind == "list") return !g.row_list.empty() && g.row_list == s.row_list;
        if (s.row_list.empty()) return false;
        return g.kind == "run" && g.rows == s.row_list.size() && g.first == s.row_list.front() &&
               s.row_list.back() - s.row_list.front() + 1u == s.row_list.size();
    } else {
        if (g.kind != "run" || g.first != s.first || g.rows != s.rows) return false;
    }
    // The call packs one column width for every source; a segment's window must be the call's (a list segment
    // gathers whole rows of a row list, so its window is the call's too, never the run's `first`).
    return g.cols == cols && g.cb == s.cb;
}

// A multi-segment group is stored as "fused"; its native plane class is the call's (the entry was written by the
// same uploader the single-segment groups use), which is VJ_Q4_A8 for every call the runner fuses.
const char* group_kind(const Loaded::Group& g) { return g.kind == "fused" ? "q4a8" : g.kind.c_str(); }

bool group_matches(const Loaded::Group& g, const std::vector<Source>& src, uint64_t cols) {
    if (g.segs.size() != src.size()) return false;
    for (size_t i = 0; i < src.size(); ++i)
        if (!seg_matches(g.segs[i], src[i], cols)) return false;
    return true;
}

} // namespace

Source source_from_rows(const std::string& tensor, const std::vector<uint32_t>& rows, uint64_t cb, uint64_t cols) {
    Source x;
    x.tensor = tensor;
    x.cb = cb;
    x.cols = cols;
    x.rows = rows.size();
    if (!rows.empty()) x.first = rows.front();
    const bool contiguous = !rows.empty() && uint64_t(rows.back() - rows.front()) + 1u == rows.size();
    if (!contiguous) x.row_list = rows;
    return x;
}

namespace {

uint64_t call_rows(const std::vector<Source>& src) {
    uint64_t n = 0;
    for (const auto& s : src) n += s.list() ? s.row_list.size() : s.rows;
    return n;
}

} // namespace

Plan plan_call(const Loaded& pk, const Mode& m, uint32_t rank, const std::vector<Source>& src, bool q8, bool fwht_twin,
               bool indexed_rows, bool explicit_cols) {
    Plan p;
    p.pack = nullptr;
    if (m.sub4) return p.skip = Skip::Sub4, p;
    if (m.tcc_xor) return p.skip = Skip::TccXor, p;
    if (m.dot8_ab) return p.skip = Skip::Dot8Ab, p;
    if (indexed_rows) return p.skip = Skip::NotIndexed, p;
    if (explicit_cols) return p.skip = Skip::NotIndexed, p;
    if (src.empty()) return p.skip = Skip::NotPacked, p;
    if (fwht_twin) return p.skip = Skip::Fwht, p;
    if (rank >= pk.ranks.size()) return p.skip = Skip::NotPacked, p;
    // A VJ_Q8_DP4A call is one contiguous run; a q4a8 call packs one column count for all of its sources.
    const uint64_t cols = src.front().cols;
    if (!cols) return p.skip = Skip::NotPacked, p;
    for (const auto& s : src) {
        if (q8 && (s.list() || src.size() != 1u)) return p.skip = Skip::NotIndexed, p;
        if (!q8 && (!s.cols || s.cols != cols)) return p.skip = Skip::Segments, p;
    }
    uint64_t qs_stride = 0, dm_stride = 0;
    if (!native_strides(q8, cols, &qs_stride, &dm_stride)) return p.skip = Skip::NotPacked, p;
    const std::string kind = q8 ? "q8" : "q4a8";
    // The group whose segments are exactly this call's sources, in order, at this call's strides. "Stride" wins
    // over "Segments" when a matching group exists: a stride disagreement is never patched, it is refused.
    Skip best = Skip::NotPacked;
    for (size_t gi = 0; gi < pk.ranks[rank].size(); ++gi) {
        const auto& g = pk.ranks[rank][gi];
        if (group_kind(g) != kind) continue;
        if (!group_matches(g, src, cols)) continue;
        if (g.qs_stride != qs_stride || g.dm_stride != dm_stride) {
            best = Skip::Stride;
            continue;
        }
        p.skip = Skip::Ok;
        p.kind = src.size() > 1u ? Kind::Fused : (src.front().list() ? Kind::List : Kind::Run);
        p.rank = rank;
        p.rows = uint32_t(call_rows(src));
        p.cols = uint32_t(cols);
        p.qs_stride = qs_stride;
        p.dm_stride = dm_stride;
        p.q8 = q8;
        p.bytes = call_rows(src) * (qs_stride + dm_stride);
        p.pack = &pk;
        p.group.assign(1, uint32_t(gi));
        return p;
    }
    // Several stored groups would join to this one call: their concatenation may still be this call byte for
    // byte, but only if the call is a plain concatenation of whole stored groups (same kind and strides) whose
    // sources follow one another without a gap or overlap. Anything else stays unserved.
    if (src.size() > 1u && best == Skip::NotPacked) {
        std::vector<uint32_t> chain;
        size_t used = 0;
        bool strides_ok = true;
        for (size_t gi = 0; gi < pk.ranks[rank].size() && used < src.size(); ++gi) {
            const auto& g = pk.ranks[rank][gi];
            if (group_kind(g) != kind || g.segs.empty() || g.segs.size() > src.size() - used) continue;
            bool ok = true;
            for (size_t k = 0; k < g.segs.size(); ++k)
                if (!seg_matches(g.segs[k], src[used + k], cols)) ok = false;
            if (!ok) continue;
            if (g.qs_stride != qs_stride || g.dm_stride != dm_stride) strides_ok = false;
            chain.push_back(uint32_t(gi));
            used += g.segs.size();
        }
        if (chain.size() > 1u && used == src.size()) {
            if (!strides_ok) return p.skip = Skip::Stride, p;
            p.skip = Skip::Ok;
            p.kind = Kind::Fused;
            p.rank = rank;
            p.rows = uint32_t(call_rows(src));
            p.cols = uint32_t(cols);
            p.qs_stride = qs_stride;
            p.dm_stride = dm_stride;
            p.q8 = q8;
            p.bytes = call_rows(src) * (qs_stride + dm_stride);
            p.pack = &pk;
            p.group = std::move(chain);
            return p;
        }
    }
    p.skip = best;
    return p;
}

// Container + layout identity of one pack: magic/format, manifest JSON (bounded), the rank blobs, and the native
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
        out.format = version;
        if (version != kPackFormat) {
            ok = false;
            error = "pack format " + std::to_string(version) + " is not supported (this build reads format " +
                    std::to_string(kPackFormat) + "); rewrite it with vj_pack_write";
        }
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
                if (!tv.is_object() || !str(tv, "tensor", g.tensor) || !str(tv, "kind", g.kind) ||
                    !num(tv, "offset", off_g) || !num(tv, "bytes", gbytes) || !num(tv, "first", g.first) ||
                    !num(tv, "rows", g.rows) || !num(tv, "cb", g.cb) || !num(tv, "cols", g.cols) ||
                    !num(tv, "qs_stride", g.qs_stride) || !num(tv, "dm_stride", g.dm_stride) ||
                    !str(tv, "sha256", g.sha256))
                    return refuse("native group entry invalid");
                g.payload_offset = off_g;
                if (!g.rows || !g.cols || g.sha256.size() != 64 || off_g > bytes || gbytes > bytes - off_g ||
                    gbytes != g.rows * (g.qs_stride + g.dm_stride))
                    return refuse("native group geometry invalid");
                // Segments: "calls" for a multi-segment (fused) group; otherwise the entry's own single run/window.
                std::vector<Loaded::Segment> segs;
                const auto* calls = tv.get("calls");
                if (calls) {
                    if (!calls->is_array() || calls->arr.empty()) return refuse("group calls invalid");
                    for (const auto& cv : calls->arr) {
                        Loaded::Segment s;
                        if (!cv.is_object() || !str(cv, "tensor", s.tensor)) return refuse("call segment invalid");
                        std::string sk;
                        if (!str(cv, "seg", sk)) s.kind = "run";
                        else s.kind = sk;
                        if (s.kind == "list") {
                            const auto* rows = cv.get("src_rows");
                            if (!rows || !rows->is_array() || rows->arr.empty()) return refuse("call row list invalid");
                            for (const auto& r : rows->arr) {
                                if (!r.is_number() || r.num < 0 || std::floor(r.num) != r.num || r.num > 4294967295.0)
                                    return refuse("call row id invalid");
                                s.row_list.push_back(uint32_t(r.num));
                            }
                            s.rows = s.row_list.size();
                        } else if (s.kind == "run") {
                            if (!num(cv, "first", s.first) || !num(cv, "rows", s.rows) || !s.rows)
                                return refuse("call run invalid");
                        } else {
                            return refuse("unknown call segment kind " + s.kind);
                        }
                        const auto* cols_v = cv.get("columns");
                        if (!cols_v || !cols_v->is_array() || cols_v->arr.empty()) return refuse("call columns invalid");
                        uint64_t cb = 0, n = 0;
                        if (!num(cols_v->arr.front(), "cb", cb) || !num(cols_v->arr.front(), "cols", n) || !n)
                            return refuse("call column window invalid");
                        s.cb = cb;
                        s.cols = n;
                        segs.push_back(std::move(s));
                    }
                } else {
                    Loaded::Segment s;
                    s.tensor = g.tensor;
                    s.kind = "run";
                    s.first = g.first;
                    s.rows = g.rows;
                    s.cb = g.cb;
                    s.cols = g.cols;
                    segs.push_back(std::move(s));
                }
                uint64_t seg_total = 0;
                for (const auto& s : segs) seg_total += s.rows;
                if (seg_total != g.rows) return refuse("group segments do not add up to its rows: " + g.tensor);
                if (g.kind == "fused" && segs.size() < 2u) return refuse("a fused group needs two segments: " + g.tensor);
                g.segs = std::move(segs);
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
    const unsigned fthreads = fastload::env_threads();
    const bool ok = (fthreads >= 2 && n >= (1ull << 20))
                        ? fastload::parallel_pread(fd, dst, n, abs_offset(pk, rank, g), fthreads)
                        : read_at(fd, dst, size_t(n), abs_offset(pk, rank, g));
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

void Report::note(const Plan& p, uint64_t fallback_row_bytes, Skip skip) {
    const size_t k = size_t(p.kind) < kKinds ? size_t(p.kind) : 0;
    if (p.skip == Skip::Ok) {
        ++served_calls;
        ++served_by_kind[k];
        served_bytes += vram_bytes(p);
        served_bytes_by_kind[k] += vram_bytes(p);
    } else {
        ++fallback_calls;
        ++fallback_by_kind[k];
        fallback_bytes += fallback_row_bytes;
        fallback_bytes_by_kind[k] += fallback_row_bytes;
        const Skip why = p.skip != Skip::NotPacked ? p.skip : skip;
        ++skip_histogram[static_cast<size_t>(why) < kSkips ? size_t(why) : size_t(Skip::NotPacked)];
    }
}

std::string report_line(const Loaded& pk, const Report& r) {
    std::string kinds;
    for (size_t i = 0; i < Report::kKinds; ++i) {
        if (!r.served_by_kind[i] && !r.fallback_by_kind[i]) continue;
        char buf[96];
        std::snprintf(buf, sizeof(buf), "%s%s=%llu+%llu/%.1fMiB", kinds.empty() ? "" : " ", kind_name(Kind(i)),
                      (unsigned long long)r.served_by_kind[i], (unsigned long long)r.fallback_by_kind[i],
                      double(r.served_bytes_by_kind[i]) / 1048576.0);
        kinds += buf;
    }
    if (kinds.empty()) kinds = "-";
    std::string skips;
    for (size_t i = 0; i < Report::kSkips; ++i) {
        if (!r.skip_histogram[i] || Skip(i) == Skip::Ok) continue;
        if (!skips.empty()) skips += " ";
        skips += std::string(skip_name(Skip(i))) + "=" + std::to_string(r.skip_histogram[i]);
    }
    if (skips.empty()) skips = "-";
    char buf[1024];
    std::snprintf(buf, sizeof(buf),
                  "[vjpack] pack=%s tp=%u groups_used=%llu/%llu uploaded_from_pack=%.1f MiB repacked=%.1f MiB "
                  "kind[served/repacked]={%s} skip={%s} layout=%s",
                  pk.path.c_str(), pk.tp, (unsigned long long)r.served_calls,
                  (unsigned long long)(r.served_calls + r.fallback_calls),
                  double(r.served_bytes) / 1048576.0, double(r.fallback_bytes) / 1048576.0, kinds.c_str(),
                  skips.c_str(), pk.layout_hash.substr(0, 12).c_str());
    return buf;
}

} // namespace vegajet::pack::vjload

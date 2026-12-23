// SPDX-License-Identifier: AGPL-3.0-only
// VJ-201 weight planes: plan + plane production + .vjpack v2 container writer/reader.
//
// The plan restates, on the CPU, the *geometry* of the Ornith load path (bw-balanced sharder maps and the
// per-weight upload calls). The bytes always come from the production repackers on the same source rows; the
// test re-derives them with a copy of the runner's own upload code and compares every byte.
#include "core/autopack/planes.hpp"
#include "core/autopack/cache.hpp"
#include "core/hsaco_bundle.hpp"
#include "core/json_lite.hpp"
#include "core/gdn_vshard.hpp"
#include "core/sharder.hpp"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <set>
#include <stdexcept>
#include <sys/stat.h>
#include <unistd.h>

namespace vegajet::pack::planes {
namespace {

using V = json::Value;
using QT = quant::DiskQuantType;

constexpr char kMagic[] = "VJPACK\r\n";
// VJ-201 pack format 3: a group may join several upload segments ("calls"); format 2 packs are refused, never
// reinterpreted.
constexpr uint32_t kPackFormat = 3;
constexpr size_t kHeaderBytes = 24;
constexpr size_t kShaBytes = bundle::kSha256Bytes;
constexpr uint64_t kMaxManifestBytes = 64ull << 20;
constexpr uint64_t kBlobAlign = kBlobAlignmentBytes; // 2 MiB: upload_vjpack requires it
constexpr uint64_t kMaxJsonInt = 9007199254740991ull;

uint64_t add(uint64_t a, uint64_t b) {
    if (b > UINT64_MAX - a) refuse("byte count overflow");
    return a + b;
}
uint64_t mul(uint64_t a, uint64_t b) {
    if (a && b > UINT64_MAX / a) refuse("byte count overflow");
    return a * b;
}
uint64_t align_up(uint64_t n, uint64_t a) { return add(n, a - 1) / a * a; }
std::string sha_hex(const uint8_t* p, size_t n) { return bundle::to_hex(bundle::sha256(p, n)); }
bool is_hex64(const std::string& s) {
    return s.size() == 64 && s.find_first_not_of("0123456789abcdef") == std::string::npos;
}
void put_le(std::vector<char>& out, uint64_t v, unsigned width) {
    for (unsigned i = 0; i < width; ++i) out.push_back(char((v >> (8u * i)) & 0xffu));
}
uint64_t get_le(const uint8_t* p, unsigned width) {
    uint64_t v = 0;
    for (unsigned i = 0; i < width; ++i) v |= uint64_t(p[i]) << (8u * i);
    return v;
}
[[maybe_unused]] void pread_full(int fd, void* dst, size_t n, uint64_t offset) {
    auto* p = static_cast<uint8_t*>(dst);
    while (n) {
        const ssize_t got = ::pread(fd, p, n, off_t(offset));
        if (got < 0 && errno == EINTR) continue;
        if (got <= 0) refuse("short read of the pack");
        p += got;
        n -= size_t(got);
        offset += uint64_t(got);
    }
}
void pwrite_full(int fd, const void* src, size_t n, uint64_t offset) {
    auto* p = static_cast<const uint8_t*>(src);
    while (n) {
        const ssize_t w = ::pwrite(fd, p, n, off_t(offset));
        if (w < 0 && errno == EINTR) continue;
        if (w <= 0) refuse("short write of the pack");
        p += w;
        n -= size_t(w);
        offset += uint64_t(w);
    }
}
struct Fd {
    int n = -1;
    Fd() = default;
    explicit Fd(int fd) : n(fd) {}
    Fd(const Fd&) = delete;
    Fd& operator=(const Fd&) = delete;
    Fd(Fd&& o) noexcept : n(o.n) { o.n = -1; }
    Fd& operator=(Fd&& o) noexcept {
        if (this != &o) {
            if (n >= 0) ::close(n);
            n = o.n;
            o.n = -1;
        }
        return *this;
    }
    ~Fd() {
        if (n >= 0) ::close(n);
    }
};

// --------------------------------------------------------------------------------------------- JSON
const V& field(const V& v, const char* key, V::Type type) {
    const auto* p = v.get(key);
    if (!p || p->type != type) refuse(std::string("missing/invalid ") + key);
    return *p;
}
uint64_t integer(const V& v, const char* key, uint64_t max = kMaxJsonInt) {
    const auto& f = field(v, key, V::Type::Number);
    if (!std::isfinite(f.num) || f.num < 0 || f.num > double(max) || std::floor(f.num) != f.num)
        refuse(std::string("inexact/invalid integer: ") + key);
    return uint64_t(f.num);
}
std::string str(const V& v, const char* key) { return field(v, key, V::Type::String).str; }
void unique_keys(const V& v, unsigned depth = 0) {
    if (depth > 64) refuse("JSON nested too deep");
    std::set<std::string> seen;
    for (const auto& kv : v.obj) {
        if (!seen.insert(kv.first).second) refuse("duplicate JSON key: " + kv.first);
        unique_keys(kv.second, depth + 1);
    }
    for (const auto& x : v.arr) unique_keys(x, depth + 1);
}
const std::vector<V>& array(const V& v, const char* key) { return field(v, key, V::Type::Array).arr; }

struct Os {
    std::string s;
    Os& raw(const char* v) {
        s += v;
        open_ = (*v == '{' || *v == '[');
        return *this;
    }
    Os& num(uint64_t v) {
        s += std::to_string(v);
        return *this;
    }
    Os& str(const std::string& v) {
        s += json::quote(v);
        return *this;
    }
    // Comma-separated members: the first after '{' gets none; the closing brace is trimmed by the caller.
    // Member names never own the separator: callers append ',' between members. Using the last character
    // as a separator probe breaks whenever a string value ends in ',' or '}'-looking data.
    bool open_ = false; // last raw() opened an object/array: the next key needs no separator
    Os& key(const char* k) {
        if (!open_ && !s.empty()) s += ',';
        open_ = false;
        s += json::quote(k);
        s += ':';
        return *this;
    }
};
Os& nums(Os& o, const char* key, const std::vector<uint32_t>& v) {
    o.key(key).raw("[");
    for (size_t i = 0; i < v.size(); ++i) {
        if (i) o.raw(",");
        o.num(v[i]);
    }
    return o.raw("]");
}
Os& rank_bw(Os& o, const std::vector<double>& bw) {
    o.key("rank_bw").raw("[");
    for (size_t i = 0; i < bw.size(); ++i) {
        if (i) o.raw(",");
        char buf[40];
        std::snprintf(buf, sizeof(buf), "%.17g", bw[i]);
        o.raw(buf);
    }
    return o.raw("]");
}

// --------------------------------------------------------------------------------------------- geometry
uint64_t row_bytes_source(const GgufTensorInfo& t) {
    const auto tr = ggml_type_traits(t.type);
    if (!tr.block_elems || !tr.block_bytes || !t.ne[0] || t.ne[0] % tr.block_elems)
        refuse("unaligned/unknown source row: " + t.name);
    return mul(t.ne[0] / tr.block_elems, tr.block_bytes);
}
bool iq_supported(uint32_t type) {
    try {
        return !quant::iq_block_segments(static_cast<QT>(type)).empty();
    } catch (const std::exception&) {
        return false;
    }
}
void check_decoder(uint32_t type, uint64_t cols, const std::string& who) {
    if (!quant::DecoderRegistry::instance().row_bytes(static_cast<QT>(type), cols))
        refuse("runtime has no decoder for " + who);
}
// VJ_Q4_A8 row size exactly as upload_fused_q4a8_tcc reserves it (models/ornith/ornith_gpu.cpp:492-498):
// qs stride from quant::select_tcc_layout(C/2) (raw+256 when the row mode is XorTileSwizzle), dm stride
// C/32 * 4 with no padding.
uint64_t q4a8_qs_stride(uint64_t cols) {
    if (cols % 32) refuse("VJ_Q4_A8 width is not a multiple of 32 (cn=" + std::to_string(cols) + ")");
    const uint32_t raw_rb = uint32_t(cols / 2);
    const auto lay = quant::select_tcc_layout(raw_rb);
    return (lay.mode == quant::TccLayoutMode::XorTileSwizzle) ? uint64_t(raw_rb) + 256u : uint64_t(lay.stride_bytes);
}
uint64_t q4a8_dm_row_u32(uint64_t cols) { return cols / 32u; }
// VJ_Q8_DP4A row size exactly as upload_q8_tcc reserves it (ornith_gpu.cpp:631-635): qs stride from
// quant::select_tcc_layout(C), ds stride C/32 * 2. (ornith_gpu.cpp:631 passes C, not C/2: the qs plane is
// int8, one byte per element.)
uint64_t q8_qs_stride(uint64_t cols) {
    if (cols % 32) refuse("VJ_Q8_DP4A width is not a multiple of 32");
    return quant::select_tcc_layout(uint32_t(cols)).stride_bytes;
}
uint64_t q8_ds_row_bytes(uint64_t cols) { return cols / 32u * 2u; }
// IQ split planes: the source block split losslessly, one native (GGML) block layout per row (no padding).
uint64_t iq_row_bytes(uint32_t type, uint64_t cols) {
    if (!iq_supported(type)) refuse("source type has no IQ plane decomposition");
    const uint64_t rb = quant::DecoderRegistry::instance().row_bytes(static_cast<QT>(type), cols);
    if (!rb) refuse("runtime has no decoder for an IQ source");
    return rb;
}
uint64_t packed_row(NativeFormat f, uint32_t type, uint64_t cols) {
    switch (f) {
        case NativeFormat::VjQ4A8: return add(q4a8_qs_stride(cols), q4a8_dm_row_u32(cols) * 4u);
        case NativeFormat::VjQ8Dp4a: return add(q8_qs_stride(cols), q8_ds_row_bytes(cols));
        case NativeFormat::VjIqPacked: return iq_row_bytes(type, cols);
    }
    refuse("unknown pack format");
}

// --------------------------------------------------------------------------------------------- builder
// One Weight per upload CALL family (head row run, GDN qkv+gab fused call, GQA q/k/v fused call, ssm_out,
// shared gate+up fused call, shared down, LM head); each Weight's groups are that call's groups, one per rank.
struct B {
    Weight w;
    const GgufTensorInfo* t = nullptr;
    int rank = -1;

    B(const GgufTensorInfo& tensor, Target target, NativeFormat f, const std::string& role,
      uint32_t layer = UINT32_MAX)
        : t(&tensor) {
        w.target = target;
        w.format = f;
        w.role = role;
        w.layer = layer;
    }
    // One segment of this call: rows [first, first+rows) of the builder's tensor over window [cb, cb+cn)
    // (cn 0: every column).
    Segment run(uint64_t first, uint64_t row_count, uint64_t cb = 0, uint64_t cn = 0) const {
        Segment sg;
        sg.tensor = t->name;
        sg.source_type = t->type;
        sg.rank = rank;
        sg.first = first;
        sg.rows = row_count;
        sg.cb = cb;
        sg.cn = cn ? cn : t->ne[0];
        if (!row_count) refuse("empty segment for " + t->name + " first=" + std::to_string(first));
        if (!sg.cn) refuse("empty column window for " + t->name);
        return sg;
    }
    // The same rows as an explicit list, in the runner's upload order.
    Segment list(const std::vector<uint32_t>& idx, uint64_t cb = 0, uint64_t cn = 0) const {
        // An empty list is the runner's zero-row source (a rank the plan gives no GDN work): a real segment with
        // no rows, recorded so the call matches exactly.
        if (idx.empty()) {
            Segment sg;
            sg.tensor = t->name;
            sg.source_type = t->type;
            sg.rank = rank;
            sg.cn = cn ? cn : t->ne[0];
            return sg;
        }
        Segment sg = run(idx.front(), idx.size(), cb, cn);
        sg.src_rows = idx;
        return sg;
    }
    // One group = one upload call: the call's segments in call order, packed as the weight's format over each
    // segment's window. The runner allocates ONE column count per upload call (C is the first source's), so every
    // segment of a group must carry the same width; a mixed-width call is refused here, never half-packed.
    void emit(std::vector<Segment> segs) {
        if (segs.empty()) refuse("group without a segment in " + w.role);
        Group g;
        g.rank = rank;
        g.format = w.format;
        g.tensor = segs.front().tensor;
        g.source_type = segs.front().source_type;
        g.cn = segs.front().cn;
        g.col_list = segs.front().col_list;
        uint64_t rows = 0, bytes = 0, pos = 0;
        for (auto& sg : segs) {
            if (!sg.cn) refuse("empty column window in " + w.role);
            if (sg.cn != g.cn) refuse("mixed column widths in one upload call for " + w.role);
            sg.pos = pos;
            pos += sg.rows;
            rows += sg.rows;
            bytes = add(bytes, mul(sg.rows, packed_row(w.format, sg.source_type, sg.cn)));
        }
        if (!rows) refuse("group without rows in " + w.role);
        g.first = segs.front().first;
        g.rows = rows;
        g.cb = segs.front().cb;
        g.bytes = bytes;
        g.segs = std::move(segs);
        w.rank_bytes = add(w.rank_bytes, g.bytes);
        w.groups.push_back(std::move(g));
    }
    // A plain call: one segment.
    void one(int r, uint64_t first, uint64_t row_count, uint64_t cb = 0, uint64_t cn = 0) {
        rank = r;
        emit({run(first, row_count, cb, cn)});
    }
    // A row list the runner stages in order (gdn_qkv_rows / gdn_v_rows / gdn_v_heads) is one list segment.
    void push_rows(const std::vector<uint32_t>& idx, int r) {
        rank = r;
        emit({list(idx)});
    }
    Weight finish() { return std::move(w); }
};

const GgufTensorInfo* need(const GgufFile& f, const std::string& name) {
    const auto* t = f.tensor(name);
    if (!t) refuse("tensor missing from source: " + name);
    return t;
}
uint32_t arch_u32(const GgufFile& f, const std::string& suffix, bool required = true) {
    uint64_t v = 0;
    if (!f.get_arch_u64(suffix, v)) {
        if (!required) return 0;
        refuse("missing metadata " + suffix);
    }
    if (v > UINT32_MAX) refuse("metadata exceeds uint32: " + suffix);
    return uint32_t(v);
}
std::vector<uint8_t> recurrence(const GgufFile& f, uint32_t blocks) {
    std::vector<uint8_t> out(blocks, 0);
    for (uint32_t il = 0; il < blocks; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        // GDN-only or attention-only blocks; a block carrying BOTH families (the identity fixture keeps one of each
        // in every block so one band holds both call shapes) is planned as GDN and also gets its attention calls.
        const bool gdn = f.tensor(p + "ssm_alpha.weight") != nullptr;
        const bool attn = f.tensor(p + "attn_q.weight") != nullptr;
        if (!gdn && !attn) refuse("block " + std::to_string(il) + " has neither a GDN nor an attention block");
        out[il] = gdn ? 1 : 0;
    }
    return out;
}

// The runner's own per-rank maps, computed with the runner's own functions on the same bandwidth vector.
// ornith_gpu.cpp:1463-1485 (split_rows for vocab/ff, the special N==2 ff halving) and 1500-1574 (GDN K/V
// maps and GQA head ranges from shard::plan_attention).
struct Split {
    std::vector<shard::Range> voc, ff;
    shard::AttnShardPlan gqa;
    std::vector<uint32_t> gdn_nk;
    std::vector<std::vector<uint32_t>> qkv_rows, v_rows, v_heads;
    static Split compute(const Manifest& m);
};
Split Split::compute(const Manifest& m) {
    Split s;
    const auto& bw = m.rank_bw;
    if (bw.size() != m.tp) refuse("rank bandwidth count mismatch");
    s.voc = shard::split_rows(m.n_vocab, bw);
    if (m.tp == 1) {
        s.ff = {{0, m.n_ff_exp}};
    } else if (m.tp == 2) {
        s.ff = {{0, m.n_ff_exp / 2u}, {m.n_ff_exp / 2u, 2u * (m.n_ff_exp / 2u)}};
    } else {
        s.ff = shard::split_rows(m.n_ff_exp, bw, 32u);
    }
    s.gqa = shard::plan_attention(m.n_head, m.n_head_kv, bw, false);
    std::vector<shard::GdnShard> gdn;
    std::string err;
    if (!shard::plan_gdn_vshard(m.ssm_groups, m.ssm_v_heads, bw, "", gdn, &err))
        refuse("gdn v-head plan: " + err);
    const uint32_t per_k = m.ssm_v_heads / std::max(1u, m.ssm_groups);
    for (uint32_t r = 0; r < m.tp; ++r) {
        std::vector<uint32_t> qkv, vr, vh;
        const uint32_t k0 = uint32_t(gdn[r].k_groups.begin), kn = uint32_t(gdn[r].k_groups.size());
        s.gdn_nk.push_back(kn);
        for (uint32_t hk = 0; hk < kn; ++hk)
            for (uint32_t d = 0; d < m.ssm_state; ++d) qkv.push_back((k0 + hk) * m.ssm_state + d);
        for (uint32_t hk = 0; hk < kn; ++hk)
            for (uint32_t d = 0; d < m.ssm_state; ++d)
                qkv.push_back(m.ssm_groups * m.ssm_state + (k0 + hk) * m.ssm_state + d);
        for (uint32_t g = 0; g < per_k; ++g)
            for (uint32_t hk = 0; hk < kn; ++hk) {
                const uint32_t hv = g * m.ssm_groups + k0 + hk;
                vh.push_back(hv);
                for (uint32_t d = 0; d < m.ssm_state; ++d) {
                    qkv.push_back(2u * m.ssm_groups * m.ssm_state + hv * m.ssm_state + d);
                    vr.push_back(hv * m.ssm_state + d);
                }
            }
        s.qkv_rows.push_back(std::move(qkv));
        s.v_rows.push_back(std::move(vr));
        s.v_heads.push_back(std::move(vh));
    }
    return s;
}

namespace {
// One source row decoded to f32 and cut to [cb, cb+cn), the staging row every producer starts from.
void decode_window(GgufFile& f, const std::string& tensor, uint64_t row, uint64_t cb, uint64_t cn, std::vector<float>& out) {
    const auto* t = need(f, tensor);
    if (!t->ne[0] || cb + cn > t->ne[0]) refuse("column window outside " + tensor);
    if (row >= t->ne[1]) refuse("row id outside " + tensor + ": " + std::to_string(row));
    const auto* base = f.tensor_data(*t);
    if (!base) refuse(f.error());
    const uint64_t rb = row_bytes_source(*t);
    std::vector<float> full(uint32_t(t->ne[0]));
    struct Release { GgufFile& f; const uint8_t* p; uint64_t n; ~Release() { f.release(p, n); } } release{f, base + row * rb, rb};
    quant::DecoderRegistry::instance().decode_row_f32(static_cast<QT>(t->type), base + row * rb, full.data(),
                                                      uint64_t(t->ne[0]));
    out.assign(full.begin() + int64_t(cb), full.begin() + int64_t(cb + cn));
}
} // namespace

// One group's planes, exactly as the runner's upload call allocates them: row r of the staging array is the row
// of the segment covering r (segs[k].pos .. + rows), decoded to f32 and cut to that segment's column window.
// Segments of different tensors decode from their own tensor; the group has one column width, so one stride.
StoredGroup produce_one(GgufFile& f, const Group& g) {
    if (g.segs.empty()) refuse("group without a segment for " + g.tensor);
    if (g.rows > UINT32_MAX || g.cn > UINT32_MAX || g.cb > UINT32_MAX) refuse("group geometry exceeds uint32");
    const uint32_t rows = uint32_t(g.rows), cols = uint32_t(g.cn);
    if (!rows || !cols) refuse("empty group for " + g.tensor);
    if (g.format == NativeFormat::VjIqPacked) {
        // The runner's split-plane sorts move native block bytes (ornith_gpu.cpp:1836-1866, 2038-2100): no
        // decode, no requantization. Only a single contiguous run is meaningful.
        if (g.segs.size() != 1u || g.segs.front().list()) refuse("IQ group must be one contiguous run: " + g.tensor);
        const auto* t = need(f, g.tensor);
        const auto& sg = g.segs.front();
        if (g.cb || cols != t->ne[0] || g.source_type != t->type || !g.col_list.empty() ||
            sg.tensor != g.tensor || sg.source_type != t->type || sg.first != g.first || sg.rows != rows ||
            sg.cb || sg.cn != cols || sg.pos || !sg.col_list.empty())
            refuse("IQ group does not describe complete source rows: " + g.tensor);
        const uint64_t rb = row_bytes_source(*t), extent = t->n_bytes();
        if (!rb || !extent || g.first > extent / rb || rows > extent / rb - g.first)
            refuse("IQ row range outside tensor: " + g.tensor);
        const uint64_t off = mul(g.first, rb), n = mul(rows, rb);
        if (n != g.bytes || n > SIZE_MAX) refuse("IQ source extent mismatch: " + g.tensor);
        const auto* base = f.tensor_data(*t);
        if (!base) refuse(f.error());
        struct Release { GgufFile& f; const uint8_t* p; uint64_t n; ~Release() { f.release(p, n); } } release{f, base + off, n};
        quant::PackedVjIq iq;
        if (!quant::repack_to_vj_iq_checked(static_cast<QT>(t->type), base + off, n, rows, cols, iq))
            refuse("IQ repack failed: " + g.tensor);
        StoredGroup out = store_iq(iq.scale_plane, iq.sign_plane, iq.index_plane, rows);
        if (out.bytes.size() != g.bytes) refuse("packed size mismatch for " + g.tensor);
        return out;
    }
    const uint32_t nb = cols / 32u;
    const uint32_t qs_stride = uint32_t(g.format == NativeFormat::VjQ4A8 ? q4a8_qs_stride(cols) : q8_qs_stride(cols));
    std::vector<uint8_t> qs(size_t(rows) * qs_stride, 0);
    std::vector<float> sub;
    std::vector<uint32_t> seg_rows;
    seg_rows.reserve(g.segs.size());
    StoredGroup out;
    if (g.format == NativeFormat::VjQ4A8) {
        std::vector<uint32_t> dm(size_t(rows) * nb, 0);
        for (const auto& sg : g.segs) {
            seg_rows.push_back(uint32_t(sg.rows));
            for (uint32_t i = 0; i < uint32_t(sg.rows); ++i) {
                const uint64_t sr = sg.list() ? uint64_t(sg.src_rows[i]) : sg.first + i;
                decode_window(f, sg.tensor, sr, sg.cb, cols, sub);
                const uint32_t dst = uint32_t(sg.pos + i);
                quant::quantize_q4a8_row(sub.data(), qs.data() + size_t(dst) * qs_stride, dm.data() + size_t(dst) * nb, cols);
            }
        }
        out = store_q4a8(qs, dm, rows, g.segs.size() > 1 ? seg_rows : std::vector<uint32_t>{});
    } else {
        std::vector<int8_t> qs8(size_t(rows) * qs_stride, 0);
        std::vector<uint16_t> ds(size_t(rows) * nb, 0);
        for (const auto& sg : g.segs) {
            seg_rows.push_back(uint32_t(sg.rows));
            for (uint32_t i = 0; i < uint32_t(sg.rows); ++i) {
                const uint64_t sr = sg.list() ? uint64_t(sg.src_rows[i]) : sg.first + i;
                decode_window(f, sg.tensor, sr, sg.cb, cols, sub);
                const uint32_t dst = uint32_t(sg.pos + i);
                quant::quantize_q8_row(sub.data(), qs8.data() + size_t(dst) * qs_stride, ds.data() + size_t(dst) * nb, cols);
            }
        }
        out = store_q8(qs8, ds, rows, g.segs.size() > 1 ? seg_rows : std::vector<uint32_t>{});
    }
    if (out.bytes.size() != g.bytes) refuse("packed size mismatch for " + g.tensor);
    return out;
}

} // namespace

[[noreturn]] void refuse(const std::string& why) { throw std::runtime_error("vjpack weights: " + why); }

const char* format_name(NativeFormat f) {
    switch (f) {
        case NativeFormat::VjQ4A8: return "VJ_Q4_A8";
        case NativeFormat::VjQ8Dp4a: return "VJ_Q8_DP4A";
        case NativeFormat::VjIqPacked: return "VJ_IQ_PACKED";
    }
    return "?";
}
const char* target_name(Target t) {
    switch (t) {
        case Target::Trunk: return "trunk";
        case Target::Head: return "head";
        case Target::Experts: return "experts";
    }
    return "?";
}
bool parse_target(const std::string& s, Target& out) {
    if (s == "trunk") out = Target::Trunk;
    else if (s == "head") out = Target::Head;
    else if (s == "experts") out = Target::Experts;
    else return false;
    return true;
}

void set_source_identity(Manifest& m, const GgufFile& f) { m.source_identity = cache::model_identity(f); }

Manifest plan(const GgufFile& f, const PlanOptions& po) {
    Manifest m;
    m.tp = po.tp;
    if (!m.tp || m.tp > 8) refuse("tp must be 1..8");
    if (po.targets.empty()) refuse("no pack target selected");
    m.targets = po.targets;
    std::sort(m.targets.begin(), m.targets.end());
    m.model_id = f.architecture();
    if (m.model_id.empty()) refuse("source has no general.architecture");
    m.blocks = arch_u32(f, "block_count");
    if (!m.blocks || m.blocks > kMaxBlocks) refuse("unsupported block count");
    m.n_embd = arch_u32(f, "embedding_length");
    m.n_head = arch_u32(f, "attention.head_count");
    m.n_head_kv = arch_u32(f, "attention.head_count_kv");
    // The runner takes n_ff_exp from <arch>.expert_feed_forward_length (models/ornith/ornith_loader.cpp:121) and
    // splits the shared expert by it too (ornith_gpu.cpp:1471-1485). ffn_gate_exps is [cols = D, rows = n_ff,
    // n_expert], so the tensor's n_ff is ne[1] - not ne[0], which is D (the identity fixture had both equal).
    if (const auto* exps = f.tensor("blk.0.ffn_gate_exps.weight")) {
        if (exps->n_dims != 3 || !exps->ne[1] || exps->ne[1] > UINT32_MAX) refuse("unsupported routed-expert stack");
        m.n_ff_exp = arch_u32(f, "expert_feed_forward_length", false);
        if (!m.n_ff_exp) m.n_ff_exp = uint32_t(exps->ne[1]);
        if (m.n_ff_exp != exps->ne[1]) refuse("expert_feed_forward_length disagrees with ffn_gate_exps rows");
    }
    m.ssm_state = arch_u32(f, "ssm.state_size", false);
    m.ssm_groups = arch_u32(f, "ssm.group_count", false);
    m.ssm_v_heads = arch_u32(f, "ssm.time_step_rank", false);
    const uint32_t D = m.n_embd;
    if (!D || D % 32 || !m.n_head || !m.n_head_kv || m.n_head % m.n_head_kv) refuse("unsupported attention geometry");
    m.recurrent = recurrence(f, m.blocks);
    m.rank_bw = po.rank_bw;
    if (m.rank_bw.empty()) m.rank_bw.assign(m.tp, kDefaultBw);
    if (m.rank_bw.size() != m.tp) refuse("one rank bandwidth per TP rank");
    for (double b : m.rank_bw)
        if (!std::isfinite(b) || b <= 0) refuse("rank bandwidths must be positive");
    const auto wanted = [&](Target t) {
        return std::find(m.targets.begin(), m.targets.end(), t) != m.targets.end();
    };
    if (wanted(Target::Experts))
        refuse("target 'experts' has no oracle upload in the frozen runner (DOT8/Q3 split-planar repacks have a "
               "different layout); omit it and leave routed experts on the source path");
    if (wanted(Target::Trunk) && !m.n_ff_exp)
        refuse("trunk target needs routed-expert stacks (blk.0.ffn_gate_exps) to derive the shared-expert split");
    // The runner derives its per-rank maps from the loaded token embedding table (ornith_gpu.cpp:1457-1467),
    // so the head target is the one that establishes n_vocab for the maps of every target.
    const auto& te = *need(f, "token_embd.weight");
    if (te.n_dims != 2 || te.ne[0] != D || !te.ne[1] || te.ne[1] > UINT32_MAX)
        refuse("unsupported token_embd geometry");
    if (te.type != uint32_t(QT::Q8_0))
        refuse("the runner needs a Q8_0 token embedding table (ornith_gpu.cpp requires Q8_0)");
    check_decoder(te.type, D, te.name);
    m.n_vocab = uint32_t(te.ne[1]);
    const auto sp = Split::compute(m);
    std::vector<Weight> owned;

    if (wanted(Target::Head)) {
        // ornith_gpu.cpp:1630-1662: token_embd is a verbatim Q8_0 split of the per-rank rows; output.weight goes
        // through upload_q8_tcc with the per-rank vocab row range.
        for (uint32_t r = 0; r < m.tp; ++r) {
            B b(te, Target::Head, NativeFormat::VjQ8Dp4a, "token_embd");
            b.one(int(r), sp.voc[r].begin, sp.voc[r].size());
            owned.push_back(b.finish());
        }
        if (const auto* out = f.tensor("output.weight")) {
            if (out->n_dims != 2 || out->ne[0] != D) refuse("unsupported output.weight geometry");
            check_decoder(out->type, D, out->name);
            for (uint32_t r = 0; r < m.tp; ++r) {
                B b(*out, Target::Head, NativeFormat::VjQ8Dp4a, "lm_head");
                b.one(int(r), sp.voc[r].begin, sp.voc[r].size());
                owned.push_back(b.finish());
            }
        }
    }
    if (wanted(Target::Trunk)) {
        for (uint32_t il = 0; il < m.blocks; ++il) {
            const std::string p = "blk." + std::to_string(il) + ".";
            const bool gdn = m.recurrent[il] != 0;
            const bool attn = f.tensor(p + "attn_q.weight") != nullptr;
            for (uint32_t r = 0; r < m.tp; ++r) {
                const int rank = int(r);
                const auto& aq = sp.gqa.gpus[r].q_heads;
                // ornith_gpu.cpp:1789-1790: kv_heads.begin is a head id on the head-parallel path and a plain
                // cardinality on the sequence-sharded one; the row math multiplies by 256 heads either way.
                const bool kv_seq = sp.gqa.mode == shard::AttnShardMode::SequenceSharded;
                // ornith_gpu.cpp:1628-1631 -> :1961-1963: the rank's own kv_heads range, whatever its q range is.
                const uint32_t kv_beg = kv_seq ? uint32_t(r * (m.n_head_kv / m.tp)) : uint32_t(sp.gqa.gpus[r].kv_heads.begin);
                const uint32_t kv_n = kv_seq ? (m.n_head_kv / m.tp) : uint32_t(sp.gqa.gpus[r].kv_heads.size());
                if (gdn) {
                    // ornith_gpu.cpp:1771-1778: ONE upload call per (rank, layer) with four sources joined in call
                    // order: the rank's attn_qkv rows, the attn_gate rows, then ssm_alpha / ssm_beta as plain row
                    // lists. ssm_alpha / ssm_beta take gdn_v_heads[g] as ROW ids (:1775-1776), i.e. rows 0..nv-1
                    // of each tensor; the pack stores what the runner builds, not what it meant.
                    const auto& tq = *need(f, p + "attn_qkv.weight");
                    const auto& tg = *need(f, p + "attn_gate.weight");
                    const auto& ta = *need(f, p + "ssm_alpha.weight");
                    const auto& tb = *need(f, p + "ssm_beta.weight");
                    for (const auto* t : {&tq, &tg, &ta, &tb}) {
                        if (t->ne[0] != D) refuse(p + t->name + " is not D wide");
                        check_decoder(t->type, D, t->name);
                    }
                    // A rank this plan gives no GDN k group reaches the same call with every row list empty: the
                    // runner stages zero rows, so the call has nothing to upload and nothing to pack. It stays on
                    // the source path (plan_call reports "not-in-pack" for it); nothing is half-packed.
                    if (sp.qkv_rows[r].empty()) {
                        if (!sp.v_rows[r].empty()) refuse("gdn rank " + std::to_string(r) + " has V rows but no K rows");
                        const auto& so = *need(f, p + "ssm_out.weight");
                        check_decoder(so.type, D, so.name);
                        continue;
                    }
                    std::vector<Segment> segs;
                    { B b(tq, Target::Trunk, NativeFormat::VjQ4A8, "gdn_qkv", il); b.rank = rank; segs.push_back(b.list(sp.qkv_rows[r])); }
                    { B b(tg, Target::Trunk, NativeFormat::VjQ4A8, "gdn_gab", il); b.rank = rank; segs.push_back(b.list(sp.v_rows[r])); }
                    { B b(ta, Target::Trunk, NativeFormat::VjQ4A8, "gdn_alpha", il); b.rank = rank; segs.push_back(b.list(sp.v_heads[r])); }
                    { B b(tb, Target::Trunk, NativeFormat::VjQ4A8, "gdn_beta", il); b.rank = rank; segs.push_back(b.list(sp.v_heads[r])); }
                    B call(tq, Target::Trunk, NativeFormat::VjQ4A8, "gdn_qkv_gab", il);
                    call.rank = rank;
                    call.emit(std::move(segs));
                    owned.push_back(call.finish());
                    // ornith_gpu.cpp:1779-1781: ssm_out takes all D rows with the rank's explicit head column
                    // list, which is not a contiguous window (the pack refuses the call rather than guess).
                    const auto& so = *need(f, p + "ssm_out.weight");
                    check_decoder(so.type, D, so.name);
                }
                if (attn) {
                    // ornith_gpu.cpp:1787-1791: ONE upload call per (rank, layer) with q, k, v joined.
                    if (aq.size() == 0u && kv_n == 0u) continue;  // no q, no kv: zero rows, nothing to pack
                    std::vector<Segment> segs;
                    for (int w = 0; w < 3; ++w) {
                        const char* name = w == 0 ? "attn_q.weight" : w == 1 ? "attn_k.weight" : "attn_v.weight";
                        const auto& t = *need(f, p + name);
                        if (t.ne[0] != D) refuse(std::string(p) + name + " is not D wide");
                        check_decoder(t.type, D, t.name);
                        const uint32_t per_head = w == 0 ? 512u : 256u;
                        B b(t, Target::Trunk, NativeFormat::VjQ4A8, "attn_qkv", il);
                        b.rank = rank;
                        if (w == 0) segs.push_back(b.run(aq.begin * per_head, aq.size() * per_head));
                        else segs.push_back(b.run(kv_beg * per_head, kv_n * per_head));
                    }
                    const auto& tq = *need(f, p + "attn_q.weight");
                    B call(tq, Target::Trunk, NativeFormat::VjQ4A8, "attn_qkv", il);
                    call.rank = rank;
                    call.emit(std::move(segs));
                    owned.push_back(call.finish());
                    // ornith_gpu.cpp:1793-1795: attn_output takes all D rows with the rank's contiguous q-head
                    // column window.
                    const auto& ao = *need(f, p + "attn_output.weight");
                    // [rows = D, cols = n_q_heads * head_dim]: in Ornith 3072 x 8192. The column window is the
                    // rank's q heads, so the source row width is ne[0], not D (the identity fixture had both equal).
                    if (ao.n_dims < 2 || ao.ne[1] != D) refuse(p + "attn_output.weight does not have D rows");
                    if (uint64_t(aq.begin + aq.size()) * 256u > ao.ne[0])
                        refuse(p + "attn_output.weight is narrower than the rank's q-head window");
                    check_decoder(ao.type, ao.ne[0], ao.name);
                    // attn_output takes the rank's contiguous q-head window: a rank with no q head (tp=3 here) asks
                    // for zero columns, and the frozen runner stages a zero-byte plane for it - nothing to store.
                    if (aq.size() == 0u) continue;
                    B b(ao, Target::Trunk, NativeFormat::VjQ4A8, "attn_output", il);
                    b.one(rank, 0, D, aq.begin * 256u, aq.size() * 256u);
                    owned.push_back(b.finish());
                }
                {
                    // ornith_gpu.cpp:1828-1831: ONE upload call with the shared gate and up rows of this rank
                    // joined; 1832-1833: ffn_down takes all D rows with this rank's shared-expert column window.
                    const auto& tg = *need(f, p + "ffn_gate_shexp.weight");
                    const auto& tu = *need(f, p + "ffn_up_shexp.weight");
                    for (const auto* t : {&tg, &tu}) {
                        if (t->ne[0] != D) refuse(p + t->name + " is not D wide");
                        check_decoder(t->type, D, t->name);
                    }
                    // Both sources are the runner's iota_range of the rank's shared rows (:1985-1986): run segments.
                    std::vector<Segment> segs;
                    { B b(tg, Target::Trunk, NativeFormat::VjQ4A8, "sh_gate_up", il); b.rank = rank; segs.push_back(b.run(sp.ff[r].begin, sp.ff[r].size())); }
                    { B b(tu, Target::Trunk, NativeFormat::VjQ4A8, "sh_gate_up", il); b.rank = rank; segs.push_back(b.run(sp.ff[r].begin, sp.ff[r].size())); }
                    B call(tg, Target::Trunk, NativeFormat::VjQ4A8, "sh_gate_up", il);
                    call.rank = rank;
                    call.emit(std::move(segs));
                    owned.push_back(call.finish());
                    const auto& sd = *need(f, p + "ffn_down_shexp.weight");
                    check_decoder(sd.type, sd.ne[0], sd.name);
                    B b(sd, Target::Trunk, NativeFormat::VjQ4A8, "sh_down", il);
                    b.one(rank, 0, D, sp.ff[r].begin, sp.ff[r].size());
                    owned.push_back(b.finish());
                }
            }
        }
    }
    m.weights = std::move(owned);
    for (uint32_t r = 0; r < m.tp; ++r) {
        RankMaps k;
        k.gdn_nk = sp.gdn_nk[r];
        k.gdn_nv = uint32_t(sp.v_heads[r].size());
        k.gdn_qkv_rows = sp.qkv_rows[r];
        k.gdn_v_rows = sp.v_rows[r];
        k.gdn_v_heads = sp.v_heads[r];
        k.gqa_nq = uint32_t(sp.gqa.gpus[r].q_heads.size());
        k.gqa_nkv = uint32_t(sp.gqa.gpus[r].kv_heads.size());
        k.gqa_q_begin = uint32_t(sp.gqa.gpus[r].q_heads.begin);
        k.gqa_kv_begin = uint32_t(sp.gqa.gpus[r].kv_heads.begin);
        for (const auto& v : sp.voc) {
            k.voc_begin.push_back(uint32_t(v.begin));
            k.voc_rows.push_back(uint32_t(v.size()));
        }
        for (const auto& v : sp.ff) {
            k.ff_begin.push_back(uint32_t(v.begin));
            k.ff_rows.push_back(uint32_t(v.size()));
        }
        m.ranks.push_back(std::move(k));
    }
    return m;
}

std::string layout_hash(const Manifest& m) {
    Os o;
    o.raw("{").key("version").num(m.version).key("tp").num(m.tp).key("blocks").num(m.blocks).key("n_vocab").num(m.n_vocab);
    o.key("n_embd").num(m.n_embd).key("n_head").num(m.n_head).key("n_head_kv").num(m.n_head_kv);
    o.key("n_ff_exp").num(m.n_ff_exp).key("ssm_state").num(m.ssm_state).key("ssm_groups").num(m.ssm_groups);
    o.key("ssm_v_heads").num(m.ssm_v_heads).key("recurrent").raw("[");
    for (size_t i = 0; i < m.recurrent.size(); ++i) {
        if (i) o.raw(",");
        o.num(m.recurrent[i] ? 1 : 0);
    }
    o.raw("]");
    rank_bw(o, m.rank_bw);
    std::vector<uint32_t> tgt;
    for (Target t : m.targets) tgt.push_back(uint32_t(t));
    nums(o, "targets", tgt);
    o.key("maps").raw("[");
    for (size_t r = 0; r < m.ranks.size(); ++r) {
        const auto& k = m.ranks[r];
        if (r) o.raw(",");
        o.raw("{");
        nums(o, "vb", k.voc_begin);
        nums(o, "vr", k.voc_rows);
        nums(o, "fb", k.ff_begin);
        nums(o, "fr", k.ff_rows);
        o.key("nk").num(k.gdn_nk).key("nv").num(k.gdn_nv).key("nq").num(k.gqa_nq).key("nkv").num(k.gqa_nkv);
        o.key("qb").num(k.gqa_q_begin).key("kb").num(k.gqa_kv_begin);
        nums(o, "qkv", k.gdn_qkv_rows);
        nums(o, "v", k.gdn_v_rows);
        nums(o, "vh", k.gdn_v_heads);
        o.raw("}");
    }
    o.raw("]").key("weights").raw("[");
    for (size_t i = 0; i < m.weights.size(); ++i) {
        const auto& w = m.weights[i];
        if (i) o.raw(",");
        o.raw("{").key("role").str(w.role).key("format").str(format_name(w.format));
        o.key("target").num(uint32_t(w.target)).key("layer").num(w.layer).key("expert").num(w.expert);
        o.key("groups").raw("[");
        for (size_t g = 0; g < w.groups.size(); ++g) {
            const auto& gr = w.groups[g];
            if (g) o.raw(",");
            o.raw("{").key("t").str(gr.tensor).key("st").num(gr.source_type).key("r").num(uint64_t(gr.rank));
            o.key("e").num(gr.expert).key("f").num(gr.first).key("n").num(gr.rows);
            o.key("cb").num(gr.cb).key("cn").num(gr.cn).key("b").num(gr.bytes);
            if (!gr.col_list.empty()) nums(o, "cl", gr.col_list);
            o.raw("}");
        }
        o.raw("]}");
    }
    o.raw("]").raw("}");
    return sha_hex(reinterpret_cast<const uint8_t*>(o.s.data()), o.s.size());
}

namespace detail {
StoredGroup produce_one(GgufFile& f, const Group& g) { return planes::produce_one(f, g); }
void produce(GgufFile& f, Manifest& m, const std::function<void(const Weight&, const Group&, const StoredGroup&)>& fn) {
    for (auto& w : m.weights) {
        bundle::Sha256 wh;
        for (const auto& g : w.groups) {
            const StoredGroup sg = produce_one(f, g);
            wh.update(reinterpret_cast<const uint8_t*>(sg.bytes.data()), sg.bytes.size());
            fn(w, g, sg);
        }
        w.sha256 = bundle::to_hex(wh.finish());
    }
}
} // namespace detail

PackStats materialize(const std::string& source_path, Manifest& m, const GroupSink& sink) {
    GgufFile f;
    if (!f.open(source_path)) refuse(f.error());
    PackStats st;
    st.weights = m.weights.size();
    for (size_t wi = 0; wi < m.weights.size(); ++wi) {
        auto& w = m.weights[wi];
        bundle::Sha256 wh;
        for (const auto& g : w.groups) {
            const StoredGroup sg = detail::produce_one(f, g);
            wh.update(reinterpret_cast<const uint8_t*>(sg.bytes.data()), sg.bytes.size());
            ++st.groups;
            st.packed = add(st.packed, sg.bytes.size());
            if (sink) sink(Stored{wi, g, sg});
        }
        w.sha256 = bundle::to_hex(wh.finish());
    }
    st.total = st.packed;
    return st;
}

PackStats verify_against_source(const std::string& source_path, Manifest& m) {
    GgufFile f;
    if (!f.open(source_path)) refuse(f.error());
    PackStats st;
    st.weights = m.weights.size();
    size_t compared = 0;
    const auto trace = [&](const Weight& w, const Group& g, const StoredGroup& sg) {
        const StoredGroup again = detail::produce_one(f, g);
        if (again.kind != sg.kind || again.bytes.size() != sg.bytes.size() || again.qs_stride != sg.qs_stride ||
            again.dm_stride != sg.dm_stride || again.sha256 != sg.sha256 || again.bytes != sg.bytes)
            refuse("re-repack mismatch for " + w.role + " " + g.tensor);
        ++compared;
        st.groups = add(st.groups, 1);
        st.packed = add(st.packed, sg.bytes.size());
    };
    // First pass fills Weight::sha256 (through produce), second pass re-derives each group and compares.
    detail::produce(f, m, [&](const Weight&, const Group&, const StoredGroup&) {});
    detail::produce(f, m, trace);
    if (!compared) refuse("empty plan: every group compared as empty");
    st.total = st.packed;
    return st;
}

namespace {
struct PayloadPlan {
    std::vector<const Group*> ptrs;
    std::vector<uint64_t> offsets;
    std::vector<std::string> kind;
    std::vector<uint64_t> qs_stride, dm_stride;
    std::vector<std::string> sha;
    uint64_t bytes = 0;
};

std::vector<PayloadPlan> plan_payload(const Manifest& m) {
    std::vector<PayloadPlan> out(m.tp);
    for (const auto& w : m.weights)
        for (const auto& g : w.groups) {
            if (g.rank < 0 || g.rank >= int(m.tp)) refuse("group rank outside the plan");
            auto& r = out[size_t(g.rank)];
            if (r.ptrs.empty()) r.bytes = 0; // payload-relative
            r.ptrs.push_back(&g);
            r.offsets.push_back(align_up(r.bytes, kTensorAlignmentBytes));
            r.bytes = align_up(add(r.offsets.back(), g.bytes), kTensorAlignmentBytes);
        }
    return out;
}

Os& put_maps(Os& o, const Manifest& m) {
    o.key("maps").raw("[");
    for (size_t r = 0; r < m.ranks.size(); ++r) {
        const auto& km = m.ranks[r];
        if (r) o.raw(",");
        o.raw("{");
        nums(o, "voc_begin", km.voc_begin);
        nums(o, "voc_rows", km.voc_rows);
        nums(o, "ff_begin", km.ff_begin);
        nums(o, "ff_rows", km.ff_rows);
        o.key("gdn_nk").num(km.gdn_nk).key("gdn_nv").num(km.gdn_nv);
        o.key("gqa_nq").num(km.gqa_nq).key("gqa_nkv").num(km.gqa_nkv);
        o.key("gqa_q").num(km.gqa_q_begin).key("gqa_kv").num(km.gqa_kv_begin);
        nums(o, "gdn_qkv", km.gdn_qkv_rows);
        nums(o, "gdn_v", km.gdn_v_rows);
        nums(o, "gdn_vh", km.gdn_v_heads);
        o.raw("}");
    }
    return o.raw("]");
}

std::string render_manifest(const Manifest& m, const std::vector<PayloadPlan>& pl,
                            const std::vector<uint64_t>& rank_off) {
    const std::string layout = layout_hash(m);
    Os o;
    o.raw("{");
    o.key("schema").num(3);
    o.key("model_hash").str(m.source_identity);
    o.key("hardware_hash").str(layout); // rank identity is bound by targets + tp + layout_hash
    o.key("plan_json").str("{}");
    o.key("placement_json").str("{}");
    o.key("layout_hash").str(layout);
    o.key("model_id").str(m.model_id);
    o.key("tp").num(m.tp);
    o.key("blocks").num(m.blocks);
    o.key("n_vocab").num(m.n_vocab);
    std::vector<uint32_t> tgt;
    for (Target t : m.targets) tgt.push_back(uint32_t(t));
    nums(o, "targets", tgt);
    put_maps(o, m);
    rank_bw(o, m.rank_bw);
    o.key("ranks").raw("[");
    for (size_t r = 0; r < pl.size(); ++r) {
        if (r) o.s += ',';
        o.raw("{");
        o.key("card_digest").str(layout);
        o.key("isa").str("gfx906");
        o.key("offset").num(rank_off[r]);
        o.key("bytes").num(pl[r].bytes);
        o.key("sha256").str(sha_hex(nullptr, 0));
        o.key("tensors").raw("[");
        for (size_t i = 0; i < pl[r].ptrs.size(); ++i) {
            const Group& g = *pl[r].ptrs[i];
            NativeGroup ng;
            ng.tensor = g.tensor;
            ng.kind = pl[r].kind[i];
            if (g.segs.size() > 1u) ng.kind = "fused";
            ng.source_type = g.source_type;
            ng.expert = g.expert;
            ng.offset = pl[r].offsets[i];
            ng.bytes = g.bytes;
            ng.first = g.first;
            ng.rows = g.rows;
            ng.cb = g.cb;
            ng.cols = g.cn;
            ng.cols_list = g.col_list;
            ng.qs_stride = pl[r].qs_stride[i];
            ng.dm_stride = pl[r].dm_stride[i];
            ng.sha256 = pl[r].sha[i];
            for (const auto& sg : g.segs) {
                NativeGroupCall c;
                c.tensor = sg.tensor;
                c.kind = sg.list() ? "list" : "run";
                c.seg = c.kind;
                c.first = sg.first;
                c.rows = sg.rows;
                c.src_rows = sg.src_rows;
                c.columns.emplace_back(sg.cb, sg.cn);
                ng.calls.push_back(c);
            }
            ng.columns.assign(1, ng.calls.front());
            if (i) o.s += ',';
            append_group_json(o.s, ng);
            o.open_ = false; // append_group_json wrote a value: the next key needs a separator
        }
        o.raw("]}");
    }
    return o.raw("]").raw("}").s;
}

// Container reader: structure now, identity when a source model is supplied.
struct Reader {
    Fd fd;
    V manifest;
    struct Rank {
        uint64_t offset = 0, bytes = 0;
        std::vector<NativeGroup> groups;
    };
    std::vector<Rank> ranks;
};

Reader open_pack(const std::string& path) {
    Reader r;
    r.fd = Fd(::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW));
    if (r.fd.n < 0) refuse("cannot open " + path);
    struct stat st {};
    if (::fstat(r.fd.n, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < int64_t(kHeaderBytes + kShaBytes))
        refuse("not a regular pack file");
    const uint64_t end = uint64_t(st.st_size) - kShaBytes;
    uint8_t hdr[kHeaderBytes];
    pread_full(r.fd.n, hdr, sizeof(hdr), 0);
    if (std::memcmp(hdr, kMagic, 8) != 0) refuse("invalid .vjpack magic");
    const uint64_t format = get_le(hdr + 8, 4);
    if (format != kPackFormat)
        refuse("pack format " + std::to_string(format) + " is not supported by this build (format " +
               std::to_string(kPackFormat) + "); rewrite it with vj_pack_write");
    if (get_le(hdr + 12, 4) != cache::kPlannerVersion) refuse("planner version mismatch");
    const uint64_t mlen = get_le(hdr + 16, 8);
    if (!mlen || mlen > kMaxManifestBytes || mlen > end - kHeaderBytes) refuse("invalid manifest length");
    std::string mraw(size_t(mlen), '\0');
    pread_full(r.fd.n, mraw.data(), mraw.size(), kHeaderBytes);
    if (!json::parse(std::string_view(mraw), r.manifest) || !r.manifest.is_object()) refuse("invalid manifest JSON");
    unique_keys(r.manifest);
    uint64_t prev_end = kHeaderBytes + mlen;
    for (const auto& rv : array(r.manifest, "ranks")) {
        Reader::Rank rk;
        rk.offset = integer(rv, "offset");
        rk.bytes = integer(rv, "bytes");
        if (rk.offset % kBlobAlign || rk.offset < prev_end || rk.offset > end || rk.bytes > end - rk.offset)
            refuse("invalid or overlapping rank extent");
        prev_end = rk.offset + rk.bytes;
        uint64_t prev = 0;
        for (const auto& tv : array(rv, "tensors")) {
            NativeGroup g;
            std::string err;
            if (!parse_group_json(tv, g, err)) refuse(err);
            if (!is_hex64(g.sha256)) refuse("invalid group digest");
            if (g.offset < prev || g.offset % kTensorAlignmentBytes != 0 || g.offset > rk.bytes ||
                g.bytes > rk.bytes - g.offset)
                refuse("invalid or overlapping group extent");
            if (g.bytes == 0 && g.rows == 0) refuse("empty group");
            prev = g.offset + g.bytes;
            rk.groups.push_back(std::move(g));
        }
        r.ranks.push_back(std::move(rk));
    }
    if (prev_end > end || end - prev_end >= kBlobAlign) refuse("trailing bytes after the last rank blob");
    return r;
}

// Identity: source metadata/tensor table + the exact plan for (targets, tp, rank bandwidths) re-derived.
Manifest bind_pack(const Reader& r, const std::string& source_model, uint32_t tp) {
    const std::string model_hash = str(r.manifest, "model_hash");
    const std::string layout = str(r.manifest, "layout_hash");
    if (!is_hex64(model_hash) || !is_hex64(layout)) refuse("invalid model/layout digest");
    GgufFile src;
    if (!src.open(source_model)) refuse(src.error());
    if (cache::model_identity(src) != model_hash) refuse("source identity mismatch (different model)");
    PlanOptions po;
    const uint64_t pack_tp = integer(r.manifest, "tp");
    if (pack_tp > 8) refuse("pack tp out of range");
    po.tp = uint32_t(pack_tp);
    if (tp && po.tp != tp) refuse("pack tp does not match the requested tp");
    for (const auto& x : array(r.manifest, "rank_bw")) {
        if (!x.is_number() || x.num <= 0) refuse("invalid rank bandwidth");
        po.rank_bw.push_back(x.num);
    }
    po.targets.clear();
    for (const auto& x : array(r.manifest, "targets")) {
        Target t;
        if (!x.is_number()) refuse("invalid target");
        if (x.num == double(Target::Trunk)) t = Target::Trunk;
        else if (x.num == double(Target::Head)) t = Target::Head;
        else if (x.num == double(Target::Experts)) t = Target::Experts;
        else refuse("unknown pack target");
        po.targets.push_back(t);
    }
    Manifest m = plan(src, po);
    set_source_identity(m, src);
    if (layout_hash(m) != layout) refuse("layout digest mismatch (different source/targets/tp/bandwidths)");
    return m;
}

} // namespace

PackStats write_pack(const std::string& out_path, Manifest& m, const std::string& source_path) {
    if (m.weights.empty()) refuse("refusing to write an empty pack");
    auto pl = plan_payload(m);
    std::vector<std::vector<std::string>> payload(m.tp);
    std::vector<size_t> seen(m.tp, 0);
    const PackStats st = materialize(source_path, m, [&](const Stored& s) {
        if (s.group.rank < 0) return;
        auto& r = pl[size_t(s.group.rank)];
        const size_t i = seen[size_t(s.group.rank)]++;
        r.kind.push_back(plane_kind_name(s.bytes.kind));
        r.sha.push_back(s.bytes.sha256);
        r.qs_stride.push_back(s.bytes.qs_stride);
        r.dm_stride.push_back(s.bytes.dm_stride);
        (void)i;
        payload[size_t(s.group.rank)].push_back(s.bytes.bytes);
    });
    for (size_t r = 0; r < pl.size(); ++r)
        if (seen[r] != pl[r].ptrs.size()) refuse("payload pass did not cover every rank group");
    std::vector<uint64_t> rank_off(m.tp, 0);
    std::string manifest = render_manifest(m, pl, rank_off);
    for (int round = 0; round < 8; ++round) {
        uint64_t cursor = align_up(kHeaderBytes + manifest.size(), kBlobAlign);
        std::vector<uint64_t> next(m.tp);
        for (size_t r = 0; r < m.tp; ++r) {
            next[r] = cursor;
            cursor = add(cursor, align_up(pl[r].bytes, kBlobAlign));
        }
        if (next == rank_off) break;
        rank_off = next;
        manifest = render_manifest(m, pl, rank_off);
    }
    {
        uint64_t cursor = align_up(kHeaderBytes + manifest.size(), kBlobAlign);
        for (size_t r = 0; r < m.tp; ++r) {
            if (rank_off[r] != cursor) refuse("header size did not converge");
            cursor = add(cursor, align_up(pl[r].bytes, kBlobAlign));
        }
        if (cursor > kMaxJsonInt) refuse("pack too large for v2 JSON offsets");
    }
    std::vector<char> head;
    head.insert(head.end(), kMagic, kMagic + 8);
    put_le(head, kPackFormat, 4);
    put_le(head, cache::kPlannerVersion, 4);
    put_le(head, manifest.size(), 8);
    head.insert(head.end(), manifest.begin(), manifest.end());
    head.resize(size_t(rank_off.empty() ? align_up(kHeaderBytes + manifest.size(), kBlobAlign) : rank_off[0]), 0);
    bundle::Sha256 fh;
    fh.update(reinterpret_cast<const uint8_t*>(head.data()), head.size());
    const std::string tmp = out_path + ".tmp";
    Fd fd(::open(tmp.c_str(), O_RDWR | O_CREAT | O_TRUNC | O_CLOEXEC, 0644));
    if (fd.n < 0) refuse("cannot write " + tmp);
    pwrite_full(fd.n, head.data(), head.size(), 0);
    uint64_t cursor = head.size();
    for (size_t r = 0; r < m.tp; ++r) {
        std::vector<char> blob(size_t(align_up(pl[r].bytes, kBlobAlign)), 0);
        for (size_t i = 0; i < payload[r].size(); ++i) {
            if (pl[r].offsets[i] + payload[r][i].size() > blob.size()) refuse("group outside its rank blob");
            std::memcpy(blob.data() + pl[r].offsets[i], payload[r][i].data(), payload[r][i].size());
        }
        fh.update(reinterpret_cast<const uint8_t*>(blob.data()), blob.size());
        pwrite_full(fd.n, blob.data(), blob.size(), cursor);
        cursor = add(cursor, blob.size());
        payload[r] = {};
    }
    const auto digest = fh.finish();
    pwrite_full(fd.n, digest.data(), digest.size(), cursor);
    if (::fsync(fd.n) != 0) refuse("fsync failed");
    fd = Fd{};
    if (::rename(tmp.c_str(), out_path.c_str()) != 0) {
        std::remove(tmp.c_str());
        refuse("rename failed");
    }
    PackStats done = st;
    done.total = add(cursor, kShaBytes);
    return done;
}

PackStats read_pack(const std::string& path, const std::string& source_path, Manifest* out, const GroupSink& sink) {
    const Reader r = open_pack(path);
    Manifest m = bind_pack(r, source_path, 0);
    PackStats st;
    st.weights = m.weights.size();
    for (size_t ri = 0; ri < r.ranks.size(); ++ri) {
        for (const auto& g : r.ranks[ri].groups) {
            std::string bytes(size_t(g.bytes), '\0');
            pread_full(r.fd.n, bytes.data(), bytes.size(), r.ranks[ri].offset + g.offset);
            bundle::Sha256 gh;
            gh.update(reinterpret_cast<const uint8_t*>(bytes.data()), bytes.size());
            if (bundle::to_hex(gh.finish()) != g.sha256) refuse("group checksum mismatch: " + g.tensor);
            ++st.groups;
            st.packed = add(st.packed, bytes.size());
            if (sink) {
                Stored s;
                s.group.tensor = g.tensor;
                s.group.first = g.first;
                s.group.rows = g.rows;
                s.group.cn = g.cols;
                s.group.cb = g.cb;
                s.group.rank = int(ri);
                s.group.col_list = g.cols_list;
                s.group.bytes = g.bytes;
                s.bytes.bytes = std::move(bytes);
                s.bytes.qs_stride = g.qs_stride;
                s.bytes.dm_stride = g.dm_stride;
                s.bytes.sha256 = g.sha256;
                sink(s);
            }
        }
    }
    st.total = st.packed;
    if (out) *out = std::move(m);
    return st;
}

} // namespace vegajet::pack::planes

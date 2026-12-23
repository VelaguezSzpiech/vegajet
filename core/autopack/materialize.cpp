// SPDX-License-Identifier: AGPL-3.0-only
#include "core/autopack/materialize.hpp"
#include "core/hsaco_bundle.hpp"
#include "core/json_lite.hpp"
#include "core/quant_repacker.hpp"
#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstring>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>

namespace vegajet::pack {
namespace {
using V = json::Value;
[[noreturn]] void refuse(const std::string& why) {
    throw std::runtime_error("materialize: " + why);
}
uint64_t add(uint64_t a, uint64_t b) {
    if (b > UINT64_MAX - a) refuse("byte count overflow");
    return a + b;
}
uint64_t mul(uint64_t a, uint64_t b) {
    if (a && b > UINT64_MAX / a) refuse("byte count overflow");
    return a * b;
}
const V& field(const V& v, const char* key, V::Type type) {
    const auto* p = v.get(key);
    if (!p || p->type != type) refuse(std::string("missing/invalid ") + key);
    return *p;
}
uint64_t number(const V& v) {
    // json_lite stores doubles: refuse integers outside its exact range.
    if (!v.is_number() || !std::isfinite(v.num) || v.num < 0 || v.num > 9007199254740991.0 ||
        std::floor(v.num) != v.num)
        refuse("inexact/invalid integer");
    return uint64_t(v.num);
}
uint64_t num(const V& v, const char* key) {
    return number(field(v, key, V::Type::Number));
}
std::string str(const V& v, const char* key) {
    return field(v, key, V::Type::String).str;
}
bool flag(const V& v, const char* key) {
    return field(v, key, V::Type::Bool).b;
}
void unique_keys(const V& v) {
    std::set<std::string> seen;
    for (const auto& kv : v.obj) {
        if (!seen.insert(kv.first).second) refuse("duplicate JSON key");
        unique_keys(kv.second);
    }
    for (const auto& x : v.arr)
        unique_keys(x);
}
uint32_t layer_of(const std::string& name) {
    if (name.compare(0, 4, "blk.")) return UINT32_MAX;
    const auto end = name.find('.', 4);
    uint32_t layer = 0;
    if (end == std::string::npos) refuse("invalid layer name");
    const auto r = std::from_chars(name.data() + 4, name.data() + end, layer);
    if (r.ec != std::errc() || r.ptr != name.data() + end) refuse("invalid layer name");
    return layer;
}
struct Slice {
    const GgufTensorInfo* tensor = nullptr;
    uint64_t begin = 0, end = 0, offset = 0, rowbytes = 0, chunk_rows = 0;
    uint32_t layer = UINT32_MAX, expert = UINT32_MAX;
    int rank = -1;
    bool cut = false, fwht = false;
    std::string format;
    uint32_t group = 0, bits = 0;
};
bool sub4_format(const std::string& format) {
    return format == "VJ_Q3_DOT8" || format == "VJ_Q2_DOT8";
}
quant::NativeFormat sub4_native(const std::string& format) {
    return format == "VJ_Q3_DOT8" ? quant::NativeFormat::VJ_Q3_DOT8 : quant::NativeFormat::VJ_Q2_DOT8;
}
// Conservative peak payload heap bound, including repacker temporaries, geometric
// vector growth in IQ, concatenation and a decoded FP32 chunk. No whole tensor decode.
uint64_t row_work(const Slice& s) {
    const uint64_t c = s.tensor->ne[0];
    if (s.format == "source") return s.rowbytes;
    return add(mul(8, add(s.rowbytes, add(mul(c, 4), 2048))), 4096);
}
std::vector<Slice> validate(GgufFile& f, const cache::Pack& pack, const MaterializeOptions& o) {
    if (!o.rows_per_buffer || !o.working_bytes) refuse("zero stream bound");
    if (f.tensors().empty() || pack.placement_json.size() > (4ull << 20)) refuse("empty model/oversize placement");
    if (pack.identity.planner_version != cache::kPlannerVersion || pack.ranks.empty() ||
        pack.ranks.size() > hw::kMaxGpus)
        refuse("unsupported planner/rank count");
    for (const auto& rank : pack.ranks)
        if (!rank.bytes.empty()) refuse("expected metadata-only v2 pack");
    if (pack.placement_json == "{}" || pack.identity.placement_hash != cache::digest(pack.placement_json))
        refuse("placement identity mismatch");
    (void)cache::key(pack.identity);
    if (cache::model_identity(f) != pack.identity.model_hash) refuse("model identity mismatch");
    V p;
    if (!json::Parser(pack.placement_json, 32).parse(p) || !p.is_object()) refuse("invalid placement JSON");
    unique_keys(p);
    if (num(p, "schema") != 1 || !flag(p, "metadata_only") || !flag(p, "fits") || !str(p, "error").empty() ||
        !num(p, "context") || !num(p, "batch"))
        refuse("refused/unsupported placement");
    const auto& cards = field(p, "cards", V::Type::Array).arr;
    if (cards.size() != pack.ranks.size()) refuse("card/rank count mismatch");
    std::vector<uint64_t> weights(cards.size(), 0);
    uint64_t host = 0;
    using Group = std::pair<std::string, uint32_t>;
    std::map<Group, std::vector<size_t>> groups;
    std::map<std::pair<uint32_t, uint32_t>, std::pair<bool, bool>> expert_routes;
    std::vector<Slice> slices;
    for (const auto& x : field(p, "slices", V::Type::Array).arr) {
        Slice s;
        s.tensor = f.tensor(str(x, "tensor"));
        if (!s.tensor) refuse("tensor not in model");
        const auto& t = *s.tensor;
        const bool expert = t.name.find("_exps.") != std::string::npos || t.name.find(".experts.") != std::string::npos;
        if (!t.n_dims || t.n_dims > (expert ? 3u : 2u) || (expert && t.n_dims != 3))
            refuse("unsupported tensor layout");
        const auto& dims = field(x, "dims", V::Type::Array).arr;
        if (num(x, "type") != t.type || dims.size() != t.n_dims) refuse("source type/dimensions mismatch");
        for (size_t d = 0; d < dims.size(); ++d)
            if (number(dims[d]) != t.ne[d]) refuse("source dimensions mismatch");
        const auto layer = num(x, "layer"), e = num(x, "expert");
        if (layer != layer_of(t.name) || e > UINT32_MAX || (expert ? e >= t.ne[2] : e != UINT32_MAX))
            refuse("layer/expert identity mismatch");
        if (expert && (layer == UINT32_MAX || str(x, "role") != "experts")) refuse("invalid expert role");
        s.layer = uint32_t(layer);
        s.expert = uint32_t(e);
        const auto& rank = field(x, "rank", V::Type::Number);
        if (rank.num == -1)
            s.rank = -1;
        else {
            const auto r = number(rank);
            if (r >= cards.size()) refuse("rank out of range");
            s.rank = int(r);
        }
        s.cut = flag(x, "cut");
        if ((s.rank < 0 && !expert) || (s.cut && s.rank >= 0)) refuse("invalid host/cut route");
        if (expert) {
            const auto route = std::make_pair(s.rank < 0, s.cut);
            const auto inserted = expert_routes.emplace(std::make_pair(s.layer, s.expert), route);
            if (!inserted.second && inserted.first->second != route) refuse("inconsistent expert route");
        }
        const auto traits = ggml_type_traits(t.type);
        if (!traits.block_elems || t.ne[0] % traits.block_elems) refuse("unaligned source row");
        s.rowbytes = mul(t.ne[0] / traits.block_elems, traits.block_bytes);
        s.begin = num(x, "row_begin");
        s.end = num(x, "row_end");
        s.offset = num(x, "source_offset");
        const uint64_t rows = t.n_dims == 1 ? 1 : t.ne[1];
        if (s.begin >= s.end || s.end > rows) refuse("row range out of bounds");
        const auto offset = add(t.offset, mul(add(mul(expert ? e : 0, rows), s.begin), s.rowbytes));
        const auto bytes = mul(s.end - s.begin, s.rowbytes);
        if (s.offset != offset || num(x, "bytes") != bytes || s.offset < t.offset ||
            s.offset - t.offset > t.n_bytes() || bytes > t.n_bytes() - (s.offset - t.offset))
            refuse("source extent mismatch");
        uint64_t resident_bytes = bytes;
        s.format = "source";
        if (x.get("format")) s.format = str(x, "format");
        if (x.get("fwht64")) s.fwht = flag(x, "fwht64");
        if (s.fwht && s.format != "VJ_Q4_DOT8") refuse("FWHT requires VJ_Q4_DOT8");
        if (s.format != "source") {
            if (s.rank < 0) refuse("host experts must retain source format");
            if (s.format != "VJ_Q8_DP4A" && s.format != "VJ_Q4_DOT8" && s.format != "VJ_Q4_A8" &&
                s.format != "VJ_IQ_PACKED" && !sub4_format(s.format))
                refuse("unsupported GPU format: " + s.format);
            const auto type = static_cast<quant::DiskQuantType>(t.type);
            if (t.ne[0] > UINT32_MAX || !quant::DecoderRegistry::instance().row_bytes(type, t.ne[0]) ||
                (s.format != "VJ_IQ_PACKED" && t.ne[0] % (s.fwht ? 64 : 32)))
                refuse("unsupported repack geometry/type");
        }
        if (sub4_format(s.format)) {
            const auto fmt = sub4_native(s.format);
            if (!expert || str(x, "role") != "experts" || t.ne[0] % 64 || num(x, "group") != 64 ||
                num(x, "bits") != quant::sub4_bits(fmt) || !x.get("xor") || flag(x, "xor"))
                refuse("unsupported sub4 role/geometry/metadata");
            if (fmt == quant::NativeFormat::VJ_Q2_DOT8 && !flag(p, "capacity_mode"))
                refuse("Q2 requires explicit capacity mode");
            s.group = 64;
            s.bits = quant::sub4_bits(fmt);
            resident_bytes = quant::sub4_tensor_bytes(fmt, s.end - s.begin, t.ne[0], s.group);
            if (!resident_bytes || num(x, "planned_bytes") != resident_bytes)
                refuse("sub4 packed byte accounting mismatch");
        } else if (x.get("planned_bytes") || x.get("bits") || x.get("group") || x.get("xor")) {
            refuse("sub4 metadata on non-sub4 slice");
        }
        if (s.rank < 0)
            host = add(host, bytes);
        else
            weights[size_t(s.rank)] = add(weights[size_t(s.rank)], resident_bytes);
        s.chunk_rows = std::min<uint64_t>(o.rows_per_buffer, o.working_bytes / row_work(s));
        if (!s.chunk_rows) refuse("one row exceeds working_bytes");
        groups[{t.name, s.expert}].push_back(slices.size());
        slices.push_back(std::move(s));
    }
    // Refuse gaps, overlaps, duplicate/missing replicas, omitted tensors/experts.
    uint64_t expected_groups = 0;
    std::set<std::string> names;
    for (const auto& t : f.tensors()) {
        if (!names.insert(t.name).second) refuse("duplicate source tensor name");
        expected_groups = add(expected_groups, t.n_dims == 3 ? t.ne[2] : 1);
        if (!groups.count({t.name, t.n_dims == 3 ? 0u : UINT32_MAX})) refuse("tensor missing from placement");
    }
    if (groups.size() != expected_groups) refuse("missing expert group");
    for (auto& g : groups) {
        auto& ids = g.second;
        const auto& t = *slices[ids.front()].tensor;
        const uint64_t rows = t.n_dims == 1 ? 1 : t.ne[1];
        const bool replicated = t.n_dims == 1 || t.name.find("norm") != std::string::npos;
        std::set<int> ranks;
        uint64_t end = 0;
        std::sort(ids.begin(), ids.end(), [&](size_t a, size_t b) { return slices[a].begin < slices[b].begin; });
        for (size_t i : ids) {
            const auto& s = slices[i];
            if (!ranks.insert(s.rank).second || (replicated ? s.begin != 0 : s.begin != end))
                refuse("overlapping/gapped/duplicate slices");
            if (replicated && (s.rank < 0 || s.end != rows)) refuse("invalid replicated slice");
            end = s.end;
        }
        if (end != rows || (replicated && ranks.size() != cards.size()) || (ranks.count(-1) && ranks.size() != 1))
            refuse("incomplete/contradictory coverage");
    }
    if (num(p, "ram_bytes") != host) refuse("host byte accounting mismatch");
    for (size_t r = 0; r < cards.size(); ++r) {
        const auto& c = cards[r];
        const auto total =
            add(add(add(add(weights[r], num(c, "kv")), num(c, "activations")), num(c, "workspace")), num(c, "reserve"));
        if (num(c, "rank") != r || num(c, "weights") != weights[r] || num(c, "total") != total ||
            total > num(c, "capacity"))
            refuse("card byte accounting/capacity mismatch");
    }
    return slices;
}
template <class T> void plane(HostBuffer& out, const char* name, const std::vector<T>& data, uint64_t stride) {
    const size_t n = data.size() * sizeof(T), off = out.bytes.size();
    out.bytes.resize(off + n);
    if (n) std::memcpy(out.bytes.data() + off, data.data(), n);
    out.planes.push_back({name, off, n, stride});
}
void repack(HostBuffer& b, const uint8_t* src, uint64_t src_bytes, const Slice& s, uint32_t rows) {
    const auto type = static_cast<quant::DiskQuantType>(s.tensor->type);
    const auto cols = uint32_t(s.tensor->ne[0]);
    if (s.format == "source") {
        b.bytes.assign(src, src + src_bytes);
        b.planes.push_back({"source", 0, b.bytes.size(), s.rowbytes});
    } else if (s.format == "VJ_Q8_DP4A") {
        auto p = quant::repack_to_vj_q8(type, src, rows, cols);
        b.bytes.reserve(p.total_bytes());
        plane(b, "qs", p.qs, cols);
        plane(b, "ds", p.ds, cols / 32 * 2);
    } else if (s.format == "VJ_Q4_DOT8") {
        auto p = quant::repack_to_vj_q4_dot8(type, src, rows, cols, s.fwht);
        b.bytes.reserve(p.total_bytes());
        plane(b, "qs", p.qs, cols / 2);
        plane(b, "ds", p.ds, cols / 32 * 2);
    } else if (s.format == "VJ_Q4_A8") {
        auto p = quant::repack_to_vj_q4_a8(type, src, rows, cols);
        b.bytes.reserve(p.total_bytes());
        plane(b, "qs", p.qs, p.qs_row_stride_bytes);
        plane(b, "dm", p.dm, uint64_t(p.dm_row_stride_u32) * 4);
    } else if (sub4_format(s.format)) {
        auto p = quant::repack_to_vj_sub4(type, src, rows, cols, sub4_native(s.format), s.group);
        b.bytes.reserve(p.total_bytes());
        b.group = s.group;
        b.bits = s.bits;
        b.tcc_xor = false;
        plane(b, "qs", p.qs, uint64_t(cols) / 32 * s.bits * 4);
        plane(b, "dm", p.dm, uint64_t(cols) / s.group * 4);
    } else if (s.format == "VJ_IQ_PACKED") {
        quant::PackedVjIq p;
        if (src_bytes > SIZE_MAX || !quant::repack_to_vj_iq_checked(type, src, size_t(src_bytes), rows, cols, p))
            refuse("IQ repack failed for " + b.tensor);
        b.bytes.reserve(p.total_bytes());
        plane(b, "scale", p.scale_plane, p.scale_plane.size() / rows);
        plane(b, "sign", p.sign_plane, p.sign_plane.size() / rows);
        plane(b, "index", p.index_plane, p.index_plane.size() / rows);
    } else
        refuse("unsupported repack format");
}
} // namespace
MaterializeReport materialize(const std::string& model, const cache::Pack& pack, const BufferSink& rank_sink,
                              const BufferSink& host_sink, const MaterializeOptions& o) {
    if (!rank_sink || !host_sink) refuse("both output sinks are required");
    GgufFile f;
    if (!f.open(model)) refuse(f.error());
    const auto slices = validate(f, pack, o); // no tensor_data() before this point
    MaterializeReport result;
    result.model_identity = pack.identity.model_hash;
    result.pack_key = cache::key(pack.identity);
    result.ranks.resize(pack.ranks.size());
    for (const auto& s : slices) {
        const auto* base = f.tensor_data(*s.tensor);
        if (!base) refuse(f.error());
        for (uint64_t row = s.begin; row < s.end;) {
            const auto rows = std::min(s.chunk_rows, s.end - row);
            HostBuffer b;
            b.tensor = s.tensor->name;
            b.format = s.format;
            b.rank = s.rank;
            b.cut = s.cut;
            b.fwht64 = s.fwht;
            b.layer = s.layer;
            b.expert = s.expert;
            b.row_begin = row;
            b.row_end = row + rows;
            b.cols = s.tensor->ne[0];
            b.source_type = s.tensor->type;
            b.source_offset = add(s.offset, mul(row - s.begin, s.rowbytes));
            const auto* src = base + (b.source_offset - s.tensor->offset);
            // Release even if a repacker or the consumer throws.
            struct Release {
                GgufFile& f;
                const uint8_t* p;
                uint64_t bytes;
                ~Release() { f.release(p, bytes); }
            } release{f, src, mul(rows, s.rowbytes)};
            repack(b, src, release.bytes, s, uint32_t(rows));
            b.sha256 = bundle::to_hex(bundle::sha256(b.bytes.data(), b.bytes.size()));
            auto& total = s.rank < 0 ? result.host : result.ranks[size_t(s.rank)];
            total.bytes = add(total.bytes, b.bytes.size());
            ++total.buffers;
            for (uint8_t byte : b.bytes) {
                total.fnv1a64 ^= byte;
                total.fnv1a64 *= 1099511628211ull;
            }
            result.peak_buffer_bytes = std::max<uint64_t>(result.peak_buffer_bytes, b.bytes.size());
            (s.rank < 0 ? host_sink : rank_sink)(b);
            row += rows;
        }
    }
    return result;
}
} // namespace vegajet::pack

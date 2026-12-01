// SPDX-License-Identifier: AGPL-3.0-only
#include "vegajet/vjpack_write.hpp"

#include <cstring>
#include <stdexcept>

namespace vegajet::pack {
namespace {

[[noreturn]] void refuse(const std::string& why) { throw std::runtime_error("vjpack write: " + why); }

uint64_t mul_checked(uint64_t a, uint64_t b) {
    if (a && b > UINT64_MAX / a) refuse("byte count overflow");
    return a * b;
}

void append_raw(std::string& out, const void* p, size_t n) {
    if (n) out.append(static_cast<const char*>(p), n);
}

StoredGroup finish(StoredGroup g) {
    bundle::Sha256 h;
    h.update(reinterpret_cast<const uint8_t*>(g.bytes.data()), g.bytes.size());
    g.sha256 = bundle::to_hex(h.finish());
    return g;
}

} // namespace

const char* plane_kind_name(PlaneKind k) {
    switch (k) {
        case PlaneKind::Q4a8: return "q4a8";
        case PlaneKind::Q8: return "q8";
        case PlaneKind::Iq: return "iq";
    }
    return "?";
}

namespace {
// A multi-segment group records the local row count of every segment so the hook can check that the segments of
// the group it serves add up to the call's staging rows.
void check_segments(const char* what, const std::vector<uint32_t>& seg_rows, uint32_t rows,
                    std::vector<uint32_t>& out) {
    if (seg_rows.empty()) return;
    uint64_t total = 0;
    for (uint32_t r : seg_rows) {
        if (!r) refuse(std::string(what) + ": empty segment");
        total += r;
    }
    if (total != rows) refuse(std::string(what) + ": segment rows do not add up to the group rows");
    out = seg_rows;
}
} // namespace

StoredGroup store_q4a8(const std::vector<uint8_t>& qs, const std::vector<uint32_t>& dm, uint32_t rows,
                       std::vector<uint32_t> seg_rows) {
    if (!rows || qs.empty() || dm.empty()) refuse("empty VJ_Q4_A8 planes");
    if (qs.size() % rows || dm.size() % rows) refuse("VJ_Q4_A8 planes are not a whole number of rows");
    StoredGroup g;
    g.kind = PlaneKind::Q4a8;
    g.qs_stride = qs.size() / rows;
    g.dm_stride = mul_checked(dm.size() / rows, 4);
    if (!g.qs_stride || !g.dm_stride) refuse("zero VJ_Q4_A8 stride");
    check_segments("VJ_Q4_A8", seg_rows, rows, g.seg_rows);
    g.bytes.reserve(qs.size() + dm.size() * 4u);
    append_raw(g.bytes, qs.data(), qs.size());
    append_raw(g.bytes, dm.data(), dm.size() * 4u);
    return finish(std::move(g));
}

StoredGroup store_q8(const std::vector<int8_t>& qs, const std::vector<uint16_t>& ds, uint32_t rows,
                     std::vector<uint32_t> seg_rows) {
    if (!rows || qs.empty() || ds.empty()) refuse("empty VJ_Q8_DP4A planes");
    if (qs.size() % rows || ds.size() % rows) refuse("VJ_Q8_DP4A planes are not a whole number of rows");
    StoredGroup g;
    g.kind = PlaneKind::Q8;
    g.qs_stride = qs.size() / rows;
    g.dm_stride = mul_checked(ds.size() / rows, 2); // fp16 scale bytes per row
    if (!g.qs_stride || !g.dm_stride) refuse("zero VJ_Q8_DP4A stride");
    check_segments("VJ_Q8_DP4A", seg_rows, rows, g.seg_rows);
    g.bytes.reserve(qs.size() + ds.size() * 2u);
    append_raw(g.bytes, qs.data(), qs.size());
    append_raw(g.bytes, ds.data(), ds.size() * 2u);
    return finish(std::move(g));
}

StoredGroup store_iq(const std::vector<uint8_t>& scale, const std::vector<uint8_t>& sign,
                     const std::vector<uint8_t>& index, uint32_t rows) {
    if (!rows) refuse("empty VJ_IQ_PACKED group");
    const uint64_t total = uint64_t(scale.size()) + sign.size() + index.size();
    if (!total || total % rows) refuse("VJ_IQ_PACKED planes are not a whole number of rows");
    StoredGroup g;
    g.kind = PlaneKind::Iq;
    g.qs_stride = total / rows;
    g.dm_stride = 0;
    g.bytes.reserve(size_t(total));
    append_raw(g.bytes, scale.data(), scale.size());
    append_raw(g.bytes, sign.data(), sign.size());
    append_raw(g.bytes, index.data(), index.size());
    return finish(std::move(g));
}

namespace {
void append_columns_json(std::string& s, const NativeGroupCall& c) {
    s += "[";
    for (size_t i = 0; i < c.columns.size(); ++i) {
        if (i) s += ',';
        s += "{\"cb\":" + std::to_string(c.columns[i].first) + ",\"cols\":" + std::to_string(c.columns[i].second) + "}";
    }
    s += "]";
}
} // namespace

// Group entry (v3): the legacy single-run fields stay first and keep their meaning for a one-segment group;
// "columns" lists every segment's column window; a multi-segment group adds "kind":"fused" and "calls".
void append_group_json(std::string& s, const NativeGroup& g) {
    s += "{\"kind\":" + json::quote(g.kind) + ",\"tensor\":" + json::quote(g.tensor) +
         ",\"source_type\":" + std::to_string(g.source_type) + ",\"expert\":" + std::to_string(g.expert) +
         ",\"layer\":" + std::to_string(g.layer) + ",\"offset\":" + std::to_string(g.offset) +
         ",\"bytes\":" + std::to_string(g.bytes) + ",\"first\":" + std::to_string(g.first) +
         ",\"rows\":" + std::to_string(g.rows) + ",\"cb\":" + std::to_string(g.cb) +
         ",\"cols\":" + std::to_string(g.cols) + ",\"qs_stride\":" + std::to_string(g.qs_stride) +
         ",\"dm_stride\":" + std::to_string(g.dm_stride) + ",\"expert_bytes\":" + std::to_string(g.expert_bytes);
    if (!g.calls.empty()) {
        s += ",\"calls\":[";
        for (size_t i = 0; i < g.calls.size(); ++i) {
            const NativeGroupCall& c = g.calls[i];
            if (i) s += ',';
            s += "{\"tensor\":" + json::quote(c.tensor) + ",\"seg\":" + json::quote(c.seg);
            if (c.kind == "list") {
                s += ",\"src_rows\":[";
                for (size_t k = 0; k < c.src_rows.size(); ++k) {
                    if (k) s += ',';
                    s += std::to_string(c.src_rows[k]);
                }
                s += "]";
            } else {
                s += ",\"first\":" + std::to_string(c.first) + ",\"rows\":" + std::to_string(c.rows);
            }
            s += ",\"columns\":";
            append_columns_json(s, c);
            s += "}";
        }
        s += "]";
    }
    if (!g.columns.empty()) {
        s += ",\"columns\":";
        append_columns_json(s, g.columns.front());
    }
    if (!g.cols_list.empty()) {
        s += ",\"cols_list\":[";
        for (size_t i = 0; i < g.cols_list.size(); ++i) {
            if (i) s += ',';
            s += std::to_string(g.cols_list[i]);
        }
        s += "]";
    }
    s += ",\"sha256\":" + json::quote(g.sha256) + ",\"alignment\":256}";
}

bool parse_group_json(const json::Value& v, NativeGroup& g, std::string& err) {
    auto str = [&](const json::Value& obj, const char* k, std::string& out) {
        const auto* p = obj.get(k);
        if (!p || p->type != json::Value::Type::String) {
            err = std::string("missing string ") + k;
            return false;
        }
        out = p->str;
        return true;
    };
    auto num = [&](const json::Value& obj, const char* k, uint64_t& out) {
        const auto* p = obj.get(k);
        if (!p || p->type != json::Value::Type::Number || p->num < 0 || p->num > 9007199254740991.0) {
            err = std::string("missing integer ") + k;
            return false;
        }
        out = uint64_t(p->num);
        return true;
    };
    auto columns = [&](const json::Value& obj, std::vector<std::pair<uint64_t, uint64_t>>& out) {
        const auto* cols = obj.get("columns");
        if (!cols) return true; // legacy entry: the single cb/cols above
        if (!cols->is_array()) {
            err = "columns is not an array";
            return false;
        }
        for (const auto& c : cols->arr) {
            uint64_t cb = 0, n = 0;
            if (!c.is_object() || !num(c, "cb", cb) || !num(c, "cols", n)) {
                err = "column window entry invalid";
                return false;
            }
            out.emplace_back(cb, n);
        }
        return true;
    };
    uint64_t expert = 0, layer = 0, stype = 0;
    if (!str(v, "kind", g.kind) || !str(v, "tensor", g.tensor) || !str(v, "sha256", g.sha256) ||
        !num(v, "source_type", stype) || !num(v, "expert", expert) || !num(v, "layer", layer) ||
        !num(v, "offset", g.offset) || !num(v, "bytes", g.bytes) || !num(v, "first", g.first) ||
        !num(v, "rows", g.rows) || !num(v, "cb", g.cb) || !num(v, "cols", g.cols) || !num(v, "qs_stride", g.qs_stride) ||
        !num(v, "dm_stride", g.dm_stride) || !num(v, "expert_bytes", g.expert_bytes))
        return false;
    if (expert > UINT32_MAX || stype > UINT32_MAX) {
        err = "expert/source_type exceeds uint32";
        return false;
    }
    g.source_type = uint32_t(stype);
    g.expert = uint32_t(expert);
    g.layer = uint32_t(layer);
    if (const auto* c = v.get("cols_list")) {
        if (!c->is_array()) {
            err = "cols_list is not an array";
            return false;
        }
        for (const auto& x : c->arr) g.cols_list.push_back(uint32_t(x.num));
    }
    if (const auto* calls = v.get("calls")) {
        if (!calls->is_array()) {
            err = "calls is not an array";
            return false;
        }
        for (const auto& cv : calls->arr) {
            NativeGroupCall c;
            if (!cv.is_object() || !str(cv, "tensor", c.tensor) || !str(cv, "seg", c.kind)) {
                err = "call entry invalid";
                return false;
            }
            if (c.kind == "list") {
                const auto* rows = cv.get("src_rows");
                if (!rows || !rows->is_array() || rows->arr.empty()) {
                    err = "call row list invalid";
                    return false;
                }
                for (const auto& rv : rows->arr) {
                    if (rv.type != json::Value::Type::Number || rv.num < 0 || rv.num > 9007199254740991.0) {
                        err = "call row id invalid";
                        return false;
                    }
                    c.src_rows.push_back(uint32_t(uint64_t(rv.num)));
                }
                c.rows = c.src_rows.size();
            } else if (c.kind == "run") {
                if (!num(cv, "first", c.first) || !num(cv, "rows", c.rows)) {
                    err = "call run invalid";
                    return false;
                }
            } else {
                err = "unknown call kind " + c.kind;
                return false;
            }
            std::vector<std::pair<uint64_t, uint64_t>> wins;
            if (!columns(cv, wins)) return false;
            c.columns = std::move(wins);
            if (c.columns.empty()) {
                err = "call without a column window";
                return false;
            }
            g.calls.push_back(std::move(c));
        }
    }
    std::vector<std::pair<uint64_t, uint64_t>> wins;
    if (!columns(v, wins)) return false;
    for (const auto& w : wins) {
        NativeGroupCall c;
        c.tensor = g.tensor;
        c.first = g.first;
        c.rows = g.rows;
        c.columns.push_back(w);
        g.columns.push_back(std::move(c));
    }
    return true;
}

} // namespace vegajet::pack

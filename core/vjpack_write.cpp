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

StoredGroup store_q4a8(const std::vector<uint8_t>& qs, const std::vector<uint32_t>& dm, uint32_t rows) {
    if (!rows || qs.empty() || dm.empty()) refuse("empty VJ_Q4_A8 planes");
    if (qs.size() % rows || dm.size() % rows) refuse("VJ_Q4_A8 planes are not a whole number of rows");
    StoredGroup g;
    g.kind = PlaneKind::Q4a8;
    g.qs_stride = qs.size() / rows;
    g.dm_stride = mul_checked(dm.size() / rows, 4);
    if (!g.qs_stride || !g.dm_stride) refuse("zero VJ_Q4_A8 stride");
    g.bytes.reserve(qs.size() + dm.size() * 4u);
    append_raw(g.bytes, qs.data(), qs.size());
    append_raw(g.bytes, dm.data(), dm.size() * 4u);
    return finish(std::move(g));
}

StoredGroup store_q8(const std::vector<int8_t>& qs, const std::vector<uint16_t>& ds, uint32_t rows) {
    if (!rows || qs.empty() || ds.empty()) refuse("empty VJ_Q8_DP4A planes");
    if (qs.size() % rows || ds.size() % rows) refuse("VJ_Q8_DP4A planes are not a whole number of rows");
    StoredGroup g;
    g.kind = PlaneKind::Q8;
    g.qs_stride = qs.size() / rows;
    g.dm_stride = mul_checked(ds.size() / rows, 2); // fp16 scale bytes per row
    if (!g.qs_stride || !g.dm_stride) refuse("zero VJ_Q8_DP4A stride");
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

void append_group_json(std::string& s, const NativeGroup& g) {
    s += "{\"kind\":" + json::quote(g.kind) + ",\"tensor\":" + json::quote(g.tensor) +
         ",\"source_type\":" + std::to_string(g.source_type) + ",\"expert\":" + std::to_string(g.expert) +
         ",\"layer\":" + std::to_string(g.layer) + ",\"offset\":" + std::to_string(g.offset) +
         ",\"bytes\":" + std::to_string(g.bytes) + ",\"first\":" + std::to_string(g.first) +
         ",\"rows\":" + std::to_string(g.rows) + ",\"cb\":" + std::to_string(g.cb) +
         ",\"cols\":" + std::to_string(g.cols) + ",\"qs_stride\":" + std::to_string(g.qs_stride) +
         ",\"dm_stride\":" + std::to_string(g.dm_stride) + ",\"expert_bytes\":" + std::to_string(g.expert_bytes) +
         ",\"sha256\":" + json::quote(g.sha256);
    if (!g.cols_list.empty()) {
        s += ",\"cols_list\":[";
        for (size_t i = 0; i < g.cols_list.size(); ++i) {
            if (i) s += ',';
            s += std::to_string(g.cols_list[i]);
        }
        s += ']';
    }
    s += ",\"alignment\":256}";
}

bool parse_group_json(const json::Value& v, NativeGroup& g, std::string& err) {
    auto str = [&](const char* k, std::string& out) {
        const auto* p = v.get(k);
        if (!p || p->type != json::Value::Type::String) {
            err = std::string("missing string ") + k;
            return false;
        }
        out = p->str;
        return true;
    };
    auto num = [&](const char* k, uint64_t& out) {
        const auto* p = v.get(k);
        if (!p || p->type != json::Value::Type::Number || p->num < 0 || p->num > 9007199254740991.0) {
            err = std::string("missing integer ") + k;
            return false;
        }
        out = uint64_t(p->num);
        return true;
    };
    uint64_t expert = 0, layer = 0, stype = 0;
    if (!str("kind", g.kind) || !str("tensor", g.tensor) || !str("sha256", g.sha256) || !num("source_type", stype) ||
        !num("expert", expert) || !num("layer", layer) || !num("offset", g.offset) || !num("bytes", g.bytes) ||
        !num("first", g.first) || !num("rows", g.rows) || !num("cb", g.cb) || !num("cols", g.cols) ||
        !num("qs_stride", g.qs_stride) || !num("dm_stride", g.dm_stride) || !num("expert_bytes", g.expert_bytes))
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
    return true;
}

} // namespace vegajet::pack

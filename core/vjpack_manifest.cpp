// SPDX-License-Identifier: AGPL-3.0-only
#include "core/vjpack_manifest.hpp"

#include "core/json_lite.hpp"

#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

namespace vegajet::vjpack::manifest {

namespace {

constexpr const char* kFormatTag = "vj-sub4-pack";
// 2: adds the routed bank's separate format, the pack rotation, the expert keep lists and the external tensors.
constexpr uint64_t kVersion = 2;

std::string u64s(uint64_t v) {
    char b[24];
    std::snprintf(b, sizeof b, "%llu", static_cast<unsigned long long>(v));
    return b;
}

uint64_t num_of(const json::Value* v, uint64_t fallback = 0) {
    return v && v->is_number() ? static_cast<uint64_t>(v->num) : fallback;
}

std::string str_of(const json::Value* v, const char* fallback = "") {
    return v && v->is_string() ? v->str : fallback;
}

bool read_file(const std::string& path, std::string& out) {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    if (std::fseek(f, 0, SEEK_END) != 0) {
        std::fclose(f);
        return false;
    }
    const long n = std::ftell(f);
    if (n <= 0) {
        std::fclose(f);
        return false;
    }
    std::rewind(f);
    out.assign(static_cast<size_t>(n), '\0');
    const size_t got = std::fread(out.data(), 1, out.size(), f);
    std::fclose(f);
    return got == out.size();
}

// One sub-4-bit source geometry as JSON: the trunk's, and (when a checkpoint stores them separately) the routed
// bank's. Shared so the two cannot drift apart.
std::string block_quant_json(const BlockQuant& bq) {
    return "{\"present\": " + std::string(bq.present ? "true" : "false") +
           ", \"declared\": " + (bq.declared ? "true" : "false") + ", \"fmt\": " + json::quote(bq.fmt) +
           ", \"scale_fmt\": " + json::quote(bq.scale_fmt) + ", \"block\": [" + u64s(bq.block[0]) + ", " +
           u64s(bq.block[1]) + "]}";
}

void read_block_quant(const json::Value* b, BlockQuant& bq) {
    if (!b || !b->is_object()) return;
    bq.present = b->get("present") && b->get("present")->is_bool() && b->get("present")->b;
    bq.declared = b->get("declared") && b->get("declared")->is_bool() && b->get("declared")->b;
    bq.fmt = str_of(b->get("fmt"));
    bq.scale_fmt = str_of(b->get("scale_fmt"));
    if (const json::Value* bl = b->get("block"); bl && bl->is_array() && bl->arr.size() == 2) {
        bq.block[0] = num_of(&bl->arr[0]);
        bq.block[1] = num_of(&bl->arr[1]);
    }
}

}  // namespace

std::string fold_name(const std::string& name) {
    std::string out;
    out.reserve(name.size());
    for (size_t i = 0; i < name.size();) {
        if (name[i] >= '0' && name[i] <= '9') {
            while (i < name.size() && name[i] >= '0' && name[i] <= '9') ++i;
            out += 'N';
            continue;
        }
        out += name[i++];
    }
    return out;
}

uint64_t Manifest::weights_bytes() const {
    uint64_t n = 0;
    for (const auto& p : patterns) n += p.bytes_each * p.count;
    return n;
}

uint64_t Manifest::tensors() const {
    uint64_t n = 0;
    for (const auto& p : patterns) n += p.count;
    return n;
}

uint64_t Manifest::drafter_bytes() const {
    uint64_t n = 0;
    for (const auto& p : patterns)
        if (p.drafter) n += p.bytes_each * p.count;
    return n;
}

uint64_t Manifest::drafter_tensors() const {
    uint64_t n = 0;
    for (const auto& p : patterns)
        if (p.drafter) n += p.count;
    return n;
}

uint64_t Manifest::external_bytes() const {
    uint64_t n = 0;
    for (const auto& e : external) n += e.bytes;
    return n;
}

bool Manifest::save(const std::string& dir, std::string* err) const {
    std::string o;
    o.reserve(4096 + patterns.size() * 240);
    o += "{\n  \"format\": " + json::quote(kFormatTag) + ",\n";
    o += "  \"version\": " + u64s(kVersion) + ",\n";
    o += "  \"arch\": " + json::quote(arch) + ",\n";
    o += "  \"source\": {\"dir\": " + json::quote(source_dir) + ", \"shards\": " + u64s(source_shards) +
         ", \"tensors\": " + u64s(source_tensors) + ", \"bytes\": " + u64s(source_bytes) + "},\n";
    if (!overlay_dir.empty()) {
        o += "  \"overlay\": {\"dir\": " + json::quote(overlay_dir) + ", \"tensors\": " + u64s(overlay_tensors) +
             ", \"bytes\": " + u64s(overlay_bytes) + ", \"shards\": [";
        for (size_t i = 0; i < overlay_shards.size(); ++i) o += (i ? ", " : "") + json::quote(overlay_shards[i]);
        o += "]},\n";
    }
    o += "  \"block_quant\": " + block_quant_json(block_quant) + ",\n";
    o += "  \"expert_quant\": " + block_quant_json(expert_quant) + ",\n";
    o += "  \"rotation\": {\"scheme\": " + json::quote(rotation.on() ? quant::kBlockRotationScheme : "") +
         ", \"block\": " + u64s(rotation.block) + ", \"seed\": " + u64s(rotation.seed) + "},\n";
    o += "  \"prune\": {\"src_experts\": " + u64s(prune.src_experts) + ", \"kept_experts\": " +
         u64s(prune.kept_experts) + ", \"layers\": [";
    for (size_t i = 0; i < prune.layers.size(); ++i) {
        const auto& L = prune.layers[i];
        o += i ? ", " : "";
        o += "[" + u64s(L.layer) + ", [";
        for (size_t k = 0; k < L.ids.size(); ++k) o += (k ? ", " : "") + u64s(L.ids[k]);
        o += "]]";
    }
    o += "]},\n";
    o += "  \"external\": [";
    for (size_t i = 0; i < external.size(); ++i) {
        const auto& e = external[i];
        o += i ? ",\n    " : "\n    ";
        o += "{\"name\": " + json::quote(e.name) + ", \"bytes\": " + u64s(e.bytes) +
             ", \"shard\": " + json::quote(e.source_shard) + ", \"shard_offset\": " + u64s(e.shard_offset) +
             ", \"mirror\": " + json::quote(e.mirror_path) + "}";
    }
    o += external.empty() ? "],\n" : "\n  ],\n";
    o += "  \"model\": {\"n_layer\": " + u64s(n_layer) + ", \"n_embd\": " + u64s(n_embd) + ", \"n_head\": " +
         u64s(n_head) + ", \"n_head_kv\": " + u64s(n_head_kv) + ", \"head_dim\": " + u64s(head_dim) +
         ", \"n_ctx_train\": " + u64s(n_ctx_train) + ", \"n_expert\": " + u64s(n_expert) +
         ", \"n_expert_used\": " + u64s(n_expert_used) + ", \"kv_elems_per_token\": " + u64s(kv_elems_per_token) +
         ", \"n_kv_layers\": " + u64s(n_kv_layers) + ", \"n_compressed_kv_layers\": " +
         u64s(n_compressed_kv_layers) + "},\n";
    o += "  \"data\": {\"bytes\": " + u64s(data_bytes) + ", \"shards\": [";
    for (size_t i = 0; i < data_shards.size(); ++i) o += (i ? ", " : "") + json::quote(data_shards[i]);
    o += "]},\n";
    const auto& st = structure;
    o += "  \"structure\": {\"q_lora\": " + u64s(st.q_lora) + ", \"qk_nope\": " + u64s(st.qk_nope) +
         ", \"qk_rope\": " + u64s(st.qk_rope) + ", \"v_head_dim\": " + u64s(st.v_head_dim) +
         ", \"o_groups\": " + u64s(st.o_groups) + ", \"index_topk\": " + u64s(st.index_topk) +
         ", \"index_head_dim\": " + u64s(st.index_head_dim) + ", \"n_index_heads\": " + u64s(st.n_index_heads) +
         ", \"moe_latent\": " + u64s(st.moe_latent) + ", \"moe_groups\": " + u64s(st.moe_groups) +
         ", \"moe_group_topk\": " + u64s(st.moe_group_topk) + ", \"hc_streams\": " + u64s(st.hc_streams) +
         ", \"hc_iters\": " + u64s(st.hc_iters) + ", \"multimax_parts\": " + u64s(st.multimax_parts) +
         ", \"layers\": [";
    for (size_t i = 0; i < st.layers.size(); ++i) {
        const auto& L = st.layers[i];
        o += i ? ", " : "";
        o += "[" + u64s(L.mixer) + ", " + u64s(L.hc) + ", " + u64s(L.kv_lora) + ", " + u64s(L.compress) +
             ", " + u64s(L.ffn) + "]";
    }
    o += "]";
    if (st.sharing_recorded) {
        auto append_sources = [&](const char* key, const std::vector<int32_t>& sources) {
            o += ", " + json::quote(key) + ": [";
            for (size_t i = 0; i < sources.size(); ++i)
                o += (i ? ", " : "") + std::to_string(sources[i]);
            o += "]";
        };
        append_sources("kv_source", st.kv_source);
        append_sources("index_source", st.index_source);
    }
    o += "},\n";
    o += "  \"formats\": [";
    for (size_t i = 0; i < formats.size(); ++i) {
        const auto& f = formats[i];
        o += i ? ",\n    " : "\n    ";
        o += "{\"format\": " + json::quote(f.format) + ", \"group\": " + u64s(f.group) +
             ", \"tensors\": " + u64s(f.tensors) + ", \"bytes\": " + u64s(f.bytes) + "}";
    }
    o += formats.empty() ? "],\n" : "\n  ],\n";
    o += "  \"patterns\": [";
    for (size_t i = 0; i < patterns.size(); ++i) {
        const auto& p = patterns[i];
        o += i ? ",\n    " : "\n    ";
        o += "{\"pattern\": " + json::quote(p.pattern) + ", \"role\": " + json::quote(p.role) +
             ", \"src_dtype\": " + json::quote(p.src_dtype) + ", \"format\": " + json::quote(p.format) +
             ", \"group\": " + u64s(p.group) + ", \"rows\": " + u64s(p.rows) + ", \"cols\": " + u64s(p.cols) +
             ", \"count\": " + u64s(p.count) + ", \"bytes_each\": " + u64s(p.bytes_each) +
             ", \"drafter\": " + (p.drafter ? "true" : "false") +
             ", \"rotated\": " + (p.rotated ? "true" : "false") + "}";
    }
    o += patterns.empty() ? "]\n}\n" : "\n  ]\n}\n";

    const std::string path = dir + "/pack.json";
    std::FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) {
        if (err) *err = "cannot write " + path;
        return false;
    }
    const bool ok = std::fwrite(o.data(), 1, o.size(), f) == o.size();
    std::fclose(f);
    if (!ok && err) *err = "short write on " + path;
    return ok;
}

bool Manifest::load(const std::string& dir, std::string* err) {
    std::string text;
    if (!read_file(dir + "/pack.json", text)) {
        if (err) *err = "no pack.json in " + dir;
        return false;
    }
    json::Value v;
    if (!json::parse(text, v)) {
        if (err) *err = "malformed pack.json in " + dir;
        return false;
    }
    const json::Value* tag = v.get("format");
    if (!tag || !tag->is_string() || tag->str != kFormatTag) {
        if (err) *err = "pack.json is not a " + std::string(kFormatTag) + " manifest";
        return false;
    }
    arch = str_of(v.get("arch"));
    if (const json::Value* s = v.get("source")) {
        source_dir = str_of(s->get("dir"));
        source_shards = num_of(s->get("shards"));
        source_tensors = num_of(s->get("tensors"));
        source_bytes = num_of(s->get("bytes"));
    }
    if (const auto* ov = v.get("overlay")) {
        overlay_dir = str_of(ov->get("dir"));
        overlay_tensors = num_of(ov->get("tensors"));
        overlay_bytes = num_of(ov->get("bytes"));
        if (const auto* sh = ov->get("shards"); sh && sh->is_array())
            for (const auto& e : sh->arr)
                if (e.is_string()) overlay_shards.push_back(e.str);
        if (overlay_dir.empty() || !overlay_tensors || !overlay_bytes || overlay_shards.empty()) {
            if (err) *err = "invalid overlay in pack.json";
            return false;
        }
    }
    if (const json::Value* b = v.get("block_quant")) read_block_quant(b, block_quant);
    if (const json::Value* b = v.get("expert_quant")) read_block_quant(b, expert_quant);
    if (const json::Value* r = v.get("rotation"); r && r->is_object()) {
        // The scheme name gates the transform: a block size with an unknown scheme is a pack this build cannot
        // reproduce, so it reads as "no rotation" rather than as a silent mismatch.
        const std::string scheme = str_of(r->get("scheme"));
        const uint64_t block = num_of(r->get("block"));
        if (scheme == quant::kBlockRotationScheme && block) {
            rotation.block = static_cast<uint32_t>(block);
            rotation.seed = static_cast<uint32_t>(num_of(r->get("seed")));
        }
    }
    if (const json::Value* p = v.get("prune"); p && p->is_object()) {
        prune.src_experts = num_of(p->get("src_experts"));
        prune.kept_experts = num_of(p->get("kept_experts"));
        if (const json::Value* ls = p->get("layers"); ls && ls->is_array()) {
            for (const auto& e : ls->arr) {
                if (!e.is_array() || e.arr.size() != 2 || !e.arr[1].is_array()) continue;
                LayerKeep k;
                k.layer = static_cast<uint32_t>(num_of(&e.arr[0]));
                for (const auto& id : e.arr[1].arr) k.ids.push_back(static_cast<uint32_t>(num_of(&id)));
                prune.layers.push_back(std::move(k));
            }
        }
    }
    if (const json::Value* ex = v.get("external"); ex && ex->is_array()) {
        for (const auto& e : ex->arr) {
            if (!e.is_object()) continue;
            ExternalTensor t;
            t.name = str_of(e.get("name"));
            t.bytes = num_of(e.get("bytes"));
            t.source_shard = str_of(e.get("shard"));
            t.shard_offset = num_of(e.get("shard_offset"));
            t.mirror_path = str_of(e.get("mirror"));
            if (!t.name.empty()) external.push_back(std::move(t));
        }
    }
    if (const json::Value* m = v.get("model")) {
        n_layer = num_of(m->get("n_layer"));
        n_embd = num_of(m->get("n_embd"));
        n_head = num_of(m->get("n_head"));
        n_head_kv = num_of(m->get("n_head_kv"));
        head_dim = num_of(m->get("head_dim"));
        n_ctx_train = num_of(m->get("n_ctx_train"));
        n_expert = num_of(m->get("n_expert"));
        n_expert_used = num_of(m->get("n_expert_used"));
        kv_elems_per_token = num_of(m->get("kv_elems_per_token"));
        n_kv_layers = num_of(m->get("n_kv_layers"));
        n_compressed_kv_layers = num_of(m->get("n_compressed_kv_layers"));
    }
    if (const json::Value* d = v.get("data")) {
        data_bytes = num_of(d->get("bytes"));
        if (const json::Value* sh = d->get("shards"); sh && sh->is_array())
            for (const auto& e : sh->arr)
                if (e.is_string()) data_shards.push_back(e.str);
    }
    if (const json::Value* s2 = v.get("structure"); s2 && s2->is_object()) {
        auto n32 = [&](const char* k) { return static_cast<uint32_t>(num_of(s2->get(k))); };
        structure.q_lora = n32("q_lora");
        structure.qk_nope = n32("qk_nope");
        structure.qk_rope = n32("qk_rope");
        structure.v_head_dim = n32("v_head_dim");
        structure.o_groups = n32("o_groups");
        structure.index_topk = n32("index_topk");
        structure.index_head_dim = n32("index_head_dim");
        structure.n_index_heads = n32("n_index_heads");
        structure.moe_latent = n32("moe_latent");
        structure.moe_groups = n32("moe_groups");
        structure.moe_group_topk = n32("moe_group_topk");
        structure.hc_streams = n32("hc_streams");
        structure.hc_iters = n32("hc_iters");
        structure.multimax_parts = n32("multimax_parts");
        if (const json::Value* ls = s2->get("layers"); ls && ls->is_array()) {
            for (const auto& e : ls->arr) {
                if (!e.is_array() || e.arr.size() < 4) continue;
                LayerInfo L;
                L.mixer = static_cast<uint8_t>(num_of(&e.arr[0]));
                L.hc = static_cast<uint8_t>(num_of(&e.arr[1]));
                L.kv_lora = static_cast<uint32_t>(num_of(&e.arr[2]));
                L.compress = static_cast<uint32_t>(num_of(&e.arr[3]));
                L.ffn = e.arr.size() > 4 ? static_cast<uint8_t>(num_of(&e.arr[4])) : 1;
                structure.layers.push_back(L);
            }
        }
        const auto* kv_src = s2->get("kv_source");
        const auto* idx_src = s2->get("index_source");
        if (kv_src || idx_src) {
            auto read_sources = [&](const json::Value* value, std::vector<int32_t>& out) {
                if (!value || !value->is_array() || (!value->arr.empty() && value->arr.size() != structure.layers.size())) return false;
                for (const auto& entry : value->arr) {
                    if (!entry.is_number() || !std::isfinite(entry.num) || std::floor(entry.num) != entry.num ||
                        entry.num < -1 || entry.num >= double(structure.layers.size())) return false;
                    out.push_back(static_cast<int32_t>(entry.num));
                }
                return true;
            };
            if (!read_sources(kv_src, structure.kv_source) || !read_sources(idx_src, structure.index_source)) {
                if (err) *err = "invalid cache/index sharing maps in pack.json";
                return false;
            }
            structure.sharing_recorded = true;
        }
    }
    if (const json::Value* fs = v.get("formats"); fs && fs->is_array()) {
        for (const auto& e : fs->arr) {
            FormatTotal t;
            t.format = str_of(e.get("format"));
            t.group = static_cast<uint32_t>(num_of(e.get("group")));
            t.tensors = num_of(e.get("tensors"));
            t.bytes = num_of(e.get("bytes"));
            formats.push_back(std::move(t));
        }
    }
    if (const json::Value* ps = v.get("patterns"); ps && ps->is_array()) {
        for (const auto& e : ps->arr) {
            Pattern p;
            p.pattern = str_of(e.get("pattern"));
            p.role = str_of(e.get("role"));
            p.src_dtype = str_of(e.get("src_dtype"));
            p.format = str_of(e.get("format"));
            p.group = static_cast<uint32_t>(num_of(e.get("group")));
            p.rows = num_of(e.get("rows"));
            p.cols = num_of(e.get("cols"));
            p.count = num_of(e.get("count"));
            p.bytes_each = num_of(e.get("bytes_each"));
            p.drafter = e.get("drafter") && e.get("drafter")->is_bool() && e.get("drafter")->b;
            p.rotated = e.get("rotated") && e.get("rotated")->is_bool() && e.get("rotated")->b;
            patterns.push_back(std::move(p));
        }
    }
    if (patterns.empty()) {
        if (err) *err = "pack.json lists no patterns";
        return false;
    }
    return true;
}


// ---- per-tensor payload index -----------------------------------------------------------------------------
namespace {

constexpr char kIndexMagic[8] = {'V', 'J', 'I', 'D', 'X', '0', '0', '1'};
constexpr uint32_t kIndexVersion = 1;

void put_u32(std::vector<uint8_t>& b, uint32_t v) {
    for (int i = 0; i < 4; ++i) b.push_back(static_cast<uint8_t>(v >> (8 * i)));
}
void put_u64(std::vector<uint8_t>& b, uint64_t v) {
    for (int i = 0; i < 8; ++i) b.push_back(static_cast<uint8_t>(v >> (8 * i)));
}
bool take_u32(const std::vector<uint8_t>& b, size_t* at, uint32_t* out) {
    if (*at + 4 > b.size()) return false;
    uint32_t v = 0;
    for (int i = 0; i < 4; ++i) v |= static_cast<uint32_t>(b[*at + size_t(i)]) << (8 * i);
    *at += 4;
    *out = v;
    return true;
}
bool take_u64(const std::vector<uint8_t>& b, size_t* at, uint64_t* out) {
    if (*at + 8 > b.size()) return false;
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) v |= static_cast<uint64_t>(b[*at + size_t(i)]) << (8 * i);
    *at += 8;
    *out = v;
    return true;
}

std::string index_path(const std::string& dir) {
    if (dir.empty()) return std::string(kIndexFile);
    return dir.back() == '/' ? dir + kIndexFile : dir + "/" + kIndexFile;
}

}  // namespace

size_t Index::index_of(const std::string& name) const {
    const auto it = by_name_.find(name);
    return it == by_name_.end() ? std::string::npos : it->second;
}

const IndexEntry* Index::find(const std::string& name) const {
    const size_t i = index_of(name);
    return i == std::string::npos ? nullptr : &entries[i];
}

bool Index::save(const std::string& dir, std::string* err) const {
    std::vector<uint8_t> b;
    b.reserve(64 + entries.size() * 96);
    b.insert(b.end(), kIndexMagic, kIndexMagic + 8);
    put_u32(b, kIndexVersion);
    put_u64(b, static_cast<uint64_t>(entries.size()));
    put_u64(b, data_bytes);
    for (const IndexEntry& e : entries) {
        if (e.name.size() > 0x7fffffffu) {
            if (err) *err = "tensor name too long for the index";
            return false;
        }
        put_u32(b, static_cast<uint32_t>(e.name.size()));
        b.insert(b.end(), e.name.begin(), e.name.end());
        put_u64(b, e.offset);
        put_u64(b, e.bytes);
        put_u64(b, e.rows);
        put_u64(b, e.cols);
        put_u32(b, e.group);
        put_u32(b, e.format);
        put_u32(b, e.disk_type);
        put_u32(b, (e.drafter ? 1u : 0u) | (e.converted ? 2u : 0u));
    }
    const std::string path = index_path(dir);
    const int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) {
        if (err) *err = "cannot create " + path + ": " + std::strerror(errno);
        return false;
    }
    size_t left = b.size();
    const uint8_t* p = b.data();
    while (left) {
        const ssize_t w = ::write(fd, p, left);
        if (w <= 0) {
            ::close(fd);
            if (err) *err = "short write on " + path;
            return false;
        }
        p += w;
        left -= size_t(w);
    }
    if (::fsync(fd) != 0) {
        ::close(fd);
        if (err) *err = "fsync failed on " + path;
        return false;
    }
    ::close(fd);
    return true;
}

bool Index::load(const std::string& dir, std::string* err) {
    entries.clear();
    by_name_.clear();
    data_bytes = 0;
    const std::string path = index_path(dir);
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        if (err) *err = "cannot open " + path + ": " + std::strerror(errno);
        return false;
    }
    struct stat st {};
    if (::fstat(fd, &st) != 0 || st.st_size <= 0) {
        ::close(fd);
        if (err) *err = path + " is empty";
        return false;
    }
    std::vector<uint8_t> b(static_cast<size_t>(st.st_size));
    size_t got = 0;
    while (got < b.size()) {
        const ssize_t r = ::pread(fd, b.data() + got, b.size() - got, off_t(got));
        if (r <= 0) {
            ::close(fd);
            if (err) *err = "short read on " + path;
            return false;
        }
        got += size_t(r);
    }
    ::close(fd);
    if (b.size() < 8 || std::memcmp(b.data(), kIndexMagic, 8) != 0) {
        if (err) *err = path + " is not a payload index";
        return false;
    }
    size_t at = 8;
    uint32_t version = 0, n_entries = 0;
    uint64_t total = 0, n_entries64 = 0;
    if (!take_u32(b, &at, &version) || !take_u64(b, &at, &n_entries64) || !take_u64(b, &at, &total)) {
        if (err) *err = path + " has a truncated header";
        return false;
    }
    if (version != kIndexVersion) {
        if (err) *err = path + " has version " + std::to_string(version);
        return false;
    }
    n_entries = static_cast<uint32_t>(n_entries64);
    entries.reserve(n_entries);
    for (uint32_t i = 0; i < n_entries; ++i) {
        IndexEntry e;
        uint32_t len = 0, flags = 0;
        if (!take_u32(b, &at, &len) || at + len > b.size()) {
            if (err) *err = path + " has a truncated tensor name";
            return false;
        }
        e.name.assign(reinterpret_cast<const char*>(b.data() + at), len);
        at += len;
        if (!take_u64(b, &at, &e.offset) || !take_u64(b, &at, &e.bytes) || !take_u64(b, &at, &e.rows) ||
            !take_u64(b, &at, &e.cols) || !take_u32(b, &at, &e.group) || !take_u32(b, &at, &e.format) ||
            !take_u32(b, &at, &e.disk_type) || !take_u32(b, &at, &flags)) {
            if (err) *err = path + " has a truncated entry for " + e.name;
            return false;
        }
        e.drafter = (flags & 1u) != 0u;
        e.converted = (flags & 2u) != 0u;
        if (e.bytes == 0 || e.offset > total || e.bytes > total - e.offset) {
            if (err) *err = path + ": " + e.name + " lies outside the payload";
            return false;
        }
        by_name_[e.name] = static_cast<uint32_t>(entries.size());
        entries.push_back(std::move(e));
    }
    if (at != b.size()) {
        if (err) *err = path + " has " + std::to_string(b.size() - at) + " trailing byte(s)";
        return false;
    }
    data_bytes = total;
    return true;
}

}  // namespace vegajet::vjpack::manifest

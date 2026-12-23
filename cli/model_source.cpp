// SPDX-License-Identifier: AGPL-3.0-only
#include "cli/model_source.hpp"

#include "core/gguf_reader.hpp"

#include <cstring>

#include <dirent.h>
#include <sys/stat.h>

namespace vegajet::cli {

namespace {

bool ends_with(const std::string& s, const char* suffix) {
    const size_t n = std::strlen(suffix);
    return s.size() >= n && s.compare(s.size() - n, n, suffix) == 0;
}

bool exists(const std::string& path) {
    struct stat st {};
    return ::stat(path.c_str(), &st) == 0;
}

bool is_dir(const std::string& path) {
    struct stat st {};
    return ::stat(path.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
}

bool has_shard(const std::string& dir) {
    DIR* d = ::opendir(dir.c_str());
    if (!d) return false;
    bool found = false;
    while (const dirent* e = ::readdir(d)) {
        if (ends_with(e->d_name, ".safetensors")) {
            found = true;
            break;
        }
    }
    ::closedir(d);
    return found;
}

}  // namespace

const char* model_kind_name(ModelKind k) {
    switch (k) {
        case ModelKind::Gguf: return "single-file container";
        case ModelKind::Safetensors: return "safetensors";
        case ModelKind::Pack: return "converted pack";
    }
    return "?";
}

ModelKind sniff_model(const std::string& path) {
    if (is_dir(path)) {
        if (exists(path + "/pack.json")) return ModelKind::Pack;
        if (has_shard(path)) return ModelKind::Safetensors;
        return ModelKind::Gguf;
    }
    if (ends_with(path, ".safetensors") || ends_with(path, ".index.json")) return ModelKind::Safetensors;
    return ModelKind::Gguf;
}

bool summarize_pack(const vjpack::manifest::Manifest& m, rig::ModelSummary& out, std::string* err) {
    out = rig::ModelSummary{};
    out.arch = m.arch;
    out.n_layer = m.n_layer;
    out.n_embd = m.n_embd;
    out.n_head = m.n_head;
    out.n_head_kv = m.n_head_kv;
    out.head_dim = m.head_dim;
    out.n_ctx_train = m.n_ctx_train;
    out.n_expert = m.n_expert;
    out.n_expert_used = m.n_expert_used;
    out.kv_elems_per_token = m.kv_elems_per_token;
    out.n_kv_layers = m.n_kv_layers;
    out.n_compressed_kv_layers = m.n_compressed_kv_layers;
    out.prequantized = true;
    // One entry per pattern, already aggregated over its `count`: the totals the planner needs are exact and
    // the summary stays the size of the pattern table, not of the tensor table.
    for (const auto& p : m.patterns) {
        rig::TensorEntry e;
        e.name = p.pattern;
        e.n_dims = 2;
        e.elems = p.rows * p.cols * p.count;
        e.bytes = p.bytes_each * p.count;
        out.tensors.push_back(std::move(e));
    }
    if (out.tensors.empty()) {
        if (err) *err = "pack manifest has no patterns";
        return false;
    }
    return true;
}

bool summarize_model(const std::string& path, rig::ModelSummary& out, std::string* err) {
    switch (sniff_model(path)) {
        case ModelKind::Pack: {
            vjpack::manifest::Manifest m;
            if (!m.load(path, err)) return false;
            return summarize_pack(m, out, err);
        }
        case ModelKind::Safetensors: {
            SafetensorsSet s;
            if (!s.open(path)) {
                if (err) *err = s.error();
                return false;
            }
            return rig::summarize_safetensors(s, out, err);
        }
        case ModelKind::Gguf: {
            GgufFile f;
            if (!f.open(path)) {
                if (err) *err = f.error();
                return false;
            }
            return rig::summarize_gguf(f, out, err);
        }
    }
    return false;
}

}  // namespace vegajet::cli

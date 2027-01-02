// SPDX-License-Identifier: AGPL-3.0-only
#include "core/safetensors_reader.hpp"

#include "core/ggml_types.hpp"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstring>

#include <dirent.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

namespace vegajet {

namespace {

// Storage dtypes this build models: the id is used for bit-per-weight accounting. Anything else keeps its
// declared byte count, which is what a planner actually needs.
uint32_t disk_type_of(const std::string& dtype) {
    if (dtype == "F32") return static_cast<uint32_t>(GgmlType::F32);
    if (dtype == "F16") return static_cast<uint32_t>(GgmlType::F16);
    if (dtype == "BF16") return static_cast<uint32_t>(GgmlType::BF16);
    if (dtype == "F8_E4M3") return static_cast<uint32_t>(GgmlType::F8_E4M3);
    if (dtype == "I8") return static_cast<uint32_t>(GgmlType::I8);
    if (dtype == "I16") return static_cast<uint32_t>(GgmlType::I16);
    if (dtype == "I32") return static_cast<uint32_t>(GgmlType::I32);
    if (dtype == "I64") return static_cast<uint32_t>(GgmlType::I64);
    if (dtype == "F64") return static_cast<uint32_t>(GgmlType::F64);
    return kUnknownDiskType;
}

bool ends_with(const std::string& s, const char* suffix) {
    const size_t n = std::strlen(suffix);
    return s.size() >= n && s.compare(s.size() - n, n, suffix) == 0;
}

std::string dirname_of(const std::string& path) {
    const size_t slash = path.find_last_of('/');
    if (slash == std::string::npos) return ".";
    if (slash == 0) return "/";
    return path.substr(0, slash);
}

std::string basename_of(const std::string& path) {
    const size_t slash = path.find_last_of('/');
    return slash == std::string::npos ? path : path.substr(slash + 1);
}

bool file_exists(const std::string& path) {
    struct stat st {};
    return ::stat(path.c_str(), &st) == 0 && S_ISREG(st.st_mode);
}

bool is_dir(const std::string& path) {
    struct stat st {};
    return ::stat(path.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
}

bool read_whole_file(const std::string& path, std::string& out, std::string& err) {
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        err = "cannot open " + path;
        return false;
    }
    struct stat st {};
    if (::fstat(fd, &st) != 0 || st.st_size <= 0) {
        ::close(fd);
        err = "empty or unreadable " + path;
        return false;
    }
    out.assign(static_cast<size_t>(st.st_size), '\0');
    size_t got = 0;
    while (got < out.size()) {
        const ssize_t n = ::read(fd, out.data() + got, out.size() - got);
        if (n <= 0) {
            ::close(fd);
            err = "short read on " + path;
            return false;
        }
        got += static_cast<size_t>(n);
    }
    ::close(fd);
    return true;
}

}  // namespace

uint64_t StTensor::n_elems() const {
    uint64_t n = 1;
    for (uint32_t i = 0; i < n_dims; ++i) {
        if (ne[i] == 0) return 0;
        if (n > UINT64_MAX / ne[i]) return 0;
        n *= ne[i];
    }
    return n_dims ? n : 0;
}

uint32_t StTensor::elem_bytes() const {
    if (disk_type == kUnknownDiskType) return 0;
    const GgmlTypeTraits t = ggml_type_traits(disk_type);
    return t.block_elems ? t.block_bytes / t.block_elems : 0;
}

SafetensorsSet::~SafetensorsSet() {
    for (int fd : fds_)
        if (fd >= 0) ::close(fd);
}

bool SafetensorsSet::open(const std::string& path) {
    err_.clear();
    if (!discover_shards(path)) return false;
    for (uint32_t i = 0; i < shard_paths_.size(); ++i)
        if (!load_shard(i)) return false;
    if (tensors_.empty()) {
        err_ = "no tensors declared by any shard";
        return false;
    }
    // A config sidecar is optional, but when it declares block geometry that declaration wins over any
    // per-tensor inference.
    read_config();
    if (bq_.block[0] && bq_.block[1]) bq_.present = true;
    if (!bq_.present) {
        for (const auto& t : tensors_) {
            const StTensor* s = scale_of(t.name);
            if (!s) continue;
            uint64_t block[2] = {0, 0};
            if (infer_block(t, *s, block)) {
                bq_.present = true;
                bq_.block[0] = block[0];
                bq_.block[1] = block[1];
                break;
            }
        }
    }
    return true;
}

bool SafetensorsSet::open_overlay_dir(const std::string& path) {
    if (!discover_shards(path, true)) return false;
    for (uint32_t i = 0; i < shard_paths_.size(); ++i)
        if (!load_shard(i, true)) return false;
    return true;
}

bool SafetensorsSet::discover_shards(const std::string& path, bool overlay) {
    if (overlay || is_dir(path)) {
        root_ = path;
    } else if (ends_with(path, ".index.json")) {
        root_ = dirname_of(path);
    } else if (ends_with(path, ".safetensors")) {
        // A single shard set: the directory is still the config root, but only this file is read.
        root_ = dirname_of(path);
        shard_paths_.push_back(basename_of(path));
        return true;
    } else {
        err_ = path + " is neither a safetensors shard, an index nor a directory";
        return false;
    }

    const std::string index = root_ + "/model.safetensors.index.json";
    if (!overlay && file_exists(index)) {
        std::string text, err;
        if (!read_whole_file(index, text, err)) {
            err_ = err;
            return false;
        }
        json::Value v;
        if (!json::parse(text, v)) {
            err_ = "malformed index " + index;
            return false;
        }
        const json::Value* wm = v.get("weight_map");
        if (!wm || !wm->is_object()) {
            err_ = "index has no weight_map";
            return false;
        }
        std::vector<std::string> names;
        for (const auto& kv : wm->obj) {
            if (!kv.second.is_string()) continue;
            const std::string& shard = kv.second.str;
            if (std::find(names.begin(), names.end(), shard) == names.end()) names.push_back(shard);
        }
        std::sort(names.begin(), names.end());
        for (const auto& n : names) {
            if (!file_exists(root_ + "/" + n)) {
                err_ = "index names a missing shard: " + n;
                return false;
            }
            shard_paths_.push_back(n);
        }
        if (shard_paths_.empty()) {
            err_ = "index weight_map is empty";
            return false;
        }
        return true;
    }

    // No index: take every shard in the directory. Kinds are checked below by the header probe.
    DIR* d = ::opendir(root_.c_str());
    if (!d) {
        err_ = "cannot list " + root_;
        return false;
    }
    std::vector<std::string> names;
    errno = 0;
    while (const dirent* e = ::readdir(d)) {
        const std::string n = e->d_name;
        if (ends_with(n, ".safetensors") && !ends_with(n, ".index.json")) names.push_back(n);
    }
    const int list_error = errno;
    ::closedir(d);
    if (list_error) {
        err_ = "cannot finish listing " + root_;
        return false;
    }
    std::sort(names.begin(), names.end());
    if (names.empty()) {
        err_ = "no safetensors shard in " + root_;
        return false;
    }
    shard_paths_ = std::move(names);
    return true;
}

bool SafetensorsSet::open_overlay_file(const std::string& path, uint64_t& file_size) {
    root_ = dirname_of(path);
    shard_paths_.push_back(basename_of(path));
    return load_shard(0, true, &file_size);
}

bool SafetensorsSet::load_shard(uint32_t shard, bool strict, uint64_t* overlay_size) {
    const std::string path = root_ + "/" + shard_paths_[shard];
    if (strict && !file_exists(path)) {
        err_ = "not a regular shard: " + path;
        return false;
    }
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        err_ = "cannot open " + path;
        return false;
    }
    fds_.push_back(fd);

    struct stat st {};
    if (::fstat(fd, &st) != 0 || st.st_size < 8) {
        err_ = "shard too small: " + shard_paths_[shard];
        return false;
    }
    const uint64_t size = static_cast<uint64_t>(st.st_size);
    uint8_t len_le[8];
    if (::pread(fd, len_le, 8, 0) != 8) {
        err_ = "cannot read header length of " + shard_paths_[shard];
        return false;
    }
    uint64_t hlen = 0;
    for (int i = 7; i >= 0; --i) hlen = (hlen << 8) | len_le[i];
    if (hlen == 0 || hlen > size - 8 || (overlay_size && hlen > (1u << 20))) {
        err_ = "implausible header length in " + shard_paths_[shard];
        return false;
    }
    std::string header(static_cast<size_t>(hlen), '\0');
    size_t got = 0;
    while (got < header.size()) {
        const ssize_t n = ::pread(fd, header.data() + got, header.size() - got,
                                  static_cast<off_t>(8 + got));
        if (n <= 0) {
            err_ = "short header read on " + shard_paths_[shard];
            return false;
        }
        got += static_cast<size_t>(n);
    }
    json::Value root;
    if ((overlay_size && header.front() != '{') || !json::parse(header, root) || !root.is_object()) {
        err_ = "malformed tensor header in " + shard_paths_[shard];
        return false;
    }
    const uint64_t base = 8 + hlen;
    const size_t first = tensors_.size();
    size_t entries = 0;
    for (const auto& kv : root.obj) {
        if (kv.first == "__metadata__") continue;
        ++entries;
        if (strict && tensor(kv.first)) {
            err_ = "duplicate tensor " + kv.first + " in " + path;
            return false;
        }
        const json::Value& e = kv.second;
        if (!e.is_object() || (overlay_size && e.obj.size() != 3)) continue;
        const json::Value* dt = e.get("dtype");
        const json::Value* sh = e.get("shape");
        const json::Value* off = e.get("data_offsets");
        if (!dt || !dt->is_string() || !sh || !sh->is_array() || !off || !off->is_array()) continue;
        if (off->arr.size() != 2 || sh->arr.size() == 0 || sh->arr.size() > 4) continue;
        StTensor t;
        t.name = kv.first;
        t.dtype = dt->str;
        t.n_dims = static_cast<uint32_t>(sh->arr.size());
        bool shape_ok = true;
        for (size_t i = 0; i < sh->arr.size(); ++i) {
            if (!sh->arr[i].is_number() || sh->arr[i].num < 0) { shape_ok = false; break; }
            const double n = sh->arr[i].num;
            if (!(n < 0x1p64) || std::floor(n) != n) { shape_ok = false; break; }
            t.ne[i] = static_cast<uint64_t>(n);
        }
        if (!shape_ok) continue;
        if (!off->arr[0].is_number() || !off->arr[1].is_number()) continue;
        const double b = off->arr[0].num, en = off->arr[1].num;
        if (b < 0 || en < b || !(en < 0x1p63) || std::floor(b) != b || std::floor(en) != en) continue;
        t.offset = base + static_cast<uint64_t>(b);
        t.n_bytes = static_cast<uint64_t>(en - b);
        if (t.offset > size || t.n_bytes > size - t.offset) {
            err_ = "declared payload of " + t.name + " runs past the end of " + shard_paths_[shard];
            return false;
        }
        t.shard = shard;
        t.disk_type = disk_type_of(t.dtype);
        if (overlay_size) {
            // E8M0 scale bytes have no ggml disk type. Keep ordinary planner reads permissive.
            const uint32_t width = t.dtype == "F8_E8M0" ? 1 : t.elem_bytes();
            const uint64_t count = t.n_elems();
            if (!width || !count || count > UINT64_MAX / width || count * width != t.n_bytes) {
                err_ = "unsupported dtype or inconsistent shape/bytes for " + t.name + " in " + path;
                return false;
            }
        }
        by_name_[t.name] = tensors_.size();
        tensors_.push_back(std::move(t));
    }
    if (strict && (!entries || tensors_.size() - first != entries)) {
        err_ = "empty or malformed tensor header in " + path;
        return false;
    }
    if (overlay_size) {
        std::vector<const StTensor*> order;
        for (const auto& t : tensors_) order.push_back(&t);
        std::sort(order.begin(), order.end(), [](auto a, auto b) { return a->offset < b->offset; });
        uint64_t cursor = base;
        for (const auto* t : order) {
            if (t->offset != cursor) {
                err_ = "gap or overlap at " + t->name;
                return false;
            }
            cursor += t->n_bytes;
        }
        if (cursor != size) {
            err_ = "trailing overlay data";
            return false;
        }
        *overlay_size = size;
    }
    return true;
}

bool SafetensorsSet::read_config() {
    std::string text, err;
    if (!read_whole_file(root_ + "/config.json", text, err)) return false;
    if (!json::parse(text, cfg_)) return false;
    has_config_ = true;

    const json::Value* q = cfg_.get("quantization_config");
    if (!q || !q->is_object()) return true;
    if (const json::Value* f = q->get("fmt"); f && f->is_string()) bq_.fmt = f->str;
    if (const json::Value* s = q->get("scale_fmt"); s && s->is_string()) bq_.scale_fmt = s->str;
    if (const json::Value* w = q->get("weight_block_size"); w && w->is_array() && w->arr.size() == 2 &&
                                                          w->arr[0].is_number() && w->arr[1].is_number()) {
        bq_.block[0] = static_cast<uint64_t>(w->arr[0].num);
        bq_.block[1] = static_cast<uint64_t>(w->arr[1].num);
        if (bq_.block[0] && bq_.block[1]) {
            bq_.present = true;
            bq_.declared = true;
        }
    }
    return true;
}

const StTensor* SafetensorsSet::tensor(const std::string& name) const {
    const auto it = by_name_.find(name);
    return it == by_name_.end() ? nullptr : &tensors_[it->second];
}

const StTensor* SafetensorsSet::scale_of(const std::string& weight, bool* ambiguous) const {
    const StTensor* found = nullptr;
    if (ambiguous) *ambiguous = false;
    const auto probe = [&](const std::string& name) {
        if (const auto* t = tensor(name)) {
            if (ambiguous && found && found != t) *ambiguous = true;
            if (!found) found = t;
        }
        return found && !ambiguous;
    };
    // Probed in this order so a checkpoint that ships several aliases always resolves the same one.
    static const char* const kSuffixes[] = {"_scale_inv", ".scale_inv", ".weight_scale", ".scale", "_scale",
                                            nullptr};
    for (const char* const* s = kSuffixes; *s; ++s)
        if (probe(weight + *s)) return found;
    // Checkpoints that name the pair "<stem>.weight" / "<stem>.scale" (real DeepSeek-V4.1-1214): strip the
    // ".weight" suffix and probe the scale aliases on the stem. Same fixed order, probed after the legacy forms.
    static const char kWeightSfx[] = ".weight";
    constexpr size_t kWeightSfxLen = sizeof(kWeightSfx) - 1;
    if (weight.size() > kWeightSfxLen && weight.compare(weight.size() - kWeightSfxLen, kWeightSfxLen, kWeightSfx) == 0) {
        const std::string stem = weight.substr(0, weight.size() - kWeightSfxLen);
        static const char* const kStemSuffixes[] = {".scale", ".scale_inv", "_scale", "_scale_inv", nullptr};
        for (const char* const* s = kStemSuffixes; *s; ++s)
            if (probe(stem + *s)) return found;
    }
    return found;
}

bool SafetensorsSet::infer_block(const StTensor& weight, const StTensor& scale, uint64_t block[2]) {
    if (weight.n_dims < 2 || scale.n_dims < 2) return false;
    if (scale.ne[0] == 0 || scale.ne[1] == 0) return false;
    if (weight.ne[0] % scale.ne[0] || weight.ne[1] % scale.ne[1]) return false;
    block[0] = weight.ne[0] / scale.ne[0];
    block[1] = weight.ne[1] / scale.ne[1];
    return block[0] > 0 && block[1] > 0;
}

// A multimodal checkpoint nests the language model's hyper-parameters under "text_config" (1214 does); a key the top
// level does not carry is therefore looked up there. The top level always wins, so flat configs are unaffected.
static const json::Value* cfg_lookup(const json::Value& cfg, const std::string& key) {
    if (const json::Value* v = cfg.get(key)) return v;
    const json::Value* t = cfg.get("text_config");
    return t && t->is_object() ? t->get(key) : nullptr;
}

const json::Value* SafetensorsSet::config_value(const std::string& key) const {
    return has_config_ ? cfg_lookup(cfg_, key) : nullptr;
}

bool SafetensorsSet::config_num(const std::string& key, double& out) const {
    const json::Value* v = config_value(key);
    if (!v || !v->is_number()) return false;
    out = v->num;
    return true;
}

bool SafetensorsSet::config_int_array(const std::string& key, std::vector<int64_t>& out) const {
    const json::Value* v = config_value(key);
    if (!v || !v->is_array()) return false;
    std::vector<int64_t> parsed;
    parsed.reserve(v->arr.size());
    for (const auto& e : v->arr) {
        // The JSON reader stores numbers as doubles. Never truncate a fractional layer ID or
        // cast an out-of-range value; rejecting a bad late entry must not expose a partial map.
        if (!e.is_number() || !std::isfinite(e.num) || std::trunc(e.num) != e.num ||
            e.num < -0x1p63 || e.num >= 0x1p63) return false;
        parsed.push_back(static_cast<int64_t>(e.num));
    }
    out.swap(parsed);
    return true;
}

bool SafetensorsSet::read(const StTensor& t, void* dst) const {
    return read_range(t, 0, dst, t.n_bytes);
}

bool SafetensorsSet::read_range(const StTensor& t, uint64_t byte_offset, void* dst, uint64_t n) const {
    if (t.shard >= fds_.size() || fds_[t.shard] < 0) return false;
    if (byte_offset > t.n_bytes || n > t.n_bytes - byte_offset) return false;
    auto* p = static_cast<uint8_t*>(dst);
    uint64_t off = t.offset + byte_offset;
    while (n > 0) {
        const ssize_t got = ::pread(fds_[t.shard], p, n, static_cast<off_t>(off));
        if (got <= 0) return false;
        p += got;
        off += static_cast<uint64_t>(got);
        n -= static_cast<uint64_t>(got);
    }
    return true;
}

const std::string& SafetensorsSet::shard_name(uint32_t i) const {
    static const std::string kEmpty;
    return i < shard_paths_.size() ? shard_paths_[i] : kEmpty;
}

}  // namespace vegajet

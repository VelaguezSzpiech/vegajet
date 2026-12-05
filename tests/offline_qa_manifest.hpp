// SPDX-License-Identifier: AGPL-3.0-only
// Shared plumbing for the offline QA oracles (test_offline_ref_qwen4_tp3, test_offline_ref_hy4_tp3).
//
// tests/fixtures/gguf_headers/<name>.manifest is written by tools/gguf_manifest.py: one line per metadata key
// (`K\t<split>\t<key>\t<type>\t<value>`), per array (`A\t<split>\t<key>\t<elem>\t<count>\t<values...>`) and per tensor
// (`T\t<split>\t<name>\t<type>\t<ne0>\t<ne1>...`), with no payload. This header turns one such manifest back into a
// SPARSE GGUF of the real logical size (header bytes, then a hole of the real tensor bytes via ftruncate), so a
// 4-shard / 1224-tensor qwen4exp header and a 2-shard / 1380-tensor hy_v4_flash header can be described and split
// at real scale without the multi-GB files, without a device node and without any network access.
//
// The Hamilton (largest-remainder) apportionment below is deliberately a second, independent implementation of the
// rule core/sharder.cpp states ("Largest-remainder apportionment of `units` across weights (ties -> lower rank)"):
// the oracles compare the engine's own split against it, so a change in either one shows up as a diff.
#pragma once

#include "core/ggml_types.hpp"
#include "core/gguf_reader.hpp"
#include "core/quant_repacker.hpp"
#include "core/sharder.hpp"
#include "core/vm_split_policy.hpp"

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#ifndef VEGAJET_SOURCE_DIR
#define VEGAJET_SOURCE_DIR "."
#endif

namespace vjqa {

struct Kv {
    std::string key;
    uint32_t type = 0;
    bool array = false;
    uint32_t elem = 0;
    std::vector<std::string> v;
};

struct TensorInfo {
    std::string name;
    uint32_t type = 0;
    std::vector<uint64_t> ne;
};

struct ManifestShard {
    std::vector<std::pair<std::string, Kv>> kv;
    std::vector<TensorInfo> tensors;
};

inline std::string unescape(const std::string& s) {
    std::string o;
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] == '\\' && i + 1 < s.size()) {
            const char c = s[++i];
            o += c == 't' ? '\t' : c == 'n' ? '\n' : c;
        } else {
            o += s[i];
        }
    }
    return o;
}

// One manifest -> its shards, in split order. A malformed line is skipped rather than guessed at; the caller
// checks the shard and tensor counts it expects, so a truncated fixture fails a named check instead of a size.
inline std::vector<ManifestShard> load_manifest(const std::string& name) {
    std::ifstream in(std::string(VEGAJET_SOURCE_DIR) + "/tests/fixtures/gguf_headers/" + name + ".manifest");
    std::vector<ManifestShard> shards(1);
    std::string line;
    while (std::getline(in, line)) {
        std::vector<std::string> f;
        std::stringstream ss(line);
        std::string x;
        while (std::getline(ss, x, '\t')) f.push_back(x);
        if (f.size() < 4 || (f[0] != "K" && f[0] != "A" && f[0] != "T")) continue;
        const size_t s = static_cast<size_t>(std::stoul(f[1]));
        if (shards.size() <= s) shards.resize(s + 1);
        if (f[0] == "K") {
            Kv v;
            v.type = static_cast<uint32_t>(std::stoul(f[3]));
            v.v.push_back(unescape(f.size() > 4 ? f[4] : std::string()));
            shards[s].kv.emplace_back(f[2], v);
        } else if (f[0] == "A") {
            Kv v;
            v.array = true;
            v.type = 9;  // GGUF array
            v.elem = static_cast<uint32_t>(std::stoul(f[3]));
            const size_t n = static_cast<size_t>(std::stoul(f[4]));
            for (size_t i = 0; i < n; ++i) v.v.push_back(unescape(5 + i < f.size() ? f[5 + i] : std::string()));
            shards[s].kv.emplace_back(f[2], v);
        } else {
            TensorInfo t;
            t.name = f[2];
            t.type = static_cast<uint32_t>(std::stoul(f[3]));
            for (size_t i = 4; i < f.size(); ++i) t.ne.push_back(std::stoull(f[i]));
            shards[s].tensors.push_back(t);
        }
    }
    return shards;
}

// tools/gguf_manifest.py elides very long integer arrays, so HY4's 120832-entry engram.token_map is absent from the
// fixture and describe() refuses a table that carries engram.pad_token_id but no token map. Rebuild a deterministic
// one of the real length -- the same values tests/test_universal_e2e.cpp synthesizes, so both paths agree:
//   token_map[t] = (t * 7919) % 120000   (every entry live; no token is "dead")
// Returns false when the key is already present (nothing is overwritten).
inline bool synthesize_token_map(std::vector<ManifestShard>* shards, const std::string& arch, uint32_t vocab,
                                 uint32_t modulus = 120000u) {
    if (!shards || shards->empty()) return false;
    const std::string key = arch + ".engram.token_map";
    for (const auto& kv : (*shards)[0].kv)
        if (kv.first == key) return false;
    Kv tm;
    tm.key = key;
    tm.array = true;
    tm.type = 9;  // a GGUF array
    tm.elem = 5;  // INT32
    tm.v.reserve(vocab);
    for (uint32_t t = 0; t < vocab; ++t)
        tm.v.push_back(std::to_string((static_cast<uint64_t>(t) * 7919ull) % modulus));
    (*shards)[0].kv.emplace_back(key, tm);
    return true;
}

// Stored bytes of one tensor, from its own type and shape (a 3-D MoE tensor counts ne1 * ne2 rows).
inline uint64_t stored_bytes(const TensorInfo& t) {
    uint64_t rows = 1;
    for (size_t i = 1; i < t.ne.size(); ++i) rows *= t.ne[i];
    return vegajet::ggml_row_bytes(t.type, t.ne[0]) * rows;
}

class Bytes {
  public:
    template <typename T>
    void pod(T x) {
        b_.insert(b_.end(), reinterpret_cast<const uint8_t*>(&x), reinterpret_cast<const uint8_t*>(&x) + sizeof x);
    }
    void str(const std::string& s) {
        pod<uint64_t>(s.size());
        b_.insert(b_.end(), s.begin(), s.end());
    }
    bool scalar(uint32_t t, const std::string& s) {
        switch (t) {
            case 0: pod<uint8_t>(static_cast<uint8_t>(std::stoul(s))); break;
            case 1: pod<int8_t>(static_cast<int8_t>(std::stol(s))); break;
            case 2: pod<uint16_t>(static_cast<uint16_t>(std::stoul(s))); break;
            case 3: pod<int16_t>(static_cast<int16_t>(std::stol(s))); break;
            case 4: pod<uint32_t>(static_cast<uint32_t>(std::stoul(s))); break;
            case 5: pod<int32_t>(static_cast<int32_t>(std::stol(s))); break;
            case 6: pod<float>(std::stof(s)); break;
            case 7: pod<uint8_t>(s == "1" || s == "True" ? 1 : 0); break;
            case 8: str(s); break;
            case 10: pod<uint64_t>(std::stoull(s)); break;
            case 11: pod<int64_t>(std::stoll(s)); break;
            case 12: pod<double>(std::stod(s)); break;
            default: return false;
        }
        return true;
    }
    std::vector<uint8_t>& raw() { return b_; }

  private:
    std::vector<uint8_t> b_;
};

// Writes one shard: the real header, then a hole of the real payload size. Offsets are 32-byte aligned, which is
// what the reader's alignment checks expect.
inline bool write_sparse(const std::string& path, const ManifestShard& sh, std::string* err) {
    Bytes h;
    h.raw().insert(h.raw().end(), {'G', 'G', 'U', 'F'});
    h.pod<uint32_t>(3);
    h.pod<uint64_t>(sh.tensors.size());
    h.pod<uint64_t>(sh.kv.size());
    for (const auto& [k, v] : sh.kv) {
        h.str(k);
        h.pod<uint32_t>(v.type);
        if (v.array) {
            h.pod<uint32_t>(v.elem);
            h.pod<uint64_t>(v.v.size());
            for (const auto& e : v.v)
                if (!h.scalar(v.elem, e)) {
                    if (err) *err = "array " + k + " has an unsupported element type";
                    return false;
                }
        } else if (!h.scalar(v.type, v.v.front())) {
            if (err) *err = "key " + k + " has an unsupported type " + std::to_string(v.type);
            return false;
        }
    }
    uint64_t off = 0;
    for (const auto& t : sh.tensors) {
        h.str(t.name);
        h.pod<uint32_t>(static_cast<uint32_t>(t.ne.size()));
        for (uint64_t d : t.ne) h.pod<uint64_t>(d);
        h.pod<uint32_t>(t.type);
        h.pod<uint64_t>(off);
        off += (stored_bytes(t) + 31) / 32 * 32;
    }
    while (h.raw().size() % 32) h.raw().push_back(0);
    const int fd = ::open(path.c_str(), O_CREAT | O_EXCL | O_WRONLY | O_CLOEXEC, 0600);
    if (fd < 0) {
        if (err) *err = "cannot create " + path;
        return false;
    }
    const bool wrote = ::write(fd, h.raw().data(), h.raw().size()) == static_cast<ssize_t>(h.raw().size());
    const bool sized = wrote && ::ftruncate(fd, static_cast<off_t>(h.raw().size() + off)) == 0;
    ::close(fd);
    if (!sized) {
        if (err) *err = "cannot size " + path;
        return false;
    }
    return true;
}

// Own all sparse shards, including the partially written shard if materialisation fails. mkdtemp atomically
// creates a private directory; within it, open_split_set joins names with the -NNNNN-of-MMMMM suffix.
class SparseFixture {
  public:
    SparseFixture() = default;
    SparseFixture(const SparseFixture&) = delete;
    SparseFixture& operator=(const SparseFixture&) = delete;
    ~SparseFixture() {
        if (dir_.empty()) return;
        for (const auto& path : paths_) ::unlink(path.c_str());
        ::rmdir(dir_.c_str());
    }

    bool materialise(const std::vector<ManifestShard>& shards, std::string* err) {
        if (!dir_.empty() || shards.empty()) {
            if (err) *err = "fixture already materialised or has no shards";
            return false;
        }
        std::error_code ec;
        const auto root = std::filesystem::temp_directory_path(ec);
        if (ec) {
            if (err) *err = "cannot locate temporary directory: " + ec.message();
            return false;
        }
        auto pattern = (root / "vj_offlineqa_XXXXXX").string();
        if (!::mkdtemp(pattern.data())) {
            const int error = errno;
            if (err) *err = "cannot create private fixture directory: " + std::string(std::strerror(error));
            return false;
        }
        dir_.swap(pattern);
        for (size_t s = 0; s < shards.size(); ++s) {
            char name[64];
            std::snprintf(name, sizeof name, "fixture-%05zu-of-%05zu.bin", s + 1, shards.size());
            paths_.push_back(dir_ + '/' + name);
            if (!write_sparse(paths_.back(), shards[s], err)) return false;
        }
        return true;
    }

    const std::string& first_shard() const { return paths_.front(); }

  private:
    std::string dir_;
    std::vector<std::string> paths_;
};

// Hamilton apportionment of `units` across `w`: floors first, then one unit at a time to the largest remainders,
// ties to the lower rank. Independent of core/sharder.cpp on purpose -- the oracles compare the engine's split
// against it, so a change in either surfaces as a diff rather than as agreement.
//
// Two variants, because the engine has two: core/sharder.cpp::apportion is the plain form (GDN K groups go through
// it), while core/tp_shares.cpp::apportion_min_one hands every rank one unit before apportioning the rest
// (plan_rows and split_heads_weighted -- "no idle rank while there is work to spread").
inline std::vector<uint64_t> apportion_units(uint64_t units, const std::vector<double>& w) {
    std::vector<uint64_t> out(w.size(), 0);
    if (w.empty()) return out;
    double total = 0.0;
    for (double x : w) total += x;
    if (!(total > 0.0)) {
        for (auto& o : out) o = units / w.size();
        for (uint64_t i = 0; i < units % w.size(); ++i) ++out[i];
        return out;
    }
    std::vector<double> rem(w.size(), 0.0);
    uint64_t assigned = 0;
    for (size_t i = 0; i < w.size(); ++i) {
        const double exact = static_cast<double>(units) * (w[i] / total);
        out[i] = static_cast<uint64_t>(std::floor(exact));
        rem[i] = exact - static_cast<double>(out[i]);
        assigned += out[i];
    }
    while (assigned < units) {
        size_t best = 0;
        double bv = -1.0;
        for (size_t i = 0; i < w.size(); ++i)
            if (rem[i] > bv + 1e-12) {
                bv = rem[i];
                best = i;
            }
        ++out[best];
        rem[best] = -1.0;
        ++assigned;
    }
    return out;
}

// ---- how a tensor reaches the split policy ---------------------------------------------------------------------
// core/vm_engine.cpp hands vmsplit::split_for three numbers per tensor: cols = ne[0], rows = the split dimension,
// and vector = "this is 1-D". Two shapes need care and both appear in the real headers:
//   * a routed-expert tensor [width, ff, n_experts]: the executor folds ne[1..] into one row count, and the engine
//     then divides by n_experts, so the policy sees ONE expert's ff rows -- not ff * n_experts;
//   * any other stacked tensor (HY4's per-head attn_k_b [nope, kv_lora, H] and attn_v_b [kv_lora, v, H]): the engine
//     folds trailing axes into the row count, so a tensor with H matrices of N rows looks like N * H rows.
struct SplitShape {
    uint64_t cols = 0;       // ne[0]: the reduction length
    uint64_t rows = 0;       // the row count split_for actually receives
    bool vector = false;     // 1-D: the element count is the split dimension
};

inline SplitShape split_shape(const vegajet::GgufTensorInfo& t) {
    if (t.n_dims == 1) return {1, t.ne[0], true};
    uint64_t rows = t.ne[1];
    if (t.name.find("_exps.") == std::string::npos)
        for (uint32_t i = 2; i < t.n_dims; ++i) rows *= t.ne[i];
    return {t.ne[0], rows, false};
}

// The engine builds these two context fields from the joined checkpoint (core/vm_engine.cpp::setup_replica).
inline vegajet::vmsplit::Context with_disk_blocks(vegajet::vmsplit::Context c, const vegajet::GgufFile& f) {
    const auto& decoders = vegajet::quant::DecoderRegistry::instance();
    for (const auto& t : f.tensors()) {
        const auto* fi = decoders.find(static_cast<vegajet::quant::DiskQuantType>(t.type));
        if (!fi) continue;
        const uint32_t block = std::max(fi->block_elems, 1u);
        if (t.name.find("ffn_down") != std::string::npos) c.ff_unit = std::lcm(c.ff_unit, block);
        if (t.name.find("attn_output") != std::string::npos) c.attn_out_block = std::max(c.attn_out_block, block);
    }
    return c;
}

// shard::Range carries no operator==: compare the fields.
inline bool same_ranges(const std::vector<vegajet::shard::Range>& a,
                        const std::vector<vegajet::shard::Range>& b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i)
        if (a[i].begin != b[i].begin || a[i].end != b[i].end) return false;
    return true;
}

// The flattened ranges of every rank tile [0, limit) exactly: no gap, no overlap, nothing out of range. Only valid
// for a partition -- a family that replicates a unit (HY4's single KV head split over 3 ranks) does not qualify.
inline bool tiles(const std::vector<vegajet::shard::Range>& flat, uint64_t limit) {
    std::vector<vegajet::shard::Range> s = flat;
    std::sort(s.begin(), s.end(),
              [](const vegajet::shard::Range& a, const vegajet::shard::Range& b) { return a.begin < b.begin; });
    uint64_t at = 0;
    for (const auto& x : s) {
        if (x.begin != at || x.end < x.begin || x.end > limit) return false;
        at = x.end;
    }
    return at == limit;
}

// Every unit of [0, limit) is held by at least one rank (replication allowed, gaps not).
inline bool covers(const std::vector<vegajet::shard::Range>& flat, uint64_t limit) {
    std::vector<vegajet::shard::Range> s = flat;
    std::sort(s.begin(), s.end(),
              [](const vegajet::shard::Range& a, const vegajet::shard::Range& b) { return a.begin < b.begin; });
    uint64_t at = 0;
    for (const auto& x : s) {
        if (x.begin > at) return false;
        at = std::max(at, x.end);
    }
    return at >= limit;
}

// The tp_shares variant: one unit to every rank first, then the rest by the plain rule. When `units < w.size()`
// the plain rule decides instead, so a rank can legally end up with nothing -- the same three cases the engine has.
inline std::vector<uint64_t> apportion_min_one(uint64_t units, const std::vector<double>& w) {
    const size_t n = w.size();
    std::vector<uint64_t> out(n, 0);
    if (n == 0) return out;
    if (units < n) return apportion_units(units, w);
    for (auto& o : out) o = 1;
    const auto rest = apportion_units(units - n, w);
    for (size_t i = 0; i < n; ++i) out[i] += rest[i];
    return out;
}

}  // namespace vjqa

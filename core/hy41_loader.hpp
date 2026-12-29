// SPDX-License-Identifier: AGPL-3.0-only
// Hy4.1 Flash weights: checks the file against core/hy41_layout.hpp and streams every tensor share to its card.
// Direct I/O in blocks of 8 MiB, one small staging buffer per card, nothing of the weights stays in RAM.
#pragma once
#include "core/gguf_reader.hpp"
#include "core/hy41_layout.hpp"

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <atomic>
#include <functional>
#include <future>
#include <map>
#include <string>
#include <vector>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

namespace vegajet::hy41 {

// Device addresses of one layer on one card; 0 = the layer or card does not have it.
struct LayerWeights {
    uint64_t q_a, kv_a, q_b, k_b, v_b, gate, out, q_a_norm, kv_a_norm, sinks, attn_norm, post_attn_norm;
    uint64_t hc_attn_fn, hc_attn_scale, hc_attn_base, hc_ffn_fn, hc_ffn_scale, hc_ffn_base, ffn_norm, post_ffw_norm;
    uint64_t router, bias, routed_down, routed_up, sh_gate, sh_up, sh_down, e_gate, e_up, e_down;
    uint64_t d_gate, d_up, d_down;
    uint64_t ix_k, ix_q_b, ix_k_norm, ix_proj, ix_ape, ix_gate, ix_norm, ix_value;
    uint64_t sh_gu, up_down, q_b3;          // joined matrices (enum Join), 0 unless asked for; the plain fields of their parts are 0 then
    uint64_t stack;                         // kBalanced: this card's rows of q_a | kv_a | ix_k in one piece; these three point to their first row in it, 0 without one
    uint64_t en_gate, en_scale, en_kv, en_kv_b, en_norm, en_gamma;
};
struct CardWeights {
    LayerWeights layer[kLayers];
    uint64_t head, head_norm, head_fn, head_scale, head_base;
    uint32_t router_bf16;                   // 1: the routers were loaded as BF16 (kRouterBf16)
};

// Joined Q8 matrices for the fused kernels, the same bytes in another order:
//   kJoinShared  sh_gu:   rows of the shared expert, gate r at row 2r, up r at row 2r + 1 (3072 columns)
//   kJoinUpDown  up_down: row r = routed_up r | shared down r (this card's 512 columns): int8 [1536 | 512], fp16 scales [48 | 16]
//   kJoinQ3      q_b3:    units of three q_b rows: int8 [3][1024], fp16 scales [3][32]; the last unit is filled up with zeros
enum Join : uint32_t { kJoinNone = 0, kJoinShared = 1, kJoinUpDown = 2, kJoinQ3 = 4, kRouterBf16 = 8 };
// kRouterBf16: the file's F32 routers as BF16, half the bytes. Every low half must be zero (true for all 41 routers of IQ3_S, lane math), so no value
// changes; a file where one is not zero is refused.

// The part of a tensor [mats][rows][cols] that goes to a card, in this order.
struct Cut {
    uint32_t m0, mats, r0, rows, c0, cols;
    uint64_t row_bytes(uint32_t fmt) const { return hy41::row_bytes(fmt, cols); }
    uint64_t bytes(uint32_t fmt) const { return uint64_t(mats) * rows * row_bytes(fmt); }
};
enum class Split { all, heads_rows, heads_mats, value_rows, value_cols, inter_rows, inter_cols, dense_rows, dense_cols, vocab_rows };

struct TensorSpec {
    const char* name;                       // without blk.N.
    uint64_t LayerWeights::*field;
    Split split;
    uint32_t cols, rows, mats, fmt;         // expected; 0xFFFF.. fields are filled per layer in expected()
    enum When { every, sparse, moe, dense, engram } when;
};
constexpr uint32_t kPerLayer = 0xFFFFFFFFu;
inline const std::vector<TensorSpec>& layer_specs() {
    using W = LayerWeights;
    using S = Split;
    using T = TensorSpec;
    static const std::vector<TensorSpec> v = {
        {"attn_q_a.weight", &W::q_a, S::all, kDim, kQRank, 1, kQ8_0, T::every},
        {"attn_kv_a_mqa.weight", &W::kv_a, S::all, kDim, kKvRow, 1, kQ8_0, T::every},
        {"attn_q_b.weight", &W::q_b, S::heads_rows, kQRank, kPerLayer, 1, kQ8_0, T::every},
        {"attn_k_b.weight", &W::k_b, S::heads_mats, kNope, kKvRank, kPerLayer, kQ8_0, T::every},
        {"attn_v_b.weight", &W::v_b, S::value_rows, kKvRank, kHeadDim, kPerLayer, kQ8_0, T::every},
        {"attn_gate.weight", &W::gate, S::value_rows, kDim, kPerLayer, 1, kQ8_0, T::every},
        {"attn_output.weight", &W::out, S::value_cols, kPerLayer, kDim, 1, kQ8_0, T::every},
        {"attn_q_a_norm.weight", &W::q_a_norm, S::all, kQRank, 1, 1, kF32, T::every},
        {"attn_kv_a_norm.weight", &W::kv_a_norm, S::all, kKvRank, 1, 1, kF32, T::every},
        {"attn_sinks.weight", &W::sinks, S::all, kPerLayer, 1, 1, kF32, T::every},
        {"attn_norm.weight", &W::attn_norm, S::all, kDim, 1, 1, kF32, T::every},
        {"post_attention_norm.weight", &W::post_attn_norm, S::all, kDim, 1, 1, kF32, T::every},
        {"hc_attn_fn.weight", &W::hc_attn_fn, S::all, kWide, 8, 1, kF32, T::every},
        {"hc_attn_scale.weight", &W::hc_attn_scale, S::all, 2, 1, 1, kF32, T::every},
        {"hc_attn_base.weight", &W::hc_attn_base, S::all, 8, 1, 1, kF32, T::every},
        {"hc_ffn_fn.weight", &W::hc_ffn_fn, S::all, kWide, 8, 1, kF32, T::every},
        {"hc_ffn_scale.weight", &W::hc_ffn_scale, S::all, 2, 1, 1, kF32, T::every},
        {"hc_ffn_base.weight", &W::hc_ffn_base, S::all, 8, 1, 1, kF32, T::every},
        {"ffn_norm.weight", &W::ffn_norm, S::all, kDim, 1, 1, kF32, T::every},
        {"post_ffw_norm.weight", &W::post_ffw_norm, S::all, kDim, 1, 1, kF32, T::every},
        {"ffn_gate_inp.weight", &W::router, S::all, kDim, kExperts, 1, kF32, T::moe},
        {"exp_probs_b.bias", &W::bias, S::all, kExperts, 1, 1, kF32, T::moe},
        {"ffn_routed_down.weight", &W::routed_down, S::all, kDim, kLatent, 1, kQ8_0, T::moe},
        {"ffn_routed_up.weight", &W::routed_up, S::all, kLatent, kDim, 1, kQ8_0, T::moe},
        {"ffn_gate_shexp.weight", &W::sh_gate, S::inter_rows, kDim, kInter, 1, kQ8_0, T::moe},
        {"ffn_up_shexp.weight", &W::sh_up, S::inter_rows, kDim, kInter, 1, kQ8_0, T::moe},
        {"ffn_down_shexp.weight", &W::sh_down, S::inter_cols, kInter, kDim, 1, kQ8_0, T::moe},
        {"ffn_gate_exps.weight", &W::e_gate, S::inter_rows, kLatent, kInter, kExperts, kPerLayer, T::moe},
        {"ffn_up_exps.weight", &W::e_up, S::inter_rows, kLatent, kInter, kExperts, kPerLayer, T::moe},
        {"ffn_down_exps.weight", &W::e_down, S::inter_cols, kInter, kLatent, kExperts, kPerLayer, T::moe},
        {"ffn_gate.weight", &W::d_gate, S::dense_rows, kDim, kDenseInter, 1, kQ8_0, T::dense},
        {"ffn_up.weight", &W::d_up, S::dense_rows, kDim, kDenseInter, 1, kQ8_0, T::dense},
        {"ffn_down.weight", &W::d_down, S::dense_cols, kDenseInter, kDim, 1, kQ8_0, T::dense},
        {"indexer.attn_k.weight", &W::ix_k, S::all, kDim, kIdxDim, 1, kQ8_0, T::sparse},
        {"indexer.attn_q_b.weight", &W::ix_q_b, S::all, kQRank, kIdxHeads * kIdxDim, 1, kQ8_0, T::sparse},
        {"indexer.k_norm.weight", &W::ix_k_norm, S::all, kIdxDim, 1, 1, kF32, T::sparse},
        {"indexer.proj.weight", &W::ix_proj, S::all, kDim, kIdxHeads, 1, kF32, T::sparse},
        {"indexer_compressor_ape.weight", &W::ix_ape, S::all, kIdxDim, kPool, 1, kF32, T::sparse},
        {"indexer_compressor_gate.weight", &W::ix_gate, S::all, kIdxDim, kIdxDim, 1, kF32, T::sparse},
        {"indexer_compressor_norm.weight", &W::ix_norm, S::all, kIdxDim, 1, 1, kF32, T::sparse},
        {"indexer_compressor_value.weight", &W::ix_value, S::all, kIdxDim, kIdxDim, 1, kF32, T::sparse},
        {"engram_gate.weight", &W::en_gate, S::all, kDim, 4, 1, kF32, T::engram},
        {"engram_hc_scale.weight", &W::en_scale, S::all, kDim, 4, 1, kF32, T::engram},
        {"engram_kv.weight", &W::en_kv, S::all, 1536, 15360, 1, kQ8_0, T::engram},
        {"engram_kv_b.weight", &W::en_kv_b, S::all, kDim, 5, 1, kF32, T::engram},
        {"engram_lookup_norm.weight", &W::en_norm, S::all, 96, 16, 1, kF32, T::engram},
        {"engram_pre_gamma.weight", &W::en_gamma, S::all, kDim, 1, 1, kF32, T::engram},
    };
    return v;
}
inline bool applies(const TensorSpec& t, uint32_t l) {
    return t.when == TensorSpec::every || (t.when == TensorSpec::sparse && is_sparse(l)) || (t.when == TensorSpec::moe && l > 0) ||
           (t.when == TensorSpec::dense && l == 0) || (t.when == TensorSpec::engram && has_engram(l));
}
// The spec with its per-layer fields filled in.
inline TensorSpec expected(TensorSpec t, uint32_t l) {
    const uint32_t h = heads(l);
    if (t.field == &LayerWeights::e_gate) t.fmt = gate_fmt(l);
    if (t.field == &LayerWeights::e_up) t.fmt = up_fmt(l);
    if (t.field == &LayerWeights::e_down) t.fmt = down_fmt(l);
    if (t.field == &LayerWeights::sinks) t.cols = h;
    if (t.field == &LayerWeights::out) t.cols = h * kHeadDim;
    if (t.rows == kPerLayer) t.rows = h * kHeadDim;
    if (t.mats == kPerLayer) t.mats = h;
    return t;
}
inline bool stack_tensor(const TensorSpec& t) { return t.field && (t.field == &LayerWeights::q_a || t.field == &LayerWeights::kv_a || t.field == &LayerWeights::ix_k); }
inline uint32_t stack_at(const TensorSpec& t) { return t.field == &LayerWeights::q_a ? 0u : t.field == &LayerWeights::kv_a ? kStackKv : kStackIk; }
inline Cut cut_of(const TensorSpec& t, uint32_t l, uint32_t card, SplitMode mode = kWhole) {
    Cut c{0, t.mats, 0, t.rows, 0, t.cols};
    if (mode == kBalanced && t.field) {
        const auto rows = [&](Range r) { c.r0 = r.begin, c.rows = r.count; return c; };
        if (stack_tensor(t)) {                              // the part of the card's stack rows that lies in this tensor, maybe none
            const Range s = stack_range(l, card);
            const uint32_t at = stack_at(t), a = std::clamp(s.begin, at, at + t.rows), b = std::clamp(s.end(), at, at + t.rows);
            return rows({a - at, b - a});
        }
        if (t.field == &LayerWeights::router) return rows(router_range(card));
        if (t.field == &LayerWeights::routed_down) return rows(latent_range(card));
        if (t.field == &LayerWeights::en_kv) return rows(engram_range(card));
    }
    const Range h = is_sparse(l) ? Range{0u, 32u} : head_range(l, card), v = value_cols(l, card), i = inter_range(card), d = dense_range(card);
    switch (t.split) {
    case Split::all: break;
    case Split::heads_rows: c.r0 = h.begin * kHeadDim, c.rows = h.count * kHeadDim; break;
    case Split::heads_mats: c.m0 = h.begin, c.mats = h.count; break;
    case Split::value_rows:
        if (t.mats > 1) c.m0 = v.begin / kHeadDim, c.mats = v.count / kHeadDim;
        else c.r0 = v.begin, c.rows = v.count;
        break;
    case Split::value_cols: c.c0 = v.begin, c.cols = v.count; break;
    case Split::inter_rows: c.r0 = i.begin, c.rows = i.count; break;
    case Split::inter_cols: c.c0 = i.begin, c.cols = i.count; break;
    case Split::dense_rows: c.r0 = d.begin, c.rows = d.count; break;
    case Split::dense_cols: c.c0 = d.begin, c.cols = d.count; break;
    case Split::vocab_rows: c.r0 = vocab_range(card).begin, c.rows = vocab_range(card).count; break;
    }
    return c;
}

// F32 to BF16 without rounding. False: a low half is not zero.
inline bool to_bf16(uint8_t* dst, const uint8_t* src, uint32_t cols) {
    uint8_t low = 0;
    for (uint32_t i = 0; i < cols; ++i) low |= src[4u * i] | src[4u * i + 1u], dst[2u * i] = src[4u * i + 2u], dst[2u * i + 1u] = src[4u * i + 3u];
    return low == 0;
}
// One row of a share from one row of the file. Q8_0: int8 q[cols] | fp16 scale[cols/32]; the rest keeps its blocks.
inline void pack_row(uint8_t* dst, const uint8_t* src, const Cut& c, uint32_t fmt) {
    const uint32_t w = block_weights(fmt), b = block_bytes(fmt);
    src += uint64_t(c.c0 / w) * b;
    if (fmt != kQ8_0) { std::memcpy(dst, src, c.row_bytes(fmt)); return; }
    const uint32_t n = c.cols / 32u;
    for (uint32_t i = 0; i < n; ++i, src += 34) {
        std::memcpy(dst + c.cols + 2u * i, src, 2);
        std::memcpy(dst + 32u * i, src + 2, 32);
    }
}

// Where the bytes go: the cards, or host memory in tests. upload() must have taken the bytes when it returns; it is called from one thread
// per card, at the same time for different cards.
struct Sink {
    std::function<uint64_t(uint32_t card, uint64_t bytes)> alloc;                                  // 256-byte aligned, 0 = full
    std::function<bool(uint32_t card, uint64_t dst, const void* src, uint64_t bytes)> upload;
};

class DirectFile {   // reads any range of a file with O_DIRECT; the next block is read while the caller works on the last one
public:
    static constexpr uint64_t kBlock = 8u << 20, kAlign = 4096;
    ~DirectFile() { if (fd_ >= 0) ::close(fd_); std::free(buf_[0]); std::free(buf_[1]); }
    bool open(const std::string& path, std::string* err) {
        fd_ = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_DIRECT);
        if (fd_ < 0 && errno == EINVAL) fd_ = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);   // tmpfs in tests
        struct stat st{};
        if (fd_ < 0 || ::fstat(fd_, &st) != 0) { *err = path + ": " + std::strerror(errno); return false; }
        size_ = uint64_t(st.st_size);
        return posix_memalign(&buf_[0], kAlign, kBlock + kAlign) == 0 && posix_memalign(&buf_[1], kAlign, kBlock + kAlign) == 0;
    }
    uint64_t size() const { return size_; }
    // Calls take(bytes, n) with consecutive pieces. n is a multiple of unit (unit <= kBlock / 2).
    bool stream(uint64_t at, uint64_t bytes, uint64_t unit, const std::function<bool(const uint8_t*, uint64_t)>& take, std::string* err) {
        if (at + bytes > size_ || at + bytes < at) { *err = "range beyond the end of the file"; return false; }
        int b = 0;
        Piece now = bytes ? read(b, at, bytes, unit) : Piece{};
        while (bytes) {
            if (!now.n) { *err = now.error; return false; }
            at += now.n, bytes -= now.n;
            std::future<Piece> ahead;
            if (bytes) ahead = std::async(std::launch::async, [this, b, at, bytes, unit] { return read(b ^ 1, at, bytes, unit); });
            const bool ok = take(now.p, now.n);
            if (bytes) now = ahead.get();
            if (!ok) { if (err->empty()) *err = "upload failed"; return false; }
            b ^= 1;
        }
        return true;
    }
    // stream() over two ranges in step, of this file and of f2: the next piece of BOTH is read while the caller works on the last one (up matrices beside their
    // gate matrices). take(p, n, p2): n bytes of the first range and n / unit * unit2 of the second. unit and unit2 at most 4 MiB.
    bool stream2(uint64_t at, uint64_t bytes, uint64_t unit, const DirectFile& f2, uint64_t at2, uint64_t unit2, const std::function<bool(const uint8_t*, uint64_t, const uint8_t*)>& take, std::string* err) {
        if (!unit || !unit2 || unit > kBlock / 2 || unit2 > kBlock / 2 || bytes % unit) { *err = "wrong units"; return false; }
        if (at + bytes > size_ || at + bytes < at || at2 + bytes / unit * unit2 > f2.size_ || at2 + bytes / unit * unit2 < at2) { *err = "range beyond the end of the file"; return false; }
        const uint64_t most = std::min((kBlock - kAlign) / unit, (kBlock - kAlign) / unit2);       // units of a piece: both fit their buffer wherever they begin
        struct Two { Piece a, b; };
        const auto both = [&](int k, uint64_t first) {
            const uint64_t n = std::min(most, bytes / unit - first);
            auto y = std::async(std::launch::async, [&, k, first, n] { return f2.read(k, at2 + first * unit2, n * unit2, unit2); });
            Two t{read(k, at + first * unit, n * unit, unit), {}};
            t.b = y.get();
            if (t.a.n != n * unit) t.a = {nullptr, 0, t.a.error.empty() ? "short read" : t.a.error};
            else if (t.b.n != n * unit2) t.a = {nullptr, 0, t.b.error.empty() ? "short read" : t.b.error};
            return t;
        };
        const uint64_t all = bytes / unit;
        uint64_t done = 0;
        int k = 0;
        Two now = all ? both(k, 0) : Two{};
        while (done < all) {
            if (!now.a.n) { *err = now.a.error; return false; }
            done += now.a.n / unit;
            std::future<Two> ahead;
            if (done < all) ahead = std::async(std::launch::async, both, k ^ 1, done);
            const bool ok = take(now.a.p, now.a.n, now.b.p);
            if (ahead.valid()) now = ahead.get();
            if (!ok) { if (err->empty()) *err = "upload failed"; return false; }
            k ^= 1;
        }
        return true;
    }
private:
    struct Piece { const uint8_t* p = nullptr; uint64_t n = 0; std::string error; };
    Piece read(int b, uint64_t at, uint64_t bytes, uint64_t unit) const {
        const uint64_t lead = at % kAlign, start = at - lead, want = std::min(kBlock, (lead + bytes + kAlign - 1) / kAlign * kAlign);
        uint64_t got = 0;
        while (got < want) {
            const ssize_t n = ::pread(fd_, static_cast<char*>(buf_[b]) + got, want - got, off_t(start + got));
            if (n < 0 && errno == EINTR) continue;
            if (n < 0) return {nullptr, 0, std::string("read: ") + std::strerror(errno)};
            got += uint64_t(n);
            if (n == 0 || uint64_t(n) % kAlign) break;        // end of the file
        }
        uint64_t n = got > lead ? std::min(bytes, got - lead) : 0u;
        if (n < bytes) n -= n % unit;
        return {static_cast<const uint8_t*>(buf_[b]) + lead, n, n ? "" : "short read"};
    }
    int fd_ = -1;
    uint64_t size_ = 0;
    void* buf_[2] = {nullptr, nullptr};
};

// Another order of the bytes of the routed experts (lane ffn: pack_gu, pack_down), called once per expert and card with this card's rows as in the file.
// Same size. Where want() is true for the format of gate, up and down: e_gate holds gate and up of an expert in one piece, stride gate + up, e_up is 0.
struct ExpertPack {
    std::function<bool(uint32_t fmt)> want;
    std::function<void(uint8_t* dst, const uint8_t* gate, const uint8_t* up, uint32_t fmt)> gu;
    std::function<void(uint8_t* dst, const uint8_t* down, uint32_t fmt)> down;
    std::function<void(uint8_t* dst, const uint8_t* gate, const uint8_t* up, uint32_t gate_fmt, uint32_t up_fmt)> pair;   // instead of gu for every expert, also where gate and up have different formats
    bool only_down = false;      // with packed_only: just the down matrices
    bool ahead_up = false;       // reads the up matrices ahead together with the gate matrices (VJ_HY41_LOAD=fast); the same uploads in the same order
};

struct FileMeta {
    float router_scale = 0.0f;
    std::vector<int64_t> engram_mult, engram_primes, engram_offs, token_map;
    uint64_t engram_pad = 0;
};

class Loader {
public:
    std::string error;
    FileMeta meta;
    uint64_t loaded_bytes = 0;

    // Header only: names, shapes, formats, the numbers the kernels have built in.
    bool open(const std::string& part1) {
        if (!g_.open(part1)) return fail(g_.error());
        const std::string a = g_.architecture();
        if (a != "hy_v4_flash") return fail("architecture is " + a);
        const auto want = [&](const char* key, double v) {
            double got = 0;
            if (!g_.get_f64(a + "." + key, got)) return fail(std::string(key) + " is missing");
            return std::abs(got - v) <= 1e-6 * std::abs(v) || fail(std::string(key) + " has another value");
        };
        if (!(want("block_count", kLayers) && want("embedding_length", kDim) && want("expert_count", kExperts) && want("expert_used_count", kTopK) &&
              want("expert_latent_length", kLatent) && want("expert_feed_forward_length", kInter) && want("attention.sliding_window", kWindow) &&
              want("attention.indexer.top_k", kTopPositions) && want("attention.indexer.kpool", kPool) && want("hyper_connection.count", kStreams) &&
              want("hyper_connection.magnitude", kHcMagnitude) && want("hyper_connection.epsilon", kHcEps) && want("rope.freq_base", 1e7) &&
              want("rope.freq_base_swa", 1e4) && want("attention.layer_norm_rms_epsilon", kRmsEps) && want("vocab_size", kVocab)))
            return false;
        double s = 0;
        if (!g_.get_f64(a + ".expert_weights_scale", s)) return fail("expert_weights_scale is missing");
        meta.router_scale = float(s);
        std::vector<int64_t> clamp, sw, hd;
        const GgufValue* c = g_.find(a + ".swiglu_clamp_exp");
        if (!c || c->arr_num.size() != kLayers) return fail("swiglu_clamp_exp is missing");
        for (double v : c->arr_num) if (v != double(kExpertClamp)) return fail("swiglu_clamp_exp is not 10 everywhere");
        const GgufValue* w = g_.find(a + ".attention.sliding_window_pattern");
        const GgufValue* n = g_.find(a + ".attention.head_count");
        const GgufValue* e = g_.find(a + ".ple.layers");
        if (!w || w->arr_num.size() != kLayers || !n || n->arr_num.size() != kLayers || !e || e->arr_num.size() != 4) return fail("layer pattern is missing");
        for (uint32_t l = 0; l < kLayers; ++l)
            if ((w->arr_num[l] != 0) == is_sparse(l) || n->arr_num[l] != heads(l)) return fail("layer " + std::to_string(l) + " has another attention pattern");
        for (double v : e->arr_num) if (!has_engram(uint32_t(v))) return fail("other Engram layers");
        (void)g_.read_int_array(a + ".ple.layer_multipliers", meta.engram_mult);
        (void)g_.read_int_array(a + ".ple.head_vocab_sizes", meta.engram_primes);
        (void)g_.read_int_array(a + ".ple.head_offsets", meta.engram_offs);
        for (const std::string& k : g_.keys()) {
            if (k.size() > 16 && k.find("engram.token_map") != std::string::npos) (void)g_.read_int_array(k, meta.token_map);
            if (k.find("engram.pad_token_id") != std::string::npos) (void)g_.get_u64(k, meta.engram_pad);
        }
        if (meta.engram_mult.size() != 12 || meta.engram_primes.size() != 64 || meta.engram_offs.size() != 64 || meta.token_map.size() != kVocab ||
            meta.engram_pad >= kVocab) return fail("Engram metadata is incomplete");
        jobs_.clear();
        for (uint32_t l = 0; l < kLayers; ++l)
            for (const TensorSpec& t0 : layer_specs()) if (applies(t0, l))
                if (!add("blk." + std::to_string(l) + "." + t0.name, expected(t0, l), l)) return false;
        using S = Split;
        if (!(add("output.weight", {"", nullptr, S::vocab_rows, kDim, kVocab, 1, kBF16, TensorSpec::every}, kLayers) &&
              add("output_norm.weight", {"", nullptr, S::all, kDim, 1, 1, kF32, TensorSpec::every}, kLayers) &&
              add("output_hc_fn.weight", {"", nullptr, S::all, kWide, 4, 1, kF32, TensorSpec::every}, kLayers) &&
              add("output_hc_scale.weight", {"", nullptr, S::all, 1, 1, 1, kF32, TensorSpec::every}, kLayers) &&
              add("output_hc_base.weight", {"", nullptr, S::all, 4, 1, 1, kF32, TensorSpec::every}, kLayers))) return false;
        const GgufTensorInfo* emb = g_.tensor("token_embd.weight");
        if (!emb || emb->type != kQ8_0 || emb->ne[0] != kDim || emb->ne[1] != kVocab) return fail("token_embd.weight: other shape or format");
        embd_at_ = g_.data_offset() + emb->offset;
        std::sort(jobs_.begin(), jobs_.end(), [](const Job& x, const Job& y) { return x.at < y.at; });
        return true;
    }
    uint64_t embedding_offset() const { return embd_at_; }   // rows of kDim / 32 * 34 bytes
    size_t tensors() const { return jobs_.size(); }
    const GgufFile& gguf() const { return g_; }

    // Bytes per card, without loading (allocations rounded to 256).
    std::vector<uint64_t> sizes(SplitMode mode = kWhole) const {
        std::vector<uint64_t> n(kCards);
        for (const Job& j : jobs_) for (uint32_t c = 0; c < kCards; ++c) n[c] += (cut(j, c, mode).bytes(j.spec.fmt) + 255u) & ~uint64_t(255u);
        return n;
    }

    // Addresses for layers [0, layers) and the head, for the cards given (rank = index in the vector). Reads nothing.
    using AllocNamed = std::function<uint64_t(uint32_t rank, uint64_t bytes, const std::string& name)>;
    bool plan(const AllocNamed& alloc, std::vector<CardWeights>& out, const std::vector<uint32_t>& cards = {0, 1, 2}, uint32_t layers = kLayers, uint32_t join = 0, SplitMode mode = kWhole, const ExpertPack* pack = nullptr, bool packed_only = false) {
        out.assign(cards.size(), CardWeights{});
        for (CardWeights& w : out) w.router_bf16 = join & kRouterBf16 ? 1u : 0u;
        for (const Job& j : jobs_) if (j.layer >= kLayers || j.layer < layers) for (uint32_t r = 0; r < cards.size(); ++r) {
            uint64_t bytes = cut(j, cards[r], mode).bytes(j.spec.fmt), *at = slot(out[r], j);
            if (halved(j, join)) bytes /= 2u;
            const Job* up = nullptr;
            const Packed q = packed(j, pack, &up);
            if (q == kPackUp || (packed_only && q == kPackNo)) continue;
            if (q == kPackGu) bytes += cut(*up, cards[r], mode).bytes(up->spec.fmt);
            if (mode == kBalanced && stack_tensor(j.spec)) {    // a place in the stack of the layer
                const Range s = stack_range(j.layer, cards[r]);
                uint64_t& base = out[r].layer[j.layer].stack;
                if (!base && !(base = alloc(r, s.count * q8_stride(kDim), "blk." + std::to_string(j.layer) + ".stack"))) return fail(j.name + ": no room on card " + std::to_string(cards[r]));
                if (bytes) *at = base + (stack_at(j.spec) + cut(j, cards[r], mode).r0 - s.begin) * q8_stride(kDim);
                continue;
            }
            if (const Joined g = joined(j, join); g.field) {
                at = &(out[r].layer[j.layer].*(g.field));
                if (*at) continue;                          // the other part came first
                bytes = joined_bytes(g, cut(j, cards[r], mode));
            }
            if (!(*at = alloc(r, bytes, j.name))) return fail(j.name + ": no room on card " + std::to_string(cards[r]));
        }
        return true;
    }
    // plan(), then streams the weights there. packed_only: nothing but the tensors that pack wants (a second copy in the other order, for paired arms).
    bool load(const Sink& sink, std::vector<CardWeights>& out, const std::vector<uint32_t>& cards = {0, 1, 2}, uint32_t layers = kLayers, uint32_t join = 0, SplitMode mode = kWhole, const ExpertPack* pack = nullptr, bool packed_only = false) {
        DirectFile f, f2;
        if (!plan([&](uint32_t r, uint64_t n, const std::string&) { return sink.alloc(r, n); }, out, cards, layers, join, mode, pack, packed_only) || !f.open(g_.path(), &error)) return false;
        if (pack && !f2.open(g_.path(), &error)) return false;
        std::vector<std::vector<uint8_t>> stage(cards.size(), std::vector<uint8_t>(kStage));
        std::vector<std::map<uint64_t, std::pair<std::vector<uint8_t>, uint32_t>>> host(cards.size());   // joined matrices being put together (a few MB each), rows left
        std::vector<std::vector<uint8_t>> line(cards.size());
        std::vector<uint64_t> sent(cards.size());
        for (const Job& j : jobs_) {
            if (j.layer < kLayers && j.layer >= layers) continue;
            const Job* up = nullptr;
            if (packed_only && packed(j, pack, &up) == kPackNo) continue;
            const uint64_t src_row = row_bytes(j.spec.fmt, j.spec.cols);
            const Joined g = joined(j, join);
            struct Out { Cut c; uint64_t dst, row, used, done; };
            std::vector<Out> o;
            for (uint32_t r = 0; r < cards.size(); ++r) {
                const Cut c = cut(j, cards[r], mode);
                o.push_back({c, g.field ? out[r].layer[j.layer].*(g.field) : *slot(out[r], j), c.row_bytes(j.spec.fmt) / (halved(j, join) ? 2u : 1u), 0, 0});
            }
            const auto flush = [&](uint32_t r) {
                if (o[r].used && !sink.upload(r, o[r].dst, stage[r].data(), o[r].used)) return false;
                o[r].dst += o[r].used, sent[r] += o[r].used, o[r].used = 0;
                return true;
            };
            if (const Packed q = packed(j, pack, &up); q == kPackUp) continue;                  // went with its gate
            else if (q != kPackNo) {
                const uint64_t mat = j.spec.rows * src_row, up_row = q == kPackGu ? row_bytes(up->spec.fmt, up->spec.cols) : 0u;
                std::vector<uint8_t> two;                                                      // the up matrices of the same experts
                const uint8_t* ups = nullptr;
                const auto experts = [&](uint32_t k, const uint8_t* p, uint64_t n) {
                    Out& d = o[k];
                    const uint64_t one = d.c.rows * (d.row + up_row);      // the experts of a gate and an up have whole rows
                    for (uint64_t i = 0; i < n; i += mat) {
                        if (d.used + one > kStage && !flush(k)) return false;
                        uint8_t* to = stage[k].data() + d.used;
                        const uint8_t* x = q == kPackGu ? ups + (i / src_row + d.c.r0) * up_row : nullptr;
                        if (q == kPackGu && pack->pair) pack->pair(to, p + i + d.c.r0 * src_row, x, j.spec.fmt, up->spec.fmt);
                        else if (q == kPackGu) pack->gu(to, p + i + d.c.r0 * src_row, x, j.spec.fmt);
                        else {
                            line[k].resize(one);
                            for (uint32_t r = 0; r < d.c.rows; ++r) pack_row(line[k].data() + r * d.row, p + i + (d.c.r0 + r) * src_row, d.c, j.spec.fmt);
                            pack->down(to, line[k].data(), j.spec.fmt);
                        }
                        d.used += one;
                    }
                    return true;
                };
                uint64_t at = 0;
                const auto all_cards = [&](const uint8_t* p, uint64_t n) {
                    std::vector<std::future<bool>> t;
                    for (uint32_t k = 1; k < o.size(); ++k) t.push_back(std::async(std::launch::async, experts, k, p, n));
                    bool good = experts(0, p, n);
                    for (auto& x : t) good = x.get() && good;
                    return good;
                };
                const bool ok = q == kPackGu && pack->ahead_up
                              ? f.stream2(j.at, uint64_t(j.spec.mats) * mat, mat, f2, up->at, j.spec.rows * up_row, [&](const uint8_t* p, uint64_t n, const uint8_t* x) { ups = x; return all_cards(p, n); }, &error)
                              : f.stream(j.at, uint64_t(j.spec.mats) * mat, mat, [&](const uint8_t* p, uint64_t n) {
                    if (q == kPackGu) {                                                       // the next gate piece is read at the same time
                        two.clear();
                        if (!f2.stream(up->at + at / src_row * up_row, n / src_row * up_row, up_row, [&](const uint8_t* x, uint64_t m) { two.insert(two.end(), x, x + m); return true; }, &error)) return false;
                        ups = two.data();
                    }
                    at += n;
                    return all_cards(p, n);
                }, &error);
                if (!ok) return fail(j.name + ": " + error);
                for (uint32_t r = 0; r < o.size(); ++r) if (!flush(r)) return fail(j.name + ": upload failed");
                continue;
            }
            uint64_t row = 0;
            const bool half = halved(j, join);
            std::atomic<bool> lossy{false};
            const auto part = [&](uint32_t k, const uint8_t* p, uint64_t n, uint64_t row) {      // the rows of one piece for card k
                Out& d = o[k];
                for (; n; n -= src_row, p += src_row, ++row) {
                    const uint32_t m = uint32_t(row / j.spec.rows), r = uint32_t(row % j.spec.rows);
                    if (m < d.c.m0 || m >= d.c.m0 + d.c.mats || r < d.c.r0 || r >= d.c.r0 + d.c.rows) continue;
                    if (g.field) {
                        auto& h = host[k][d.dst];
                        if (h.first.empty()) h.first.assign(joined_bytes(g, d.c), 0), h.second = d.c.rows * g.parts;
                        line[k].resize(d.row);
                        pack_row(line[k].data(), p, d.c, j.spec.fmt);
                        join_row(h.first.data(), line[k].data(), uint32_t(d.done++), d.c.cols, g);
                        if (--h.second == 0) {
                            if (!sink.upload(k, d.dst, h.first.data(), h.first.size())) return false;
                            sent[k] += h.first.size();
                            host[k].erase(d.dst);
                        }
                        continue;
                    }
                    if (d.used + d.row > kStage && !flush(k)) return false;
                    if (!half) pack_row(stage[k].data() + d.used, p, d.c, j.spec.fmt);
                    else if (!to_bf16(stage[k].data() + d.used, p + uint64_t(d.c.c0) * 4u, d.c.cols)) { lossy = true; return false; }
                    d.used += d.row;
                }
                return true;
            };
            const bool ok = f.stream(j.at, uint64_t(j.spec.mats) * j.spec.rows * src_row, src_row, [&](const uint8_t* p, uint64_t n) {
                std::vector<std::future<bool>> t;
                for (uint32_t k = 1; k < o.size(); ++k) t.push_back(std::async(std::launch::async, part, k, p, n, row));
                bool good = part(0, p, n, row);
                for (auto& x : t) good = x.get() && good;
                row += n / src_row;
                return good;
            }, &error);
            if (lossy) return fail(j.name + ": values that BF16 cannot hold");
            if (!ok) return fail(j.name + ": " + error);
            for (uint32_t r = 0; r < o.size(); ++r) if (!flush(r)) return fail(j.name + ": upload failed");
        }
        for (uint32_t r = 0; r < cards.size(); ++r) { loaded_bytes += sent[r]; if (!host[r].empty()) return fail("a joined matrix is incomplete"); }
        return true;
    }

    struct Joined { uint64_t LayerWeights::*field; uint32_t kind, part, parts; };
    static uint64_t joined_bytes(const Joined& g, const Cut& c) {
        return g.kind == kJoinQ3 ? uint64_t(c.rows + 2u) / 3u * 3u * q8_stride(c.cols) : g.kind == kJoinShared ? 2ull * c.rows * q8_stride(kDim) : uint64_t(kDim) * q8_stride(kLatent + kInterShare);
    }
    // Puts row r (packed: int8 q[cols] | fp16 scale[cols / 32]) of one part into the joined matrix.
    static void join_row(uint8_t* m, const uint8_t* line, uint32_t r, uint32_t cols, const Joined& g) {
        uint8_t *q, *d;
        if (g.kind == kJoinShared) q = m + (2ull * r + g.part) * q8_stride(cols), d = q + cols;
        else if (g.kind == kJoinQ3) { uint8_t* u = m + uint64_t(r / 3u) * 3u * q8_stride(cols); q = u + r % 3u * cols, d = u + 3u * cols + r % 3u * (cols / 16u); }
        else { const uint32_t all = kLatent + kInterShare, c0 = g.part ? kLatent : 0u; uint8_t* u = m + r * q8_stride(all); q = u + c0, d = u + all + c0 / 16u; }
        std::memcpy(q, line, cols), std::memcpy(d, line + cols, cols / 16u);
    }

private:
    static constexpr uint64_t kStage = 4u << 20;
    struct Job { std::string name; TensorSpec spec; uint32_t layer; uint64_t at; };
    static Cut cut(const Job& j, uint32_t card, SplitMode mode) { return cut_of(j.spec, j.layer < kLayers ? j.layer : 0u, card, mode); }
    enum Packed { kPackNo, kPackGu, kPackUp, kPackDown };
    Packed packed(const Job& j, const ExpertPack* pack, const Job** up) const {
        using W = LayerWeights;
        const auto f = j.spec.field;
        if (!pack || j.layer >= kLayers || !f) return kPackNo;
        if (f == &W::e_down) return pack->want(j.spec.fmt) ? kPackDown : kPackNo;
        if (pack->only_down || (f != &W::e_gate && f != &W::e_up)) return kPackNo;
        for (const Job& x : jobs_) if (x.layer == j.layer && x.spec.field == (f == &W::e_gate ? &W::e_up : &W::e_gate)) {
            if (!pack->pair && (x.spec.fmt != j.spec.fmt || !pack->want(j.spec.fmt))) return kPackNo;
            *up = &x;
            return f == &W::e_gate ? kPackGu : kPackUp;
        }
        return kPackNo;
    }
    static bool halved(const Job& j, uint32_t join) { return (join & kRouterBf16) && j.layer < kLayers && j.spec.field == &LayerWeights::router; }
    static Joined joined(const Job& j, uint32_t join) {
        using W = LayerWeights;
        const auto f = j.spec.field;
        if (j.layer >= kLayers || !f) return {};
        if (join & kJoinShared && (f == &W::sh_gate || f == &W::sh_up)) return {&W::sh_gu, kJoinShared, f == &W::sh_up, 2};
        if (join & kJoinUpDown && (f == &W::routed_up || f == &W::sh_down)) return {&W::up_down, kJoinUpDown, f == &W::sh_down, 2};
        if (join & kJoinQ3 && f == &W::q_b) return {&W::q_b3, kJoinQ3, 0, 1};
        return {};
    }
    static uint64_t* slot(CardWeights& w, const Job& j) {
        if (j.layer < kLayers) return &(w.layer[j.layer].*(j.spec.field));
        return j.name == "output.weight" ? &w.head : j.name == "output_norm.weight" ? &w.head_norm : j.name == "output_hc_fn.weight" ? &w.head_fn
             : j.name == "output_hc_scale.weight" ? &w.head_scale : &w.head_base;
    }
    bool add(const std::string& name, const TensorSpec& t, uint32_t layer) {
        const GgufTensorInfo* i = g_.tensor(name);
        if (!i) return fail(name + " is missing");
        // One-dimensional and squeezed tensors: compare the element count per axis from the inside out.
        const uint64_t e[3] = {t.cols, t.rows, t.mats};
        for (int d = 0; d < 3; ++d) if (i->ne[d] != e[d]) return fail(name + ": other shape");
        if (i->ne[3] != 1 || i->type != t.fmt) return fail(name + ": other format");
        if (i->n_bytes() != uint64_t(t.mats) * t.rows * row_bytes(t.fmt, t.cols)) return fail(name + ": other size");
        jobs_.push_back({name, t, layer, g_.data_offset() + i->offset});
        return true;
    }
    bool fail(const std::string& m) { error = m; return false; }
    GgufFile g_;
    std::vector<Job> jobs_;
    uint64_t embd_at_ = 0;
};

}  // namespace vegajet::hy41

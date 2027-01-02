// SPDX-License-Identifier: AGPL-3.0-only
// DFly2.1 weights of one card: where every piece of the Hub shard goes, and the copy (small reads, nothing held).
// BF16 matrices stay BF16 and are tiled for vj_hy41_draft_mm (mm_w_elem; lc_out stays row by row for the head kernel),
// vectors become FP32. kv_b_proj is cut per head into k_b TRANSPOSED [512 j][192 i] and
// v_b [256 j][512], the form of the target's sparse kernels (hy41_attn_layout.hpp: k_b [nh*512][192], v_b [nv][512]).
#pragma once
#include "ops/kernels/hy41/vj_hy41_rows_abi.hpp"
#include "core/hy41_draft.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <unistd.h>
#include <vector>

namespace vegajet::hy41::draft {

struct Src { uint64_t off, rows, cols; bool q8 = false; };            // off: byte offset in the file; cols 1 = vector
struct Shard {
    std::map<std::string, Src> t;                    // key: name without "model.dfly_layers."
};

// The header of a safetensors file as the Hub writes it: {"name":{"dtype":"BF16","shape":[a,b],"data_offsets":[x,y]},...}
inline bool read_shard(int fd, Shard& s, std::string& err) {
    uint64_t n = 0;
    if (pread(fd, &n, 8, 0) != 8 || n == 0 || n > (1u << 22)) return err = "no safetensors header", false;
    std::string h(n, '\0');
    if (pread(fd, &h[0], n, 8) != ssize_t(n)) return err = "short header", false;
    const std::string prefix = "model.dfly_layers.";
    for (size_t at = h.find("\"" + prefix); at != std::string::npos; at = h.find("\"" + prefix, at + 1)) {
        const size_t q = h.find('"', at + 1), end = h.find('}', q);
        if (q == std::string::npos || end == std::string::npos) return err = "bad header", false;
        const std::string name = h.substr(at + 1 + prefix.size(), q - at - 1 - prefix.size()), body = h.substr(q, end - q);
        const size_t sh = body.find("\"shape\":["), off = body.find("\"data_offsets\":[");
        const bool q8 = body.find("\"U8\"") != std::string::npos;      // Q8_0 rows of 34 bytes per 32 values, shape in bytes
        if ((!q8 && body.find("\"BF16\"") == std::string::npos) || sh == std::string::npos || off == std::string::npos) return err = "not BF16 or Q8_0: " + name, false;
        char* e = nullptr;
        Src v{};
        v.rows = std::strtoull(body.c_str() + sh + 9, &e, 10);
        v.cols = *e == ',' ? std::strtoull(e + 1, &e, 10) : 1;
        const uint64_t a = std::strtoull(body.c_str() + off + 16, &e, 10), b = std::strtoull(e + 1, nullptr, 10);
        if (b - a != (q8 ? 1 : 2) * v.rows * v.cols || (q8 && v.cols % 34)) return err = "size of " + name, false;
        if (q8) v.cols = v.cols / 34 * 32, v.q8 = true;
        v.off = 8 + n + a;
        s.t[name] = v;
    }
    return s.t.empty() ? (err = "no draft tensors", false) : true;
}

enum Cut : uint32_t { kRows_, kCols_, kKeyT, kValue, kVector };   // how a piece is taken from its tensor
struct Piece {
    std::string name, key;   // key names the buffer: "0.k_b", "eh_proj", ...
    Cut cut;
    uint64_t dst;            // byte offset in the card's draft buffer
    uint32_t rows, cols;     // of the piece as stored (vector: rows elements, FP32)
    uint32_t first;          // kRows_: first source row; kCols_: first source column; kValue: first value row (head*256 + j)
    bool q8 = false;         // stored in the q8s layout (vj_hy41_q8s_abi.hpp), read from the Q8_0 file
};
inline uint64_t piece_bytes(const Piece& p) {
    return p.q8 ? uint64_t(p.rows / 64u) * (p.cols / 64u) * kQ8sRec : p.cut == kVector ? 4ull * p.rows : 2ull * uint64_t(p.rows) * p.cols;
}
struct CardPlan {
    std::vector<Piece> p;
    uint64_t bytes = 0;
    const Piece* find(const std::string& key) const {
        for (const auto& x : p) if (x.key == key) return &x;
        return nullptr;
    }
};

// q8: the matrices of the plain products as Q8_0. The attention's k_b and v_b, the head correction's out_proj and all vectors stay BF16 / FP32.
inline CardPlan card_plan(uint32_t card, bool q8 = false) {
    CardPlan c;
    const Range v = value_cols(kTargetLayer[0], card), vocab = vocab_range(card);
    auto add = [&](const std::string& name, const std::string& key, Cut cut, uint32_t rows, uint32_t cols, uint32_t first) {
        c.p.push_back({name, key, cut, c.bytes, rows, cols, first, q8 && (cut == kRows_ || cut == kCols_) && key != "lc_out"});
        c.bytes += (piece_bytes(c.p.back()) + 255ull) & ~255ull;
    };
    for (uint32_t i = 0; i < kLayers; ++i) {
        const std::string l = std::to_string(i) + ".", a = l + "self_attn.";
        add(a + "q_a_proj.weight", l + "q_a", kRows_, kQRank, kDim, 0);
        add(a + "kv_a_proj_with_mqa.weight", l + "kv_a", kRows_, kKvRow, kDim, 0);
        add(a + "q_b_proj.weight", l + "q_b", kRows_, kHeads * kHeadDim, kQRank, 0);
        add(a + "kv_b_proj.weight", l + "k_b", kKeyT, kHeads * kKvRank, kNope, 0);
        add(a + "kv_b_proj.weight", l + "v_b", kValue, v.count, kKvRank, v.begin);
        add(a + "linear_gate.weight", l + "gate", kRows_, v.count, kDim, v.begin);
        add(a + "o_proj.weight", l + "o", kCols_, kDim, v.count, v.begin);
        add(l + "mlp.gate_proj.weight", l + "mlp_gate", kRows_, kFfnShare, kDim, card * kFfnShare);
        add(l + "mlp.up_proj.weight", l + "mlp_up", kRows_, kFfnShare, kDim, card * kFfnShare);
        add(l + "mlp.down_proj.weight", l + "mlp_down", kCols_, kDim, kFfnShare, card * kFfnShare);
        add(a + "q_a_layernorm.weight", l + "q_a_norm", kVector, kQRank, 1, 0);
        add(a + "kv_a_layernorm.weight", l + "kv_a_norm", kVector, kKvRank, 1, 0);
        add(l + "input_layernorm.weight", l + "in_norm", kVector, kDim, 1, 0);
        add(a + "post_proj_norm.weight", l + "post_norm", kVector, kDim, 1, 0);
        add(l + "post_attention_layernorm.weight", l + "mlp_norm", kVector, kDim, 1, 0);
        add(a + "learnable_sink_param", l + "sink", kVector, kHeads, 1, 0);
    }
    add("mtp_fusion.eh_proj.weight", "eh_proj", kRows_, kDim, 2 * kDim, 0);
    for (const char* n : {"gate", "gate1", "gate2"}) add(std::string("mtp_fusion.") + n, n, kVector, kDim, 1, 0);
    add("mtp_fusion.enorm.weight", "enorm", kVector, kDim, 1, 0);
    add("mtp_fusion.hnorm.weight", "hnorm", kVector, kDim, 1, 0);
    add("logit_correction.gate_proj.weight", "lc_gate", kRows_, kLcShare, 2 * kDim, card * kLcShare);
    add("logit_correction.up_proj.weight", "lc_up", kRows_, kLcShare, 2 * kDim, card * kLcShare);
    add("logit_correction.down_proj.weight", "lc_down", kCols_, kLcRank, kLcShare, card * kLcShare);
    add("logit_correction.out_proj.weight", "lc_out", kRows_, vocab.count, kLcRank, vocab.begin);
    add("logit_correction.hidden_norm.weight", "lc_hnorm", kVector, kDim, 1, 0);
    add("logit_correction.embed_norm.weight", "lc_enorm", kVector, kDim, 1, 0);
    add("logit_correction.slot_scale", "slot_scale", kVector, kMaxDrafts, 1, 0);
    add("final_norm.weight", "final_norm", kVector, kDim, 1, 0);
    add("confidence_head.proj.weight", "conf_w", kVector, kDim + kLcRank, 1, 0);
    add("confidence_head.proj.bias", "conf_b", kVector, 1, 1, 0);
    return c;
}

// Every piece whose buffer a product kernel reads is tiled; the head kernel's vocabulary matrix is not.
inline bool tiled(const Piece& p) { return p.cut != kVector && p.key != "lc_out"; }
// Puts row r (cols elements) of a piece into its place.
inline void put_row(uint16_t* out, const Piece& p, uint32_t r, const uint16_t* row) {
    if (!tiled(p)) { std::memcpy(out + uint64_t(r) * p.cols, row, 2ull * p.cols); return; }
    for (uint32_t c = 0; c < p.cols; c += kTileCols) std::memcpy(out + mm_w_elem(r, p.cols, c), row + c, 2ull * kTileCols);
}

// Fills dst[0, plan.bytes). Every source range is checked against the tensor before it is read.
inline bool load_card(int fd, const Shard& s, const CardPlan& plan, uint8_t* dst, std::string& err) {
    std::vector<uint16_t> buf;
    auto get = [&](const Src& t, uint64_t elem, uint64_t n) {
        if (elem + n > t.rows * t.cols) return false;
        buf.resize(n);
        return pread(fd, buf.data(), n * 2, off_t(t.off + 2 * elem)) == ssize_t(n * 2);
    };
    for (const Piece& p : plan.p) {
        if (p.q8) return err = "Q8_0 pieces are streamed", false;
        const auto it = s.t.find(p.name);
        if (it == s.t.end()) return err = "missing " + p.name, false;
        const Src& t = it->second;
        uint16_t* out = reinterpret_cast<uint16_t*>(dst + p.dst);
        bool ok = true;
        if (p.cut == kVector) {
            ok = t.rows * t.cols == p.rows && get(t, 0, p.rows);
            float* f = reinterpret_cast<float*>(out);
            for (uint32_t i = 0; ok && i < p.rows; ++i) { const uint32_t u = uint32_t(buf[i]) << 16; std::memcpy(&f[i], &u, 4); }
        } else if (p.cut == kRows_) {
            ok = t.cols == p.cols && uint64_t(p.first) + p.rows <= t.rows;
            for (uint32_t r = 0; ok && r < p.rows; r += 64) {
                const uint32_t n = std::min(64u, p.rows - r);
                ok = get(t, uint64_t(p.first + r) * t.cols, uint64_t(n) * t.cols);
                for (uint32_t k = 0; ok && k < n; ++k) put_row(out, p, r + k, buf.data() + uint64_t(k) * p.cols);
            }
        } else if (p.cut == kCols_) {
            ok = t.rows == p.rows && uint64_t(p.first) + p.cols <= t.cols;
            for (uint32_t r = 0; ok && r < p.rows; ++r) {
                ok = get(t, uint64_t(r) * t.cols + p.first, p.cols);
                if (ok) put_row(out, p, r, buf.data());
            }
        } else if (p.cut == kKeyT) {
            ok = t.rows == uint64_t(kHeads) * (kNope + kHeadDim) && t.cols == kKvRank;
            for (uint32_t h = 0; ok && h < kHeads; ++h) {
                ok = get(t, uint64_t(kv_b_k_row(h, 0)) * kKvRank, uint64_t(kNope) * kKvRank);
                uint16_t row[kNope];
                for (uint32_t j = 0; ok && j < kKvRank; ++j) {
                    for (uint32_t i = 0; i < kNope; ++i) row[i] = buf[uint64_t(i) * kKvRank + j];
                    put_row(out, p, h * kKvRank + j, row);
                }
            }
        } else {
            ok = t.rows == uint64_t(kHeads) * (kNope + kHeadDim) && t.cols == kKvRank;
            for (uint32_t r = 0; ok && r < p.rows; ++r) {
                const uint32_t row = p.first + r;
                ok = get(t, uint64_t(kv_b_v_row(row / kHeadDim, row % kHeadDim)) * kKvRank, kKvRank);
                if (ok) put_row(out, p, r, buf.data());
            }
        }
        if (!ok) return err = "cut of " + p.name + " for " + p.key, false;
    }
    return true;
}


// Streaming variant of load_card: fills one piece at a time (largest 37.7 MiB) and hands it to emit
// so a card can be loaded without holding the whole weight image in host RAM. Same source checks.
template <class Emit>
inline bool stream_card(int fd, const Shard& s, const CardPlan& plan, Emit emit, std::string& err, int q8_fd = -1, const Shard* q8 = nullptr) {
    std::vector<uint16_t> buf;
    std::vector<uint8_t> piece;
    auto get = [&](const Src& t, uint64_t elem, uint64_t n) {
        if (elem + n > t.rows * t.cols) return false;
        buf.resize(n);
        return pread(fd, buf.data(), n * 2, off_t(t.off + 2 * elem)) == ssize_t(n * 2);
    };
    for (const Piece& p : plan.p) {
        if (p.q8) {                                          // rows or columns of the Q8_0 file, 64 rows at a time into the tiles
            if (!q8) return err = "no Q8_0 file for " + p.key, false;
            const auto f = q8->t.find(p.name);
            const uint64_t c0 = p.cut == kCols_ ? p.first : 0u, r0 = p.cut == kRows_ ? p.first : 0u;
            if (f == q8->t.end() || !f->second.q8 || p.rows % 64u || p.cols % 64u || c0 % 32u || r0 + p.rows > f->second.rows || c0 + p.cols > f->second.cols
                || (p.cut == kRows_ ? p.cols != f->second.cols : p.rows != f->second.rows)) return err = "Q8_0 cut of " + p.name, false;
            const uint64_t src = f->second.cols / 32u * 34u, rb = p.cols / 32u * 34u;
            std::vector<uint8_t> raw(64u * rb);
            piece.assign(piece_bytes(p), 0);
            for (uint32_t r = 0; r < p.rows; r += 64u) {
                for (uint32_t k = 0; k < 64u; ++k)
                    if (pread(q8_fd, raw.data() + k * rb, rb, off_t(f->second.off + (r0 + r + k) * src + c0 / 32u * 34u)) != ssize_t(rb)) return err = "read " + p.name, false;
                q8s_pack(piece.data() + uint64_t(r / 64u) * (p.cols / 64u) * kQ8sRec, raw.data(), 64u, p.cols);
            }
            if (!emit(p.dst, piece.data(), uint64_t(piece.size()))) return err = "emit " + p.key, false;
            continue;
        }
        const auto it = s.t.find(p.name);
        if (it == s.t.end()) return err = "missing " + p.name, false;
        const Src& t = it->second;
        if (t.q8) return err = "BF16 file expected for " + p.key, false;
        const uint64_t bytes = p.cut == kVector ? 4ull * p.rows : 2ull * p.rows * p.cols;
        piece.assign((bytes + 3u) & ~3ull, 0);
        uint16_t* out = reinterpret_cast<uint16_t*>(piece.data());
        bool ok = true;
        if (p.cut == kVector) {
            ok = t.rows * t.cols == p.rows && get(t, 0, p.rows);
            float* f = reinterpret_cast<float*>(out);
            for (uint32_t i = 0; ok && i < p.rows; ++i) { const uint32_t u = uint32_t(buf[i]) << 16; std::memcpy(&f[i], &u, 4); }
        } else if (p.cut == kRows_) {
            ok = t.cols == p.cols && uint64_t(p.first) + p.rows <= t.rows;
            for (uint32_t r = 0; ok && r < p.rows; r += 64) {
                const uint32_t n = std::min(64u, p.rows - r);
                ok = get(t, uint64_t(p.first + r) * t.cols, uint64_t(n) * t.cols);
                for (uint32_t k = 0; ok && k < n; ++k) put_row(out, p, r + k, buf.data() + uint64_t(k) * p.cols);
            }
        } else if (p.cut == kCols_) {
            ok = t.rows == p.rows && uint64_t(p.first) + p.cols <= t.cols;
            for (uint32_t r = 0; ok && r < p.rows; ++r) {
                ok = get(t, uint64_t(r) * t.cols + p.first, p.cols);
                if (ok) put_row(out, p, r, buf.data());
            }
        } else if (p.cut == kKeyT) {
            ok = t.rows == uint64_t(kHeads) * (kNope + kHeadDim) && t.cols == kKvRank;
            for (uint32_t h = 0; ok && h < kHeads; ++h) {
                ok = get(t, uint64_t(kv_b_k_row(h, 0)) * kKvRank, uint64_t(kNope) * kKvRank);
                uint16_t row[kNope];
                for (uint32_t j = 0; ok && j < kKvRank; ++j) {
                    for (uint32_t i = 0; i < kNope; ++i) row[i] = buf[uint64_t(i) * kKvRank + j];
                    put_row(out, p, h * kKvRank + j, row);
                }
            }
        } else {
            ok = t.rows == uint64_t(kHeads) * (kNope + kHeadDim) && t.cols == kKvRank;
            for (uint32_t r = 0; ok && r < p.rows; ++r) {
                const uint32_t row = p.first + r;
                ok = get(t, uint64_t(kv_b_v_row(row / kHeadDim, row % kHeadDim)) * kKvRank, kKvRank);
                if (ok) put_row(out, p, r, buf.data());
            }
        }
        if (!ok) return err = "cut of " + p.name + " for " + p.key, false;
        if (!emit(p.dst, piece.data(), bytes)) return err = "emit " + p.key, false;
    }
    return true;
}

}  // namespace vegajet::hy41::draft

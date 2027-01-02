// SPDX-License-Identifier: AGPL-3.0-only
// Weight loader for Qwen4-35B-A3B: supports BOTH
//   1) Real split GGUF (unsloth/Qwen4-35B-A3B-GGUF UD-Q4_K_XL + host Q8_0 PLE table),
//      losslessly repacking Q8_0, Q4_K, Q5_K, Q6_K, BF16, F32, IQ4_NL with exact
//      tiled->grouped V-head permutation and TP shard slicing (ranks = 1 or 3).
//   2) Deterministic synthetic weights in exact real shapes (parameterized dense_fmt / exp_fmt).
#pragma once
#include "tools/q4/q4_native_format.hpp"
#include <sys/mman.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "core/gguf_reader.hpp"
#include "ops/kernels/q4/q4_abi.hpp"
#include "tools/m5n/m5n_hsa.hpp"
#include "tools/q4/q4_gguf_repack.hpp"
#include "tools/q4/q4_draft_vocab.hpp"
#include <cstdlib>
#include "tools/q4/q4_quant.hpp"
#include "tools/q4/q4_scan.hpp"
#include "tools/q4/q4_heads.hpp"
#include "tools/q4/q4_ref.hpp"

namespace vegajet::q4 {

// Device-resident quantized matrix (works uniformly for Q8, Q4, Q4K, Q5K, Q6K, BF16).
struct DevMat {
    uint64_t wq = 0;
    uint64_t wh = 0;
    uint64_t wd = 0;
    uint32_t rows = 0;
    uint32_t cols = 0;
    WFormat fmt = kWFmtQ8;
};

struct DevHc {
    uint64_t norm = 0;       // [8192] f32
    DevMat down_inject;      // [260, 8192] or [256, 8192]
    DevMat up;               // [8192, 256]
    DevMat stripe;           // optional Q8 raw-only [2048, 4, 256]
    bool has_inject = true;
};

struct DevPle {
    DevMat key_proj;         // [8192, 2048]
    DevMat value_proj;       // [2048, 2048]
    uint64_t norm_key = 0;   // [8192] f32
    uint64_t norm_query = 0; // [8192] f32
    uint64_t norm_conv = 0;  // [8192] f32
    uint64_t conv_w = 0;     // [8192, 4] f32
};

struct DevLayer {
    bool is_full = false;
    DevHc hc_attn;
    DevHc hc_ffn;
    // Linear attention (sharded by QK/V heads in TP=3)
    DevMat lin_qkv;          // [conv_dim_local, 2048]
    DevMat lin_z;            // [v_dim_local, 2048]
    DevMat lin_a;            // [v_heads_local, 2048]
    DevMat lin_b;            // [v_heads_local, 2048]
    uint64_t lin_conv_w = 0; // [conv_dim_local, 4] f32
    uint64_t lin_dt_bias = 0;// [v_heads_local] f32
    uint64_t lin_ssm_a = 0;  // [v_heads_local] f32
    uint64_t lin_norm = 0;   // [128] f32
    DevMat lin_out;          // [2048, v_dim_local]
    // Full attention + QSA indexer (Q sharded, KV & indexer replicated)
    DevMat full_q_gate;      // [q_heads_local*512, 2048]
    DevMat full_k;           // [512, 2048]
    DevMat full_v;           // [512, 2048]
    DevMat full_o;           // [2048, q_heads_local*256]
    struct Head { DevMat q_gate, k, v, o; } mid[2];  // VJ_Q4_HEAD_SPLIT, card 1: both K/V heads with their eight query heads
    uint64_t full_q_norm = 0;// [256] f32
    uint64_t full_k_norm = 0;// [256] f32
    DevMat idx_q;            // [512, 2048] (separate or split from idx_qk)
    DevMat idx_k;            // [128, 2048]
    uint64_t idx_q_norm = 0; // [128] f32
    uint64_t idx_k_norm = 0; // [128] f32
    // MoE + Shared (sharded by FF dim in TP=3; router & sh_gate replicated)
    uint64_t router = 0;     // [n_experts, 2048] f32 or bf16
    bool router_is_f32 = false;
    uint64_t sh_gate_w = 0;  // [2048] f32
    DevMat exp_gate_up;      // [n_experts * 2 * ff_local, 2048] contiguous across experts!
    DevMat exp_down;         // [n_experts * 2048, ff_local] contiguous across experts!
    DevMat sh_gate_up;       // [2 * ff_local, 2048]
    DevMat sh_down;          // [2048, ff_local]
};

struct DevMtp {
    uint64_t enorm = 0;      // [2048] f32
    uint64_t hnorm = 0;      // [8192] f32
    DevMat fc_embedding;     // [2048, 2048]
    DevMat fc_hidden;        // [2048, 2048]
    DevLayer layer;
    DevHc hc_head;
};

// Host-side embedding + PLE table (0 MB VRAM!).
struct HostTables {
    uint32_t vocab = kVocab;
    uint32_t eos_token = kEosToken;
    bool tok_is_iq4_nl = false;
    std::vector<uint8_t> tok_raw;       // IQ4_NL raw bytes or BF16 raw bytes
    bool has_ple = false;
    bool ple_is_q8_0 = false;
    std::array<uint64_t, 3> ple_mult{23703573157769ull, 20109073645365ull, 8052911324071ull};
    std::array<uint32_t, 16> ple_offsets{};
    std::array<uint32_t, 16> ple_vocabs{};
    std::vector<uint8_t> ple_raw;       // synth BF16 table (small)
    std::unique_ptr<vegajet::GgufFile> ple_gguf; // zero-copy mmap of 21.7 GB host Q8_0 PLE table!
    const uint8_t* ple_mmap_ptr = nullptr;

    void lookup_tok_embd(int32_t tok, float* dst2048) const {
        if (tok < 0 || uint32_t(tok) >= vocab) { std::memset(dst2048, 0, kD * 4); return; }
        if (tok_is_iq4_nl) {
            const size_t row_bytes = (kD / 32u) * 18u;
            decode_row_iq4_nl(tok_raw.data() + size_t(tok) * row_bytes, kD, dst2048);
        } else {
            const uint16_t* src = reinterpret_cast<const uint16_t*>(tok_raw.data()) + size_t(tok) * kD;
            for (uint32_t j = 0; j < kD; ++j) dst2048[j] = bf16_to_f32(src[j]);
        }
    }

    size_t ple_row_bytes() const { return ple_is_q8_0 ? ((128u / 32u) * 34u) : (128u * 2u); }
    // Rows of the n-gram table for token tok after the tokens hist: 8 for the pair, 8 for the triple.
    std::array<uint32_t, 16> ple_rows(int32_t tok, const std::vector<int32_t>& hist) const {
        const int64_t eos = int64_t(eos_token);
        int64_t ctx[3];
        ctx[0] = int64_t(tok);
        bool cut = false;
        for (int s = 1; s < 3; ++s) {
            const int64_t idx = int64_t(hist.size()) - s;
            const int64_t t = (cut || idx < 0) ? -1 : int64_t(hist[size_t(idx)]);
            cut = cut || t < 0 || t == eos;
            ctx[s] = cut ? eos : t;
        }
        std::array<uint32_t, 16> rows;
        for (int n = 2; n <= 3; ++n) {
            uint64_t mixed = uint64_t(ctx[0]) * ple_mult[0];
            for (int j = 1; j < n; ++j) mixed ^= uint64_t(ctx[j]) * ple_mult[j];
            for (uint32_t g = 0; g < 8u; ++g) {
                const uint32_t hi = uint32_t(n - 2) * 8u + g;
                rows[hi] = uint32_t(mixed % ple_vocabs[hi] + ple_offsets[hi]);
            }
        }
        return rows;
    }
    // The table is mapped from disk: starts reading the pages of these rows, without waiting for them.
    void request_ple(const std::array<uint32_t, 16>& rows) const {
        if (!has_ple || !ple_mmap_ptr) return;
        for (const uint32_t row : rows) {
            const uintptr_t p = reinterpret_cast<uintptr_t>(ple_mmap_ptr) + size_t(row) * ple_row_bytes();
            ::madvise(reinterpret_cast<void*>(p & ~uintptr_t(4095)), (p & 4095) + ple_row_bytes(), MADV_WILLNEED);
        }
    }
    void read_ple(const std::array<uint32_t, 16>& rows, float* dst2048) const {
        const uint8_t* base = ple_mmap_ptr ? ple_mmap_ptr : ple_raw.data();
        for (uint32_t hi = 0; hi < 16u; ++hi) {
            float* dst = dst2048 + size_t(hi) * 128u;
            const uint8_t* src = base + size_t(rows[hi]) * ple_row_bytes();
            if (ple_is_q8_0) {
                decode_row_q8_0(src, 128u, dst);
            } else {
                const uint16_t* sr = reinterpret_cast<const uint16_t*>(src);
                for (uint32_t j = 0; j < 128u; ++j) dst[j] = bf16_to_f32(sr[j]);
            }
        }
    }
};

struct RankWeights {
    ShardSpec shard;
    std::vector<DevLayer> layers;
    DevPle ple;
    DevHc hc_head;
    DevMat lm_head, draft_head;
    std::vector<uint32_t> draft_ids;
    DevMtp mtp;
    size_t vram_bytes = 0;
};

// Helper: upload raw host buffer to GPU VRAM via vjhsa::Queue.
inline uint64_t upload_buf(vjhsa::Queue& q, const void* src, size_t bytes, size_t& tally) {
    void* p = q.alloc(bytes);
    if (src && bytes) q.sys->to_device(p, src, bytes);
    tally += bytes;
    return reinterpret_cast<uint64_t>(p);
}

inline DevMat upload_qmat_slice(vjhsa::Queue& q, const QMat& m, uint32_t r0, uint32_t nr,
                                uint32_t c0, uint32_t nc, size_t& tally) {
    DevMat d{};
    d.rows = nr;
    d.cols = nc;
    d.fmt = m.fmt;
    const uint32_t ng_full = m.cols / 32u;
    const uint32_t ng = nc / 32u;
    const uint32_t g0 = c0 / 32u;
    const uint32_t q_elem_div = (m.fmt == kWFmtQ4) ? 2u : 1u;
    std::vector<uint8_t> sq(size_t(nr) * (nc / q_elem_div));
    std::vector<uint16_t> sd(size_t(nr) * ng);
    for (uint32_t r = 0; r < nr; ++r) {
        std::memcpy(sq.data() + size_t(r) * (nc / q_elem_div),
                    m.wq.data() + size_t(r0 + r) * (m.cols / q_elem_div) + (c0 / q_elem_div),
                    nc / q_elem_div);
        std::memcpy(sd.data() + size_t(r) * ng,
                    m.wd.data() + size_t(r0 + r) * ng_full + g0,
                    ng * 2u);
    }
    d.wq = upload_buf(q, sq.data(), sq.size(), tally);
    d.wd = upload_buf(q, sd.data(), sd.size() * 2u, tally);
    return d;
}

// Fast direct synthetic VRAM weight loader (does NOT keep a giant CPU RefModel in RAM for 40 layers!).
inline void load_synth_rank(vjhsa::Queue& q, const RefConfig& cfg, uint32_t rank, uint32_t ranks,
                            uint64_t seed, RankWeights& rw, HostTables* host_out, const RefModel* from_ref = nullptr) {
    rw.shard = make_shard(rank, ranks, cfg.vocab);
    rw.vram_bytes = 0;
    const auto& sh = rw.shard;

    if (from_ref) {
        // Exact copy from an in-memory RefModel (for CPU-vs-GPU parity tests!)
        if (host_out) {
            host_out->vocab = cfg.vocab;
            host_out->eos_token = cfg.eos_token;
            host_out->tok_is_iq4_nl = false;
            host_out->tok_raw.resize(from_ref->tok_embd_bf16.size() * 2u);
            std::memcpy(host_out->tok_raw.data(), from_ref->tok_embd_bf16.data(), host_out->tok_raw.size());
            host_out->has_ple = cfg.has_ple;
            host_out->ple_is_q8_0 = false;
            host_out->ple_mult = from_ref->ple.mult;
            host_out->ple_offsets = from_ref->ple.head_offsets;
            host_out->ple_vocabs = from_ref->ple.head_vocabs;
            host_out->ple_raw.resize(from_ref->ple.table_bf16.size() * 2u);
            std::memcpy(host_out->ple_raw.data(), from_ref->ple.table_bf16.data(), host_out->ple_raw.size());
        }
        auto up_hc = [&](const HcWeights& h) {
            DevHc dh{};
            dh.has_inject = h.has_inject;
            dh.norm = upload_buf(q, h.norm.data(), h.norm.size() * 4u, rw.vram_bytes);
            dh.down_inject = upload_qmat_slice(q, h.down_inject, 0, h.down_inject.rows, 0, h.down_inject.cols, rw.vram_bytes);
            dh.up = upload_qmat_slice(q, h.up, 0, h.up.rows, 0, h.up.cols, rw.vram_bytes);
            return dh;
        };
        auto up_layer = [&](const LayerWeights& L) {
            DevLayer dl{};
            dl.is_full = L.is_full;
            dl.hc_attn = up_hc(L.hc_attn);
            dl.hc_ffn = up_hc(L.hc_ffn);
            if (!L.is_full) {
                const uint32_t k0 = sh.lin_qk0 * kLinHeadDim, kn = sh.lin_qk * kLinHeadDim;
                const uint32_t v0 = sh.lin_v0 * kLinHeadDim, vn = sh.lin_v * kLinHeadDim;
                const uint32_t kdim_full = cfg.lin_qk_heads * kLinHeadDim;
                // Assemble local Q|K|V slice: [Q_local | K_local | V_local]
                const uint32_t cdim_loc = 2u * kn + vn;
                const uint32_t div = (cfg.dense_fmt == kWFmtQ4) ? 2u : 1u;
                std::vector<uint8_t> sq(size_t(cdim_loc) * (cfg.d / div));
                std::vector<uint16_t> sd(size_t(cdim_loc) * (cfg.d / 32u));
                std::vector<float> cw(size_t(cdim_loc) * 4u);
                auto copy_rows = [&](uint32_t dst_r, uint32_t src_r, uint32_t nr) {
                    std::memcpy(sq.data() + size_t(dst_r) * (cfg.d / div), L.lin_qkv.wq.data() + size_t(src_r) * (cfg.d / div), size_t(nr) * (cfg.d / div));
                    std::memcpy(sd.data() + size_t(dst_r) * (cfg.d / 32u), L.lin_qkv.wd.data() + size_t(src_r) * (cfg.d / 32u), size_t(nr) * (cfg.d / 32u) * 2u);
                    std::memcpy(cw.data() + size_t(dst_r) * 4u, L.lin_conv_w.data() + size_t(src_r) * 4u, size_t(nr) * 4u * 4u);
                };
                copy_rows(0, k0, kn);
                copy_rows(kn, kdim_full + k0, kn);
                copy_rows(2u * kn, 2u * kdim_full + v0, vn);
                dl.lin_qkv = {upload_buf(q, sq.data(), sq.size(), rw.vram_bytes), 0,
                              upload_buf(q, sd.data(), sd.size() * 2u, rw.vram_bytes), cdim_loc, cfg.d, cfg.dense_fmt};
                dl.lin_conv_w = upload_buf(q, cw.data(), cw.size() * 4u, rw.vram_bytes);
                dl.lin_z = upload_qmat_slice(q, L.lin_z, v0, vn, 0, cfg.d, rw.vram_bytes);
                dl.lin_a = upload_qmat_slice(q, L.lin_a, sh.lin_v0, sh.lin_v, 0, cfg.d, rw.vram_bytes);
                dl.lin_b = upload_qmat_slice(q, L.lin_b, sh.lin_v0, sh.lin_v, 0, cfg.d, rw.vram_bytes);
                dl.lin_dt_bias = upload_buf(q, L.lin_dt_bias.data() + sh.lin_v0, sh.lin_v * 4u, rw.vram_bytes);
                dl.lin_ssm_a = upload_buf(q, L.lin_ssm_a.data() + sh.lin_v0, sh.lin_v * 4u, rw.vram_bytes);
                dl.lin_norm = upload_buf(q, L.lin_norm.data(), kLinHeadDim * 4u, rw.vram_bytes);
                dl.lin_out = upload_qmat_slice(q, L.lin_out, 0, cfg.d, v0, vn, rw.vram_bytes);
            } else {
                const uint32_t q0 = sh.full_q0 * 512u, qn = sh.full_q * 512u;
                dl.full_q_gate = upload_qmat_slice(q, L.full_q_gate, q0, qn, 0, cfg.d, rw.vram_bytes);
                dl.full_k = upload_qmat_slice(q, L.full_k, 0, 512u, 0, cfg.d, rw.vram_bytes);
                dl.full_v = upload_qmat_slice(q, L.full_v, 0, 512u, 0, cfg.d, rw.vram_bytes);
                dl.full_o = upload_qmat_slice(q, L.full_o, 0, cfg.d, sh.full_q0 * 256u, sh.full_q * 256u, rw.vram_bytes);
                dl.full_q_norm = upload_buf(q, L.full_q_norm.data(), 256u * 4u, rw.vram_bytes);
                dl.full_k_norm = upload_buf(q, L.full_k_norm.data(), 256u * 4u, rw.vram_bytes);
                dl.idx_q = upload_qmat_slice(q, L.idx_qk, 0, 512u, 0, cfg.d, rw.vram_bytes);
                dl.idx_k = upload_qmat_slice(q, L.idx_qk, 512u, 128u, 0, cfg.d, rw.vram_bytes);
                dl.idx_q_norm = upload_buf(q, L.idx_q_norm.data(), 128u * 4u, rw.vram_bytes);
                dl.idx_k_norm = upload_buf(q, L.idx_k_norm.data(), 128u * 4u, rw.vram_bytes);
            }
            dl.router = upload_buf(q, L.router_bf16.data(), L.router_bf16.size() * 2u, rw.vram_bytes);
            dl.router_is_f32 = false;
            dl.sh_gate_w = upload_buf(q, L.sh_gate_w.data(), cfg.d * 4u, rw.vram_bytes);
            // Pack all experts contiguously for gate_up [E, 2*ff_loc, d] and down [E, d, ff_loc]
            const uint32_t ediv = (cfg.exp_fmt == kWFmtQ4) ? 2u : 1u;
            const size_t gu_q1 = size_t(2u * sh.ff) * (cfg.d / ediv);
            const size_t gu_d1 = size_t(2u * sh.ff) * (cfg.d / 32u);
            const size_t dn_q1 = size_t(cfg.d) * (sh.ff / ediv);
            const size_t dn_d1 = size_t(cfg.d) * (sh.ff / 32u);
            std::vector<uint8_t> gu_wq(size_t(cfg.n_experts) * gu_q1), dn_wq(size_t(cfg.n_experts) * dn_q1);
            std::vector<uint16_t> gu_wd(size_t(cfg.n_experts) * gu_d1), dn_wd(size_t(cfg.n_experts) * dn_d1);
            for (uint32_t e = 0; e < cfg.n_experts; ++e) {
                // Gate rows [ff0..ff0+ff) then Up rows [ff_exp+ff0..ff_exp+ff0+ff)
                std::memcpy(gu_wq.data() + size_t(e) * gu_q1, L.exp_gate_up[e].wq.data() + size_t(sh.ff0) * (cfg.d / ediv), size_t(sh.ff) * (cfg.d / ediv));
                std::memcpy(gu_wq.data() + size_t(e) * gu_q1 + size_t(sh.ff) * (cfg.d / ediv), L.exp_gate_up[e].wq.data() + size_t(cfg.ff_exp + sh.ff0) * (cfg.d / ediv), size_t(sh.ff) * (cfg.d / ediv));
                std::memcpy(gu_wd.data() + size_t(e) * gu_d1, L.exp_gate_up[e].wd.data() + size_t(sh.ff0) * (cfg.d / 32u), size_t(sh.ff) * (cfg.d / 32u) * 2u);
                std::memcpy(gu_wd.data() + size_t(e) * gu_d1 + size_t(sh.ff) * (cfg.d / 32u), L.exp_gate_up[e].wd.data() + size_t(cfg.ff_exp + sh.ff0) * (cfg.d / 32u), size_t(sh.ff) * (cfg.d / 32u) * 2u);
                for (uint32_t r = 0; r < cfg.d; ++r) {
                    std::memcpy(dn_wq.data() + size_t(e) * dn_q1 + size_t(r) * (sh.ff / ediv),
                                L.exp_down[e].wq.data() + size_t(r) * (cfg.ff_exp / ediv) + (sh.ff0 / ediv), sh.ff / ediv);
                    std::memcpy(dn_wd.data() + size_t(e) * dn_d1 + size_t(r) * (sh.ff / 32u),
                                L.exp_down[e].wd.data() + size_t(r) * (cfg.ff_exp / 32u) + (sh.ff0 / 32u), (sh.ff / 32u) * 2u);
                }
            }
            dl.exp_gate_up = {upload_buf(q, gu_wq.data(), gu_wq.size(), rw.vram_bytes), 0, upload_buf(q, gu_wd.data(), gu_wd.size() * 2u, rw.vram_bytes), 2u * sh.ff, cfg.d, cfg.exp_fmt};
            dl.exp_down = {upload_buf(q, dn_wq.data(), dn_wq.size(), rw.vram_bytes), 0, upload_buf(q, dn_wd.data(), dn_wd.size() * 2u, rw.vram_bytes), cfg.d, sh.ff, cfg.exp_fmt};
            // Shared expert gate_up [2*ff_loc, d] & down [d, ff_loc]
            const uint32_t sdiv = (cfg.dense_fmt == kWFmtQ4) ? 2u : 1u;
            std::vector<uint8_t> sgu_wq(size_t(2u * sh.ff) * (cfg.d / sdiv));
            std::vector<uint16_t> sgu_wd(size_t(2u * sh.ff) * (cfg.d / 32u));
            std::memcpy(sgu_wq.data(), L.sh_gate_up.wq.data() + size_t(sh.ff0) * (cfg.d / sdiv), size_t(sh.ff) * (cfg.d / sdiv));
            std::memcpy(sgu_wq.data() + size_t(sh.ff) * (cfg.d / sdiv), L.sh_gate_up.wq.data() + size_t(cfg.ff_shared + sh.ff0) * (cfg.d / sdiv), size_t(sh.ff) * (cfg.d / sdiv));
            std::memcpy(sgu_wd.data(), L.sh_gate_up.wd.data() + size_t(sh.ff0) * (cfg.d / 32u), size_t(sh.ff) * (cfg.d / 32u) * 2u);
            std::memcpy(sgu_wd.data() + size_t(sh.ff) * (cfg.d / 32u), L.sh_gate_up.wd.data() + size_t(cfg.ff_shared + sh.ff0) * (cfg.d / 32u), size_t(sh.ff) * (cfg.d / 32u) * 2u);
            dl.sh_gate_up = {upload_buf(q, sgu_wq.data(), sgu_wq.size(), rw.vram_bytes), 0, upload_buf(q, sgu_wd.data(), sgu_wd.size() * 2u, rw.vram_bytes), 2u * sh.ff, cfg.d, cfg.dense_fmt};
            dl.sh_down = upload_qmat_slice(q, L.sh_down, 0, cfg.d, sh.ff0, sh.ff, rw.vram_bytes);
            return dl;
        };
        rw.layers.reserve(cfg.n_layers);
        for (uint32_t il = 0; il < cfg.n_layers; ++il) rw.layers.push_back(up_layer(from_ref->layers[il]));
        if (cfg.has_ple) {
            rw.ple.key_proj = upload_qmat_slice(q, from_ref->ple.key_proj, 0, cfg.hc_dim(), 0, cfg.d, rw.vram_bytes);
            rw.ple.value_proj = upload_qmat_slice(q, from_ref->ple.value_proj, 0, cfg.d, 0, cfg.d, rw.vram_bytes);
            rw.ple.norm_key = upload_buf(q, from_ref->ple.norm_key.data(), cfg.hc_dim() * 4u, rw.vram_bytes);
            rw.ple.norm_query = upload_buf(q, from_ref->ple.norm_query.data(), cfg.hc_dim() * 4u, rw.vram_bytes);
            rw.ple.norm_conv = upload_buf(q, from_ref->ple.norm_conv.data(), cfg.hc_dim() * 4u, rw.vram_bytes);
            rw.ple.conv_w = upload_buf(q, from_ref->ple.conv_w.data(), cfg.hc_dim() * 16u, rw.vram_bytes);
        }
        rw.hc_head = up_hc(from_ref->hc_head);
        rw.lm_head = upload_qmat_slice(q, from_ref->lm_head, sh.voc0, sh.voc, 0, cfg.d, rw.vram_bytes);
        if (cfg.has_mtp) {
            rw.mtp.enorm = upload_buf(q, from_ref->mtp.enorm.data(), cfg.d * 4u, rw.vram_bytes);
            rw.mtp.hnorm = upload_buf(q, from_ref->mtp.hnorm.data(), cfg.hc_dim() * 4u, rw.vram_bytes);
            rw.mtp.fc_embedding = upload_qmat_slice(q, from_ref->mtp.fc_embedding, 0, cfg.d, 0, cfg.d, rw.vram_bytes);
            rw.mtp.fc_hidden = upload_qmat_slice(q, from_ref->mtp.fc_hidden, 0, cfg.d, 0, cfg.d, rw.vram_bytes);
            rw.mtp.layer = up_layer(from_ref->mtp.layer);
            rw.mtp.hc_head = up_hc(from_ref->mtp.hc_head);
        }
        return;
    }

    // Streaming synthetic generator directly into VRAM (low host RAM < 1 GB even for full 40-layer 256-expert model!).
    uint64_t s = seed;
    auto ns = [&]() { return (s += 1009ull); };
    if (host_out) {
        host_out->vocab = cfg.vocab;
        host_out->eos_token = cfg.eos_token;
        host_out->tok_is_iq4_nl = false;
        auto emb = synth_bf16(size_t(cfg.vocab) * cfg.d, ns(), 0.05f);
        host_out->tok_raw.resize(emb.size() * 2u);
        std::memcpy(host_out->tok_raw.data(), emb.data(), host_out->tok_raw.size());
        host_out->has_ple = cfg.has_ple;
        host_out->ple_is_q8_0 = false;
        const uint32_t per = cfg.ple_table_rows / 16u;
        for (uint32_t h = 0; h < 16u; ++h) { host_out->ple_offsets[h] = h * per; host_out->ple_vocabs[h] = per; }
        auto ptab = synth_bf16(size_t(cfg.ple_table_rows) * 128u, ns(), 0.05f);
        host_out->ple_raw.resize(ptab.size() * 2u);
        std::memcpy(host_out->ple_raw.data(), ptab.data(), host_out->ple_raw.size());
    }
    auto make_dm = [&](uint32_t rows, uint32_t cols, WFormat fmt) {
        QMat m = synth_qmat(rows, cols, fmt, ns(), 0.02f);
        DevMat d{};
        d.rows = rows; d.cols = cols; d.fmt = fmt;
        d.wq = upload_buf(q, m.wq.data(), m.wq.size(), rw.vram_bytes);
        d.wd = upload_buf(q, m.wd.data(), m.wd.size() * 2u, rw.vram_bytes);
        return d;
    };
    auto make_f32 = [&](size_t n, float lo, float hi) {
        auto v = synth_f32(n, ns(), lo, hi);
        return upload_buf(q, v.data(), n * 4u, rw.vram_bytes);
    };
    auto make_hc = [&](bool inj) {
        DevHc h{};
        h.has_inject = inj;
        h.norm = make_f32(cfg.hc_dim(), 0.8f, 1.2f);
        h.down_inject = make_dm(cfg.hc_lr + (inj ? cfg.hc : 0u), cfg.hc_dim(), cfg.dense_fmt);
        h.up = make_dm(cfg.hc_dim(), cfg.hc_lr, cfg.dense_fmt);
        return h;
    };
    auto make_layer = [&](bool is_full) {
        DevLayer dl{};
        dl.is_full = is_full;
        dl.hc_attn = make_hc(true);
        dl.hc_ffn = make_hc(true);
        if (!is_full) {
            const uint32_t kn = sh.lin_qk * kLinHeadDim, vn = sh.lin_v * kLinHeadDim, cn = 2u * kn + vn;
            dl.lin_qkv = make_dm(cn, cfg.d, cfg.dense_fmt);
            dl.lin_z = make_dm(vn, cfg.d, cfg.dense_fmt);
            dl.lin_a = make_dm(sh.lin_v, cfg.d, cfg.dense_fmt);
            dl.lin_b = make_dm(sh.lin_v, cfg.d, cfg.dense_fmt);
            dl.lin_conv_w = make_f32(size_t(cn) * 4u, -0.3f, 0.3f);
            dl.lin_dt_bias = make_f32(sh.lin_v, -1.0f, 1.0f);
            dl.lin_ssm_a = make_f32(sh.lin_v, -1.5f, -0.05f);
            dl.lin_norm = make_f32(kLinHeadDim, 0.8f, 1.2f);
            dl.lin_out = make_dm(cfg.d, vn, cfg.dense_fmt);
        } else {
            dl.full_q_gate = make_dm(sh.full_q * 512u, cfg.d, cfg.dense_fmt);
            dl.full_k = make_dm(512u, cfg.d, cfg.dense_fmt);
            dl.full_v = make_dm(512u, cfg.d, cfg.dense_fmt);
            dl.full_o = make_dm(cfg.d, sh.full_q * 256u, cfg.dense_fmt);
            dl.full_q_norm = make_f32(256u, 0.8f, 1.2f);
            dl.full_k_norm = make_f32(256u, 0.8f, 1.2f);
            dl.idx_q = make_dm(512u, cfg.d, cfg.dense_fmt);
            dl.idx_k = make_dm(128u, cfg.d, cfg.dense_fmt);
            dl.idx_q_norm = make_f32(128u, 0.8f, 1.2f);
            dl.idx_k_norm = make_f32(128u, 0.8f, 1.2f);
        }
        auto rb = synth_bf16(size_t(cfg.n_experts) * cfg.d, ns(), 0.05f);
        dl.router = upload_buf(q, rb.data(), rb.size() * 2u, rw.vram_bytes);
        dl.router_is_f32 = false;
        dl.sh_gate_w = make_f32(cfg.d, -0.05f, 0.05f);
        // Generate full expert slabs directly in chunks to keep host RAM small
        dl.exp_gate_up = make_dm(cfg.n_experts * 2u * sh.ff, cfg.d, cfg.exp_fmt);
        dl.exp_gate_up.rows = 2u * sh.ff;
        dl.exp_down = make_dm(cfg.n_experts * cfg.d, sh.ff, cfg.exp_fmt);
        dl.exp_down.rows = cfg.d;
        dl.sh_gate_up = make_dm(2u * sh.ff, cfg.d, cfg.dense_fmt);
        dl.sh_down = make_dm(cfg.d, sh.ff, cfg.dense_fmt);
        return dl;
    };
    rw.layers.reserve(cfg.n_layers);
    for (uint32_t il = 0; il < cfg.n_layers; ++il) rw.layers.push_back(make_layer(cfg.is_full(il)));
    if (cfg.has_ple) {
        rw.ple.key_proj = make_dm(cfg.hc_dim(), cfg.d, cfg.dense_fmt);
        rw.ple.value_proj = make_dm(cfg.d, cfg.d, cfg.dense_fmt);
        rw.ple.norm_key = make_f32(cfg.hc_dim(), 0.8f, 1.2f);
        rw.ple.norm_query = make_f32(cfg.hc_dim(), 0.8f, 1.2f);
        rw.ple.norm_conv = make_f32(cfg.hc_dim(), 0.8f, 1.2f);
        rw.ple.conv_w = make_f32(size_t(cfg.hc_dim()) * 4u, -0.3f, 0.3f);
    }
    rw.hc_head = make_hc(false);
    rw.lm_head = make_dm(sh.voc, cfg.d, cfg.dense_fmt);
    if (cfg.has_mtp) {
        rw.mtp.enorm = make_f32(cfg.d, 0.8f, 1.2f);
        rw.mtp.hnorm = make_f32(cfg.hc_dim(), 0.8f, 1.2f);
        rw.mtp.fc_embedding = make_dm(cfg.d, cfg.d, cfg.dense_fmt);
        rw.mtp.fc_hidden = make_dm(cfg.d, cfg.d, cfg.dense_fmt);
        rw.mtp.layer = make_layer(true);
        rw.mtp.hc_head = make_hc(false);
    }
}

// Load real split GGUF (unsloth/Qwen4-35B-A3B-GGUF UD-Q4_K_XL) losslessly into rank VRAM!
inline void load_gguf_rank(vjhsa::Queue& q, const std::string& gguf_path, const std::string& ple_gguf_path,
                           uint32_t rank, uint32_t ranks, RefConfig& cfg_out, RankWeights& rw, HostTables* host_out) {
    // Open primary file directly (do NOT fail if shard 2 is the separate engram-Q8_0.gguf_file!)
    std::vector<std::unique_ptr<vegajet::GgufFile>> shards;
    auto primary = std::make_unique<vegajet::GgufFile>();
    if (!primary->open(gguf_path)) vjhsa::die("open gguf " + gguf_path + ": " + primary->error());
    const uint32_t n_shards = primary->split_count();
    shards.push_back(std::move(primary));
    // Open any numbered sibling shard files (-00002-of-0000N.gguf) if present on disk
    if (n_shards > 1) {
        const size_t pos = gguf_path.rfind("-00001-of-");
        if (pos != std::string::npos && pos + 15 <= gguf_path.size()) {
            for (uint32_t s = 2; s <= n_shards; ++s) {
                char buf[32];
                std::snprintf(buf, sizeof buf, "-%05u-of-%05u", s, n_shards);
                std::string spath = gguf_path.substr(0, pos) + buf + gguf_path.substr(pos + 15);
                if (std::filesystem::exists(spath)) {
                    auto sf = std::make_unique<vegajet::GgufFile>();
                    if (!sf->open(spath)) vjhsa::die("open shard " + spath + ": " + sf->error());
                    shards.push_back(std::move(sf));
                }
            }
        }
    }

    auto has_tensor = [&](const std::string& name) -> bool {
        for (auto& sf : shards) {
            if (const auto* t = sf->tensor(name)) {
                if (t->shard == sf->split_no()) return true;
            }
        }
        return false;
    };

    auto find_tensor = [&](const std::string& name, vegajet::GgufFile*& owner) -> const vegajet::GgufTensorInfo* {
        for (auto& sf : shards) {
            if (const auto* t = sf->tensor(name)) {
                if (t->shard == sf->split_no()) { owner = sf.get(); return t; }
            }
        }
        vjhsa::die("missing GGUF tensor: " + name);
    };

    // Auto-detect sibling engram PLE file if --ple-gguf was not explicitly passed
    std::string resolved_ple = ple_gguf_path;
    if (resolved_ple.empty()) {
        std::filesystem::path pdir = std::filesystem::path(gguf_path).parent_path();
        std::filesystem::path cand = pdir / "Qwen4-35B-A3B-engram-Q8_0.gguf_file";
        if (std::filesystem::exists(cand)) resolved_ple = cand.string();
    }

    // Populate config from GGUF metadata (robust to block_count = 40 or 41!)
    uint64_t u = 0;
    double dval = 0.0;
    cfg_out = RefConfig{};
    if (shards[0]->get_arch_u64("block_count", u)) {
        if (has_tensor("blk." + std::to_string(u) + ".nextn.enorm.weight")) {
            cfg_out.n_layers = uint32_t(u);
            cfg_out.has_mtp = true;
        } else if (u > 0 && has_tensor("blk." + std::to_string(u - 1u) + ".nextn.enorm.weight")) {
            cfg_out.n_layers = uint32_t(u - 1u);
            cfg_out.has_mtp = true;
        } else {
            cfg_out.n_layers = uint32_t(u);
            cfg_out.has_mtp = false;
        }
    }
    if (shards[0]->get_arch_u64("expert_count", u)) cfg_out.n_experts = uint32_t(u);
    if (shards[0]->get_arch_u64("expert_used_count", u)) cfg_out.top_k = uint32_t(u);
    if (shards[0]->get_arch_f64("attention.layer_norm_rms_epsilon", dval)) cfg_out.rms_eps = float(dval);
    if (shards[0]->get_arch_u64("ple.eos_token_id", u)) cfg_out.eos_token = uint32_t(u);
    cfg_out.has_ple = (!resolved_ple.empty() || has_tensor("per_layer_token_embd.weight")) &&
                      has_tensor("blk.1.ple_key.weight");

    // Infer vocab from output.weight
    vegajet::GgufFile* f_out = nullptr;
    const auto* t_out = find_tensor("output.weight", f_out);
    cfg_out.vocab = uint32_t(t_out->ne[1]);

    rw.shard = make_shard(rank, ranks, cfg_out.vocab);
    rw.vram_bytes = 0;
    const auto& sh = rw.shard;

    // Host tables (token_embd IQ4_NL + PLE Q8_0 mmap)
    if (host_out) {
        host_out->vocab = cfg_out.vocab;
        host_out->eos_token = cfg_out.eos_token;
        vegajet::GgufFile* f_tok = nullptr;
        const auto* t_tok = find_tensor("token_embd.weight", f_tok);
        if (!native_token_format(t_tok->type) || t_tok->n_dims != 2 || t_tok->ne[0] != kD || t_tok->ne[1] != cfg_out.vocab)
            vjhsa::die("unsupported token embedding: expected native IQ4_NL or BF16 table with matching shape");
        const uint8_t* ptr = f_tok->tensor_data(*t_tok);
        host_out->tok_is_iq4_nl = (t_tok->type == uint32_t(vegajet::GgmlType::IQ4_NL));
        host_out->tok_raw.assign(ptr, ptr + t_tok->n_bytes());
        f_tok->release(ptr, t_tok->n_bytes());

        const std::string arch = shards[0]->architecture().empty() ? "qwen4exp" : shards[0]->architecture();
        std::vector<int64_t> mults, offs, vocs;
        if (shards[0]->read_int_array(arch + ".ple.layer_multipliers", mults) && mults.size() >= 3)
            for (int i = 0; i < 3; ++i) host_out->ple_mult[i] = uint64_t(mults[i]);
        if (shards[0]->read_int_array(arch + ".ple.head_offsets", offs) && offs.size() >= 16)
            for (int i = 0; i < 16; ++i) host_out->ple_offsets[i] = uint32_t(offs[i]);
        if (shards[0]->read_int_array(arch + ".ple.head_vocab_sizes", vocs) && vocs.size() >= 16)
            for (int i = 0; i < 16; ++i) host_out->ple_vocabs[i] = uint32_t(vocs[i]);

        if (!resolved_ple.empty()) {
            host_out->ple_gguf = std::make_unique<vegajet::GgufFile>();
            if (!host_out->ple_gguf->open(resolved_ple)) vjhsa::die("open PLE gguf: " + host_out->ple_gguf->error());
            const auto* tp = host_out->ple_gguf->tensor("per_layer_token_embd.weight");
            if (!tp) vjhsa::die("per_layer_token_embd.weight missing in " + resolved_ple);
            if (!native_ple_format(tp->type) || tp->n_dims != 2 || tp->ne[0] != 128u || !tp->ne[1])
                vjhsa::die("unsupported PLE table: expected native Q8_0 or BF16 rows of 128 values");
            if (mults.size() < 3 || offs.size() < 16 || vocs.size() < 16)
                vjhsa::die("unsupported PLE layout: expected 3 multipliers and 16 head ranges");
            for (size_t i = 0; i < 16; ++i)
                if (!native_ple_range(tp->ne[1], offs[i], vocs[i])) vjhsa::die("PLE head range is outside the mapped table");
            host_out->ple_mmap_ptr = host_out->ple_gguf->tensor_data(*tp);
            host_out->has_ple = true;
            host_out->ple_is_q8_0 = (tp->type == uint32_t(vegajet::GgmlType::Q8_0));
        }
    }

    // Helper: read F32 / F16 vector (optional V-head tiled->grouped permutation)
    // Tiled->grouped mapping: grouped head h (0..31) comes from tiled head (h / 2) + (h % 2) * 16!
    auto tiled_head = [](uint32_t h_grp) -> uint32_t { return (h_grp >> 1) + ((h_grp & 1u) << 4); };

    auto load_f32_vec = [&](const std::string& name, uint32_t off = 0, uint32_t count = 0) -> std::vector<float> {
        vegajet::GgufFile* f = nullptr;
        const auto* t = find_tensor(name, f);
        const uint8_t* p = f->tensor_data(*t);
        const size_t n_all = t->n_elems();
        const uint32_t n = count ? count : uint32_t(n_all);
        std::vector<float> out(n);
        if (t->type == uint32_t(vegajet::GgmlType::F32)) {
            std::memcpy(out.data(), reinterpret_cast<const float*>(p) + off, n * 4u);
        } else if (t->type == uint32_t(vegajet::GgmlType::F16)) {
            const uint16_t* h = reinterpret_cast<const uint16_t*>(p) + off;
            for (uint32_t i = 0; i < n; ++i) out[i] = f16_to_f32(h[i]);
        } else {
            vjhsa::die("unexpected float vec type for " + name);
        }
        f->release(p, t->n_bytes());
        return out;
    };

    // Parallel helper (max 8 threads per UPDATE 9) for fast lossless repacking!
    auto par_for = [](size_t n, auto&& fn) {
        const size_t nt = std::min<size_t>(8u, n);
        if (nt <= 1u || n < 64u) { fn(0u, n); return; }
        std::vector<std::thread> ths;
        ths.reserve(nt);
        for (size_t t = 0; t < nt; ++t) {
            const size_t b = (n * t) / nt;
            const size_t e = (n * (t + 1u)) / nt;
            ths.emplace_back([&, b, e] { fn(b, e); });
        }
        for (auto& th : ths) th.join();
    };

    // Lossless repacker for any 2D matrix slice [r0..r0+nr, c0..c0+nc] (optional custom row list!)
    auto load_mat_rows = [&](const std::string& name, const std::vector<uint32_t>& row_ids,
                             uint32_t c0, uint32_t nc) -> DevMat {
        vegajet::GgufFile* f = nullptr;
        const auto* t = find_tensor(name, f);
        const uint32_t K = uint32_t(t->ne[0]);
        const uint32_t nr = uint32_t(row_ids.size());
        const uint8_t* p = f->tensor_data(*t);
        DevMat d{};
        d.rows = nr;
        d.cols = nc;

        if (t->type == uint32_t(vegajet::GgmlType::Q8_0)) {
            d.fmt = kWFmtQ8;
            const size_t src_rb = (K / 32u) * 34u;
            std::vector<uint8_t> wq(size_t(nr) * nc);
            std::vector<uint16_t> wd(size_t(nr) * (nc / 32u));
            par_for(nr, [&](size_t b, size_t e) {
                std::vector<uint8_t> tmp_q(K);
                std::vector<uint16_t> tmp_d(K / 32u);
                for (size_t i = b; i < e; ++i) {
                    repack_row_q8_0(p + size_t(row_ids[i]) * src_rb, K, tmp_q.data(), tmp_d.data());
                    std::memcpy(wq.data() + i * nc, tmp_q.data() + c0, nc);
                    std::memcpy(wd.data() + i * (nc / 32u), tmp_d.data() + (c0 / 32u), (nc / 32u) * 2u);
                }
            });
            d.wq = upload_buf(q, wq.data(), wq.size(), rw.vram_bytes);
            d.wd = upload_buf(q, wd.data(), wd.size() * 2u, rw.vram_bytes);
        } else if (t->type == uint32_t(vegajet::GgmlType::Q4_K)) {
            d.fmt = kWFmtQ4K;
            const size_t src_rb = (K / 256u) * 144u;
            std::vector<uint8_t> wq(size_t(nr) * (nc / 2u));
            std::vector<uint32_t> wd(size_t(nr) * (nc / 32u));
            par_for(nr, [&](size_t b, size_t e) {
                std::vector<uint8_t> tmp_q(K / 2u);
                std::vector<uint32_t> tmp_d(K / 32u);
                for (size_t i = b; i < e; ++i) {
                    repack_row_q4_k(p + size_t(row_ids[i]) * src_rb, K, tmp_q.data(), tmp_d.data());
                    std::memcpy(wq.data() + i * (nc / 2u), tmp_q.data() + (c0 / 2u), nc / 2u);
                    std::memcpy(wd.data() + i * (nc / 32u), tmp_d.data() + (c0 / 32u), (nc / 32u) * 4u);
                }
            });
            d.wq = upload_buf(q, wq.data(), wq.size(), rw.vram_bytes);
            d.wd = upload_buf(q, wd.data(), wd.size() * 4u, rw.vram_bytes);
        } else if (t->type == uint32_t(vegajet::GgmlType::Q5_K)) {
            d.fmt = kWFmtQ5K;
            const size_t src_rb = (K / 256u) * 176u;
            std::vector<uint8_t> wq(size_t(nr) * (nc / 2u));
            std::vector<uint32_t> wh(size_t(nr) * (nc / 32u)), wd(size_t(nr) * (nc / 32u));
            par_for(nr, [&](size_t b, size_t e) {
                std::vector<uint8_t> tmp_q(K / 2u);
                std::vector<uint32_t> tmp_h(K / 32u), tmp_d(K / 32u);
                for (size_t i = b; i < e; ++i) {
                    repack_row_q5_k(p + size_t(row_ids[i]) * src_rb, K, tmp_q.data(), tmp_h.data(), tmp_d.data());
                    std::memcpy(wq.data() + i * (nc / 2u), tmp_q.data() + (c0 / 2u), nc / 2u);
                    std::memcpy(wh.data() + i * (nc / 32u), tmp_h.data() + (c0 / 32u), (nc / 32u) * 4u);
                    std::memcpy(wd.data() + i * (nc / 32u), tmp_d.data() + (c0 / 32u), (nc / 32u) * 4u);
                }
            });
            d.wq = upload_buf(q, wq.data(), wq.size(), rw.vram_bytes);
            d.wh = upload_buf(q, wh.data(), wh.size() * 4u, rw.vram_bytes);
            d.wd = upload_buf(q, wd.data(), wd.size() * 4u, rw.vram_bytes);
        } else if (t->type == uint32_t(vegajet::GgmlType::Q6_K)) {
            d.fmt = kWFmtQ6K;
            const size_t src_rb = (K / 256u) * 210u;
            std::vector<uint8_t> wq(size_t(nr) * (nc / 2u));
            std::vector<uint32_t> wh(size_t(nr) * (nc / 16u)), wd(size_t(nr) * (nc / 32u));
            par_for(nr, [&](size_t b, size_t e) {
                std::vector<uint8_t> tmp_q(K / 2u);
                std::vector<uint32_t> tmp_h(K / 16u), tmp_d(K / 32u);
                for (size_t i = b; i < e; ++i) {
                    repack_row_q6_k(p + size_t(row_ids[i]) * src_rb, K, tmp_q.data(), tmp_h.data(), tmp_d.data());
                    std::memcpy(wq.data() + i * (nc / 2u), tmp_q.data() + (c0 / 2u), nc / 2u);
                    std::memcpy(wh.data() + i * (nc / 16u), tmp_h.data() + (c0 / 16u), (nc / 16u) * 4u);
                    std::memcpy(wd.data() + i * (nc / 32u), tmp_d.data() + (c0 / 32u), (nc / 32u) * 4u);
                }
            });
            d.wq = upload_buf(q, wq.data(), wq.size(), rw.vram_bytes);
            d.wh = upload_buf(q, wh.data(), wh.size() * 4u, rw.vram_bytes);
            d.wd = upload_buf(q, wd.data(), wd.size() * 4u, rw.vram_bytes);
        } else if (t->type == uint32_t(vegajet::GgmlType::BF16)) {
            d.fmt = kWFmtBF16;
            std::vector<uint16_t> wb(size_t(nr) * nc);
            const uint16_t* src16 = reinterpret_cast<const uint16_t*>(p);
            for (uint32_t i = 0; i < nr; ++i) std::memcpy(wb.data() + size_t(i) * nc, src16 + size_t(row_ids[i]) * K + c0, nc * 2u);
            d.wq = upload_buf(q, wb.data(), wb.size() * 2u, rw.vram_bytes);
        } else {
            vjhsa::die("unsupported GGUF matrix type " + std::to_string(t->type) + " for " + name);
        }
        f->release(p, t->n_bytes());
        return d;
    };

    auto range_rows = [](uint32_t r0, uint32_t nr) {
        std::vector<uint32_t> v(nr);
        for (uint32_t i = 0; i < nr; ++i) v[i] = r0 + i;
        return v;
    };

    auto load_hc = [&](const std::string& pfx, bool has_inj) {
        DevHc dh{};
        dh.has_inject = has_inj;
        auto nv = load_f32_vec(pfx + "norm.weight");
        dh.norm = upload_buf(q, nv.data(), nv.size() * 4u, rw.vram_bytes);
        const std::string dname = has_inj ? (pfx + "down_inject.weight") : (pfx + "down.weight");
        dh.down_inject = load_mat_rows(dname, range_rows(0, has_inj ? 260u : 256u), 0, kHcDim);
        dh.up = load_mat_rows(pfx + "up.weight", range_rows(0, kHcDim), 0, kHcLr);
        if (dh.up.fmt == kWFmtQ8 && std::getenv("VJ_Q4_HC_STRIPE1") &&
            !std::getenv("VJ_Q4_OLD_HC1") && !std::getenv("VJ_Q4_OLD_GATE1")) {
            auto rows = range_rows(0, kHcDim);
            for (auto& i : rows) i = (i % kHc) * kD + i / kHc;
            dh.stripe = load_mat_rows(pfx + "up.weight", rows, 0, kHcLr);
        }
        return dh;
    };

    auto load_layer = [&](uint32_t il, bool is_full) {
        DevLayer dl{};
        dl.is_full = is_full;
        const std::string b = "blk." + std::to_string(il) + ".";
        dl.hc_attn = load_hc(b + "hc_attn_", true);
        dl.hc_ffn = load_hc(b + "hc_ffn_", true);

        if (!is_full) {
            // Linear attention: permute tiled V heads -> grouped V heads on load!
            std::vector<uint32_t> qkv_rows, z_rows, a_rows, b_rows;
            // Q [0..2048), K [2048..4096), V [4096..8192), Z [8192..12288)
            for (uint32_t h = 0; h < sh.lin_qk; ++h)
                for (uint32_t d = 0; d < 128u; ++d) qkv_rows.push_back((sh.lin_qk0 + h) * 128u + d);
            for (uint32_t h = 0; h < sh.lin_qk; ++h)
                for (uint32_t d = 0; d < 128u; ++d) qkv_rows.push_back(2048u + (sh.lin_qk0 + h) * 128u + d);
            for (uint32_t h = 0; h < sh.lin_v; ++h) {
                const uint32_t ht = tiled_head(sh.lin_v0 + h);
                for (uint32_t d = 0; d < 128u; ++d) qkv_rows.push_back(4096u + ht * 128u + d);
                for (uint32_t d = 0; d < 128u; ++d) z_rows.push_back(8192u + ht * 128u + d);
                b_rows.push_back(ht);
                a_rows.push_back(32u + ht);
            }
            dl.lin_qkv = load_mat_rows(b + "attn_qkv_gate.weight", qkv_rows, 0, kD);
            dl.lin_z = load_mat_rows(b + "attn_qkv_gate.weight", z_rows, 0, kD);
            dl.lin_b = load_mat_rows(b + "ssm_beta_alpha.weight", b_rows, 0, kD);
            dl.lin_a = load_mat_rows(b + "ssm_beta_alpha.weight", a_rows, 0, kD);

            auto cw_all = load_f32_vec(b + "ssm_conv1d.weight");
            std::vector<float> cw_loc(qkv_rows.size() * 4u);
            for (size_t i = 0; i < qkv_rows.size(); ++i)
                std::memcpy(cw_loc.data() + i * 4u, cw_all.data() + size_t(qkv_rows[i]) * 4u, 16u);
            dl.lin_conv_w = upload_buf(q, cw_loc.data(), cw_loc.size() * 4u, rw.vram_bytes);

            auto dt_all = load_f32_vec(b + "ssm_dt.bias");
            auto sa_all = load_f32_vec(b + "ssm_a");
            std::vector<float> dt_loc(sh.lin_v), sa_loc(sh.lin_v);
            for (uint32_t h = 0; h < sh.lin_v; ++h) {
                const uint32_t ht = tiled_head(sh.lin_v0 + h);
                dt_loc[h] = dt_all[ht];
                sa_loc[h] = sa_all[ht];
            }
            dl.lin_dt_bias = upload_buf(q, dt_loc.data(), sh.lin_v * 4u, rw.vram_bytes);
            dl.lin_ssm_a = upload_buf(q, sa_loc.data(), sh.lin_v * 4u, rw.vram_bytes);
            auto sn = load_f32_vec(b + "ssm_norm.weight");
            dl.lin_norm = upload_buf(q, sn.data(), 128u * 4u, rw.vram_bytes);

            // ssm_out [4096, 2048] Q8_0: permute input columns (32 heads of 128) tiled -> grouped and slice local sh.lin_v!
            vegajet::GgufFile* fo = nullptr;
            const auto* to = find_tensor(b + "ssm_out.weight", fo);
            const uint8_t* po = fo->tensor_data(*to);
            const uint32_t vn = sh.lin_v * 128u;
            std::vector<uint8_t> oq(size_t(kD) * vn), tmp_q(4096u);
            std::vector<uint16_t> od(size_t(kD) * (vn / 32u)), tmp_d(128u);
            for (uint32_t r = 0; r < kD; ++r) {
                repack_row_q8_0(po + size_t(r) * (4096u / 32u) * 34u, 4096u, tmp_q.data(), tmp_d.data());
                for (uint32_t h = 0; h < sh.lin_v; ++h) {
                    const uint32_t ht = tiled_head(sh.lin_v0 + h);
                    std::memcpy(oq.data() + size_t(r) * vn + h * 128u, tmp_q.data() + ht * 128u, 128u);
                    std::memcpy(od.data() + size_t(r) * (vn / 32u) + h * 4u, tmp_d.data() + ht * 4u, 8u);
                }
            }
            fo->release(po, to->n_bytes());
            dl.lin_out = {upload_buf(q, oq.data(), oq.size(), rw.vram_bytes), 0, upload_buf(q, od.data(), od.size() * 2u, rw.vram_bytes), kD, vn, kWFmtQ8};
        } else if (!sh.full_q) {  // no attention here: a small zero matrix keeps this card's part of the exchange at zero
            const std::vector<uint8_t> zq(size_t(kD) * 256u, 0); const std::vector<uint16_t> zd(size_t(kD) * 8u, 0);
            dl.full_o = {upload_buf(q, zq.data(), zq.size(), rw.vram_bytes), 0, upload_buf(q, zd.data(), zd.size() * 2u, rw.vram_bytes), kD, 256u, kWFmtQ8};
            if (scan_split()) {
                dl.idx_q = load_mat_rows(b + "indexer.q_proj.weight", range_rows(0, 512u), 0, kD);
                dl.idx_k = load_mat_rows(b + "indexer.k_proj.weight", range_rows(0, 128u), 0, kD);
                auto iqn = load_f32_vec(b + "indexer.q_norm.weight"), ikn = load_f32_vec(b + "indexer.k_norm.weight");
                dl.idx_q_norm = upload_buf(q, iqn.data(), 128u * 4u, rw.vram_bytes);
                dl.idx_k_norm = upload_buf(q, ikn.data(), 128u * 4u, rw.vram_bytes);
            }
            if (heads_provisioned() && il < cfg_out.n_layers) {  // not the draft layer
                for (uint32_t h = 0; h < 2u; ++h) {
                    dl.mid[h].q_gate = load_mat_rows(b + "attn_q.weight", range_rows(h * 8u * 512u, 8u * 512u), 0, kD);
                    dl.mid[h].k = load_mat_rows(b + "attn_k.weight", range_rows(h * 256u, 256u), 0, kD);
                    dl.mid[h].v = load_mat_rows(b + "attn_v.weight", range_rows(h * 256u, 256u), 0, kD);
                    dl.mid[h].o = load_mat_rows(b + "attn_output.weight", range_rows(0, kD), h * 8u * 256u, 8u * 256u);
                }
                auto qn = load_f32_vec(b + "attn_q_norm.weight"), kn = load_f32_vec(b + "attn_k_norm.weight");
                dl.full_q_norm = upload_buf(q, qn.data(), 256u * 4u, rw.vram_bytes);
                dl.full_k_norm = upload_buf(q, kn.data(), 256u * 4u, rw.vram_bytes);
            }
        } else {
            dl.full_q_gate = load_mat_rows(b + "attn_q.weight", range_rows(sh.full_q0 * 512u, sh.full_q * 512u), 0, kD);
            dl.full_k = load_mat_rows(b + "attn_k.weight", range_rows(sh.kv0 * 256u, sh.kv * 256u), 0, kD);
            dl.full_v = load_mat_rows(b + "attn_v.weight", range_rows(sh.kv0 * 256u, sh.kv * 256u), 0, kD);
            dl.full_o = load_mat_rows(b + "attn_output.weight", range_rows(0, kD), sh.full_q0 * 256u, sh.full_q * 256u);
            auto qn = load_f32_vec(b + "attn_q_norm.weight");
            auto kn = load_f32_vec(b + "attn_k_norm.weight");
            dl.full_q_norm = upload_buf(q, qn.data(), 256u * 4u, rw.vram_bytes);
            dl.full_k_norm = upload_buf(q, kn.data(), 256u * 4u, rw.vram_bytes);
            dl.idx_q = load_mat_rows(b + "indexer.q_proj.weight", range_rows(0, 512u), 0, kD);
            dl.idx_k = load_mat_rows(b + "indexer.k_proj.weight", range_rows(0, 128u), 0, kD);
            auto iqn = load_f32_vec(b + "indexer.q_norm.weight");
            auto ikn = load_f32_vec(b + "indexer.k_norm.weight");
            dl.idx_q_norm = upload_buf(q, iqn.data(), 128u * 4u, rw.vram_bytes);
            dl.idx_k_norm = upload_buf(q, ikn.data(), 128u * 4u, rw.vram_bytes);
        }

        // Router (F32 in UD-Q4_K_XL!) & shared gate (F32)
        auto rv = load_f32_vec(b + "ffn_gate_inp.weight");
        dl.router = upload_buf(q, rv.data(), rv.size() * 4u, rw.vram_bytes);
        dl.router_is_f32 = true;
        auto sg = load_f32_vec(b + "ffn_gate_inp_shexp.weight");
        dl.sh_gate_w = upload_buf(q, sg.data(), kD * 4u, rw.vram_bytes);

        // Experts gate_exps + up_exps -> merged [256, 2*ff_local, 2048] (Q4_K or Q5_K)
        {
            vegajet::GgufFile *fg = nullptr, *fu = nullptr;
            const auto* tg = find_tensor(b + "ffn_gate_exps.weight", fg);
            const auto* tu = find_tensor(b + "ffn_up_exps.weight", fu);
            const auto shape_ok = [&](const GgufTensorInfo& t) {
                return t.n_dims == 3 && t.ne[0] == kD && t.ne[1] == kFfExp && t.ne[2] == cfg_out.n_experts;
            };
            if (!native_gate_up(tg->type, tu->type) || !shape_ok(*tg) || !shape_ok(*tu))
                vjhsa::die(b + "gate/up experts: expected matching Q4_K or Q5_K tensors with native shape");
            const bool is_q5 = (tg->type == uint32_t(vegajet::GgmlType::Q5_K));
            const size_t src_rb = (kD / 256u) * (is_q5 ? 176u : 144u);
            const uint8_t* pg = fg->tensor_data(*tg);
            const uint8_t* pu = fu->tensor_data(*tu);
            const size_t n_rows_all = size_t(cfg_out.n_experts) * 2u * sh.ff;
            std::vector<uint8_t> wq(n_rows_all * 1024u);
            std::vector<uint32_t> wh(is_q5 ? n_rows_all * 64u : 0u), wd(n_rows_all * 64u);
            par_for(cfg_out.n_experts, [&](size_t eb, size_t ee) {
                for (size_t e = eb; e < ee; ++e) {
                    for (uint32_t i = 0; i < sh.ff; ++i) {
                        const size_t sg_r = e * kFfExp + sh.ff0 + i;
                        const size_t dg_r = e * 2u * sh.ff + i;
                        const size_t du_r = dg_r + sh.ff;
                        if (is_q5) {
                            repack_row_q5_k(pg + sg_r * src_rb, kD, wq.data() + dg_r * 1024u, wh.data() + dg_r * 64u, wd.data() + dg_r * 64u);
                            repack_row_q5_k(pu + sg_r * src_rb, kD, wq.data() + du_r * 1024u, wh.data() + du_r * 64u, wd.data() + du_r * 64u);
                        } else {
                            repack_row_q4_k(pg + sg_r * src_rb, kD, wq.data() + dg_r * 1024u, wd.data() + dg_r * 64u);
                            repack_row_q4_k(pu + sg_r * src_rb, kD, wq.data() + du_r * 1024u, wd.data() + du_r * 64u);
                        }
                    }
                }
            });
            fg->release(pg, tg->n_bytes());
            fu->release(pu, tu->n_bytes());
            dl.exp_gate_up = {upload_buf(q, wq.data(), wq.size(), rw.vram_bytes),
                              is_q5 ? upload_buf(q, wh.data(), wh.size() * 4u, rw.vram_bytes) : 0,
                              upload_buf(q, wd.data(), wd.size() * 4u, rw.vram_bytes),
                              2u * sh.ff, kD, is_q5 ? kWFmtQ5K : kWFmtQ4K};
        }
        // Experts down_exps [256, 2048, ff_local] (Q5_K or Q6_K)
        {
            vegajet::GgufFile* fd = nullptr;
            const auto* td = find_tensor(b + "ffn_down_exps.weight", fd);
            if (!native_down(td->type) || td->n_dims != 3 || td->ne[0] != kFfExp || td->ne[1] != kD || td->ne[2] != cfg_out.n_experts)
                vjhsa::die(b + "down experts: expected native Q5_K or Q6_K tensor with matching shape");
            const bool is_q6 = (td->type == uint32_t(vegajet::GgmlType::Q6_K));
            const size_t src_rb = (kFfExp / 256u) * (is_q6 ? 210u : 176u);
            const uint8_t* pd = fd->tensor_data(*td);
            const size_t n_rows_all = size_t(cfg_out.n_experts) * kD;
            const uint32_t ng = sh.ff / 32u;
            const uint32_t h_per_row = is_q6 ? (sh.ff / 16u) : ng;
            std::vector<uint8_t> wq(n_rows_all * (sh.ff / 2u));
            std::vector<uint32_t> wh(n_rows_all * h_per_row), wd(n_rows_all * ng);
            par_for(n_rows_all, [&](size_t rb, size_t re) {
                std::vector<uint8_t> tmp_q(kFfExp / 2u);
                std::vector<uint32_t> tmp_h(is_q6 ? (kFfExp / 16u) : (kFfExp / 32u)), tmp_d(kFfExp / 32u);
                for (size_t r = rb; r < re; ++r) {
                    if (is_q6) {
                        repack_row_q6_k(pd + r * src_rb, kFfExp, tmp_q.data(), tmp_h.data(), tmp_d.data());
                        std::memcpy(wq.data() + r * (sh.ff / 2u), tmp_q.data() + (sh.ff0 / 2u), sh.ff / 2u);
                        std::memcpy(wh.data() + r * h_per_row, tmp_h.data() + (sh.ff0 / 16u), h_per_row * 4u);
                        std::memcpy(wd.data() + r * ng, tmp_d.data() + (sh.ff0 / 32u), ng * 4u);
                    } else {
                        repack_row_q5_k(pd + r * src_rb, kFfExp, tmp_q.data(), tmp_h.data(), tmp_d.data());
                        std::memcpy(wq.data() + r * (sh.ff / 2u), tmp_q.data() + (sh.ff0 / 2u), sh.ff / 2u);
                        std::memcpy(wh.data() + r * h_per_row, tmp_h.data() + (sh.ff0 / 32u), h_per_row * 4u);
                        std::memcpy(wd.data() + r * ng, tmp_d.data() + (sh.ff0 / 32u), ng * 4u);
                    }
                }
            });
            fd->release(pd, td->n_bytes());
            dl.exp_down = {upload_buf(q, wq.data(), wq.size(), rw.vram_bytes),
                           upload_buf(q, wh.data(), wh.size() * 4u, rw.vram_bytes),
                           upload_buf(q, wd.data(), wd.size() * 4u, rw.vram_bytes),
                           kD, sh.ff, is_q6 ? kWFmtQ6K : kWFmtQ5K};
        }
        // Shared expert gate + up merged [2*ff_local, 2048] (Q8_0 or Q5_K) and down [2048, ff_local]
        {
            auto sg_m = load_mat_rows(b + "ffn_gate_shexp.weight", range_rows(sh.ff0, sh.ff), 0, kD);
            auto su_m = load_mat_rows(b + "ffn_up_shexp.weight", range_rows(sh.ff0, sh.ff), 0, kD);
            // Concatenate gate + up into one contiguous buffer for moe_up kernel!
            const bool is_q5 = (sg_m.fmt == kWFmtQ5K);
            const size_t q1 = size_t(sh.ff) * (is_q5 ? 1024u : 2048u);
            const size_t d1 = size_t(sh.ff) * (is_q5 ? 256u : 128u);
            void* wq_cat = q.alloc(2u * q1);
            q.sys->copy(wq_cat, reinterpret_cast<void*>(sg_m.wq), q1);
            q.sys->copy(static_cast<uint8_t*>(wq_cat) + q1, reinterpret_cast<void*>(su_m.wq), q1);
            void* wd_cat = q.alloc(2u * d1);
            q.sys->copy(wd_cat, reinterpret_cast<void*>(sg_m.wd), d1);
            q.sys->copy(static_cast<uint8_t*>(wd_cat) + d1, reinterpret_cast<void*>(su_m.wd), d1);
            uint64_t wh_cat_u = 0;
            if (is_q5) {
                const size_t h1 = size_t(sh.ff) * 256u;
                void* wh_cat = q.alloc(2u * h1);
                q.sys->copy(wh_cat, reinterpret_cast<void*>(sg_m.wh), h1);
                q.sys->copy(static_cast<uint8_t*>(wh_cat) + h1, reinterpret_cast<void*>(su_m.wh), h1);
                wh_cat_u = reinterpret_cast<uint64_t>(wh_cat);
            }
            dl.sh_gate_up = {reinterpret_cast<uint64_t>(wq_cat), wh_cat_u, reinterpret_cast<uint64_t>(wd_cat),
                             2u * sh.ff, kD, sg_m.fmt};
            dl.sh_down = load_mat_rows(b + "ffn_down_shexp.weight", range_rows(0, kD), sh.ff0, sh.ff);
        }
        return dl;
    };

    rw.layers.reserve(cfg_out.n_layers);
    for (uint32_t il = 0; il < cfg_out.n_layers; ++il) rw.layers.push_back(load_layer(il, cfg_out.is_full(il)));

    // PLE projections (layer 1)
    if (cfg_out.has_ple) {
        const std::string p = "blk.1.";
        rw.ple.key_proj = load_mat_rows(p + "ple_key.weight", range_rows(0, kHcDim), 0, kD);
        rw.ple.value_proj = load_mat_rows(p + "ple_value.weight", range_rows(0, kD), 0, kD);
        auto nk = load_f32_vec(p + "ple_norm_key.weight");
        auto nq = load_f32_vec(p + "ple_norm_query.weight");
        auto nc = load_f32_vec(p + "ple_norm_conv.weight");
        auto cw = load_f32_vec(p + "ple_conv1d.weight");
        rw.ple.norm_key = upload_buf(q, nk.data(), kHcDim * 4u, rw.vram_bytes);
        rw.ple.norm_query = upload_buf(q, nq.data(), kHcDim * 4u, rw.vram_bytes);
        rw.ple.norm_conv = upload_buf(q, nc.data(), kHcDim * 4u, rw.vram_bytes);
        rw.ple.conv_w = upload_buf(q, cw.data(), kHcDim * 16u, rw.vram_bytes);
    }

    rw.hc_head = load_hc("output_hc_", false);
    rw.lm_head = load_mat_rows("output.weight", range_rows(sh.voc0, sh.voc), 0, kD);
    const uint32_t limit = draft_vocab_limit(std::getenv("VJ_Q4_DRAFT_VOCAB"));
    if (!limit) vjhsa::die("VJ_Q4_DRAFT_VOCAB must be 1..248320");
    if (cfg_out.vocab == kVocab && rw.lm_head.fmt == kWFmtQ6K && !std::getenv("VJ_Q4_OLD_DRAFT_VOCAB")) {
        rw.draft_ids = draft_head_rows(rank, ranks, limit);
        if (!rw.draft_ids.empty()) rw.draft_head = load_mat_rows("output.weight", rw.draft_ids, 0, kD);
    }

    // MTP block (blk.40)
    {
        const uint32_t mtp_il = cfg_out.n_layers;
        const std::string nb = "blk." + std::to_string(mtp_il) + ".nextn.";
        auto en = load_f32_vec(nb + "enorm.weight");
        auto hn = load_f32_vec(nb + "hnorm.weight");
        rw.mtp.enorm = upload_buf(q, en.data(), kD * 4u, rw.vram_bytes);
        rw.mtp.hnorm = upload_buf(q, hn.data(), kHcDim * 4u, rw.vram_bytes);
        rw.mtp.fc_embedding = load_mat_rows(nb + "eh_proj.weight", range_rows(0, kD), 0, kD);
        rw.mtp.fc_hidden = load_mat_rows(nb + "eh_proj.weight", range_rows(0, kD), kD, kD);
        rw.mtp.layer = load_layer(mtp_il, true);
        rw.mtp.hc_head = load_hc(nb + "hc_head_", false);
    }
}

}  // namespace vegajet::q4

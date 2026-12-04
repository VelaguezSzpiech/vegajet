// SPDX-License-Identifier: AGPL-3.0-only
// Qwen4Exp (Qwen4-35B-A3B) CPU reference forward pass.
//
// Token-at-a-time and exact for the recurrent layers; computes straight from the mmapped GGUF rows (F32 / F16 /
// BF16 / Q8_0 dequantised per row), so a 35B model needs no F32 copy. The math follows llama.cpp
// src/models/qwen4exp.cpp op for op: hyper-connection mixers, gated DeltaNet linear attention, QSA sparse attention
// with its pooled-key indexer, the PLE n-gram hash embedding, MoE with a gated shared expert, and the MTP block.
// It is the parity oracle for the gfx906 port, not a fast path.
#pragma once

#include "core/gguf_reader.hpp"

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace vegajet::qwen4exp {

// ---- small ops, exposed for unit tests -------------------------------------------------------------------------
namespace refops {
float bf16_to_f32(uint16_t v);
float f16_to_f32(uint16_t v);
uint16_t f32_to_f16(float v);
float silu(float x);
float sigmoid(float x);
float softplus(float x);
// y[n] = x[n] / sqrt(mean(x^2) + eps) * (w ? w[i] : 1)
void rms_norm(const float* x, float* y, int n, float eps, const float* w);
// gated-DeltaNet q/k normalisation: x / sqrt(sum(x^2) + eps)
void l2_norm(float* x, int n, float eps);
// NEOX rotation of the first n_rot dims of a head (IMRoPE with all position components equal, i.e. text tokens)
void rope_neox(float* x, int n_rot, int64_t pos, float freq_base);
// one gated-DeltaNet step on a [d, d] state stored transposed (s[j*d + i] = S[i][j]), as ggml's CPU op
void gdn_step(float* s, const float* q, const float* k, const float* v, float g, float beta, float* out, int d);
// PLE n-gram rows for one position; ctx[0] = the token, ctx[s] = predecessor s back (already EOS-cut)
void ple_rows(const int64_t* ctx, int n_gram, int heads_per_ngram, const uint64_t* mult,
              const uint32_t* offsets, const uint32_t* vocab, int32_t* rows_out);
// walk back from position i: predecessors before the start or at/before an EOS read as EOS
void ple_context(const int32_t* toks, int64_t i, int n_gram, int64_t eos, int64_t* ctx_out);
} // namespace refops

struct RefHparams {
    int n_layer = 0;        // trunk layers (block_count - nextn)
    int n_layer_all = 0;    // incl. MTP block
    int n_embd = 0, n_head = 0, n_head_kv = 0, head_dim = 0, n_vocab = 0;
    int n_expert = 0, n_expert_used = 0, n_ff_exp = 0, n_ff_shexp = 0;
    int hc = 0, hc_lr = 0;
    int ssm_conv = 0, ssm_state = 0, ssm_groups = 0, ssm_dt_rank = 0, ssm_inner = 0;
    int n_rot = 0;
    float rope_base = 10000.f, eps = 1e-6f;
    int idx_heads = 0, idx_dim = 0, idx_top_k = 0, kpool = 0;
    std::vector<int> compress;     // per layer
    std::vector<bool> recurrent;   // per layer
    // PLE
    int ple_layer = -1, ple_ngram = 0, ple_heads_per = 0, ple_heads = 0, ple_dim = 0, ple_conv = 0;
    int64_t ple_eos = 0;
    std::vector<uint64_t> ple_mult;
    std::vector<uint32_t> ple_off, ple_vocab;
};

struct TensorView {  // a GGUF tensor as rows of ne0 elements, straight from the mmap
    const uint8_t* data = nullptr;
    uint32_t type = 0;
    int64_t ne0 = 0, rows = 0;
    uint64_t row_bytes = 0;
};

struct RefOptions {
    int threads = 0;          // 0 = hardware_concurrency
    bool kv_f16 = true;       // round cached K/V to f16 like llama.cpp's default cache
    bool load_mtp = true;
    bool emulate_ggml_cpu = false;  // round activations like ggml's CPU matmul (parity vs llama.cpp CPU)
    // Mirror the gfx906 DP4A path: every Q8_0 / BF16 / F16 matrix is used as q8 blocks (BF16 / F16 rows requantized
    // with requant_q8_block) against q8-quantized activations; F32 matrices stay exact. Attention math is unchanged.
    bool gpu_q8 = false;
};

// ggml quantize_row_q8_0_ref for one block of 32: d = amax / 127 (stored as f16), q = round(x / d). Shared by the
// CPU reference (gpu_q8) and the gfx906 loader (BF16 / F16 weight requant) so both see identical weights.
void requant_q8_block(const float* x32, int8_t* q32, uint16_t* d_f16);
float f16_bits_to_f32(uint16_t h);

class Qwen4ExpRef {
public:
    Qwen4ExpRef();
    ~Qwen4ExpRef();
    Qwen4ExpRef(const Qwen4ExpRef&) = delete;
    Qwen4ExpRef& operator=(const Qwen4ExpRef&) = delete;

    // path = first split (…-00001-of-0000N.GGUF) or a single file; further splits are opened automatically.
    bool open(const std::string& path, const RefOptions& opt = {});
    const std::string& error() const { return err_; }
    const RefHparams& hparams() const { return hp_; }

    void reset();                                          // new sequence
    // Feed one token at the next position; returns the logits [n_vocab].
    const std::vector<float>& step(int32_t token);
    int64_t n_past() const;

    // MTP: draft logits for the token after `next_token`, from the trunk residual of the last step.
    // The MTP block keeps its own KV cache (positions follow the trunk).
    const std::vector<float>& mtp_step(int32_t next_token);
    bool has_mtp() const;

    // Shared with the gfx906 runner (models/qwen4exp/qwen4exp_gpu.cpp), which uploads from these views and keeps the
    // token embedding and the PLE table in host RAM.
    bool tensor_view(const std::string& name, TensorView& out) const;
    void embed(int32_t token, float* out) const;                                   // [n_embd]
    void ple_embedding(const int32_t* toks, int64_t pos, float* out) const;       // [ple_heads * ple_dim]

private:
    struct Impl;
    std::unique_ptr<Impl> d_;
    RefHparams hp_;
    std::string err_;
};

} // namespace vegajet::qwen4exp

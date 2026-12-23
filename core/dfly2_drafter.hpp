// DFly2-B6 block drafter for Hy4-Flash (HuggingFace HY4DFlyDraftModel, tencent/hy4-flash-DFly2-B6).
//
// A block is [anchor a @ p, MASK @ p+1 .. p+5]; slots 1..5 predict the tokens at p+1..p+5 (sample_from_anchor=false).
// The drafter keeps no KV cache and runs no indexer: draft layer l reads the target's MLA latent cache of layer
// kv_layers[l] = 33/37/41 (blk.L.latent_cache [ctx][512] FP16 after attn_kv_a_norm, blk.L.rot_key_cache [ctx][64] FP16
// after RoPE) at rows 0..p-1, which is the target's own top-2048 selection whenever ctx <= the plan's max_ctx (the
// Hy4 lowering attends every row up to that bound). The only new target output is h_nextn = output_norm(hc_head(.))
// of row p-1 (the "!hnx" value of the head launch, emitted only with VJ_DFLY2 set).
//
// Math reference (verified on CPU against real Hy4 target captures, tau 4.2 on 3 prompts):
// genesis-v2/opus-ab-dfly2-b6-drafter/dfly2_ref.py
//   stage 1 : x0 = e(a) + gate * eh_proj([rms(e(a))*enorm ; rms(h)*hnorm]), x_i = e(MASK) (i = 1..5);
//             3 layers = a target sparse layer without hyper-connections (gated MLA + sink + sandwich norms,
//             latent MoE 128 x top-3), keys = target cache rows 0..p-1 + the 6 block rows (bidirectional)
//   stage 2 : hidden correction AFTER the layers, sequential for i = 1..5:
//             he_j = [rms(x_j)*hidden_norm ; rms(e(t_j))*embed_norm], t_j = token at p+j-1 (t_0 = token p-1, t_1 = a,
//             t_j = draft_{j-1}); corr_i = SwiGLU(he_i) + o_proj(ctx_attn_i + sigmoid(block_gate(he_i) + bias[:, i]) *
//             prefix_attn_i(keys kv_in(he_j), j <= i)); draft_i = argmax(output(rms(x_i + corr_i) * model.norm))
#pragma once

#include <array>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace vegajet::vmengine {
class Backend;
struct BatchDispatch;
}  // namespace vegajet::vmengine

namespace vegajet::dfly2 {

struct Config {
    uint32_t block = 6, hidden = 3072, layers = 3, heads = 32, q_lora = 1024, kv_lora = 512, nope = 192, rope = 64,
             vdim = 256, experts = 128, topk = 3, moe_inter = 1536, latent = 1536, shared = 1, hc_inter = 3072,
             vocab = 120832;
    float eps = 1e-5f, theta = 1e7f, router_scale = 3.998f, swiglu_limit = 10.0f;
    int32_t mask_token = 120009;
    std::array<uint32_t, 3> kv_layers{{33, 37, 41}};
    int32_t hc_source = -1;  // attentive_correction_source_layer: index into kv_layers (-1 = last)
    bool route_norm = true;
    uint32_t hc_kv_layer() const { return kv_layers[hc_source < 0 ? kv_layers.size() + hc_source : hc_source]; }
};

// Parses and validates config.json (refuses anything this implementation does not cover).
bool parse_config(const std::string& json, Config* c, std::string* why);

// Read-only mmap'd safetensors (BF16 / F32 tensors).
class SafeTensors {
public:
    struct Info {
        std::string dtype;
        std::vector<uint64_t> shape;
        uint64_t off = 0, bytes = 0;
    };
    SafeTensors() = default;
    SafeTensors(const SafeTensors&) = delete;
    SafeTensors& operator=(const SafeTensors&) = delete;
    ~SafeTensors();
    bool open(const std::string& path, std::string* why);
    const Info* find(const std::string& name) const;
    // fp32 copy of rows [row0, row0 + nrows) of the leading dimension (nrows 0 = all).
    std::vector<float> f32(const std::string& name, uint64_t row0 = 0, uint64_t nrows = 0) const;
    const std::map<std::string, Info>& tensors() const { return t_; }

private:
    void* map_ = nullptr;
    size_t map_bytes_ = 0;
    uint64_t base_ = 0;
    std::map<std::string, Info> t_;
};

// Expected [name] -> shape for all 88 tensors; validate() checks the file against it.
std::map<std::string, std::vector<uint64_t>> expected_shapes(const Config& c);
bool validate(const SafeTensors& st, const Config& c, std::string* why);

// A ggml Q8_0 matrix [rows][cols] (34-byte blocks), e.g. the target's output.weight read from its GGUF mapping.
struct Q8Rows {
    const uint8_t* data = nullptr;
    uint64_t rows = 0, cols = 0;
    void row_f32(uint64_t r, float* out) const;
};

// One context view per draft layer (FP32 rows, host side), rows 0..n-1 = target positions 0..p-1.
struct CtxF32 {
    const float* lat = nullptr;  // [n][512]
    const float* rot = nullptr;  // [n][64]
    uint32_t n = 0;
};

// Exact host forward (fp32), the C++ twin of dfly2_ref.py. Used by tests/test_dfly2_ref.cpp and VJ_DFLY2_CPU=1.
class HostModel {
public:
    bool load(const std::string& dir, std::string* why);
    // eb: stage-1 embedding rows [block][hidden] (anchor, then MASK rows); e_prev: embedding of the token at p-1;
    // h: target h_nextn of row p-1; ctx[l] for the draft layers, ctx[layers] = the hidden-correction source layer
    // (normally == ctx[layers-1]). head / embd: target output.weight / token_embd (Q8_0). head_rows: argmax over
    // vocab rows [0, head_rows) only (0 = full vocab). out: block-1 draft tokens; logits (optional): [block-1][V].
    // blk_mode: stage-1 block mask (0 = bidirectional, 1 = causal), see TargetBind::blk_mode. ctx rows are natural
    // (adjacent-pair) rope keys.
    bool draft(const float* eb, const float* e_prev, const float* h, uint32_t p, const CtxF32* ctx, const Q8Rows& head,
               const Q8Rows& embd, int32_t* out, std::vector<float>* logits, std::string* why,
               uint32_t head_rows = 0, uint32_t blk_mode = 0) const;
    const Config& cfg() const { return cfg_; }
    const SafeTensors& st() const { return st_; }

private:
    const std::vector<float>& w(const std::string& name) const;
    Config cfg_;
    SafeTensors st_;
    mutable std::map<std::string, std::vector<float>> cache_;
};

// Device drafter on one rank. All dense projections use the engine's vj_vm_gemm_q8_kernel + vj_vm_quant_batch_kernel;
// the rest is vj_dfly2_hy4.hsaco. One block = one ~10 KB upload + one submit_batch_dispatches() (~240 dispatches,
// single doorbell, drafted-token embeddings gathered on device) + a 20-byte download.
struct TargetBind {
    std::array<uint64_t, 3> lat{}, rot{};  // FP16 latent / rope-key caches of kv_layers[0..2] on this rank
    uint64_t hc_lat = 0, hc_rot = 0;        // the hidden-correction source layer (kv_layers[-1])
    uint64_t gemm_q8 = 0, quant = 0;        // RankState::batch_k.gemm_q8 / quant_batch kernel objects
    Q8Rows head;                            // target output.weight (host mapping), rows [0, head_rows) uploaded once
    Q8Rows embd;                            // target token_embd (host mapping), rows [0, head_rows) uploaded raw
    uint32_t head_rows = 0;                 // 0 = full vocab; VJ_DFLY2_HEAD_ROWS=N restricts drafts to ids < N
    // Layout of the target's rot_key_cache rows. The reference (dfly2_ref.py, llama.cpp captures) holds k_pe with
    // adjacent rotary pairs; VegaJet de-interleaves the rope rows of attn_kv_a_mqa at upload when the blueprint's
    // pairs are adjacent (RankState::mla_rot_split_half), so its cache row is [k0 k2 .. k62 | k1 k3 .. k63]. Reading
    // that with natural indexing scrambles every q_pe . k_pe term of the context attention (live tau 1.48).
    bool rot_split_half = false;
    // Stage-1 block mask: 1 = causal (block key j visible to slot q >= j; tau 4.40 on the real-weight captures),
    // 0 = bidirectional (tau 4.01). VJ_DFLY2_BLOCK_MASK=bidir|causal, default causal.
    uint32_t blk_mode = 1;
};

class GpuDrafter {
public:
    bool init(vmengine::Backend& be, uint32_t rank, const HostModel& m, const TargetBind& tb, std::string* why);
    // prev_tok / anchor: tokens at p-1 / p; h_va: device FP32 h_nextn of row p-1 on this rank; out: block-1 drafts.
    bool draft(vmengine::Backend& be, int32_t prev_tok, int32_t anchor, uint64_t h_va, uint32_t p, int32_t* out,
               std::string* why);
    // VJ_DFLY2_DEBUG_CPU: re-run one block on the fp32 HostModel from the exact device inputs the GPU block just read
    // (h_va, the latent / rope-key caches rows 0..p-1 of the three draft layers and the correction layer, split-half
    // rope rows put back in natural order) and report both drafts plus input norms. Several seconds of CPU: debug only.
    // gpu_out: the n_gpu drafts the device produced for the same (prev_tok, anchor, h_va, p).
    // VJ_DFLY2_DEBUG_DIR=<dir> additionally writes those inputs as fp32 files (dfly2_p<P>_{h,lat0..2,rot0..2}.f32 +
    // meta.json, rope rows in natural order) for a row-by-row comparison against a llama.cpp capture.
    bool debug_compare(vmengine::Backend& be, const HostModel& m, int32_t prev_tok, int32_t anchor, uint64_t h_va,
                       uint32_t p, const int32_t* gpu_out, uint32_t n_gpu, std::string* report, std::string* why) const;
    uint64_t weight_bytes() const { return weight_bytes_; }
    uint32_t block() const { return cfg_.block; }
    bool rot_split_half() const { return tb_.rot_split_half; }
    uint32_t blk_mode() const { return tb_.blk_mode; }

private:
    struct Q8 { uint64_t w = 0, s = 0; uint32_t rows = 0, cols = 0; };
    struct Layer {
        Q8 q_a, kv_a, gate, q_b, o, rdown, rup, sh_gu, sh_down, exp_gu, exp_down;
        uint64_t w_kb = 0, w_vbt = 0;  // FP16 [H][192][512], [H][512][256]
        uint64_t in_norm = 0, qa_norm = 0, kva_norm = 0, post_proj = 0, post_attn = 0, combine = 0, sink = 0;
        uint64_t router = 0, ebias = 0;  // FP32 [E][D], [E]
    };
    void gemm(std::vector<vmengine::BatchDispatch>& d, const Q8& w, uint64_t xq, uint64_t xs, uint64_t y, uint32_t M) const;
    void quant(std::vector<vmengine::BatchDispatch>& d, uint64_t x, uint64_t q, uint64_t s, uint32_t M, uint32_t cols) const;
    Config cfg_;
    uint32_t rank_ = 0, head_rows_ = 0;
    uint64_t weight_bytes_ = 0, row_bytes_ = 0, table_ = 0, stage_ = 0, tok_ = 0;
    TargetBind tb_;
    std::map<std::string, uint64_t> k_;  // kernel objects by name
    Layer L_[3];
    Q8 hc_gu_, hc_down_, hc_qin_, hc_kvin_, hc_bgate_, hc_qb_, hc_o_, eh_, lm_;
    uint64_t hc_wkb_ = 0, hc_wvbt_ = 0, hc_qa_norm_ = 0, hc_kva_norm_ = 0, hc_sink_ = 0, hc_bsink_ = 0, hc_rel_ = 0,
             hc_gbias_ = 0, hc_hnorm_ = 0, hc_enorm_ = 0, f_enorm_ = 0, f_hnorm_ = 0, f_gate_ = 0, final_norm_ = 0;
    // scratch (FP32 unless noted)
    uint64_t E_ = 0, X_ = 0, A_ = 0, AQ_ = 0, AS_ = 0, QA_ = 0, Q_ = 0, KV_ = 0, G_ = 0, BLAT_ = 0, BROT_ = 0, QABS_ = 0,
             LAT_ = 0, LAT2_ = 0, O_ = 0, O2_ = 0, OP_ = 0, MM_ = 0, IDS_ = 0, WTS_ = 0, R_ = 0, GUE_ = 0, AE_ = 0, YE_ = 0,
             MC_ = 0, RU_ = 0, SGU_ = 0, SD_ = 0, HE_ = 0, GU_ = 0, ACT_ = 0, MLP_ = 0, BG_ = 0, FUS_ = 0, FUSED_ = 0,
             LOG_ = 0, OUT_ = 0, EMB_ = 0, Y_ = 0;
};

// VJ_DFLY2=<dir with config.json + model.safetensors> turns the drafter on (VJ_DFLY2_PATH is the alias);
// unset = no code path changes at all.
const char* env_dir();
// VJ_DFLY2_BLOCK_MASK: "bidir" -> 0, "causal" / unset -> 1 (stage-1 block mask of the draft layers).
uint32_t env_block_mask();
inline bool env_enabled() { return env_dir() != nullptr; }

}  // namespace vegajet::dfly2

// SPDX-License-Identifier: AGPL-3.0-only
// vj_qwen4exp_gpu: Qwen4Exp (Qwen4-35B-A3B) decode on gfx906 through VegaJet's own KFD runtime (milestone 3 v1).
//   vj_qwen4exp_gpu <model-00001-of-N.GGUF> --hsaco <dir> --tokens ID,ID,... [--n 32] [--ctx 2048] [--top 5]
//                   [--json-out FILE] [--trace FILE] [--check-ref]
// Layers are split over the visible GPUs (--gpu / VJ_GPU_DEVICES) by weight bytes; the residual hops between
// cards through the host. The token embedding and the 20 GB PLE table stay in host RAM (the PLE rows of each
// token are gathered on the host and uploaded). --check-ref runs the CPU reference (models/qwen4exp/qwen4exp_ref)
// in lockstep and reports the logit error per step. v1 limits: one sequence, context <= 8192 cells with dense
// attention (exact while the QSA top-k covers every block, i.e. up to 2048 + 3 tokens).
// --mtp K: MTP drafts K tokens, the trunk verifies K + 1 tokens in one pass (weights streamed once), recurrent
// GDN / PLE state rolls back to exact FP32 records on rejection. Greedy output is identical to plain decoding.
#include "core/kfd_runtime.hpp"
#include "models/qwen4exp/qwen4exp_ref.hpp"
#include "ops/qwen4exp_launch.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace vegajet;
using namespace vegajet::qwen4exp;
using namespace vegajet::qwen4exp_gpu;

namespace {

[[noreturn]] void die(const std::string& m) { throw std::runtime_error(m); }
void check(bool ok, const char* what) { if (!ok) die(std::string("KFD operation failed: ") + what); }

struct Gw {  // an uploaded weight
    uint64_t va = 0;
    uint32_t type = 0, cols = 0, rows = 0, row_bytes = 0;
};

struct LayerW {
    int gpu = 0;
    Gw an, aup, adinj, fn, fup, fdinj;                 // hyper-connection mixers
    Gw wq, wk, wv, wo, qn, kn;                         // attention
    Gw qkvz, ba, conv, dt, a, ssmn, ssm_out;           // GDN
    Gw pkey, pval, pnk, pnq, pnc, pconv;               // PLE
    Gw router, gexp, uexp, dexp, shg, gsh, ush, dsh;   // MoE
    Gw eh_proj, enorm, hnorm, mhn, mhdown, mhup;       // MTP block (layer n_layer)
    uint64_t conv_state = 0, ssm_state = 0, kcache = 0, vcache = 0, ple_hist = 0;
    uint64_t conv_rec = 0, ssm_rec = 0, ple_rec = 0;   // FP32 rollback records (state after token t < M - 1)
};

struct Scratch {  // per GPU
    uint64_t res, xn, li, gate, cur, qkvz, ba, conv, o, out, qf, kc, vc, q, ga, ao, rl, ids, w, g, u, d, gs, us, ds,
        sg, ffn, pkey, pval, emb, hlo, logits;
    uint64_t hbuf = 0, mtp_h = 0, cat = 0, mtp_e = 0, mtp_en = 0, hnormed = 0, amax = 0;  // MTP / argmax (last GPU)
};

std::vector<int32_t> parse_ids(const std::string& s) {
    std::vector<int32_t> out;
    std::stringstream ss(s);
    std::string it;
    while (std::getline(ss, it, ','))
        if (!it.empty()) out.push_back(static_cast<int32_t>(std::strtol(it.c_str(), nullptr, 10)));
    return out;
}
std::vector<int> topk(const std::vector<float>& v, int k) {
    std::vector<int> idx(v.size());
    std::iota(idx.begin(), idx.end(), 0);
    std::partial_sort(idx.begin(), idx.begin() + k, idx.end(),
                      [&](int a, int b) { return v[a] > v[b] || (v[a] == v[b] && a < b); });
    idx.resize(static_cast<size_t>(k));
    return idx;
}

class Runner {
public:
    Runner(Qwen4ExpRef& ref, const std::string& hsaco, int ctx) : ref_(ref), hp_(ref.hparams()), ctx_(ctx) {
        if (ctx_ > static_cast<int>(kMaxAttnCells)) die("--ctx above the v1 attention limit (8192)");
        std::string err;
        // arena: weights of this card + caches + scratch; sized after the split below
        plan_split();
        double gib = 0;
        for (double b : gpu_bytes_) gib = std::max(gib, b / (1024.0 * 1024 * 1024));
        gib = std::ceil(gib + 1.5);
        if (!rt_.init(gib, 64, &err)) die("KFD init: " + err);
        if (static_cast<int>(rt_.num_gpus()) < n_gpu_) die("fewer GPUs than planned");
        for (int g = 0; g < n_gpu_; ++g) {
            // vj_kfd_base provides kfd_memcpy_u32, which upload_to_vram/download_from_vram dispatch
            check(rt_.load_hsaco(g, hsaco + "/vj_kfd_base.hsaco", &err), "load vj_kfd_base.hsaco");
            check(rt_.load_hsaco(g, hsaco + "/vj_qwen4exp.hsaco", &err), "load vj_qwen4exp.hsaco");
            for (const char* n : {"vj_q4x_gemv", "vj_q4x_rms_groups", "vj_q4x_scale_silu", "vj_q4x_hc_mix_out",
                                  "vj_q4x_hc_combine", "vj_q4x_gdn_conv", "vj_q4x_gdn_step", "vj_q4x_attn_prep",
                                  "vj_q4x_attn", "vj_q4x_moe_router", "vj_q4x_swiglu", "vj_q4x_moe_combine",
                                  "vj_q4x_ple_post", "vj_q4x_argmax", "kfd_memcpy_u32"}) {
                const kfd::LoadedKernel* k = rt_.get_kernel(g, n);
                if (!k) die(std::string("kernel missing: ") + n);
                kern_[g][n] = k;
            }
        }
        upload_all();
    }

    struct Pick { int32_t id; float val; };
    // Trunk pass over m <= kMaxVerify tokens at positions n_past .. n_past + m - 1. Returns the greedy pick per row
    // (and the full logits of row 0 when full_logits, m == 1). With MTP the trunk residuals land in hbuf rows 1..m.
    std::vector<Pick> forward(const int32_t* tok, int m, bool full_logits = false);
    // Keep the first `keep` tokens of the last forward(m): restores the recurrent state after token keep - 1.
    void commit(int m, int keep);
    // MTP block over tokens at pos0.. using hidden rows (row i = h_{pos0 + i - 1}); n <= kMaxVerify + 1.
    // h == 0: the trunk rows of hbuf; else the chained MTP residual (n == 1). Returns the draft for pos0 + n.
    Pick mtp(const int32_t* tok, int64_t pos0, int n, bool chained);
    void shift_h(int row) { if (has_mtp_) { const int g = n_gpu_ - 1; copy(g, sc_[g].hbuf, sc_[g].hbuf + uint64_t(row) * hp_.n_embd * hp_.hc * 4, hp_.n_embd * hp_.hc); } }
    const std::vector<float>& logits() const { return logits_; }
    int64_t n_past() const { return static_cast<int64_t>(toks_.size()); }
    bool has_mtp() const { return has_mtp_; }
    void set_trace(bool on) { trace_ = on; }
    const std::vector<std::pair<std::string, std::vector<float>>>& trace_points() const { return tp_; }
    int n_gpu() const { return n_gpu_; }

private:
    // ---- placement ----------------------------------------------------------------------------------------------
    uint64_t tensor_bytes(const std::string& n) {
        TensorView v;
        return ref_.tensor_view(n, v) ? v.row_bytes * static_cast<uint64_t>(v.rows) : 0;
    }
    std::string bn(int il, const char* s) { return "blk." + std::to_string(il) + "." + s; }
    void plan_split() {
        n_gpu_ = static_cast<int>(kfd::Device::scan_gfx906_topology().size());
        if (const char* e = std::getenv("VJ_GPU_DEVICES")) {  // count the selection: "0,2" / "0-2" / "all"
            std::string s(e);
            if (s != "all") {
                int n = 0;
                std::stringstream ss(s);
                std::string it;
                while (std::getline(ss, it, ',')) {
                    const size_t dash = it.find('-');
                    n += dash == std::string::npos ? 1 : std::atoi(it.c_str() + dash + 1) - std::atoi(it.c_str()) + 1;
                }
                n_gpu_ = std::min(n_gpu_, n);
            }
        }
        if (n_gpu_ < 1) die("no gfx906 GPU visible");
        std::vector<double> lb(static_cast<size_t>(hp_.n_layer));
        double total = 0;
        static const char* suff[] = {"hc_attn_norm.weight", "hc_attn_up.weight", "hc_attn_down_inject.weight",
            "hc_ffn_norm.weight", "hc_ffn_up.weight", "hc_ffn_down_inject.weight", "attn_q.weight", "attn_k.weight",
            "attn_v.weight", "attn_output.weight", "attn_qkv_gate.weight", "ssm_beta_alpha.weight", "ssm_out.weight",
            "ple_key.weight", "ple_value.weight", "ffn_gate_inp.weight", "ffn_gate_exps.weight", "ffn_up_exps.weight",
            "ffn_down_exps.weight", "ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight"};
        for (int il = 0; il < hp_.n_layer; ++il) {
            double b = 0;
            for (const char* s : suff) b += static_cast<double>(tensor_bytes(bn(il, s)));
            lb[il] = b;
            total += b;
        }
        const double head = static_cast<double>(tensor_bytes("output.weight"));
        total += head;
        lgpu_.assign(static_cast<size_t>(hp_.n_layer), 0);
        gpu_bytes_.assign(static_cast<size_t>(n_gpu_), 0);
        const double share = total / n_gpu_;
        int g = 0;
        double acc = 0;
        for (int il = 0; il < hp_.n_layer; ++il) {
            if (g < n_gpu_ - 1 && acc + lb[il] / 2 > share * (g + 1)) ++g;
            lgpu_[il] = g;
            gpu_bytes_[g] += lb[il];
            acc += lb[il];
        }
        gpu_bytes_[n_gpu_ - 1] += head;
        // caches: attention K/V f16 at ctx, GDN states, PLE history
        for (int il = 0; il < hp_.n_layer; ++il) {
            const double c = hp_.recurrent[il]
                ? (3.0 * (2 * hp_.ssm_state * hp_.ssm_groups + hp_.ssm_state * hp_.ssm_dt_rank) +
                   double(hp_.ssm_dt_rank) * hp_.ssm_state * hp_.ssm_state) * 4
                : 2.0 * ctx_ * hp_.n_head_kv * hp_.head_dim * 2;
            gpu_bytes_[lgpu_[il]] += c;
        }
        std::fprintf(stderr, "[q4gpu] %d GPU(s); layers per GPU:", n_gpu_);
        for (int gg = 0; gg < n_gpu_; ++gg) {
            int first = -1, last = -1;
            for (int il = 0; il < hp_.n_layer; ++il)
                if (lgpu_[il] == gg) { if (first < 0) first = il; last = il; }
            std::fprintf(stderr, " gpu%d=L%d..L%d (%.2f GiB)", gg, first, last, gpu_bytes_[gg] / 1073741824.0);
        }
        std::fprintf(stderr, "\n");
    }

    uint64_t alloc(int g, uint64_t bytes) {
        const uint64_t va = rt_.vram_arena(g).alloc(bytes, 256);
        if (!va) die("VRAM arena exhausted on gpu " + std::to_string(g));
        return va;
    }
    void zero(int g, uint64_t va, uint64_t bytes) {
        std::vector<uint8_t> z(std::min<uint64_t>(bytes, 4ull << 20), 0);
        for (uint64_t off = 0; off < bytes; off += z.size())
            check(rt_.upload_to_vram(g, va + off, z.data(), std::min<uint64_t>(z.size(), bytes - off)), "zero");
    }
    Gw up(int g, const std::string& name, bool required = true) {
        TensorView v;
        if (!ref_.tensor_view(name, v)) {
            if (required) die("missing tensor " + name);
            return {};
        }
        Gw w;
        w.type = v.type;
        w.cols = static_cast<uint32_t>(v.ne0);
        w.rows = static_cast<uint32_t>(v.rows);
        w.row_bytes = static_cast<uint32_t>(v.row_bytes);
        const uint64_t bytes = v.row_bytes * static_cast<uint64_t>(v.rows);
        w.va = alloc(g, bytes);
        const void* src = v.data;
        std::vector<uint8_t> fixed;
        if (v.type == kTypeQ8_0) {
            // Model-file defect guard: a Q8_0 block with a non-finite f16 scale (Unsloth UD-Q8_K_XL ships one, in
            // blk.18.ffn_up_exps expert 248) turns every token routed there into NaN. Zero such scales so the
            // block contributes nothing, and report them.
            const uint8_t* b = static_cast<const uint8_t*>(v.data);
            const uint64_t nblk = bytes / 34;
            for (uint64_t i = 0; i < nblk; ++i) {
                const uint16_t h = uint16_t(b[i * 34] | (b[i * 34 + 1] << 8));
                if ((h & 0x7c00u) == 0x7c00u) {
                    if (fixed.empty()) fixed.assign(b, b + bytes);
                    fixed[i * 34] = fixed[i * 34 + 1] = 0;
                    const uint64_t row = i / (v.row_bytes / 34);
                    std::fprintf(stderr, "\n[q4gpu] WARNING: %s row %llu block %llu has a non-finite Q8_0 scale "
                                         "(0x%04x) in the model file; zeroed\n", name.c_str(), (unsigned long long)row,
                                 (unsigned long long)(i % (v.row_bytes / 34)), h);
                }
            }
            if (!fixed.empty()) src = fixed.data();
        }
        check(rt_.upload_to_vram(g, w.va, src, bytes), name.c_str());
        uploaded_ += bytes;
        return w;
    }

    void upload_all() {
        const auto t0 = std::chrono::steady_clock::now();
        has_mtp_ = hp_.n_layer_all > hp_.n_layer && tensor_bytes(bn(hp_.n_layer, "nextn.eh_proj.weight")) > 0;
        const int n_up = has_mtp_ ? hp_.n_layer + 1 : hp_.n_layer;
        L_.resize(static_cast<size_t>(n_up));
        if (has_mtp_) lgpu_.push_back(n_gpu_ - 1);
        const uint64_t E = hp_.n_embd, D = hp_.hc * E, MV = kMaxVerify;
        const uint64_t conv_dim = 2ull * hp_.ssm_state * hp_.ssm_groups + uint64_t(hp_.ssm_state) * hp_.ssm_dt_rank;
        const uint64_t ssm_b = uint64_t(hp_.ssm_dt_rank) * hp_.ssm_state * hp_.ssm_state * 4;
        for (int il = 0; il < n_up; ++il) {
            LayerW& l = L_[il];
            const int g = l.gpu = lgpu_[il];
            l.an = up(g, bn(il, "hc_attn_norm.weight"));
            l.aup = up(g, bn(il, "hc_attn_up.weight"));
            l.adinj = up(g, bn(il, "hc_attn_down_inject.weight"));
            l.fn = up(g, bn(il, "hc_ffn_norm.weight"));
            l.fup = up(g, bn(il, "hc_ffn_up.weight"));
            l.fdinj = up(g, bn(il, "hc_ffn_down_inject.weight"));
            if (hp_.recurrent[il]) {
                if (il >= hp_.n_layer) die("v1 expects an attention MTP block");
                l.qkvz = up(g, bn(il, "attn_qkv_gate.weight"));
                l.ba = up(g, bn(il, "ssm_beta_alpha.weight"));
                l.conv = up(g, bn(il, "ssm_conv1d.weight"));
                l.dt = up(g, bn(il, "ssm_dt.bias"));
                l.a = up(g, bn(il, "ssm_a"));
                l.ssmn = up(g, bn(il, "ssm_norm.weight"));
                l.ssm_out = up(g, bn(il, "ssm_out.weight"));
                if (l.conv.type != kTypeF32 || l.dt.type != kTypeF32 || l.a.type != kTypeF32 || l.ssmn.type != kTypeF32)
                    die("v1 expects F32 GDN conv/dt/a/norm tensors");
                l.conv_state = alloc(g, 3 * conv_dim * 4);
                zero(g, l.conv_state, 3 * conv_dim * 4);
                l.ssm_state = alloc(g, ssm_b);
                zero(g, l.ssm_state, ssm_b);
                l.conv_rec = alloc(g, (MV - 1) * 3 * conv_dim * 4);
                l.ssm_rec = alloc(g, (MV - 1) * ssm_b);
            } else {
                l.wq = up(g, bn(il, "attn_q.weight"));
                l.wk = up(g, bn(il, "attn_k.weight"));
                l.wv = up(g, bn(il, "attn_v.weight"));
                l.wo = up(g, bn(il, "attn_output.weight"));
                l.qn = up(g, bn(il, "attn_q_norm.weight"));
                l.kn = up(g, bn(il, "attn_k_norm.weight"));
                const uint64_t kb = uint64_t(ctx_ + MV) * hp_.n_head_kv * hp_.head_dim * 2;
                l.kcache = alloc(g, kb);
                l.vcache = alloc(g, kb);
            }
            if (il == hp_.ple_layer) {
                l.pkey = up(g, bn(il, "ple_key.weight"));
                l.pval = up(g, bn(il, "ple_value.weight"));
                l.pnk = up(g, bn(il, "ple_norm_key.weight"));
                l.pnq = up(g, bn(il, "ple_norm_query.weight"));
                l.pnc = up(g, bn(il, "ple_norm_conv.weight"));
                l.pconv = up(g, bn(il, "ple_conv1d.weight"));
                if (l.pconv.type != kTypeF16) die("v1 expects an F16 ple_conv1d");
                const uint64_t hb = uint64_t((hp_.ple_conv - 1) * hp_.ple_ngram) * D * 4;
                l.ple_hist = alloc(g, hb);
                zero(g, l.ple_hist, hb);
                l.ple_rec = alloc(g, (MV - 1) * hb);
            }
            l.router = up(g, bn(il, "ffn_gate_inp.weight"));
            l.gexp = up(g, bn(il, "ffn_gate_exps.weight"));
            l.uexp = up(g, bn(il, "ffn_up_exps.weight"));
            l.dexp = up(g, bn(il, "ffn_down_exps.weight"));
            l.shg = up(g, bn(il, "ffn_gate_inp_shexp.weight"), false);
            l.gsh = up(g, bn(il, "ffn_gate_shexp.weight"), false);
            l.ush = up(g, bn(il, "ffn_up_shexp.weight"), false);
            l.dsh = up(g, bn(il, "ffn_down_shexp.weight"), false);
            if (il >= hp_.n_layer) {
                l.eh_proj = up(g, bn(il, "nextn.eh_proj.weight"));
                l.enorm = up(g, bn(il, "nextn.enorm.weight"));
                l.hnorm = up(g, bn(il, "nextn.hnorm.weight"));
                l.mhn = up(g, bn(il, "nextn.hc_head_norm.weight"));
                l.mhdown = up(g, bn(il, "nextn.hc_head_down.weight"));
                l.mhup = up(g, bn(il, "nextn.hc_head_up.weight"));
            }
            std::fprintf(stderr, "\r[q4gpu] uploaded L%d/%d (%.1f GiB)", il + 1, n_up, uploaded_ / 1073741824.0);
        }
        const int last = n_gpu_ - 1;
        hn_ = up(last, "output_hc_norm.weight");
        hdown_ = up(last, "output_hc_down.weight");
        hup_ = up(last, "output_hc_up.weight");
        out_ = up(last, "output.weight");
        pe_ = uint32_t(hp_.ple_heads * hp_.ple_dim);
        for (int g = 0; g < n_gpu_; ++g) {
            Scratch& s = sc_[g];
            auto f = [&](uint64_t n) { return alloc(g, MV * n * 4); };  // every buffer holds kMaxVerify rows
            const uint64_t ff = uint64_t(hp_.n_ff_exp), nu = uint64_t(hp_.n_expert_used);
            s.res = f(D); s.xn = f(D); s.li = f(512); s.gate = f(D); s.cur = f(E); s.qkvz = f(4 * E + 8 * E);
            s.ba = f(256); s.conv = f(conv_dim); s.o = f(uint64_t(hp_.ssm_state) * hp_.ssm_dt_rank); s.out = f(E);
            s.qf = f(2ull * hp_.n_head * hp_.head_dim); s.kc = f(uint64_t(hp_.n_head_kv) * hp_.head_dim);
            s.vc = f(uint64_t(hp_.n_head_kv) * hp_.head_dim); s.q = f(uint64_t(hp_.n_head) * hp_.head_dim);
            s.ga = f(uint64_t(hp_.n_head) * hp_.head_dim); s.ao = f(uint64_t(hp_.n_head) * hp_.head_dim);
            s.rl = f(hp_.n_expert); s.ids = f(64); s.w = f(64); s.g = f(nu * ff); s.u = f(nu * ff);
            s.d = f(nu * E); s.gs = f(hp_.n_ff_shexp); s.us = f(hp_.n_ff_shexp); s.ds = f(E); s.sg = f(64);
            s.ffn = f(E); s.pkey = f(D); s.pval = f(E); s.emb = f(pe_);
            s.hlo = f(512); s.logits = g == last ? f(hp_.n_vocab) : 0;
            if (g == last) {
                s.amax = f(2);
                if (has_mtp_) {
                    s.hbuf = alloc(g, (MV + 1) * D * 4);
                    zero(g, s.hbuf, (MV + 1) * D * 4);  // h_{-1} = 0, as llama.cpp's pending_h
                    s.mtp_h = f(D); s.cat = f(2 * D); s.mtp_e = f(E); s.mtp_en = f(E); s.hnormed = f(D);
                }
            }
        }
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::fprintf(stderr, "\n[q4gpu] upload %.1f GiB in %.1fs%s\n", uploaded_ / 1073741824.0, s,
                     has_mtp_ ? " (incl. MTP block)" : "");
    }

    // ---- dispatch helpers ---------------------------------------------------------------------------------------
    template <class KA>
    void launch(int g, const char* k, uint32_t gx, uint32_t gy, uint32_t bx, const KA& ka) {
        const auto t0 = std::chrono::steady_clock::now();
        check(rt_.enqueue_kernel(g, *kern_[g][k], gx * bx, gy, 1, bx, 1, 1, &ka, sizeof(ka), true), k);
        if (prof_) {  // VJ_Q4_PROFILE=1: serialise every dispatch and charge its wall time to the kernel
            sync(g);
            prof_t_[k] += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            ++prof_n_[k];
        }
    }
public:
    void prof_dump() const {
        if (!prof_) return;
        double tot = 0;
        for (const auto& [k, v] : prof_t_) tot += v;
        for (const auto& [k, v] : prof_t_)
            std::fprintf(stderr, "[q4prof] %-22s %8d calls %9.3f ms %5.1f %%\n", k.c_str(), prof_n_.at(k), v * 1e3, 100 * v / tot);
    }
private:
    bool prof_ = std::getenv("VJ_Q4_PROFILE") != nullptr;
    std::map<std::string, double> prof_t_;
    std::map<std::string, int> prof_n_;
    // dense: y[t] = scale * W . x[t] for m tokens, weights streamed once
    void gemvm(int g, const Gw& w, uint64_t x, uint64_t y, uint32_t m, uint32_t xs, uint32_t ys, float scale = 1.0f) {
        GemvKA k{w.va, x, y, 0, 0, w.rows, w.cols, w.type, w.row_bytes, xs, ys, 0u, scale, m, 0};
        launch(g, "vj_q4x_gemv", (w.rows + 3) / 4, 1, 256, k);
    }
    // per-slot rows: expert ids (ids != 0, x shared by x_group slots) or plain slots with row0 = 0
    void gemvs(int g, const Gw& w, uint32_t rows, uint64_t x, uint64_t y, uint64_t ids, uint32_t slots,
               uint32_t x_group, uint32_t xs, uint32_t ys) {
        GemvKA k{w.va, x, y, ids, 0, rows, w.cols, w.type, w.row_bytes, xs, ys, 0u, 1.0f, 1u, x_group};
        launch(g, "vj_q4x_gemv", (rows + 3) / 4, slots, 256, k);
    }
    void rms(int g, uint64_t x, uint64_t y, uint64_t w, uint32_t n, uint32_t groups, uint32_t w_mod) {
        RmsKA k{x, y, w, n, n, hp_.eps, w_mod};
        launch(g, "vj_q4x_rms_groups", groups, 1, 256, k);
    }
    void copy(int g, uint64_t dst, uint64_t src, uint32_t n_floats) {
        struct { uint64_t dst, src, n_u32; } ka{dst, src, n_floats};
        check(rt_.enqueue_kernel(g, *kern_[g]["kfd_memcpy_u32"], ((n_floats + 255) / 256) * 256, 1, 1, 256, 1, 1,
                                 &ka, sizeof(ka), true), "copy");
    }
    // hyper-connection pre-mixer for m tokens: cur[t] = mixed stream, li[t][rows-hc ..] = inject (scaled by 1/hc)
    void hc_mix(int g, uint64_t res, const Gw& norm, const Gw& dinj, const Gw& upw, uint32_t m) {
        Scratch& s = sc_[g];
        const uint32_t E = hp_.n_embd, H = hp_.hc, D = E * H;
        rms(g, res, s.xn, norm.va, E, m * H, H);
        gemvm(g, dinj, s.xn, s.li, m, D, dinj.rows, 1.0f / float(H));
        ScaleSiluKA ss{s.li, m * dinj.rows, uint32_t(hp_.hc_lr), 1.0f, dinj.rows};
        launch(g, "vj_q4x_scale_silu", (m * dinj.rows + 255) / 256, 1, 256, ss);
        gemvm(g, upw, s.li, s.gate, m, dinj.rows, upw.rows);  // up reads the first hc_lr entries of each row
        HcMixOutKA hm{s.xn, s.gate, s.cur, E, H, m, 0};
        launch(g, "vj_q4x_hc_mix_out", (m * E + 255) / 256, 1, 256, hm);
    }
    void hc_combine(int g, uint64_t res, uint64_t out, uint64_t inject, uint32_t inj_stride, uint32_t m) {
        HcCombineKA k{res, out, inject, uint32_t(hp_.n_embd), uint32_t(hp_.hc), m, inj_stride};
        launch(g, "vj_q4x_hc_combine", (m * hp_.n_embd * hp_.hc + 255) / 256, 1, 256, k);
    }
    // output head over m residual rows at `res`: hc head mixer + LM head + on-device argmax
    void head(int g, uint64_t res, const Gw& n, const Gw& down, const Gw& upw, uint32_t m) {
        Scratch& s = sc_[g];
        const uint32_t E = hp_.n_embd, H = hp_.hc, D = E * H;
        rms(g, res, s.xn, n.va, E, m * H, H);
        gemvm(g, down, s.xn, s.hlo, m, D, down.rows, 1.0f / float(H));
        ScaleSiluKA ss{s.hlo, m * down.rows, down.rows, 1.0f, down.rows};
        launch(g, "vj_q4x_scale_silu", (m * down.rows + 255) / 256, 1, 256, ss);
        gemvm(g, upw, s.hlo, s.gate, m, down.rows, upw.rows);
        HcMixOutKA hm{s.xn, s.gate, s.cur, E, H, m, 0};
        launch(g, "vj_q4x_hc_mix_out", (m * E + 255) / 256, 1, 256, hm);
        if (m == 1) tr(g, "result_norm", s.cur, E);
        gemvm(g, out_, s.cur, s.logits, m, E, out_.rows);
        ArgmaxKA ak{s.logits, s.amax, out_.rows, out_.rows};
        launch(g, "vj_q4x_argmax", m, 1, 256, ak);
    }
    std::vector<Pick> picks(int g, uint32_t m) {
        sync(g);
        std::vector<Pick> p(m);
        check(rt_.download_from_vram(g, p.data(), sc_[g].amax, m * sizeof(Pick)), "argmax download");
        return p;
    }
    void sync(int g) { check(rt_.submit_batch(g) && rt_.wait_idle(g), "submit/wait"); }
    std::vector<float> fetch(int g, uint64_t va, size_t n) {
        std::vector<float> v(n);
        check(rt_.download_from_vram(g, v.data(), va, n * 4), "download");
        return v;
    }
    void tr(int g, const std::string& name, uint64_t va, size_t n) {
        if (!trace_) return;
        sync(g);
        tp_.emplace_back(name, fetch(g, va, n));
    }

    void layer(int il, int64_t pos, uint32_t m);
    // VJ_Q4_NANCHECK=1: after every layer, verify the residual rows are finite (debug; serialises the pass)
    bool nanchk_ = std::getenv("VJ_Q4_NANCHECK") != nullptr;
    void nan_check(int g, int il, int64_t pos, int m) {
        sync(g);
        const size_t D = size_t(hp_.n_embd) * hp_.hc;
        const std::vector<float> r = fetch(g, sc_[g].res, size_t(m) * D);
        for (size_t i = 0; i < r.size(); ++i)
            if (!std::isfinite(r[i])) {
                std::fprintf(stderr, "[q4nan] non-finite residual after layer %d (%s) pos %lld m %d row %zu col %zu\n",
                             il, hp_.recurrent[il] ? "GDN" : "attn", (long long)pos, m, i / D, i % D);
                const Scratch& s = sc_[g];
                const LayerW& l = L_[il];
                const uint64_t cd = 2ull * hp_.ssm_state * hp_.ssm_groups + uint64_t(hp_.ssm_state) * hp_.ssm_dt_rank;
                auto rep = [&](const char* nm, uint64_t va, size_t stride, size_t n) {
                    const std::vector<float> v = fetch(g, va, size_t(m) * stride);
                    for (int t = 0; t < m; ++t) {
                        size_t bad = 0; float mx = 0;
                        for (size_t j = 0; j < n; ++j) { const float x = v[t * stride + j]; if (!std::isfinite(x)) ++bad; else mx = std::max(mx, std::fabs(x)); }
                        std::fprintf(stderr, "[q4nan]   %-8s row %d: %zu non-finite / %zu, max|x| %.3g\n", nm, t, bad, n, mx);
                    }
                };
                rep("cur", s.cur, hp_.n_embd, hp_.n_embd);
                if (hp_.recurrent[il]) {
                    rep("qkvz", s.qkvz, l.qkvz.rows, l.qkvz.rows);
                    rep("ba", s.ba, l.ba.rows, l.ba.rows);
                    rep("conv", s.conv, cd, cd);
                    rep("o", s.o, size_t(hp_.ssm_state) * hp_.ssm_dt_rank, size_t(hp_.ssm_state) * hp_.ssm_dt_rank);
                    const std::vector<float> st = fetch(g, l.ssm_state, size_t(hp_.ssm_dt_rank) * hp_.ssm_state * hp_.ssm_state);
                    size_t bad = 0; for (float x : st) if (!std::isfinite(x)) ++bad;
                    std::fprintf(stderr, "[q4nan]   ssm_state non-finite %zu\n", bad);
                }
                rep("out", s.out, hp_.n_embd, hp_.n_embd);
                rep("rl", s.rl, hp_.n_expert, hp_.n_expert);
                rep("ffn", s.ffn, hp_.n_embd, hp_.n_embd);
                rep("sg", s.sg, 1, 1);
                {
                    const size_t ff = size_t(hp_.n_ff_exp), nu = size_t(hp_.n_expert_used), E = hp_.n_embd;
                    const std::vector<float> gg = fetch(g, s.g, size_t(m) * nu * ff), uu = fetch(g, s.u, size_t(m) * nu * ff),
                                             dd = fetch(g, s.d, size_t(m) * nu * E);
                    for (int t = 0; t < m; ++t)
                        for (size_t j = 0; j < nu; ++j) {
                            size_t bg = 0, bu = 0, bd = 0;
                            for (size_t q = 0; q < ff; ++q) { bg += !std::isfinite(gg[(t * nu + j) * ff + q]); bu += !std::isfinite(uu[(t * nu + j) * ff + q]); }
                            for (size_t q = 0; q < E; ++q) bd += !std::isfinite(dd[(t * nu + j) * E + q]);
                            if (bg || bu || bd) std::fprintf(stderr, "[q4nan]   row %d slot %zu: g %zu u %zu d %zu non-finite\n", t, j, bg, bu, bd);
                        }
                    if (l.ush.va) { rep("gs", s.gs, hp_.n_ff_shexp, hp_.n_ff_shexp); rep("ds", s.ds, hp_.n_embd, hp_.n_embd); }
                    std::fprintf(stderr, "[q4nan]   types gexp %u uexp %u dexp %u gsh %u dsh %u\n", l.gexp.type, l.uexp.type, l.dexp.type, l.gsh.type, l.dsh.type);
                }
                {
                    std::vector<int32_t> ids(size_t(m) * hp_.n_expert_used);
                    check(rt_.download_from_vram(g, ids.data(), s.ids, ids.size() * 4), "ids");
                    std::vector<float> w(ids.size());
                    check(rt_.download_from_vram(g, w.data(), s.w, w.size() * 4), "w");
                    for (int t = 0; t < m; ++t) {
                        std::fprintf(stderr, "[q4nan]   experts row %d:", t);
                        for (int j = 0; j < hp_.n_expert_used; ++j) std::fprintf(stderr, " %d(%.3f)", ids[t * hp_.n_expert_used + j], w[t * hp_.n_expert_used + j]);
                        std::fprintf(stderr, "\n");
                    }
                }
                die("NaN");
            }
    }

    Qwen4ExpRef& ref_;
    const RefHparams& hp_;
    int ctx_;
    kfd::Runtime rt_;
    int n_gpu_ = 1;
    std::vector<int> lgpu_;
    std::vector<double> gpu_bytes_;
    std::vector<LayerW> L_;
    std::map<int, std::map<std::string, const kfd::LoadedKernel*>> kern_;
    std::map<int, Scratch> sc_;
    Gw hn_, hdown_, hup_, out_;
    uint64_t uploaded_ = 0;
    uint32_t pe_ = 0;
    std::vector<int32_t> toks_;
    std::vector<float> logits_;
    bool trace_ = false;
    std::vector<std::pair<std::string, std::vector<float>>> tp_;
    bool has_mtp_ = false;
};

void Runner::layer(int il, int64_t pos, uint32_t m) {
    const LayerW& l = L_[il];
    const int g = l.gpu;
    Scratch& s = sc_[g];
    const uint32_t E = hp_.n_embd, H = hp_.hc, D = E * H;
    const std::string sfx = "-" + std::to_string(il);
    if (il == hp_.ple_layer) {
        std::vector<float> emb(size_t(m) * pe_);
        for (uint32_t t = 0; t < m; ++t) ref_.ple_embedding(toks_.data(), pos + t, emb.data() + size_t(t) * pe_);
        sync(g);
        check(rt_.upload_to_vram(g, s.emb, emb.data(), emb.size() * 4), "ple emb");
        gemvm(g, l.pkey, s.emb, s.pkey, m, pe_, l.pkey.rows);
        gemvm(g, l.pval, s.emb, s.pval, m, pe_, l.pval.rows);
        PlePostKA k{s.pkey, s.pval, s.res, l.pnk.va, l.pnq.va, l.pnc.va, l.pconv.va, l.ple_hist, m > 1 ? l.ple_rec : 0,
                    E, H, uint32_t(hp_.ple_conv), uint32_t(hp_.ple_ngram), hp_.eps, m};
        launch(g, "vj_q4x_ple_post", H, 1, 256, k);
        if (m == 1) tr(g, "ple_out" + sfx, s.res, D);
    }
    hc_mix(g, s.res, l.an, l.adinj, l.aup, m);
    if (m == 1) tr(g, "hc_mixed" + sfx, s.cur, E);
    if (hp_.recurrent[il]) {
        const uint32_t conv_dim = uint32_t(2 * hp_.ssm_state * hp_.ssm_groups + hp_.ssm_state * hp_.ssm_dt_rank);
        const uint32_t vdim = uint32_t(hp_.ssm_state * hp_.ssm_dt_rank);
        gemvm(g, l.qkvz, s.cur, s.qkvz, m, E, l.qkvz.rows);
        gemvm(g, l.ba, s.cur, s.ba, m, E, l.ba.rows);
        GdnConvKA ck{s.qkvz, l.conv_state, l.conv.va, s.conv, m > 1 ? l.conv_rec : 0, conv_dim, m, l.qkvz.rows, 0};
        launch(g, "vj_q4x_gdn_conv", (conv_dim + 255) / 256, 1, 256, ck);
        GdnStepKA sk{s.conv, s.ba, l.dt.va, l.a.va, l.ssm_state, s.qkvz + uint64_t(conv_dim) * 4, l.ssmn.va, s.o,
                     m > 1 ? l.ssm_rec : 0, uint32_t(hp_.ssm_groups), uint32_t(hp_.ssm_dt_rank), hp_.eps, m,
                     conv_dim, l.ba.rows, l.qkvz.rows, vdim};
        launch(g, "vj_q4x_gdn_step", hp_.ssm_dt_rank, 1, 128, sk);
        gemvm(g, l.ssm_out, s.o, s.out, m, vdim, E);
        if (m == 1) tr(g, "linear_attn_out" + sfx, s.out, E);
    } else {
        const uint32_t qd = uint32_t(hp_.n_head * hp_.head_dim);
        gemvm(g, l.wq, s.cur, s.qf, m, E, l.wq.rows);
        gemvm(g, l.wk, s.cur, s.kc, m, E, l.wk.rows);
        gemvm(g, l.wv, s.cur, s.vc, m, E, l.wv.rows);
        AttnPrepKA pk{s.qf, s.kc, s.vc, l.qn.va, l.kn.va, s.q, s.ga, l.kcache, l.vcache, uint32_t(hp_.n_head),
                      uint32_t(hp_.n_head_kv), uint32_t(hp_.head_dim), uint32_t(hp_.n_rot), uint32_t(pos),
                      uint32_t(pos), hp_.rope_base, hp_.eps};
        launch(g, "vj_q4x_attn_prep", hp_.n_head + hp_.n_head_kv, m, 256, pk);
        AttnKA ak{s.q, s.ga, l.kcache, l.vcache, s.ao, uint32_t(hp_.n_head), uint32_t(hp_.n_head_kv),
                  uint32_t(hp_.head_dim), uint32_t(pos + 1), 1.0f / std::sqrt(float(hp_.head_dim)), 0};
        launch(g, "vj_q4x_attn", hp_.n_head, m, 256, ak);
        gemvm(g, l.wo, s.ao, s.out, m, qd, E);
        if (m == 1) tr(g, "attn_output" + sfx, s.out, E);
    }
    hc_combine(g, s.res, s.out, s.li + uint64_t(l.adinj.rows - H) * 4, l.adinj.rows, m);
    hc_mix(g, s.res, l.fn, l.fdinj, l.fup, m);
    if (m == 1) tr(g, "hc_mixed#2" + sfx, s.cur, E);
    // MoE: router + top-8 on device, routed experts per (token, slot), gated shared expert
    const uint32_t ff = uint32_t(hp_.n_ff_exp), nu = uint32_t(hp_.n_expert_used), ne = uint32_t(hp_.n_expert);
    gemvm(g, l.router, s.cur, s.rl, m, E, ne);
    RouterKA rk{s.rl, s.ids, s.w, ne, nu};
    launch(g, "vj_q4x_moe_router", m, 1, 256, rk);
    gemvs(g, l.gexp, ff, s.cur, s.g, s.ids, m * nu, nu, E, ff);
    gemvs(g, l.uexp, ff, s.cur, s.u, s.ids, m * nu, nu, E, ff);
    SwigluKA sw{s.g, s.u, m * nu * ff, 0};
    launch(g, "vj_q4x_swiglu", (m * nu * ff + 255) / 256, 1, 256, sw);
    gemvs(g, l.dexp, E, s.g, s.d, s.ids, m * nu, 1, ff, E);
    uint64_t sd = 0, sgv = 0;
    if (l.ush.va) {
        const uint32_t fs = uint32_t(hp_.n_ff_shexp);
        gemvm(g, l.gsh, s.cur, s.gs, m, E, fs);
        gemvm(g, l.ush, s.cur, s.us, m, E, fs);
        SwigluKA s2{s.gs, s.us, m * fs, 0};
        launch(g, "vj_q4x_swiglu", (m * fs + 255) / 256, 1, 256, s2);
        gemvm(g, l.dsh, s.gs, s.ds, m, fs, E);
        gemvm(g, l.shg, s.cur, s.sg, m, E, 1);
        sd = s.ds;
        sgv = s.sg;
    }
    MoeCombineKA mk{s.d, s.w, sd, sgv, s.ffn, E, nu, m, 0};
    launch(g, "vj_q4x_moe_combine", (m * E + 255) / 256, 1, 256, mk);
    if (m == 1) tr(g, "ffn_out" + sfx, s.ffn, E);
    hc_combine(g, s.res, s.ffn, s.li + uint64_t(l.fdinj.rows - H) * 4, l.fdinj.rows, m);
    if (m == 1) tr(g, "l_last" + sfx, s.res, D);
}

std::vector<Runner::Pick> Runner::forward(const int32_t* tok, int m, bool full_logits) {
    if (m < 1 || m > int(kMaxVerify)) die("forward: bad token count");
    const int64_t pos = n_past();
    if (pos + m > ctx_) die("context full (--ctx)");
    toks_.insert(toks_.end(), tok, tok + m);
    const uint32_t E = hp_.n_embd, H = hp_.hc, D = E * H;
    std::vector<float> res(size_t(m) * D);
    for (int t = 0; t < m; ++t) {
        float* r = res.data() + size_t(t) * D;
        ref_.embed(tok[t], r);
        for (uint32_t s = 1; s < H; ++s) std::memcpy(r + s * E, r, E * 4);
    }
    int g = L_[0].gpu;
    check(rt_.upload_to_vram(g, sc_[g].res, res.data(), res.size() * 4), "upload residual");
    auto hop = [&](int to) {
        sync(g);
        check(rt_.download_from_vram(g, res.data(), sc_[g].res, res.size() * 4), "residual down");
        g = to;
        check(rt_.upload_to_vram(g, sc_[g].res, res.data(), res.size() * 4), "residual up");
    };
    for (int il = 0; il < hp_.n_layer; ++il) {
        if (L_[il].gpu != g) hop(L_[il].gpu);
        layer(il, pos, uint32_t(m));
        if (nanchk_) nan_check(g, il, pos, m);
    }
    if (g != n_gpu_ - 1) hop(n_gpu_ - 1);
    Scratch& s = sc_[g];
    if (has_mtp_) copy(g, s.hbuf + uint64_t(D) * 4, s.res, uint32_t(m) * D);  // h rows 1..m
    head(g, s.res, hn_, hdown_, hup_, uint32_t(m));
    std::vector<Pick> p = picks(g, uint32_t(m));
    for (const Pick& k : p)
        if (k.id < 0 || k.id >= hp_.n_vocab || !std::isfinite(k.val)) die("non-finite logits (argmax sentinel)");
    if (full_logits) logits_ = fetch(g, s.logits, size_t(m) * hp_.n_vocab);  // all m rows
    return p;
}

void Runner::commit(int m, int keep) {
    if (keep < 1 || keep > m) die("commit: bad keep");
    if (nanchk_) std::fprintf(stderr, "[q4nan] commit pos %lld m %d keep %d\n", (long long)n_past(), m, keep);
    toks_.resize(toks_.size() - size_t(m - keep));
    if (keep == m) return;
    const uint64_t conv_dim = 2ull * hp_.ssm_state * hp_.ssm_groups + uint64_t(hp_.ssm_state) * hp_.ssm_dt_rank;
    const uint64_t ssm_n = uint64_t(hp_.ssm_dt_rank) * hp_.ssm_state * hp_.ssm_state;
    const uint64_t r = uint64_t(keep - 1);
    for (int il = 0; il < hp_.n_layer; ++il) {
        const LayerW& l = L_[il];
        if (hp_.recurrent[il]) {
            copy(l.gpu, l.conv_state, l.conv_rec + r * 3 * conv_dim * 4, uint32_t(3 * conv_dim));
            copy(l.gpu, l.ssm_state, l.ssm_rec + r * ssm_n * 4, uint32_t(ssm_n));
        }
        if (il == hp_.ple_layer) {
            const uint64_t hn = uint64_t((hp_.ple_conv - 1) * hp_.ple_ngram) * hp_.n_embd * hp_.hc;
            copy(l.gpu, l.ple_hist, l.ple_rec + r * hn * 4, uint32_t(hn));
        }
    }
    // the copies are queued ahead of the next forward on every card (in-order queues with barriers)
}

Runner::Pick Runner::mtp(const int32_t* tok, int64_t pos0, int n, bool chained) {
    if (!has_mtp_) die("model has no MTP block");
    const int il = hp_.n_layer, g = n_gpu_ - 1;
    const LayerW& l = L_[il];
    Scratch& s = sc_[g];
    const uint32_t E = hp_.n_embd, H = hp_.hc, D = E * H;
    Pick last{};
    for (int c0 = 0; c0 < n; c0 += int(kMaxVerify)) {
        const uint32_t cn = uint32_t(std::min(n - c0, int(kMaxVerify)));
        if (pos0 + c0 + cn > ctx_) die("context full (--ctx)");
        std::vector<float> e(size_t(cn) * E);
        for (uint32_t t = 0; t < cn; ++t) ref_.embed(tok[c0 + t], e.data() + size_t(t) * E);
        sync(g);
        check(rt_.upload_to_vram(g, s.mtp_e, e.data(), e.size() * 4), "mtp embed");
        // res[t][s] = eh_proj . [enorm(e_t) ; hnorm(h_t)_s]
        const uint64_t h = chained ? s.mtp_h : s.hbuf + uint64_t(c0) * D * 4;
        rms(g, s.mtp_e, s.mtp_en, l.enorm.va, E, cn, 1);
        rms(g, h, s.hnormed, l.hnorm.va, E, cn * H, H);
        for (uint32_t t = 0; t < cn; ++t)
            for (uint32_t st = 0; st < H; ++st) {
                const uint64_t row = (uint64_t(t) * H + st) * 2 * E;
                copy(g, s.cat + row * 4, s.mtp_en + uint64_t(t) * E * 4, E);
                copy(g, s.cat + (row + E) * 4, s.hnormed + (uint64_t(t) * D + uint64_t(st) * E) * 4, E);
            }
        gemvs(g, l.eh_proj, E, s.cat, s.res, 0, cn * H, 0, 2 * E, E);
        layer(il, pos0 + c0, cn);
        const uint64_t lr = s.res + uint64_t(cn - 1) * D * 4;
        copy(g, s.mtp_h, lr, D);  // the next chained draft reads this residual as its h
        head(g, lr, l.mhn, l.mhdown, l.mhup, 1);
        last = picks(g, 1)[0];
        if (last.id < 0 || last.id >= hp_.n_vocab || !std::isfinite(last.val)) die("non-finite MTP logits");
    }
    return last;
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <model.GGUF> --hsaco DIR --tokens ID,... [--n 32] [--ctx 2048] [--top 5] "
                             "[--json-out FILE] [--trace FILE] [--check-ref] [--threads N] [--mtp K]\n", argv[0]);
        return 2;
    }
    try {
        std::string model = argv[1], hsaco, json_out, trace_path;
        std::vector<int32_t> prompt;
        int n_gen = 32, ctx = 2048, threads = 0, mtp_k = 0, chunk_arg = 0;
        bool check_ref = false;
        for (int i = 2; i < argc; ++i) {
            auto next = [&]() -> std::string { if (i + 1 >= argc) die(std::string("missing value for ") + argv[i]); return argv[++i]; };
            const std::string a = argv[i];
            if (a == "--hsaco") hsaco = next();
            else if (a == "--tokens") prompt = parse_ids(next());
            else if (a == "--n") n_gen = std::atoi(next().c_str());
            else if (a == "--ctx") ctx = std::atoi(next().c_str());
            else if (a == "--top") next();  // kept for compatibility: picks are greedy argmax on device
            else if (a == "--json-out") json_out = next();
            else if (a == "--trace") trace_path = next();
            else if (a == "--check-ref") check_ref = true;
            else if (a == "--threads") threads = std::atoi(next().c_str());
            else if (a == "--mtp") mtp_k = std::atoi(next().c_str());
            else if (a == "--chunk") chunk_arg = std::atoi(next().c_str());  // prompt tokens per trunk pass
            else die("unknown argument " + a);
        }
        if (hsaco.empty() || prompt.empty()) die("--hsaco and --tokens are required");
        RefOptions ro;
        ro.load_mtp = false;
        ro.threads = threads;
        Qwen4ExpRef ref;
        if (!ref.open(model, ro)) die("open: " + ref.error());
        std::unique_ptr<Qwen4ExpRef> cpu;
        if (check_ref) {
            cpu = std::make_unique<Qwen4ExpRef>();
            if (!cpu->open(model, ro)) die("open ref: " + cpu->error());
        }
        Runner run(ref, hsaco, ctx);
        run.set_trace(!trace_path.empty());
        if (mtp_k < 0 || mtp_k + 1 > int(kMaxVerify)) die("--mtp K must be 0..3 (K + 1 tokens per verify pass)");
        if (mtp_k > 0 && !run.has_mtp()) die("--mtp: the model has no MTP block");
        if (mtp_k > 0 && check_ref) die("--check-ref runs plain decoding (drop --mtp)");
        const int MV = int(kMaxVerify);

        std::vector<int32_t> gen;
        std::vector<float> gen_val;
        double max_abs = 0, sum_abs = 0;
        int n_cmp = 0, top1_same = 0, passes = 0, rounds = 0, drafted = 0, accepted = 0;
        std::vector<int> accept_hist(size_t(mtp_k) + 1, 0);
        auto compare = [&](const std::vector<float>& a, const std::vector<float>& b) {
            double m = 0, s = 0;
            for (size_t i = 0; i < a.size(); ++i) { const double d = std::fabs(double(a[i]) - b[i]); m = std::max(m, d); s += d; }
            max_abs = std::max(max_abs, m);
            sum_abs += s / a.size();
            ++n_cmp;
            if (topk(a, 1)[0] == topk(b, 1)[0]) ++top1_same;
        };
        auto emit = [&](const Runner::Pick& p) {
            if (int(gen.size()) >= n_gen) return;
            std::printf("%3zu %7d  %d:%.4f\n", gen.size(), p.id, p.id, p.val);
            std::fflush(stdout);
            gen.push_back(p.id);
            gen_val.push_back(p.val);
        };

        const auto t0 = std::chrono::steady_clock::now();
        Runner::Pick y{};
        // ---- prompt: chunks of kMaxVerify tokens (lockstep check: one token per pass)
        const int chunk = chunk_arg > 0 ? std::min(chunk_arg, MV) : (check_ref ? 1 : MV);
        const size_t V = size_t(ref.hparams().n_vocab);
        for (size_t c0 = 0; c0 < prompt.size(); c0 += size_t(chunk)) {
            const int cn = int(std::min(prompt.size() - c0, size_t(chunk)));
            const int64_t p0 = run.n_past();
            const auto pk = run.forward(prompt.data() + c0, cn, check_ref);
            ++passes;
            if (cpu)  // every row of a batched pass against the CPU reference stepping token by token
                for (int t = 0; t < cn; ++t)
                    compare(std::vector<float>(run.logits().begin() + long(t * V), run.logits().begin() + long((t + 1) * V)),
                            cpu->step(prompt[c0 + size_t(t)]));
            if (c0 == 0 && !trace_path.empty()) run.set_trace(false);  // trace the first token only
            y = pk[size_t(cn - 1)];
            if (mtp_k > 0 && c0 + size_t(cn) < prompt.size()) {  // MTP catch-up over the chunk, rows 0..cn-1
                run.mtp(prompt.data() + c0, p0, cn, false);
                run.shift_h(cn);
            }
        }
        const auto t1 = std::chrono::steady_clock::now();
        emit(y);
        // ---- generation
        std::vector<int32_t> pend;  // tokens of the last trunk pass still owed an MTP catch-up (prompt tail first)
        if (mtp_k > 0) {
            const size_t tail = prompt.size() - ((prompt.size() - 1) / size_t(MV)) * size_t(MV);
            pend.assign(prompt.end() - long(tail), prompt.end());
        }
        while (int(gen.size()) < n_gen) {
            std::vector<int32_t> T{y.id};
            if (mtp_k > 0) {
                // catch-up: pend at its positions with trunk rows 0..|pend|-1, then y with row |pend| -> draft 1
                const int64_t p0 = run.n_past() - int64_t(pend.size());
                std::vector<int32_t> cu(pend);
                cu.push_back(y.id);
                Runner::Pick d = run.mtp(cu.data(), p0, int(cu.size()), false);
                run.shift_h(int(pend.size()));
                T.push_back(d.id);
                for (int j = 1; j < mtp_k; ++j) {
                    d = run.mtp(&T.back(), run.n_past() + j, 1, true);
                    T.push_back(d.id);
                }
            }
            const int m = int(T.size());
            const auto pk = run.forward(T.data(), m, check_ref);
            ++passes;
            if (cpu) compare(run.logits(), cpu->step(T[0]));
            int a = 0;
            while (a + 1 < m && T[size_t(a + 1)] == pk[size_t(a)].id) ++a;
            run.commit(m, a + 1);
            if (mtp_k > 0) {
                ++rounds;
                drafted += m - 1;
                accepted += a;
                ++accept_hist[size_t(a)];
                pend.assign(T.begin(), T.begin() + a + 1);
            }
            for (int j = 1; j <= a; ++j) emit(Runner::Pick{T[size_t(j)], pk[size_t(j - 1)].val});
            y = pk[size_t(a)];
            emit(y);
        }
        const auto t2 = std::chrono::steady_clock::now();
        run.prof_dump();
        const double pp = std::chrono::duration<double>(t1 - t0).count(), tg = std::chrono::duration<double>(t2 - t1).count();
        const double tps = (n_gen - 1) / std::max(tg, 1e-9);
        std::fprintf(stderr, "[q4gpu] prompt %zu tok in %.2fs (%.1f tok/s), %d gen in %.2fs (%.2f tok/s), %d trunk passes%s\n",
                     prompt.size(), pp, prompt.size() / std::max(pp, 1e-9), n_gen, tg, tps, passes,
                     cpu ? " [lockstep with CPU ref: timing not meaningful]" : "");
        if (mtp_k > 0) {
            std::fprintf(stderr, "[q4gpu] MTP K=%d batched verify: draft accept %d/%d (%.1f %%), mean_accept %.3f drafts/pass, "
                                 "%.3f tokens/pass; accept histogram",
                         mtp_k, accepted, drafted, 100.0 * accepted / std::max(1, drafted),
                         double(accepted) / std::max(1, rounds), double(accepted + rounds) / std::max(1, rounds));
            for (size_t i = 0; i < accept_hist.size(); ++i) std::fprintf(stderr, " a=%zu:%d", i, accept_hist[i]);
            std::fprintf(stderr, "\n");
        }
        if (cpu)
            std::fprintf(stderr, "[q4gpu] vs CPU reference over %d steps: top1 agree %d/%d, max |dlogit| %.4f, mean |dlogit| %.5f\n",
                         n_cmp, top1_same, n_cmp, max_abs, sum_abs / std::max(1, n_cmp));
        if (!trace_path.empty()) {
            FILE* f = std::fopen(trace_path.c_str(), "w");
            if (!f) die("cannot write " + trace_path);
            for (const auto& [n, v] : run.trace_points()) {
                double s = 0;
                for (float x : v) s += x;
                std::fprintf(f, "%s %.6f\n", n.c_str(), s);
            }
            for (const auto& [n, v] : run.trace_points()) {
                if (v.size() < 6) continue;
                const size_t m = v.size();
                std::fprintf(f, "EL %s 0 %.4f %.4f %.4f %.4f %.4f %.4f\n", n.c_str(), v[0], v[1], v[2], v[m - 3], v[m - 2], v[m - 1]);
            }
            std::fclose(f);
        }
        if (!json_out.empty()) {
            FILE* f = std::fopen(json_out.c_str(), "w");
            if (!f) die("cannot write " + json_out);
            std::fprintf(f, "{\"engine\":\"vegajet-qwen4exp-gpu-v1\",\"gpus\":%d,\"prompt\":[", run.n_gpu());
            for (size_t i = 0; i < prompt.size(); ++i) std::fprintf(f, "%s%d", i ? "," : "", prompt[i]);
            std::fprintf(f, "],\"tokens\":[");
            for (size_t i = 0; i < gen.size(); ++i) std::fprintf(f, "%s%d", i ? "," : "", gen[i]);
            std::fprintf(f, "],\"tg_tok_s\":%.4f,\"pp_s\":%.4f,\"passes\":%d,\"lockstep_ref\":%s,\"mtp_k\":%d,"
                            "\"mtp_drafted\":%d,\"mtp_accepted\":%d,\"mtp_rounds\":%d}\n",
                         tps, pp, passes, cpu ? "true" : "false", mtp_k, drafted, accepted, rounds);
            std::fclose(f);
        }
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "vj_qwen4exp_gpu: %s\n", e.what());
        return 1;
    }
}

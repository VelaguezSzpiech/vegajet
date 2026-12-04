// SPDX-License-Identifier: AGPL-3.0-only
// vj_qwen4exp_gpu: Qwen4Exp (Qwen4-35B-A3B) decode on gfx906 through VegaJet's own KFD runtime (milestone 3 v1).
//   vj_qwen4exp_gpu <model-00001-of-N.GGUF> --hsaco <dir> --tokens ID,ID,... [--n 32] [--ctx 2048] [--top 5]
//                   [--json-out FILE] [--trace FILE] [--check-ref]
// Layers are split over the visible GPUs (--gpu / VJ_GPU_DEVICES) by weight bytes; the residual hops between
// cards through the host. The token embedding and the 20 GB PLE table stay in host RAM (the PLE rows of each
// token are gathered on the host and uploaded). --check-ref runs the CPU reference (models/qwen4exp/qwen4exp_ref)
// in lockstep and reports the logit error per step. v1 limits: one sequence, context <= 8192 cells with dense
// attention (exact while the QSA top-k covers every block, i.e. up to 2048 + 3 tokens), no MTP, no batching.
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
};

struct Scratch {  // per GPU
    uint64_t res, xn, li, gate, cur, qkvz, ba, conv, o, out, qf, kc, vc, q, ga, ao, rl, ids, w, g, u, d, gs, us, ds,
        sg, ffn, pkey, pval, emb, hlo, logits;
    uint64_t hlast = 0, mtp_h = 0, cat = 0, mtp_e = 0, mtp_en = 0, hnormed = 0;  // MTP (last GPU)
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
                                  "vj_q4x_ple_post", "kfd_memcpy_u32"}) {
                const kfd::LoadedKernel* k = rt_.get_kernel(g, n);
                if (!k) die(std::string("kernel missing: ") + n);
                kern_[g][n] = k;
            }
        }
        upload_all();
    }

    const std::vector<float>& step(int32_t token);
    // MTP (llama.cpp draft-mtp semantics): the MTP block at position `pos` reads token x_pos and the hidden state
    // h_{pos-1}: from_trunk = the trunk residual of the last step(), else the MTP's own residual of the previous
    // mtp() call (chained drafting). Writes the MTP KV cell `pos`; returns draft logits for position pos + 1.
    const std::vector<float>& mtp(int32_t token, int64_t pos, bool from_trunk);
    bool has_mtp() const { return has_mtp_; }
    void rollback(int64_t n_past) { toks_.resize(static_cast<size_t>(n_past)); }
    void set_trace(bool on) { trace_ = on; }
    const std::vector<std::pair<std::string, std::vector<float>>>& trace_points() const { return tp_; }
    void clear_trace() { tp_.clear(); }
    int n_gpu() const { return n_gpu_; }
    const std::vector<int>& layer_gpu() const { return lgpu_; }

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
        check(rt_.upload_to_vram(g, w.va, v.data, bytes), name.c_str());
        uploaded_ += bytes;
        return w;
    }

    void upload_all() {
        const auto t0 = std::chrono::steady_clock::now();
        has_mtp_ = hp_.n_layer_all > hp_.n_layer && tensor_bytes(bn(hp_.n_layer, "nextn.eh_proj.weight")) > 0;
        const int n_up = has_mtp_ ? hp_.n_layer + 1 : hp_.n_layer;
        L_.resize(static_cast<size_t>(n_up));
        if (has_mtp_) lgpu_.push_back(n_gpu_ - 1);
        const int E = hp_.n_embd, D = hp_.hc * E;
        const int conv_dim = 2 * hp_.ssm_state * hp_.ssm_groups + hp_.ssm_state * hp_.ssm_dt_rank;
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
                l.qkvz = up(g, bn(il, "attn_qkv_gate.weight"));
                l.ba = up(g, bn(il, "ssm_beta_alpha.weight"));
                l.conv = up(g, bn(il, "ssm_conv1d.weight"));
                l.dt = up(g, bn(il, "ssm_dt.bias"));
                l.a = up(g, bn(il, "ssm_a"));
                l.ssmn = up(g, bn(il, "ssm_norm.weight"));
                l.ssm_out = up(g, bn(il, "ssm_out.weight"));
                if (l.conv.type != kTypeF32 || l.dt.type != kTypeF32 || l.a.type != kTypeF32 || l.ssmn.type != kTypeF32)
                    die("v1 expects F32 GDN conv/dt/a/norm tensors");
                l.conv_state = alloc(g, 3ull * conv_dim * 4);
                zero(g, l.conv_state, 3ull * conv_dim * 4);
                const uint64_t sb = uint64_t(hp_.ssm_dt_rank) * hp_.ssm_state * hp_.ssm_state * 4;
                l.ssm_state = alloc(g, sb);
                zero(g, l.ssm_state, sb);
            } else {
                l.wq = up(g, bn(il, "attn_q.weight"));
                l.wk = up(g, bn(il, "attn_k.weight"));
                l.wv = up(g, bn(il, "attn_v.weight"));
                l.wo = up(g, bn(il, "attn_output.weight"));
                l.qn = up(g, bn(il, "attn_q_norm.weight"));
                l.kn = up(g, bn(il, "attn_k_norm.weight"));
                const uint64_t kb = uint64_t(ctx_) * hp_.n_head_kv * hp_.head_dim * 2;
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
        for (int g = 0; g < n_gpu_; ++g) {
            Scratch& s = sc_[g];
            auto f = [&](uint64_t n) { return alloc(g, n * 4); };
            const uint64_t ff = uint64_t(hp_.n_ff_exp), nu = uint64_t(hp_.n_expert_used);
            s.res = f(D); s.xn = f(D); s.li = f(512); s.gate = f(D); s.cur = f(E); s.qkvz = f(4 * E + 8 * E);
            s.ba = f(256); s.conv = f(conv_dim); s.o = f(hp_.ssm_state * hp_.ssm_dt_rank); s.out = f(E);
            s.qf = f(2ull * hp_.n_head * hp_.head_dim); s.kc = f(uint64_t(hp_.n_head_kv) * hp_.head_dim);
            s.vc = f(uint64_t(hp_.n_head_kv) * hp_.head_dim); s.q = f(uint64_t(hp_.n_head) * hp_.head_dim);
            s.ga = f(uint64_t(hp_.n_head) * hp_.head_dim); s.ao = f(uint64_t(hp_.n_head) * hp_.head_dim);
            s.rl = f(hp_.n_expert); s.ids = f(64); s.w = f(64); s.g = f(nu * ff); s.u = f(nu * ff);
            s.d = f(nu * E); s.gs = f(hp_.n_ff_shexp); s.us = f(hp_.n_ff_shexp); s.ds = f(E); s.sg = f(64);
            s.ffn = f(E); s.pkey = f(D); s.pval = f(E); s.emb = f(uint64_t(hp_.ple_heads) * hp_.ple_dim + 64);
            s.hlo = f(512); s.logits = g == last ? f(hp_.n_vocab) : 0;
            if (g == last && has_mtp_) {
                s.hlast = f(D); s.mtp_h = f(D); s.cat = f(2ull * D); s.mtp_e = f(E); s.mtp_en = f(E);
                s.hnormed = f(D);
                zero(g, s.hlast, uint64_t(D) * 4);  // h_{-1} = 0, as llama.cpp's pending_h
            }
        }
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::fprintf(stderr, "\n[q4gpu] upload %.1f GiB in %.1fs\n", uploaded_ / 1073741824.0, s);
    }

    // ---- dispatch helpers ---------------------------------------------------------------------------------------
    template <class KA>
    void launch(int g, const char* k, uint32_t gx, uint32_t gy, uint32_t bx, const KA& ka) {
        check(rt_.enqueue_kernel(g, *kern_[g][k], gx * bx, gy, 1, bx, 1, 1, &ka, sizeof(ka), true), k);
    }
    void gemv(int g, const Gw& w, uint64_t x, uint64_t y, uint32_t rows, float scale = 1.0f, uint64_t row0 = 0,
              uint64_t ids = 0, uint32_t slots = 1, uint32_t xs = 0, uint32_t ys = 0, bool accumulate = false) {
        GemvKA k{w.va, x, y, ids, row0, rows, w.cols, w.type, w.row_bytes, xs, ys, accumulate ? 1u : 0u, scale};
        launch(g, "vj_q4x_gemv", (rows + 3) / 4, slots, 256, k);
    }
    void rms(int g, uint64_t x, uint64_t y, uint64_t w, uint32_t n, uint32_t groups) {
        RmsKA k{x, y, w, n, n, hp_.eps, 0};
        launch(g, "vj_q4x_rms_groups", groups, 1, 256, k);
    }
    // hc_mix: cur = mixed stream, li[n_lo .. n_lo+hc) = inject (already scaled by 1/hc)
    void hc_mix(int g, uint64_t res, const Gw& norm, const Gw& dinj, const Gw& upw, uint64_t cur) {
        Scratch& s = sc_[g];
        const uint32_t E = hp_.n_embd, H = hp_.hc;
        rms(g, res, s.xn, norm.va, E, H);
        gemv(g, dinj, s.xn, s.li, dinj.rows, 1.0f / float(H));
        ScaleSiluKA ss{s.li, dinj.rows, uint32_t(hp_.hc_lr), 1.0f, 0};
        launch(g, "vj_q4x_scale_silu", (dinj.rows + 255) / 256, 1, 256, ss);
        gemv(g, upw, s.li, s.gate, upw.rows);  // up reads the first hc_lr entries
        HcMixOutKA hm{s.xn, s.gate, cur, E, H};
        launch(g, "vj_q4x_hc_mix_out", (E + 255) / 256, 1, 256, hm);
    }
    void hc_combine(int g, uint64_t res, uint64_t out, uint64_t inject) {
        HcCombineKA k{res, out, inject, uint32_t(hp_.n_embd), uint32_t(hp_.hc)};
        launch(g, "vj_q4x_hc_combine", (hp_.n_embd * hp_.hc + 255) / 256, 1, 256, k);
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

    void layer(int il, int64_t pos);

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
    std::vector<int32_t> toks_;
    std::vector<float> logits_;
    bool trace_ = false;
    std::vector<std::pair<std::string, std::vector<float>>> tp_;
    bool has_mtp_ = false;
    std::vector<float> mlogits_;
    void copy(int g, uint64_t dst, uint64_t src, uint32_t n_floats) {
        struct { uint64_t dst, src, n_u32; } ka{dst, src, n_floats};
        check(rt_.enqueue_kernel(g, *kern_[g]["kfd_memcpy_u32"], ((n_floats + 255) / 256) * 256, 1, 1, 256, 1, 1,
                                 &ka, sizeof(ka), true), "copy");
    }
};

void Runner::layer(int il, int64_t pos) {
    const LayerW& l = L_[il];
    const int g = l.gpu;
    Scratch& s = sc_[g];
    const uint32_t E = hp_.n_embd, H = hp_.hc, D = E * H;
    const std::string sfx = "-" + std::to_string(il);
    if (il == hp_.ple_layer) {
        const uint32_t pe = uint32_t(hp_.ple_heads * hp_.ple_dim);
        std::vector<float> emb(pe);
        ref_.ple_embedding(toks_.data(), pos, emb.data());
        sync(g);
        check(rt_.upload_to_vram(g, s.emb, emb.data(), pe * 4), "ple emb");
        gemv(g, l.pkey, s.emb, s.pkey, l.pkey.rows);
        gemv(g, l.pval, s.emb, s.pval, l.pval.rows);
        PlePostKA k{s.pkey, s.pval, s.res, l.pnk.va, l.pnq.va, l.pnc.va, l.pconv.va, l.ple_hist, E, H,
                    uint32_t(hp_.ple_conv), uint32_t(hp_.ple_ngram), hp_.eps, 0};
        launch(g, "vj_q4x_ple_post", H, 1, 256, k);
        tr(g, "ple_out" + sfx, s.res, D);
    }
    hc_mix(g, s.res, l.an, l.adinj, l.aup, s.cur);
    tr(g, "hc_mixed" + sfx, s.cur, E);
    const uint64_t inj_a = s.li + uint64_t(l.adinj.rows - H) * 4;
    if (hp_.recurrent[il]) {
        const uint32_t conv_dim = uint32_t(2 * hp_.ssm_state * hp_.ssm_groups + hp_.ssm_state * hp_.ssm_dt_rank);
        gemv(g, l.qkvz, s.cur, s.qkvz, l.qkvz.rows);
        gemv(g, l.ba, s.cur, s.ba, l.ba.rows);
        GdnConvKA ck{s.qkvz, l.conv_state, l.conv.va, s.conv, conv_dim, 0};
        launch(g, "vj_q4x_gdn_conv", (conv_dim + 255) / 256, 1, 256, ck);
        GdnStepKA sk{s.conv, s.ba, l.dt.va, l.a.va, l.ssm_state, s.qkvz + uint64_t(conv_dim) * 4, l.ssmn.va, s.o,
                     uint32_t(hp_.ssm_groups), uint32_t(hp_.ssm_dt_rank), hp_.eps, 0};
        launch(g, "vj_q4x_gdn_step", hp_.ssm_dt_rank, 1, 128, sk);
        gemv(g, l.ssm_out, s.o, s.out, l.ssm_out.rows);
        tr(g, "linear_attn_out" + sfx, s.out, E);
    } else {
        gemv(g, l.wq, s.cur, s.qf, l.wq.rows);
        gemv(g, l.wk, s.cur, s.kc, l.wk.rows);
        gemv(g, l.wv, s.cur, s.vc, l.wv.rows);
        AttnPrepKA pk{s.qf, s.kc, s.vc, l.qn.va, l.kn.va, s.q, s.ga, l.kcache, l.vcache, uint32_t(hp_.n_head),
                      uint32_t(hp_.n_head_kv), uint32_t(hp_.head_dim), uint32_t(hp_.n_rot), uint32_t(pos),
                      uint32_t(pos), hp_.rope_base, hp_.eps};
        launch(g, "vj_q4x_attn_prep", hp_.n_head + hp_.n_head_kv, 1, 256, pk);
        AttnKA ak{s.q, s.ga, l.kcache, l.vcache, s.ao, uint32_t(hp_.n_head), uint32_t(hp_.n_head_kv),
                  uint32_t(hp_.head_dim), uint32_t(pos + 1), 1.0f / std::sqrt(float(hp_.head_dim)), 0};
        launch(g, "vj_q4x_attn", hp_.n_head, 1, 256, ak);
        gemv(g, l.wo, s.ao, s.out, l.wo.rows);
        tr(g, "attn_output" + sfx, s.out, E);
    }
    hc_combine(g, s.res, s.out, inj_a);
    hc_mix(g, s.res, l.fn, l.fdinj, l.fup, s.cur);
    tr(g, "hc_mixed#2" + sfx, s.cur, E);
    // MoE
    const uint32_t ff = uint32_t(hp_.n_ff_exp), nu = uint32_t(hp_.n_expert_used);
    gemv(g, l.router, s.cur, s.rl, l.router.rows);
    RouterKA rk{s.rl, s.ids, s.w, uint32_t(hp_.n_expert), nu};
    launch(g, "vj_q4x_moe_router", 1, 1, 256, rk);
    gemv(g, l.gexp, s.cur, s.g, ff, 1.0f, 0, s.ids, nu, 0, ff);
    gemv(g, l.uexp, s.cur, s.u, ff, 1.0f, 0, s.ids, nu, 0, ff);
    SwigluKA sw{s.g, s.u, nu * ff, 0};
    launch(g, "vj_q4x_swiglu", (nu * ff + 255) / 256, 1, 256, sw);
    gemv(g, l.dexp, s.g, s.d, E, 1.0f, 0, s.ids, nu, ff, E);
    uint64_t sd = 0, sgv = 0;
    if (l.ush.va) {
        const uint32_t fs = uint32_t(hp_.n_ff_shexp);
        gemv(g, l.gsh, s.cur, s.gs, fs);
        gemv(g, l.ush, s.cur, s.us, fs);
        SwigluKA s2{s.gs, s.us, fs, 0};
        launch(g, "vj_q4x_swiglu", (fs + 255) / 256, 1, 256, s2);
        gemv(g, l.dsh, s.gs, s.ds, E);
        gemv(g, l.shg, s.cur, s.sg, 1);
        sd = s.ds;
        sgv = s.sg;
    }
    MoeCombineKA mk{s.d, s.w, sd, sgv, s.ffn, E, nu};
    launch(g, "vj_q4x_moe_combine", (E + 255) / 256, 1, 256, mk);
    tr(g, "ffn_out" + sfx, s.ffn, E);
    hc_combine(g, s.res, s.ffn, s.li + uint64_t(l.fdinj.rows - H) * 4);
    tr(g, "l_last" + sfx, s.res, D);
}

const std::vector<float>& Runner::step(int32_t token) {
    const int64_t pos = static_cast<int64_t>(toks_.size());
    if (pos >= ctx_) die("context full (--ctx)");
    toks_.push_back(token);
    const uint32_t E = hp_.n_embd, H = hp_.hc, D = E * H;
    std::vector<float> res(D);
    ref_.embed(token, res.data());
    for (uint32_t s = 1; s < H; ++s) std::memcpy(res.data() + s * E, res.data(), E * 4);
    int g = L_[0].gpu;
    check(rt_.upload_to_vram(g, sc_[g].res, res.data(), D * 4), "upload residual");
    for (int il = 0; il < hp_.n_layer; ++il) {
        if (L_[il].gpu != g) {  // hop the residual to the next card through the host
            sync(g);
            check(rt_.download_from_vram(g, res.data(), sc_[g].res, D * 4), "residual down");
            g = L_[il].gpu;
            check(rt_.upload_to_vram(g, sc_[g].res, res.data(), D * 4), "residual up");
        }
        layer(il, pos);
    }
    const int last = n_gpu_ - 1;
    if (g != last) {
        sync(g);
        check(rt_.download_from_vram(g, res.data(), sc_[g].res, D * 4), "residual down");
        g = last;
        check(rt_.upload_to_vram(g, sc_[g].res, res.data(), D * 4), "residual up");
    }
    Scratch& s = sc_[g];
    if (has_mtp_) copy(g, s.hlast, s.res, D);  // h_pos for the MTP catch-up of the next token
    // final hyper-connection head mixer (no inject) + LM head
    rms(g, s.res, s.xn, hn_.va, E, H);
    gemv(g, hdown_, s.xn, s.hlo, hdown_.rows, 1.0f / float(H));
    ScaleSiluKA ss{s.hlo, hdown_.rows, hdown_.rows, 1.0f, 0};
    launch(g, "vj_q4x_scale_silu", (hdown_.rows + 255) / 256, 1, 256, ss);
    gemv(g, hup_, s.hlo, s.gate, hup_.rows);
    HcMixOutKA hm{s.xn, s.gate, s.cur, E, H};
    launch(g, "vj_q4x_hc_mix_out", (E + 255) / 256, 1, 256, hm);
    tr(g, "result_norm", s.cur, E);
    gemv(g, out_, s.cur, s.logits, out_.rows);
    sync(g);
    logits_ = fetch(g, s.logits, size_t(hp_.n_vocab));
    return logits_;
}

const std::vector<float>& Runner::mtp(int32_t token, int64_t pos, bool from_trunk) {
    if (!has_mtp_) die("model has no MTP block");
    if (pos >= ctx_) die("context full (--ctx)");
    const int il = hp_.n_layer, g = n_gpu_ - 1;
    const LayerW& l = L_[il];
    Scratch& s = sc_[g];
    const uint32_t E = hp_.n_embd, H = hp_.hc, D = E * H;
    sync(g);
    std::vector<float> e(E);
    ref_.embed(token, e.data());
    check(rt_.upload_to_vram(g, s.mtp_e, e.data(), E * 4), "mtp embed");
    // graph_mtp: res_s = eh_proj . [enorm(e) ; hnorm(h)_s] per hc stream
    rms(g, s.mtp_e, s.mtp_en, l.enorm.va, E, 1);
    rms(g, from_trunk ? s.hlast : s.mtp_h, s.hnormed, l.hnorm.va, E, H);
    for (uint32_t st = 0; st < H; ++st) {
        copy(g, s.cat + uint64_t(st) * 2 * E * 4, s.mtp_en, E);
        copy(g, s.cat + (uint64_t(st) * 2 * E + E) * 4, s.hnormed + uint64_t(st) * E * 4, E);
    }
    gemv(g, l.eh_proj, s.cat, s.res, E, 1.0f, 0, 0, H, 2 * E, E);
    layer(il, pos);                    // QSA block + MoE on the hc-wide residual, MTP KV cell = pos
    copy(g, s.mtp_h, s.res, D);        // the next chained draft reads this residual as its h
    rms(g, s.res, s.xn, l.mhn.va, E, H);
    gemv(g, l.mhdown, s.xn, s.hlo, l.mhdown.rows, 1.0f / float(H));
    ScaleSiluKA ss{s.hlo, l.mhdown.rows, l.mhdown.rows, 1.0f, 0};
    launch(g, "vj_q4x_scale_silu", (l.mhdown.rows + 255) / 256, 1, 256, ss);
    gemv(g, l.mhup, s.hlo, s.gate, l.mhup.rows);
    HcMixOutKA hm{s.xn, s.gate, s.cur, E, H};
    launch(g, "vj_q4x_hc_mix_out", (E + 255) / 256, 1, 256, hm);
    gemv(g, out_, s.cur, s.logits, out_.rows);
    sync(g);
    mlogits_ = fetch(g, s.logits, size_t(hp_.n_vocab));
    return mlogits_;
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
        int n_gen = 32, top = 5, ctx = 2048, threads = 0, mtp_k = 0;
        bool check_ref = false;
        for (int i = 2; i < argc; ++i) {
            auto next = [&]() -> std::string { if (i + 1 >= argc) die(std::string("missing value for ") + argv[i]); return argv[++i]; };
            const std::string a = argv[i];
            if (a == "--hsaco") hsaco = next();
            else if (a == "--tokens") prompt = parse_ids(next());
            else if (a == "--n") n_gen = std::atoi(next().c_str());
            else if (a == "--ctx") ctx = std::atoi(next().c_str());
            else if (a == "--top") top = std::max(1, std::atoi(next().c_str()));
            else if (a == "--json-out") json_out = next();
            else if (a == "--trace") trace_path = next();
            else if (a == "--check-ref") check_ref = true;
            else if (a == "--threads") threads = std::atoi(next().c_str());
            else if (a == "--mtp") mtp_k = std::atoi(next().c_str());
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

        std::vector<int32_t> gen;
        std::vector<std::vector<std::pair<int, float>>> tops;
        double max_abs = 0, sum_abs = 0;
        int n_cmp = 0, top1_same = 0;
        const std::vector<float>* lg = nullptr;
        auto compare = [&](const std::vector<float>& a, const std::vector<float>& b) {
            double m = 0, s = 0;
            for (size_t i = 0; i < a.size(); ++i) { const double d = std::fabs(double(a[i]) - b[i]); m = std::max(m, d); s += d; }
            max_abs = std::max(max_abs, m);
            sum_abs += s / a.size();
            ++n_cmp;
            if (topk(a, 1)[0] == topk(b, 1)[0]) ++top1_same;
            return m;
        };
        const auto t0 = std::chrono::steady_clock::now();
        if (mtp_k > 0 && !run.has_mtp()) die("--mtp: the model has no MTP block");
        // drafts[q] = the K tokens the MTP head proposed for positions q+1 .. q+K when token q was fed
        std::map<int64_t, std::vector<int32_t>> drafts;
        double mtp_s = 0;
        auto mtp_round = [&](int32_t tok, int64_t pos) {
            const auto m0 = std::chrono::steady_clock::now();
            std::vector<int32_t> d;
            d.push_back(topk(run.mtp(tok, pos, true), 1)[0]);  // catch-up of cell pos + first draft
            for (int j = 1; j < mtp_k; ++j) d.push_back(topk(run.mtp(d.back(), pos + j, false), 1)[0]);
            drafts[pos] = d;
            mtp_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - m0).count();
        };
        for (size_t i = 0; i < prompt.size(); ++i) {
            if (mtp_k > 0) mtp_round(prompt[i], static_cast<int64_t>(i));
            lg = &run.step(prompt[i]);
            if (cpu) compare(*lg, cpu->step(prompt[i]));
            if (i == 0 && !trace_path.empty()) run.set_trace(false);  // trace the first token only
        }
        const auto t1 = std::chrono::steady_clock::now();
        for (int s = 0; s < n_gen; ++s) {
            const std::vector<int> tk = topk(*lg, top);
            std::vector<std::pair<int, float>> row;
            for (int id : tk) row.emplace_back(id, (*lg)[id]);
            tops.push_back(row);
            gen.push_back(tk[0]);
            std::printf("%3d %7d", s, tk[0]);
            for (auto& pr : row) std::printf("  %d:%.4f", pr.first, pr.second);
            std::printf("\n");
            std::fflush(stdout);
            if (s + 1 < n_gen) {
                if (mtp_k > 0) mtp_round(tk[0], static_cast<int64_t>(prompt.size() + s));
                lg = &run.step(tk[0]);
                if (cpu) compare(*lg, cpu->step(tk[0]));
            }
        }
        const auto t2 = std::chrono::steady_clock::now();
        const double pp = std::chrono::duration<double>(t1 - t0).count(), tg = std::chrono::duration<double>(t2 - t1).count();
        std::fprintf(stderr, "[q4gpu] prompt %zu tok in %.2fs, %d gen in %.2fs (%.2f tok/s)%s\n", prompt.size(), pp,
                     n_gen, tg, (n_gen - 1) / std::max(tg, 1e-9), cpu ? " [lockstep with CPU ref: timing not meaningful]" : "");
        int mtp_drafted = 0, mtp_accepted = 0, mtp_rounds = 0;
        if (mtp_k > 0) {
            // replay llama.cpp's schedule over the greedy sequence: a round at position q drafts K tokens, accepts
            // the matching prefix a, and the next round starts at q + a + 1
            std::vector<int32_t> seq(prompt.begin(), prompt.end());
            seq.insert(seq.end(), gen.begin(), gen.end());
            int64_t q = static_cast<int64_t>(prompt.size());  // first generated token's position
            while (q < static_cast<int64_t>(seq.size()) - 1) {
                auto it = drafts.find(q);
                if (it == drafts.end()) break;
                int a = 0;
                for (int j = 0; j < mtp_k && q + 1 + j < static_cast<int64_t>(seq.size()); ++j) {
                    ++mtp_drafted;
                    if (it->second[j] != seq[q + 1 + j]) break;
                    ++a;
                }
                mtp_accepted += a;
                ++mtp_rounds;
                q += a + 1;
            }
            std::fprintf(stderr, "[q4gpu] MTP K=%d: draft accept %d/%d (%.1f %%), %.2f tokens per target pass "
                                 "(%d rounds); MTP head time %.2fs (sequential verify: no speedup in v1)\n",
                         mtp_k, mtp_accepted, mtp_drafted, 100.0 * mtp_accepted / std::max(1, mtp_drafted),
                         double(mtp_accepted + mtp_rounds) / std::max(1, mtp_rounds), mtp_rounds, mtp_s);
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
            std::fprintf(f, "],\"top\":[");
            for (size_t i = 0; i < tops.size(); ++i) {
                std::fprintf(f, "%s[", i ? "," : "");
                for (size_t j = 0; j < tops[i].size(); ++j) std::fprintf(f, "%s[%d,%.6f]", j ? "," : "", tops[i][j].first, tops[i][j].second);
                std::fprintf(f, "]");
            }
            std::fprintf(f, "],\"tg_tok_s\":%.4f,\"lockstep_ref\":%s,\"mtp_k\":%d,\"mtp_drafted\":%d,\"mtp_accepted\":%d}\n",
                         (n_gen - 1) / std::max(tg, 1e-9), cpu ? "true" : "false", mtp_k, mtp_drafted, mtp_accepted);
            std::fclose(f);
        }
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "vj_qwen4exp_gpu: %s\n", e.what());
        return 1;
    }
}

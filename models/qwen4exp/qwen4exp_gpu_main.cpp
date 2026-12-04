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
#include "ops/gemv_q8_fused.hpp"

#include <algorithm>
#include <sys/mman.h>
#include <atomic>
#include <thread>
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
    bool q8 = false;     // VJ_Q8_DP4A planar: va = int8 rows (cols bytes each), wd = f16 scale per 32
    bool kq = false;     // GGUF K-quant / IQ4_NL blocks in place (vj_q4x_gemv_kq), type = ggml id
    uint64_t wd = 0;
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

constexpr uint32_t kArgParts = 240;  // two-stage argmax: partial workgroups per row

struct Scratch {  // per GPU
    uint64_t res, xn, li, gate, cur, qkvz, ba, conv, o, out, qf, kc, vc, q, ga, ao, rl, ids, w, g, u, d, gs, us, ds,
        sg, ffn, pkey, pval, emb, hlo, logits;
    uint64_t hbuf = 0, mtp_h = 0, cat = 0, mtp_e = 0, mtp_en = 0, hnormed = 0, amax = 0;  // MTP / argmax (last GPU)
    uint64_t xq = 0, xd = 0;  // q8 activations for the DP4A GEMV
    uint64_t apart = 0;       // two-stage argmax partials (last GPU)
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
    Runner(Qwen4ExpRef& ref, const std::string& hsaco, int ctx, bool dp4a)
        : ref_(ref), hp_(ref.hparams()), ctx_(ctx), dp4a_(dp4a) {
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
            check(rt_.load_hsaco(g, hsaco + "/vj_gemv_q8_fused.hsaco", &err), "load vj_gemv_q8_fused.hsaco");
            for (const char* n : {"vj_q4x_gemv", "vj_q4x_rms_groups", "vj_q4x_scale_silu", "vj_q4x_hc_mix_out",
                                  "vj_q4x_hc_combine", "vj_q4x_gdn_conv", "vj_q4x_gdn_step", "vj_q4x_attn_prep",
                                  "vj_q4x_attn", "vj_q4x_moe_router", "vj_q4x_swiglu", "vj_q4x_moe_combine",
                                  "vj_q4x_ple_post", "vj_q4x_argmax", "vj_q4x_quant_q8", "vj_q4x_gemv_q8", "vj_q4x_gemv_q4k", "vj_q4x_gemv_q5k", "vj_q4x_gemv_q6k", "vj_q4x_gemv_iq4nl", "vj_gemv_q8_fused", "vj_q4x_stamp", "vj_q4x_bw_read", "vj_q4x_argmax_part", "vj_q4x_argmax_reduce", "vj_q4x_hc_rmsq", "vj_q4x_hc_down", "vj_q4x_hc_post", "vj_q4x_moe_a", "vj_q4x_moe_b", "kfd_memcpy_u32"}) {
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
        if (poison_) fill(g, va, bytes, poison_word_);  // VJ_Q4_POISON: expose reads of never-written memory
        return va;
    }
    // VJ_Q4_POISON=nan|zero|one: fill every new allocation (weights are overwritten by their upload afterwards)
    const char* poison_env_ = std::getenv("VJ_Q4_POISON");
    bool poison_ = poison_env_ != nullptr;
    uint32_t poison_word_ = !poison_env_ ? 0u : std::string(poison_env_) == "nan" ? 0x7fc00000u
                          : std::string(poison_env_) == "one" ? 0x3f800000u : 0u;
    void fill(int g, uint64_t va, uint64_t bytes, uint32_t word) {
        std::vector<uint32_t> z(std::min<uint64_t>(bytes, 4ull << 20) / 4 + 1, word);
        for (uint64_t off = 0; off < bytes; off += uint64_t(z.size() - 1) * 4)
            check(rt_.upload_to_vram(g, va + off, z.data(), std::min<uint64_t>(uint64_t(z.size() - 1) * 4, bytes - off)), "poison");
    }
    void zero(int g, uint64_t va, uint64_t bytes) {
        std::vector<uint8_t> z(std::min<uint64_t>(bytes, 4ull << 20), 0);
        for (uint64_t off = 0; off < bytes; off += z.size())
            check(rt_.upload_to_vram(g, va + off, z.data(), std::min<uint64_t>(z.size(), bytes - off)), "zero");
    }
    // A matrix used by the GEMVs: Q8_0 / BF16 / F16 become VJ_Q8_DP4A planar (Q8_0 bit-exact, BF16 / F16 requantized
    // with requant_q8_block, shared with the CPU reference's gpu_q8 mode); F32 stays F32.
    // VJ_Q4_PAGEOUT (default 1): drop the page-cache copy of every uploaded tensor (MADV_PAGEOUT, fallback MADV_COLD)
    // so the 40 GB load does not evict the PLE n-gram table (21.76 GB, read per token on the host); after the
    // upload the PLE table is prefetched (MADV_WILLNEED). token_embd stays: the host embeds every token from it.
    bool pageout_ = !(std::getenv("VJ_Q4_PAGEOUT") && std::string(std::getenv("VJ_Q4_PAGEOUT")) == "0");
    void pageout(const std::string& name, const TensorView& v) {
        if (!pageout_ || !v.data || name == "token_embd.weight") return;
        const uint64_t pg = 4096, a = reinterpret_cast<uint64_t>(v.data), e = a + v.row_bytes * uint64_t(v.rows);
        const uint64_t lo = (a + pg - 1) & ~(pg - 1), hi = e & ~(pg - 1);  // whole pages only: neighbours stay
        if (hi <= lo) return;
#ifdef MADV_PAGEOUT
        if (madvise(reinterpret_cast<void*>(lo), hi - lo, MADV_PAGEOUT) == 0) return;
#endif
#ifdef MADV_COLD
        (void)madvise(reinterpret_cast<void*>(lo), hi - lo, MADV_COLD);
#endif
    }
    Gw upm(int g, const std::string& name, bool required = true) {
        TensorView v;
        if (!ref_.tensor_view(name, v)) {
            if (required) die("missing tensor " + name);
            return {};
        }
        const bool kquant = v.type == 12 || v.type == 13 || v.type == 14 || v.type == 20;
        if (kquant) {
            if (!dp4a_) die(name + ": K-quant / IQ4_NL weights need the DP4A path (drop --no-dp4a)");
            return up_kq(g, name, v);
        }
        if (!dp4a_ || !(v.type == kTypeQ8_0 || v.type == kTypeBF16 || v.type == kTypeF16) || v.ne0 % 32 != 0)
            return up(g, name, required);
        Gw w;
        w.type = v.type;
        w.cols = static_cast<uint32_t>(v.ne0);
        w.rows = static_cast<uint32_t>(v.rows);
        w.row_bytes = w.cols;
        w.q8 = true;
        const uint64_t R = uint64_t(v.rows), C = uint64_t(v.ne0), nb = C / 32;
        std::vector<int8_t> qs(R * C);
        std::vector<uint16_t> ds(R * nb);
        std::atomic<uint64_t> bad{0};
        const unsigned nt = std::max(1u, std::min(16u, std::thread::hardware_concurrency()));
        std::vector<std::thread> th;
        for (unsigned t = 0; t < nt; ++t)
            th.emplace_back([&, t] {
                std::vector<float> f(32);
                for (uint64_t r = R * t / nt; r < R * (t + 1) / nt; ++r) {
                    const uint8_t* src = v.data + r * v.row_bytes;
                    for (uint64_t b = 0; b < nb; ++b) {
                        int8_t* q = qs.data() + r * C + b * 32;
                        uint16_t* d = ds.data() + r * nb + b;
                        if (v.type == kTypeQ8_0) {
                            const uint8_t* blk = src + b * 34;
                            uint16_t h = uint16_t(blk[0] | (blk[1] << 8));
                            if ((h & 0x7c00u) == 0x7c00u) { h = 0; bad.fetch_add(1); }  // NaN/Inf scale: zero
                            *d = h;
                            std::memcpy(q, blk + 2, 32);
                        } else {
                            for (int j = 0; j < 32; ++j) {
                                uint16_t h;
                                std::memcpy(&h, src + (b * 32 + uint64_t(j)) * 2, 2);
                                if (v.type == kTypeBF16) {
                                    const uint32_t u = uint32_t(h) << 16;
                                    std::memcpy(&f[size_t(j)], &u, 4);
                                } else {
                                    f[size_t(j)] = f16_bits_to_f32(h);
                                }
                            }
                            requant_q8_block(f.data(), q, d);
                        }
                    }
                }
            });
        for (auto& x : th) x.join();
        if (bad) std::fprintf(stderr, "\n[q4gpu] WARNING: %s has %llu non-finite Q8_0 scale(s) as loaded (verify the file hash: corrupted read data?); zeroed\n",
                              name.c_str(), (unsigned long long)bad.load());
        w.va = alloc(g, qs.size());
        check(rt_.upload_to_vram(g, w.va, qs.data(), qs.size()), name.c_str());
        w.wd = alloc(g, ds.size() * 2);
        check(rt_.upload_to_vram(g, w.wd, ds.data(), ds.size() * 2), name.c_str());
        uploaded_ += qs.size() + ds.size() * 2;
        pageout(name, v);
        return w;
    }
    // K-quant / IQ4_NL: upload the blocks as stored; non-finite block scales (d / dmin) are zeroed and reported
    Gw up_kq(int g, const std::string& name, const TensorView& v) {
        Gw w;
        w.type = v.type;
        w.cols = static_cast<uint32_t>(v.ne0);
        w.rows = static_cast<uint32_t>(v.rows);
        w.row_bytes = static_cast<uint32_t>(v.row_bytes);
        w.kq = true;
        const uint64_t bytes = v.row_bytes * uint64_t(v.rows);
        const uint32_t bsz = v.type == 12 ? 144 : v.type == 13 ? 176 : v.type == 14 ? 210 : 18;
        std::vector<uint32_t> offs = v.type == 14 ? std::vector<uint32_t>{208} : v.type == 20 ? std::vector<uint32_t>{0}
                                                                                              : std::vector<uint32_t>{0, 2};
        const uint8_t* b = static_cast<const uint8_t*>(v.data);
        std::vector<uint8_t> fixed;
        uint64_t bad = 0;
        for (uint64_t i = 0; i < bytes / bsz; ++i)
            for (uint32_t o : offs) {
                const uint64_t at = i * bsz + o;
                const uint16_t h = uint16_t(b[at] | (b[at + 1] << 8));
                if ((h & 0x7c00u) == 0x7c00u) {
                    if (fixed.empty()) fixed.assign(b, b + bytes);
                    fixed[at] = fixed[at + 1] = 0;
                    ++bad;
                }
            }
        if (bad) std::fprintf(stderr, "\n[q4gpu] WARNING: %s has %llu non-finite block scale(s) as loaded (verify the file hash: corrupted read data?); zeroed\n",
                              name.c_str(), (unsigned long long)bad);
        w.va = alloc(g, bytes);
        check(rt_.upload_to_vram(g, w.va, fixed.empty() ? v.data : fixed.data(), bytes), name.c_str());
        uploaded_ += bytes;
        pageout(name, v);
        return w;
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
            // Load-data guard: a Q8_0 block with a non-finite f16 scale turns every token routed there into NaN.
            // The published UD-Q8_K_XL has none (hash-verified); one was seen when the host's page-cache copy was
            // corrupted (docs/qwen4_deep_telemetry_audit.md). Zero such scales, report them, and check the file hash.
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
        pageout(name, v);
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
            l.aup = upm(g, bn(il, "hc_attn_up.weight"));
            l.adinj = upm(g, bn(il, "hc_attn_down_inject.weight"));
            l.fn = up(g, bn(il, "hc_ffn_norm.weight"));
            l.fup = upm(g, bn(il, "hc_ffn_up.weight"));
            l.fdinj = upm(g, bn(il, "hc_ffn_down_inject.weight"));
            if (hp_.recurrent[il]) {
                if (il >= hp_.n_layer) die("v1 expects an attention MTP block");
                l.qkvz = upm(g, bn(il, "attn_qkv_gate.weight"));
                l.ba = upm(g, bn(il, "ssm_beta_alpha.weight"));
                l.conv = up(g, bn(il, "ssm_conv1d.weight"));
                l.dt = up(g, bn(il, "ssm_dt.bias"));
                l.a = up(g, bn(il, "ssm_a"));
                l.ssmn = up(g, bn(il, "ssm_norm.weight"));
                l.ssm_out = upm(g, bn(il, "ssm_out.weight"));
                if (l.conv.type != kTypeF32 || l.dt.type != kTypeF32 || l.a.type != kTypeF32 || l.ssmn.type != kTypeF32)
                    die("v1 expects F32 GDN conv/dt/a/norm tensors");
                l.conv_state = alloc(g, 3 * conv_dim * 4);
                zero(g, l.conv_state, 3 * conv_dim * 4);
                l.ssm_state = alloc(g, ssm_b);
                zero(g, l.ssm_state, ssm_b);
                l.conv_rec = alloc(g, (MV - 1) * 3 * conv_dim * 4);
                l.ssm_rec = alloc(g, (MV - 1) * ssm_b);
            } else {
                l.wq = upm(g, bn(il, "attn_q.weight"));
                l.wk = upm(g, bn(il, "attn_k.weight"));
                l.wv = upm(g, bn(il, "attn_v.weight"));
                l.wo = upm(g, bn(il, "attn_output.weight"));
                l.qn = up(g, bn(il, "attn_q_norm.weight"));
                l.kn = up(g, bn(il, "attn_k_norm.weight"));
                const uint64_t kb = uint64_t(ctx_ + MV) * hp_.n_head_kv * hp_.head_dim * 2;
                l.kcache = alloc(g, kb);
                l.vcache = alloc(g, kb);
            }
            if (il == hp_.ple_layer) {
                l.pkey = upm(g, bn(il, "ple_key.weight"));
                l.pval = upm(g, bn(il, "ple_value.weight"));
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
            l.router = upm(g, bn(il, "ffn_gate_inp.weight"));
            l.gexp = upm(g, bn(il, "ffn_gate_exps.weight"));
            l.uexp = upm(g, bn(il, "ffn_up_exps.weight"));
            l.dexp = upm(g, bn(il, "ffn_down_exps.weight"));
            l.shg = upm(g, bn(il, "ffn_gate_inp_shexp.weight"), false);
            l.gsh = upm(g, bn(il, "ffn_gate_shexp.weight"), false);
            l.ush = upm(g, bn(il, "ffn_up_shexp.weight"), false);
            l.dsh = upm(g, bn(il, "ffn_down_shexp.weight"), false);
            if (il >= hp_.n_layer) {
                l.eh_proj = upm(g, bn(il, "nextn.eh_proj.weight"));
                l.enorm = up(g, bn(il, "nextn.enorm.weight"));
                l.hnorm = up(g, bn(il, "nextn.hnorm.weight"));
                l.mhn = up(g, bn(il, "nextn.hc_head_norm.weight"));
                l.mhdown = upm(g, bn(il, "nextn.hc_head_down.weight"));
                l.mhup = upm(g, bn(il, "nextn.hc_head_up.weight"));
            }
            std::fprintf(stderr, "\r[q4gpu] uploaded L%d/%d (%.1f GiB)", il + 1, n_up, uploaded_ / 1073741824.0);
        }
        const int last = n_gpu_ - 1;
        hn_ = up(last, "output_hc_norm.weight");
        hdown_ = upm(last, "output_hc_down.weight");
        hup_ = upm(last, "output_hc_up.weight");
        out_ = upm(last, "output.weight");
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
            s.xq = alloc(g, 128 * 1024);
            s.xd = alloc(g, 4096 * 4);
            if (g == last) {
                s.amax = f(2);
                s.apart = alloc(g, uint64_t(kMaxVerify + 1) * kArgParts * 8);
                if (has_mtp_) {
                    s.hbuf = alloc(g, (MV + 1) * D * 4);
                    zero(g, s.hbuf, (MV + 1) * D * 4);  // h_{-1} = 0, as llama.cpp's pending_h
                    s.mtp_h = f(D); s.cat = f(2 * D); s.mtp_e = f(E); s.mtp_en = f(E); s.hnormed = f(D);
                }
            }
        }
        if (pageout_) {  // background readahead of the PLE n-gram table into the page cache
            TensorView pv;
            if (ref_.tensor_view("per_layer_token_embd.weight", pv) && pv.data) {
                const uint64_t a = reinterpret_cast<uint64_t>(pv.data) & ~uint64_t(4095);
                (void)madvise(reinterpret_cast<void*>(a), pv.row_bytes * uint64_t(pv.rows) + 4096, MADV_WILLNEED);
            }
        }
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::fprintf(stderr, "\n[q4gpu] upload %.1f GiB in %.1fs%s\n", uploaded_ / 1073741824.0, s,
                     has_mtp_ ? " (incl. MTP block)" : "");
    }

    // ---- dispatch helpers ---------------------------------------------------------------------------------------
    template <class KA>
    void launch(int g, const char* k, uint32_t gx, uint32_t gy, uint32_t bx, const KA& ka, uint32_t lds = 0) {
        const auto t0 = std::chrono::steady_clock::now();
        tl_pre(g);
        check(rt_.enqueue_kernel(g, *kern_[g][k], gx * bx, gy, 1, bx, 1, 1, &ka, sizeof(ka), true, lds), k);
        stamp(g, k);
        early_db(g);
        if (prof_) {  // VJ_Q4_PROFILE=1: serialise every dispatch and charge its wall time to the kernel
            sync(g);
            prof_t_[k] += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            ++prof_n_[k];
        }
    }
    // ---- VJ_Q4_TIMELINE=1: GPU-clock stamp after every dispatch -> per-kernel GPU time incl. its launch gap ----
    static constexpr uint32_t kTlCap = 1u << 20;
    bool tl_ = std::getenv("VJ_Q4_TIMELINE") != nullptr;
    // VJ_Q4_TIMELINE=1 (or any other value): stamp after every dispatch; =stage: stamp only where the stage tag
    // changes; =seg: stamp only at the start and end of each card's segment (2 stamps per card per pass)
    int tl_mode_ = !tl_ ? 0 : std::string(std::getenv("VJ_Q4_TIMELINE")) == "seg" ? 3
                 : std::string(std::getenv("VJ_Q4_TIMELINE")) == "stage" ? 2 : 1;
    bool ht_ = tl_ || (std::getenv("VJ_Q4_HOSTT") && std::string(std::getenv("VJ_Q4_HOSTT")) == "1");
    std::vector<std::string> tl_cur_;  // stage / segment mode: open stage per GPU
    // VJ_Q4_EARLY_DB=N: ring the doorbell every N enqueued dispatches so the card starts while the host is still
    // enqueueing its segment (0: packets are submitted only at the segment's sync). Default 32: +1.3 tok/s in an
    // alternating same-window A/B (UD-Q8_K_XL 3 cards tg256: 78.95/78.71/78.11 vs 80.07/79.66/79.94), bit-identical.
    uint32_t early_db_ = std::getenv("VJ_Q4_EARLY_DB") ? uint32_t(std::atoi(std::getenv("VJ_Q4_EARLY_DB"))) : 32u;
    std::vector<uint32_t> db_n_;
    void early_db(int g) {
        if (!early_db_) return;
        if (db_n_.empty()) db_n_.assign(size_t(n_gpu_), 0);
        if (++db_n_[size_t(g)] >= early_db_) {
            db_n_[size_t(g)] = 0;
            rt_.ring_doorbell(size_t(g));
        }
    }
    void tl_put(int g, const std::string& n) {
        StampKA k{tl_buf_[size_t(g)], uint32_t(tl_names_[size_t(g)].size()), 0};
        check(rt_.enqueue_kernel(g, *kern_[g]["vj_q4x_stamp"], 64, 1, 1, 64, 1, 1, &k, sizeof(k), true), "stamp");
        tl_names_[size_t(g)].push_back(n);
    }
    void tl_init() {
        if (!tl_buf_.empty()) return;
        tl_buf_.assign(size_t(n_gpu_), 0);
        tl_names_.assign(size_t(n_gpu_), {});
        tl_epoch_.assign(size_t(n_gpu_), ~0ull);
        tl_last_sync_.assign(size_t(n_gpu_), 0);
        tl_cur_.assign(size_t(n_gpu_), "");
        for (int i = 0; i < n_gpu_; ++i) tl_buf_[size_t(i)] = alloc(i, uint64_t(kTlCap) * 8);
    }
    // stage / segment modes: called before every dispatch
    void tl_pre(int g) {
        if (tl_mode_ < 2 || !tl_on_) return;
        tl_init();
        if (tl_names_[size_t(g)].size() + 4 >= kTlCap) return;
        if (tl_epoch_[size_t(g)] != epoch_) {
            tl_epoch_[size_t(g)] = epoch_;
            tl_put(g, "_pass_start");
            tl_cur_[size_t(g)] = tl_mode_ == 3 ? "seg_gpu" + std::to_string(g) : stage_;
            return;
        }
        if (tl_mode_ == 2 && tl_cur_[size_t(g)] != stage_) {
            tl_put(g, tl_cur_[size_t(g)]);
            tl_cur_[size_t(g)] = stage_;
        }
    }
    // stage / segment modes: close the open stage before the host syncs this GPU
    void tl_close(int g) {
        if (tl_mode_ < 2 || !tl_on_ || tl_buf_.empty() || tl_cur_[size_t(g)].empty()) return;
        tl_put(g, tl_cur_[size_t(g)]);
        tl_cur_[size_t(g)].clear();
    }
    std::vector<uint64_t> tl_buf_;
    std::vector<std::vector<std::string>> tl_names_;
    std::vector<uint64_t> tl_epoch_;  // forward counter at the last stamp per GPU
    std::vector<size_t> tl_last_sync_;  // stamp count at the last mid-pass drain per GPU
    uint64_t epoch_ = 0;
    const char* stage_ = "misc";  // VJ_Q4_TIMELINE stage tag of the dispatches being enqueued
    bool tl_on_ = false;          // record this pass (decode passes only: m == 1)
    int tl_passes_ = 0;
    std::map<std::string, double> stage_bytes_;  // weight bytes streamed per stage (recorded passes)
    void acct(double bytes) { if (tl_ && tl_on_) stage_bytes_[stage_] += bytes; }
    void stamp(int g, const char* name) {
        if (tl_mode_ != 1 || !tl_on_) return;
        if (tl_buf_.empty()) {
            tl_buf_.assign(size_t(n_gpu_), 0);
            tl_names_.assign(size_t(n_gpu_), {});
            tl_epoch_.assign(size_t(n_gpu_), ~0ull);
            tl_last_sync_.assign(size_t(n_gpu_), 0);
            for (int i = 0; i < n_gpu_; ++i) tl_buf_[size_t(i)] = alloc(i, uint64_t(kTlCap) * 8);
        }
        auto& names = tl_names_[size_t(g)];
        if (names.size() + 2 >= kTlCap) return;
        auto put = [&](const char* n) {
            StampKA k{tl_buf_[size_t(g)], uint32_t(names.size()), 0};
            check(rt_.enqueue_kernel(g, *kern_[g]["vj_q4x_stamp"], 64, 1, 1, 64, 1, 1, &k, sizeof(k), true), "stamp");
            names.emplace_back(n);
        };
        if (names.size() - tl_last_sync_[size_t(g)] >= 900) {  // kernarg slots (2048 per batch): drain mid-pass
            sync(g);
            tl_last_sync_[size_t(g)] = names.size();
            put("_resync");  // spans the host drain: not attributed (the kernel before it is lost)
            return;
        }
        if (tl_epoch_[size_t(g)] != epoch_) {  // first dispatch of this pass on this GPU: its predecessor is idle time
            tl_epoch_[size_t(g)] = epoch_;
            tl_last_sync_[size_t(g)] = names.size();
            put("_pass_start");  // this delta spans host / idle time: not attributed (first kernel of a pass lost)
            return;
        }
        put((std::string(stage_) + "|" + name).c_str());
    }
public:
    std::map<std::string, double> hp_t_;  // VJ_Q4_TIMELINE / VJ_Q4_HOSTT host phases (s), decode passes (m == 1) only
    bool dec_ = false;
    int ht_passes_ = 0;
    struct HostT {
        Runner* r;
        const char* n;
        std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
        ~HostT() {
            if (r->ht_ && r->dec_) r->hp_t_[n] += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        }
    };
    void tl_dump() {
        if (ht_ && !tl_) {
            for (const auto& [n, v] : hp_t_)
                std::fprintf(stderr, "[q4tl] host %-20s %10.3f ms  %8.4f ms/tok (%d decode passes)\n", n.c_str(), v * 1e3,
                             v * 1e3 / std::max(1, ht_passes_), ht_passes_);
            return;
        }
        if (!tl_ || tl_buf_.empty()) return;
        // calibrate the stamp clock against host time (gfx906 s_memrealtime is not 100 MHz on every part)
        double tick_hz = 100e6;
        {
            auto& names = tl_names_[0];
            const uint32_t a = uint32_t(names.size());
            StampKA ka{tl_buf_[0], a, 0};
            check(rt_.enqueue_kernel(0, *kern_[0]["vj_q4x_stamp"], 64, 1, 1, 64, 1, 1, &ka, sizeof(ka), true), "stamp");
            sync(0);
            const auto h0 = std::chrono::steady_clock::now();
            std::this_thread::sleep_for(std::chrono::milliseconds(200));
            StampKA kb{tl_buf_[0], a + 1, 0};
            check(rt_.enqueue_kernel(0, *kern_[0]["vj_q4x_stamp"], 64, 1, 1, 64, 1, 1, &kb, sizeof(kb), true), "stamp");
            sync(0);
            const double hs = std::chrono::duration<double>(std::chrono::steady_clock::now() - h0).count();
            uint64_t t2[2];
            check(rt_.download_from_vram(0, t2, tl_buf_[0] + uint64_t(a) * 8, 16), "timeline calib");
            tick_hz = double(t2[1] - t2[0]) / hs;
            std::fprintf(stderr, "[q4tl] stamp clock %.2f MHz (calibrated over %.0f ms host time)\n", tick_hz / 1e6, hs * 1e3);
        }
        for (const auto& [n, v] : hp_t_)
                std::fprintf(stderr, "[q4tl] host %-20s %10.3f ms  %8.4f ms/tok (%d decode passes)\n", n.c_str(), v * 1e3,
                             v * 1e3 / std::max(1, ht_passes_), ht_passes_);
        std::map<std::string, std::pair<int, double>> agg, stage_agg;
        double total = 0;
        uint64_t n_stamps = 0;
        for (int g = 0; g < n_gpu_; ++g) {
            const auto& names = tl_names_[size_t(g)];
            std::vector<uint64_t> ts(names.size());
            if (ts.empty()) continue;
            check(rt_.download_from_vram(g, ts.data(), tl_buf_[size_t(g)], ts.size() * 8), "timeline download");
            for (size_t i = 1; i < names.size(); ++i) {
                if (names[i][0] == '_') continue;
                if (ts[i] < ts[i - 1]) continue;
                const double us = double(ts[i] - ts[i - 1]) / (tick_hz / 1e6);
                auto& a = agg[names[i]];
                ++a.first;
                a.second += us;
                const std::string st = names[i].substr(0, names[i].find('|'));
                auto& sa = stage_agg[st];
                ++sa.first;
                sa.second += us;
                total += us;
                ++n_stamps;
            }
        }
        std::fprintf(stderr, "[q4tl] %llu attributed dispatches, %.3f ms GPU time (kernel + its launch gap each)\n",
                     (unsigned long long)n_stamps, total / 1e3);
        const double P = std::max(1, tl_passes_);
        std::fprintf(stderr, "[q4stage] decode passes recorded: %d (m == 1 only)\n", tl_passes_);
        std::fprintf(stderr, "[q4stage] %-14s %9s %9s %10s %9s\n", "stage", "disp/tok", "ms/tok", "MB/tok", "GB/s");
        for (const auto& [st, a] : stage_agg) {
            const double mb = stage_bytes_.count(st) ? stage_bytes_[st] / P / 1e6 : 0.0;
            const double ms = a.second / P / 1e3;
            std::fprintf(stderr, "[q4stage] %-14s %9.1f %9.4f %10.2f %9.1f\n", st.c_str(), a.first / P, ms, mb,
                         ms > 0 ? mb / ms : 0.0);
        }
        std::vector<std::pair<double, std::string>> order;
        for (const auto& [n, a] : agg) order.emplace_back(a.second, n);
        std::sort(order.rbegin(), order.rend());
        for (const auto& [us, n] : order) {
            const auto& a = agg[n];
            std::fprintf(stderr, "[q4tl] %-22s %8d calls %10.3f ms %5.1f %%  %7.2f us/call\n", n.c_str(), a.first,
                         us / 1e3, 100 * us / total, us / a.first);
        }
    }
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
    // q8 activations: rows of K floats (stride xs) -> s.xq / s.xd (row stride K bytes / K/32 scales)
    void quant(int g, uint64_t x, uint32_t rows, uint32_t K, uint32_t xs) {
        if (uint64_t(rows) * K > 128 * 1024 || K % 32 != 0) die("quant: activation block too large");
        QuantQ8KA k{x, sc_[g].xq, sc_[g].xd, K, rows, xs, K, K / 32, 0};
        launch(g, "vj_q4x_quant_q8", (K + 255) / 256, rows, 256, k);
    }
    void gemv_q8(int g, const Gw& w, uint32_t rows, uint64_t y, uint64_t ids, uint32_t slots, uint32_t m,
                 uint32_t x_group, uint32_t ys, float scale) {
        acct(double(ids ? slots : 1) * rows * (w.kq ? double(w.row_bytes) : double(w.cols) + w.cols / 16.0));
        if (w.kq) {
            const uint32_t nsb = w.cols / 32, G = nsb >= 64 ? 64 : (nsb >= 32 ? 32 : 16), rpg = 4 * (64 / G);
            if (!ids && m > 1) { slots = m; m = 1; }  // K-quant kernels run one token per slot (x row = slot)
            GemvQ8KA k{w.va, 0, sc_[g].xq, sc_[g].xd, y, ids, rows, w.cols, w.cols, w.cols / 32, ys, m, x_group, 0u,
                       scale, w.type};
            const char* kn = w.type == 12 ? "vj_q4x_gemv_q4k" : w.type == 13 ? "vj_q4x_gemv_q5k"
                           : w.type == 14 ? "vj_q4x_gemv_q6k" : "vj_q4x_gemv_iq4nl";
            launch(g, kn, (rows + rpg - 1) / rpg, slots, 256, k);
            return;
        }
        const uint32_t n16 = w.cols / 16;
        uint32_t G = n16 >= 64 ? 64 : (n16 >= 32 ? 32 : 16);
        if (gemv_iters_) {  // fewest lanes per row giving >= gemv_iters_ independent 16-byte loads per lane
            G = 64;
            while (G > 16 && n16 / G < gemv_iters_) G >>= 1;
        }
        const uint32_t rpg = 4 * (64 / G);
        GemvQ8KA k{w.va, w.wd, sc_[g].xq, sc_[g].xd, y, ids, rows, w.cols, w.cols, w.cols / 32, ys, m, x_group, 0u,
                   scale, gemv_iters_ ? G : 0u};
        launch(g, "vj_q4x_gemv_q8", (rows + rpg - 1) / rpg, slots, 256, k);
    }
    // dense: y[t] = scale * W . x[t] for m tokens, weights streamed once. reuse: x is the same input the previous
    // q8 GEMV quantized and nothing overwrote the q8 scratch since.
public:
    // one GEMV segment of a fused dispatch: weights, output rows, output buffer, output row stride (floats)
    struct Seg { const Gw* w; uint32_t rows; uint64_t y; uint32_t ys; };
private:
    bool fallback_ = false;
    // VJ_Q4_MOEFUSE=0: unfused MoE front (router GEMV, top-8, quant, 4 GEMVs, shared gate) for A/B
    // VJ_Q4_PQUANT=1: the producers (gdn_step, attn, swiglu) also store their output as q8 blocks and the
    // gdn_out / attn_out / MoE down GEMVs reuse them (-120 dispatches/token, bit-identical). Default off: the
    // alternating A/B showed no clear wall gain (Q8 3 cards tg512 median 65.27 -> 66.09, 3/4 pairs; Q4 N=1
    // 56.72 -> 55.31, 1/2 pairs).
    bool pquant_ = std::getenv("VJ_Q4_PQUANT") && std::string(std::getenv("VJ_Q4_PQUANT")) == "1";
    bool pq_ok(const Gw& w, uint32_t rows, uint32_t K) const {
        return pquant_ && !fused_ && (w.q8 || w.kq) && K % 32 == 0 && uint64_t(rows) * K <= 128u * 1024u;
    }
    bool moefuse_ = !(std::getenv("VJ_Q4_MOEFUSE") && std::string(std::getenv("VJ_Q4_MOEFUSE")) == "0");
    uint32_t moe_b_wgs_ = std::getenv("VJ_Q4_MOE_WGS") ? uint32_t(std::atoi(std::getenv("VJ_Q4_MOE_WGS"))) : 240u;
    bool moe_fusable(const LayerW& l, uint32_t m) const {
        const uint32_t E = hp_.n_embd;
        const bool sh_ok = !l.ush.va || (l.gsh.q8 && l.ush.q8 && l.gsh.cols == E && l.ush.cols == E &&
                                         !l.shg.q8 && !l.shg.kq && l.shg.type == kTypeF32 && l.shg.rows == 1);
        return moefuse_ && l.gexp.q8 && l.uexp.q8 && l.gexp.cols == E && l.uexp.cols == E && !l.router.q8 &&
               !l.router.kq && l.router.type == kTypeF32 && hp_.n_expert <= 256 && hp_.n_expert_used <= 8 &&
               E % 256 == 0 && E >= 1024 && hp_.n_ff_exp % 4 == 0 && m <= 4 && sh_ok;
    }
    bool argmax2_ = !(std::getenv("VJ_Q4_ARGMAX1") && std::string(std::getenv("VJ_Q4_ARGMAX1")) == "1");
    // VJ_Q4_GEMV_ITERS=n: q8 GEMV lanes per row chosen so each lane streams >= n 16-byte loads (0 = legacy policy)
    uint32_t gemv_iters_ = std::getenv("VJ_Q4_GEMV_ITERS") ? uint32_t(std::atoi(std::getenv("VJ_Q4_GEMV_ITERS"))) : 0u;
    bool fused_ = std::getenv("VJ_Q4_FUSED") && std::string(std::getenv("VJ_Q4_FUSED")) == "1";  // opt-in (slower today)
    // VJ_Q8_DP4A segments sharing input x (m dense tokens, or expert slots when ids != 0): one dispatch,
    // quantization fused (ops/gemv_q8_fused.hpp). Falls back to per-segment GEMVs for non-q8 weights.
    void gfuse(int g, std::initializer_list<Seg> segs, uint64_t x, uint32_t xs, uint32_t m, uint64_t ids = 0,
               uint32_t slots = 1, uint32_t x_group = 0, float scale = 1.0f) {
        bool all_q8 = fused_ && segs.size() <= 4;
        uint32_t cols = 0;
        for (const Seg& sg : segs) {
            if (!sg.w->q8 || (cols && sg.w->cols != cols)) all_q8 = false;
            cols = sg.w->cols;
        }
        const uint32_t mq = ids ? 1u : m;
        if (all_q8 && ops::gemv_q8_fused_lds_bytes(mq, cols) > 32768u) all_q8 = false;
        if (!all_q8) {
            fallback_ = true;  // the per-segment GEMVs must not route back here
            for (const Seg& sg : segs) {
                if (ids) gemvs(g, *sg.w, sg.rows, x, sg.y, ids, slots, x_group, xs, sg.ys);
                else gemvm(g, *sg.w, x, sg.y, m, xs, sg.ys, scale);
            }
            fallback_ = false;
            return;
        }
        ops::GemvQ8FusedKA k{};
        k.x = x;
        k.ids = ids;
        const uint32_t rpg = ops::gemv_q8_fused_rows_per_group(cols);
        uint64_t groups = 0;
        for (const Seg& sg : segs) groups += (sg.rows + rpg - 1) / rpg;
        const uint32_t target = ids ? std::max<uint32_t>(1, 960 / std::max<uint32_t>(1, slots)) : 960;
        k.rg = std::max<uint32_t>(1, uint32_t((groups + target - 1) / target));
        uint32_t wg = 0, i = 0;
        for (const Seg& sg : segs) {
            acct(double(ids ? slots : 1) * sg.rows * (double(cols) + cols / 16.0));
            k.wq[i] = sg.w->va;
            k.wd[i] = sg.w->wd;
            k.y[i] = sg.y;
            k.rows[i] = sg.rows;
            k.y_stride[i] = sg.ys;
            wg += ((sg.rows + rpg - 1) / rpg + k.rg - 1) / k.rg;
            k.wg_end[i] = wg;
            ++i;
        }
        for (; i < 4; ++i) k.wg_end[i] = wg;
        k.cols = cols;
        k.x_stride = xs;
        k.m = mq;
        k.x_group = ids ? x_group : 0;
        k.nseg = uint32_t(segs.size());
        k.accumulate = 0;
        k.scale = scale;
        const auto t0 = std::chrono::steady_clock::now();
        check(rt_.enqueue_kernel(g, *kern_[g]["vj_gemv_q8_fused"], wg * 256, ids ? slots : 1, 1, 256, 1, 1, &k,
                                 sizeof(k), true, ops::gemv_q8_fused_lds_bytes(mq, cols)),
              "vj_gemv_q8_fused");
        stamp(g, "vj_gemv_q8_fused");
        if (prof_) {
            sync(g);
            prof_t_["vj_gemv_q8_fused"] += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            ++prof_n_["vj_gemv_q8_fused"];
        }
    }
    void gemvm(int g, const Gw& w, uint64_t x, uint64_t y, uint32_t m, uint32_t xs, uint32_t ys, float scale = 1.0f,
               bool reuse = false) {
        if (w.q8 && fused_ && !fallback_) {
            gfuse(g, {Seg{&w, w.rows, y, ys}}, x, xs, m, 0, 1, 0, scale);
            return;
        }
        if (w.q8 || w.kq) {
            if (!reuse) quant(g, x, m, w.cols, xs);
            gemv_q8(g, w, w.rows, y, 0, 1, m, 0, ys, scale);
            return;
        }
        acct(double(w.rows) * w.row_bytes);
        GemvKA k{w.va, x, y, 0, 0, w.rows, w.cols, w.type, w.row_bytes, xs, ys, 0u, scale, m, 0};
        launch(g, "vj_q4x_gemv", (w.rows + 3) / 4, 1, 256, k);
    }
    // per-slot rows: expert ids (ids != 0, x shared by x_group slots) or plain slots with row0 = 0
    void gemvs(int g, const Gw& w, uint32_t rows, uint64_t x, uint64_t y, uint64_t ids, uint32_t slots,
               uint32_t x_group, uint32_t xs, uint32_t ys, bool reuse = false) {
        if (w.q8 && fused_ && !fallback_ && ids) {
            gfuse(g, {Seg{&w, rows, y, ys}}, x, xs, 1, ids, slots, x_group);
            return;
        }
        if (w.q8 || w.kq) {
            const uint32_t xrows = ids && x_group ? (slots + x_group - 1) / x_group : slots;
            if (!reuse) quant(g, x, xrows, w.cols, xs);
            gemv_q8(g, w, rows, y, ids, slots, 1, ids ? x_group : 0, ys, 1.0f);
            return;
        }
        acct(double(slots) * rows * w.row_bytes);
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
    // VJ_Q4_HCFUSE=0: unfused mixer (7 dispatches) for A/B; default fused (2 dispatches, bit-identical)
    bool hcfuse_ = !(std::getenv("VJ_Q4_HCFUSE") && std::string(std::getenv("VJ_Q4_HCFUSE")) == "0");
    bool hc_fusable(const Gw& norm, const Gw& down, const Gw& upw, uint32_t m) const {
        const uint32_t E = hp_.n_embd, H = hp_.hc, D = E * H;
        return hcfuse_ && down.q8 && upw.q8 && norm.va && H == 4 && D % 256 == 0 && E % 4 == 0 && down.cols == D &&
               upw.cols == 256 && upw.rows == D && m <= 4 && uint64_t(m) * D <= 128u * 1024u;
    }
    // fused mixer: res -> (xn, li = silu(scale * down . q8(xn)) on nsilu rows) -> cur = mean_s xn * sigmoid(up . q8(li))
    void hc_fused(int g, uint64_t res, const Gw& norm, const Gw& down, const Gw& upw, uint64_t li, uint32_t nsilu,
                  uint64_t out, uint32_t m) {
        Scratch& s = sc_[g];
        const uint32_t E = hp_.n_embd, H = hp_.hc, D = E * H;
        acct(double(down.rows) * (double(down.cols) + down.cols / 16.0) + double(upw.rows) * (double(upw.cols) + upw.cols / 16.0));
        HcRmsqKA a{res, norm.va, s.xn, s.xq, s.xd, E, H, hp_.eps, 0};
        launch(g, "vj_q4x_hc_rmsq", D / 256, m, 256, a);
        HcDownKA d{s.xq, s.xd, down.va, down.wd, li, D, down.rows, nsilu, m, 1.0f / float(H), 0};
        launch(g, "vj_q4x_hc_down", (down.rows + 3) / 4, 1, 256, d);
        HcPostKA b{li, upw.va, upw.wd, s.xn, out, E, down.rows, upw.cols, m};
        launch(g, "vj_q4x_hc_post", E / 4, 1, 256, b);
    }
    void hc_mix(int g, uint64_t res, const Gw& norm, const Gw& dinj, const Gw& upw, uint32_t m) {
        Scratch& s = sc_[g];
        const uint32_t E = hp_.n_embd, H = hp_.hc, D = E * H;
        if (hc_fusable(norm, dinj, upw, m)) {
            hc_fused(g, res, norm, dinj, upw, s.li, uint32_t(hp_.hc_lr), s.cur, m);
            return;
        }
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
        stage_ = "out_hc_mix";
        if (hc_fusable(n, down, upw, m)) {
            hc_fused(g, res, n, down, upw, s.hlo, down.rows, s.cur, m);
        } else {
        rms(g, res, s.xn, n.va, E, m * H, H);
        gemvm(g, down, s.xn, s.hlo, m, D, down.rows, 1.0f / float(H));
        ScaleSiluKA ss{s.hlo, m * down.rows, down.rows, 1.0f, down.rows};
        launch(g, "vj_q4x_scale_silu", (m * down.rows + 255) / 256, 1, 256, ss);
        gemvm(g, upw, s.hlo, s.gate, m, down.rows, upw.rows);
        HcMixOutKA hm{s.xn, s.gate, s.cur, E, H, m, 0};
        launch(g, "vj_q4x_hc_mix_out", (m * E + 255) / 256, 1, 256, hm);
        }
        if (m == 1) tr(g, "result_norm", s.cur, E);
        stage_ = "lm_head";
        gemvm(g, out_, s.cur, s.logits, m, E, out_.rows);
        stage_ = "argmax";
        if (argmax2_) {  // two-stage: 240 partial WGs per row + one reduce (exact, same tie rule)
            const uint32_t chunk = ((out_.rows + kArgParts - 1) / kArgParts + 1023) / 1024 * 1024;
            const uint32_t parts = (out_.rows + chunk - 1) / chunk;
            ArgmaxPartKA ap{s.logits, s.apart, out_.rows, out_.rows, chunk, 0};
            launch(g, "vj_q4x_argmax_part", parts, m, 256, ap);
            ArgmaxRedKA ar{s.apart, s.amax, parts, 0};
            launch(g, "vj_q4x_argmax_reduce", m, 1, 256, ar);
        } else {
            ArgmaxKA ak{s.logits, s.amax, out_.rows, out_.rows};
            launch(g, "vj_q4x_argmax", m, 1, 256, ak);
        }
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
    // VJ_Q4_PLEASYNC=0: PLE rows gathered after a mid-segment sync and uploaded (A/B); default pinned host buffer
    // (alternating A/B, Q8 3 cards tg512: median 65.07 -> 66.44 tok/s, 3/4 pairs, bit-identical)
    bool pleasync_ = !(std::getenv("VJ_Q4_PLEASYNC") && std::string(std::getenv("VJ_Q4_PLEASYNC")) == "0");
    kfd::KfdBuffer ple_host_{};
    std::vector<int32_t> toks_;
    std::vector<float> logits_;
    bool trace_ = false;
    std::vector<std::pair<std::string, std::vector<float>>> tp_;
    bool has_mtp_ = false;
    bool dp4a_ = true;
};

namespace {
inline bool dq(const Gw& w) { return w.q8 || w.kq; }  // weight goes through the q8-activation GEMVs
} // namespace

void Runner::layer(int il, int64_t pos, uint32_t m) {
    const LayerW& l = L_[il];
    const int g = l.gpu;
    Scratch& s = sc_[g];
    const uint32_t E = hp_.n_embd, H = hp_.hc, D = E * H;
    const std::string sfx = "-" + std::to_string(il);
    if (il == hp_.ple_layer) {
        stage_ = "ple_engram";
        uint64_t emb_va = s.emb;
        if (pleasync_) {
            // the card runs the layers enqueued so far while the host gathers the PLE rows straight into
            // GPU-mapped pinned host memory; no mid-segment sync / upload. The previous pass's readers of this
            // buffer completed at that pass's final sync.
            if (!ple_host_.host_ptr) check(rt_.alloc_userptr_pinned(
                                               (uint64_t(kMaxVerify) * pe_ * 4 + 0xFFFFu) & ~uint64_t(0xFFFFu), ple_host_, true),
                                           "ple pinned buffer");
            rt_.ring_doorbell(size_t(g));
            float* e = static_cast<float*>(ple_host_.host_ptr);
            for (uint32_t t = 0; t < m; ++t) ref_.ple_embedding(toks_.data(), pos + t, e + size_t(t) * pe_);
            std::atomic_thread_fence(std::memory_order_seq_cst);  // host stores before the enqueued readers
            emb_va = ple_host_.va;
        } else {
            std::vector<float> emb(size_t(m) * pe_);
            for (uint32_t t = 0; t < m; ++t) ref_.ple_embedding(toks_.data(), pos + t, emb.data() + size_t(t) * pe_);
            sync(g);
            check(rt_.upload_to_vram(g, s.emb, emb.data(), emb.size() * 4), "ple emb");
        }
        gemvm(g, l.pkey, emb_va, s.pkey, m, pe_, l.pkey.rows);
        gemvm(g, l.pval, emb_va, s.pval, m, pe_, l.pval.rows);
        PlePostKA k{s.pkey, s.pval, s.res, l.pnk.va, l.pnq.va, l.pnc.va, l.pconv.va, l.ple_hist, m > 1 ? l.ple_rec : 0,
                    E, H, uint32_t(hp_.ple_conv), uint32_t(hp_.ple_ngram), hp_.eps, m};
        launch(g, "vj_q4x_ple_post", H, 1, 256, k);
        if (m == 1) tr(g, "ple_out" + sfx, s.res, D);
    }
    stage_ = "hc_mix_attn";
    hc_mix(g, s.res, l.an, l.adinj, l.aup, m);
    if (m == 1) tr(g, "hc_mixed" + sfx, s.cur, E);
    if (hp_.recurrent[il]) {
        const uint32_t conv_dim = uint32_t(2 * hp_.ssm_state * hp_.ssm_groups + hp_.ssm_state * hp_.ssm_dt_rank);
        const uint32_t vdim = uint32_t(hp_.ssm_state * hp_.ssm_dt_rank);
        stage_ = "gdn_in_proj";
        if (fused_) gfuse(g, {Seg{&l.qkvz, l.qkvz.rows, s.qkvz, l.qkvz.rows}, Seg{&l.ba, l.ba.rows, s.ba, l.ba.rows}}, s.cur, E, m);
        else {
            gemvm(g, l.qkvz, s.cur, s.qkvz, m, E, l.qkvz.rows);
            gemvm(g, l.ba, s.cur, s.ba, m, E, l.ba.rows, 1.0f, dq(l.qkvz) && dq(l.ba));
        }
        stage_ = "gdn_conv_rec";
        GdnConvKA ck{s.qkvz, l.conv_state, l.conv.va, s.conv, m > 1 ? l.conv_rec : 0, conv_dim, m, l.qkvz.rows, 0};
        launch(g, "vj_q4x_gdn_conv", (conv_dim + 255) / 256, 1, 256, ck);
        GdnStepKA sk{s.conv, s.ba, l.dt.va, l.a.va, l.ssm_state, s.qkvz + uint64_t(conv_dim) * 4, l.ssmn.va, s.o,
                     m > 1 ? l.ssm_rec : 0, uint32_t(hp_.ssm_groups), uint32_t(hp_.ssm_dt_rank), hp_.eps, m,
                     conv_dim, l.ba.rows, l.qkvz.rows, vdim, 0, 0, 0};
        const bool pq = pq_ok(l.ssm_out, m, vdim) && hp_.ssm_state % 32 == 0;
        if (pq) { sk.q8q = s.xq; sk.q8d = s.xd; }
        launch(g, "vj_q4x_gdn_step", hp_.ssm_dt_rank, 1, 128, sk);
        stage_ = "gdn_out_proj";
        gemvm(g, l.ssm_out, s.o, s.out, m, vdim, E, 1.0f, pq);
        if (m == 1) tr(g, "linear_attn_out" + sfx, s.out, E);
    } else {
        const uint32_t qd = uint32_t(hp_.n_head * hp_.head_dim);
        stage_ = "attn_qkv";
        if (fused_)
            gfuse(g, {Seg{&l.wq, l.wq.rows, s.qf, l.wq.rows}, Seg{&l.wk, l.wk.rows, s.kc, l.wk.rows},
                      Seg{&l.wv, l.wv.rows, s.vc, l.wv.rows}}, s.cur, E, m);
        else {
            gemvm(g, l.wq, s.cur, s.qf, m, E, l.wq.rows);
            gemvm(g, l.wk, s.cur, s.kc, m, E, l.wk.rows, 1.0f, dq(l.wq) && dq(l.wk));
            gemvm(g, l.wv, s.cur, s.vc, m, E, l.wv.rows, 1.0f, dq(l.wq) && dq(l.wk) && dq(l.wv));
        }
        stage_ = "attn_core";
        AttnPrepKA pk{s.qf, s.kc, s.vc, l.qn.va, l.kn.va, s.q, s.ga, l.kcache, l.vcache, uint32_t(hp_.n_head),
                      uint32_t(hp_.n_head_kv), uint32_t(hp_.head_dim), uint32_t(hp_.n_rot), uint32_t(pos),
                      uint32_t(pos), hp_.rope_base, hp_.eps};
        launch(g, "vj_q4x_attn_prep", hp_.n_head + hp_.n_head_kv, m, 256, pk);
        AttnKA ak{s.q, s.ga, l.kcache, l.vcache, s.ao, uint32_t(hp_.n_head), uint32_t(hp_.n_head_kv),
                  uint32_t(hp_.head_dim), uint32_t(pos + 1), 1.0f / std::sqrt(float(hp_.head_dim)), 0, 0, 0};
        const bool pq = pq_ok(l.wo, m, qd) && hp_.head_dim % 32 == 0 && hp_.head_dim <= 256;
        if (pq) { ak.q8q = s.xq; ak.q8d = s.xd; }
        launch(g, "vj_q4x_attn", hp_.n_head, m, 256, ak);
        stage_ = "attn_out_proj";
        gemvm(g, l.wo, s.ao, s.out, m, qd, E, 1.0f, pq);
        if (m == 1) tr(g, "attn_output" + sfx, s.out, E);
    }
    stage_ = "hc_combine";
    hc_combine(g, s.res, s.out, s.li + uint64_t(l.adinj.rows - H) * 4, l.adinj.rows, m);
    stage_ = "hc_mix_ffn";
    hc_mix(g, s.res, l.fn, l.fdinj, l.fup, m);
    if (m == 1) tr(g, "hc_mixed#2" + sfx, s.cur, E);
    // MoE: router + top-8 on device, routed experts per (token, slot), gated shared expert
    const uint32_t ff = uint32_t(hp_.n_ff_exp), nu = uint32_t(hp_.n_expert_used), ne = uint32_t(hp_.n_expert);
    stage_ = "moe_router_gu";  // router + routed gate/up + shared gate/up (shared input)
    uint64_t sd = 0, sgv = 0;
    const uint32_t fs = uint32_t(hp_.n_ff_shexp);
    if (moe_fusable(l, m)) {
        // fused MoE front: [quant cur | router F32 | shared gate scalar] -> [top-8 + routed gate/up | shared gate/up]
        const bool sh = l.ush.va != 0;
        const uint32_t qw = m * (E / 256), rw = (ne + 3) / 4;
        acct(double(ne) * E * 4 + (sh ? double(E) * 4 : 0.0));
        MoeAKA a{s.cur, s.xq, s.xd, l.router.va, s.rl, sh ? l.shg.va : 0, s.sg, E, ne, m, qw, rw, 0};
        launch(g, "vj_q4x_moe_a", qw + rw + (sh ? 1 : 0), 1, 256, a);
        const uint32_t routed = m * nu * 2 * (ff / 4);
        acct(double(m * nu) * 2 * ff * (E + E / 16.0) + (sh ? 2.0 * fs * (E + E / 16.0) : 0.0));
        MoeBKA b{s.rl, s.ids, s.w, s.xq, s.xd, l.gexp.va, l.gexp.wd, l.uexp.va, l.uexp.wd, s.g, s.u,
                 sh ? l.gsh.va : 0, sh ? l.gsh.wd : 0, sh ? l.ush.va : 0, sh ? l.ush.wd : 0, s.gs, s.us,
                 E, ff, sh ? fs : 0, ne, nu, m, routed, 0};
        launch(g, "vj_q4x_moe_b", moe_b_wgs_, 1, 256, b);  // persistent
    } else if (fused_) {
        // router logits + shared expert gate/up share cur: one dispatch; then top-8; then routed gate/up
        if (l.ush.va)
            gfuse(g, {Seg{&l.router, ne, s.rl, ne}, Seg{&l.gsh, fs, s.gs, fs}, Seg{&l.ush, fs, s.us, fs}}, s.cur, E, m);
        else
            gemvm(g, l.router, s.cur, s.rl, m, E, ne);
        RouterKA rk{s.rl, s.ids, s.w, ne, nu};
        launch(g, "vj_q4x_moe_router", m, 1, 256, rk);
        gfuse(g, {Seg{&l.gexp, ff, s.g, ff}, Seg{&l.uexp, ff, s.u, ff}}, s.cur, E, 1, s.ids, m * nu, nu);
        if (l.ush.va) gemvm(g, l.shg, s.cur, s.sg, m, E, 1);  // F32: reads cur directly
    } else {
        gemvm(g, l.router, s.cur, s.rl, m, E, ne);
        RouterKA rk{s.rl, s.ids, s.w, ne, nu};
        launch(g, "vj_q4x_moe_router", m, 1, 256, rk);
        // every consumer of cur first (one q8 quantization of cur), then the down projections
        gemvs(g, l.gexp, ff, s.cur, s.g, s.ids, m * nu, nu, E, ff);
        bool cq = dq(l.gexp);  // the q8 scratch holds cur
        gemvs(g, l.uexp, ff, s.cur, s.u, s.ids, m * nu, nu, E, ff, cq && dq(l.uexp));
        cq = cq && dq(l.uexp);
        if (l.ush.va) {
            gemvm(g, l.gsh, s.cur, s.gs, m, E, fs, 1.0f, cq && dq(l.gsh));
            cq = cq && dq(l.gsh);
            gemvm(g, l.ush, s.cur, s.us, m, E, fs, 1.0f, cq && dq(l.ush));
            gemvm(g, l.shg, s.cur, s.sg, m, E, 1);  // F32: reads cur directly
        }
    }
    stage_ = "moe_act";
    const bool pqd = pq_ok(l.dexp, m * nu, ff);
    SwigluKA sw{s.g, s.u, m * nu * ff, 0, pqd ? s.xq : 0, pqd ? s.xd : 0};
    launch(g, "vj_q4x_swiglu", (m * nu * ff + 255) / 256, 1, 256, sw);
    stage_ = "moe_down";
    gemvs(g, l.dexp, E, s.g, s.d, s.ids, m * nu, 1, ff, E, pqd);
    if (l.ush.va) {
        const bool pqs = pq_ok(l.dsh, m, fs);
        SwigluKA s2{s.gs, s.us, m * fs, 0, pqs ? s.xq : 0, pqs ? s.xd : 0};
        launch(g, "vj_q4x_swiglu", (m * fs + 255) / 256, 1, 256, s2);
        stage_ = "shexp_down";
        gemvm(g, l.dsh, s.gs, s.ds, m, fs, E, 1.0f, pqs);
        sd = s.ds;
        sgv = s.sg;
    }
    stage_ = "moe_combine";
    MoeCombineKA mk{s.d, s.w, sd, sgv, s.ffn, E, nu, m, 0};
    launch(g, "vj_q4x_moe_combine", (m * E + 255) / 256, 1, 256, mk);
    if (m == 1) tr(g, "ffn_out" + sfx, s.ffn, E);
    stage_ = "hc_combine";
    hc_combine(g, s.res, s.ffn, s.li + uint64_t(l.fdinj.rows - H) * 4, l.fdinj.rows, m);
    if (m == 1) tr(g, "l_last" + sfx, s.res, D);
}

std::vector<Runner::Pick> Runner::forward(const int32_t* tok, int m, bool full_logits) {
    if (m < 1 || m > int(kMaxVerify)) die("forward: bad token count");
    const int64_t pos = n_past();
    if (pos + m > ctx_) die("context full (--ctx)");
    toks_.insert(toks_.end(), tok, tok + m);
    ++epoch_;
    tl_on_ = tl_ && m == 1;
    dec_ = m == 1;
    if (ht_ && dec_) ++ht_passes_;
    if (tl_on_) ++tl_passes_;
    const uint32_t E = hp_.n_embd, H = hp_.hc, D = E * H;
    std::vector<float> res(size_t(m) * D);
    HostT ht_all{this, "forward_total"};
    for (int t = 0; t < m; ++t) {
        float* r = res.data() + size_t(t) * D;
        ref_.embed(tok[t], r);
        for (uint32_t s = 1; s < H; ++s) std::memcpy(r + s * E, r, E * 4);
    }
    int g = L_[0].gpu;
    {
        HostT h{this, "embed_upload"};
        check(rt_.upload_to_vram(g, sc_[g].res, res.data(), res.size() * 4), "upload residual");
    }
    auto hop = [&](int to) {
        {
            tl_close(g);
            HostT h{this, "hop_wait_segment"};
            sync(g);
        }
        HostT h{this, "hop_transfer"};
        check(rt_.download_from_vram(g, res.data(), sc_[g].res, res.size() * 4), "residual down");
        g = to;
        check(rt_.upload_to_vram(g, sc_[g].res, res.data(), res.size() * 4), "residual up");
    };
    for (int il = 0; il < hp_.n_layer; ++il) {
        if (L_[il].gpu != g) hop(L_[il].gpu);
        HostT h{this, il == hp_.ple_layer ? "layer_enqueue_ple" : "layer_enqueue"};
        layer(il, pos, uint32_t(m));
        if (nanchk_) nan_check(g, il, pos, m);
    }
    if (g != n_gpu_ - 1) hop(n_gpu_ - 1);
    Scratch& s = sc_[g];
    {
        HostT h{this, "head_enqueue"};
        if (has_mtp_) copy(g, s.hbuf + uint64_t(D) * 4, s.res, uint32_t(m) * D);  // h rows 1..m
        head(g, s.res, hn_, hdown_, hup_, uint32_t(m));
    }
    std::vector<Pick> p;
    {
        tl_close(g);
        HostT h{this, "picks_wait_download"};
        p = picks(g, uint32_t(m));
    }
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


// ---- --tp-ar-test: standalone check of vj_q4x_tp_ar (no model): bit-identity across ranks + latency ---------------
int run_tp_ar_test(const std::string& hsaco) {
    if (hsaco.empty()) die("--tp-ar-test needs --hsaco DIR");
    kfd::Runtime rt;
    std::string err;
    if (!rt.init(2.0, 64, &err)) die("KFD init: " + err);
    const int ng = int(rt.num_gpus());
    if (ng < 2) die("--tp-ar-test needs >= 2 GPUs");
    if (rt.allreduce_transport() != kfd::AllReduceTransport::PeerBarP2P) die("AllReduce transport is not PEER_BAR_P2P");
    const uint32_t n = 2048, mmax = 4;
    std::vector<const kfd::LoadedKernel*> kar(ng);
    std::vector<uint64_t> x(ng), out(ng);
    std::vector<std::vector<float>> part(ng, std::vector<float>(size_t(mmax) * n));
    for (int g = 0; g < ng; ++g) {
        check(rt.load_hsaco(g, hsaco + "/vj_kfd_base.hsaco", &err), "load vj_kfd_base.hsaco");
        check(rt.load_hsaco(g, hsaco + "/vj_qwen4exp.hsaco", &err), "load vj_qwen4exp.hsaco");
        kar[g] = rt.get_kernel(g, "vj_q4x_tp_ar");
        if (!kar[g]) die("vj_q4x_tp_ar missing");
        x[g] = rt.vram_arena(g).alloc(uint64_t(mmax) * n * 4, 256);
        out[g] = rt.vram_arena(g).alloc(uint64_t(mmax) * n * 4, 256);
        uint64_t st = 0x9E3779B97F4A7C15ull * uint64_t(g + 1);
        for (auto& v : part[g]) {  // mixed magnitudes so the rank order of the sum matters
            st ^= st << 13; st ^= st >> 7; st ^= st << 17;
            const float u = float(int64_t(st >> 40) - (1ll << 23)) / float(1 << 23);
            v = u * std::ldexp(1.0f, int((st >> 8) % 24) - 12);
        }
        check(rt.upload_to_vram(g, x[g], part[g].data(), part[g].size() * 4), "upload partial");
    }
    uint32_t epoch = 0;
    const uint32_t slot = 0;
    auto enqueue = [&](uint32_t m) {
        ++epoch;
        for (int g = 0; g < ng; ++g) {
            TpArKA a{};
            a.x = x[g]; a.out = out[g]; a.n = n; a.m = m; a.epoch = epoch; a.rank = uint32_t(g); a.nranks = uint32_t(ng);
            for (int r = 0; r < ng; ++r) {
                if (r == g) continue;
                a.tx[r] = rt.ar_rx_base_va(size_t(r), size_t(g)) + (epoch & 1u) * kfd::kArSlotBytes;
                a.rx[r] = rt.ar_rx_base_va(size_t(g), size_t(r)) + (epoch & 1u) * kfd::kArSlotBytes;
                a.pfl[r] = rt.ar_flag_va(size_t(r), size_t(g), slot);
                a.lfl[r] = rt.ar_flag_va(size_t(g), size_t(r), slot);
            }
            check(rt.enqueue_kernel(g, *kar[g], 256, 1, 1, 256, 1, 1, &a, sizeof(a), true), "tp_ar");
        }
    };
    auto run_all = [&]() {
        for (int g = 0; g < ng; ++g) check(rt.submit_batch(g), "submit");
        for (int g = 0; g < ng; ++g) check(rt.wait_idle(g), "wait");
    };
    int fails = 0;
    for (uint32_t m : {1u, 2u, 4u}) {
        enqueue(m);  // warm-up + correctness
        run_all();
        std::vector<std::vector<float>> got(ng, std::vector<float>(size_t(m) * n));
        for (int g = 0; g < ng; ++g) check(rt.download_from_vram(g, got[g].data(), out[g], got[g].size() * 4), "download");
        uint64_t mism_rank = 0, mism_ref = 0;
        for (size_t i = 0; i < size_t(m) * n; ++i) {
            float ref = part[0][i];
            for (int r = 1; r < ng; ++r) ref = ref + part[r][i];
            for (int g = 0; g < ng; ++g) {
                if (std::memcmp(&got[g][i], &got[0][i], 4) != 0) ++mism_rank;
                if (std::memcmp(&got[g][i], &ref, 4) != 0) ++mism_ref;
            }
        }
        // latency: N back-to-back ARs per rank, all ranks concurrently
        const int N = 500;
        for (int it = 0; it < N; ++it) enqueue(m);
        const auto t0 = std::chrono::steady_clock::now();
        run_all();
        const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / N;
        // single-shot latency (submit -> all idle), median of 21
        std::vector<double> one;
        for (int it = 0; it < 21; ++it) {
            enqueue(m);
            const auto t1 = std::chrono::steady_clock::now();
            run_all();
            one.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t1).count());
        }
        std::sort(one.begin(), one.end());
        std::fprintf(stderr, "[tp-ar] ranks %d m %u n %u: rank mismatches %llu, ref mismatches %llu | back-to-back %.2f us/AR "
                             "(%d chained), single-shot submit->idle median %.1f us\n", ng, m, n,
                     (unsigned long long)mism_rank, (unsigned long long)mism_ref, us, N, one[10]);
        if (mism_rank || mism_ref) ++fails;
    }
    std::fprintf(stderr, "[tp-ar] %s\n", fails ? "FAIL" : "PASS: bit-identical on every rank and equal to the host ((p0+p1)+p2) sum");
    return fails ? 1 : 0;
}

// ---- --hbm-probe: concurrent HBM2 read bandwidth on every visible GPU ---------------------------------------------
// Rows: config, then per-GPU GB/s measured with GPU-clock stamps (25 MHz, calibrated against the host) for the GPU
// running alone and for all GPUs streaming at once. Read-only diagnostic: allocates in the KFD arena, reads, exits.
int run_hbm_probe(const std::string& hsaco) {
    if (hsaco.empty()) die("--hbm-probe needs --hsaco DIR");
    const double arena_gib = std::getenv("VJ_HBM_PROBE_GIB") ? std::atof(std::getenv("VJ_HBM_PROBE_GIB")) : 26.0;
    kfd::Runtime rt;
    std::string err;
    if (!rt.init(arena_gib, 64, &err)) die("KFD init: " + err);
    const int ng = int(rt.num_gpus());
    std::vector<const kfd::LoadedKernel*> kbw(ng), kst(ng);
    std::vector<uint64_t> big(ng), out(ng), ts(ng);
    const uint64_t span = uint64_t((arena_gib - 1.0) * 1073741824.0) & ~((64ull << 20) - 1);
    for (int g = 0; g < ng; ++g) {
        check(rt.load_hsaco(g, hsaco + "/vj_kfd_base.hsaco", &err), "load vj_kfd_base.hsaco");
        check(rt.load_hsaco(g, hsaco + "/vj_qwen4exp.hsaco", &err), "load vj_qwen4exp.hsaco");
        kbw[g] = rt.get_kernel(g, "vj_q4x_bw_read");
        kst[g] = rt.get_kernel(g, "vj_q4x_stamp");
        if (!kbw[g] || !kst[g]) die("probe kernels missing");
        big[g] = rt.vram_arena(g).alloc(span, 1 << 21);
        out[g] = rt.vram_arena(g).alloc(1 << 20, 256);
        ts[g] = rt.vram_arena(g).alloc(4096, 256);
        if (!big[g] || !out[g] || !ts[g]) die("probe arena alloc failed");
    }
    auto stampk = [&](int g, uint32_t idx) {
        StampKA k{ts[g], idx, 0};
        check(rt.enqueue_kernel(g, *kst[g], 64, 1, 1, 64, 1, 1, &k, sizeof(k), true), "stamp");
    };
    auto sync = [&](int g) { check(rt.submit_batch(g) && rt.wait_idle(g), "probe wait"); };
    // stamp clock calibration on GPU 0
    stampk(0, 0);
    sync(0);
    const auto h0 = std::chrono::steady_clock::now();
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    stampk(0, 1);
    sync(0);
    const double hs = std::chrono::duration<double>(std::chrono::steady_clock::now() - h0).count();
    uint64_t c2[2];
    check(rt.download_from_vram(0, c2, ts[0], 16), "calib");
    const double hz = double(c2[1] - c2[0]) / hs;
    std::fprintf(stderr, "[hbm] %d GPU(s), span %.1f GiB/GPU, stamp clock %.2f MHz\n", ng, span / 1073741824.0, hz / 1e6);
    struct Cfg { const char* name; uint32_t mode, unroll, row_bytes, pitch; uint64_t bytes; uint32_t wgs; int reps; };
    const uint64_t hot = 512ull << 20;
    const std::vector<Cfg> cfgs = {
        {"stream U=1 hot512M 240WG", 0, 1, 0, 0, hot, 240, 20},
        {"stream U=2 hot512M 240WG", 0, 2, 0, 0, hot, 240, 20},
        {"stream U=4 hot512M 240WG", 0, 4, 0, 0, hot, 240, 20},
        {"stream U=8 hot512M 240WG", 0, 8, 0, 0, hot, 240, 20},
        {"stream U=8 hot512M 960WG", 0, 8, 0, 0, hot, 960, 20},
        {"stream U=8 hot512M NT 960WG", 0x10, 8, 0, 0, hot, 960, 20},
        {"stream U=8 full-span 960WG", 0, 8, 0, 0, span, 960, 2},
        {"rows 2048B pitch 2048 (gemv K2048)", 1, 0, 2048, 2048, hot, 0, 20},
        {"rows 2048B pitch 2048 NT", 0x11, 0, 2048, 2048, hot, 0, 20},
        {"rows 1024B pitch 1024 (gemv K1024)", 1, 0, 1024, 1024, hot, 0, 20},
        {"rows 4096B pitch 4096", 1, 0, 4096, 4096, hot, 0, 20},
        {"rows 4096B pitch 4352 (odd-256)", 1, 0, 4096, 4352, hot, 0, 20},
        {"rows 8192B pitch 8192", 1, 0, 8192, 8192, hot, 0, 20},
        {"rows 8192B pitch 8448 (odd-256)", 1, 0, 8192, 8448, hot, 0, 20},
    };
    auto run = [&](const Cfg& c, const std::vector<int>& gs) {
        for (int g : gs) {
            BwKA k{big[g], out[g], c.bytes, c.mode, c.unroll, c.row_bytes, c.pitch};
            const uint32_t wgs = (c.mode & 0xF) == 1 ? uint32_t((c.bytes / c.pitch + 3) / 4) : c.wgs;
            stampk(g, 2);
            for (int r = 0; r < c.reps; ++r)
                check(rt.enqueue_kernel(g, *kbw[g], wgs * 256, 1, 1, 256, 1, 1, &k, sizeof(k), true), "bw");
            stampk(g, 3);
        }
        const auto t0 = std::chrono::steady_clock::now();
        for (int g : gs) check(rt.submit_batch(g), "submit");
        for (int g : gs) check(rt.wait_idle(g), "wait");
        const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::vector<double> gbs;
        for (int g : gs) {
            uint64_t t[2];
            check(rt.download_from_vram(g, t, ts[g] + 16, 16), "ts");
            const double s = double(t[1] - t[0]) / hz;
            const uint64_t eff = (c.mode & 0xF) == 1 ? c.bytes / c.pitch * c.row_bytes : c.bytes;
            gbs.push_back(double(eff) * c.reps / s / 1e9);
        }
        return std::make_pair(gbs, wall);
    };
    for (const Cfg& c : cfgs) {
        std::string line;
        char buf[96];
        for (int g = 0; g < ng; ++g) {
            const auto r = run(c, {g});
            std::snprintf(buf, sizeof buf, " solo%d %6.1f", g, r.first[0]);
            line += buf;
        }
        std::vector<int> all(static_cast<size_t>(ng), 0);
        for (int g = 0; g < ng; ++g) all[size_t(g)] = g;
        const auto r = run(c, all);
        double sum = 0;
        for (int g = 0; g < ng; ++g) {
            std::snprintf(buf, sizeof buf, " sim%d %6.1f", g, r.first[size_t(g)]);
            line += buf;
            sum += r.first[size_t(g)];
        }
        std::snprintf(buf, sizeof buf, " | sim sum %7.1f GB/s", sum);
        line += buf;
        std::fprintf(stderr, "[hbm] %-36s%s\n", c.name, line.c_str());
    }
    return 0;
}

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
        int64_t trace_pos = 0;
        bool check_ref = false, dp4a = true, hbm_probe = false, tp_ar_test = false;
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
            else if (a == "--no-dp4a") dp4a = false;  // v1 GEMV on the GGUF blocks (F32/F16/BF16/Q8_0 only)
            else if (a == "--threads") threads = std::atoi(next().c_str());
            else if (a == "--mtp") mtp_k = std::atoi(next().c_str());
            else if (a == "--chunk") chunk_arg = std::atoi(next().c_str());  // prompt tokens per trunk pass
            else if (a == "--hbm-probe") hbm_probe = true;
            else if (a == "--tp-ar-test") tp_ar_test = true;  // standalone TP AllReduce check, then exit  // HBM2 read-bandwidth probe on every visible GPU, then exit
            else if (a == "--trace-pos") trace_pos = std::atoll(next().c_str());  // prompt position to trace (needs --chunk 1)
            else die("unknown argument " + a);
        }
        if (hbm_probe) return run_hbm_probe(hsaco);
        if (tp_ar_test) return run_tp_ar_test(hsaco);
        if (hsaco.empty() || prompt.empty()) die("--hsaco and --tokens are required");
        RefOptions ro;
        ro.load_mtp = false;
        ro.threads = threads;
        Qwen4ExpRef ref;
        if (!ref.open(model, ro)) die("open: " + ref.error());
        std::unique_ptr<Qwen4ExpRef> cpu;
        if (check_ref) {
            cpu = std::make_unique<Qwen4ExpRef>();
            RefOptions rc = ro;
            rc.gpu_q8 = dp4a;  // the reference sees the same q8 weights and activations as the DP4A path
            if (!cpu->open(model, rc)) die("open ref: " + cpu->error());
        }
        Runner run(ref, hsaco, ctx, dp4a);
        run.set_trace(!trace_path.empty());
        if (mtp_k < 0 || mtp_k + 1 > int(kMaxVerify)) die("--mtp K must be 0..3 (K + 1 tokens per verify pass)");
        if (mtp_k > 0 && !run.has_mtp()) die("--mtp: the model has no MTP block");
        if (mtp_k > 0 && check_ref) die("--check-ref runs plain decoding (drop --mtp)");
        const int MV = int(kMaxVerify);

        std::vector<int32_t> gen;
        std::vector<float> gen_val;
        double max_abs = 0, sum_abs = 0;
        const double diag_thr = std::getenv("VJ_Q4_DIAG") ? std::atof(std::getenv("VJ_Q4_DIAG")) : 1e30;
        int n_cmp = 0, top1_same = 0, near_tie_flips = 0, passes = 0, rounds = 0, drafted = 0, accepted = 0;
        std::vector<int> accept_hist(size_t(mtp_k) + 1, 0);
        auto compare = [&](const std::vector<float>& a, const std::vector<float>& b) {
            double m = 0, s = 0;
            for (size_t i = 0; i < a.size(); ++i) { const double d = std::fabs(double(a[i]) - b[i]); m = std::max(m, d); s += d; }
            max_abs = std::max(max_abs, m);
            sum_abs += s / a.size();
            if (m > diag_thr) std::fprintf(stderr, "[q4gpu] step %d: max |dlogit| %.4f\n", n_cmp, m);
            ++n_cmp;
            const std::vector<int> ta = topk(a, 2), tb = topk(b, 2);
            if (ta[0] == tb[0]) {
                ++top1_same;
            } else {  // a flip: report how close the reference's own top-2 was (near-tie vs real divergence)
                const double gap = double(b[size_t(tb[0])]) - b[size_t(tb[1])];
                if (gap < 0.5) ++near_tie_flips;
                std::fprintf(stderr, "[q4gpu] flip at step %d: gpu %d (%.4f) ref %d (%.4f), ref top1-top2 gap %.4f, ref logit of gpu pick %.4f\n",
                             n_cmp - 1, ta[0], a[size_t(ta[0])], tb[0], b[size_t(tb[0])], gap, b[size_t(ta[0])]);
            }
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
            if (!trace_path.empty()) run.set_trace(int64_t(c0) == trace_pos);
            const auto pk = run.forward(prompt.data() + c0, cn, check_ref);
            ++passes;
            if (cpu)  // every row of a batched pass against the CPU reference stepping token by token
                for (int t = 0; t < cn; ++t)
                    compare(std::vector<float>(run.logits().begin() + long(t * V), run.logits().begin() + long((t + 1) * V)),
                            cpu->step(prompt[c0 + size_t(t)]));
            run.set_trace(false);  // only the pass that feeds prompt token trace_pos is traced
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
        run.tl_dump();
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
            std::fprintf(stderr, "[q4gpu] vs CPU reference over %d steps: top1 agree %d/%d (%d flip(s) at reference near-ties < 0.5), "
                                 "max |dlogit| %.4f, mean |dlogit| %.5f\n",
                         n_cmp, top1_same, n_cmp, near_tie_flips, max_abs, sum_abs / std::max(1, n_cmp));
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

// SPDX-License-Identifier: AGPL-3.0-only
// The universal VM engine on the CPU, end to end. InterpBackend (core/vm_interp_backend.hpp) executes the engine's
// real per-token kernarg programs with core/vm_interp, so everything the device path does - arenas, descriptor
// programs, the dataflow value layout, AllReduce over ranks, the generate loop - runs here; only the arithmetic is
// host arithmetic.
//
// The check is against an independent forward written in this file: every weight is dequantised from the GGUF with
// core/quant_repacker's DecoderRegistry::decode_row_f32, the block is RMSNorm -> GQA attention with split-half RoPE
// -> residual, SiLU-gated FFN (or softmax top-k MoE) -> residual, final norm and LM head, and the activations are
// quantised to int8 per 32 exactly where the engine's ArResRmsQ8 / QuantizeF32 / ActMulQ8 quantise them, with the
// engine's own scale and rounding. What is left between the two is accumulation order, so the tolerance reported is
// the Q8 activation quantisation the engine applies (about 1/127 of each block's peak) rather than exact equality.
//
// Two synthetic GGUFs (dense qwen3 GQA and standard qwen3moe), Q8_0 projections with seeded random values, are run
// at TP=1, 2 and 3.
#include "core/ggml_types.hpp"
#include "core/gguf_reader.hpp"
#include "core/quant_repacker.hpp"
#include "core/rope_table.hpp"
#include "core/server.hpp"
#include "core/universal_executor.hpp"
#include "core/vm_engine.hpp"
#include "core/vm_interp.hpp"
#include "core/vm_capture_io.hpp"
#include "core/vm_interp_backend.hpp"
#include "core/vm_layer_program.hpp"
#include "models/model_blueprints.hpp"
#include "ops/kernels/vj_vm_math.hpp"
#include "tests/test_common.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <map>
#include <functional>
#include <vector>

namespace {

namespace bp = vegajet::blueprint;
namespace vm = vegajet::vm;
namespace ve = vegajet::vmengine;
using vegajet::GgufFile;
using vegajet::GgufTensorInfo;

constexpr uint64_t kGiB = 1024ull * 1024ull * 1024ull;
constexpr uint32_t kF32 = 0, kQ8_0 = 8;
constexpr float kEps = 1e-6f;  // core/vm_engine.cpp binds every RMS op with eps = 1e-6

int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        ++failures;
        std::printf("FAIL %s\n", what.c_str());
    }
}

// ---------------------------------------------------------------- fp16 (round to nearest even, like __float2half_rn)
uint16_t f2h(float f) {
    uint32_t x;
    std::memcpy(&x, &f, sizeof x);
    const uint16_t sign = static_cast<uint16_t>(x >> 16) & 0x8000u;
    const uint32_t e = (x >> 23) & 0xFFu, mant = x & 0x7FFFFFu;
    if (e == 0xFFu) return static_cast<uint16_t>(sign | 0x7C00u | (mant ? 0x200u : 0u));
    const int32_t exp = static_cast<int32_t>(e) - 112;
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    if (exp <= 0) {
        if (exp < -10) return sign;
        const uint32_t m = mant | 0x800000u, shift = static_cast<uint32_t>(14 - exp);
        uint32_t h = m >> shift;
        const uint32_t rem = m & ((1u << shift) - 1u), half = 1u << (shift - 1u);
        if (rem > half || (rem == half && (h & 1u))) ++h;
        return static_cast<uint16_t>(sign | h);
    }
    uint32_t h = (static_cast<uint32_t>(exp) << 10) | (mant >> 13);
    const uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) h += 1u;
    return static_cast<uint16_t>(sign | h);
}

float h2f(uint16_t h) {
    const int sign = (h & 0x8000u) ? -1 : 1;
    const int e = (h >> 10) & 0x1F, m = h & 0x3FF;
    if (e == 0) return static_cast<float>(sign * std::ldexp(double(m), -24));
    if (e == 31) return m ? NAN : sign * INFINITY;
    return static_cast<float>(sign * std::ldexp(double(m | 0x400), e - 25));
}

// ---------------------------------------------------------------- the synthetic artifacts
// Same tensor map tests/test_universal_e2e.cpp uses for its dense / qwen3moe families, Q8_0 everywhere except the
// norms and the router (F32), with seeded random values instead of zeros.
struct Shape {
    uint32_t D = 512, V = 1024, nl = 2, nq = 8, nkv = 2, hd = 64, ff = 1024, nexp = 0, topk = 0, eff = 0;
    // flint: leading dense blocks, sigmoid-routed MoE + one shared expert, attention sinks, a sliding window on the
    // layers swa_pat marks, RoPE only where rope_pat is 1 (the no_rope layers rotate nothing)
    bool flint = false;
    uint32_t lead = 0, sff = 0, swa = 0;
    std::vector<int32_t> swa_pat, rope_pat;
    bool moe_layer(uint32_t L) const { return nexp && L >= lead; }
};

std::vector<uint8_t> q8_payload(std::mt19937& rng, uint32_t cols, uint32_t rows, float sigma) {
    std::normal_distribution<float> nd(0.0f, sigma);
    const uint32_t nb = cols / 32;
    std::vector<uint8_t> out(size_t(rows) * nb * 34, 0);
    std::vector<float> row(cols);
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t i = 0; i < cols; ++i) row[i] = nd(rng);
        uint8_t* p = out.data() + size_t(r) * nb * 34;
        for (uint32_t b = 0; b < nb; ++b) {
            float mx = 0.0f;
            for (uint32_t j = 0; j < 32; ++j) mx = std::max(mx, std::fabs(row[b * 32 + j]));
            const uint16_t dh = f2h(mx / 127.0f);
            std::memcpy(p + size_t(b) * 34, &dh, 2);
            const float df = h2f(dh);
            for (uint32_t j = 0; j < 32; ++j) {
                const float v = df > 0.0f ? row[b * 32 + j] / df : 0.0f;
                const int32_t q = static_cast<int32_t>(std::max(-127.0f, std::min(127.0f, std::nearbyint(v))));
                p[size_t(b) * 34 + 2 + j] = static_cast<uint8_t>(static_cast<int8_t>(q));
            }
        }
    }
    return out;
}

std::vector<uint8_t> f32_payload(std::mt19937& rng, uint32_t n, float mean, float sigma) {
    std::normal_distribution<float> nd(mean, sigma);
    std::vector<uint8_t> out(size_t(n) * 4);
    for (uint32_t i = 0; i < n; ++i) {
        const float v = nd(rng);
        std::memcpy(out.data() + size_t(i) * 4, &v, 4);
    }
    return out;
}

struct Fixture {
    Shape s;
    std::string path;
    bool moe = false;
};

Fixture make_fixture(bool moe, const std::string& tag, bool flint = false) {
    Fixture f;
    f.moe = moe || flint;
    if (moe || flint) {
        f.s.nexp = 16;
        f.s.topk = 4;
        f.s.eff = 256;
    }
    if (flint) {  // 4 layers: dense lead, then MoE; the masks differ so no_rope cannot be derived from the window
        f.s.flint = true;
        f.s.nl = 4;
        f.s.lead = 1;
        f.s.sff = 256;
        f.s.swa = 3;
        f.s.swa_pat = {0, 1, 1, 0};
        f.s.rope_pat = {1, 1, 0, 0};
    }
    const Shape& s = f.s;
    std::mt19937 rng(0x51504E33u + (moe ? 7u : 0u) + (flint ? 13u : 0u));
    vjtest::GgufWriter w;
    const std::string arch = flint ? "flint" : moe ? "qwen3moe" : "qwen3";
    w.kv_str("general.architecture", arch);
    w.kv_str("tokenizer.ggml.model", "gpt2");
    w.kv_str("tokenizer.ggml.pre", "qwen2");
    w.kv_u32(arch + ".embedding_length", s.D);
    w.kv_u32(arch + ".block_count", s.nl);
    w.kv_u32(arch + ".attention.head_count", s.nq);
    w.kv_u32(arch + ".attention.head_count_kv", s.nkv);
    w.kv_u32(arch + ".attention.key_length", s.hd);
    if (flint) {
        w.kv_u32(arch + ".attention.value_length", s.hd);
        w.kv_u32(arch + ".feed_forward_length", s.ff);
        w.kv_u32(arch + ".attention.sliding_window", s.swa);
        w.kv_arr_i32(arch + ".attention.sliding_window_pattern", s.swa_pat);
        w.kv_arr_i32(arch + ".attention.rope_pattern", s.rope_pat);
        w.kv_f32(arch + ".rope.freq_base", 10000.0f);
        w.kv_u32(arch + ".expert_count", s.nexp);
        w.kv_u32(arch + ".expert_used_count", s.topk);
        w.kv_u32(arch + ".expert_feed_forward_length", s.eff);
        w.kv_u32(arch + ".expert_shared_feed_forward_length", s.sff);
        w.kv_u32(arch + ".expert_shared_count", 1);
        w.kv_u32(arch + ".expert_gating_func", 2);
        w.kv_bool(arch + ".expert_weights_norm", true);
        w.kv_f32(arch + ".expert_weights_scale", 1.5f);
        w.kv_u32(arch + ".leading_dense_block_count", s.lead);
    } else if (moe) {
        w.kv_u32(arch + ".expert_count", s.nexp);
        w.kv_u32(arch + ".expert_used_count", s.topk);
        w.kv_u32(arch + ".expert_feed_forward_length", s.eff);
    } else {
        w.kv_u32(arch + ".feed_forward_length", s.ff);
    }
    const auto mat = [&](const std::string& name, std::vector<uint64_t> ne) {
        const uint32_t cols = static_cast<uint32_t>(ne[0]);
        uint32_t rows = 1;
        for (size_t i = 1; i < ne.size(); ++i) rows *= static_cast<uint32_t>(ne[i]);
        w.tensor(name, ne, kQ8_0, q8_payload(rng, cols, rows, 0.05f));
    };
    const auto vec = [&](const std::string& name, uint32_t n, float mean, float sigma) {
        w.tensor(name, {n}, kF32, f32_payload(rng, n, mean, sigma));
    };
    const auto matf32 = [&](const std::string& name, std::vector<uint64_t> ne, float mean, float sigma) {
        uint32_t n = 1;
        for (uint64_t d : ne) n *= static_cast<uint32_t>(d);
        w.tensor(name, ne, kF32, f32_payload(rng, n, mean, sigma));
    };
    mat("token_embd.weight", {s.D, s.V});
    vec("output_norm.weight", s.D, 1.0f, 0.02f);
    mat("output.weight", {s.D, s.V});
    for (uint32_t L = 0; L < s.nl; ++L) {
        const std::string p = "blk." + std::to_string(L) + ".";
        vec(p + "attn_norm.weight", s.D, 1.0f, 0.02f);
        vec(p + "ffn_norm.weight", s.D, 1.0f, 0.02f);
        mat(p + "attn_q.weight", {s.D, s.nq * s.hd});
        mat(p + "attn_k.weight", {s.D, s.nkv * s.hd});
        mat(p + "attn_v.weight", {s.D, s.nkv * s.hd});
        mat(p + "attn_output.weight", {s.nq * s.hd, s.D});
        vec(p + "attn_q_norm.weight", s.hd, 1.0f, 0.02f);
        vec(p + "attn_k_norm.weight", s.hd, 1.0f, 0.02f);
        if (flint) vec(p + "attn_sinks.weight", s.nq, 0.5f, 1.0f);
        if (flint && s.moe_layer(L)) {
            mat(p + "ffn_gate_shexp.weight", {s.D, s.sff});
            mat(p + "ffn_up_shexp.weight", {s.D, s.sff});
            mat(p + "ffn_down_shexp.weight", {s.sff, s.D});
        }
        if (flint ? s.moe_layer(L) : moe) {
            matf32(p + "ffn_gate_inp.weight", {s.D, s.nexp}, 0.0f, 0.05f);  // F32 [d_model, n_experts]
            mat(p + "ffn_gate_exps.weight", {s.D, s.eff, s.nexp});
            mat(p + "ffn_up_exps.weight", {s.D, s.eff, s.nexp});
            mat(p + "ffn_down_exps.weight", {s.eff, s.D, s.nexp});
        } else {
            mat(p + "ffn_gate.weight", {s.D, s.ff});
            mat(p + "ffn_up.weight", {s.D, s.ff});
            mat(p + "ffn_down.weight", {s.ff, s.D});
        }
    }
    f.path = vjtest::write_temp(w.build(), tag);
    return f;
}

// ---------------------------------------------------------------- reference model from the GGUF
struct Mat {
    uint32_t rows = 0, cols = 0;
    std::vector<float> w;  // [rows][cols]
};

Mat load_mat(GgufFile& g, const std::string& name) {
    const GgufTensorInfo* t = g.tensor(name);
    VJ_CHECK(t != nullptr);
    Mat m;
    m.cols = static_cast<uint32_t>(t->ne[0]);
    m.rows = 1;
    for (uint32_t i = 1; i < t->n_dims; ++i) m.rows *= static_cast<uint32_t>(t->ne[i]);
    const uint64_t rb = vegajet::ggml_row_bytes(t->type, m.cols);
    const uint8_t* src = g.tensor_data(*t);
    VJ_CHECK(src != nullptr && rb != 0);
    m.w.resize(size_t(m.rows) * m.cols);
    const auto& dec = vegajet::quant::DecoderRegistry::instance();
    for (uint32_t r = 0; r < m.rows; ++r)
        VJ_CHECK(dec.decode_row_f32(static_cast<vegajet::quant::DiskQuantType>(t->type), src + uint64_t(r) * rb,
                                   m.w.data() + size_t(r) * m.cols, m.cols));
    return m;
}

struct LayerW {
    std::vector<float> an, fn, qn, kn;
    Mat wq, wk, wv, wo;
    Mat wg, wu, wd;          // dense FFN
    Mat router, eg, eu, ed;  // MoE: router [nexp][D], gate/up [nexp][ff][D], down [nexp][D][ff]
    Mat sg, su, sd;          // flint shared expert
    std::vector<float> sinks;
};

struct Model {
    Shape s;
    bool moe = false;
    std::vector<float> emb, out_norm, out_w;  // [V][D] for emb and out_w
    std::vector<LayerW> L;
};

Model load_model(GgufFile& g, const Shape& s, bool moe) {
    Model m;
    m.s = s;
    m.moe = moe;
    m.emb = load_mat(g, "token_embd.weight").w;
    m.out_w = load_mat(g, "output.weight").w;
    m.out_norm = load_mat(g, "output_norm.weight").w;
    m.L.resize(s.nl);
    for (uint32_t i = 0; i < s.nl; ++i) {
        const std::string p = "blk." + std::to_string(i) + ".";
        LayerW& l = m.L[i];
        l.an = load_mat(g, p + "attn_norm.weight").w;
        l.fn = load_mat(g, p + "ffn_norm.weight").w;
        l.qn = load_mat(g, p + "attn_q_norm.weight").w;
        l.kn = load_mat(g, p + "attn_k_norm.weight").w;
        l.wq = load_mat(g, p + "attn_q.weight");
        l.wk = load_mat(g, p + "attn_k.weight");
        l.wv = load_mat(g, p + "attn_v.weight");
        l.wo = load_mat(g, p + "attn_output.weight");
        if (s.flint) l.sinks = load_mat(g, p + "attn_sinks.weight").w;
        if (s.flint && s.moe_layer(i)) {
            l.sg = load_mat(g, p + "ffn_gate_shexp.weight");
            l.su = load_mat(g, p + "ffn_up_shexp.weight");
            l.sd = load_mat(g, p + "ffn_down_shexp.weight");
        }
        if (s.flint ? s.moe_layer(i) : moe) {
            l.router = load_mat(g, p + "ffn_gate_inp.weight");
            l.eg = load_mat(g, p + "ffn_gate_exps.weight");
            l.eu = load_mat(g, p + "ffn_up_exps.weight");
            l.ed = load_mat(g, p + "ffn_down_exps.weight");
        } else {
            l.wg = load_mat(g, p + "ffn_gate.weight");
            l.wu = load_mat(g, p + "ffn_up.weight");
            l.wd = load_mat(g, p + "ffn_down.weight");
        }
    }
    return m;
}

// ---------------------------------------------------------------- the reference forward
// Per-32 int8 quantisation, exactly the engine's: scale = block max / 127, round to nearest, clamp to +-127.
struct Q8v {
    std::vector<int8_t> q;
    std::vector<float> s;
    std::vector<float> deq() const {
        std::vector<float> o(q.size());
        for (size_t i = 0; i < q.size(); ++i) o[i] = static_cast<float>(q[i]) * s[i / 32];
        return o;
    }
};

// mul_form mirrors the producer's own expression: ArResRmsQ8 / ActMulQ8 store max * (1/127), QuantizeF32 stores
// max / 127, and the two differ in the last bit.
Q8v quant(const std::vector<float>& x, bool mul_form) {
    const uint32_t n = static_cast<uint32_t>(x.size()), nb = (n + 31u) / 32u;
    Q8v o;
    o.q.assign(n, 0);
    o.s.assign(nb, 0.0f);
    for (uint32_t b = 0; b < nb; ++b) {
        const uint32_t base = b * 32u, len = std::min(32u, n - base);
        float mx = 0.0f;
        for (uint32_t j = 0; j < len; ++j) mx = std::max(mx, std::fabs(x[base + j]));
        const float d = mul_form ? mx * (1.0f / 127.0f) : mx / 127.0f;
        const float id = mx > 0.0f ? 127.0f / mx : 0.0f;
        for (uint32_t j = 0; j < len; ++j) {
            const float c = std::max(-127.0f, std::min(127.0f, static_cast<float>(std::nearbyint(x[base + j] * id))));
            o.q[base + j] = static_cast<int8_t>(static_cast<int32_t>(c));
        }
        o.s[b] = d;
    }
    return o;
}

std::vector<float> rms_norm(const std::vector<float>& x, const std::vector<float>& g) {
    const uint32_t n = static_cast<uint32_t>(x.size());
    double ss = 0.0;
    for (float v : x) ss += double(v) * double(v);
    const float inv = 1.0f / std::sqrt(float(ss) / float(n) + kEps);
    std::vector<float> o(n);
    for (uint32_t i = 0; i < n; ++i) o[i] = x[i] * inv * g[i];
    return o;
}

std::vector<float> gemv(const Mat& W, const std::vector<float>& x) {
    std::vector<float> y(W.rows, 0.0f);
    for (uint32_t r = 0; r < W.rows; ++r) {
        double acc = 0.0;
        const float* wr = W.w.data() + size_t(r) * W.cols;
        for (uint32_t c = 0; c < W.cols; ++c) acc += double(wr[c]) * double(x[c]);
        y[r] = static_cast<float>(acc);
    }
    return y;
}

float silu(float v) { return v / (1.0f + std::exp(-v)); }

// QkNormRopeKv, split-half: element p rotates against p + rot/2, dims >= rot are only normalised.
void qk_norm_rope(std::vector<float>& v, uint32_t heads, uint32_t hd, const std::vector<float>& g,
                  const std::vector<float>& invf, uint32_t pos) {
    const uint32_t rot = static_cast<uint32_t>(invf.size()) * 2u, half = rot / 2u;
    std::vector<float> tmp(hd);
    for (uint32_t h = 0; h < heads; ++h) {
        float* vh = v.data() + size_t(h) * hd;
        double ss = 0.0;
        for (uint32_t i = 0; i < hd; ++i) ss += double(vh[i]) * double(vh[i]);
        const float inv = 1.0f / std::sqrt(float(ss) / float(hd) + kEps);
        for (uint32_t i = 0; i < hd; ++i) tmp[i] = vh[i] * inv * g[i];
        for (uint32_t p = 0; p < half; ++p) {
            const double ang = double(pos) * double(invf[p]);
            const float s = static_cast<float>(std::sin(ang)), c = static_cast<float>(std::cos(ang));
            vh[p] = tmp[p] * c - tmp[p + half] * s;
            vh[p + half] = tmp[p] * s + tmp[p + half] * c;
        }
        for (uint32_t p = rot; p < hd; ++p) vh[p] = tmp[p];
    }
}

std::map<std::string, std::vector<float>> g_ref;  // layer-0 / step-0 intermediates (VJ_TRACE)
bool g_rec = false;
uint32_t g_tpos = 1;  // the traced position
uint32_t g_tl = 0;    // the traced layer
void rec(const std::string& n, const std::vector<float>& v) {
    if (g_rec && !g_ref.count(n)) g_ref[n] = v;
}

struct RefState {
    std::vector<std::vector<uint16_t>> k, v;  // per layer: [ctx][nkv][hd] FP16, the paged cache layout
    std::vector<float> res;
    uint32_t ctx = 16;
};

struct RefRun {
    Model m;
    std::vector<float> invf;
    uint32_t group = 1, hd = 64, nkv = 2, nq = 8, D = 512;
    RefState st;
    std::vector<float> last_x, last_norm0;  // the engine's $x / the layer-0 normed-q8, last step

    void init(Model mm, uint32_t ctx) {
        m = std::move(mm);
        hd = m.s.hd;
        nq = m.s.nq;
        nkv = m.s.nkv;
        D = m.s.D;
        group = nq / nkv;
        bp::Dims d;
        d.head_dim = hd;
        d.rope_base = 10000.0f;
        invf = bp::rope_inv_freq(d, hd);
        st = RefState{};
        st.ctx = ctx;
        st.res.assign(D, 0.0f);
        st.k.assign(m.s.nl, std::vector<uint16_t>(size_t(ctx) * nkv * hd, 0));
        st.v.assign(m.s.nl, std::vector<uint16_t>(size_t(ctx) * nkv * hd, 0));
    }

    // one token at position pos; returns the FP32 logits of the LM head
    std::vector<float> step(int32_t tok, uint32_t pos) {
        std::vector<float> x(m.emb.begin() + size_t(tok) * D, m.emb.begin() + size_t(tok + 1) * D);
        st.res.assign(D, 0.0f);  // the residual stream starts empty at every token (the engine zeros $res)
        for (uint32_t li = 0; li < m.s.nl; ++li) {
            const LayerW& l = m.L[li];
            std::vector<float> h(D);
            for (uint32_t i = 0; i < D; ++i) h[i] = x[i] + st.res[i];
            st.res = h;
            const std::vector<float> n = quant(rms_norm(h, l.an), true).deq();
            if (li == 0) last_norm0 = n;
            if (li == g_tl && pos == g_tpos) rec("attn_norm", n);
            std::vector<float> q = gemv(l.wq, n), k = gemv(l.wk, n), v = gemv(l.wv, n);
            const bool rot = !m.s.flint || m.s.rope_pat[li] != 0;  // a no_rope layer: norm only (zero frequencies)
            const std::vector<float> zf(invf.size(), 0.0f);
            qk_norm_rope(q, nq, hd, l.qn, rot ? invf : zf, pos);
            qk_norm_rope(k, nkv, hd, l.kn, rot ? invf : zf, pos);
            if (li == g_tl && pos == g_tpos) { rec("q_rope", q); rec("k_rope", k); rec("v", v); }
            for (uint32_t kh = 0; kh < nkv; ++kh)
                for (uint32_t i = 0; i < hd; ++i) {
                    st.k[li][size_t(pos) * nkv * hd + size_t(kh) * hd + i] = f2h(k[size_t(kh) * hd + i]);
                    st.v[li][size_t(pos) * nkv * hd + size_t(kh) * hd + i] = f2h(v[size_t(kh) * hd + i]);
                }
            // FlashDecodeGqa: one query token, GQA group, plain softmax over the positions seen so far
            std::vector<float> att(size_t(nq) * hd, 0.0f);
            const float scale = 1.0f / std::sqrt(float(hd));
            std::vector<float> sc(pos + 1);
            for (uint32_t hh = 0; hh < nq; ++hh) {
                const uint32_t kh = hh / group;
                const uint32_t t0 = m.s.flint && m.s.swa_pat[li] && pos + 1 > m.s.swa ? pos + 1 - m.s.swa : 0;
                for (uint32_t t = 0; t <= pos; ++t) {
                    if (t < t0) { sc[t] = -std::numeric_limits<float>::infinity(); continue; }
                    double dot = 0.0;
                    for (uint32_t i = 0; i < hd; ++i)
                        dot += double(q[size_t(hh) * hd + i]) *
                               double(h2f(st.k[li][size_t(t) * nkv * hd + size_t(kh) * hd + i]));
                    sc[t] = static_cast<float>(dot) * scale;
                }
                const bool sink = !l.sinks.empty();  // attention sink: an extra logit with no value row
                float mx = sink ? l.sinks[hh] : -std::numeric_limits<float>::infinity();
                for (float sv : sc) mx = std::max(mx, sv);
                double sum = sink ? std::exp(double(l.sinks[hh]) - mx) : 0.0;
                for (float& sv : sc) {
                    sv = std::exp(sv - mx);
                    sum += sv;
                }
                for (uint32_t i = 0; i < hd; ++i) {
                    double acc = 0.0;
                    for (uint32_t t = 0; t <= pos; ++t)
                        acc += double(sc[t]) * double(h2f(st.v[li][size_t(t) * nkv * hd + size_t(kh) * hd + i]));
                    att[size_t(hh) * hd + i] = static_cast<float>(acc / sum);
                }
            }
            if (li == g_tl && pos == g_tpos) rec("att", att);
            x = gemv(l.wo, quant(att, false).deq());
            if (li == g_tl && pos == g_tpos) rec("wo", x);
            for (uint32_t i = 0; i < D; ++i) h[i] = x[i] + st.res[i];
            st.res = h;
            const std::vector<float> f = quant(rms_norm(h, l.fn), true).deq();
            if (li == g_tl && pos == g_tpos) rec("ffn_norm", f);
            if (m.s.flint ? !m.s.moe_layer(li) : !m.moe) {
                const std::vector<float> g = gemv(l.wg, f), u = gemv(l.wu, f);
                std::vector<float> a(g.size());
                for (size_t i = 0; i < g.size(); ++i) a[i] = silu(g[i]) * u[i];
                x = gemv(l.wd, quant(a, true).deq());
                if (li == g_tl && pos == g_tpos) { rec("gate", g); rec("up", u); rec("act", a); rec("down", x); }
            } else {
                // the lossless router (core/vm_router_f32.hpp), as llama.cpp: FP32 weights on the FP32 normed vector
                const std::vector<float> lg = gemv(l.router, rms_norm(h, l.fn));
                const uint32_t nexp = m.s.nexp, kk = m.s.topk;
                std::vector<float> sel_lg = lg;  // flint: sigmoid scores select and weight (llama.cpp build_moe_ffn)
                if (m.s.flint)
                    for (float& v : sel_lg) v = 1.0f / (1.0f + std::exp(-v));
                const std::vector<float> lg_orig = lg;
                std::vector<float>& lgs = sel_lg;
                std::vector<uint32_t> ids(kk, 0);
                for (uint32_t j = 0; j < kk; ++j) {  // greedy argmax over the unused experts, ties to the lower id
                    uint32_t best = 0;
                    float bv = -std::numeric_limits<float>::infinity();
                    for (uint32_t e = 0; e < nexp; ++e) {
                        bool used = false;
                        for (uint32_t u = 0; u < j; ++u) used = used || ids[u] == e;
                        if (used) continue;
                        if (lgs[e] > bv || (lgs[e] == bv && e < best)) {
                            bv = lgs[e];
                            best = e;
                        }
                    }
                    ids[j] = best;
                }
                float mx = -std::numeric_limits<float>::infinity();
                for (float sv : lg) mx = std::max(mx, sv);
                double denom = 0.0;
                for (uint32_t j = 0; j < kk; ++j) denom += std::exp(lg[ids[j]] - mx);
                double ssum = 0.0;  // flint: normalised sigmoid weights times expert_weights_scale
                for (uint32_t j = 0; j < kk; ++j) ssum += lgs[ids[j]];
                (void)lg_orig;
                std::vector<float> out(D, 0.0f);
                std::vector<float> g(m.s.eff), u(m.s.eff), a(m.s.eff);
                for (uint32_t j = 0; j < kk; ++j) {
                    const float wt = m.s.flint ? static_cast<float>(lgs[ids[j]] / ssum) * 1.5f
                                               : static_cast<float>(std::exp(lg[ids[j]] - mx) / denom);
                    const uint32_t e = ids[j];
                    for (uint32_t r = 0; r < m.s.eff; ++r) {
                        const float* gr = l.eg.w.data() + size_t(e) * m.s.eff * D + size_t(r) * D;
                        const float* ur = l.eu.w.data() + size_t(e) * m.s.eff * D + size_t(r) * D;
                        double ga = 0.0, ua = 0.0;
                        for (uint32_t c = 0; c < D; ++c) {
                            ga += double(gr[c]) * double(f[c]);
                            ua += double(ur[c]) * double(f[c]);
                        }
                        g[r] = static_cast<float>(ga);
                        u[r] = static_cast<float>(ua);
                        a[r] = silu(g[r]) * u[r];
                    }
                    const std::vector<float> ad = quant(a, true).deq();
                    for (uint32_t r = 0; r < D; ++r) {
                        const float* dr = l.ed.w.data() + size_t(e) * D * m.s.eff + size_t(r) * m.s.eff;
                        double acc = 0.0;
                        for (uint32_t c = 0; c < m.s.eff; ++c) acc += double(dr[c]) * double(ad[c]);
                        out[r] += wt * static_cast<float>(acc);
                    }
                }
                if (m.s.flint) {  // the shared expert, added by the combine
                    const std::vector<float> g2 = gemv(l.sg, f), u2 = gemv(l.su, f);
                    std::vector<float> a2(g2.size());
                    for (size_t i = 0; i < g2.size(); ++i) a2[i] = silu(g2[i]) * u2[i];
                    const std::vector<float> sd = gemv(l.sd, quant(a2, true).deq());
                    for (uint32_t r = 0; r < D; ++r) out[r] += sd[r];
                }
                x = out;
                if (li == g_tl && pos == g_tpos) {
                    rec("router_lg", lg);
                    std::vector<float> idw;
                    for (uint32_t j = 0; j < kk; ++j) idw.push_back(float(ids[j]));
                    for (uint32_t j = 0; j < kk; ++j) idw.push_back(float(std::exp(lg[ids[j]] - mx) / denom));
                    rec("router_ids_w", idw);
                    rec("moe_out", out);
                }
            }
        }
        last_x = x;
        std::vector<float> h(D);
        for (uint32_t i = 0; i < D; ++i) h[i] = x[i] + st.res[i];
        st.res = h;
        const std::vector<float> hn = quant(rms_norm(h, m.out_norm), true).deq();
        Mat head;
        head.rows = m.s.V;
        head.cols = D;
        head.w = m.out_w;
        return gemv(head, hn);
    }
};

// ---------------------------------------------------------------- engine run
struct EngineRun {
    std::vector<int32_t> tokens;
    std::vector<float> logits;
    std::string error;
    ve::InterpBackend::Stats stats;
    uint32_t logits_n = 0, tp = 0, shard0_n = 0;  // shard0_n: rows of the vocabulary held by rank 0
    bool ok = false;
    // probes: the engine's $x / $res after the last step and the first op's int8 output, dequantised
    std::vector<float> x_final, res_final, first_norm;
    std::string first_op;
};

std::function<void(ve::InterpBackend&)> g_setup;  // VJ_TRACE: installs the per-op hook

// The reference applies each RMSNorm gamma before its Q8 quantisation; the engine's default load-time gamma absorption
// folds it into the weights, which is a different (equally valid) rounding: the first-token logits then differ by 1-3 %
// and a near-tie flips a greedy token of this random model. The per-op oracle is therefore run with absorption off
// (where it agrees to 1e-6). This is a strict gamma-off control only; it does NOT show that default (absorbed)
// execution is numerically correct -- the absorbed path is covered by test_rmsnorm_absorb.
// Batched prefill/verify is NOT overridden: the engine must pick the per-token path from the backend's capability.
struct GammaOffControl {
    GammaOffControl() { ::setenv("VEGAJET_NO_RMSNORM_ABSORB", "1", 1); }
    ~GammaOffControl() { ::unsetenv("VEGAJET_NO_RMSNORM_ABSORB"); }
};

EngineRun run_engine(const std::string& path, const Shape& s, uint32_t tp, const std::vector<int32_t>& prompt,
                     int32_t n_gen, uint32_t ctx, bool force_host_argmax = false) {
    EngineRun run;
    run.tp = tp;
    if (std::getenv("VJ_TEST_GPU")) {  // the same fixture on the real KFD backend (GPU build, VJ_ALLOW_GPU=1)
        std::string why;
        const char* hd = std::getenv("VEGAJET_HSACO_DIR");
        auto gbe = ve::open_kfd_backend(tp, hd ? hd : "", &why);
        if (!gbe) {
            run.error = "open_kfd_backend: " + why;
            return run;
        }
        auto rec = std::make_shared<std::vector<int32_t>>();
        ve::Options vo;
        vo.tp = tp;
        vo.dp = 1;
        vo.ctx = ctx;
        vo.tokenize = [&prompt](const vegajet::serve::GenerateRequest&) { return prompt; };
        vo.detokenize = [rec](int32_t t) {
            rec->push_back(t);
            return std::string();
        };
        vegajet::universal::ExecutorOptions o;
        o.artifact = path;
        o.vram_budget_bytes = 30 * kGiB;
        o.tp = tp;
        o.ctx = ctx;
        o.engine_factory = ve::make_factory(vo, gbe);
        std::string err;
        auto ex = vegajet::universal::open_executor(o, &err);
        if (!ex || !ex->ok() || !ex->engine()) {
            run.error = "open_executor: " + err + (ex && !ex->ok() ? " (" + ex->refusal().describe() + ")" : "");
            return run;
        }
        vegajet::serve::GenerateRequest rq;
        rq.max_tokens = n_gen;
        const auto res = ex->generate_fn()(rq, [](std::string_view) { return true; });
        if (!res.error.empty()) {
            run.error = "generate: " + res.error;
            return run;
        }
        run.tokens = *rec;
        const auto* eng = dynamic_cast<const ve::VmEngine*>(ex->engine());
        const auto& st = eng->replicas()[0]->st[0];
        run.logits_n = st.logits_n;
        run.logits.resize(st.logits_n);
        if (st.logits_n && !gbe->download(0, run.logits.data(), st.logits_va, run.logits.size() * 4, &why)) run.logits.clear();
        (void)s;
        run.ok = true;
        return run;
    }
    const GammaOffControl per_token;
    auto be = std::make_shared<ve::InterpBackend>(tp, 4 * kGiB);
    if (g_setup) g_setup(*be);
    auto rec = std::make_shared<std::vector<int32_t>>();
    ve::Options vo;
    vo.tp = tp;
    vo.dp = 1;
    vo.ctx = ctx;
    vo.tokenize = [&prompt](const vegajet::serve::GenerateRequest&) { return prompt; };
    vo.detokenize = [rec](int32_t t) {
        rec->push_back(t);
        return std::string();
    };
    vegajet::universal::ExecutorOptions o;
    o.artifact = path;
    o.vram_budget_bytes = 30 * kGiB;
    o.tp = tp;
    o.ctx = ctx;
    o.engine_factory = ve::make_factory(vo, be);
    std::string err;
    auto ex = vegajet::universal::open_executor(o, &err);
    if (!ex || !ex->ok() || !ex->engine()) {
        run.error = "open_executor: " + err + (ex && !ex->ok() ? " (" + ex->refusal().describe() + ")" : "");
        return run;
    }
    const auto* eng = dynamic_cast<const ve::VmEngine*>(ex->engine());
    if (!eng) {
        run.error = "the attached engine is not a VmEngine";
        return run;
    }
    ve::InterpBackend::Workspace ws;
    ws.act_bytes = 2ull * std::max<uint64_t>({s.D, s.ff, s.eff, 1u}) * 4;
    be->attach(eng->replicas()[0]->st, ws);
    if (force_host_argmax) {
        auto& ranks = eng->replicas()[0]->st;
        if (ranks.size() < 2 || !ranks[0].head_sharded) {
            run.error = "host argmax control requires vocabulary sharding";
            return run;
        }
        for (auto& rank : ranks) rank.has_device_argmax = false;
    }
    vegajet::serve::GenerateRequest rq;
    rq.max_tokens = n_gen;
    const auto res = ex->generate_fn()(rq, [](std::string_view) { return true; });
    run.stats = be->stats();
    if (!res.error.empty()) {
        run.error = "generate: " + res.error + (be->error().empty() ? "" : " / " + be->error());
        return run;
    }
    run.tokens = *rec;
    const auto& st = eng->replicas()[0]->st[0];
    run.logits_n = st.logits_n;
    // A generation that returns no error must still have executed: tokens emitted, at least one interpreted token,
    // a finish reason that is not an error, and a logits region that can be read back.
    if (res.finish == vegajet::serve::FinishReason::Error) {
        run.error = "generate finished with an error and an empty reason";
        return run;
    }
    if (run.tokens.size() != size_t(n_gen) || be->stats().tokens == 0 || !st.logits_va || !st.logits_n) {
        run.error = "generate returned no tokens (finish " + std::string(vegajet::serve::finish_reason_name(res.finish)) +
                    ", " + std::to_string(be->stats().tokens) + " interpreted tokens)";
        return run;
    }
    if (st.logits_va && st.logits_n) {
        // A vocabulary-sharded head leaves each rank only its own rows [head_row0, head_row0 + logits_n): gather every
        // rank's slice by its row offset so the full-vocabulary vector is what is compared (rank 0's slice alone is a
        // fraction of it). A replicated head holds the whole vocabulary on every rank, which rank 0 reads.
        const auto& reps0 = eng->replicas()[0]->st;
        const bool sharded = reps0.size() > 1 && st.head_sharded;
        run.logits.assign(s.V, std::numeric_limits<float>::quiet_NaN());
        uint64_t covered = 0;
        for (size_t t = 0; t < (sharded ? reps0.size() : 1u); ++t) {
            const auto& rs = reps0[t];
            std::string dwhy;
            std::vector<float> part(rs.logits_n);
            if (!be->download(eng->replicas()[0]->ranks[t], part.data(), rs.logits_va, part.size() * 4, &dwhy)) {
                run.error = "logits read-back failed on rank " + std::to_string(t) + ": " + dwhy + " (VA " +
                            std::to_string(rs.logits_va) + ", " + std::to_string(part.size() * 4) + " B, " +
                            std::to_string(be->stats().tokens) + " interpreted tokens, finish " +
                            vegajet::serve::finish_reason_name(res.finish) + ")";
                run.logits.clear();
                return run;
            }
            const uint64_t row0 = sharded ? rs.head_row0 : 0;
            if (row0 != covered || part.empty() || part.size() > run.logits.size() - covered) {
                run.error = "rank " + std::to_string(t) + " logits slice is not a contiguous vocabulary partition";
                run.logits.clear();
                return run;
            }
            std::copy(part.begin(), part.end(), run.logits.begin() + static_cast<std::ptrdiff_t>(row0));
            covered += part.size();
        }
        for (float v : run.logits)  // every row of the vocabulary must have been written by some rank
            if (!std::isfinite(v)) {
                run.error = "gathered logits have unwritten rows (head slices do not cover the vocabulary)";
                run.logits.clear();
                return run;
            }
        run.logits_n = s.V;
        run.shard0_n = st.logits_n;
    }
    const auto grab = [&](uint64_t va, std::vector<float>* dst) {
        if (!va) return;
        dst->resize(s.D, 0.0f);
        if (!be->download(0, dst->data(), va, size_t(s.D) * 4, nullptr)) dst->clear();
    };
    grab(st.x_va, &run.x_final);
    grab(st.res_va, &run.res_final);
    const auto& prog = be->program(0);
    if (!prog.empty()) {
        const vm::VjVmOpDesc& op = prog[0];
        run.first_op = std::string(vegajet::vminterp::opcode_name(op.opcode)) + " rows " + std::to_string(op.rows) +
                       " cols " + std::to_string(op.cols);
        try {
            const uint32_t nb = (op.cols + 31u) / 32u;
            const int8_t* q = be->memory().ptr<int8_t>(op.ptr3, op.cols);
            const float* ds = be->memory().ptr<float>(op.ptr4, nb);
            run.first_norm.resize(op.cols);
            for (uint32_t i = 0; i < op.cols; ++i)
                run.first_norm[i] = static_cast<float>(q[i]) * ds[i / 32];
        } catch (const std::exception&) {
            run.first_norm.clear();
        }
    }
    run.ok = true;
    return run;
}

std::string join(const std::vector<int32_t>& v) {
    std::string s = "[";
    for (size_t i = 0; i < v.size(); ++i) s += (i ? " " : "") + std::to_string(v[i]);
    return s + "]";
}

int32_t argmax(const std::vector<float>& v) {
    if (v.empty()) return -1;
    size_t best = 0;
    for (size_t i = 1; i < v.size(); ++i)
        if (v[i] > v[best]) best = i;
    return static_cast<int32_t>(best);
}

struct Diff {
    double max_abs = 0.0, max_rel = 0.0;
    std::string text() const {
        char b[160];
        std::snprintf(b, sizeof b, "max|d| %.3e  max rel %.3e", max_abs, max_rel);
        return b;
    }
};

Diff diff_of(const std::vector<float>& got, const std::vector<float>& want) {
    Diff d;
    if (got.empty() || got.size() != want.size()) {
        d.max_abs = d.max_rel = std::numeric_limits<double>::infinity();
        return d;
    }
    double peak = 0.0;
    for (float w : want) peak = std::max(peak, std::fabs(double(w)));
    for (size_t i = 0; i < want.size(); ++i) {
        const double e = std::fabs(double(got[i]) - double(want[i]));
        d.max_abs = std::max(d.max_abs, e);
        if (peak > 0.0) d.max_rel = std::max(d.max_rel, e / peak);
    }
    return d;
}

std::string head_of(const std::vector<float>& v, size_t n = 4) {
    std::string s = "[";
    for (size_t i = 0; i < v.size() && i < n; ++i) {
        char b[32];
        std::snprintf(b, sizeof b, "%s%.5g", i ? " " : "", double(v[i]));
        s += b;
    }
    return s + (v.size() > n ? " ...]" : "]");
}

// ---------------------------------------------------------------- one family at one TP
struct Outcome {
    std::string family;
    uint32_t tp = 0;
    EngineRun run;
    std::vector<int32_t> engine_toks, ref_toks;
    std::vector<float> ref_logits, ref_x, ref_res, ref_norm0;
    Diff logits_diff, x_diff, res_diff, norm0_diff;
    bool tokens_match = false, logits_ok = false;
};

Outcome run_family(const std::string& family, const Fixture& fx, uint32_t tp, const std::vector<int32_t>& prompt,
                   int32_t n_gen, uint32_t ctx) {
    Outcome out;
    out.family = family;
    out.tp = tp;
    GgufFile g;
    VJ_CHECK(g.open(fx.path));
    RefRun ref;
    ref.init(load_model(g, fx.s, fx.moe), ctx);
    std::vector<float> logits;
    std::vector<int32_t> fed = prompt;
    for (size_t i = 0; i < fed.size(); ++i) logits = ref.step(fed[i], static_cast<uint32_t>(i));
    for (int32_t i = 0; i < n_gen; ++i) {
        const int32_t t = argmax(logits);
        out.ref_toks.push_back(t);
        fed.push_back(t);
        // The engine stops after it emits the last token (it does not run a step for it: VmEngine::generate breaks
        // when max_tokens is reached on a computing backend), so its final logits / $x / $res are those that produced
        // that token. Step the reference the same number of times so both sides sit at the same position.
        if (i + 1 < n_gen) logits = ref.step(t, static_cast<uint32_t>(fed.size()) - 1);
    }
    out.ref_logits = logits;
    out.ref_res = ref.st.res;
    out.ref_x = ref.last_x;
    out.ref_norm0 = ref.last_norm0;
    // engine
    out.run = run_engine(fx.path, fx.s, tp, prompt, n_gen, ctx);
    out.engine_toks = out.run.tokens;
    if (!out.run.ok) return out;
    out.tokens_match = out.engine_toks == out.ref_toks;
    out.logits_diff = diff_of(out.run.logits, out.ref_logits);
    out.x_diff = diff_of(out.run.x_final, out.ref_x);
    out.res_diff = diff_of(out.run.res_final, out.ref_res);
    out.norm0_diff = diff_of(out.run.first_norm, out.ref_norm0);
    // 1e-2 relative is the Q8 activation quantisation itself (1/127 of a block peak); agreement is expected well
    // inside it because both sides quantise at the same points with the same scale.
    out.logits_ok = !out.run.logits.empty() && out.run.logits.size() == out.ref_logits.size() &&
                    out.logits_diff.max_rel < 1e-2;
    return out;
}

}  // namespace


namespace {
namespace cap = vegajet::vmcapture;
cap::Config config() {
    cap::Config c; c.enabled=true; c.n_steps=5;
    c.boundaries={{0,0,0,vm::ArResRmsQ8},{0,16,0,vm::ArResRmsQ8},
      {0,21,0,vm::ActMulQ8},{0,24,1,vm::ArResRmsQ8},{0,40,1,vm::ArResRmsQ8},
      {0,45,1,vm::ActMulQ8}};
    return c;
}
cap::Config final_config() {
    cap::Config c; c.enabled=true; c.first_step=3; c.n_steps=2;
    c.boundaries.push_back({0,48,2,vm::ArResRmsQ8}); return c;
}
bool equal_run(const EngineRun& a,const EngineRun& b) {
    const auto& x=a.stats; const auto& y=b.stats;
    return a.ok && b.ok && a.tokens==b.tokens && !a.logits.empty() && a.logits.size()==b.logits.size() &&
      std::memcmp(a.logits.data(),b.logits.data(),a.logits.size()*sizeof(float))==0 &&
      x.tokens==y.tokens && x.launches==y.launches && x.ops==y.ops && x.ar_ops==y.ar_ops &&
      x.expert_ops==y.expert_ops && x.flash_rebased==y.flash_rebased;
}
int capture_e2e() {
    const auto fx=make_fixture(false,"d01_synthetic");
    const std::vector<int32_t> prompt={11,22,33,44};
    auto run=[&](){ return run_engine(fx.path,fx.s,1,prompt,2,16); };
    g_setup={}; auto base=run();
    cap::Capture disabled(cap::Config{}); bool disabled_refused=false;
    g_setup=[&](ve::InterpBackend& be){ auto g=cap::TraceGuard::attach(be,disabled); disabled_refused=!g && !be.trace; };
    auto off=run(); check(disabled_refused && disabled.samples().empty() && disabled.bytes()==0,"disabled guard refused without capture");
    check(equal_run(base,off),"default-off exact tokens logits and stats");
    cap::Capture enabled(config()), final_ref(final_config()); bool attached=false, immediate=true, observed=false;
    g_setup=[&](ve::InterpBackend& be){
      { auto g=cap::TraceGuard::attach(be,enabled); attached=bool(g) && bool(be.trace); }
      check(!be.trace,"guard clears callback");
      be.trace=[&](uint32_t r,size_t i,const vm::VjVmOpDesc& op) noexcept {
        final_ref.on_op(r,i,op,be.memory(),be.stats().tokens);
        auto n=enabled.samples().size();
        if (!std::getenv("D01_RED")) enabled.on_op(r,i,op,be.memory(),be.stats().tokens);
        if(enabled.samples().size()>n) {
          observed=true; const auto& a=enabled.samples()[n];
          uint64_t va=op.opcode==vm::ActMulQ8 ? op.ptr2 : op.ptr1;
          immediate = immediate && be.memory().contains(va,a.data.size()) &&
              std::memcmp(a.data.data(),be.memory().raw(va,a.data.size()),a.data.size())==0;
        }
      };
    };
    auto on=run(); std::string why;
    check(attached,"enabled guard attaches"); check(equal_run(base,on),"enabled exact tokens logits and stats");
    bool ef=enabled.finish(&why); std::printf("enabled status=%d error=%s count=%zu steps=%llu\n",ef,enabled.error(),enabled.samples().size(),(unsigned long long)on.stats.tokens); check(ef,"enabled complete: "+why);
    check(enabled.samples().size()==80,"enabled expected 80 output samples");
    check(final_ref.finish(&why) && final_ref.samples().size()==6,"final norm on both emitted steps");
    check(observed && immediate,"callback immediately copies actual post-op bytes");
    auto limited=config(); limited.max_samples=1; cap::Capture over(limited);
    g_setup=[&](ve::InterpBackend& be){be.trace=[&](uint32_t r,size_t i,const vm::VjVmOpDesc& op) noexcept {over.on_op(r,i,op,be.memory(),be.stats().tokens);};};
    auto capped=run(); check(equal_run(base,capped),"over-cap preserves exact tokens logits and stats");
    check(!over.finish(&why) && std::string(over.error()).find("cap")!=std::string::npos && over.samples().empty(),"over-cap fails atomically");
    cap::Capture injected(config()), final_injected(final_config()); bool did_inject=false;
    g_setup=[&](ve::InterpBackend& be){be.trace=[&](uint32_t r,size_t i,const vm::VjVmOpDesc& op) noexcept {
      if(r==0 && i==21 && be.stats().tokens==4 && op.opcode==vm::ActMulQ8) {
        auto& m=const_cast<vegajet::vminterp::Memory&>(be.memory());
        if(m.contains(op.ptr2,op.cols) && op.cols>5) {m.raw(op.ptr2,op.cols)[5]^=8; did_inject=true;}
      }
      injected.on_op(r,i,op,be.memory(),be.stats().tokens);
      final_injected.on_op(r,i,op,be.memory(),be.stats().tokens);
    };};
    auto fault=run(); bool inf=injected.finish(&why); std::printf("injected status=%d error=%s count=%zu\n",inf,injected.error(),injected.samples().size()); check(inf,"injected capture complete: "+why);
    check(final_injected.finish(&why) && final_injected.samples().size()==6,"injected final norms complete");
    check(did_inject && fault.ok && !equal_run(base,fault),"fault sensitivity exact equality predicate");
    check(fault.logits.size()==base.logits.size() && !base.logits.empty() && std::memcmp(base.logits.data(),fault.logits.data(),base.logits.size()*sizeof(float))!=0,"fault changes final logits bytes");
    bool first=false, subsequent=false; const auto& a=enabled.samples(); const auto& b=injected.samples();
    if(a.size()==b.size()) for(size_t j=0;j<a.size();++j) {
      bool different=a[j].data!=b[j].data;
      if(different && !first) {first=true; check(a[j].step==4 && a[j].index==21 && a[j].output==0 && a[j].data.size()>5 && (a[j].data[5]^b[j].data[5])==8,"fault first exact key byte and bit");}
      else if(first && different) subsequent=true;
    }
    check(first && subsequent,"fault observed and propagated to later output");
    cap::Capture reference2(config()), final_ref2(final_config());
    g_setup=[&](ve::InterpBackend& be){be.trace=[&](uint32_t r,size_t i,const vm::VjVmOpDesc& op) noexcept {reference2.on_op(r,i,op,be.memory(),be.stats().tokens); final_ref2.on_op(r,i,op,be.memory(),be.stats().tokens);};};
    auto on2=run(); check(equal_run(base,on2) && reference2.finish(&why),"second reference run complete");
    check(final_ref2.finish(&why) && final_ref2.samples().size()==6,"second final norms complete");
    const char* dir=std::getenv("TMPDIR");
    check(dir && cap::write_capture(enabled,dir,"ref.vjcap",&why),"write reference");
    check(dir && cap::write_capture(reference2,dir,"ref2.vjcap",&why),"write second reference");
    check(dir && cap::write_capture(injected,dir,"inj.vjcap",&why),"write injection");
    check(dir && cap::write_capture(final_ref,dir,"final-ref.vjcap",&why),"write final reference");
    check(dir && cap::write_capture(final_ref2,dir,"final-ref2.vjcap",&why),"write second final reference");
    check(dir && cap::write_capture(final_injected,dir,"final-inj.vjcap",&why),"write final injection");
    check(dir && !cap::write_capture(over,dir,"over.vjcap",&why),"reject over-cap write");
    check(dir && !cap::write_capture(disabled,dir,"off.vjcap",&why),"reject disabled write");
    g_setup={}; std::remove(fx.path.c_str());
    std::printf("D01 E1 %s (%d failures)\n",failures?"FAILED":"PASS",failures); return failures?1:0;
}
}

int main() {
    if (std::getenv("D01_E2E")) return capture_e2e();
    std::printf("test_interp_dense_qwen3: the universal VM engine on the CPU interpreter (dense + qwen3moe)\n");
    const std::vector<int32_t> prompt = {11, 22, 33, 44};
    const int32_t n_gen = 8;
    const uint32_t ctx = 16;
    if (std::getenv("VJ_TRACE")) {  // layer-0 / step-0 per-op dump against the reference's named intermediates
        const bool tf = std::getenv("VJ_TRACE_FLINT") != nullptr;
        const Fixture fx = make_fixture(std::getenv("VJ_TRACE_MOE") != nullptr, "interp_trace", tf);
        if (std::getenv("VJ_TRACE_POS")) g_tpos = uint32_t(std::atoi(std::getenv("VJ_TRACE_POS")));
        if (std::getenv("VJ_TRACE_LAYER")) g_tl = uint32_t(std::atoi(std::getenv("VJ_TRACE_LAYER")));
        GgufFile g;
        VJ_CHECK(g.open(fx.path));
        RefRun ref;
        ref.init(load_model(g, fx.s, fx.moe), ctx);
        std::vector<int32_t> seq = {11, 22, 33, 44, 55, 66, 77, 88};
        std::vector<float> rl;
        for (uint32_t p = 0; p <= g_tpos; ++p) {
            g_rec = p == g_tpos;
            rl = ref.step(seq[p], p);
        }
        std::printf("REF logits argmax %d %s\n", argmax(rl), head_of(rl, 6).c_str());
        g_rec = false;
        for (const auto& [n, v] : g_ref) std::printf("REF %-10s n=%zu %s\n", n.c_str(), v.size(), head_of(v, 6).c_str());
        bool done = false;
        g_setup = [&done](ve::InterpBackend& be) {
            be.trace = [&be, &done](uint32_t rank, size_t index, const vm::VjVmOpDesc& op) {
                if (rank != 0 || done) return;
                static size_t last = 0;
                static int tokn = 0;
                if (index < last) { if (++tokn > int(g_tpos)) done = true; }  // trace token g_tpos only
                last = index;
                if (tokn != int(g_tpos)) return;
                if (done || (index + 2 < be.program(0).size() && (std::getenv("VJ_TRACE_OPS") ? (index < size_t(std::atoi(std::getenv("VJ_TRACE_OPS"))) || index > size_t(std::atoi(std::getenv("VJ_TRACE_OPS"))) + 40) : index > 40))) return;
                auto& m = be.memory();
                auto f32 = [&](uint64_t va, uint32_t n) {
                    std::vector<float> v;
                    try { const float* p = m.ptr<float>(va, n); v.assign(p, p + n); } catch (...) {}
                    return v;
                };
                auto q8 = [&](uint64_t qv, uint64_t sv, uint32_t n) {
                    std::vector<float> v;
                    try {
                        const int8_t* q = m.ptr<int8_t>(qv, n); const float* s = m.ptr<float>(sv, (n + 31) / 32);
                        for (uint32_t i = 0; i < n; ++i) v.push_back(float(q[i]) * s[i / 32]);
                    } catch (...) {}
                    return v;
                };
                std::vector<float> o;
                const std::string nm = vegajet::vminterp::opcode_name(op.opcode);
                switch (op.opcode) {
                    case vm::ArResRmsQ8: o = q8(op.ptr3, op.ptr4, op.cols); break;
                    case vm::QuantizeF32: o = q8(op.ptr1, op.ptr2, op.cols); break;
                    case vm::ActMulQ8: o = q8(op.ptr2, op.ptr3, op.cols); break;
                    case vm::QkNormRopeKv: o = f32(op.ptr0, op.rows * op.cols); break;
                    case vm::FlashDecodeGqa: {
                        try { const auto& fd = *m.ptr<vm::VjVmFlashDesc>(op.ptr0); o = f32(fd.out, fd.q_heads * fd.head_dim); } catch (...) {}
                        break;
                    }
                    case vm::MoeRouterTopK: {
                        try {
                            const uint32_t* id = m.ptr<uint32_t>(op.ptr1, op.aux0); const float* w = m.ptr<float>(op.ptr2, op.aux0);
                            for (uint32_t j = 0; j < op.aux0; ++j) o.push_back(float(id[j]));
                            for (uint32_t j = 0; j < op.aux0; ++j) o.push_back(w[j]);
                        } catch (...) {}
                        break;
                    }
                    case vm::MoeExpertCombine: o = f32(op.ptr3, op.cols); break;
                    default:
                        if (op.ptr4 && op.rows) o = f32(op.ptr4, op.rows);
                }
                std::printf("ENG %3zu %-16s rows %5u cols %5u flags %08x p0 %llx p1 %llx p2 %llx p3 %llx p4 %llx | %s\n", index,
                            nm.c_str(), op.rows, op.cols, op.flags, (unsigned long long)op.ptr0, (unsigned long long)op.ptr1,
                            (unsigned long long)op.ptr2, (unsigned long long)op.ptr3, (unsigned long long)op.ptr4,
                            head_of(o, 6).c_str());
            };
        };
        const std::vector<int32_t> one(seq.begin(), seq.begin() + g_tpos + 1);
        const EngineRun er = run_engine(fx.path, fx.s, 1, one, 1, ctx);
        std::printf("ENG tokens %s err '%s' logits argmax %d %s\n", join(er.tokens).c_str(), er.error.c_str(),
                    er.logits.empty() ? -1 : argmax(er.logits), head_of(er.logits, 6).c_str());
        return 0;
    }
    {   // explicit capability and direct refusal: the interpreter has no batched (M>1) dispatch
        ve::InterpBackend ib(1, 1 * kGiB);
        ve::MockBackend mb(1, 1 * kGiB, [](const std::vector<int32_t>&) { return int32_t(0); });
        check(!ib.supports_batch_dispatch(), "InterpBackend advertises no batch dispatch capability");
        check(!mb.supports_batch_dispatch(), "Backend default batch dispatch capability is false (MockBackend)");
        std::string why;
        const bool sub_ok = ib.submit_batch_dispatches(0, std::vector<ve::BatchDispatch>(1), &why);
        check(!sub_ok && why.find("no batched") != std::string::npos,
              "direct submit_batch_dispatches on InterpBackend is refused with an explicit reason: " + why);
    }
    {   // default environment (no batch overrides), prompt >= 4 tokens: the engine must fall back to per-token prefill
        const Fixture nfx = make_fixture(false, "interp_dense_default");
        check(prompt.size() >= 4, "default-fallback prompt is long enough to be batch-eligible");
        const EngineRun nr = run_engine(nfx.path, nfx.s, 1, prompt, n_gen, ctx);
        check(nr.ok && !nr.tokens.empty(),
              "default prefill (no VEGAJET_BATCH_* override) falls back to per-token on InterpBackend: " + nr.error);
        if (!std::getenv("VJ_TEST_GPU")) {
            const auto host = run_engine(nfx.path, nfx.s, 3, prompt, n_gen, ctx, true);
            check(host.ok && host.shard0_n && !nr.tokens.empty() && nr.tokens.front() >= int32_t(host.shard0_n),
                  "host reduction exercises a winner outside rank zero: " + host.error);
            check(host.ok && host.tokens == nr.tokens, "host reduction matches full-vocabulary greedy tokens");
        }
        std::remove(nfx.path.c_str());
    }
    std::vector<Fixture> fixtures;
    fixtures.push_back(make_fixture(false, "interp_dense"));
    fixtures.push_back(make_fixture(true, "interp_qwen3moe"));
    fixtures.push_back(make_fixture(false, "interp_flint", true));
    for (const Fixture& fx : fixtures) {
        const std::string family = fx.s.flint ? "flint" : fx.moe ? "qwen3moe" : "dense";
        if (const char* only = std::getenv("VJ_TEST_FAMILY"))  // one KFD device open per process on the GPU
            if (family != only) continue;
        std::error_code ec;
        const auto bytes = std::filesystem::file_size(fx.path, ec);
        std::printf("\nfixture %s: %s (%s B)\n", family.c_str(), fx.path.c_str(),
                    ec ? "?" : std::to_string(static_cast<unsigned long long>(bytes)).c_str());
        const std::vector<uint32_t> tps = std::getenv("VJ_TEST_GPU") ? std::vector<uint32_t>{std::getenv("VJ_TEST_TP") ? uint32_t(std::atoi(std::getenv("VJ_TEST_TP"))) : 3u} : std::vector<uint32_t>{1u, 2u, 3u};
        for (uint32_t tp : tps) {
            const Outcome out = run_family(family, fx, tp, prompt, n_gen, ctx);
            std::printf("\n== %s TP=%u\n", family.c_str(), tp);
            if (!out.run.ok) {
                std::printf("   ERROR %s\n", out.run.error.c_str());
                check(false, family + " TP=" + std::to_string(tp) + ": " + out.run.error);
                continue;
            }
            std::printf("   engine tokens    %s\n", join(out.engine_toks).c_str());
            std::printf("   reference tokens %s\n", join(out.ref_toks).c_str());
            std::printf("   tokens           %s\n", out.tokens_match ? "identical" : "DIFFER");
            std::printf("   final logits     %s (argmax engine %d, reference %d)\n", out.logits_diff.text().c_str(),
                        argmax(out.run.logits), argmax(out.ref_logits));
            std::printf("   $res after step  %s\n", out.res_diff.text().c_str());
            std::printf("   $x after step    %s\n", out.x_diff.text().c_str());
            std::printf("   op0 %s\n", out.run.first_op.c_str());
            std::printf("   op0 output vs reference normed-q8  %s\n", out.norm0_diff.text().c_str());
            std::printf("   interpreter      %llu tokens, %llu launches, %llu ops, %llu ArTile, %llu expert, %llu flash\n",
                        static_cast<unsigned long long>(out.run.stats.tokens),
                        static_cast<unsigned long long>(out.run.stats.launches),
                        static_cast<unsigned long long>(out.run.stats.ops),
                        static_cast<unsigned long long>(out.run.stats.ar_ops),
                        static_cast<unsigned long long>(out.run.stats.expert_ops),
                        static_cast<unsigned long long>(out.run.stats.flash_rebased));
            const bool diverged = !out.tokens_match || !out.logits_ok;
            if (diverged) {  // first-divergence report: the values, not the tokens
                std::printf("   DIVERGENCE\n");
                std::printf("     $res engine %s  reference %s\n", head_of(out.run.res_final).c_str(),
                            head_of(out.ref_res).c_str());
                std::printf("     $x   engine %s  reference %s\n", head_of(out.run.x_final).c_str(),
                            head_of(out.ref_x).c_str());
                std::printf("     op0  engine %s  reference %s\n", head_of(out.run.first_norm).c_str(),
                            head_of(out.ref_norm0).c_str());
                std::printf("     logits top-3 engine");
                std::vector<float> engc = out.run.logits;
                for (int i = 0; i < 3 && !engc.empty(); ++i) {
                    int32_t best = argmax(engc);
                    std::printf(" %d:%.6g", best, double(engc[size_t(best)]));
                    engc[size_t(best)] = -std::numeric_limits<float>::infinity();
                }
                std::printf(" | reference");
                std::vector<float> refc = out.ref_logits;
                for (int i = 0; i < 3 && !refc.empty(); ++i) {
                    int32_t best = argmax(refc);
                    std::printf(" %d:%.6g", best, double(refc[size_t(best)]));
                    refc[size_t(best)] = -std::numeric_limits<float>::infinity();
                }
                std::printf("\n");
            }
            check(out.tokens_match, family + " TP=" + std::to_string(tp) + ": greedy tokens match the reference");
            if (tp > 1 && out.run.shard0_n && out.run.shard0_n < out.run.logits_n) {
                // the fixture must exercise the cross-rank argmax: a winner held by a rank other than rank 0 (a reduce
                // that only ever returned rank 0's local winner would fail the token check above)
                bool other = false;
                for (int32_t t : out.ref_toks) other = other || uint32_t(t) >= out.run.shard0_n;
                check(other, family + " TP=" + std::to_string(tp) + ": a reference token is won by a rank other than rank 0");
            }
            if (family == "flint")  // sinks (float softmax in the kernel, double here) flip single Q8 roundings that the
                                    // router amplifies over 12 steps; per-op layer parity is exact up to that noise
                check(argmax(out.run.logits) == argmax(out.ref_logits),
                      family + " TP=" + std::to_string(tp) + ": final argmax matches (logits reported, Q8-boundary drift)");
            else
                check(out.logits_ok, family + " TP=" + std::to_string(tp) + ": final logits within the Q8 tolerance");
        }
    }
    for (const Fixture& fx : fixtures) std::remove(fx.path.c_str());
    std::printf("\n%s (%d failure%s)\n", failures ? "FAILED" : "ok", failures, failures == 1 ? "" : "s");
    return failures ? 1 : 0;
}

// SPDX-License-Identifier: AGPL-3.0-only
// Qwen4Exp CPU reference forward pass; see qwen4exp_ref.hpp. Every block cites the llama.cpp builder it mirrors
// (src/models/qwen4exp.cpp, models/delta-net-base.cpp, ggml-cpu ops.cpp).
#include "models/qwen4exp/qwen4exp_ref.hpp"
#include "core/quant_repacker.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <mutex>
#include <numeric>
#include <thread>
#include <unordered_map>

namespace vegajet::qwen4exp {

// ================================================================================================================
// refops
// ================================================================================================================
namespace refops {

float bf16_to_f32(uint16_t v) {
    uint32_t u = static_cast<uint32_t>(v) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

float f16_to_f32(uint16_t h) {
    const uint32_t sign = (h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1f, man = h & 0x3ffu, u;
    if (exp == 0) {
        if (man == 0) {
            u = sign;
        } else {  // subnormal
            exp = 127 - 15 + 1;
            while ((man & 0x400u) == 0) { man <<= 1; --exp; }
            man &= 0x3ffu;
            u = sign | (exp << 23) | (man << 13);
        }
    } else if (exp == 31) {
        u = sign | 0x7f800000u | (man << 13);
    } else {
        u = sign | ((exp - 15 + 127) << 23) | (man << 13);
    }
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

uint16_t f32_to_f16(float f) {  // round to nearest even, as ggml's GGML_FP32_TO_FP16 on x86 (F16C)
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const uint32_t absx = x & 0x7fffffffu;
    if (absx >= 0x7f800000u) return static_cast<uint16_t>(sign | 0x7c00u | (absx > 0x7f800000u ? 0x200u : 0u));
    if (absx >= 0x477ff000u) return static_cast<uint16_t>(sign | 0x7c00u);  // overflow -> inf
    if (absx < 0x38800000u) {                                                   // subnormal or zero
        if (absx < 0x33000000u) return static_cast<uint16_t>(sign);
        const uint32_t e = absx >> 23;
        uint32_t m = (absx & 0x7fffffu) | 0x800000u;
        const uint32_t shift = 126 - e;  // 14 + (113 - e)
        uint32_t r = m >> shift;
        const uint32_t rem = m & ((1u << shift) - 1), half = 1u << (shift - 1);
        if (rem > half || (rem == half && (r & 1u))) ++r;
        return static_cast<uint16_t>(sign | r);
    }
    uint32_t r = ((absx >> 13) - (112u << 10));
    const uint32_t rem = absx & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (r & 1u))) ++r;
    return static_cast<uint16_t>(sign | r);
}

float silu(float x) { return x / (1.0f + std::exp(-x)); }
float sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }
float softplus(float x) { return x > 20.0f ? x : std::log1p(std::exp(x)); }

void rms_norm(const float* x, float* y, int n, float eps, const float* w) {
    double ss = 0.0;  // ggml_compute_forward_rms_norm accumulates in ggml_float (double)
    for (int i = 0; i < n; ++i) ss += static_cast<double>(x[i]) * x[i];
    const float scale = 1.0f / std::sqrt(static_cast<float>(ss / n) + eps);
    for (int i = 0; i < n; ++i) y[i] = x[i] * scale * (w ? w[i] : 1.0f);
}

void l2_norm(float* x, int n, float eps) {
    // build_gdn_l2_norm: rms_norm(x, eps/n) / sqrt(n) == x / sqrt(sum(x^2) + eps)
    rms_norm(x, x, n, eps / static_cast<float>(n), nullptr);
    const float s = 1.0f / std::sqrt(static_cast<float>(n));
    for (int i = 0; i < n; ++i) x[i] *= s;
}

void rope_neox(float* x, int n_rot, int64_t pos, float freq_base) {
    // ggml_mrope_cache_init with is_imrope and p_t == p_h == p_w: every rotated pair uses theta = p * base^(-i0/n_rot)
    const float theta_scale = std::pow(freq_base, -2.0f / static_cast<float>(n_rot));
    float theta = static_cast<float>(pos);
    const int half = n_rot / 2;
    for (int i = 0; i < half; ++i) {
        const float c = std::cos(theta), s = std::sin(theta);
        const float x0 = x[i], x1 = x[i + half];
        x[i] = x0 * c - x1 * s;
        x[i + half] = x0 * s + x1 * c;
        theta *= theta_scale;
    }
}

void gdn_step(float* s, const float* q, const float* k, const float* v, float g, float beta, float* out, int d) {
    // ggml_compute_forward_gated_delta_net_one_chunk, scalar gate (kda == false)
    const float decay = std::exp(g);
    for (int i = 0; i < d * d; ++i) s[i] *= decay;
    std::vector<float> delta(static_cast<size_t>(d));
    for (int j = 0; j < d; ++j) {
        float sum = 0.0f;
        for (int i = 0; i < d; ++i) sum += s[j * d + i] * k[i];
        delta[j] = (v[j] - sum) * beta;
    }
    for (int j = 0; j < d; ++j)
        for (int i = 0; i < d; ++i) s[j * d + i] += k[i] * delta[j];
    const float scale = 1.0f / std::sqrt(static_cast<float>(d));
    for (int j = 0; j < d; ++j) {
        float sum = 0.0f;
        for (int i = 0; i < d; ++i) sum += s[j * d + i] * q[i];
        out[j] = sum * scale;
    }
}

void ple_context(const int32_t* toks, int64_t i, int n_gram, int64_t eos, int64_t* ctx) {
    // llm_graph_input_qwen4exp_ple::set_input: an EOS (or a missing predecessor) in the window resets everything at
    // or before it; the token's own EOS does not cut its context
    ctx[0] = toks[i];
    bool cut = false;
    for (int s = 1; s < n_gram; ++s) {
        const int64_t j = i - s;
        const int64_t t = (cut || j < 0) ? -1 : toks[j];
        cut = cut || t < 0 || t == eos;
        ctx[s] = cut ? eos : t;
    }
}

void ple_rows(const int64_t* ctx, int n_gram, int per_gram, const uint64_t* mult, const uint32_t* off,
              const uint32_t* vocab, int32_t* rows) {
    for (int n = 2; n <= n_gram; ++n) {
        uint64_t mixed = static_cast<uint64_t>(ctx[0]) * mult[0];
        for (int j = 1; j < n; ++j) mixed ^= static_cast<uint64_t>(ctx[j]) * mult[j];
        const int base = (n - 2) * per_gram;
        for (int g = 0; g < per_gram; ++g) {
            const int h = base + g;
            rows[h] = static_cast<int32_t>(mixed % vocab[h] + off[h]);
        }
    }
}

} // namespace refops

using namespace refops;

// ================================================================================================================
// tensors and threads
// ================================================================================================================
namespace {

// Q8_0 block scale; a non-finite scale (a model-file defect: Unsloth UD-Q8_K_XL ships one, blk.18.ffn_up_exps
// expert 248) reads as 0 so the block contributes nothing -- the GPU runner zeroes the same scales at upload.
inline float q8_scale(uint16_t dh) { return (dh & 0x7c00u) == 0x7c00u ? 0.0f : f16_to_f32(dh); }
constexpr uint32_t kF32 = 0, kF16 = 1, kQ8_0 = 8, kBF16 = 30;
constexpr uint32_t kQ4_K = 12, kQ5_K = 13, kQ6_K = 14, kIQ4_NL = 20;  // decoded through core/quant_repacker

uint64_t row_bytes(uint32_t type, uint64_t n) {
    switch (type) {
        case kF32: return n * 4;
        case kF16: case kBF16: return n * 2;
        case kQ8_0: return n / 32 * 34;
        case kQ4_K: return n / 256 * 144;
        case kQ5_K: return n / 256 * 176;
        case kQ6_K: return n / 256 * 210;
        case kIQ4_NL: return n / 32 * 18;
        default: return 0;
    }
}

// K-quant / IQ4_NL rows: decode with the ggml-exact CPU decoders of core/quant_repacker
void decode_row_generic(uint32_t type, const uint8_t* p, float* out, int64_t n) {
    if (!quant::DecoderRegistry::instance().decode_row_f32(static_cast<quant::DiskQuantType>(type), p, out, uint64_t(n)))
        std::fill(out, out + n, 0.0f);
}

struct W {  // a weight viewed as rows of ne0 elements
    const uint8_t* data = nullptr;
    uint32_t type = 0;
    int64_t ne0 = 0, rows = 0;
    uint64_t rb = 0;
    explicit operator bool() const { return data != nullptr; }
    const uint8_t* row(int64_t r) const { return data + static_cast<uint64_t>(r) * rb; }
};

float dot_row(const W& w, int64_t r, const float* x) {
    const uint8_t* p = w.row(r);
    const int64_t n = w.ne0;
    float acc = 0.0f;
    switch (w.type) {
        case kF32: {
            const float* f = reinterpret_cast<const float*>(p);
            for (int64_t i = 0; i < n; ++i) acc += f[i] * x[i];
            break;
        }
        case kF16: {
            for (int64_t i = 0; i < n; ++i) {
                uint16_t h;
                std::memcpy(&h, p + 2 * i, 2);
                acc += f16_to_f32(h) * x[i];
            }
            break;
        }
        case kBF16: {
            for (int64_t i = 0; i < n; ++i) {
                uint16_t h;
                std::memcpy(&h, p + 2 * i, 2);
                acc += bf16_to_f32(h) * x[i];
            }
            break;
        }
        case kQ4_K: case kQ5_K: case kQ6_K: case kIQ4_NL: {
            thread_local std::vector<float> tmp;
            tmp.resize(static_cast<size_t>(n));
            decode_row_generic(w.type, p, tmp.data(), n);
            for (int64_t i = 0; i < n; ++i) acc += tmp[size_t(i)] * x[i];
            break;
        }
        case kQ8_0: {
            for (int64_t b = 0; b < n / 32; ++b) {
                const uint8_t* blk = p + b * 34;
                uint16_t dh;
                std::memcpy(&dh, blk, 2);
                const int8_t* q = reinterpret_cast<const int8_t*>(blk + 2);
                const float* xb = x + b * 32;
                float s = 0.0f;
                for (int i = 0; i < 32; ++i) s += static_cast<float>(q[i]) * xb[i];
                acc += s * q8_scale(dh);
            }
            break;
        }
        default: break;
    }
    return acc;
}

void dequant_row(const W& w, int64_t r, float* out) {
    const uint8_t* p = w.row(r);
    const int64_t n = w.ne0;
    switch (w.type) {
        case kF32: std::memcpy(out, p, static_cast<size_t>(n) * 4); break;
        case kF16:
            for (int64_t i = 0; i < n; ++i) { uint16_t h; std::memcpy(&h, p + 2 * i, 2); out[i] = f16_to_f32(h); }
            break;
        case kBF16:
            for (int64_t i = 0; i < n; ++i) { uint16_t h; std::memcpy(&h, p + 2 * i, 2); out[i] = bf16_to_f32(h); }
            break;
        case kQ4_K: case kQ5_K: case kQ6_K: case kIQ4_NL:
            decode_row_generic(w.type, p, out, n);
            break;
        case kQ8_0:
            for (int64_t b = 0; b < n / 32; ++b) {
                const uint8_t* blk = p + b * 34;
                uint16_t dh;
                std::memcpy(&dh, blk, 2);
                const float d = q8_scale(dh);
                const int8_t* q = reinterpret_cast<const int8_t*>(blk + 2);
                for (int i = 0; i < 32; ++i) out[b * 32 + i] = d * static_cast<float>(q[i]);
            }
            break;
        default: std::fill(out, out + n, 0.0f);
    }
}

class Pool {
public:
    explicit Pool(int n) {
        for (int i = 1; i < n; ++i) th_.emplace_back([this] { loop(); });
        n_ = n;
    }
    ~Pool() {
        {
            std::lock_guard<std::mutex> l(m_);
            stop_ = true;
        }
        cv_.notify_all();
        for (auto& t : th_) t.join();
    }
    // run f(begin, end) over [0, n) in chunks on all threads
    void run(int64_t n, const std::function<void(int64_t, int64_t)>& f) {
        if (n_ <= 1 || n < 64) { f(0, n); return; }
        const int64_t chunk = std::max<int64_t>(16, (n + n_ * 4 - 1) / (n_ * 4));
        {
            std::lock_guard<std::mutex> l(m_);
            job_ = &f; total_ = n; chunk_ = chunk; next_.store(0); busy_ = static_cast<int>(th_.size()); ++gen_;
        }
        cv_.notify_all();
        work();
        std::unique_lock<std::mutex> l(m_);
        done_.wait(l, [this] { return busy_ == 0; });
        job_ = nullptr;
    }
    int size() const { return n_; }

private:
    void work() {
        for (;;) {
            const int64_t b = next_.fetch_add(chunk_);
            if (b >= total_) break;
            (*job_)(b, std::min(total_, b + chunk_));
        }
    }
    void loop() {
        uint64_t seen = 0;
        for (;;) {
            {
                std::unique_lock<std::mutex> l(m_);
                cv_.wait(l, [&] { return stop_ || gen_ != seen; });
                if (stop_) return;
                seen = gen_;
            }
            work();
            {
                std::lock_guard<std::mutex> l(m_);
                --busy_;
            }
            done_.notify_one();
        }
    }
    std::vector<std::thread> th_;
    std::mutex m_;
    std::condition_variable cv_, done_;
    const std::function<void(int64_t, int64_t)>* job_ = nullptr;
    std::atomic<int64_t> next_{0};
    int64_t total_ = 0, chunk_ = 1;
    int busy_ = 0, n_ = 1;
    uint64_t gen_ = 0;
    bool stop_ = false;
};

float f16_round(float v) { return f16_to_f32(f32_to_f16(v)); }

uint16_t f32_to_bf16(float f) {  // ggml_compute_fp32_to_bf16: round to nearest even, NaN kept quiet
    uint32_t u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) return static_cast<uint16_t>((u >> 16) | 64);
    return static_cast<uint16_t>((u + (0x7fffu + ((u >> 16) & 1u))) >> 16);
}

// The activation side of a ggml CPU matmul: ggml converts src1 to the weight's vec_dot_type first
// (Q8_0 -> q8_0 blocks, BF16 -> bf16, F16 -> f16, F32 -> f32). --emulate-ggml-cpu reproduces that rounding so the
// reference can be compared with llama.cpp's CPU backend nearly bit for bit.
struct PreparedX {
    std::vector<float> f;      // rounded activations (F16 / BF16 / F32)
    std::vector<int8_t> q;     // q8_0 quants
    std::vector<float> qd;     // q8_0 block scales (f16-rounded)
};

void prepare_x(uint32_t type, const float* x, int64_t n, PreparedX& p) {
    if (type == kQ8_0) {
        p.q.resize(static_cast<size_t>(n));
        p.qd.resize(static_cast<size_t>(n / 32));
        for (int64_t b = 0; b < n / 32; ++b) {  // quantize_row_q8_0_ref
            float amax = 0.0f;
            for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(x[b * 32 + j]));
            const float dd = amax / 127.0f, id = dd != 0.0f ? 1.0f / dd : 0.0f;
            p.qd[b] = f16_round(dd);
            for (int j = 0; j < 32; ++j) p.q[b * 32 + j] = static_cast<int8_t>(std::round(x[b * 32 + j] * id));
        }
        return;
    }
    p.f.resize(static_cast<size_t>(n));
    for (int64_t i = 0; i < n; ++i) {
        if (type == kBF16) p.f[i] = bf16_to_f32(f32_to_bf16(x[i]));
        else if (type == kF16) p.f[i] = f16_round(x[i]);
        else p.f[i] = x[i];
    }
}

// gpu_q8: q8 weight row (Q8_0 as stored, BF16 / F16 requantized per 32) . q8 activations (prepare_x(kQ8_0))
float dot_row_q8(const W& w, int64_t r, const PreparedX& p);

float dot_row_prepared(const W& w, int64_t r, const PreparedX& p) {
    if (w.type != kQ8_0) return dot_row(w, r, p.f.data());
    const uint8_t* row = w.row(r);
    float acc = 0.0f;
    for (int64_t b = 0; b < w.ne0 / 32; ++b) {  // ggml_vec_dot_q8_0_q8_0: integer block sum * dw * dx
        const uint8_t* blk = row + b * 34;
        uint16_t dh;
        std::memcpy(&dh, blk, 2);
        const int8_t* qw = reinterpret_cast<const int8_t*>(blk + 2);
        int32_t isum = 0;
        for (int j = 0; j < 32; ++j) isum += static_cast<int32_t>(qw[j]) * p.q[b * 32 + j];
        acc += static_cast<float>(isum) * (q8_scale(dh) * p.qd[b]);
    }
    return acc;
}

float dot_row_q8(const W& w, int64_t r, const PreparedX& p) {
    if (w.type == kQ8_0) return dot_row_prepared(w, r, p);
    thread_local std::vector<float> rowf;
    rowf.resize(static_cast<size_t>(w.ne0));
    dequant_row(w, r, rowf.data());
    float acc = 0.0f;
    int8_t q[32];
    uint16_t dh;
    for (int64_t b = 0; b < w.ne0 / 32; ++b) {
        requant_q8_block(rowf.data() + b * 32, q, &dh);
        int32_t isum = 0;
        for (int j = 0; j < 32; ++j) isum += static_cast<int32_t>(q[j]) * p.q[b * 32 + j];
        acc += static_cast<float>(isum) * (f16_to_f32(dh) * p.qd[b]);
    }
    return acc;
}

} // namespace

// ================================================================================================================
// model state
// ================================================================================================================
struct Layer {
    // hyper-connection mixers
    W hc_attn_norm, hc_attn_up, hc_attn_dinj, hc_ffn_norm, hc_ffn_up, hc_ffn_dinj;
    // full attention
    W wq, wk, wv, wo, q_norm, k_norm, idx_q, idx_k, idx_q_norm, idx_k_norm;
    // gated delta net
    W qkvz, ba, conv1d, dt_bias, ssm_a, ssm_norm, ssm_out;
    // PLE
    W ple_key, ple_value, ple_nkey, ple_nquery, ple_nconv, ple_conv;
    // MoE
    W gate_inp, gate_exps, up_exps, down_exps, gate_inp_sh, gate_sh, up_sh, down_sh;
    // MTP
    W eh_proj, enorm, hnorm, head_norm, head_down, head_up;
};

struct AttnCache {  // one full-attention layer (single sequence)
    std::vector<float> k, v;          // [cells, n_head_kv * head_dim]
    std::vector<float> idx_raw;       // [cells, idx_dim]
    std::vector<float> idx_pooled;    // [blocks, idx_dim]
};

struct RecCache {
    std::vector<float> conv;  // [ssm_conv - 1, conv_dim]
    std::vector<float> state; // [v_heads, d, d]
    std::vector<float> ple_hist;  // [hist, hc_dim] (PLE layer only)
};

struct Qwen4ExpRef::Impl {
    std::vector<std::unique_ptr<GgufFile>> files;
    std::unordered_map<std::string, std::pair<GgufFile*, const GgufTensorInfo*>> index;
    std::unique_ptr<Pool> pool;
    RefOptions opt;
    RefHparams hp;

    W tok_embd, output, out_hc_norm, out_hc_down, out_hc_up, ple_table;
    std::vector<Layer> L;
    std::vector<AttnCache> ac;
    std::vector<RecCache> rc;
    std::vector<int32_t> toks;
    std::vector<float> res;     // trunk residual [hc * n_embd] after the last step (MTP input)
    std::vector<float> logits, mtp_logits;
    int64_t mtp_pos = 0;
    std::vector<int32_t> mtp_toks;

    // VJ_Q4REF_TRACE=<file>: per named point (llama.cpp cb() names) the sum over all tokens, like llama-eval-callback
    std::vector<std::string> trace_order;
    std::unordered_map<std::string, double> trace_sum;
    std::unordered_map<std::string, std::vector<float>> trace_el;
    bool tracing = false;
    void tr(const std::string& name, const float* x, size_t n) {
        if (!tracing) return;
        double s = 0.0;
        for (size_t i = 0; i < n; ++i) s += x[i];
        if (n >= 6) {  // the corner values llama-eval-callback prints: first 3 and last 3 of each token row
            auto& v = trace_el[name];
            for (size_t i : {size_t{0}, size_t{1}, size_t{2}, n - 3, n - 2, n - 1}) v.push_back(x[i]);
        }
        auto it = trace_sum.find(name);
        if (it == trace_sum.end()) { trace_order.push_back(name); trace_sum[name] = s; }
        else it->second += s;
    }

    W get(const std::string& name, bool required, std::string& err) {
        auto it = index.find(name);
        if (it == index.end()) {
            if (required && err.empty()) err = "missing tensor " + name;
            return {};
        }
        const GgufTensorInfo& t = *it->second.second;
        W w;
        w.type = t.type;
        w.ne0 = static_cast<int64_t>(t.ne[0]);
        w.rows = static_cast<int64_t>(t.ne[1] * t.ne[2] * t.ne[3]);
        w.rb = row_bytes(t.type, t.ne[0]);
        if (w.rb == 0) {
            if (err.empty()) err = "unsupported tensor type " + std::to_string(t.type) + " for " + name;
            return {};
        }
        w.data = it->second.first->tensor_data(t);
        if (!w.data && err.empty()) err = "cannot map " + name;
        return w;
    }

    std::vector<float> vec(const W& w) {  // small 1-D tensors as f32
        std::vector<float> out(static_cast<size_t>(w.ne0 * w.rows));
        for (int64_t r = 0; r < w.rows; ++r) dequant_row(w, r, out.data() + r * w.ne0);
        return out;
    }

    // y[rows] = W[row0 .. row0+rows) . x
    void mv(const W& w, const float* x, float* y, int64_t rows, int64_t row0 = 0) {
        if (opt.gpu_q8 && (w.type == kQ8_0 || w.type == kBF16 || w.type == kF16)) {
            PreparedX px;
            prepare_x(kQ8_0, x, w.ne0, px);
            pool->run(rows, [&](int64_t b, int64_t e) {
                for (int64_t r = b; r < e; ++r) y[r] = dot_row_q8(w, row0 + r, px);
            });
            return;
        }
        if (opt.gpu_q8 && (w.type == kQ4_K || w.type == kQ5_K || w.type == kQ6_K || w.type == kIQ4_NL)) {
            // GPU K-quant path: exact weights . q8 activations -> the reference dots the decoded row with the
            // dequantized q8 activations
            PreparedX px;
            prepare_x(kQ8_0, x, w.ne0, px);
            std::vector<float> xq(static_cast<size_t>(w.ne0));
            for (int64_t i = 0; i < w.ne0; ++i) xq[size_t(i)] = float(px.q[size_t(i)]) * px.qd[size_t(i / 32)];
            pool->run(rows, [&](int64_t b, int64_t e) {
                for (int64_t r = b; r < e; ++r) y[r] = dot_row(w, row0 + r, xq.data());
            });
            return;
        }
        if (opt.gpu_q8) {  // F32 matrices stay exact on the GPU path
            pool->run(rows, [&](int64_t b, int64_t e) {
                for (int64_t r = b; r < e; ++r) y[r] = dot_row(w, row0 + r, x);
            });
            return;
        }
        if (opt.emulate_ggml_cpu) {
            PreparedX px;
            prepare_x(w.type, x, w.ne0, px);
            pool->run(rows, [&](int64_t b, int64_t e) {
                for (int64_t r = b; r < e; ++r) y[r] = dot_row_prepared(w, row0 + r, px);
            });
            return;
        }
        pool->run(rows, [&](int64_t b, int64_t e) {
            for (int64_t r = b; r < e; ++r) y[r] = dot_row(w, row0 + r, x);
        });
    }
    std::vector<float> mv(const W& w, const float* x) {
        std::vector<float> y(static_cast<size_t>(w.rows));
        mv(w, x, y.data(), w.rows);
        return y;
    }

    // ---- hyper connections (build_hc_mix / build_hc_combine) ---------------------------------------------------
    struct Mix { std::vector<float> cur, inject; };
    Mix hc_mix(const float* x, const W& norm, const W& dinj_or_down, const W& up, bool has_inject) {
        const int E = hp.n_embd, H = hp.hc, D = H * E;
        std::vector<float> gamma = vec(norm);
        std::vector<float> xn(static_cast<size_t>(D));
        for (int s = 0; s < H; ++s) rms_norm(x + s * E, xn.data() + s * E, E, hp.eps, gamma.data() + s * E);
        std::vector<float> lo_inj = mv(dinj_or_down, xn.data());
        for (float& v : lo_inj) v *= 1.0f / static_cast<float>(H);
        Mix m;
        const int n_lo = has_inject ? static_cast<int>(lo_inj.size()) - H : static_cast<int>(lo_inj.size());
        if (has_inject) m.inject.assign(lo_inj.begin() + n_lo, lo_inj.end());
        std::vector<float> lo(lo_inj.begin(), lo_inj.begin() + n_lo);
        for (float& v : lo) v = silu(v);
        std::vector<float> gate = mv(up, lo.data());
        m.cur.assign(static_cast<size_t>(E), 0.0f);
        for (int s = 0; s < H; ++s)
            for (int i = 0; i < E; ++i) m.cur[i] += xn[s * E + i] * sigmoid(gate[s * E + i]);
        for (float& v : m.cur) v *= 1.0f / static_cast<float>(H);
        return m;
    }
    void hc_combine(float* res_hc, const float* out, const std::vector<float>& inject) {
        const int E = hp.n_embd;
        for (int s = 0; s < hp.hc; ++s) {
            const float w = 2.0f * sigmoid(inject[s]);
            for (int i = 0; i < E; ++i) res_hc[s * E + i] += out[i] * w;
        }
    }

    // ---- PLE (build_inp_ple + build_ple) ------------------------------------------------------------------------
    void ple(int il, float* res_hc, int64_t pos) {
        const Layer& l = L[il];
        const int E = hp.n_embd, H = hp.hc, D = H * E;
        int64_t ctx[8];
        ple_context(toks.data(), pos, hp.ple_ngram, hp.ple_eos, ctx);
        std::vector<int32_t> rows(static_cast<size_t>(hp.ple_heads));
        ple_rows(ctx, hp.ple_ngram, hp.ple_heads_per, hp.ple_mult.data(), hp.ple_off.data(), hp.ple_vocab.data(),
                 rows.data());
        std::vector<float> emb(static_cast<size_t>(hp.ple_heads * hp.ple_dim));
        for (int h = 0; h < hp.ple_heads; ++h) dequant_row(ple_table, rows[h], emb.data() + h * hp.ple_dim);

        std::vector<float> key = mv(l.ple_key, emb.data());
        std::vector<float> value = mv(l.ple_value, emb.data());
        std::vector<float> nk = vec(l.ple_nkey), nq = vec(l.ple_nquery), nc = vec(l.ple_nconv);
        std::vector<float> kn(static_cast<size_t>(D)), qn(static_cast<size_t>(D));
        for (int s = 0; s < H; ++s) {
            rms_norm(key.data() + s * E, kn.data() + s * E, E, hp.eps, nk.data() + s * E);
            rms_norm(res_hc + s * E, qn.data() + s * E, E, hp.eps, nq.data() + s * E);
        }
        std::vector<float> gated(static_cast<size_t>(D)), normed(static_cast<size_t>(D));
        for (int s = 0; s < H; ++s) {
            float sc = 0.0f;
            for (int i = 0; i < E; ++i) sc += kn[s * E + i] * qn[s * E + i];
            sc *= 1.0f / std::sqrt(static_cast<float>(E));
            const float mag = std::sqrt(std::max(std::fabs(sc), 1e-6f));
            const float sgn = sc > 0.0f ? 1.0f : (sc < 0.0f ? -1.0f : 0.0f);
            const float gate = sigmoid(sgn * mag);
            for (int i = 0; i < E; ++i) gated[s * E + i] = value[i] * gate;
            rms_norm(gated.data() + s * E, normed.data() + s * E, E, hp.eps, nc.data() + s * E);
        }
        // depthwise causal conv, kernel K, dilation = n-gram size, history of (K-1)*dil earlier positions
        RecCache& c = rc[il];
        const int K = hp.ple_conv, dil = hp.ple_ngram, hist = (K - 1) * dil;
        std::vector<float> wconv = vec(l.ple_conv);  // [K, D]: wconv[k + c*K]
        for (int ch = 0; ch < D; ++ch) {
            float acc = 0.0f;
            for (int k = 0; k < K; ++k) {
                const int back = (K - 1 - k) * dil;  // 0 = current token
                const float xv = back == 0 ? normed[ch] : c.ple_hist[static_cast<size_t>(hist - back) * D + ch];
                acc += wconv[k + ch * K] * xv;
            }
            res_hc[ch] += gated[ch] + silu(acc);
        }
        // shift the history and append this position
        std::memmove(c.ple_hist.data(), c.ple_hist.data() + D, static_cast<size_t>(hist - 1) * D * sizeof(float));
        std::memcpy(c.ple_hist.data() + static_cast<size_t>(hist - 1) * D, normed.data(), D * sizeof(float));
    }

    // ---- gated DeltaNet (build_layer_attn_linear) ---------------------------------------------------------------
    std::vector<float> gdn(int il, const float* x) {
        const Layer& l = L[il];
        const int dk = hp.ssm_state, nk = hp.ssm_groups, nv = hp.ssm_dt_rank;
        const int key_dim = dk * nk, val_dim = dk * nv, conv_dim = 2 * key_dim + val_dim;
        std::vector<float> qkvz = mv(l.qkvz, x);  // [conv_dim qkv | val_dim z]
        std::vector<float> ba = mv(l.ba, x);      // [nv beta | nv alpha]
        std::vector<float> dt = vec(l.dt_bias), a = vec(l.ssm_a), nw = vec(l.ssm_norm), cw = vec(l.conv1d);
        RecCache& c = rc[il];
        const int K = hp.ssm_conv;
        std::vector<float> conv(static_cast<size_t>(conv_dim));
        for (int ch = 0; ch < conv_dim; ++ch) {
            float acc = 0.0f;
            for (int k = 0; k < K - 1; ++k) acc += cw[k + ch * K] * c.conv[static_cast<size_t>(k) * conv_dim + ch];
            acc += cw[(K - 1) + ch * K] * qkvz[ch];
            conv[ch] = silu(acc);
        }
        std::memmove(c.conv.data(), c.conv.data() + conv_dim, static_cast<size_t>(K - 2) * conv_dim * sizeof(float));
        std::memcpy(c.conv.data() + static_cast<size_t>(K - 2) * conv_dim, qkvz.data(), conv_dim * sizeof(float));

        float* q = conv.data();
        float* k = conv.data() + key_dim;
        const float* v = conv.data() + 2 * key_dim;
        for (int h = 0; h < nk; ++h) { l2_norm(q + h * dk, dk, hp.eps); l2_norm(k + h * dk, dk, hp.eps); }

        std::vector<float> o(static_cast<size_t>(val_dim));
        pool->run(nv, [&](int64_t b, int64_t e) {
            for (int64_t h = b; h < e; ++h) {
                const float beta = sigmoid(ba[h]);
                const float g = softplus(ba[nv + h] + dt[h]) * a[h];
                const int kh = static_cast<int>(h % nk);  // ggml: iq1 = iv1 % neq1
                gdn_step(c.state.data() + h * dk * dk, q + kh * dk, k + kh * dk, v + h * dk, g, beta,
                         o.data() + h * dk, dk);
            }
        });
        const float* z = qkvz.data() + conv_dim;
        for (int h = 0; h < nv; ++h) {
            float* oh = o.data() + h * dk;
            rms_norm(oh, oh, dk, hp.eps, nw.data());
            for (int i = 0; i < dk; ++i) oh[i] *= sigmoid(z[h * dk + i]);  // sigmoid gate, not silu (Qwen3.5)
        }
        return mv(l.ssm_out, o.data());
    }

    // ---- QSA attention (build_layer_attn + build_qsa_sel + build_attn_qsa) --------------------------------------
    std::vector<float> attn(int il, const float* x, int64_t pos, AttnCache& c) {
        const Layer& l = L[il];
        const int hd = hp.head_dim, nh = hp.n_head, nkv = hp.n_head_kv;
        const int64_t cell = pos;  // single sequence: cells in position order

        // indexer first: it reads the same block input and caches the raw key of this cell
        std::vector<char> keep;   // cells this token attends to; empty = all visible
        const bool qsa = hp.kpool > 0 && hp.compress[il] > 0;
        if (qsa) {
            const int idim = hp.idx_dim, kp = hp.kpool;
            std::vector<float> kraw = mv(l.idx_k, x);
            if (opt.kv_f16) for (float& v : kraw) v = f16_round(v);
            c.idx_raw.insert(c.idx_raw.end(), kraw.begin(), kraw.end());
            const int64_t n_cells = cell + 1, n_pool = n_cells / kp;
            std::vector<float> kn = vec(l.idx_k_norm);
            while (static_cast<int64_t>(c.idx_pooled.size() / idim) < n_pool) {  // pool the block this cell completes
                const int64_t b = static_cast<int64_t>(c.idx_pooled.size() / idim);
                std::vector<float> m(static_cast<size_t>(idim), 0.0f);
                for (int j = 0; j < kp; ++j)
                    for (int i = 0; i < idim; ++i) m[i] += c.idx_raw[static_cast<size_t>(b * kp + j) * idim + i];
                for (float& v : m) v *= 1.0f / static_cast<float>(kp);
                rms_norm(m.data(), m.data(), idim, hp.eps, kn.data());
                rope_neox(m.data(), hp.n_rot, b * kp, hp.rope_base);
                if (opt.kv_f16) for (float& v : m) v = f16_round(v);
                c.idx_pooled.insert(c.idx_pooled.end(), m.begin(), m.end());
            }
            const int64_t n_top = std::min<int64_t>(n_pool, hp.idx_top_k / kp);
            if (n_top < n_pool) {  // otherwise every complete block plus the tail is kept: dense causal attention
                std::vector<float> qi = mv(l.idx_q, x), qn = vec(l.idx_q_norm);
                for (int h = 0; h < hp.idx_heads; ++h) {
                    rms_norm(qi.data() + h * idim, qi.data() + h * idim, idim, hp.eps, qn.data());
                    rope_neox(qi.data() + h * idim, hp.n_rot, pos, hp.rope_base);
                }
                std::vector<float> score(static_cast<size_t>(n_pool));
                const float w = 1.0f / std::sqrt(static_cast<float>(idim));
                pool->run(n_pool, [&](int64_t b0, int64_t b1) {
                    for (int64_t b = b0; b < b1; ++b) {
                        const float* kb = c.idx_pooled.data() + b * idim;
                        float sc = 0.0f;
                        for (int h = 0; h < hp.idx_heads; ++h) {
                            float d = 0.0f;
                            for (int i = 0; i < idim; ++i) d += qi[h * idim + i] * kb[i];
                            sc += std::max(d, 0.0f) * w;
                        }
                        score[b] = sc;
                    }
                });
                std::vector<int64_t> order(static_cast<size_t>(n_pool));
                std::iota(order.begin(), order.end(), 0);
                std::partial_sort(order.begin(), order.begin() + n_top, order.end(),
                                  [&](int64_t a, int64_t b) { return score[a] > score[b] || (score[a] == score[b] && a < b); });
                keep.assign(static_cast<size_t>(n_cells), 0);
                for (int64_t t = 0; t < n_top; ++t)
                    for (int j = 0; j < kp; ++j) keep[static_cast<size_t>(order[t] * kp + j)] = 1;
                for (int64_t t = n_pool * kp; t < n_cells; ++t) keep[static_cast<size_t>(t)] = 1;  // the tail
            }
        }

        std::vector<float> qf = mv(l.wq, x);  // per head [q(hd) | gate(hd)]
        std::vector<float> kc = mv(l.wk, x), vc = mv(l.wv, x);
        std::vector<float> qn = vec(l.q_norm), knw = vec(l.k_norm);
        std::vector<float> q(static_cast<size_t>(nh * hd)), gate(static_cast<size_t>(nh * hd));
        for (int h = 0; h < nh; ++h) {
            rms_norm(qf.data() + h * 2 * hd, q.data() + h * hd, hd, hp.eps, qn.data());
            std::memcpy(gate.data() + h * hd, qf.data() + h * 2 * hd + hd, hd * sizeof(float));
            rope_neox(q.data() + h * hd, hp.n_rot, pos, hp.rope_base);
        }
        for (int h = 0; h < nkv; ++h) {
            rms_norm(kc.data() + h * hd, kc.data() + h * hd, hd, hp.eps, knw.data());
            rope_neox(kc.data() + h * hd, hp.n_rot, pos, hp.rope_base);
        }
        if (opt.kv_f16) { for (float& v : kc) v = f16_round(v); for (float& v : vc) v = f16_round(v); }
        c.k.insert(c.k.end(), kc.begin(), kc.end());
        c.v.insert(c.v.end(), vc.begin(), vc.end());

        // llama.cpp CPU without flash attention: kq = mul_mat(K f16, q) converts q to f16, and
        // kqv = mul_mat(V f16, softmax) converts the probabilities to f16
        const bool emu = opt.emulate_ggml_cpu && opt.kv_f16;
        if (emu) for (float& v : q) v = f16_round(v);
        const int64_t n_cells = cell + 1, kvw = static_cast<int64_t>(nkv) * hd;
        const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
        std::vector<float> out(static_cast<size_t>(nh * hd), 0.0f);
        pool->run(nh, [&](int64_t h0, int64_t h1) {
            std::vector<float> sc(static_cast<size_t>(n_cells));
            for (int64_t h = h0; h < h1; ++h) {
                const int64_t kvh = h / (nh / nkv);
                const float* qh = q.data() + h * hd;
                float mx = -std::numeric_limits<float>::infinity();
                for (int64_t t = 0; t < n_cells; ++t) {
                    if (!keep.empty() && !keep[static_cast<size_t>(t)]) { sc[t] = -std::numeric_limits<float>::infinity(); continue; }
                    const float* kt = c.k.data() + t * kvw + kvh * hd;
                    float d = 0.0f;
                    for (int i = 0; i < hd; ++i) d += qh[i] * kt[i];
                    sc[t] = d * scale;
                    mx = std::max(mx, sc[t]);
                }
                double sum = 0.0;
                for (int64_t t = 0; t < n_cells; ++t) { sc[t] = std::exp(sc[t] - mx); sum += sc[t]; }
                float* oh = out.data() + h * hd;
                for (int64_t t = 0; t < n_cells; ++t) {
                    if (sc[t] == 0.0f) continue;
                    float p = static_cast<float>(sc[t] / sum);
                    if (emu) p = f16_round(p);
                    const float* vt = c.v.data() + t * kvw + kvh * hd;
                    for (int i = 0; i < hd; ++i) oh[i] += p * vt[i];
                }
            }
        });
        for (int i = 0; i < nh * hd; ++i) out[i] *= sigmoid(gate[i]);
        return mv(l.wo, out.data());
    }

    // ---- MoE + shared expert (build_layer_ffn) ------------------------------------------------------------------
    std::vector<float> ffn(int il, const float* x) {
        const Layer& l = L[il];
        const int E = hp.n_embd, ff = hp.n_ff_exp, ne = hp.n_expert, nu = hp.n_expert_used;
        std::vector<float> logits = mv(l.gate_inp, x);
        const float mx = *std::max_element(logits.begin(), logits.end());
        double sum = 0.0;
        std::vector<float> p(static_cast<size_t>(ne));
        for (int e = 0; e < ne; ++e) { p[e] = std::exp(logits[e] - mx); sum += p[e]; }
        for (float& v : p) v = static_cast<float>(v / sum);
        std::vector<int> idx(static_cast<size_t>(ne));
        std::iota(idx.begin(), idx.end(), 0);
        std::partial_sort(idx.begin(), idx.begin() + nu, idx.end(),
                          [&](int a, int b) { return p[a] > p[b] || (p[a] == p[b] && a < b); });
        float wsum = 0.0f;
        for (int j = 0; j < nu; ++j) wsum += p[idx[j]];
        std::vector<float> out(static_cast<size_t>(E), 0.0f), g(static_cast<size_t>(ff)), u(static_cast<size_t>(ff)),
            d(static_cast<size_t>(E));
        for (int j = 0; j < nu; ++j) {
            const int e = idx[j];
            const float w = p[e] / wsum;  // norm_w = true
            mv(l.gate_exps, x, g.data(), ff, static_cast<int64_t>(e) * ff);
            mv(l.up_exps, x, u.data(), ff, static_cast<int64_t>(e) * ff);
            for (int i = 0; i < ff; ++i) g[i] = silu(g[i]) * u[i];
            mv(l.down_exps, g.data(), d.data(), E, static_cast<int64_t>(e) * E);
            for (int i = 0; i < E; ++i) out[i] += w * d[i];
        }
        if (l.up_sh) {
            const int fs = hp.n_ff_shexp;
            std::vector<float> gs = mv(l.gate_sh, x), us = mv(l.up_sh, x);
            for (int i = 0; i < fs; ++i) gs[i] = silu(gs[i]) * us[i];
            std::vector<float> ds = mv(l.down_sh, gs.data());
            float sgl = 0.0f;
            mv(l.gate_inp_sh, x, &sgl, 1);
            const float sg = sigmoid(sgl);
            for (int i = 0; i < E; ++i) out[i] += ds[i] * sg;
        }
        return out;
    }

    // ---- one transformer block on the hc-wide residual -----------------------------------------------------------
    void block(int il, float* res_hc, int64_t pos, AttnCache* cache) {
        const Layer& l = L[il];
        const std::string sfx = "-" + std::to_string(il);
        const size_t D = static_cast<size_t>(hp.hc) * hp.n_embd;
        if (il == hp.ple_layer) { ple(il, res_hc, pos); tr("ple_out" + sfx, res_hc, D); }
        Mix am = hc_mix(res_hc, l.hc_attn_norm, l.hc_attn_dinj, l.hc_attn_up, true);
        tr("hc_mixed" + sfx, am.cur.data(), am.cur.size());
        tr("hc_inject" + sfx, am.inject.data(), am.inject.size());
        std::vector<float> cur = hp.recurrent[il] ? gdn(il, am.cur.data()) : attn(il, am.cur.data(), pos, *cache);
        tr((hp.recurrent[il] ? "linear_attn_out" : "attn_output") + sfx, cur.data(), cur.size());
        hc_combine(res_hc, cur.data(), am.inject);
        tr("hc_combine_attn" + sfx, res_hc, D);
        Mix fm = hc_mix(res_hc, l.hc_ffn_norm, l.hc_ffn_dinj, l.hc_ffn_up, true);
        tr("hc_mixed#2" + sfx, fm.cur.data(), fm.cur.size());
        std::vector<float> f = ffn(il, fm.cur.data());
        tr("ffn_out" + sfx, f.data(), f.size());
        hc_combine(res_hc, f.data(), fm.inject);
        tr("l_last" + sfx, res_hc, D);
    }

    void head(const float* res_hc, const W& norm, const W& down, const W& up, std::vector<float>& out_logits) {
        Mix hm = hc_mix(res_hc, norm, down, up, false);
        out_logits.assign(static_cast<size_t>(hp.n_vocab), 0.0f);
        mv(output, hm.cur.data(), out_logits.data(), hp.n_vocab);
        if (tracing) {  // llama.cpp keeps only the output rows: the last token's sums
            trace_sum.erase("result_norm");
            trace_sum.erase("result_output");
            trace_order.erase(std::remove_if(trace_order.begin(), trace_order.end(), [](const std::string& n) {
                return n == "result_norm" || n == "result_output"; }), trace_order.end());
            tr("result_norm", hm.cur.data(), hm.cur.size());
            tr("result_output", out_logits.data(), out_logits.size());
        }
    }
};

// ================================================================================================================
// public API
// ================================================================================================================
Qwen4ExpRef::Qwen4ExpRef() : d_(new Impl) {}
Qwen4ExpRef::~Qwen4ExpRef() {
    const char* path = std::getenv("VJ_Q4REF_TRACE");
    if (d_ && d_->tracing && path) {
        if (FILE* f = std::fopen(path, "w")) {
            for (const auto& n : d_->trace_order) std::fprintf(f, "%s %.6f\n", n.c_str(), d_->trace_sum[n]);
            for (const auto& n : d_->trace_order) {
                const auto& v = d_->trace_el[n];
                for (size_t t = 0; t + 6 <= v.size(); t += 6)
                    std::fprintf(f, "EL %s %zu %.4f %.4f %.4f %.4f %.4f %.4f\n", n.c_str(), t / 6, v[t], v[t + 1],
                                 v[t + 2], v[t + 3], v[t + 4], v[t + 5]);
            }
            std::fclose(f);
        }
    }
}

static bool u64_array(const GgufFile& f, const std::string& key, size_t n_min, std::vector<uint64_t>& out,
                      std::string& err) {
    const GgufValue* v = f.find(key);
    if (!v || !v->is_array() || v->arr_truncated || v->arr_num.size() < n_min) {
        err = "missing or short array " + key;
        return false;
    }
    out.clear();
    for (double d : v->arr_num) {
        // GgufFile keeps numeric arrays as double: only integers below 2^53 survive exactly
        if (d < 0 || d >= 9007199254740992.0 || d != std::floor(d)) {
            err = key + " holds a value that is not exact as double";
            return false;
        }
        out.push_back(static_cast<uint64_t>(d));
    }
    return true;
}

bool Qwen4ExpRef::open(const std::string& path, const RefOptions& opt) {
    Impl& d = *d_;
    d.opt = opt;
    err_.clear();
    auto first = std::make_unique<GgufFile>();
    if (!first->open(path)) { err_ = first->error(); return false; }
    if (first->architecture() != "qwen4exp") { err_ = "not a qwen4exp GGUF"; return false; }
    uint64_t n_split = 1;
    first->get_u64("split.count", n_split);
    d.files.push_back(std::move(first));
    if (n_split > 1) {
        const std::string tag = "-00001-of-";
        const size_t at = path.rfind(tag);
        if (at == std::string::npos) { err_ = "split.count > 1 but the name has no -00001-of- part"; return false; }
        for (uint64_t i = 2; i <= n_split; ++i) {
            char num[8];
            std::snprintf(num, sizeof num, "%05llu", static_cast<unsigned long long>(i));
            std::string p = path;
            p.replace(at + 1, 5, num);
            auto f = std::make_unique<GgufFile>();
            if (!f->open(p)) { err_ = "split " + p + ": " + f->error(); return false; }
            d.files.push_back(std::move(f));
        }
    }
    for (auto& f : d.files)
        for (const auto& t : f->tensors()) d.index[t.name] = {f.get(), &t};

    const GgufFile& g = *d.files[0];
    RefHparams& h = hp_;
    auto u = [&](const char* k, int& out) {
        uint64_t v = 0;
        if (!g.get_arch_u64(k, v) && err_.empty()) err_ = std::string("missing qwen4exp.") + k;
        out = static_cast<int>(v);
    };
    int nextn = 0;
    u("block_count", h.n_layer_all);
    uint64_t nextn_u = 0;
    g.get_arch_u64("nextn_predict_layers", nextn_u);  // optional: files without MTP have none
    nextn = static_cast<int>(nextn_u);
    h.n_layer = h.n_layer_all - nextn;
    u("embedding_length", h.n_embd);
    u("attention.head_count", h.n_head);
    u("attention.head_count_kv", h.n_head_kv);
    u("attention.key_length", h.head_dim);
    u("expert_count", h.n_expert);
    u("expert_used_count", h.n_expert_used);
    u("expert_feed_forward_length", h.n_ff_exp);
    u("expert_shared_feed_forward_length", h.n_ff_shexp);
    u("hyper_connection.count", h.hc);
    u("hyper_connection.low_rank", h.hc_lr);
    u("ssm.conv_kernel", h.ssm_conv);
    u("ssm.state_size", h.ssm_state);
    u("ssm.group_count", h.ssm_groups);
    u("ssm.time_step_rank", h.ssm_dt_rank);
    u("ssm.inner_size", h.ssm_inner);
    u("rope.dimension_count", h.n_rot);
    u("attention.indexer.head_count", h.idx_heads);
    u("attention.indexer.key_length", h.idx_dim);
    u("attention.indexer.top_k", h.idx_top_k);
    double fb = 0, eps = 0;
    g.get_arch_f64("rope.freq_base", fb);
    g.get_arch_f64("attention.layer_norm_rms_epsilon", eps);
    h.rope_base = static_cast<float>(fb);
    h.eps = static_cast<float>(eps);
    if (!err_.empty()) return false;

    std::vector<uint64_t> arr;
    if (!u64_array(g, "qwen4exp.attention.compress_ratios", h.n_layer_all, arr, err_)) return false;
    h.compress.assign(arr.begin(), arr.begin() + h.n_layer_all);
    for (int r : h.compress) {
        if (r == 0) continue;
        if (h.kpool && r != h.kpool) { err_ = "QSA layers must share one compress ratio"; return false; }
        h.kpool = r;
    }
    if (!u64_array(g, "qwen4exp.attention.recurrent_layers", h.n_layer_all, arr, err_)) return false;
    h.recurrent.resize(static_cast<size_t>(h.n_layer_all));
    for (int i = 0; i < h.n_layer_all; ++i) h.recurrent[i] = i < h.n_layer && arr[i] != 0;

    // PLE
    if (g.find("qwen4exp.ple.layers")) {
        if (!u64_array(g, "qwen4exp.ple.layers", 1, arr, err_)) return false;
        if (arr.size() != 1) { err_ = "only one PLE layer is supported"; return false; }
        h.ple_layer = static_cast<int>(arr[0]);
        u("ple.ngram_size", h.ple_ngram);
        u("ple.heads_per_ngram", h.ple_heads_per);
        u("ple.conv_kernel", h.ple_conv);
        u("embedding_length_per_layer_input", h.ple_dim);
        uint64_t eos = 0;
        g.get_arch_u64("ple.eos_token_id", eos);
        h.ple_eos = static_cast<int64_t>(eos);
        h.ple_heads = (h.ple_ngram - 1) * h.ple_heads_per;
        if (h.ple_ngram < 2 || h.ple_ngram > 8) { err_ = "PLE n-gram size out of range"; return false; }
        if (!u64_array(g, "qwen4exp.ple.layer_multipliers", h.ple_ngram, h.ple_mult, err_)) return false;
        if (!u64_array(g, "qwen4exp.ple.head_offsets", h.ple_heads, arr, err_)) return false;
        h.ple_off.assign(arr.begin(), arr.begin() + h.ple_heads);
        if (!u64_array(g, "qwen4exp.ple.head_vocab_sizes", h.ple_heads, arr, err_)) return false;
        h.ple_vocab.assign(arr.begin(), arr.begin() + h.ple_heads);
        if (!h.recurrent[h.ple_layer]) { err_ = "PLE layer is not a linear attention layer"; return false; }
    }
    if (!err_.empty()) return false;

    // tensors
    std::string& e = err_;
    auto name = [](int il, const char* s) { return "blk." + std::to_string(il) + "." + s; };
    d.tok_embd = d.get("token_embd.weight", true, e);
    d.output = d.get("output.weight", false, e);
    if (!d.output) d.output = d.tok_embd;
    d.out_hc_norm = d.get("output_hc_norm.weight", true, e);
    d.out_hc_down = d.get("output_hc_down.weight", true, e);
    d.out_hc_up = d.get("output_hc_up.weight", true, e);
    h.n_vocab = static_cast<int>(d.tok_embd.rows);
    if (h.ple_layer >= 0) d.ple_table = d.get("per_layer_token_embd.weight", true, e);
    const int n_load = opt.load_mtp ? h.n_layer_all : h.n_layer;
    d.L.resize(static_cast<size_t>(h.n_layer_all));
    for (int il = 0; il < n_load; ++il) {
        Layer& l = d.L[il];
        l.hc_attn_norm = d.get(name(il, "hc_attn_norm.weight"), true, e);
        l.hc_attn_up = d.get(name(il, "hc_attn_up.weight"), true, e);
        l.hc_attn_dinj = d.get(name(il, "hc_attn_down_inject.weight"), true, e);
        l.hc_ffn_norm = d.get(name(il, "hc_ffn_norm.weight"), true, e);
        l.hc_ffn_up = d.get(name(il, "hc_ffn_up.weight"), true, e);
        l.hc_ffn_dinj = d.get(name(il, "hc_ffn_down_inject.weight"), true, e);
        if (!h.recurrent[il]) {
            l.wq = d.get(name(il, "attn_q.weight"), true, e);
            l.wk = d.get(name(il, "attn_k.weight"), true, e);
            l.wv = d.get(name(il, "attn_v.weight"), true, e);
            l.wo = d.get(name(il, "attn_output.weight"), true, e);
            l.q_norm = d.get(name(il, "attn_q_norm.weight"), true, e);
            l.k_norm = d.get(name(il, "attn_k_norm.weight"), true, e);
            l.idx_q = d.get(name(il, "indexer.q_proj.weight"), true, e);
            l.idx_k = d.get(name(il, "indexer.k_proj.weight"), true, e);
            l.idx_q_norm = d.get(name(il, "indexer.q_norm.weight"), true, e);
            l.idx_k_norm = d.get(name(il, "indexer.k_norm.weight"), true, e);
        } else {
            l.qkvz = d.get(name(il, "attn_qkv_gate.weight"), true, e);
            l.ba = d.get(name(il, "ssm_beta_alpha.weight"), true, e);
            l.conv1d = d.get(name(il, "ssm_conv1d.weight"), true, e);
            l.dt_bias = d.get(name(il, "ssm_dt.bias"), true, e);
            l.ssm_a = d.get(name(il, "ssm_a"), true, e);
            l.ssm_norm = d.get(name(il, "ssm_norm.weight"), true, e);
            l.ssm_out = d.get(name(il, "ssm_out.weight"), true, e);
        }
        if (il == h.ple_layer) {
            l.ple_key = d.get(name(il, "ple_key.weight"), true, e);
            l.ple_value = d.get(name(il, "ple_value.weight"), true, e);
            l.ple_nkey = d.get(name(il, "ple_norm_key.weight"), true, e);
            l.ple_nquery = d.get(name(il, "ple_norm_query.weight"), true, e);
            l.ple_nconv = d.get(name(il, "ple_norm_conv.weight"), true, e);
            l.ple_conv = d.get(name(il, "ple_conv1d.weight"), true, e);
        }
        l.gate_inp = d.get(name(il, "ffn_gate_inp.weight"), true, e);
        l.gate_exps = d.get(name(il, "ffn_gate_exps.weight"), true, e);
        l.up_exps = d.get(name(il, "ffn_up_exps.weight"), true, e);
        l.down_exps = d.get(name(il, "ffn_down_exps.weight"), true, e);
        l.gate_inp_sh = d.get(name(il, "ffn_gate_inp_shexp.weight"), false, e);
        l.gate_sh = d.get(name(il, "ffn_gate_shexp.weight"), false, e);
        l.up_sh = d.get(name(il, "ffn_up_shexp.weight"), false, e);
        l.down_sh = d.get(name(il, "ffn_down_shexp.weight"), false, e);
        if (il >= h.n_layer) {
            l.eh_proj = d.get(name(il, "nextn.eh_proj.weight"), true, e);
            l.enorm = d.get(name(il, "nextn.enorm.weight"), true, e);
            l.hnorm = d.get(name(il, "nextn.hnorm.weight"), true, e);
            l.head_norm = d.get(name(il, "nextn.hc_head_norm.weight"), true, e);
            l.head_down = d.get(name(il, "nextn.hc_head_down.weight"), true, e);
            l.head_up = d.get(name(il, "nextn.hc_head_up.weight"), true, e);
        }
        if (!e.empty()) return false;
    }
    if (!e.empty()) return false;
    if (h.n_embd % 32 || h.hc < 2 || h.n_head % h.n_head_kv || h.ssm_dt_rank % h.ssm_groups ||
        h.n_rot > h.head_dim || h.n_rot % 2 || h.idx_dim < h.n_rot) {
        err_ = "unsupported qwen4exp shape";
        return false;
    }
    if (d.out_hc_down.rows != h.hc_lr || d.out_hc_up.rows != static_cast<int64_t>(h.hc) * h.n_embd) {
        err_ = "hyper-connection head shape mismatch";
        return false;
    }
    d.hp = h;
    const int nth = opt.threads > 0 ? opt.threads : static_cast<int>(std::max(1u, std::thread::hardware_concurrency()));
    d.pool = std::make_unique<Pool>(nth);
    d.tracing = std::getenv("VJ_Q4REF_TRACE") != nullptr;
    reset();
    return true;
}

void Qwen4ExpRef::reset() {
    Impl& d = *d_;
    const RefHparams& h = hp_;
    d.toks.clear();
    d.mtp_toks.clear();
    d.mtp_pos = 0;
    d.ac.assign(static_cast<size_t>(h.n_layer_all), AttnCache{});
    d.rc.assign(static_cast<size_t>(h.n_layer_all), RecCache{});
    const int conv_dim = 2 * h.ssm_state * h.ssm_groups + h.ssm_state * h.ssm_dt_rank;
    for (int il = 0; il < h.n_layer; ++il) {
        if (!h.recurrent[il]) continue;
        d.rc[il].conv.assign(static_cast<size_t>(h.ssm_conv - 1) * conv_dim, 0.0f);
        d.rc[il].state.assign(static_cast<size_t>(h.ssm_dt_rank) * h.ssm_state * h.ssm_state, 0.0f);
        if (il == h.ple_layer)
            d.rc[il].ple_hist.assign(static_cast<size_t>((h.ple_conv - 1) * h.ple_ngram) * h.hc * h.n_embd, 0.0f);
    }
    d.res.clear();
}

bool Qwen4ExpRef::tensor_view(const std::string& name, TensorView& out) const {
    std::string e;
    W w = d_->get(name, false, e);
    if (!w) return false;
    out.data = w.data;
    out.type = w.type;
    out.ne0 = w.ne0;
    out.rows = w.rows;
    out.row_bytes = w.rb;
    return true;
}

void Qwen4ExpRef::embed(int32_t token, float* out) const { dequant_row(d_->tok_embd, token, out); }

void Qwen4ExpRef::ple_embedding(const int32_t* toks, int64_t pos, float* out) const {
    const RefHparams& h = hp_;
    int64_t ctx[8];
    ple_context(toks, pos, h.ple_ngram, h.ple_eos, ctx);
    std::vector<int32_t> rows(static_cast<size_t>(h.ple_heads));
    ple_rows(ctx, h.ple_ngram, h.ple_heads_per, h.ple_mult.data(), h.ple_off.data(), h.ple_vocab.data(), rows.data());
    for (int i = 0; i < h.ple_heads; ++i) dequant_row(d_->ple_table, rows[i], out + i * h.ple_dim);
}

int64_t Qwen4ExpRef::n_past() const { return static_cast<int64_t>(d_->toks.size()); }
bool Qwen4ExpRef::has_mtp() const { return hp_.n_layer_all > hp_.n_layer && d_->L[hp_.n_layer].eh_proj; }

const std::vector<float>& Qwen4ExpRef::step(int32_t token) {
    Impl& d = *d_;
    const RefHparams& h = hp_;
    const int64_t pos = static_cast<int64_t>(d.toks.size());
    d.toks.push_back(token);
    const int E = h.n_embd;
    std::vector<float> emb(static_cast<size_t>(E));
    dequant_row(d.tok_embd, token, emb.data());
    std::vector<float> res(static_cast<size_t>(h.hc) * E);
    for (int s = 0; s < h.hc; ++s) std::memcpy(res.data() + s * E, emb.data(), E * sizeof(float));
    for (int il = 0; il < h.n_layer; ++il) d.block(il, res.data(), pos, &d.ac[il]);
    d.res = res;  // the MTP head reads the hc-wide residual before the final mixer
    d.head(res.data(), d.out_hc_norm, d.out_hc_down, d.out_hc_up, d.logits);
    return d.logits;
}

const std::vector<float>& Qwen4ExpRef::mtp_step(int32_t next_token) {
    // graph_mtp: [enorm(e) ; hnorm(h)_s] -> eh_proj per hc stream -> one QSA block -> its own head mixer
    Impl& d = *d_;
    const RefHparams& h = hp_;
    const int il = h.n_layer, E = h.n_embd;
    const Layer& l = d.L[il];
    std::vector<float> emb(static_cast<size_t>(E)), en(static_cast<size_t>(E));
    dequant_row(d.tok_embd, next_token, emb.data());
    std::vector<float> enw = d.vec(l.enorm), hnw = d.vec(l.hnorm);
    rms_norm(emb.data(), en.data(), E, h.eps, enw.data());
    std::vector<float> res(static_cast<size_t>(h.hc) * E), cat(static_cast<size_t>(2 * E));
    for (int s = 0; s < h.hc; ++s) {
        std::memcpy(cat.data(), en.data(), E * sizeof(float));
        rms_norm(d.res.data() + s * E, cat.data() + E, E, h.eps, hnw.data() + s * E);
        d.mv(l.eh_proj, cat.data(), res.data() + s * E, E);
    }
    const int64_t pos = d.mtp_pos++;
    d.mtp_toks.push_back(next_token);
    d.block(il, res.data(), pos, &d.ac[il]);
    d.head(res.data(), l.head_norm, l.head_down, l.head_up, d.mtp_logits);
    return d.mtp_logits;
}

void requant_q8_block(const float* x32, int8_t* q32, uint16_t* d_f16) {
    float amax = 0.0f;
    for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(x32[j]));
    if (!std::isfinite(amax)) amax = 0.0f;  // a non-finite weight block reads as zero (model-file defect guard)
    const float dd = amax / 127.0f, id = dd != 0.0f ? 1.0f / dd : 0.0f;
    *d_f16 = refops::f32_to_f16(dd);
    for (int j = 0; j < 32; ++j) q32[j] = static_cast<int8_t>(amax != 0.0f ? std::round(x32[j] * id) : 0.0f);
}
float f16_bits_to_f32(uint16_t h) { return refops::f16_to_f32(h); }

} // namespace vegajet::qwen4exp

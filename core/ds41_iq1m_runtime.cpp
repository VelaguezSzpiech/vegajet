// SPDX-License-Identifier: AGPL-3.0-only
#include "core/ds41_iq1m_runtime.hpp"
#include "core/offload/ram_cache.hpp"
#include "core/quant_repacker.hpp"
#include "core/vj_rope_complex_yarn.hpp"
#define VJ_DS41_CSA_CPU_EMU 1
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunknown-pragmas"
#endif
#include "ops/kernels/vj_ds41_csa_common.hpp"
#include "core/ds41_iq1m_query.hpp"
#include "core/ds41_iq1m_streams.hpp"
#include "core/ds41_iq1m_screen.hpp"
#include "core/ds41_iq1m_handoff.hpp"
#include <cstdlib>
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic pop
#endif
#include "ops/kernels/vj_ds41_engram_math.hpp"
#include "ops/kernels/vj_ds41_hc_math.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <numeric>
#include <unordered_map>

namespace vegajet::ds41_iq1m {
namespace {

bool set_err(std::string* err, const std::string& msg) {
    if (err) *err = msg;
    return false;
}

float clamped_swiglu(float g, float u, float c) {
    if (c > 0.0f) {
        g = std::min(c, g); // 1214: the gate is limited from above only
        u = std::min(c, std::max(-c, u));
    }
    return (g / (1.0f + std::exp(-g))) * u;
}

void rms_norm(const float* x, const float* w, uint32_t n, float eps, float* out) {
    double ss = 0.0;
    for (uint32_t i = 0; i < n; ++i) ss += double(x[i]) * x[i];
    const float inv = 1.0f / std::sqrt(static_cast<float>(ss / n) + eps);
    if (w) {
        for (uint32_t i = 0; i < n; ++i) out[i] = x[i] * inv * w[i];
    } else {
        for (uint32_t i = 0; i < n; ++i) out[i] = x[i] * inv;
    }
}

float sqrtsoftplus(float z) {
    const float sp = (z > 20.0f) ? z : std::log1pf(std::exp(z));
    return std::sqrt(sp);
}

// Adjacent-pair complex RoPE on the tail `rope_dim` dimensions of `vec[dim]`, sign = +1 (fwd) or -1 (inv).
void apply_rope_tail(float* vec, uint32_t dim, uint32_t rope_dim, uint32_t pos,
                     const std::vector<float>& inv_freq, float sign) {
    if (rope_dim == 0 || rope_dim > dim || inv_freq.size() < rope_dim / 2) return;
    float* tail = vec + (dim - rope_dim);
    const uint32_t half = rope_dim / 2;
    for (uint32_t i = 0; i < half; ++i) {
        const float ang = static_cast<float>(pos) * inv_freq[i] * sign;
        const float s = std::sin(ang);
        const float c = std::cos(ang);
        const float x0 = tail[2u * i];
        const float x1 = tail[2u * i + 1u];
        tail[2u * i]      = x0 * c - x1 * s;
        tail[2u * i + 1u] = x0 * s + x1 * c;
    }
}

// Exact 528 B (at D=512) FP8 window row encode/decode via vj_ds41_csa_common.hpp (E4M3 + UE8M0).
void encode_fp8_window_row(const float* src, uint32_t dim, uint8_t* dst) {
    vj_csa::window_encode_row(src, dst, dim);
}

void decode_fp8_window_row(const uint8_t* src, uint32_t dim, float* dst) {
    for (uint32_t d = 0; d < dim; ++d) dst[d] = vj_csa::decode_window_elem(src, d, dim);
}

void decode_cmp_fp4_row(const uint8_t* src, uint32_t dim, float* dst) {
    for (uint32_t d = 0; d < dim; ++d) dst[d] = vj_csa::decode_cmp_elem(src, d, dim);
}

void decode_ikey_mx4_row(const uint8_t* src, uint32_t dim, float* dst) {
    for (uint32_t d = 0; d < dim; ++d) dst[d] = vj_csa::decode_ikey_mx4_elem(src, d, dim);
}

int32_t last_le_u32(const std::vector<uint32_t>& v, uint32_t id) {
    int32_t best = -1;
    for (uint32_t x : v) {
        if (x <= id && static_cast<int32_t>(x) > best) best = static_cast<int32_t>(x);
    }
    return best;
}

void hc_pre_collapse(const float* hc, const float pre[4], uint32_t dim, float* out) {
    for (uint32_t d = 0; d < dim; ++d) {
        out[d] = pre[0] * hc[d] + pre[1] * hc[dim + d] +
                 pre[2] * hc[2u * dim + d] + pre[3] * hc[3u * dim + d];
    }
}

void hc_post_update(const float* f, float* hc, const float post[4], const float comb[16], uint32_t dim) {
    for (uint32_t d = 0; d < dim; ++d) {
        const float r0 = hc[d], r1 = hc[dim + d], r2 = hc[2u * dim + d], r3 = hc[3u * dim + d];
        const float fv = f[d];
        for (uint32_t k = 0; k < 4u; ++k) {
            hc[k * dim + d] = post[k] * fv +
                              (comb[0 * 4 + k] * r0 + comb[1 * 4 + k] * r1 +
                               comb[2 * 4 + k] * r2 + comb[3 * 4 + k] * r3);
        }
    }
}

void quantize_q8_32_cpu(const float* x, uint32_t k, std::vector<int8_t>& q, std::vector<float>& s) {
    q.resize(k);
    s.resize(k / 32);
    for (uint32_t sb = 0; sb < k / 32; ++sb) {
        float amax = 0.0f;
        for (uint32_t j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(x[sb * 32 + j]));
        const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        s[sb] = amax * (1.0f / 127.0f);
        for (uint32_t j = 0; j < 32; ++j) {
            float qf = std::min(127.0f, std::max(-127.0f, std::rintf(x[sb * 32 + j] * inv)));
            q[sb * 32 + j] = static_cast<int8_t>(static_cast<int>(qf));
        }
    }
}

// Reconstruct Q8_32 dequantized activation vector (matches our DP4A kernel's exact effective activation!).
void dequant_q8_32_act(const float* x, uint32_t k, bool exact_fp32, std::vector<float>& out) {
    out.resize(k);
    if (exact_fp32 || (k % 32) != 0) {
        std::memcpy(out.data(), x, k * sizeof(float));
        return;
    }
    std::vector<int8_t> q;
    std::vector<float> s;
    quantize_q8_32_cpu(x, k, q, s);
    for (uint32_t i = 0; i < k; ++i) out[i] = s[i >> 5] * static_cast<float>(q[i]);
}

// RAII guard enforcing vegajet::ram::Tier's release() contract: every fetched lease is waited
// (if not already waited) and released exactly once, even on error paths!
struct LeaseBundle {
    struct Item {
        ram::Lease lease{};
        bool waited = false;
        bool failed = false;
    };
    ram::Tier& tier;
    std::vector<Item> items;
    bool quarantine=false;

    explicit LeaseBundle(ram::Tier& t) : tier(t) {}
    LeaseBundle(const LeaseBundle&) = delete;
    ~LeaseBundle() { release_all(); }

    ram::Result fetch(ram::Key k, uint32_t rank, size_t& out_idx) {
        ram::Lease l{};
        const ram::Result r = tier.fetch(k, l, rank);
        if (r == ram::Result::ok) {
            out_idx = items.size();
            items.push_back(Item{l, false, false});
        }
        return r;
    }

    bool wait_index(size_t idx) {
        Item& it = items[idx];
        if (!it.waited) {
            const ram::Result r = tier.wait(it.lease);
            it.waited = true;
            it.failed = (r != ram::Result::ok);
        }
        return !it.failed;
    }

    void release_all() {
        for (auto& it : items) {
            if (!it.waited) {
                (void)tier.wait(it.lease);
                it.waited = true;
            }
            // Never recycle a slot behind a reader whose completion is unknown.
            if (!quarantine) (void)tier.release(it.lease);
        }
        items.clear();
    }
};

} // namespace

// =================================================================================================
// CpuTp3Backend
// =================================================================================================
uint64_t CpuTp3Backend::upload_dense(uint32_t /*rank*/, const void* src, size_t bytes) {
    arena_.emplace_back(static_cast<const uint8_t*>(src), static_cast<const uint8_t*>(src) + bytes);
    return reinterpret_cast<uint64_t>(arena_.back().data());
}

void* CpuTp3Backend::upload_resident_expert(uint32_t /*rank*/, const void* src, size_t bytes) {
    arena_.emplace_back(static_cast<const uint8_t*>(src), static_cast<const uint8_t*>(src) + bytes);
    return arena_.back().data();
}

void* CpuTp3Backend::alloc_cold_host(size_t bytes) {
    arena_.emplace_back(bytes, 0);
    return arena_.back().data();
}

bool CpuTp3Backend::run_routed_m1(uint32_t /*rank*/, uint32_t /*layer*/, const LayerPlan& lp,
                                  const float* x_in,
                                  const std::vector<ds41_iq1m_abi::IqSlotDesc>& slots,
                                  bool add_to_out, float* y_out) {
    const uint32_t H = lp.hidden;
    if (!H || !x_in || !y_out) return false;
    if (!add_to_out) std::memset(y_out, 0, H * sizeof(float));
    if (slots.empty()) return true;

    const auto& reg = quant::DecoderRegistry::instance();
    const uint64_t g_rb = ggml_row_bytes(lp.gate_type, H);
    const uint64_t u_rb = ggml_row_bytes(lp.up_type, H);
    std::vector<float> x_eff, w_h(H);
    dequant_q8_32_act(x_in, H, exact_fp32_act_, x_eff);

    for (const auto& sd : slots) {
        const auto* wg = reinterpret_cast<const uint8_t*>(sd.gate_ptr);
        const auto* wu = reinterpret_cast<const uint8_t*>(sd.up_ptr);
        const auto* wd = reinterpret_cast<const uint8_t*>(sd.down_ptr);
        const uint32_t inter = sd.inter;
        const uint64_t d_rb = ggml_row_bytes(lp.down_type, inter);
        if (!wg || !wu || !wd || !d_rb) return false;

        std::vector<float> ea(inter), ea_eff, w_d(inter);
        for (uint32_t r = 0; r < inter; ++r) {
            reg.decode_row_f32(static_cast<quant::DiskQuantType>(lp.gate_type), wg + r * g_rb, w_h.data(), H);
            float g = 0.0f;
            for (uint32_t k = 0; k < H; ++k) g = std::fmaf(w_h[k], x_eff[k], g);
            reg.decode_row_f32(static_cast<quant::DiskQuantType>(lp.up_type), wu + r * u_rb, w_h.data(), H);
            float u = 0.0f;
            for (uint32_t k = 0; k < H; ++k) u = std::fmaf(w_h[k], x_eff[k], u);
            ea[r] = clamped_swiglu(g, u, lp.swiglu_clamp_exp);
        }
        dequant_q8_32_act(ea.data(), inter, exact_fp32_act_, ea_eff);
        for (uint32_t r = 0; r < H; ++r) {
            reg.decode_row_f32(static_cast<quant::DiskQuantType>(lp.down_type), wd + r * d_rb, w_d.data(), inter);
            float d = 0.0f;
            for (uint32_t k = 0; k < inter; ++k) d = std::fmaf(w_d[k], ea_eff[k], d);
            y_out[r] = std::fmaf(sd.weight, d, y_out[r]);
        }
    }
    return true;
}

bool CpuTp3Backend::run_routed_batch(uint32_t /*rank*/, uint32_t /*layer*/, const LayerPlan& lp,
                                     uint32_t m_tokens, const float* x_in,
                                     const std::vector<ds41_iq1m_abi::IqBatchTask>& tasks,
                                     bool add_to_out, float* y_out) {
    const uint32_t H = lp.hidden;
    if (!H || !m_tokens || !x_in || !y_out) return false;
    if (!add_to_out) std::memset(y_out, 0, size_t(m_tokens) * H * sizeof(float));
    if (tasks.empty()) return true;

    const auto& reg = quant::DecoderRegistry::instance();
    const uint64_t g_rb = ggml_row_bytes(lp.gate_type, H);
    const uint64_t u_rb = ggml_row_bytes(lp.up_type, H);
    std::vector<std::vector<float>> x_eff(m_tokens);
    for (uint32_t t = 0; t < m_tokens; ++t) {
        dequant_q8_32_act(x_in + size_t(t) * H, H, exact_fp32_act_, x_eff[t]);
    }

    std::vector<float> w_h(H);
    for (const auto& tk : tasks) {
        const auto* wg = reinterpret_cast<const uint8_t*>(tk.gate_ptr);
        const auto* wu = reinterpret_cast<const uint8_t*>(tk.up_ptr);
        const auto* wd = reinterpret_cast<const uint8_t*>(tk.down_ptr);
        const uint32_t inter = tk.inter;
        const uint64_t d_rb = ggml_row_bytes(lp.down_type, inter);
        if (!wg || !wu || !wd || !d_rb || tk.m_rows == 0 || tk.m_rows > ds41_iq1m_abi::kMaxBatchM) return false;

        // Weight reuse: decode each gate/up row ONCE and dot against all tk.m_rows tokens!
        std::vector<std::vector<float>> ea(tk.m_rows, std::vector<float>(inter, 0.0f));
        for (uint32_t r = 0; r < inter; ++r) {
            reg.decode_row_f32(static_cast<quant::DiskQuantType>(lp.gate_type), wg + r * g_rb, w_h.data(), H);
            float g_vals[ds41_iq1m_abi::kMaxBatchM] = {};
            for (uint32_t m = 0; m < tk.m_rows; ++m) {
                const auto& xv = x_eff[tk.act_row[m]];
                float g = 0.0f;
                for (uint32_t k = 0; k < H; ++k) g = std::fmaf(w_h[k], xv[k], g);
                g_vals[m] = g;
            }
            reg.decode_row_f32(static_cast<quant::DiskQuantType>(lp.up_type), wu + r * u_rb, w_h.data(), H);
            for (uint32_t m = 0; m < tk.m_rows; ++m) {
                const auto& xv = x_eff[tk.act_row[m]];
                float u = 0.0f;
                for (uint32_t k = 0; k < H; ++k) u = std::fmaf(w_h[k], xv[k], u);
                ea[m][r] = clamped_swiglu(g_vals[m], u, lp.swiglu_clamp_exp);
            }
        }
        std::vector<std::vector<float>> ea_eff(tk.m_rows);
        for (uint32_t m = 0; m < tk.m_rows; ++m) {
            dequant_q8_32_act(ea[m].data(), inter, exact_fp32_act_, ea_eff[m]);
        }
        std::vector<float> w_d(inter);
        for (uint32_t r = 0; r < H; ++r) {
            reg.decode_row_f32(static_cast<quant::DiskQuantType>(lp.down_type), wd + r * d_rb, w_d.data(), inter);
            for (uint32_t m = 0; m < tk.m_rows; ++m) {
                const auto& ev = ea_eff[m];
                float d = 0.0f;
                for (uint32_t k = 0; k < inter; ++k) d = std::fmaf(w_d[k], ev[k], d);
                float* yt = y_out + size_t(tk.act_row[m]) * H;
                yt[r] = std::fmaf(tk.weight[m], d, yt[r]);
            }
        }
    }
    return true;
}

bool CpuTp3Backend::run_dense_gemv(uint32_t /*rank*/, uint32_t ggml_type,
                                   uint64_t w_handle, uint32_t rows, uint32_t cols,
                                   uint32_t m_tokens, const float* x_in,
                                   bool add_to_out, float* y_out) {
    const auto* w = reinterpret_cast<const uint8_t*>(w_handle);
    if (!w || !x_in || !y_out) return false;
    const auto& reg = quant::DecoderRegistry::instance();
    const uint64_t rb = ggml_row_bytes(ggml_type, cols);
    if (!rb) return false;
    const bool is_quant_act = (ggml_type == static_cast<uint32_t>(GgmlType::Q5_K) ||
                               ggml_type == static_cast<uint32_t>(GgmlType::Q8_0));
    std::vector<float> wrow(cols);
    std::vector<float> x_eff;
    for (uint32_t tok = 0; tok < m_tokens; ++tok) {
        dequant_q8_32_act(x_in + size_t(tok) * cols, cols, exact_fp32_act_ || !is_quant_act, x_eff);
        float* yt = y_out + size_t(tok) * rows;
        for (uint32_t r = 0; r < rows; ++r) {
            if (!reg.decode_row_f32(static_cast<quant::DiskQuantType>(ggml_type), w + r * rb, wrow.data(), cols))
                return false;
            float acc = 0.0f;
            for (uint32_t c = 0; c < cols; ++c) acc = std::fmaf(wrow[c], x_eff[c], acc);
            yt[r] = add_to_out ? (yt[r] + acc) : acc;
        }
    }
    return true;
}

bool CpuTp3Backend::run_shared_expert(uint32_t /*rank*/,
                                      uint64_t gate_handle, uint64_t up_handle, uint64_t down_handle,
                                      uint32_t inter_slice, uint32_t hidden,
                                      float clamp, uint32_t m_tokens,
                                      const float* x_in, bool add_to_out, float* y_out) {
    const auto* wg = reinterpret_cast<const uint8_t*>(gate_handle);
    const auto* wu = reinterpret_cast<const uint8_t*>(up_handle);
    const auto* wd = reinterpret_cast<const uint8_t*>(down_handle);
    const auto& reg = quant::DecoderRegistry::instance();
    const uint64_t gu_rb = ggml_row_bytes(static_cast<uint32_t>(GgmlType::Q5_K), hidden);
    const uint64_t dn_rb = ggml_row_bytes(static_cast<uint32_t>(GgmlType::Q5_K), inter_slice);
    std::vector<float> wg_row(hidden), wu_row(hidden), wd_row(inter_slice);
    std::vector<float> x_eff, ea(inter_slice), ea_eff;

    for (uint32_t tok = 0; tok < m_tokens; ++tok) {
        dequant_q8_32_act(x_in + size_t(tok) * hidden, hidden, exact_fp32_act_, x_eff);
        for (uint32_t r = 0; r < inter_slice; ++r) {
            reg.decode_row_f32(GgmlType::Q5_K, wg + r * gu_rb, wg_row.data(), hidden);
            reg.decode_row_f32(GgmlType::Q5_K, wu + r * gu_rb, wu_row.data(), hidden);
            float g = 0.0f, u = 0.0f;
            for (uint32_t k = 0; k < hidden; ++k) {
                g = std::fmaf(wg_row[k], x_eff[k], g);
                u = std::fmaf(wu_row[k], x_eff[k], u);
            }
            ea[r] = clamped_swiglu(g, u, clamp);
        }
        dequant_q8_32_act(ea.data(), inter_slice, exact_fp32_act_, ea_eff);
        float* yt = y_out + size_t(tok) * hidden;
        for (uint32_t r = 0; r < hidden; ++r) {
            reg.decode_row_f32(GgmlType::Q5_K, wd + r * dn_rb, wd_row.data(), inter_slice);
            float acc = 0.0f;
            for (uint32_t k = 0; k < inter_slice; ++k) acc = std::fmaf(wd_row[k], ea_eff[k], acc);
            yt[r] = add_to_out ? (yt[r] + acc) : acc;
        }
    }
    return true;
}

// =================================================================================================
// Ds41Iq1mEngine
// =================================================================================================
Ds41Iq1mEngine::Ds41Iq1mEngine(ComputeBackend& backend, ram::Tier& tier)
    : backend_(backend), tier_(tier) {}

bool Ds41Iq1mEngine::load(const GgufShardSet& shards, const Ds41Iq1mPlan& plan, std::string* err) {
    plan_ = plan;
    const ModelMeta& m = plan_.meta;
    routes_ = std::make_unique<ram::Routes>(m.n_layers, m.n_experts);
    layer_h_.assign(m.n_layers, LayerHandles{});

    // 1. CPU-RAM embedding table (0 bytes on GPUs!)
    if (const GgufTensorInfo* te = shards.find_tensor("token_embd.weight")) {
        embd_type_ = te->type;
        if (plan_.meta.vocab_size == 0 && te->n_dims >= 2)
            plan_.meta.vocab_size = static_cast<uint32_t>(te->ne[1]);
        if (!shards.stream_dense_slice("token_embd.weight", 0, cpu_embd_, nullptr, err)) return false;
    }

    // 2. Output LM head (RowSplitEven across 3 ranks) and output_norm
    if (const GgufTensorInfo* to = shards.find_tensor("output.weight")) {
        output_type_ = to->type;
        for (uint32_t r = 0; r < kTpWorld; ++r) {
            std::vector<uint8_t> buf;
            DenseSlice sl{};
            if (!shards.stream_dense_slice("output.weight", r, buf, &sl, err)) return false;
            output_w_[r] = backend_.upload_dense(r, buf.data(), buf.size());
            output_rows_[r] = static_cast<uint32_t>(sl.count_elems);
            output_row_off_[r] = static_cast<uint32_t>(sl.offset_elems);
        }
    }
    if (const GgufTensorInfo* ton = shards.find_tensor("output_norm.weight")) {
        output_norm_.resize(m.hidden);
        if (!shards.pread_tensor_range(*ton, 0, m.hidden * sizeof(float), output_norm_.data(), err)) return false;
    }

    // 3. Per-layer dense weights (shared experts split 3/3/3, router BF16, ffn_norm) + routed experts!
    for (uint32_t L = 0; L < m.n_layers; ++L) {
        const std::string p = "blk." + std::to_string(L) + ".";
        LayerHandles& lh = layer_h_[L];

        if (shards.find_tensor(p + "ffn_gate_shexp.weight") &&
            shards.find_tensor(p + "ffn_up_shexp.weight") &&
            shards.find_tensor(p + "ffn_down_shexp.weight")) {
            lh.has_shexp = true;
            for (uint32_t r = 0; r < kTpWorld; ++r) {
                std::vector<uint8_t> bg, bu, bd;
                DenseSlice sg{}, su{}, sd{};
                if (!shards.stream_dense_slice(p + "ffn_gate_shexp.weight", r, bg, &sg, err) ||
                    !shards.stream_dense_slice(p + "ffn_up_shexp.weight", r, bu, &su, err) ||
                    !shards.stream_dense_slice(p + "ffn_down_shexp.weight", r, bd, &sd, err))
                    return false;
                lh.shexp_gate[r] = backend_.upload_dense(r, bg.data(), bg.size());
                lh.shexp_up[r] = backend_.upload_dense(r, bu.data(), bu.size());
                lh.shexp_down[r] = backend_.upload_dense(r, bd.data(), bd.size());
                lh.shexp_inter[r] = static_cast<uint32_t>(sg.count_elems);
            }
        }

        if (const GgufTensorInfo* tr = shards.find_tensor(p + "ffn_gate_inp.weight")) {
            std::vector<uint8_t> rb(static_cast<size_t>(tr->n_bytes()));
            if (!shards.pread_tensor_range(*tr, 0, rb.size(), rb.data(), err)) return false;
            lh.router_w = backend_.upload_dense(0, rb.data(), rb.size());
            lh.has_router = true;
        }
        if (const GgufTensorInfo* tb = shards.find_tensor(p + "exp_probs_b.bias")) {
            lh.router_bias.resize(m.n_experts);
            if (!shards.pread_tensor_range(*tb, 0, m.n_experts * sizeof(float), lh.router_bias.data(), err)) return false;
        }
        if (const GgufTensorInfo* tn = shards.find_tensor(p + "ffn_norm.weight")) {
            lh.ffn_norm.resize(m.hidden);
            if (!shards.pread_tensor_range(*tn, 0, m.hidden * sizeof(float), lh.ffn_norm.data(), err)) return false;
        }

        // 4-stream mHC Sinkhorn weights (optional: enabled automatically when present in GGUF)
        auto load_f32_vec = [&](const std::string& tname, std::vector<float>& dst) -> bool {
            const GgufTensorInfo* ti = shards.find_tensor(tname);
            if (!ti) return false;
            dst.resize(static_cast<size_t>(ti->n_elems()));
            return shards.pread_tensor_range(*ti, 0, dst.size() * sizeof(float), dst.data(), err);
        };
        if (shards.find_tensor(p + "hc_attn_fn.weight") &&
            shards.find_tensor(p + "hc_attn_scale.weight") &&
            shards.find_tensor(p + "hc_attn_base.weight")) {
            if (!load_f32_vec(p + "hc_attn_fn.weight", lh.hc_attn_fn) ||
                !load_f32_vec(p + "hc_attn_scale.weight", lh.hc_attn_scale) ||
                !load_f32_vec(p + "hc_attn_base.weight", lh.hc_attn_base))
                return false;
            lh.has_hc_attn = true;
            has_mhc_ = true;
        }
        if (shards.find_tensor(p + "hc_ffn_fn.weight") &&
            shards.find_tensor(p + "hc_ffn_scale.weight") &&
            shards.find_tensor(p + "hc_ffn_base.weight")) {
            if (!load_f32_vec(p + "hc_ffn_fn.weight", lh.hc_ffn_fn) ||
                !load_f32_vec(p + "hc_ffn_scale.weight", lh.hc_ffn_scale) ||
                !load_f32_vec(p + "hc_ffn_base.weight", lh.hc_ffn_base))
                return false;
            lh.has_hc_ffn = true;
            has_mhc_ = true;
        }

        // MLA Attention weights (TP3 GroupSplit323 across 3 ranks; enabled automatically when present)
        if (const GgufTensorInfo* tqa = shards.find_tensor(p + "attn_q_a.weight")) {
            const GgufTensorInfo* tkv = shards.find_tensor(p + "attn_kv.weight");
            const GgufTensorInfo* tqb = shards.find_tensor(p + "attn_q_b.weight");
            const GgufTensorInfo* toa = shards.find_tensor(p + "attn_output_a.weight");
            const GgufTensorInfo* tob = shards.find_tensor(p + "attn_output_b.weight");
            if (tkv && tqb && toa && tob) {
                load_f32_vec(p + "attn_norm.weight", lh.attn_norm);
                load_f32_vec(p + "attn_q_a_norm.weight", lh.attn_q_a_norm);
                load_f32_vec(p + "attn_kv_a_norm.weight", lh.attn_kv_a_norm);
                load_f32_vec(p + "attn_sinks.weight", lh.attn_sinks);

                lh.attn_q_a_type = tqa->type;
                lh.attn_kv_type = tkv->type;
                lh.attn_q_b_type = tqb->type;
                lh.attn_o_a_type = toa->type;
                lh.attn_o_b_type = tob->type;

                std::vector<uint8_t> bqa, bkv;
                if (!shards.stream_dense_slice(p + "attn_q_a.weight", 0, bqa, nullptr, err) ||
                    !shards.stream_dense_slice(p + "attn_kv.weight", 0, bkv, nullptr, err))
                    return false;
                lh.attn_q_a = backend_.upload_dense(0, bqa.data(), bqa.size());
                lh.attn_kv = backend_.upload_dense(0, bkv.data(), bkv.size());

                const uint32_t og = m.o_groups ? m.o_groups : 8u;
                const uint32_t g_split[3] = {
                    (og == 8u) ? 3u : (og + 2u) / 3u,
                    (og == 8u) ? 2u : (og + 1u) / 3u,
                    (og == 8u) ? 3u : og / 3u
                };
                uint32_t goff = 0;
                for (uint32_t r = 0; r < kTpWorld; ++r) {
                    lh.attn_groups[r] = g_split[r];
                    lh.attn_group_off[r] = goff;
                    goff += g_split[r];
                    std::vector<uint8_t> bqb, boa, bob;
                    if (!shards.stream_dense_slice(p + "attn_q_b.weight", r, bqb, nullptr, err) ||
                        !shards.stream_dense_slice(p + "attn_output_a.weight", r, boa, nullptr, err) ||
                        !shards.stream_dense_slice(p + "attn_output_b.weight", r, bob, nullptr, err))
                        return false;
                    lh.attn_q_b[r] = backend_.upload_dense(r, bqb.data(), bqb.size());
                    lh.attn_o_a[r] = backend_.upload_dense(r, boa.data(), boa.size());
                    lh.attn_o_b[r] = backend_.upload_dense(r, bob.data(), bob.size());
                }
                const uint32_t win = m.sliding_window ? m.sliding_window : 128u;
                const uint32_t kd = m.key_len ? m.key_len : 512u;
                lh.win_kv.assign(size_t(win) * (kd + kd / 32u), 0);
                lh.has_attn = true;
            }
        }

        // Full-1M CSA Compressor weights (kv_source_layers: {2, 8, 14, 20})
        if (const GgufTensorInfo* tckv = shards.find_tensor(p + "attn_compressor_kv.weight")) {
            std::vector<uint8_t> bckv;
            if (!shards.stream_dense_slice(p + "attn_compressor_kv.weight", 0, bckv, nullptr, err)) return false;
            lh.comp_kv_w = backend_.upload_dense(0, bckv.data(), bckv.size());
            lh.comp_kv_type = tckv->type;
            load_f32_vec(p + "attn_compressor_norm.weight", lh.comp_norm);
            lh.has_comp = true;
            if (const GgufTensorInfo* tcg = shards.find_tensor(p + "attn_compressor_gate.weight")) {
                std::vector<uint8_t> bcg;
                if (!shards.stream_dense_slice(p + "attn_compressor_gate.weight", 0, bcg, nullptr, err)) return false;
                lh.comp_gate_w = backend_.upload_dense(0, bcg.data(), bcg.size());
                lh.comp_gate_type = tcg->type;
                lh.has_comp_gate = true;
            }
        }
        // Indexer Key weights (kv_source_layers: {2, 8, 14, 20})
        if (const GgufTensorInfo* tik = shards.find_tensor(p + "indexer.attn_k.weight")) {
            std::vector<uint8_t> bik;
            if (!shards.stream_dense_slice(p + "indexer.attn_k.weight", 0, bik, nullptr, err)) return false;
            lh.idx_k_w = backend_.upload_dense(0, bik.data(), bik.size());
            lh.idx_k_type = tik->type;
            load_f32_vec(p + "indexer.k_norm.weight", lh.idx_k_norm);
            lh.has_idx_k = true;
        }
        // Indexer Query & Projection weights (idx_source_layers: {2, 8, 14, 20, 24, 28, 32, 36})
        if (const GgufTensorInfo* tiqb = shards.find_tensor(p + "indexer.attn_q_b.weight")) {
            if (const GgufTensorInfo* tip = shards.find_tensor(p + "indexer.proj.weight")) {
                std::vector<uint8_t> biqb, bip;
                if (!shards.stream_dense_slice(p + "indexer.attn_q_b.weight", 0, biqb, nullptr, err) ||
                    !shards.stream_dense_slice(p + "indexer.proj.weight", 0, bip, nullptr, err))
                    return false;
                lh.idx_q_b_w = backend_.upload_dense(0, biqb.data(), biqb.size());
                lh.idx_proj_w = backend_.upload_dense(0, bip.data(), bip.size());
                lh.idx_q_b_type = tiqb->type;
                lh.idx_proj_type = tip->type;
                lh.has_idx_q = true;
            }
        }
        // 1214 Engram weights (ple_layers: {1, 14}): engram_kv Q5_K ColSplitEven + engram_gate F32 [4][hidden]
        if (const GgufTensorInfo* tekv = shards.find_tensor(p + "engram_kv.weight")) {
            if (shards.find_tensor(p + "engram_gate.weight")) {
                if (!load_f32_vec(p + "engram_gate.weight", lh.engram_gate)) return false;
                lh.engram_kv_type = tekv->type;
                for (uint32_t r = 0; r < kTpWorld; ++r) {
                    std::vector<uint8_t> bekv;
                    DenseSlice sl{};
                    if (!shards.stream_dense_slice(p + "engram_kv.weight", r, bekv, &sl, err)) return false;
                    lh.engram_kv[r] = backend_.upload_dense(r, bekv.data(), bekv.size());
                    lh.engram_col_off[r] = static_cast<uint32_t>(sl.offset_elems);
                    lh.engram_col_len[r] = static_cast<uint32_t>(sl.count_elems);
                }
                lh.has_engram = true;
            }
        }

        // Stream routed experts directly into VRAM (resident 3/3/3) or pinned RAM (cold 4/2/3 & 3/2/4)
        // and register every shard in vegajet::ram::Tier!
        const LayerPlan& lp = plan_.layers[L];
        std::vector<uint8_t> stage;
        for (uint32_t e = 0; e < m.n_experts; ++e) {
            const bool res = plan_.is_resident(L, e);
            for (uint32_t r = 0; r < kTpWorld; ++r) {
                const uint64_t expected_bytes = res ? lp.resident_shard_bytes[r]
                                                    : ((e & 1u) ? lp.cold_odd_shard_bytes[r] : lp.cold_even_shard_bytes[r]);
                if (res) {
                    stage.resize(static_cast<size_t>(expected_bytes));
                    ExpertBlobLayout lay{};
                    if (!shards.stream_expert_blob(L, e, r, true, stage.data(), stage.size(), &lay, err))
                        return false;
                    void* dev_ptr = backend_.upload_resident_expert(r, stage.data(), static_cast<size_t>(lay.total_bytes));
                    if (!dev_ptr) return set_err(err, "upload_resident_expert failed");
                    if (register_expert_blob(tier_, L, e, r, dev_ptr, static_cast<size_t>(lay.total_bytes), true) != ram::Result::ok)
                        return set_err(err, "ram::Tier::add failed for resident expert");
                } else {
                    void* host_ptr = backend_.alloc_cold_host(static_cast<size_t>(expected_bytes));
                    if (!host_ptr) return set_err(err, "alloc_cold_host failed");
                    ExpertBlobLayout lay{};
                    if (!shards.stream_expert_blob(L, e, r, false, host_ptr, static_cast<size_t>(expected_bytes), &lay, err))
                        return false;
                    if (register_expert_blob(tier_, L, e, r, host_ptr, static_cast<size_t>(lay.total_bytes), false) != ram::Result::ok)
                        return set_err(err, "ram::Tier::add failed for cold expert");
                }
            }
        }
    }

    init_rope_and_csa_topology();
    loaded_ = true;
    reset_sequence();
    return true;
}

void Ds41Iq1mEngine::init_rope_and_csa_topology() {
    const ModelMeta& m = plan_.meta;
    const uint32_t rdim = m.rope_dim ? m.rope_dim : 64u;
    const uint32_t kd = m.key_len ? m.key_len : 512u;
    const uint32_t topk = m.idx_top_k ? m.idx_top_k : 512u;

    // Exact 1214 RoPE tables via core/vj_rope_complex_yarn.hpp:
    //   ratio == 0 layers: theta = 10000, NO YaRN (original_seq_len = 0)
    //   ratio >  0 layers: theta = 160000 + YaRN (original_seq_len = 65536, factor = 16, beta = 32/1)
    ds41::RopeParams sp{};
    sp.dim = static_cast<int>(rdim);
    sp.base = static_cast<float>(m.rope_freq_base > 0.0 ? m.rope_freq_base : 10000.0);
    sp.original_seq_len = 0;
    sliding_inv_freq_ = ds41::inv_freq(sp);

    ds41::RopeParams cp{};
    cp.dim = static_cast<int>(rdim);
    cp.base = static_cast<float>(m.compress_rope_base > 0.0 ? m.compress_rope_base : 160000.0);
    cp.original_seq_len = static_cast<int>(m.rope_orig_ctx > 0 ? m.rope_orig_ctx : 65536);
    cp.factor = static_cast<float>(m.rope_factor > 0.0 ? m.rope_factor : 16.0);
    cp.beta_fast = static_cast<int>(m.yarn_beta_fast > 0.0 ? m.yarn_beta_fast : 32.0);
    cp.beta_slow = static_cast<int>(m.yarn_beta_slow > 0.0 ? m.yarn_beta_slow : 1.0);
    compressed_inv_freq_ = ds41::inv_freq(cp);

    for (uint32_t L = 0; L < layer_h_.size(); ++L) {
        LayerHandles& lh = layer_h_[L];
        const int64_t r64 = (L < m.compress_ratios.size()) ? m.compress_ratios[L] : 0;
        lh.compress_ratio = (r64 > 0) ? static_cast<uint32_t>(r64) : 0u;
        lh.kv_source_layer = (lh.compress_ratio > 0 && !m.kv_source_layers.empty())
                                 ? last_le_u32(m.kv_source_layers, L) : -1;
        lh.sel_source_layer = (lh.compress_ratio > 0 && !m.idx_source_layers.empty())
                                  ? last_le_u32(m.idx_source_layers, L) : -1;
        if (lh.has_comp && lh.compress_ratio > 0) {
            lh.pool_val.assign(size_t(lh.compress_ratio) * kd, 0.0f);
            lh.pool_gate.assign(size_t(lh.compress_ratio) * kd, 0.0f);
        }
        if (lh.has_idx_q) {
            lh.sel_indices.assign(topk, -1);
        }
    }
}

bool Ds41Iq1mEngine::adopt_preloaded(AdoptedImage img, const GgufShardSet* small_f32_shards, std::string* err) {
    plan_ = std::move(img.plan);
    const ModelMeta& m = plan_.meta;
    if (m.n_layers == 0 || m.hidden == 0 || plan_.layers.size() != m.n_layers)
        return set_err(err, "adopt_preloaded: invalid plan metadata");
    routes_ = std::make_unique<ram::Routes>(m.n_layers, m.n_experts);
    layer_h_.assign(m.n_layers, LayerHandles{});
    has_mhc_ = false;
    cpu_embd_ = std::move(img.cpu_embedding);
    embd_type_ = img.embd_type;
    if (img.reserve_context) reserve_context_fn_ = std::move(img.reserve_context);

    auto find_d = [&](const std::string& name) -> const AdoptedDenseTensor* {
        auto it = img.dense.find(name);
        return (it == img.dense.end()) ? nullptr : &it->second;
    };
    auto adopt_f32 = [&](const std::string& name, std::vector<float>& dst) -> bool {
        if (const auto* d = find_d(name); d && !d->host_f32.empty()) {
            dst = d->host_f32;
            return true;
        }
        if (small_f32_shards) {
            if (const GgufTensorInfo* ti = small_f32_shards->find_tensor(name)) {
                dst.resize(static_cast<size_t>(ti->n_elems()));
                return small_f32_shards->pread_tensor_range(*ti, 0, dst.size() * sizeof(float), dst.data(), err);
            }
        }
        return false;
    };

    if (const auto* to = find_d("output.weight")) {
        output_type_ = to->ggml_type;
        for (uint32_t r = 0; r < kTpWorld; ++r) {
            output_w_[r] = to->handle[r];
            output_rows_[r] = to->slice_len[r];
            output_row_off_[r] = to->slice_off[r];
        }
    }
    if (plan_.meta.vocab_size == 0) {
        const uint32_t sum_out = output_rows_[0] + output_rows_[1] + output_rows_[2];
        if (sum_out > 0) {
            plan_.meta.vocab_size = sum_out;
        } else if (!cpu_embd_.empty()) {
            const uint64_t rb = ggml_row_bytes(embd_type_, plan_.meta.hidden);
            if (rb > 0) plan_.meta.vocab_size = static_cast<uint32_t>(cpu_embd_.size() / rb);
        }
    }
    adopt_f32("output_norm.weight", output_norm_);

    const uint32_t og = m.o_groups ? m.o_groups : 8u;
    const uint32_t g_split[3] = {
        (og == 8u) ? 3u : (og + 2u) / 3u,
        (og == 8u) ? 2u : (og + 1u) / 3u,
        (og == 8u) ? 3u : og / 3u
    };
    const uint32_t win = m.sliding_window ? m.sliding_window : 128u;
    const uint32_t kd = m.key_len ? m.key_len : 512u;

    for (uint32_t L = 0; L < m.n_layers; ++L) {
        const std::string p = "blk." + std::to_string(L) + ".";
        LayerHandles& lh = layer_h_[L];

        if (const auto* sg = find_d(p + "ffn_gate_shexp.weight")) {
            const auto* su = find_d(p + "ffn_up_shexp.weight");
            const auto* sd = find_d(p + "ffn_down_shexp.weight");
            if (su && sd) {
                lh.has_shexp = true;
                for (uint32_t r = 0; r < kTpWorld; ++r) {
                    lh.shexp_gate[r] = sg->handle[r];
                    lh.shexp_up[r] = su->handle[r];
                    lh.shexp_down[r] = sd->handle[r];
                    lh.shexp_inter[r] = sg->slice_len[r];
                }
            }
        }
        if (const auto* tr = find_d(p + "ffn_gate_inp.weight")) {
            lh.router_w = tr->handle[0];
            lh.has_router = (lh.router_w != 0);
        }
        adopt_f32(p + "exp_probs_b.bias", lh.router_bias);
        adopt_f32(p + "ffn_norm.weight", lh.ffn_norm);

        if (backend_.hc_mode()!=ComputeBackend::CsaMode::host) {
            auto va=[&](const std::string& name,unsigned n)->uint64_t {
                auto d=find_d(p+name+".weight");
                return d && d->ggml_type==uint32_t(GgmlType::F32) && !d->slice_off[0] &&
                    d->slice_len[0]==n && d->host_f32.size()==n ? d->handle[0] : 0;
            };
            auto bind=[&](const std::string& site,HcWeights& w) {
                const auto k="hc_"+site;
                w={va(k+"_fn",24*20480),va(k+"_scale",3),va(k+"_base",24),va(site+"_norm",5120)};
                return w.fn && w.scale && w.base && w.norm;
            };
            if (plan_.meta.hidden!=5120 || !bind("attn",lh.hc_a) || !bind("ffn",lh.hc_f))
                return set_err(err,"invalid device HC weights");
            if (backend_.prepare_window()) {
                lh.qa_rms=va("attn_q_a_norm",1280);
                lh.kv_rms=va("attn_kv_a_norm",512);
                if (!lh.qa_rms || !lh.kv_rms) return set_err(err,"invalid QA/KV norm weights");
            }
        }
        if (adopt_f32(p + "hc_attn_fn.weight", lh.hc_attn_fn) &&
            adopt_f32(p + "hc_attn_scale.weight", lh.hc_attn_scale) &&
            adopt_f32(p + "hc_attn_base.weight", lh.hc_attn_base)) {
            lh.has_hc_attn = true;
            has_mhc_ = true;
        }
        if (adopt_f32(p + "hc_ffn_fn.weight", lh.hc_ffn_fn) &&
            adopt_f32(p + "hc_ffn_scale.weight", lh.hc_ffn_scale) &&
            adopt_f32(p + "hc_ffn_base.weight", lh.hc_ffn_base)) {
            lh.has_hc_ffn = true;
            has_mhc_ = true;
        }

        if (const auto* tqa = find_d(p + "attn_q_a.weight")) {
            const auto* tkv = find_d(p + "attn_kv.weight");
            const auto* tqb = find_d(p + "attn_q_b.weight");
            const auto* toa = find_d(p + "attn_output_a.weight");
            const auto* tob = find_d(p + "attn_output_b.weight");
            if (tkv && tqb && toa && tob) {
                adopt_f32(p + "attn_norm.weight", lh.attn_norm);
                adopt_f32(p + "attn_q_a_norm.weight", lh.attn_q_a_norm);
                adopt_f32(p + "attn_kv_a_norm.weight", lh.attn_kv_a_norm);
                adopt_f32(p + "attn_sinks.weight", lh.attn_sinks);
                lh.attn_q_a = tqa->handle[0]; lh.attn_q_a_type = tqa->ggml_type;
                lh.attn_kv  = tkv->handle[0]; lh.attn_kv_type  = tkv->ggml_type;
                lh.attn_q_b_type = tqb->ggml_type;
                lh.attn_o_a_type = toa->ggml_type;
                lh.attn_o_b_type = tob->ggml_type;
                uint32_t goff = 0;
                for (uint32_t r = 0; r < kTpWorld; ++r) {
                    lh.attn_groups[r] = g_split[r];
                    lh.attn_group_off[r] = goff;
                    goff += g_split[r];
                    lh.attn_q_b[r] = tqb->handle[r];
                    lh.attn_o_a[r] = toa->handle[r];
                    lh.attn_o_b[r] = tob->handle[r];
                }
                lh.win_kv.assign(size_t(win) * (kd + kd / 32u), 0);
                lh.has_attn = true;
            }
        }
        if (const auto* tckv = find_d(p + "attn_compressor_kv.weight")) {
            lh.comp_kv_w = tckv->handle[0]; lh.comp_kv_type = tckv->ggml_type;
            adopt_f32(p + "attn_compressor_norm.weight", lh.comp_norm);
            lh.has_comp = (lh.comp_kv_w != 0);
            if (const auto* tcg = find_d(p + "attn_compressor_gate.weight")) {
                lh.comp_gate_w = tcg->handle[0]; lh.comp_gate_type = tcg->ggml_type;
                lh.has_comp_gate = (lh.comp_gate_w != 0);
            }
        }
        if (const auto* tik = find_d(p + "indexer.attn_k.weight")) {
            lh.idx_k_w = tik->handle[0]; lh.idx_k_type = tik->ggml_type;
            adopt_f32(p + "indexer.k_norm.weight", lh.idx_k_norm);
            lh.has_idx_k = (lh.idx_k_w != 0);
        }
        if (const auto* tiqb = find_d(p + "indexer.attn_q_b.weight")) {
            if (const auto* tip = find_d(p + "indexer.proj.weight")) {
                lh.idx_q_b_w = tiqb->handle[0]; lh.idx_q_b_type = tiqb->ggml_type;
                lh.idx_proj_w = tip->handle[0]; lh.idx_proj_type = tip->ggml_type;
                lh.has_idx_q = (lh.idx_q_b_w != 0 && lh.idx_proj_w != 0);
            }
        }
        if (const auto* tekv = find_d(p + "engram_kv.weight")) {
            if (adopt_f32(p + "engram_gate.weight", lh.engram_gate)) {
                lh.engram_kv_type = tekv->ggml_type;
                for (uint32_t r = 0; r < kTpWorld; ++r) {
                    lh.engram_kv[r] = tekv->handle[r];
                    lh.engram_col_off[r] = tekv->slice_off[r];
                    lh.engram_col_len[r] = tekv->slice_len[r];
                }
                lh.has_engram = true;
            }
        }
    }

    init_rope_and_csa_topology();
    loaded_ = true;
    reset_sequence();
    return true;
}

uint32_t Ds41Iq1mEngine::csa_compressed_count(uint32_t source_layer) const {
    return (source_layer < layer_h_.size()) ? layer_h_[source_layer].cmp_slots_written : 0u;
}

const std::vector<int32_t>* Ds41Iq1mEngine::csa_selected_indices(uint32_t layer) const {
    return (layer < layer_h_.size() && !layer_h_[layer].sel_indices.empty()) ? &layer_h_[layer].sel_indices : nullptr;
}

bool Ds41Iq1mEngine::record_routes_to(const std::string& trace_path) {
    return routes_ && routes_->record_to(trace_path.c_str());
}

bool Ds41Iq1mEngine::save_route_counts(const std::string& counts_path) {
    return routes_ && routes_->save(counts_path.c_str());
}

void Ds41Iq1mEngine::reset_sequence() {
    backend_.reset_index();
    seq_pos_ = 0;
    max_reserved_ctx_ = 0;
    cand_mask_.clear();
    for (auto& lh : layer_h_) {
        if (!lh.win_kv.empty()) std::fill(lh.win_kv.begin(), lh.win_kv.end(), uint8_t(0));
        lh.cmp_kv.clear();
        lh.cmp_ikey.clear();
        lh.cmp_slots_written = 0;
        if (!lh.pool_val.empty()) std::fill(lh.pool_val.begin(), lh.pool_val.end(), 0.0f);
        if (!lh.pool_gate.empty()) std::fill(lh.pool_gate.begin(), lh.pool_gate.end(), 0.0f);
        if (!lh.sel_indices.empty()) std::fill(lh.sel_indices.begin(), lh.sel_indices.end(), -1);
    }
}

bool Ds41Iq1mEngine::run_layer_engram_tok(uint32_t layer, int32_t token_id, uint32_t pos,
                                          std::vector<float>& hc_stream, std::string* err) {
    const LayerHandles& lh = layer_h_[layer];
    if (!lh.has_engram || !engram_provider_fn_ || !has_mhc_) return true;
    const ModelMeta& m = plan_.meta;
    const uint32_t H = m.hidden;
    const float eps = static_cast<float>(m.rms_eps > 0.0 ? m.rms_eps : 1e-20);

    std::vector<float> en_feat;
    if (!engram_provider_fn_(layer, token_id, pos, en_feat, err)) return false;

    const uint32_t ekv_rows = 5u * H; // key[0..3][H] + value[H]
    std::vector<float> partial[kTpWorld];
    Tp3DenseOp ops[kTpWorld];
    uint32_t n_ops = 0;
    for (uint32_t r = 0; r < kTpWorld; ++r) {
        if (!lh.engram_kv[r] || !lh.engram_col_len[r]) continue;
        if (lh.engram_col_off[r] + lh.engram_col_len[r] > en_feat.size())
            return set_err(err, "engram features shorter than engram_kv columns");
        partial[r].assign(ekv_rows, 0.0f);
        ops[n_ops++] = Tp3DenseOp{
            r, lh.engram_kv_type, lh.engram_kv[r], ekv_rows, lh.engram_col_len[r], 1u, 1u,
            en_feat.data() + lh.engram_col_off[r], partial[r].data()
        };
    }
    if (n_ops && !backend_.run_dense_tp3_parallel(ops, n_ops))
        return set_err(err, "engram_kv parallel TP3 GEMV failed");
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    const char* simd=std::getenv("VJ_IQ_STREAMS");
    if (simd && !std::strcmp(simd,"1") && H==streams::width && n_ops==3 && __builtin_cpu_supports("fma")) {
        const float* p[]={partial[0].data(),partial[1].data(),partial[2].data()};
        streams::inject(hc_stream.data(),lh.engram_gate.data(),p,eps);
        return true;
    }
#endif
    std::vector<float> ekv(ekv_rows, 0.0f);
    if (n_ops > 0) {
        for (uint32_t i = 0; i < n_ops; ++i) {
            const auto& pr = partial[ops[i].rank];
            for (uint32_t j = 0; j < ekv_rows; ++j) ekv[j] += pr[j];
        }
    }

    // Exact vj_ds41_engram.hip / vj_ds41_engram_math.hpp formula per stream c in 0..3
    const float* value = ekv.data() + size_t(4) * H;
    for (uint32_t c = 0; c < 4u; ++c) {
        float* x = hc_stream.data() + size_t(c) * H;
        const float* key = ekv.data() + size_t(c) * H;
        const float* qk = lh.engram_gate.data() + size_t(c) * H;
        float sx = 0.0f, sk = 0.0f, sd = 0.0f;
        for (uint32_t d = 0; d < H; ++d) {
            sx = std::fmaf(x[d], x[d], sx);
            sk = std::fmaf(key[d], key[d], sk);
            sd = std::fmaf(x[d] * qk[d], key[d], sd);
        }
        const float dot = vj_ds41::engram_dot(sd, sx, sk, H, eps);
        const float gate = vj_ds41::engram_gate(dot);
        for (uint32_t d = 0; d < H; ++d) x[d] = vj_ds41::engram_delta(x[d], gate, value[d]);
    }
    return true;
}

bool Ds41Iq1mEngine::run_layer_csa_compress_and_index(uint32_t layer, uint32_t pos, const float* x_norm,
                                                      const float* qan, std::string* err, const HcInputs* inputs,
                                                      float* tile_query, bool defer_query) {
    const ModelMeta& m = plan_.meta;
    LayerHandles& lh = layer_h_[layer];
    const uint32_t H = m.hidden;
    const uint32_t kd = m.key_len ? m.key_len : 512u;
    const uint32_t rdim = m.rope_dim ? m.rope_dim : 64u;
    const uint32_t q_rank = m.q_lora_rank ? m.q_lora_rank : 1280u;
    const uint32_t idx_heads = m.idx_heads ? m.idx_heads : 32u;
    const uint32_t idx_dim = m.idx_key_len ? m.idx_key_len : 128u;
    const uint32_t idx_topk = m.idx_top_k ? m.idx_top_k : 512u;
    const float eps = static_cast<float>(m.rms_eps > 0.0 ? m.rms_eps : 1e-20);

    const auto index_mode=backend_.index_mode();
    const bool device_index=index_mode!=ComputeBackend::CsaMode::host;
    if (device_index && (!reserve_context_fn_ || idx_heads!=32 || idx_dim!=128 || idx_topk!=512 ||
        m.idx_cand_src_layer!=20 || m.idx_cand_block!=8 || m.idx_cand_topk_blocks!=2048))
        return set_err(err,"unsupported index geometry or missing loan guard");
    // 1. KV Compressor + Indexer Key (kv_source_layers: {2, 8, 14, 20})
    if (lh.has_comp && lh.compress_ratio > 0) {
        const uint32_t ratio = lh.compress_ratio;
        std::vector<float> cv(kd, 0.0f), cg(kd, 0.0f);
        if (inputs) std::copy_n(inputs->data+HcInputs::offset(2),kd,cv.data());
        else if (!backend_.run_dense_gemv(0, lh.comp_kv_type, lh.comp_kv_w, kd, H, 1, x_norm, false, cv.data()))
            return set_err(err, "attn_compressor_kv GEMV failed");
        if (ratio > 1u && lh.has_comp_gate) {
            if (inputs) std::copy_n(inputs->data+HcInputs::offset(3),kd,cg.data());
            else if (!backend_.run_dense_gemv(0, lh.comp_gate_type, lh.comp_gate_w, kd, H, 1, x_norm, false, cg.data()))
                return set_err(err, "attn_compressor_gate GEMV failed");
        }

        bool emit_row = false;
        std::vector<float> cln(kd, 0.0f);
        if (ratio == 1u) {
            rms_norm(cv.data(), lh.comp_norm.empty() ? nullptr : lh.comp_norm.data(), kd, eps, cln.data());
            emit_row = true;
        } else {
            const uint32_t pslot = pos % ratio;
            std::memcpy(lh.pool_val.data() + size_t(pslot) * kd, cv.data(), kd * sizeof(float));
            std::memcpy(lh.pool_gate.data() + size_t(pslot) * kd, cg.data(), kd * sizeof(float));
            if (((pos + 1u) % ratio) == 0u) {
                std::vector<float> pv(kd, 0.0f);
                for (uint32_t d = 0; d < kd; ++d) {
                    float mg = lh.pool_gate[d];
                    for (uint32_t s = 1; s < ratio; ++s) mg = std::max(mg, lh.pool_gate[size_t(s) * kd + d]);
                    float den = 0.0f;
                    for (uint32_t s = 0; s < ratio; ++s) den += std::exp(lh.pool_gate[size_t(s) * kd + d] - mg);
                    float acc = 0.0f;
                    for (uint32_t s = 0; s < ratio; ++s) {
                        const float w = std::exp(lh.pool_gate[size_t(s) * kd + d] - mg) / den;
                        acc += w * lh.pool_val[size_t(s) * kd + d];
                    }
                    pv[d] = acc;
                }
                rms_norm(pv.data(), lh.comp_norm.empty() ? nullptr : lh.comp_norm.data(), kd, eps, cln.data());
                emit_row = true;
            }
        }

        if (emit_row) {
            // Mandatory reserve_context BEFORE writing any compressed KV / ikey slot (revocable lent KV safety!).
            const size_t need_end = static_cast<size_t>(pos) + 1u;
            if (reserve_context_fn_ && !reserve_context_fn_(need_end))
                return set_err(err, "reserve_context(" + std::to_string(need_end) + ") refused KV write");
            if (need_end > max_reserved_ctx_) max_reserved_ctx_ = need_end;

            const uint32_t cslot = pos / ratio;
            const uint32_t grp_pos = pos + 1u - ratio;
            const uint32_t cmp_stride = (kd >> 1) + (kd >> 4);            // 288 B at D=512
            const uint32_t ikey_stride = vj_csa::ikey_mx4_row_bytes(idx_dim); // 68 B at D=128

            if (lh.has_idx_k) {
                // Indexer key from UNROTATED cln (exact vm_lower_ds41.cpp line 2341)!
                std::vector<float> ik(idx_dim, 0.0f), ikn(idx_dim, 0.0f);
                if (!backend_.run_dense_gemv(0, lh.idx_k_type, lh.idx_k_w, idx_dim, kd, 1, cln.data(), false, ik.data()))
                    return set_err(err, "indexer.attn_k GEMV failed");
                rms_norm(ik.data(), lh.idx_k_norm.empty() ? nullptr : lh.idx_k_norm.data(), idx_dim, eps, ikn.data());
                apply_rope_tail(ikn.data(), idx_dim, rdim, grp_pos, compressed_inv_freq_, +1.0f);
                if (lh.cmp_ikey.size() < size_t(cslot + 1u) * ikey_stride)
                    lh.cmp_ikey.resize(size_t(cslot + 1u) * ikey_stride, 0);
                auto* key=lh.cmp_ikey.data()+size_t(cslot)*ikey_stride;
                vj_csa::ikey_mx4_pack_row(ikn.data(),key,idx_dim);
                if (!tile_query && device_index && !backend_.publish_keys(layer,cslot,1,key))
                    return set_err(err,"index plane publish failed");
            }

            // Compressed KV row: rotate tail at grp_pos, pack exact FP4_E4M3_16 (288 B)
            apply_rope_tail(cln.data(), kd, rdim, grp_pos, compressed_inv_freq_, +1.0f);
            if (lh.cmp_kv.size() < size_t(cslot + 1u) * cmp_stride)
                lh.cmp_kv.resize(size_t(cslot + 1u) * cmp_stride, 0);
            vj_csa::fp4_e4m3_pack_row(cln.data(), lh.cmp_kv.data() + size_t(cslot) * cmp_stride, kd);
            lh.cmp_slots_written = std::max(lh.cmp_slots_written, cslot + 1u);
        }
    }

    // Prefill publishes the key plane and projects queries for the entire tile.
    if (defer_query) return tile_query && device_index;
    // 2. Indexer Query + Top-512 Selection (idx_source_layers: {2, 8, 14, 20, 24, 28, 32, 36})
    if (lh.has_idx_q && lh.kv_source_layer >= 0) {
        const LayerHandles& src = layer_h_[static_cast<size_t>(lh.kv_source_layer)];
        const uint32_t src_ratio = src.compress_ratio ? src.compress_ratio : 1u;
        const uint32_t n_cmp = std::min(src.cmp_slots_written, (pos + 1u) / src_ratio);
        lh.sel_indices.assign(idx_topk, -1);
        if (!n_cmp) return true;
        if (src.cmp_ikey.empty()) return !device_index || set_err(err,"missing index rows");
        // Identity, including the candidate source: <=64 blocks all survive.
        if (index_mode==ComputeBackend::CsaMode::device && n_cmp<=512) {
            for (unsigned j=0;j<n_cmp;j++) lh.sel_indices[j]=j;
            return true;
        }

        std::vector<float> iq(size_t(idx_heads) * idx_dim, 0.0f);
        std::vector<float> iqf(size_t(idx_heads) * idx_dim, 0.0f);
        std::vector<float> iw(idx_heads, 0.0f);
#ifdef __SSE2__
        const Tp3DenseOp pair[] = {
            {0,lh.idx_q_b_type,lh.idx_q_b_w,idx_heads*idx_dim,q_rank,1,1,qan,iq.data(),true},
            {0,lh.idx_proj_type,lh.idx_proj_w,idx_heads,H,1,1,x_norm,iw.data(),true}};
        const char* fast=std::getenv("VJ_IQ_QUERY");
        if (device_index && fast && !std::strcmp(fast,"1") && rdim==64 && compressed_inv_freq_.size()>=32 &&
            IndexPair::valid(pair)) {
            if (!backend_.run_dense_tp3_parallel(pair,2)) return set_err(err,"index query pair failed");
            transform_query(iq.data(),iqf.data(),pos,compressed_inv_freq_.data());
        } else
#endif
        {
            if (!backend_.run_dense_gemv(0, lh.idx_q_b_type, lh.idx_q_b_w, idx_heads * idx_dim, q_rank, 1, qan, false, iq.data()) ||
                !backend_.run_dense_gemv(0, lh.idx_proj_type, lh.idx_proj_w, idx_heads, H, 1, x_norm, false, iw.data()))
                return set_err(err, "indexer q_b/proj GEMV failed");
            for (uint32_t h = 0; h < idx_heads; ++h) {
                float* qh = iq.data() + size_t(h) * idx_dim;
                apply_rope_tail(qh, idx_dim, rdim, pos, compressed_inv_freq_, +1.0f);
                vj_csa::fp4_e8m0_row(qh, iqf.data() + size_t(h) * idx_dim, idx_dim);
            }
        }

        const uint32_t ikey_stride = vj_csa::ikey_mx4_row_bytes(idx_dim);
        // Layer-major prefill reserves the tile first, publishes the key
        // mirror in one block and selects only after every query is ready.
        if (tile_query) {
            if (!device_index || iqf.size()!=4096 || iw.size()!=32) return false;
            std::copy_n(iqf.data(),4096,tile_query);
            std::copy_n(iw.data(),32,tile_query+4096);
            return true;
        }
        int32_t device_ids[512];
        if (device_index) {
            if (n_cmp<=512) {
                for (unsigned j=0;j<512;j++) device_ids[j]=j<n_cmp?int32_t(j):-1;
            } else if (!backend_.select_keys(layer,n_cmp,iqf.data(),iw.data(),device_ids))
                return set_err(err,"device index selection failed");
            if (index_mode==ComputeBackend::CsaMode::device) {
                std::copy_n(device_ids,512,lh.sel_indices.begin());
                return true;
            }
        }
        const float factor = 1.0f / std::sqrt(static_cast<float>(idx_dim * idx_heads));
        std::vector<float> score(n_cmp, 0.0f);
        std::vector<float> ik_dec(idx_dim);
        for (uint32_t t = 0; t < n_cmp; ++t) {
            decode_ikey_mx4_row(src.cmp_ikey.data() + size_t(t) * ikey_stride, idx_dim, ik_dec.data());
            float s = 0.0f;
            for (uint32_t h = 0; h < idx_heads; ++h) {
                const float* qh = iqf.data() + size_t(h) * idx_dim;
                float dot = 0.0f;
                for (uint32_t d = 0; d < idx_dim; ++d) dot = std::fmaf(qh[d], ik_dec[d], dot);
                if (dot > 0.0f) s += dot * iw[h];
            }
            score[t] = s * factor;
        }

        // Two-level candidate block mask (exact vj_ds41_idx_select flags bit0/bit1 semantics)
        const bool two_level = (m.idx_cand_src_layer > 0 && m.idx_cand_block > 0 && m.idx_cand_topk_blocks > 0);
        if (two_level && layer == m.idx_cand_src_layer) {
            const uint32_t bs = m.idx_cand_block;
            const uint32_t nb = (n_cmp + bs - 1u) / bs;
            const uint32_t last = (n_cmp - 1u) / bs;
            const uint32_t kb = std::min(m.idx_cand_topk_blocks, nb);
            std::vector<std::pair<uint32_t, uint32_t>> bkeys(nb); // (key, block_id)
            for (uint32_t b = 0; b < nb; ++b) {
                uint32_t key = 0xff800000u; // newest block pinned +inf
                if (b != last) {
                    float mx = vj_csa::neg_inf_f();
                    const uint32_t lo = b * bs;
                    const uint32_t hi = std::min(lo + bs, n_cmp);
                    for (uint32_t t = lo; t < hi; ++t) mx = std::max(mx, score[t]);
                    key = vj_csa::float_key(mx);
                }
                bkeys[b] = {key, b};
            }
            std::partial_sort(bkeys.begin(), bkeys.begin() + kb, bkeys.end(),
                              [](const auto& a, const auto& b) {
                                  return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
                              });
            cand_mask_.assign(n_cmp, 0);
            for (uint32_t i = 0; i < kb; ++i) {
                if (bkeys[i].first == 0x007fffffu) continue; // drop -inf blocks
                const uint32_t lo = bkeys[i].second * bs;
                const uint32_t hi = std::min(lo + bs, n_cmp);
                for (uint32_t t = lo; t < hi; ++t) cand_mask_[t] = 1;
            }
        } else if (two_level && layer > m.idx_cand_src_layer && cand_mask_.size() == n_cmp) {
            for (uint32_t t = 0; t < n_cmp; ++t) {
                if (!cand_mask_[t]) score[t] = vj_csa::neg_inf_f();
            }
        }

        // Deterministic top-min(idx_topk, n_cmp) ascending (exact vj_ds41_idx_select tie-break: lower t wins)
        const uint32_t kth = std::min(idx_topk, n_cmp);
        std::vector<std::pair<uint32_t, uint32_t>> keys(n_cmp);
        for (uint32_t t = 0; t < n_cmp; ++t) keys[t] = {vj_csa::float_key(score[t]), t};
        std::partial_sort(keys.begin(), keys.begin() + kth, keys.end(),
                          [](const auto& a, const auto& b) {
                              return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
                          });
        std::vector<int32_t> picked(kth);
        for (uint32_t i = 0; i < kth; ++i) picked[i] = static_cast<int32_t>(keys[i].second);
        std::sort(picked.begin(), picked.end());
        for (uint32_t i = 0; i < kth; ++i) lh.sel_indices[i] = picked[i];
        if (device_index && !std::equal(lh.sel_indices.begin(),lh.sel_indices.end(),device_ids))
            return set_err(err,"local index mismatch at layer "+std::to_string(layer)+" pos "+std::to_string(pos));
    }
    return true;
}

void Ds41Iq1mEngine::run_hc_site(const std::vector<float>& hc_stream,
                                 const std::vector<float>& fn, const std::vector<float>& scale,
                                 const std::vector<float>& base,
                                 float pre_out[4], float post_out[4], float comb_out[16]) const {
    const ModelMeta& m = plan_.meta;
    const uint32_t hdim = 4u * m.hidden;
    const float eps = static_cast<float>(m.rms_eps > 0.0 ? m.rms_eps : 1e-20);
    std::vector<float> normed(hdim);
    rms_norm(hc_stream.data(), nullptr, hdim, eps, normed.data());
    float mixes[24] = {};
    for (uint32_t r = 0; r < 24u; ++r) {
        const float* row = fn.data() + size_t(r) * hdim;
        float acc = 0.0f;
        for (uint32_t c = 0; c < hdim; ++c) acc = std::fmaf(row[c], normed[c], acc);
        mixes[r] = acc;
    }
    const uint32_t iters = m.hc_sinkhorn_iters ? m.hc_sinkhorn_iters : 20u;
    const float hc_eps = static_cast<float>(m.hc_eps > 0.0 ? m.hc_eps : 1e-6);
    vj_ds41::hc_split_sinkhorn(mixes, scale.data(), base.data(), pre_out, post_out, comb_out, iters, hc_eps);
}

bool Ds41Iq1mEngine::run_layer_attn_tok(uint32_t layer, uint32_t pos, const float* x_norm,
                                        std::vector<float>& attn_out, std::string* err, const HcInputs* inputs,
                                        float* direct_sink) {
    const ModelMeta& m = plan_.meta;
    LayerHandles& lh = layer_h_[layer];
    const uint32_t H = m.hidden;
    const uint32_t q_rank = m.q_lora_rank ? m.q_lora_rank : 1280u;
    const uint32_t kd = m.key_len ? m.key_len : 512u;
    const uint32_t n_heads = m.n_heads ? m.n_heads : 64u;
    const uint32_t og = m.o_groups ? m.o_groups : 8u;
    const uint32_t hpg = n_heads / og;
    const uint32_t o_rank = m.o_lora_rank ? m.o_lora_rank : 1024u;
    const uint32_t rdim = m.rope_dim ? m.rope_dim : 64u;
    const uint32_t win = m.sliding_window ? m.sliding_window : 128u;
    const float eps = static_cast<float>(m.rms_eps > 0.0 ? m.rms_eps : 1e-20);
    const float sm_scale = 1.0f / std::sqrt(static_cast<float>(kd));

    // Exact 1214 RoPE table selection: ratio == 0 -> theta=10000 no YaRN; ratio > 0 -> theta=160000 + YaRN.
    const std::vector<float>& inv_freq = (lh.compress_ratio > 0) ? compressed_inv_freq_ : sliding_inv_freq_;

    // 1. Q down-projection (Q8_0) + norm, KV projection (Q8_0) + norm + tail RoPE -> FP8 window ring.
    const auto* prep=inputs ? inputs->prep : nullptr;
    if (prep && (lh.has_comp || lh.has_idx_q || q_rank!=1280 || kd!=512 || rdim!=64 || win!=128))
        return set_err(err,"invalid prepared attention site");
    const uint32_t row_stride = kd + kd / 32u;
    auto* window_row=lh.win_kv.data()+size_t(pos%win)*row_stride;
    std::vector<float> qan(q_rank);
#if defined(__SSE2__) && !defined(__FAST_MATH__)
    const char* fast=inputs && !prep && backend_.peer_post()?std::getenv("VJ_IQ_HANDOFF"):nullptr;
    if (fast && !std::strcmp(fast,"1") && q_rank==1280 && kd==512 &&
        lh.attn_q_a_norm.size()==1280 && lh.attn_kv_a_norm.size()==512) {
        float kvn[512];
        handoff::norms(inputs->data,inputs->data+HcInputs::offset(1),lh.attn_q_a_norm.data(),
                       lh.attn_kv_a_norm.data(),eps,qan.data(),kvn);
        if (!run_layer_csa_compress_and_index(layer,pos,x_norm,qan.data(),err,inputs)) return false;
        apply_rope_tail(kvn,kd,rdim,pos,inv_freq,+1.f);
        handoff::window(kvn,window_row);
    } else
#endif
    if (!prep || prep->shadow) {
        std::vector<float> qa(q_rank), kv(kd), kvn(kd);
        if (inputs) {
            std::copy_n(inputs->data,q_rank,qa.data());
            std::copy_n(inputs->data+HcInputs::offset(1),kd,kv.data());
        } else if (!backend_.run_dense_gemv(0, lh.attn_q_a_type, lh.attn_q_a, q_rank, H, 1, x_norm, false, qa.data()) ||
            !backend_.run_dense_gemv(0, lh.attn_kv_type, lh.attn_kv, kd, H, 1, x_norm, false, kv.data()))
            return set_err(err, "attn q_a/kv GEMV failed");
        rms_norm(qa.data(), lh.attn_q_a_norm.empty() ? nullptr : lh.attn_q_a_norm.data(), q_rank, eps, qan.data());
        rms_norm(kv.data(), lh.attn_kv_a_norm.empty() ? nullptr : lh.attn_kv_a_norm.data(), kd, eps, kvn.data());
        if (!run_layer_csa_compress_and_index(layer,pos,x_norm,qan.data(),err,inputs)) return false;
        apply_rope_tail(kvn.data(),kd,rdim,pos,inv_freq,+1.f);
        encode_fp8_window_row(kvn.data(),kd,window_row);
    }
    if (prep) {
        if (prep->shadow) {
            double e=0,n=0;
            for (unsigned j=0;j<q_rank;++j) {
                double d=double(qan[j])-prep->result.qa[j];
                e+=d*d; n+=double(qan[j])*qan[j];
            }
            if (!(e<=1e-12*std::max(n,1e-30)) || std::memcmp(window_row,prep->result.window,row_stride))
                return set_err(err,"local QA/window mismatch at layer "+std::to_string(layer));
        }
        std::copy_n(prep->result.qa,q_rank,qan.data());
        std::memcpy(window_row,prep->result.window,row_stride);
    }

    // Decode visible sliding-window FP8 rows (528 B/row) + selected compressed FP4 rows (288 B/row, top-512).
    const uint32_t visible_win = std::min(pos + 1u, win);
    const auto mode=backend_.csa_mode();
    const bool chain=backend_.chain_mode()!=ComputeBackend::CsaMode::host;
    const bool card=mode!=ComputeBackend::CsaMode::host;
    const bool reference=mode!=ComputeBackend::CsaMode::device;
    CsaFrame frame;
    frame.pos=pos; frame.layer=layer; frame.window=lh.win_kv.data();
    if (card && (kd!=512 || win!=128 || n_heads!=64 || lh.attn_sinks.size()!=64))
        return set_err(err,"unsupported FP32 CSA shape");
    std::vector<std::vector<float>> kv_rows;
    if (reference) kv_rows.reserve(visible_win + (m.idx_top_k ? m.idx_top_k : 512u));
    for (uint32_t t = 0; reference && t < visible_win; ++t) {
        const uint32_t s_idx = (pos + 1u - visible_win + t) % win;
        kv_rows.emplace_back(kd);
        decode_fp8_window_row(lh.win_kv.data() + size_t(s_idx) * row_stride, kd, kv_rows.back().data());
    }
    if (lh.compress_ratio > 0 && lh.kv_source_layer >= 0 && lh.sel_source_layer >= 0) {
        const LayerHandles& kv_src = layer_h_[static_cast<size_t>(lh.kv_source_layer)];
        const LayerHandles& sel_src = layer_h_[static_cast<size_t>(lh.sel_source_layer)];
        const uint32_t src_ratio = kv_src.compress_ratio ? kv_src.compress_ratio : 1u;
        const uint32_t n_cmp = std::min(kv_src.cmp_slots_written, (pos + 1u) / src_ratio);
        const uint32_t cmp_stride = (kd >> 1) + (kd >> 4); // 288 B at D=512
        frame.visible=n_cmp;
        if (card && lh.has_comp && (pos+1u)%src_ratio==0 && n_cmp && reserve_context_fn_)
            frame.emitted=kv_src.cmp_kv.data()+size_t(n_cmp-1)*cmp_stride;
        for (int32_t idx : sel_src.sel_indices) {
            if (idx < 0 || static_cast<uint32_t>(idx) >= n_cmp) continue;
            const auto* row=kv_src.cmp_kv.data()+size_t(idx)*cmp_stride;
            if (card) {
                if (frame.selected>=512) return set_err(err,"too many CSA rows");
                frame.indices[frame.selected]=idx;
                frame.rows[frame.selected++]=row;
            }
            if (reference) {
                kv_rows.emplace_back(kd);
                decode_cmp_fp4_row(row,kd,kv_rows.back().data());
            }
        }
    }
    const uint32_t visible = static_cast<uint32_t>(kv_rows.size());

    // Chain check deliberately replays the separate projections and scalar
    // attention below. Both paths start with identical Q_A and packed KV.
    std::vector<float> chained;
    if (chain) {
        constexpr auto q5=uint32_t(GgmlType::Q5_K);
        if (!card || q_rank!=1280 || H!=5120 || o_rank!=1024 || og!=8 || rdim!=64 || inv_freq.size()<32 ||
            lh.attn_q_b_type!=q5 || lh.attn_o_a_type!=q5 || lh.attn_o_b_type!=q5)
            return set_err(err,"unsupported Q5_K attention chain");
        frame.inv_freq=inv_freq.data();
        if (!direct_sink || reference) chained.resize(3*H);
        float* output=chained.empty()?direct_sink:chained.data();
        for (unsigned r=0;r<3;r++) {
            unsigned start=lh.attn_group_off[r]*hpg, heads=lh.attn_groups[r]*hpg;
            if (start+heads>64) return set_err(err,"bad chain group");
            frame.rank[r]={heads,qan.data(),lh.attn_sinks.data()+start,output+r*H};
            frame.weight[r]={lh.attn_q_b[r],lh.attn_o_a[r],lh.attn_o_b[r]};
        }
        if (!backend_.attention(frame)) return set_err(err,"chained TP3 FP32 attention failed");
        if (!reference) {
            if (direct_sink) return true; // next HC post consumes peer mail
            attn_out.assign(H,0.f);
            for (unsigned r=0;r<3;r++) for (unsigned j=0;j<H;j++) attn_out[j]+=chained[r*H+j];
            return true;
        }
    }

    // 2. Parallel 3-GPU attn_q_b (GroupSplit323 across ranks 0/1/2), then per-head attention,
    //    then parallel 3-GPU GROUPED attn_output_a (n_groups=3/2/3 in 1 launch/rank!) -> parallel attn_output_b -> AR!
    std::vector<float> qb_rank[kTpWorld];
    std::vector<float> ctx_rank[kTpWorld];
    std::vector<float> oa_rank[kTpWorld];
    std::vector<float> partial_rank[kTpWorld];

    Tp3DenseOp qb_ops[kTpWorld];
    uint32_t n_qb = 0;
    for (uint32_t r = 0; r < kTpWorld; ++r) {
        const uint32_t gr = lh.attn_groups[r];
        if (!gr) continue;
        const uint32_t local_heads = gr * hpg;
        qb_rank[r].assign(size_t(local_heads) * kd, 0.0f);
        qb_ops[n_qb++] = Tp3DenseOp{
            r, lh.attn_q_b_type, lh.attn_q_b[r], local_heads * kd, q_rank, 1u, 1u,
            qan.data(), qb_rank[r].data()
        };
    }
    if (n_qb > 0 && !backend_.run_dense_tp3_parallel(qb_ops, n_qb))
        return set_err(err, "attn q_b parallel TP3 GEMV failed");

    std::vector<float> card_ctx[kTpWorld];
    if (card && !chain) {
        for (unsigned r=0;r<kTpWorld;++r) {
            const unsigned heads=lh.attn_groups[r]*hpg, start=lh.attn_group_off[r]*hpg;
            if (!heads || start+heads>64) return set_err(err,"invalid CSA group");
            card_ctx[r].resize(size_t(heads)*kd);
            for (unsigned j=0;j<heads;++j)
                apply_rope_tail(qb_rank[r].data()+j*kd,kd,rdim,pos,inv_freq,+1.f);
            frame.rank[r]={heads,qb_rank[r].data(),lh.attn_sinks.data()+start,card_ctx[r].data()};
        }
        if (!backend_.attention(frame)) return set_err(err,"TP3 FP32 attention failed");
    }
    double diff2=0, ref2=0;
    Tp3DenseOp oa_ops[kTpWorld];
    uint32_t n_oa = 0;
    for (uint32_t r = 0; r < kTpWorld; ++r) {
        const uint32_t gr = lh.attn_groups[r];
        if (!gr) continue;
        const uint32_t local_heads = gr * hpg;
        ctx_rank[r].assign(size_t(local_heads) * kd, 0.0f);
        for (uint32_t lh_i = 0; reference && lh_i < local_heads; ++lh_i) {
            float* qh = qb_rank[r].data() + size_t(lh_i) * kd;
            if (!card || chain) apply_rope_tail(qh, kd, rdim, pos, inv_freq, +1.0f);
            const uint32_t gh = lh.attn_group_off[r] * hpg + lh_i;
            const float sink = (gh < lh.attn_sinks.size()) ? lh.attn_sinks[gh] : -1e30f;

            // Online softmax over window + selected compressed rows + unscaled sink in denominator only.
            float m_val = sink;
            std::vector<float> sc(visible);
            for (uint32_t t = 0; t < visible; ++t) {
                float dot = 0.0f;
                for (uint32_t d = 0; d < kd; ++d) dot = std::fmaf(qh[d], kv_rows[t][d], dot);
                sc[t] = dot * sm_scale;
                if (sc[t] > m_val) m_val = sc[t];
            }
            float denom = std::exp(sink - m_val);
            float* out_h = ctx_rank[r].data() + size_t(lh_i) * kd;
            for (uint32_t t = 0; t < visible; ++t) {
                const float w = std::exp(sc[t] - m_val);
                denom += w;
                for (uint32_t d = 0; d < kd; ++d) out_h[d] = std::fmaf(w, kv_rows[t][d], out_h[d]);
            }
            const float inv_d = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
            for (uint32_t d = 0; d < kd; ++d) out_h[d] *= inv_d;
        }
        if (card && !chain) {
            if (reference) for (size_t j=0;j<card_ctx[r].size();++j) {
                double x=ctx_rank[r][j], d=card_ctx[r][j]-x;
                diff2+=d*d; ref2+=x*x;
            }
            ctx_rank[r].swap(card_ctx[r]);
        }
        for (unsigned j=0;j<local_heads;++j)
            apply_rope_tail(ctx_rank[r].data()+j*kd,kd,rdim,pos,inv_freq,-1.f);
        oa_rank[r].assign(size_t(gr) * o_rank, 0.0f);
        oa_ops[n_oa++] = Tp3DenseOp{
            r, lh.attn_o_a_type, lh.attn_o_a[r], o_rank, hpg * kd, gr, 1u,
            ctx_rank[r].data(), oa_rank[r].data()
        };
    }
    if (card && reference && !chain) {
        double rel=std::sqrt(diff2/std::max(ref2,1e-30));
        std::fprintf(stderr,"MEASURED CSA pos=%u layer=%u picks=%u relL2=%.9g\n",pos,layer,frame.selected,rel);
        if (!(rel<=1e-4)) return set_err(err,"local CSA mismatch");
    }
    if (n_oa > 0 && !backend_.run_dense_tp3_parallel(oa_ops, n_oa))
        return set_err(err, "attn output_a parallel grouped TP3 GEMV failed");

    Tp3DenseOp ob_ops[kTpWorld];
    uint32_t n_ob = 0;
    for (uint32_t r = 0; r < kTpWorld; ++r) {
        const uint32_t gr = lh.attn_groups[r];
        if (!gr) continue;
        partial_rank[r].assign(H, 0.0f);
        ob_ops[n_ob++] = Tp3DenseOp{
            r, lh.attn_o_b_type, lh.attn_o_b[r], H, gr * o_rank, 1u, 1u,
            oa_rank[r].data(), partial_rank[r].data()
        };
    }
    if (n_ob > 0 && !backend_.run_dense_tp3_parallel(ob_ops, n_ob))
        return set_err(err, "attn output_b parallel TP3 GEMV failed");

    attn_out.assign(H, 0.0f);
    for (uint32_t i = 0; i < n_ob; ++i) {
        const auto& pr = partial_rank[ob_ops[i].rank];
        if (chain) {
            double sum=0,norm=0;
            for (unsigned j=0;j<H;j++) {
                double x=pr[j],y=chained[i*H+j],e=x-y;
                sum+=e*e; norm+=x*x;
            }
            double rel=std::sqrt(sum/std::max(norm,1e-30));
            std::fprintf(stderr,"MEASURED chain pos=%u layer=%u rank=%u relL2=%.9g\n",pos,layer,i,rel);
            if (!(rel<=1e-4)) return set_err(err,"local chain mismatch");
        }
        for (uint32_t d = 0; d < H; ++d) attn_out[d] += chain?chained[i*H+d]:pr[d];
    }
    return true;
}

bool Ds41Iq1mEngine::route_top_k(uint32_t layer, const float* x_norm, uint32_t* ids_out, float* weights_out,
                                const float* gate) {
    const ModelMeta& m = plan_.meta;
    const LayerHandles& lh = layer_h_[layer];
    std::vector<float> scores(m.n_experts, 0.0f);
    if (gate) {
        std::copy_n(gate,m.n_experts,scores.data());
    } else if (lh.has_router) {
        if (!backend_.run_dense_gemv(0, static_cast<uint32_t>(GgmlType::BF16),
                                lh.router_w, m.n_experts, m.hidden, 1, x_norm, false, scores.data())) return false;
    } else {
        for (uint32_t e = 0; e < m.n_experts; ++e) scores[e] = std::sin(float(e + layer * 13 + 1) * 0.7f);
    }
    // Exact 1214 router (vj_ds41_router_dpp.hip):
    //   sigma_e = sqrt(softplus(z_e)) (expert_gating_func == 4; default for DeepSeek-V4.1)
    //   key_e   = sigma_e + bias_e   (noaux_tc: bias steers selection only; ties break to lower id)
    //   weights = sigma_ids / (sum(sigma) + 1e-20f) * expert_weights_scale
    const bool use_sqrtsoftplus = (m.expert_gating_func == 0 || m.expert_gating_func == 4);
    std::vector<float> sigma(m.n_experts);
    std::vector<uint32_t> order(m.n_experts);
    for (uint32_t e = 0; e < m.n_experts; ++e) {
        if (!std::isfinite(scores[e])) return false;
        sigma[e] = use_sqrtsoftplus ? sqrtsoftplus(scores[e])
                                    : (1.0f / (1.0f + std::exp(-scores[e])));
        order[e] = e;
    }
    const auto biased = [&](uint32_t e) {
        return sigma[e] + (e < lh.router_bias.size() ? lh.router_bias[e] : 0.0f);
    };
    const uint32_t k = std::min(m.top_k, m.n_experts);
    std::partial_sort(order.begin(), order.begin() + k, order.end(),
                      [&](uint32_t a, uint32_t b) {
                          const float ka = biased(a), kb = biased(b);
                          return (ka != kb) ? (ka > kb) : (a < b);
                      });

    float wsum = 0.0f;
    for (uint32_t j = 0; j < k; ++j) {
        ids_out[j] = order[j];
        weights_out[j] = sigma[order[j]];
        wsum += weights_out[j];
    }
    const float scale = static_cast<float>(m.expert_weights_scale);
    for (uint32_t j = 0; j < k; ++j) {
        if (m.expert_weights_norm) weights_out[j] /= (wsum + 1e-20f);
        weights_out[j] *= scale;
    }
    return true;
}

void Ds41Iq1mEngine::issue_next_layer_guesses(uint32_t next_layer, const uint32_t* prev_ids, uint32_t k) {
    if (next_layer >= plan_.meta.n_layers) return;
    for (uint32_t j = 0; j < k; ++j) {
        const uint32_t eid = prev_ids[j];
        if (!plan_.is_resident(next_layer, eid)) {
            for (uint32_t r = 0; r < kTpWorld; ++r) {
                tier_.guess(ram::Key{next_layer, eid, r}, r);
            }
        }
    }
}

bool Ds41Iq1mEngine::run_layer_ffn_m1(uint32_t layer, uint64_t step, const float* x_norm, const float* gate,
                                      std::vector<float>& ffn_out, std::string* err, float* direct_sink) {
    const ModelMeta& m = plan_.meta;
    const LayerPlan& lp = plan_.layers[layer];
    const LayerHandles& lh = layer_h_[layer];

    const uint32_t k = std::min(m.top_k, m.n_experts);
    std::vector<uint32_t> ids(k);
    std::vector<float> weights(k);
    LeaseBundle leases(tier_);
    // Declare after leases: failed drains quarantine the whole bundle.
    struct RankDrainGuard {
        ComputeBackend& be;
        LeaseBundle& leases;
        bool submitted[kTpWorld]{};
        ~RankDrainGuard() {
            for (uint32_t r=0;r<kTpWorld;++r)
                if (submitted[r] && !be.sync_rank(r)) leases.quarantine=true;
        }
    } drain_guard{backend_,leases};
    bool started[kTpWorld]{};
    auto begin=[&](uint32_t r) {
        if (gate) drain_guard.submitted[r]=true;
        if (!(gate && !r ? backend_.ffn_begin_hc() : backend_.ffn_begin_async(r,m.hidden,x_norm)))
            return set_err(err,"ffn_begin_async failed");
        if (lh.has_shexp) {
            if (!backend_.ffn_enqueue_shared(r,lh.shexp_gate[r],lh.shexp_up[r],lh.shexp_down[r],
                                             lh.shexp_inter[r],m.hidden,lp.swiglu_clamp_shexp))
                return set_err(err,"ffn_enqueue_shared failed");
            started[r]=true;
        }
        return true;
    };
    const char* screen=gate?std::getenv("VJ_IQ_SCREEN"):nullptr;
    const bool ranked=screen && !std::strcmp(screen,"1") && k==6 && m.n_experts==384 &&
        (!m.expert_gating_func || m.expert_gating_func==4) &&
        (lh.router_bias.empty() || lh.router_bias.size()==384) &&
        screen_six(gate,lh.router_bias.empty()?nullptr:lh.router_bias.data(),ids.data(),weights.data(),
                   m.expert_weights_norm,static_cast<float>(m.expert_weights_scale));
    if (!ranked && !route_top_k(layer,x_norm,ids.data(),weights.data(),gate)) return set_err(err,"router failed");

    // Record exact router choice before TP split!
    if (routes_) routes_->row(step, layer, ids.data(), k);

    // 1. Immediately submit ram::Tier::fetch() for ALL k * 3 shards so cold SDMA starts right away!
    struct SlotFetch {
        uint32_t eid = 0;
        float weight = 0.0f;
        bool resident = false;
        size_t lease_idx[kTpWorld] = {0, 0, 0};
    };
    std::vector<SlotFetch> res_fetches, cold_fetches;
    for (uint32_t j = 0; j < k; ++j) {
        SlotFetch sf{};
        sf.eid = ids[j];
        sf.weight = weights[j];
        sf.resident = plan_.is_resident(layer, sf.eid);
        for (uint32_t r = 0; r < kTpWorld; ++r) {
            const ram::Result res = leases.fetch(ram::Key{layer, sf.eid, r}, r, sf.lease_idx[r]);
            if (res != ram::Result::ok)
                return set_err(err, "ram::Tier::fetch failed on layer " + std::to_string(layer) +
                                    " expert " + std::to_string(sf.eid) + " rank " + std::to_string(r));
        }
        if (sf.resident) res_fetches.push_back(sf);
        else cold_fetches.push_back(sf);
    }

    // 2. OVERLAP WINDOW: While cold SDMA transfers are in flight, run shared expert + resident experts!
    std::vector<float> partial[kTpWorld];
    if (!direct_sink)
        for (auto& row:partial) row.assign(m.hidden,0.0f);

    if (backend_.supports_async_ffn()) {
        // Append resident experts to the same ordered queue as shared.
        for (uint32_t r = 0; r < kTpWorld; ++r) {
            if (!begin(r)) return false;
            if (!res_fetches.empty()) {
                std::vector<ds41_iq1m_abi::IqSlotDesc> slots;
                slots.reserve(res_fetches.size());
                for (const auto& sf : res_fetches) {
                    if (!leases.wait_index(sf.lease_idx[r]))
                        return set_err(err, "ram::Tier::wait failed on resident shard");
                    const ram::Lease& l = leases.items[sf.lease_idx[r]].lease;
                    ExpertShardSlice sl{};
                    compute_expert_slice(m.expert_ff, sf.eid, r, true, sl);
                    const ExpertBlobLayout lay = compute_expert_blob_layout(
                        m.hidden, sl.inter_start, sl.inter_len, lp.gate_type, lp.up_type, lp.down_type);
                    const uint64_t base = reinterpret_cast<uint64_t>(l.data);
                    slots.push_back(ds41_iq1m_abi::IqSlotDesc{
                        base + lay.gate_off, base + lay.up_off, base + lay.down_off, sl.inter_len, sf.weight
                    });
                }
                if (!backend_.ffn_enqueue_routed_m1(r, layer, lp, slots, started[r], false))
                    return set_err(err, "ffn_enqueue_routed_m1 (resident) failed");
                started[r] = true;
            }
            if (cold_fetches.empty() && started[r]) {
                if (!backend_.ffn_enqueue_download(r, m.hidden))
                    return set_err(err, "ffn_enqueue_download failed");
            }
            if (started[r]) {
                if (!backend_.ffn_submit_async(r))
                    return set_err(err, "ffn_submit_async (phase 1) failed");
                drain_guard.submitted[r] = true;
            }
        }

        // Phase 2: ALL 3 GPUs are crunching Phase 1 while SDMA copies cold shards in parallel.
        // Wait cold leases, enqueue into disjoint cold_slots_va with hardware AQL barrier, and ring doorbell!
        if (!cold_fetches.empty()) {
            for (uint32_t r = 0; r < kTpWorld; ++r) {
                std::vector<ds41_iq1m_abi::IqSlotDesc> slots;
                slots.reserve(cold_fetches.size());
                for (const auto& sf : cold_fetches) {
                    if (!leases.wait_index(sf.lease_idx[r]))
                        return set_err(err, "ram::Tier::wait failed on cold shard");
                    const ram::Lease& l = leases.items[sf.lease_idx[r]].lease;
                    ExpertShardSlice sl{};
                    compute_expert_slice(m.expert_ff, sf.eid, r, false, sl);
                    const ExpertBlobLayout lay = compute_expert_blob_layout(
                        m.hidden, sl.inter_start, sl.inter_len, lp.gate_type, lp.up_type, lp.down_type);
                    const uint64_t base = reinterpret_cast<uint64_t>(l.data);
                    slots.push_back(ds41_iq1m_abi::IqSlotDesc{
                        base + lay.gate_off, base + lay.up_off, base + lay.down_off, sl.inter_len, sf.weight
                    });
                }
                if (!backend_.ffn_enqueue_routed_m1(r, layer, lp, slots, started[r], true))
                    return set_err(err, "ffn_enqueue_routed_m1 (cold) failed");
                started[r] = true;
                if (!backend_.ffn_enqueue_download(r, m.hidden) || !backend_.ffn_submit_async(r))
                    return set_err(err, "ffn_submit_async (phase 2) failed");
                drain_guard.submitted[r] = true;
            }
        }

        // Phase 3: ONE overlapped wait_idle + 20 KB pinned memcpy per rank!
        for (uint32_t r = 0; r < kTpWorld; ++r) {
            if (started[r]) {
                float* dst=direct_sink ? direct_sink+r*m.hidden : partial[r].data();
                if (!backend_.ffn_wait_read(r, m.hidden, dst))
                    return set_err(err, "ffn_wait_read failed");
                drain_guard.submitted[r] = false;
            }
        }
    } else {
        for (uint32_t r = 0; r < kTpWorld; ++r) {
            bool started = false;
            if (lh.has_shexp) {
                if (!backend_.run_shared_expert(r, lh.shexp_gate[r], lh.shexp_up[r], lh.shexp_down[r],
                                                lh.shexp_inter[r], m.hidden, lp.swiglu_clamp_shexp,
                                                1, x_norm, false, partial[r].data()))
                    return set_err(err, "run_shared_expert failed");
                started = true;
            }
            if (!res_fetches.empty()) {
                std::vector<ds41_iq1m_abi::IqSlotDesc> slots;
                slots.reserve(res_fetches.size());
                for (const auto& sf : res_fetches) {
                    if (!leases.wait_index(sf.lease_idx[r]))
                        return set_err(err, "ram::Tier::wait failed on resident shard");
                    const ram::Lease& l = leases.items[sf.lease_idx[r]].lease;
                    ExpertShardSlice sl{};
                    compute_expert_slice(m.expert_ff, sf.eid, r, true, sl);
                    const ExpertBlobLayout lay = compute_expert_blob_layout(
                        m.hidden, sl.inter_start, sl.inter_len, lp.gate_type, lp.up_type, lp.down_type);
                    const uint64_t base = reinterpret_cast<uint64_t>(l.data);
                    slots.push_back(ds41_iq1m_abi::IqSlotDesc{
                        base + lay.gate_off, base + lay.up_off, base + lay.down_off, sl.inter_len, sf.weight
                    });
                }
                if (!backend_.run_routed_m1(r, layer, lp, x_norm, slots, started, partial[r].data()))
                    return set_err(err, "run_routed_m1 failed on resident shards");
                started = true;
            }

            // 3. Wait for cold SDMA leases and accumulate into partial[r] (add_to_out = started)!
            if (!cold_fetches.empty()) {
                std::vector<ds41_iq1m_abi::IqSlotDesc> slots;
                slots.reserve(cold_fetches.size());
                for (const auto& sf : cold_fetches) {
                    if (!leases.wait_index(sf.lease_idx[r]))
                        return set_err(err, "ram::Tier::wait failed on cold shard");
                    const ram::Lease& l = leases.items[sf.lease_idx[r]].lease;
                    ExpertShardSlice sl{};
                    compute_expert_slice(m.expert_ff, sf.eid, r, false, sl);
                    const ExpertBlobLayout lay = compute_expert_blob_layout(
                        m.hidden, sl.inter_start, sl.inter_len, lp.gate_type, lp.up_type, lp.down_type);
                    const uint64_t base = reinterpret_cast<uint64_t>(l.data);
                    slots.push_back(ds41_iq1m_abi::IqSlotDesc{
                        base + lay.gate_off, base + lay.up_off, base + lay.down_off, sl.inter_len, sf.weight
                    });
                }
                if (!backend_.run_routed_m1(r, layer, lp, x_norm, slots, started, partial[r].data()))
                    return set_err(err, "run_routed_m1 failed on cold shards");
            }
            if (!backend_.sync_rank(r)) return set_err(err, "sync_rank failed");
        }
    }

    // 4. Release all leases AFTER sync_rank() guarantees all downstream readers finished.
    leases.release_all();

    // 5. Issue best-effort next-layer guesses while links are idle.
    issue_next_layer_guesses(layer + 1, ids.data(), k);
    if (direct_sink) return true;

    // 6. TP3 BAR0 AllReduce (returns pure FFN delta; caller applies mHC hc_post or residual add).
    ffn_out.resize(m.hidden);
    for (uint32_t i = 0; i < m.hidden; ++i) {
        ffn_out[i] = partial[0][i] + partial[1][i] + partial[2][i];
    }
    return true;
}

bool Ds41Iq1mEngine::run_layer_ffn_batch(uint32_t layer, uint64_t step, uint32_t m_tokens,
                                         const std::vector<float>& x_norm, std::vector<float>& ffn_out,
                                         std::string* err) {
    const ModelMeta& m = plan_.meta;
    const LayerPlan& lp = plan_.layers[layer];
    const LayerHandles& lh = layer_h_[layer];
    const uint32_t k = std::min(m.top_k, m.n_experts);

    std::vector<RoutedPick> picks;
    picks.reserve(size_t(m_tokens) * k);
    for (uint32_t tok = 0; tok < m_tokens; ++tok) {
        std::vector<uint32_t> ids(k);
        std::vector<float> ws(k);
        if (!route_top_k(layer, x_norm.data() + size_t(tok) * m.hidden, ids.data(), ws.data()))
            return set_err(err,"batch router failed");
        if (routes_) routes_->row(step, layer, ids.data(), k);
        for (uint32_t j = 0; j < k; ++j) {
            picks.push_back(RoutedPick{tok, tok * k + j, ids[j], ws[j]});
        }
    }

    const DeduplicatedBatch batch = deduplicate_batch_routes(plan_, layer, picks);

    // Fetch all unique experts (resident + cold) up front.
    LeaseBundle leases(tier_);
    std::unordered_map<uint64_t, size_t> lease_map; // key = (eid << 2) | rank
    auto fetch_expert = [&](uint32_t eid) -> bool {
        for (uint32_t r = 0; r < kTpWorld; ++r) {
            const uint64_t lk = (uint64_t(eid) << 2) | r;
            if (lease_map.count(lk)) continue;
            size_t idx = 0;
            if (leases.fetch(ram::Key{layer, eid, r}, r, idx) != ram::Result::ok) return false;
            lease_map.emplace(lk, idx);
        }
        return true;
    };
    for (const auto& t : batch.resident_tasks)
        if (!fetch_expert(t.expert_id)) return set_err(err, "batch resident fetch failed");
    for (uint32_t eid : batch.unique_cold_experts)
        if (!fetch_expert(eid)) return set_err(err, "batch cold fetch failed");

    std::vector<float> partial[kTpWorld];
    for (uint32_t r = 0; r < kTpWorld; ++r) partial[r].assign(size_t(m_tokens) * m.hidden, 0.0f);

    for (uint32_t r = 0; r < kTpWorld; ++r) {
        bool started = false;
        if (lh.has_shexp) {
            if (!backend_.run_shared_expert(r, lh.shexp_gate[r], lh.shexp_up[r], lh.shexp_down[r],
                                            lh.shexp_inter[r], m.hidden, lp.swiglu_clamp_shexp,
                                            m_tokens, x_norm.data(), false, partial[r].data()))
                return set_err(err, "batch run_shared_expert failed");
            started = true;
        }
        auto run_group = [&](const std::vector<DeduplicatedBatch::TaskRef>& refs, bool res) -> bool {
            if (refs.empty()) return true;
            std::vector<ds41_iq1m_abi::IqBatchTask> tasks;
            tasks.reserve(refs.size());
            for (const auto& tr : refs) {
                const size_t lidx = lease_map.at((uint64_t(tr.expert_id) << 2) | r);
                if (!leases.wait_index(lidx)) return false;
                const ram::Lease& l = leases.items[lidx].lease;
                ExpertShardSlice sl{};
                compute_expert_slice(m.expert_ff, tr.expert_id, r, res, sl);
                const ExpertBlobLayout lay = compute_expert_blob_layout(
                    m.hidden, sl.inter_start, sl.inter_len, lp.gate_type, lp.up_type, lp.down_type);
                const uint64_t base = reinterpret_cast<uint64_t>(l.data);
                ds41_iq1m_abi::IqBatchTask tk = tr.task;
                tk.gate_ptr = base + lay.gate_off;
                tk.up_ptr = base + lay.up_off;
                tk.down_ptr = base + lay.down_off;
                tk.inter = sl.inter_len;
                tasks.push_back(tk);
            }
            if (!backend_.run_routed_batch(r, layer, lp, m_tokens, x_norm.data(), tasks, started, partial[r].data()))
                return false;
            started = true;
            return true;
        };
        if (!run_group(batch.resident_tasks, true)) return set_err(err, "batch resident compute failed");
        if (!run_group(batch.cold_tasks, false)) return set_err(err, "batch cold compute failed");
        if (!backend_.sync_rank(r)) return set_err(err, "batch sync_rank failed");
    }

    leases.release_all();
    ffn_out.resize(size_t(m_tokens) * m.hidden);
    for (size_t i = 0; i < ffn_out.size(); ++i) {
        ffn_out[i] = partial[0][i] + partial[1][i] + partial[2][i];
    }
    return true;
}

bool Ds41Iq1mEngine::compute_logits(const float* h_final, std::vector<float>& logits, std::string* err) {
    const ModelMeta& m = plan_.meta;
    std::vector<float> hn(m.hidden);
    rms_norm(h_final, output_norm_.empty() ? nullptr : output_norm_.data(),
             m.hidden, static_cast<float>(m.rms_eps > 0 ? m.rms_eps : 1e-20), hn.data());
    const uint32_t vocab = m.vocab_size ? m.vocab_size : (output_rows_[0] + output_rows_[1] + output_rows_[2]);
    logits.assign(vocab, 0.0f);
    Tp3DenseOp ops[kTpWorld];
    uint32_t n_ops = 0;
    for (uint32_t r = 0; r < kTpWorld; ++r) {
        if (!output_w_[r] || !output_rows_[r]) continue;
        ops[n_ops++] = Tp3DenseOp{
            r, output_type_, output_w_[r], output_rows_[r], m.hidden, 1u, 1u,
            hn.data(), logits.data() + output_row_off_[r]
        };
    }
    if (n_ops > 0 && !backend_.run_dense_tp3_parallel(ops, n_ops))
        return set_err(err, "output head parallel TP3 GEMV failed");
    return true;
}

bool Ds41Iq1mEngine::forward_m1(int32_t token_id, uint32_t pos, std::vector<float>& logits,
                                StepMetrics* metrics, std::string* err) {
    if (!loaded_) return set_err(err, "engine not loaded");
    const ModelMeta& m = plan_.meta;
    if (pos >= plan_.opt.max_context) return set_err(err, "position exceeds max_context");
    const auto t0 = std::chrono::steady_clock::now();
    const ram::Stats st0 = tier_.stats();
    const float eps = static_cast<float>(m.rms_eps > 0.0 ? m.rms_eps : 1e-20);

    std::vector<float> h(m.hidden, 0.0f);
    if (!cpu_embd_.empty()) {
        const uint32_t tid = static_cast<uint32_t>(std::max(0, token_id)) % std::max(1u, m.vocab_size);
        if (!GgufShardSet::decode_embedding_row(tid, m.vocab_size, m.hidden, embd_type_,
                                                cpu_embd_.data(), h.data(), err))
            return false;
    }

    std::vector<float> hc;
    float carry_pre[4] = {1.0f, 0.0f, 0.0f, 0.0f}; // $premix0 (vm_lower_ds41.cpp)
    if (has_mhc_) {
        hc.resize(4u * m.hidden);
        for (uint32_t c = 0; c < 4u; ++c) std::memcpy(hc.data() + size_t(c) * m.hidden, h.data(), m.hidden * sizeof(float));
    }

    const uint64_t step = step_counter_++;
    std::vector<float> collapsed(m.hidden), normed(m.hidden), delta(m.hidden);
    const bool peer=backend_.peer_post();
    PostFlow flow;
    if (peer && (!has_mhc_ || m.hidden!=5120 || backend_.hc_mode()==ComputeBackend::CsaMode::host ||
                 backend_.chain_mode()==ComputeBackend::CsaMode::host || !backend_.supports_async_ffn()))
        return set_err(err,"invalid peer post mode");
    // A direct peer edge never consumes a host delta. Supply disjoint
    // writable outputs for the ABI, reused only after all ranks retire.
    std::vector<float> sink;
    const char* direct=std::getenv("VJ_IQ_DIRECT");
    if (peer && direct && !std::strcmp(direct,"1")) sink.resize(kTpWorld*m.hidden);
    auto direct_sink=[&]() -> float* {return flow.direct() && !sink.empty()?sink.data():nullptr;};
    HcInputs fanout;
    HcInputs::Preparation prep;
    HcInputs* inputs=backend_.input_chain()?&fanout:nullptr;
    if (backend_.prepare_window() && (!inputs || !peer)) return set_err(err,"prepare requires peer fanout");
    if (inputs && (!has_mhc_ || m.hidden!=5120 || (m.q_lora_rank && m.q_lora_rank!=1280) ||
                   (m.key_len && m.key_len!=512) || backend_.hc_mode()==ComputeBackend::CsaMode::host))
        return set_err(err,"invalid input chain");
    float gate[384];
    const bool joined=backend_.ffn_chain();
    if (joined && (!has_mhc_ || m.hidden!=5120 || m.n_experts!=384 || !backend_.supports_async_ffn() ||
                   backend_.hc_mode()==ComputeBackend::CsaMode::host)) return set_err(err,"invalid FFN chain");
    auto site=[&](uint32_t layer,bool attn,const float* carry,float* pre,float* post,float* comb) {
        const auto& l=layer_h_[layer];
        const auto mode=backend_.hc_mode();
        if (mode!=ComputeBackend::CsaMode::device) {
            run_hc_site(hc,attn?l.hc_attn_fn:l.hc_ffn_fn,attn?l.hc_attn_scale:l.hc_ffn_scale,
                        attn?l.hc_attn_base:l.hc_ffn_base,pre,post,comb);
            hc_pre_collapse(hc.data(),carry,m.hidden,collapsed.data());
            const auto& norm=attn?l.attn_norm:l.ffn_norm;
            rms_norm(collapsed.data(),norm.empty()?nullptr:norm.data(),m.hidden,eps,normed.data());
        }
        if (mode==ComputeBackend::CsaMode::host) return true;
        float vals[24];
        HcSite h{attn?l.hc_a:l.hc_f,hc.data(),carry,m.hc_sinkhorn_iters?m.hc_sinkhorn_iters:20u,
                 float(m.hc_eps>0?m.hc_eps:1e-6),eps,vals,vals+4,vals+8,collapsed.data()};
        if (peer) {
            // Engram and final collapse are CPU consumers. Restore the
            // pre-FFN stream there and return that FFN normally on host.
            const bool push=attn || (layer+1<m.n_layers && !layer_h_[layer+1].has_engram);
            flow={attn,flow.push,push,mode==ComputeBackend::CsaMode::check,push?nullptr:hc.data()};
            h.flow=flow;
            const auto& fn=attn?l.hc_attn_fn:l.hc_ffn_fn;
            const auto& scale=attn?l.hc_attn_scale:l.hc_ffn_scale;
            const auto& base=attn?l.hc_attn_base:l.hc_ffn_base;
            if (fn.size()==24*20480 && scale.size()==3 && base.size()==24) {
                h.host_fn=fn.data(); h.host_scale=scale.data(); h.host_base=base.data();
            }
        }
        if (inputs && attn) {
            bool comp=l.has_comp && l.compress_ratio;
            bool gated=comp && l.compress_ratio>1 && l.has_comp_gate;
            inputs->weights[0]=l.attn_q_a; inputs->weights[1]=l.attn_kv;
            inputs->weights[2]=comp?l.comp_kv_w:0; inputs->weights[3]=gated?l.comp_gate_w:0;
            if (!inputs->valid() || l.attn_q_a_type!=uint32_t(GgmlType::Q8_0) || l.attn_kv_type!=uint32_t(GgmlType::Q8_0) ||
                (comp && (!l.comp_kv_w || l.comp_kv_type!=uint32_t(GgmlType::BF16))) ||
                (gated && (!l.comp_gate_w || l.comp_gate_type!=uint32_t(GgmlType::BF16))))
                return set_err(err,"unsupported HC input weights");
            inputs->prep=nullptr;
            inputs->may_skip_y=peer && mode==ComputeBackend::CsaMode::device && !l.has_comp && !l.has_idx_q;
            if (backend_.prepare_window() && !l.has_comp && !l.has_idx_q) {
                const auto& freq=l.compress_ratio ? compressed_inv_freq_ : sliding_inv_freq_;
                if (freq.size()<32 || !l.qa_rms || !l.kv_rms) return set_err(err,"missing prepare weights");
                prep.qa_weight=l.qa_rms; prep.kv_weight=l.kv_rms;
                prep.shadow=mode==ComputeBackend::CsaMode::check;
                for (unsigned i=0;i<32;++i) {
                    const float angle=float(pos)*freq[i];
                    prep.cs[2*i]=std::cos(angle); prep.cs[2*i+1]=std::sin(angle);
                }
                inputs->prep=&prep;
            }
            h.inputs=inputs;
        }
        if (joined && !attn) {
            if (!l.has_router || !l.router_w) return set_err(err,"missing chained router");
            h.router=l.router_w; h.logits=gate;
        }
        if (!backend_.hc_pre(h)) return set_err(err,"device HC pre failed");
        if (h.inputs && mode==ComputeBackend::CsaMode::check) {
            float ref[1280];
            for (unsigned j=0;j<inputs->count();++j) {
                unsigned n=j?512:1280;
                auto type=j<2?GgmlType::Q8_0:GgmlType::BF16;
                if (!backend_.run_dense_gemv(0,uint32_t(type),inputs->weights[j],n,5120,1,h.y,false,ref) ||
                    std::memcmp(ref,inputs->data+HcInputs::offset(j),n*sizeof(float)))
                    return set_err(err,"local input mismatch: projection "+std::to_string(j));
            }
        }
        if (h.router && mode==ComputeBackend::CsaMode::check) {
            float ref[384];
            if (!backend_.run_dense_gemv(0,uint32_t(GgmlType::BF16),h.router,384,5120,1,h.y,false,ref) ||
                std::memcmp(ref,gate,sizeof(ref))) return set_err(err,"local router mismatch");
        }
        if (mode==ComputeBackend::CsaMode::check) {
            auto rel=[](const float* x,const float* y,unsigned n) {
                double d=0,b=0;
                for (unsigned i=0;i<n;++i) { double a=double(x[i])-y[i]; d+=a*a; b+=double(x[i])*x[i]; }
                return std::sqrt(d/std::max(b,1e-30));
            };
            double p=rel(pre,h.pre,4),q=rel(post,h.post,4),c=rel(comb,h.comb,16),y=rel(normed.data(),h.y,m.hidden);
            std::fprintf(stderr,"MEASURED HC pos=%u layer=%u attn=%d relL2=%.8g %.8g %.8g %.8g\n",pos,layer,int(attn),p,q,c,y);
            if (!(p<=1e-4 && q<=1e-4 && c<=1e-4 && y<=1e-4)) return set_err(err,"local HC mismatch");
        }
        std::copy_n(h.pre,4,pre); std::copy_n(h.post,4,post); std::copy_n(h.comb,16,comb);
        if (!h.inputs || !h.inputs->prep || h.inputs->prep->shadow) normed.swap(collapsed);
        return true;
    };
    for (uint32_t L = 0; L < m.n_layers; ++L) {
        const LayerHandles& lh = layer_h_[L];
        if (peer && (!lh.has_hc_attn || !lh.has_hc_ffn || !lh.has_attn)) return set_err(err,"missing peer site");
        if (lh.has_engram && engram_provider_fn_ && has_mhc_) {
            if (!run_layer_engram_tok(L, token_id, pos, hc, err)) return false;
        }
        float apre[4] = {1.0f, 0.0f, 0.0f, 0.0f}, apost[4] = {}, acomb[16] = {};
        if (has_mhc_ && lh.has_hc_attn) {
            if (!site(L,true,carry_pre,apre,apost,acomb)) return false;
        } else if (lh.has_attn) {
            rms_norm(h.data(),lh.attn_norm.empty()?nullptr:lh.attn_norm.data(),m.hidden,eps,normed.data());
        }
        if (lh.has_attn) {
            if (inputs && !lh.has_hc_attn) return set_err(err,"missing attention HC");
            if (!run_layer_attn_tok(L,pos,normed.data(),delta,err,inputs,direct_sink())) return false;
            if (has_mhc_ && lh.has_hc_attn) {
                if (!flow.direct()) hc_post_update(delta.data(),hc.data(),apost,acomb,m.hidden);
            }
            else for (uint32_t i = 0; i < m.hidden; ++i) h[i] += delta[i];
        }

        float fpre[4] = {1.0f, 0.0f, 0.0f, 0.0f}, fpost[4] = {}, fcomb[16] = {};
        if (has_mhc_ && lh.has_hc_ffn) {
            if (!site(L,false,lh.has_hc_attn?apre:carry_pre,fpre,fpost,fcomb)) return false;
        } else {
            rms_norm(h.data(),lh.ffn_norm.empty()?nullptr:lh.ffn_norm.data(),m.hidden,eps,normed.data());
        }
        if (joined && !lh.has_hc_ffn) return set_err(err,"missing chained HC");
        if (!run_layer_ffn_m1(L,step,normed.data(),joined?gate:nullptr,delta,err,direct_sink())) return false;
        if (has_mhc_ && lh.has_hc_ffn) {
            if (!flow.direct()) hc_post_update(delta.data(),hc.data(),fpost,fcomb,m.hidden);
            std::memcpy(carry_pre, fpre, sizeof(carry_pre));
        } else {
            for (uint32_t i = 0; i < m.hidden; ++i) h[i] += delta[i];
        }
    }
    if (has_mhc_) hc_pre_collapse(hc.data(), carry_pre, m.hidden, h.data());
    if (!compute_logits(h.data(), logits, err)) return false;
    seq_pos_ = pos + 1;

    if (metrics) {
        const ram::Stats st1 = tier_.stats();
        metrics->step = step;
        metrics->tokens = 1;
        metrics->tier_requests_delta = st1.requests - st0.requests;
        metrics->tier_hits_delta = st1.hits - st0.hits;
        metrics->tier_copies_delta = st1.copies - st0.copies;
        metrics->tier_bytes_delta = st1.bytes - st0.bytes;
        metrics->tier_wait_ns_delta = st1.wait_ns - st0.wait_ns;
        metrics->wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }
    return true;
}

bool Ds41Iq1mEngine::forward_batch(const int32_t* token_ids, uint32_t m_tokens, uint32_t pos0,
                                   std::vector<float>& logits, bool all_logits,
                                   StepMetrics* metrics, std::string* err) {
    if (!loaded_) return set_err(err, "engine not loaded");
    if (!token_ids || m_tokens == 0 || m_tokens > ds41_iq1m_abi::kMaxBatchM)
        return set_err(err, "forward_batch: m_tokens must be in 1..6");
    if (pos0 > plan_.opt.max_context || m_tokens > plan_.opt.max_context-pos0)
        return set_err(err, "forward_batch: exceeds max_context");
    if (m_tokens == 1 && !all_logits) return forward_m1(token_ids[0], pos0, logits, metrics, err);
    if (backend_.index_mode()!=ComputeBackend::CsaMode::host) return set_err(err,"device index requires token-major M1");

    const ModelMeta& m = plan_.meta;
    const auto t0 = std::chrono::steady_clock::now();
    const ram::Stats st0 = tier_.stats();
    const float eps = static_cast<float>(m.rms_eps > 0.0 ? m.rms_eps : 1e-20);

    std::vector<float> h(size_t(m_tokens) * m.hidden, 0.0f);
    if (!cpu_embd_.empty()) {
        for (uint32_t i = 0; i < m_tokens; ++i) {
            const uint32_t tid = static_cast<uint32_t>(std::max(0, token_ids[i])) % std::max(1u, m.vocab_size);
            if (!GgufShardSet::decode_embedding_row(tid, m.vocab_size, m.hidden, embd_type_,
                                                    cpu_embd_.data(), h.data() + size_t(i) * m.hidden, err))
                return false;
        }
    }

    std::vector<std::vector<float>> hc(m_tokens);
    std::vector<std::array<float, 4>> carry_pre(m_tokens, {1.0f, 0.0f, 0.0f, 0.0f});
    if (has_mhc_) {
        for (uint32_t i = 0; i < m_tokens; ++i) {
            hc[i].resize(4u * m.hidden);
            for (uint32_t c = 0; c < 4u; ++c)
                std::memcpy(hc[i].data() + size_t(c) * m.hidden, h.data() + size_t(i) * m.hidden, m.hidden * sizeof(float));
        }
    }

    const uint64_t step = step_counter_++;
    // A selector fans out to later layers, not to later tokens. In layer
    // order save its per-row result and the two-level candidate mask. Only
    // one selector source is live (last source <= current layer).
    std::vector<std::vector<int32_t>> picks(m_tokens);
    std::vector<std::vector<uint8_t>> masks(m_tokens);
    std::vector<float> ffn_in(size_t(m_tokens) * m.hidden), ffn_out;
    std::vector<float> collapsed(m.hidden), normed(m.hidden), attn_delta(m.hidden);

    for (uint32_t L = 0; L < m.n_layers; ++L) {
        const LayerHandles& lh = layer_h_[L];
        std::vector<std::array<float, 4>> fpre_b(m_tokens), fpost_b(m_tokens);
        std::vector<std::array<float, 16>> fcomb_b(m_tokens);

        for (uint32_t i = 0; i < m_tokens; ++i) {
            if (lh.sel_source_layer>=0 && uint32_t(lh.sel_source_layer)<L)
                layer_h_[lh.sel_source_layer].sel_indices=picks[i];
            if (lh.has_engram && engram_provider_fn_ && has_mhc_) {
                if (!run_layer_engram_tok(L, token_ids[i], pos0 + i, hc[i], err)) return false;
            }
            float apre[4] = {1.0f, 0.0f, 0.0f, 0.0f}, apost[4] = {}, acomb[16] = {};
            if (has_mhc_ && lh.has_hc_attn) {
                run_hc_site(hc[i], lh.hc_attn_fn, lh.hc_attn_scale, lh.hc_attn_base, apre, apost, acomb);
                hc_pre_collapse(hc[i].data(), carry_pre[i].data(), m.hidden, collapsed.data());
            } else {
                std::memcpy(collapsed.data(), h.data() + size_t(i) * m.hidden, m.hidden * sizeof(float));
            }
            if (lh.has_attn) {
                rms_norm(collapsed.data(), lh.attn_norm.empty() ? nullptr : lh.attn_norm.data(),
                         m.hidden, eps, normed.data());
                if (lh.has_idx_q) cand_mask_.swap(masks[i]);
                if (!run_layer_attn_tok(L, pos0 + i, normed.data(), attn_delta, err)) return false;
                if (lh.has_idx_q) {
                    picks[i]=lh.sel_indices;
                    cand_mask_.swap(masks[i]);
                }
                if (has_mhc_ && lh.has_hc_attn) hc_post_update(attn_delta.data(), hc[i].data(), apost, acomb, m.hidden);
                else for (uint32_t d = 0; d < m.hidden; ++d) h[size_t(i) * m.hidden + d] += attn_delta[d];
            }

            if (has_mhc_ && lh.has_hc_ffn) {
                run_hc_site(hc[i], lh.hc_ffn_fn, lh.hc_ffn_scale, lh.hc_ffn_base,
                            fpre_b[i].data(), fpost_b[i].data(), fcomb_b[i].data());
                hc_pre_collapse(hc[i].data(), lh.has_hc_attn ? apre : carry_pre[i].data(), m.hidden, collapsed.data());
            } else {
                std::memcpy(collapsed.data(), h.data() + size_t(i) * m.hidden, m.hidden * sizeof(float));
            }
            rms_norm(collapsed.data(), lh.ffn_norm.empty() ? nullptr : lh.ffn_norm.data(),
                     m.hidden, eps, ffn_in.data() + size_t(i) * m.hidden);
        }

        if (!run_layer_ffn_batch(L, step, m_tokens, ffn_in, ffn_out, err)) return false;
        for (uint32_t i = 0; i < m_tokens; ++i) {
            if (has_mhc_ && lh.has_hc_ffn) {
                hc_post_update(ffn_out.data() + size_t(i) * m.hidden, hc[i].data(),
                               fpost_b[i].data(), fcomb_b[i].data(), m.hidden);
                carry_pre[i] = fpre_b[i];
            } else {
                for (uint32_t d = 0; d < m.hidden; ++d)
                    h[size_t(i) * m.hidden + d] += ffn_out[size_t(i) * m.hidden + d];
            }
        }
    }
    cand_mask_=std::move(masks.back());
    if (has_mhc_) {
        for (uint32_t i = 0; i < m_tokens; ++i)
            hc_pre_collapse(hc[i].data(), carry_pre[i].data(), m.hidden, h.data() + size_t(i) * m.hidden);
    }

    if (all_logits) {
        logits.clear();
        for (uint32_t i = 0; i < m_tokens; ++i) {
            std::vector<float> lt;
            if (!compute_logits(h.data() + size_t(i) * m.hidden, lt, err)) return false;
            logits.insert(logits.end(), lt.begin(), lt.end());
        }
    } else {
        if (!compute_logits(h.data() + size_t(m_tokens - 1) * m.hidden, logits, err)) return false;
    }
    seq_pos_ = pos0 + m_tokens;

    if (metrics) {
        const ram::Stats st1 = tier_.stats();
        metrics->step = step;
        metrics->tokens = m_tokens;
        metrics->tier_requests_delta = st1.requests - st0.requests;
        metrics->tier_hits_delta = st1.hits - st0.hits;
        metrics->tier_copies_delta = st1.copies - st0.copies;
        metrics->tier_bytes_delta = st1.bytes - st0.bytes;
        metrics->tier_wait_ns_delta = st1.wait_ns - st0.wait_ns;
        metrics->wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }
    return true;
}

bool Ds41Iq1mEngine::prefill(const std::vector<int32_t>& prompt_tokens, std::vector<float>& last_logits,
                             StepMetrics* metrics, std::string* err) {
    if (prompt_tokens.empty()) return set_err(err, "prefill: empty prompt");
    if (prompt_tokens.size() > plan_.opt.max_context) return set_err(err, "prefill: prompt exceeds max_context");
    reset_sequence();
    const auto t0 = std::chrono::steady_clock::now();
    const ram::Stats st0 = tier_.stats();

    const auto chunks = plan_prefill_chunks(static_cast<uint32_t>(prompt_tokens.size()), plan_.opt.prefill_chunk_m);
    for (const auto& ch : chunks) {
        if (!forward_batch(prompt_tokens.data() + ch.start, ch.count, ch.start, last_logits, false, nullptr, err))
            return false;
    }
    if (metrics) {
        const ram::Stats st1 = tier_.stats();
        metrics->tokens = static_cast<uint32_t>(prompt_tokens.size());
        metrics->tier_requests_delta = st1.requests - st0.requests;
        metrics->tier_hits_delta = st1.hits - st0.hits;
        metrics->tier_copies_delta = st1.copies - st0.copies;
        metrics->tier_bytes_delta = st1.bytes - st0.bytes;
        metrics->tier_wait_ns_delta = st1.wait_ns - st0.wait_ns;
        metrics->wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }
    return true;
}

ModelInfo Ds41Iq1mEngine::model_info() const {
    return ModelInfo{
        plan_.meta.name.empty() ? "deepseek-v4.1-flash-1214-iq1m" : plan_.meta.name,
        plan_.meta.arch.empty() ? "deepseek41" : plan_.meta.arch,
        static_cast<uint32_t>(plan_.opt.max_context),
        plan_.meta.vocab_size,
        "GSQ-RCO-IQ1_M TP3 + RAM-Tier"
    };
}

std::string Ds41Iq1mEngine::format_chat(const std::vector<ChatMessage>& messages) const {
    std::string out;
    for (const auto& msg : messages) {
        if (msg.role == "system") out += "<｜System｜>" + msg.content;
        else if (msg.role == "user") out += "<｜User｜>" + msg.content;
        else if (msg.role == "assistant") out += "<｜Assistant｜>" + msg.content + "<｜end▁of▁sentence｜>";
    }
    out += "<｜Assistant｜>";
    return out;
}

void Ds41Iq1mEngine::generate(const std::vector<int32_t>& prompt_tokens,
                              const GenerationParams& params,
                              const TokenCallback& on_token) {
    if (!loaded_ || prompt_tokens.empty()) return;
    std::vector<float> logits;
    StepMetrics pm{};
    std::string err;
    if (!prefill(prompt_tokens, logits, &pm, &err)) return;

    const int32_t max_tok = (params.max_tokens > 0) ? params.max_tokens : 64;
    const int32_t eos = tok_.eos_id();
    const auto dec_t0 = std::chrono::steady_clock::now();

    for (int32_t step = 0; step < max_tok; ++step) {
        const int32_t next_id = static_cast<int32_t>(
            std::distance(logits.begin(), std::max_element(logits.begin(), logits.end())));
        const bool is_eos = (eos >= 0 && next_id == eos) || (step + 1 >= max_tok);

        TokenEvent ev{};
        ev.token_id = next_id;
        ev.text = (next_id >= 0 && static_cast<size_t>(next_id) < tok_.vocab_size())
                      ? tok_.decode({next_id}) : std::string();
        ev.is_eos = is_eos;
        ev.prompt_tokens = static_cast<uint32_t>(prompt_tokens.size());
        ev.completion_tokens = static_cast<uint32_t>(step + 1);
        ev.prefill_ms = pm.wall_ms;
        ev.decode_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - dec_t0).count();
        if (!on_token(ev) || is_eos) break;

        if (!forward_m1(next_id, seq_pos_, logits, nullptr, &err)) break;
    }
}

namespace {

// Self-contained owning IEngine wrapper for serve::EngineRegistry CPU provider (zero leaks; exact destruction order).
class OwnedCpuDs41Engine final : public IEngine {
public:
    bool init(const serve::EngineSpec& spec, std::string* err) {
        GgufShardSet shards;
        if (!shards.open_all_shards(spec.model_path, err)) return false;
        PlanOptions opt;
        if (spec.context >= 256) opt.max_context = spec.context;
        Ds41Iq1mPlan plan;
        if (!build_plan(shards, opt, plan, err)) return false;

        std::vector<ram::Slot> slots;
        slot_storage_.clear();
        const uint32_t n_slots = 12;
        for (uint32_t r = 0; r < kTpWorld; ++r) {
            const size_t sz = std::max<size_t>(plan.cold_slot_min_bytes[r], 65536u);
            for (uint32_t s = 0; s < n_slots; ++s) {
                slot_storage_.emplace_back(sz, 0);
                slots.push_back(ram::Slot{r, slot_storage_.back().data(), sz});
            }
        }
        cache_ = std::make_unique<ram::Cache>(io_, slots, std::vector<double>{14.06, 7.16, 14.07});
        engine_ = std::make_unique<Ds41Iq1mEngine>(backend_, *cache_);
        return engine_->load(shards, plan, err);
    }

    ModelInfo model_info() const override { return engine_->model_info(); }
    const BpeTokenizer& tokenizer() const override { return engine_->tokenizer(); }
    std::string format_chat(const std::vector<ChatMessage>& messages) const override {
        return engine_->format_chat(messages);
    }
    void generate(const std::vector<int32_t>& prompt_tokens,
                  const GenerationParams& params,
                  const TokenCallback& on_token) override {
        engine_->generate(prompt_tokens, params, on_token);
    }

private:
    CpuTp3Backend backend_{true}; // exact FP32-ref default (UPDATE 13 Item B)
    ram::Blocking io_;
    std::vector<std::vector<uint8_t>> slot_storage_;
    std::unique_ptr<ram::Cache> cache_;
    std::unique_ptr<Ds41Iq1mEngine> engine_;
};

} // namespace

serve::EngineProvider Ds41Iq1mEngine::make_serve_provider(serve::EngineProvider gpu_provider) {
    return [gpu_provider = std::move(gpu_provider)](const serve::EngineSpec& spec,
                                                    serve::EngineHandle& out,
                                                    std::string* err) -> bool {
        if (spec.backend_name == "cpu") {
            auto eng = std::make_unique<OwnedCpuDs41Engine>();
            if (!eng->init(spec, err)) return false;
            out.description = "deepseek41-iq1m-cpu-tp3 (ctx=" + std::to_string(spec.context) + ")";
            out.engine = std::move(eng);
            return true;
        }
        if (gpu_provider) return gpu_provider(spec, out, err);
        if (err) {
            *err = "deepseek41 GPU provider requires 3x MI50 RamEngine+KfdTp3Backend attachment "
                   "(use backend_name=\"cpu\" for offline CPU execution)";
        }
        return false;
    };
}

} // namespace vegajet::ds41_iq1m

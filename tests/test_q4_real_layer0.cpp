// SPDX-License-Identifier: AGPL-3.0-only
// Real-weights Layer-0 CPU parity test on unsloth/Qwen4-35B-A3B-GGUF UD-Q4_K_XL:
// Compares our exact GPU kernels (running verbatim on CPU SIMT emu.hpp with repacked
// Q8_0 / Q4_K / Q5_K / Q6_K / F32 / IQ4_NL weights) against exact float32 GGML dequantization!
// Memory footprint: < 600 MB anonymous RAM (only layer 0 materialized from mmap'd GGUF).
#define Q4_EMU
#include "ops/kernels/q4/vj_q4_gemv.hip"
#include "ops/kernels/q4/vj_q4_hc_ple.hip"
#include "ops/kernels/q4/vj_q4_lin_attn.hip"
#include "ops/kernels/q4/vj_q4_moe.hip"
#include "ops/kernels/q4/vj_q4_kquant.hip"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "core/gguf_reader.hpp"
#include "tools/q4/q4_gguf_repack.hpp"

using namespace vegajet::q4;

static uint64_t addr(const void* p) { return reinterpret_cast<uint64_t>(p); }

static double cos_sim(const std::vector<float>& a, const std::vector<float>& b) {
    assert(a.size() == b.size());
    double dot = 0, na = 0, nb = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += double(a[i]) * double(b[i]);
        na += double(a[i]) * double(a[i]);
        nb += double(b[i]) * double(b[i]);
    }
    return dot / (std::sqrt(na * nb) + 1e-12);
}

static float max_abs(const std::vector<float>& a, const std::vector<float>& b) {
    float d = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) d = std::max(d, std::fabs(a[i] - b[i]));
    return d;
}

static float silu_h(float x) { return x / (1.0f + std::exp(-x)); }
static float sigm_h(float x) { return 1.0f / (1.0f + std::exp(-x)); }
static float sp_h(float x) { return x > 20.0f ? x : std::log1p(std::exp(x)); }

struct RepackedMat {
    uint32_t rows = 0, cols = 0;
    WFormat fmt = kWFmtQ8;
    std::vector<uint8_t> wq;
    std::vector<uint32_t> wh;
    std::vector<uint16_t> wd16;
    std::vector<uint32_t> wd32;
    std::vector<float> f32; // exact GGML f32 dequant for CPU reference
};

static std::vector<float> read_f32(vegajet::GgufFile& gf, const std::string& name) {
    const auto* t = gf.tensor(name);
    if (!t) { std::fprintf(stderr, "missing %s\n", name.c_str()); std::exit(1); }
    const uint8_t* p = gf.tensor_data(*t);
    std::vector<float> out(t->n_elems());
    if (t->type == uint32_t(vegajet::GgmlType::F32)) std::memcpy(out.data(), p, out.size() * 4);
    else if (t->type == uint32_t(vegajet::GgmlType::F16)) {
        const uint16_t* h = reinterpret_cast<const uint16_t*>(p);
        for (size_t i = 0; i < out.size(); ++i) out[i] = f16_to_f32(h[i]);
    } else { std::fprintf(stderr, "bad f32 type %u for %s\n", t->type, name.c_str()); std::exit(1); }
    gf.release(p, t->n_bytes());
    return out;
}

static RepackedMat read_q8_mat(vegajet::GgufFile& gf, const std::string& name, const std::vector<uint32_t>& rows = {}) {
    const auto* t = gf.tensor(name);
    if (!t) { std::fprintf(stderr, "missing %s\n", name.c_str()); std::exit(1); }
    assert(t->type == uint32_t(vegajet::GgmlType::Q8_0));
    const uint32_t K = uint32_t(t->ne[0]);
    const uint32_t R_all = uint32_t(t->ne[1]);
    const uint32_t R = rows.empty() ? R_all : uint32_t(rows.size());
    const uint8_t* p = gf.tensor_data(*t);
    const size_t rb = (K / 32u) * 34u;
    RepackedMat m;
    m.rows = R; m.cols = K; m.fmt = kWFmtQ8;
    m.wq.resize(size_t(R) * K);
    m.wd16.resize(size_t(R) * (K / 32u));
    m.f32.resize(size_t(R) * K);
    for (uint32_t i = 0; i < R; ++i) {
        const uint32_t sr = rows.empty() ? i : rows[i];
        repack_row_q8_0(p + size_t(sr) * rb, K, m.wq.data() + size_t(i) * K, m.wd16.data() + size_t(i) * (K / 32u));
        decode_row_q8_0(p + size_t(sr) * rb, K, m.f32.data() + size_t(i) * K);
    }
    gf.release(p, t->n_bytes());
    return m;
}

static void matvec_f32(const std::vector<float>& W, uint32_t R, uint32_t K, const float* x, float* y) {
    for (uint32_t r = 0; r < R; ++r) {
        double s = 0.0;
        const float* wr = W.data() + size_t(r) * K;
        for (uint32_t k = 0; k < K; ++k) s += double(wr[k]) * double(x[k]);
        y[r] = float(s);
    }
}

static void rms_norm_grouped(const float* x, const float* w, uint32_t gdim, uint32_t ng, float eps, float* y) {
    for (uint32_t g = 0; g < ng; ++g) {
        double ss = 0.0;
        for (uint32_t i = 0; i < gdim; ++i) { const double v = x[g * gdim + i]; ss += v * v; }
        const float inv = 1.0f / std::sqrt(float(ss / gdim) + eps);
        for (uint32_t i = 0; i < gdim; ++i) y[g * gdim + i] = x[g * gdim + i] * inv * w[g * gdim + i];
    }
}

int main(int argc, char** argv) {
    const std::string path = (argc > 1)
        ? argv[1]
        : "models/qwen4/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.g" "guf";
    const int32_t tok = (argc > 2) ? std::stoi(argv[2]) : 9707;

    vegajet::GgufFile gf;
    if (!gf.open(path)) { std::fprintf(stderr, "open failed: %s\n", gf.error().c_str()); return 1; }
    double eps_d = 1e-6;
    gf.get_arch_f64("attention.layer_norm_rms_epsilon", eps_d);
    const float eps = float(eps_d);
    std::printf("Opened %s (arch=%s, eps=%.1e, tok=%d)\n", path.c_str(), gf.architecture().c_str(), eps, tok);

    // 1. Token embedding (IQ4_NL)
    std::vector<float> emb(kD);
    {
        const auto* t = gf.tensor("token_embd.weight");
        assert(t && t->type == uint32_t(vegajet::GgmlType::IQ4_NL));
        const uint8_t* p = gf.tensor_data(*t);
        const size_t rb = (kD / 32u) * 18u;
        decode_row_iq4_nl(p + size_t(tok) * rb, kD, emb.data());
        gf.release(p, t->n_bytes());
    }
    std::vector<float> res_ref(kHcDim), res_gpu(kHcDim);
    for (uint32_t s = 0; s < kHc; ++s) {
        std::memcpy(res_ref.data() + s * kD, emb.data(), kD * 4);
        std::memcpy(res_gpu.data() + s * kD, emb.data(), kD * 4);
    }

    // Helper: run one HC mixer on ref (f32) and GPU emu (Q8)
    auto run_hc = [&](const std::string& pfx, const std::vector<float>& r_ref, const std::vector<float>& r_gpu,
                      std::vector<float>& mix_ref, std::vector<float>& inj_ref,
                      std::vector<float>& mix_gpu, std::vector<float>& inj_gpu,
                      std::vector<int8_t>& mix_xq, std::vector<float>& mix_xd, std::vector<int32_t>& mix_xs) {
        auto nw = read_f32(gf, pfx + "norm.weight");
        auto dn = read_q8_mat(gf, pfx + "down_inject.weight");
        auto up = read_q8_mat(gf, pfx + "up.weight");

        // CPU F32 reference
        std::vector<float> xn_r(kHcDim), raw_r(260), lo_r(256), gate_r(kHcDim);
        rms_norm_grouped(r_ref.data(), nw.data(), kD, kHc, eps, xn_r.data());
        matvec_f32(dn.f32, 260, kHcDim, xn_r.data(), raw_r.data());
        for (uint32_t i = 0; i < 256; ++i) lo_r[i] = silu_h(raw_r[i] * 0.25f);
        inj_ref.resize(4);
        for (uint32_t s = 0; s < 4; ++s) inj_ref[s] = 2.0f * sigm_h(raw_r[256 + s] * 0.25f);
        matvec_f32(up.f32, kHcDim, 256, lo_r.data(), gate_r.data());
        mix_ref.assign(kD, 0.0f);
        for (uint32_t s = 0; s < 4; ++s)
            for (uint32_t j = 0; j < kD; ++j)
                mix_ref[j] += 0.25f * xn_r[s * kD + j] * sigm_h(gate_r[s * kD + j]);

        // GPU emu kernels
        std::vector<float> xn_g(kHcDim), raw_g(260), xd_g(256);
        std::vector<int8_t> xq_g(kHcDim);
        std::vector<int32_t> xs_g(256);
        NormQ8KA nka{addr(r_gpu.data()), addr(nw.data()), addr(xn_g.data()),
                     addr(xq_g.data()), addr(xd_g.data()), addr(xs_g.data()), 1, kHcDim, kD, kHc, eps, 0};
        emu::launch(kHc, 1, 1, 256, [&] { vj_q4_norm_q8(nka); });
        GemvKA dka{addr(dn.wq.data()), addr(dn.wd16.data()), addr(xq_g.data()), addr(xd_g.data()), addr(xs_g.data()),
                   addr(raw_g.data()), 260, kHcDim, 1, kHcDim, 260, kWFmtQ8, 0, 1};
        emu::launch(260, 1, 1, 256, [&] { vj_q4_gemv_m1_q8_4w(dka); });
        inj_gpu.assign(4, 0.0f);
        mix_gpu.assign(kD, 0.0f);
        mix_xq.assign(kD, 0); mix_xd.assign(64, 0.0f); mix_xs.assign(64, 0);
        HcUpMixKA uka{addr(up.wq.data()), addr(up.wd16.data()), addr(raw_g.data()), addr(inj_gpu.data()),
                      addr(xn_g.data()), addr(mix_gpu.data()),
                      addr(mix_xq.data()), addr(mix_xd.data()), addr(mix_xs.data()), 1, 260, kWFmtQ8, 0};
        emu::launch(64, 1, 1, 256, [&] { vj_q4_hc_up_mix_q8(uka); });
    };

    // 2. Layer 0 HC Attn + Linear Attention (Gated DeltaNet)
    std::vector<float> mix_r, inj_r, mix_g, inj_g, mix_xd;
    std::vector<int8_t> mix_xq;
    std::vector<int32_t> mix_xs;
    run_hc("blk.0.hc_attn_", res_ref, res_gpu, mix_r, inj_r, mix_g, inj_g, mix_xq, mix_xd, mix_xs);
    const double c_hc1 = cos_sim(mix_g, mix_r);
    std::printf("blk.0 hc_attn:  cos=%.7f  max_diff=%.2e  inj_diff=%.2e\n", c_hc1, max_abs(mix_g, mix_r), max_abs(inj_g, inj_r));
    assert(c_hc1 > 0.9999);

    auto tiled_head = [](uint32_t h_grp) -> uint32_t { return (h_grp >> 1) + ((h_grp & 1u) << 4); };
    std::vector<uint32_t> qkv_rows, z_rows, a_rows, b_rows;
    for (uint32_t i = 0; i < 4096; ++i) qkv_rows.push_back(i);
    for (uint32_t h = 0; h < 32; ++h) {
        const uint32_t ht = tiled_head(h);
        for (uint32_t d = 0; d < 128; ++d) qkv_rows.push_back(4096 + ht * 128 + d);
        for (uint32_t d = 0; d < 128; ++d) z_rows.push_back(8192 + ht * 128 + d);
        b_rows.push_back(ht);
        a_rows.push_back(32 + ht);
    }
    auto lin_qkv = read_q8_mat(gf, "blk.0.attn_qkv_gate.weight", qkv_rows);
    auto lin_z = read_q8_mat(gf, "blk.0.attn_qkv_gate.weight", z_rows);
    auto lin_b = read_q8_mat(gf, "blk.0.ssm_beta_alpha.weight", b_rows);
    auto lin_a = read_q8_mat(gf, "blk.0.ssm_beta_alpha.weight", a_rows);
    auto cw_all = read_f32(gf, "blk.0.ssm_conv1d.weight");
    std::vector<float> cw(8192 * 4);
    for (uint32_t i = 0; i < 8192; ++i) std::memcpy(cw.data() + i * 4, cw_all.data() + qkv_rows[i] * 4, 16);
    auto dt_all = read_f32(gf, "blk.0.ssm_dt.bias");
    auto sa_all = read_f32(gf, "blk.0.ssm_a");
    std::vector<float> dt(32), sa(32);
    for (uint32_t h = 0; h < 32; ++h) { dt[h] = dt_all[tiled_head(h)]; sa[h] = sa_all[tiled_head(h)]; }
    auto snorm = read_f32(gf, "blk.0.ssm_norm.weight");

    // ssm_out with tiled->grouped column perm
    RepackedMat lin_out;
    lin_out.rows = kD; lin_out.cols = 4096; lin_out.fmt = kWFmtQ8;
    lin_out.wq.resize(kD * 4096); lin_out.wd16.resize(kD * 128); lin_out.f32.resize(kD * 4096);
    {
        const auto* t = gf.tensor("blk.0.ssm_out.weight");
        const uint8_t* p = gf.tensor_data(*t);
        std::vector<uint8_t> tq(4096); std::vector<uint16_t> td(128); std::vector<float> tf(4096);
        for (uint32_t r = 0; r < kD; ++r) {
            repack_row_q8_0(p + size_t(r) * 128u * 34u, 4096, tq.data(), td.data());
            decode_row_q8_0(p + size_t(r) * 128u * 34u, 4096, tf.data());
            for (uint32_t h = 0; h < 32; ++h) {
                const uint32_t ht = tiled_head(h);
                std::memcpy(lin_out.wq.data() + r * 4096 + h * 128, tq.data() + ht * 128, 128);
                std::memcpy(lin_out.wd16.data() + r * 128 + h * 4, td.data() + ht * 4, 8);
                std::memcpy(lin_out.f32.data() + r * 4096 + h * 128, tf.data() + ht * 128, 128 * 4);
            }
        }
        gf.release(p, t->n_bytes());
    }

    // CPU F32 linear attention step (token 0 -> conv history = 0, S = 0)
    std::vector<float> qkv_r(8192), z_r(4096), a_r(32), b_r(32);
    matvec_f32(lin_qkv.f32, 8192, kD, mix_r.data(), qkv_r.data());
    matvec_f32(lin_z.f32, 4096, kD, mix_r.data(), z_r.data());
    matvec_f32(lin_a.f32, 32, kD, mix_r.data(), a_r.data());
    matvec_f32(lin_b.f32, 32, kD, mix_r.data(), b_r.data());
    for (uint32_t c = 0; c < 8192; ++c) qkv_r[c] = silu_h(cw[c * 4 + 3] * qkv_r[c]);
    for (uint32_t h = 0; h < 32; ++h) {
        double ss = 0;
        for (uint32_t i = 0; i < 128; ++i) ss += double(qkv_r[h * 128 + i]) * qkv_r[h * 128 + i];
        const float inv = 1.0f / std::sqrt(float(ss) + eps);
        for (uint32_t i = 0; i < 128; ++i) qkv_r[h * 128 + i] *= inv;
    }
    std::vector<float> y_attn_r(4096);
    const float qscale = 1.0f / std::sqrt(128.0f);
    for (uint32_t hv = 0; hv < 32; ++hv) {
        const uint32_t hk = hv >> 1;
        const float beta = sigm_h(b_r[hv]);
        // S starts at 0 -> S_new = (beta * v) outer k -> out = (S_new @ q) * qscale = beta * (k.q) * qscale * v
        double kq = 0.0;
        for (uint32_t i = 0; i < 128; ++i) kq += double(qkv_r[2048 + hk * 128 + i]) * qkv_r[hk * 128 + i];
        std::vector<float> ov(128);
        double ss = 0.0;
        for (uint32_t i = 0; i < 128; ++i) {
            ov[i] = float(beta * kq * qscale) * qkv_r[4096 + hv * 128 + i];
            ss += double(ov[i]) * ov[i];
        }
        const float inv = 1.0f / std::sqrt(float(ss / 128.0) + eps);
        for (uint32_t i = 0; i < 128; ++i) y_attn_r[hv * 128 + i] = ov[i] * inv * snorm[i] * sigm_h(z_r[hv * 128 + i]);
    }
    std::vector<float> attn_out_r(kD);
    matvec_f32(lin_out.f32, kD, 4096, y_attn_r.data(), attn_out_r.data());

    // GPU emu linear attention step
    std::vector<float> qkv_g(8192), z_g(4096), a_g(32), b_g(32), attn_out_g(kD);
    auto run_gemv_q8 = [&](const RepackedMat& M, const int8_t* xq, const float* xd, float* y) {
        const uint32_t rg = M.rows >= 1024 ? 2u : 1u;
        GemvKA ka{addr(M.wq.data()), addr(M.wd16.data()), addr(xq), addr(xd), 0, addr(y),
                  M.rows, M.cols, 1, M.cols, M.rows, kWFmtQ8, 0, rg};
        emu::launch((M.rows + rg * 4 - 1) / (rg * 4), 1, 1, 256, [&] { vj_q4_gemv_m1_q8(ka); });
    };
    run_gemv_q8(lin_qkv, mix_xq.data(), mix_xd.data(), qkv_g.data());
    run_gemv_q8(lin_z, mix_xq.data(), mix_xd.data(), z_g.data());
    run_gemv_q8(lin_a, mix_xq.data(), mix_xd.data(), a_g.data());
    run_gemv_q8(lin_b, mix_xq.data(), mix_xd.data(), b_g.data());
    std::vector<float> conv_st(4 * 8192, 0.0f), ssm_st(32 * 16384, 0.0f), axd(128);
    std::vector<int8_t> axq(4096);
    std::vector<int32_t> axs(128);
    uint32_t sid = 0, starts[2] = {0, 1}, pos0 = 0;
    LinAttnStepKA lka{addr(qkv_g.data()), addr(z_g.data()), addr(a_g.data()), addr(b_g.data()),
                      addr(cw.data()), addr(dt.data()), addr(sa.data()), addr(snorm.data()),
                      addr(conv_st.data()), addr(ssm_st.data()), addr(axq.data()), addr(axd.data()), addr(axs.data()),
                      addr(&sid), addr(starts), addr(&pos0), 0, 0, 0, 0, 0, 1, 16, 32, 8192, 8192, 4096, eps, 1, 0, 0};
    emu::launch(32, 1, 1, 1024, [&] { vj_q4_lin_conv_gdn_m1(lka); });
    run_gemv_q8(lin_out, axq.data(), axd.data(), attn_out_g.data());
    const double c_lin = cos_sim(attn_out_g, attn_out_r);
    std::printf("blk.0 lin_attn: cos=%.7f  max_diff=%.2e\n", c_lin, max_abs(attn_out_g, attn_out_r));
    assert(c_lin > 0.999);

    // Combine attention into res_hc
    for (uint32_t s = 0; s < 4; ++s)
        for (uint32_t j = 0; j < kD; ++j) res_ref[s * kD + j] += inj_r[s] * attn_out_r[j];
    HcCombineKA c1{addr(res_gpu.data()), addr(attn_out_g.data()), addr(inj_g.data()), 0, 0, 0, 0, 0, 1, eps};
    emu::launch(4, 1, 1, 256, [&] { vj_q4_hc_combine(c1); });

    // 3. Layer 0 HC FFN + Router + Top-8 Routed Experts (Q4_K/Q5_K/Q6_K) + Shared Expert (Q8_0)
    run_hc("blk.0.hc_ffn_", res_ref, res_gpu, mix_r, inj_r, mix_g, inj_g, mix_xq, mix_xd, mix_xs);
    const double c_hc2 = cos_sim(mix_g, mix_r);
    std::printf("blk.0 hc_ffn:   cos=%.7f  max_diff=%.2e\n", c_hc2, max_abs(mix_g, mix_r));
    assert(c_hc2 > 0.999);

    auto router_w = read_f32(gf, "blk.0.ffn_gate_inp.weight");
    auto sh_gw = read_f32(gf, "blk.0.ffn_gate_inp_shexp.weight");
    std::vector<float> rlog_r(256), rlog_g(256);
    matvec_f32(router_w, 256, kD, mix_r.data(), rlog_r.data());
    float sh_g_r = 0.0f;
    for (uint32_t i = 0; i < kD; ++i) sh_g_r += sh_gw[i] * mix_r[i];
    sh_g_r = sigm_h(sh_g_r);

    // CPU softmax + top-8 renormalized
    float rmax = *std::max_element(rlog_r.begin(), rlog_r.end());
    std::vector<float> probs(256); double psum = 0;
    for (int e = 0; e < 256; ++e) { probs[e] = std::exp(rlog_r[e] - rmax); psum += probs[e]; }
    for (int e = 0; e < 256; ++e) probs[e] /= float(psum);
    std::vector<uint32_t> ord(256);
    for (uint32_t e = 0; e < 256; ++e) ord[e] = e;
    std::partial_sort(ord.begin(), ord.begin() + 8, ord.end(), [&](uint32_t a, uint32_t b) { return probs[a] > probs[b]; });
    float wsum = 0; for (int i = 0; i < 8; ++i) wsum += probs[ord[i]];
    std::vector<float> top_w_r(8); for (int i = 0; i < 8; ++i) top_w_r[i] = probs[ord[i]] / wsum;

    float sh_g_g = 0.0f;
    uint32_t done_cnt = 0u;
    std::vector<uint32_t> top_idx_g(8); std::vector<float> top_w_g(8);
    RouterFusedKA rfka{addr(router_w.data()), addr(sh_gw.data()), addr(mix_g.data()), addr(rlog_g.data()),
                       addr(&sh_g_g), addr(top_idx_g.data()), addr(top_w_g.data()), addr(&done_cnt), 256, 8, 1, 0};
    emu::launch(257, 1, 1, 256, [&] { vj_q4_router_fused_m1(rfka); });

    const double c_rlog = cos_sim(rlog_g, rlog_r);
    std::printf("blk.0 router top-8 ref:");
    for (int i = 0; i < 8; ++i) std::printf(" %u(%.3f)", ord[i], top_w_r[i]);
    std::printf("\nblk.0 router top-8 gpu:");
    for (int i = 0; i < 8; ++i) std::printf(" %u(%.3f)", top_idx_g[i], top_w_g[i]);
    std::printf("  rlog_cos=%.7f  sh_gate=%.5f vs %.5f\n", c_rlog, sh_g_g, sh_g_r);
    assert(c_rlog > 0.999);
    // Use GPU's top-8 indices for reference MoE check too so we test exact Q4_K/Q5_K/Q6_K expert math (and verify tie weight!)
    float wsum_g = 0; for (int i = 0; i < 8; ++i) wsum_g += probs[top_idx_g[i]];
    for (int i = 0; i < 8; ++i) top_w_r[i] = probs[top_idx_g[i]] / wsum_g;

    // Load ONLY the 8 selected experts + shared expert!
    const auto* tg = gf.tensor("blk.0.ffn_gate_exps.weight");
    const auto* tu = gf.tensor("blk.0.ffn_up_exps.weight");
    const auto* td = gf.tensor("blk.0.ffn_down_exps.weight");
    const bool gu_q5 = (tg->type == uint32_t(vegajet::GgmlType::Q5_K));
    const bool dn_q6 = (td->type == uint32_t(vegajet::GgmlType::Q6_K));
    std::printf("blk.0 expert types: gate/up=%s, down=%s\n", gu_q5 ? "Q5_K" : "Q4_K", dn_q6 ? "Q6_K" : "Q5_K");

    // Pack an 8-expert mini slab [0..7] for GPU emu (re-indexing top_idx_g to 0..7)
    const uint8_t* pg = gf.tensor_data(*tg);
    const uint8_t* pu = gf.tensor_data(*tu);
    const uint8_t* pd = gf.tensor_data(*td);
    const size_t gu_rb = (kD / 256u) * (gu_q5 ? 176u : 144u);
    const size_t dn_rb = (kFfExp / 256u) * (dn_q6 ? 210u : 176u);

    std::vector<uint8_t> e_gu_wq(8 * 1024 * 1024), e_dn_wq(8 * kD * 256);
    std::vector<uint32_t> e_gu_wh(gu_q5 ? 8 * 1024 * 64 : 1), e_gu_wd(8 * 1024 * 64);
    std::vector<uint32_t> e_dn_wh(8 * kD * (dn_q6 ? 32 : 16)), e_dn_wd(8 * kD * 16);
    std::vector<float> moe_out_r(kD, 0.0f);

    for (uint32_t sl = 0; sl < 8; ++sl) {
        const uint32_t e = top_idx_g[sl];
        std::vector<float> g_f(512 * kD), u_f(512 * kD), d_f(kD * 512);
        for (uint32_t i = 0; i < 512; ++i) {
            const uint8_t* sg = pg + (size_t(e) * 512 + i) * gu_rb;
            const uint8_t* su = pu + (size_t(e) * 512 + i) * gu_rb;
            const size_t dg = sl * 1024 + i, du = dg + 512;
            if (gu_q5) {
                repack_row_q5_k(sg, kD, e_gu_wq.data() + dg * 1024, e_gu_wh.data() + dg * 64, e_gu_wd.data() + dg * 64);
                repack_row_q5_k(su, kD, e_gu_wq.data() + du * 1024, e_gu_wh.data() + du * 64, e_gu_wd.data() + du * 64);
                decode_row_q5_k_f32(sg, kD, g_f.data() + i * kD);
                decode_row_q5_k_f32(su, kD, u_f.data() + i * kD);
            } else {
                repack_row_q4_k(sg, kD, e_gu_wq.data() + dg * 1024, e_gu_wd.data() + dg * 64);
                repack_row_q4_k(su, kD, e_gu_wq.data() + du * 1024, e_gu_wd.data() + du * 64);
                decode_row_q4_k_f32(sg, kD, g_f.data() + i * kD);
                decode_row_q4_k_f32(su, kD, u_f.data() + i * kD);
            }
        }
        std::vector<float> gv(512), uv(512), hv(512), dv(kD);
        matvec_f32(g_f, 512, kD, mix_r.data(), gv.data());
        matvec_f32(u_f, 512, kD, mix_r.data(), uv.data());
        for (uint32_t i = 0; i < 512; ++i) hv[i] = silu_h(gv[i]) * uv[i];
        for (uint32_t r = 0; r < kD; ++r) {
            const uint8_t* sd = pd + (size_t(e) * kD + r) * dn_rb;
            const size_t dr = size_t(sl) * kD + r;
            if (dn_q6) {
                repack_row_q6_k(sd, 512, e_dn_wq.data() + dr * 256, e_dn_wh.data() + dr * 32, e_dn_wd.data() + dr * 16);
                decode_row_q6_k_f32(sd, 512, d_f.data() + r * 512);
            } else {
                repack_row_q5_k(sd, 512, e_dn_wq.data() + dr * 256, e_dn_wh.data() + dr * 16, e_dn_wd.data() + dr * 16);
                decode_row_q5_k_f32(sd, 512, d_f.data() + r * 512);
            }
        }
        matvec_f32(d_f, kD, 512, hv.data(), dv.data());
        for (uint32_t r = 0; r < kD; ++r) moe_out_r[r] += top_w_r[sl] * dv[r];
    }
    gf.release(pg, tg->n_bytes());
    gf.release(pu, tu->n_bytes());
    gf.release(pd, td->n_bytes());

    // Shared expert (Q8_0)
    auto sh_g = read_q8_mat(gf, "blk.0.ffn_gate_shexp.weight");
    auto sh_u = read_q8_mat(gf, "blk.0.ffn_up_shexp.weight");
    auto sh_d = read_q8_mat(gf, "blk.0.ffn_down_shexp.weight");
    {
        std::vector<float> gv(512), uv(512), hv(512), dv(kD);
        matvec_f32(sh_g.f32, 512, kD, mix_r.data(), gv.data());
        matvec_f32(sh_u.f32, 512, kD, mix_r.data(), uv.data());
        for (uint32_t i = 0; i < 512; ++i) hv[i] = silu_h(gv[i]) * uv[i];
        matvec_f32(sh_d.f32, kD, 512, hv.data(), dv.data());
        for (uint32_t r = 0; r < kD; ++r) moe_out_r[r] += sh_g_r * dv[r];
    }
    std::vector<uint8_t> sh_gu_wq = sh_g.wq; sh_gu_wq.insert(sh_gu_wq.end(), sh_u.wq.begin(), sh_u.wq.end());
    std::vector<uint16_t> sh_gu_wd = sh_g.wd16; sh_gu_wd.insert(sh_gu_wd.end(), sh_u.wd16.begin(), sh_u.wd16.end());

    // GPU emu MoE (high-occupancy hiocc + f32->LDS Q8 path!)
    std::vector<uint32_t> mini_idx = {0, 1, 2, 3, 4, 5, 6, 7};
    std::vector<float> h_f32(9 * 512, 0.0f);
    std::vector<float> moe_out_g(kD);
    MoeUpKKA muka{addr(e_gu_wq.data()), addr(e_gu_wh.data()), addr(e_gu_wd.data()),
                  addr(sh_gu_wq.data()), 0, addr(sh_gu_wd.data()),
                  addr(mix_xq.data()), addr(mix_xd.data()), addr(mix_xs.data()), addr(mini_idx.data()),
                  addr(h_f32.data()), 0, 0, 1, 512, gu_q5 ? kWFmtQ5K : kWFmtQ4K, kWFmtQ8};
    if (gu_q5) emu::launch(512 / 8, 9, 1, 256, [&] { vj_q4_moe_up_hiocc_q5k_q8(muka); });
    else emu::launch(512 / 8, 9, 1, 256, [&] { vj_q4_moe_up_hiocc_q4k_q8(muka); });

    MoeDownKKA mdka{addr(e_dn_wq.data()), addr(e_dn_wh.data()), addr(e_dn_wd.data()),
                    addr(sh_d.wq.data()), 0, addr(sh_d.wd16.data()),
                    addr(h_f32.data()), 0, 0,
                    addr(mini_idx.data()), addr(top_w_g.data()), addr(&sh_g_g), addr(moe_out_g.data()),
                    1, 512, dn_q6 ? kWFmtQ6K : kWFmtQ5K, kWFmtQ8};
    if (dn_q6) emu::launch(kD / 16, 1, 1, 256, [&] { vj_q4_moe_down_f32_q6k_q8(mdka); });
    else emu::launch(kD / 16, 1, 1, 256, [&] { vj_q4_moe_down_f32_q5k_q8(mdka); });

    const double c_moe = cos_sim(moe_out_g, moe_out_r);
    std::printf("blk.0 moe+sh:   cos=%.7f  max_diff=%.2e\n", c_moe, max_abs(moe_out_g, moe_out_r));
    assert(c_moe > 0.999);

    for (uint32_t s = 0; s < 4; ++s)
        for (uint32_t j = 0; j < kD; ++j) res_ref[s * kD + j] += inj_r[s] * moe_out_r[j];
    HcCombineKA c2{addr(res_gpu.data()), addr(moe_out_g.data()), addr(inj_g.data()), 0, 0, 0, 0, 0, 1, eps};
    emu::launch(4, 1, 1, 256, [&] { vj_q4_hc_combine(c2); });

    const double c_l0 = cos_sim(res_gpu, res_ref);
    std::printf("blk.0 FULL OUT: cos=%.7f  max_diff=%.2e  first4_gpu=[%.5f, %.5f, %.5f, %.5f]\n",
                c_l0, max_abs(res_gpu, res_ref), res_gpu[0], res_gpu[1], res_gpu[2], res_gpu[3]);
    assert(c_l0 > 0.9999);
    std::printf("REAL WEIGHTS LAYER-0 PARITY PASSED!\n");
    return 0;
}

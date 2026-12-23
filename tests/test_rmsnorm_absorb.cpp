// SPDX-License-Identifier: AGPL-3.0-only
// CPU -Werror unit tests for lossless load-time RMSNorm diagonal absorption (W_tilde = W * diag(gamma))
// and runtime Q8_1 scalar collapse (c = rsqrt(mean(x^2) + eps) folded into Q8_1 block scale).
#include "core/rmsnorm_absorb.hpp"
#include "core/vm_weight_upload.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <map>
#include <set>
#include <string>
#include <vector>

namespace {

using namespace vegajet;

float fp16_to_f32(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1fu;
    const uint32_t mant = h & 0x3ffu;
    uint32_t u = 0;
    if (exp == 0) {
        if (mant != 0) {
            float v = static_cast<float>(mant) / 1024.0f * (1.0f / 16384.0f);
            return sign ? -v : v;
        }
        u = sign;
    } else if (exp == 31) {
        u = sign | 0x7f800000u | (mant << 13);
    } else {
        u = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

void quant_q8_1(const float* x, uint32_t cols, std::vector<int8_t>& q, std::vector<float>& sc, float scale_mul = 1.0f) {
    const uint32_t nb = (cols + 31u) / 32u;
    q.assign(cols, 0);
    sc.assign(nb, 0.0f);
    for (uint32_t b = 0; b < nb; ++b) {
        const uint32_t c0 = b * 32u;
        const uint32_t c1 = std::min(c0 + 32u, cols);
        float mx = 0.0f;
        for (uint32_t c = c0; c < c1; ++c) mx = std::max(mx, std::fabs(x[c]));
        const float d = mx * (1.0f / 127.0f) * scale_mul;
        const float inv = mx > 0.0f ? (127.0f / mx) : 0.0f;
        sc[b] = d;
        for (uint32_t c = c0; c < c1; ++c) {
            const int32_t v = static_cast<int32_t>(std::lrintf(x[c] * inv));
            q[c] = static_cast<int8_t>(std::max(-127, std::min(127, v)));
        }
    }
}

std::vector<float> gemv_q8_dp4a(const vmengine::TensorImage& img, uint32_t rows, uint32_t cols,
                                const std::vector<int8_t>& xq, const std::vector<float>& xs) {
    const uint32_t nb = cols / 32u;
    const auto* wq = reinterpret_cast<const int8_t*>(img.bytes.data() + img.plane_off[0]);
    const auto* ws = reinterpret_cast<const uint16_t*>(img.bytes.data() + img.plane_off[1]);
    std::vector<float> y(rows, 0.0f);
    for (uint32_t r = 0; r < rows; ++r) {
        float acc = 0.0f;
        for (uint32_t b = 0; b < nb; ++b) {
            int32_t dp = 0;
            for (uint32_t i = 0; i < 32u; ++i) {
                dp += static_cast<int32_t>(wq[r * cols + b * 32u + i]) * static_cast<int32_t>(xq[b * 32u + i]);
            }
            acc += static_cast<float>(dp) * fp16_to_f32(ws[r * nb + b]) * xs[b];
        }
        y[r] = acc;
    }
    return y;
}

float cosine_sim(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += double(a[i]) * double(b[i]);
        na += double(a[i]) * double(a[i]);
        nb += double(b[i]) * double(b[i]);
    }
    return static_cast<float>(dot / (std::sqrt(na) * std::sqrt(nb) + 1e-12));
}

bool test_scalar_collapse_bit_identical() {
    constexpr uint32_t D = 256;
    std::vector<float> x(D), cx(D);
    float ss = 0.0f;
    for (uint32_t i = 0; i < D; ++i) {
        x[i] = std::sin(0.13f * static_cast<float>(i) - 1.7f) * 3.5f;
        ss += x[i] * x[i];
    }
    const float c = 1.0f / std::sqrt(ss / static_cast<float>(D) + 1e-6f);
    for (uint32_t i = 0; i < D; ++i) cx[i] = c * x[i];

    std::vector<int8_t> q_ref, q_col;
    std::vector<float> s_ref, s_col;
    quant_q8_1(cx.data(), D, q_ref, s_ref, 1.0f);
    quant_q8_1(x.data(), D, q_col, s_col, c);

    for (uint32_t i = 0; i < D; ++i) {
        if (q_ref[i] != q_col[i]) {
            std::fprintf(stderr, "FAIL scalar_collapse q mismatch at %u: %d vs %d\n", i, int(q_ref[i]), int(q_col[i]));
            return false;
        }
    }
    for (size_t b = 0; b < s_ref.size(); ++b) {
        const float rel = std::fabs(s_ref[b] - s_col[b]) / (std::fabs(s_ref[b]) + 1e-12f);
        if (rel > 1e-6f) {
            std::fprintf(stderr, "FAIL scalar_collapse scale mismatch at block %zu: %.8g vs %.8g\n", b, s_ref[b], s_col[b]);
            return false;
        }
    }
    return true;
}

bool test_q8_dp4a_absorption_equivalence() {
    constexpr uint32_t R = 64, C = 256;
    std::vector<float> W(R * C), x(C), gamma(C);
    for (uint32_t i = 0; i < R * C; ++i) W[i] = std::cos(0.07f * static_cast<float>(i)) * 0.25f;
    float ss = 0.0f;
    for (uint32_t c = 0; c < C; ++c) {
        x[c] = std::sin(0.19f * static_cast<float>(c) + 0.3f) * 2.1f;
        gamma[c] = 0.6f + 0.8f * std::fabs(std::cos(0.11f * static_cast<float>(c)));
        ss += x[c] * x[c];
    }
    const float inv = 1.0f / std::sqrt(ss / static_cast<float>(C) + 1e-6f);

    // Exact FP32 reference: W * (gamma * inv * x)
    std::vector<float> y_f32(R, 0.0f), y_norm(C);
    for (uint32_t c = 0; c < C; ++c) y_norm[c] = x[c] * inv * gamma[c];
    for (uint32_t r = 0; r < R; ++r)
        for (uint32_t c = 0; c < C; ++c) y_f32[r] += W[r * C + c] * y_norm[c];

    // Path A (unabsorbed): repack W -> Q8_DP4A, quantize (gamma * inv * x) -> Q8_1
    vmengine::TensorImage img_w, img_w_tilde;
    std::string why;
    if (!vmengine::device_image(quant::NativeFormat::VJ_Q8_DP4A, 0 /* F32 */,
                                reinterpret_cast<const uint8_t*>(W.data()), R, C, true, &img_w, &why)) {
        std::fprintf(stderr, "FAIL device_image unabsorbed: %s\n", why.c_str());
        return false;
    }
    std::vector<int8_t> xq_a;
    std::vector<float> xs_a;
    quant_q8_1(y_norm.data(), C, xq_a, xs_a, 1.0f);
    const std::vector<float> y_a = gemv_q8_dp4a(img_w, R, C, xq_a, xs_a);

    // Path B (absorbed): repack W * diag(gamma) -> Q8_DP4A, quantize x with scalar collapse (inv folded into scale)
    if (!vmengine::device_image(quant::NativeFormat::VJ_Q8_DP4A, 0 /* F32 */,
                                reinterpret_cast<const uint8_t*>(W.data()), R, C, true, &img_w_tilde, &why,
                                gamma.data(), gamma.size(), 0)) {
        std::fprintf(stderr, "FAIL device_image absorbed: %s\n", why.c_str());
        return false;
    }
    std::vector<int8_t> xq_b;
    std::vector<float> xs_b;
    quant_q8_1(x.data(), C, xq_b, xs_b, inv);
    const std::vector<float> y_b = gemv_q8_dp4a(img_w_tilde, R, C, xq_b, xs_b);

    const float cos_ab = cosine_sim(y_a, y_b);
    const float cos_bf = cosine_sim(y_b, y_f32);
    if (cos_ab < 0.9995f || cos_bf < 0.9995f) {
        std::fprintf(stderr, "FAIL Q8_DP4A absorption cosine sim: ab=%.6f bf=%.6f\n", cos_ab, cos_bf);
        return false;
    }

    // Also test FP32 projection (router path: projection=false, diag_gamma folded directly into FP32 W_tilde)
    vmengine::TensorImage img_f32_tilde;
    if (!vmengine::device_image(quant::NativeFormat::VJ_Q8_DP4A, 0 /* F32 */,
                                reinterpret_cast<const uint8_t*>(W.data()), R, C, false, &img_f32_tilde, &why,
                                gamma.data(), gamma.size(), 0)) {
        std::fprintf(stderr, "FAIL device_image f32 absorbed: %s\n", why.c_str());
        return false;
    }
    const auto* wt = reinterpret_cast<const float*>(img_f32_tilde.bytes.data());
    for (uint32_t r = 0; r < R; ++r) {
        float acc = 0.0f;
        for (uint32_t c = 0; c < C; ++c) acc += wt[r * C + c] * (x[c] * inv);
        const float err = std::fabs(acc - y_f32[r]);
        if (err > 1e-5f) {
            std::fprintf(stderr, "FAIL FP32 absorption mismatch at row %u: %.6g vs %.6g\n", r, acc, y_f32[r]);
            return false;
        }
    }
    return true;
}

bool test_tiled_gated_norm_k_sliced_absorption() {
    // Models GDN GatedNorm (ssm_norm.weight [dv=64] tiled across nv=4 heads -> cols=256) with TP K-slice [128, 256).
    constexpr uint32_t R = 32, nv = 4, dv = 64, C = nv * dv;
    std::vector<float> W(R * C), x(C), z(C), gamma(dv);
    for (uint32_t i = 0; i < R * C; ++i) W[i] = std::sin(0.05f * static_cast<float>(i)) * 0.3f;
    for (uint32_t c = 0; c < C; ++c) {
        x[c] = std::cos(0.17f * static_cast<float>(c)) * 1.5f;
        z[c] = std::sin(0.23f * static_cast<float>(c));
    }
    for (uint32_t c = 0; c < dv; ++c) gamma[c] = 0.7f + 0.5f * std::sin(0.1f * static_cast<float>(c));

    // K-slice covering heads 2..3: columns [128, 256)
    constexpr uint32_t c0 = 128, k_cols = 128;
    std::vector<float> W_slice(R * k_cols);
    for (uint32_t r = 0; r < R; ++r)
        std::memcpy(W_slice.data() + r * k_cols, W.data() + r * C + c0, k_cols * 4);

    // Exact FP32 partial output on slice
    std::vector<float> y_f32(R, 0.0f);
    std::vector<int8_t> xq_col(k_cols);
    std::vector<float> xs_col(k_cols / 32u);
    for (uint32_t h = 2; h < nv; ++h) {
        float ss = 0.0f;
        for (uint32_t c = 0; c < dv; ++c) ss += x[h * dv + c] * x[h * dv + c];
        const float inv = 1.0f / std::sqrt(ss / static_cast<float>(dv) + 1e-6f);
        std::vector<float> xg(dv);
        for (uint32_t c = 0; c < dv; ++c) {
            const float g = z[h * dv + c];
            const float gv = g / (1.0f + std::exp(-g));
            xg[c] = x[h * dv + c] * gv;
            const float full = xg[c] * inv * gamma[c];
            for (uint32_t r = 0; r < R; ++r) y_f32[r] += W[r * C + h * dv + c] * full;
        }
        std::vector<int8_t> hq;
        std::vector<float> hs;
        quant_q8_1(xg.data(), dv, hq, hs, inv);
        std::memcpy(xq_col.data() + (h - 2) * dv, hq.data(), dv);
        std::memcpy(xs_col.data() + (h - 2) * (dv / 32u), hs.data(), (dv / 32u) * 4);
    }

    vmengine::TensorImage img_tilde;
    std::string why;
    if (!vmengine::device_image(quant::NativeFormat::VJ_Q8_DP4A, 0 /* F32 */,
                                reinterpret_cast<const uint8_t*>(W_slice.data()), R, k_cols, true, &img_tilde, &why,
                                gamma.data(), gamma.size(), c0)) {
        std::fprintf(stderr, "FAIL tiled device_image: %s\n", why.c_str());
        return false;
    }
    const std::vector<float> y_col = gemv_q8_dp4a(img_tilde, R, k_cols, xq_col, xs_col);
    const float cs = cosine_sim(y_col, y_f32);
    if (cs < 0.9995f) {
        std::fprintf(stderr, "FAIL tiled GatedNorm absorption cosine sim: %.6f\n", cs);
        return false;
    }
    return true;
}

bool test_dataflow_planner_guards() {
    vmplan::TokenPlan plan;
    plan.n_layers = 1;
    plan.host_writes = {"$x", "$res", "$hc"};

    // Launch 0:
    //   - ArResRmsQ8 (attn_norm) -> GemvQ8Dp4a (attn_q, attn_k) [ABSORBABLE]
    //   - HcNorm (hc_attn_norm) -> GemvQ8Dp4a (hc_attn_down) + HcReduce (non-linear!) [MUST REJECT]
    //   - GatedNorm (ssm_norm) -> GemvQ8Dp4a (ssm_out) [ABSORBABLE]
    //   - RmsF32 (iq_norm) -> GemvIqPacked (iq_proj) [MUST REJECT]
    //   - RmsF32 (out_norm) -> GemvQ8Dp4a (token_embd.weight, tied) [MUST REJECT]
    vmplan::Launch L;
    L.kernel = vmplan::Kernel::Gdn;
    L.layer = 0;
    auto add = [&](vm::Opcode op, const char* role, const char* io) {
        L.ops.push_back(op);
        L.roles.emplace_back(role);
        L.io.emplace_back(io);
    };
    add(vm::ArResRmsQ8, "attn_norm.weight", "nq,ns,$res<$x,$res");                 // idx 0 -> ABSORB
    add(vm::GridBarrier, "", "");
    add(vm::GemvQ8Dp4a, "attn_q.weight", "q<nq,ns");
    add(vm::GemvQ8Dp4a, "attn_k.weight", "k<nq,ns");
    add(vm::GridBarrier, "", "");
    add(vm::HcNorm, "hc_attn_norm.weight", "an,aq,as<$hc");                        // idx 5 -> REJECT (HcReduce)
    add(vm::GridBarrier, "", "");
    add(vm::GemvQ8Dp4a, "hc_attn_down.weight", "li<aq,as");
    add(vm::GridBarrier, "", "");
    add(vm::HcReduce, "", "go<an,li");
    add(vm::GridBarrier, "", "");
    add(vm::GatedNorm, "ssm_norm.weight", "oq,os<go,q");                           // idx 11 -> ABSORB
    add(vm::GridBarrier, "", "");
    add(vm::GemvQ8Dp4a, "ssm_out.weight", "mo<oq,os");
    add(vm::GridBarrier, "", "");
    add(vm::RmsF32, "iq_norm.weight", "iqx<mo");                                   // idx 15 -> REJECT (GemvIqPacked)
    add(vm::GridBarrier, "", "");
    add(vm::GemvIqPacked, "iq_proj.weight", "iqo<iqx");
    add(vm::GridBarrier, "", "");
    add(vm::RmsF32, "/output_norm.weight", "hq,hs<iqo");                           // idx 19 -> REJECT (tied embd)
    add(vm::GridBarrier, "", "");
    add(vm::GemvQ8Dp4a, "/token_embd.weight", "!logits<hq,hs");
    add(vm::GridBarrier, "", "");
    add(vm::GemvQ8Dp4a, "sink_k.weight", "!sk<k,ns");  // consume k cleanly
    plan.launches.push_back(L);

    const vmflow::Flow flow = vmflow::analyze(plan, plan.host_writes);
    if (!flow.ok()) {
        std::fprintf(stderr, "FAIL planner test flow invalid: %s\n", flow.errors[0].c_str());
        return false;
    }

    const auto resolve = [](int32_t layer, const std::string& r) -> std::string {
        if (r.empty()) return {};
        return r[0] == '/' ? r.substr(1) : "blk." + std::to_string(layer) + "." + r;
    };
    const auto can_absorb = [](const std::string& w, const std::string&) -> bool {
        return w != "token_embd.weight" && w != "blk.0.iq_proj.weight";
    };

    const auto ap = rmsnorm_absorb::plan_rmsnorm_absorption(plan, flow, resolve, can_absorb);
    // Note: idx 0's `ns` is ALSO read by sink_k.weight (which is a valid linear GEMV), so idx 0 IS absorbed into attn_q, attn_k, sink_k.
    if (!ap.is_absorbed(0, 0)) { std::fprintf(stderr, "FAIL expected ArResRmsQ8 (0,0) absorbed\n"); return false; }
    if (ap.is_absorbed(0, 5)) { std::fprintf(stderr, "FAIL expected HcNorm (0,5) rejected\n"); return false; }
    if (!ap.is_absorbed(0, 11)) { std::fprintf(stderr, "FAIL expected GatedNorm (0,11) absorbed\n"); return false; }
    if (ap.is_absorbed(0, 15)) { std::fprintf(stderr, "FAIL expected GemvIqPacked norm (0,15) rejected\n"); return false; }
    if (ap.is_absorbed(0, 19)) { std::fprintf(stderr, "FAIL expected tied token_embd norm (0,19) rejected\n"); return false; }
    if (!ap.norm_for_weight("blk.0.ssm_out.weight") || *ap.norm_for_weight("blk.0.ssm_out.weight") != "blk.0.ssm_norm.weight") {
        std::fprintf(stderr, "FAIL expected ssm_out.weight -> ssm_norm.weight\n");
        return false;
    }

    // Check gamma_is_absorbable guards
    const float ok_g[4] = {0.5f, 1.0f, -2.0f, 10.0f};
    const float nan_g[2] = {1.0f, std::numeric_limits<float>::quiet_NaN()};
    const float big_g[2] = {1.0f, 1000.0f};
    if (!rmsnorm_absorb::gamma_is_absorbable(ok_g, 4)) return false;
    if (rmsnorm_absorb::gamma_is_absorbable(nan_g, 2)) return false;
    if (rmsnorm_absorb::gamma_is_absorbable(big_g, 2)) return false;

    return true;
}

// A folded norm weight must reach every image, or the load must fail: the 4-bit trunk rewrite once dropped attn_norm in
// all 40 DS4.1 layers because the kernel was told to skip a weight that the packer had never been given.
bool test_fold_never_lost() {
    using namespace rmsnorm_absorb;
    const auto bad = [](const char* w) { std::fprintf(stderr, "FAIL fold guard: %s\n", w); return false; };
    if (!upload_path_takes_gamma(true, false, false, false, false)) return bad("FP8 -> packed image takes a gamma");
    if (!upload_path_takes_gamma(false, false, false, false, false)) return bad("plain image takes a gamma");
    if (upload_path_takes_gamma(true, true, false, true, false)) return bad("4-bit wo_a rewrite");
    if (upload_path_takes_gamma(true, false, true, false, false)) return bad("4-bit wq_a / wkv rewrite");
    if (upload_path_takes_gamma(true, false, false, true, false)) return bad("native FP8");
    if (upload_path_takes_gamma(true, false, false, false, true)) return bad("BF16");
    const float g[2] = {0.5f, 2.0f};
    GammaUse none{}, used{g}, dropped{g};
    if (none.take() || none.taken || none.lost()) return bad("no gamma is never lost");
    if (used.take() != g || used.lost()) return bad("a taken gamma is not lost");
    if (!dropped.lost()) return bad("an untaken gamma must be reported");
    const std::map<std::string, std::string> plan{{"a.weight", "n"}, {"b.weight", "n"}};
    if (first_unfolded(plan, std::set<std::string>{"a.weight"}) != "b.weight") return bad("missing tensor not named");
    if (!first_unfolded(plan, std::set<std::string>{"a.weight", "b.weight"}).empty()) return bad("complete plan rejected");
    return true;
}

}  // namespace

int main() {
    if (!test_fold_never_lost()) return 1;
    if (!test_scalar_collapse_bit_identical()) return 1;
    if (!test_q8_dp4a_absorption_equivalence()) return 1;
    if (!test_tiled_gated_norm_k_sliced_absorption()) return 1;
    if (!test_dataflow_planner_guards()) return 1;
    std::printf("test_rmsnorm_absorb: ALL PASS\n");
    return 0;
}

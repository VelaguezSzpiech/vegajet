// SPDX-License-Identifier: AGPL-3.0-only
// CPU oracle for the universal VM model-family math (ops/kernels/vj_vm_math.hpp), the exact code the gfx906 kernel
// runs. Each family is checked against an independent formulation transcribed from the reference on disk:
//   IQ decoders   -> core/quant_repacker DecoderRegistry (bit-identical to ggml dequantize_row_*), read through the
//                    VJ_IQ_PACKED planes produced by repack_to_vj_iq: IQ2_XXS, IQ2_S, IQ3_XXS, IQ4_XS, IQ4_NL, Q2_0
//   HC (gated)    -> qwen4exp build_hc_mix / build_hc_combine written as whole-tensor steps
//   iHC           -> hy_v4 build_hc_pre / build_hc_post
//   GDN           -> ggml ssm_conv + build_gdn_l2_norm + ggml gated_delta_net (scalar gate) + build_norm_gated
//   MLA absorb    -> hy_v4 build_attention q_nope @ wk_b
//   indexers      -> qwen4exp QSA (relu-sum over heads) and the DSA lightning indexer (weighted, scaled)
//   PLE           -> qwen4exp build_ple (signed-sqrt gate, dilated causal conv as a sum of shifted copies)
#include "core/quant_repacker.hpp"
#include "ops/kernels/vj_vm_math.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

namespace vm = vegajet::vmmath;
using vegajet::quant::DiskQuantType;

int failures = 0, checks = 0;
void check(bool ok, const char* what, const std::string& detail = std::string()) {
    ++checks;
    if (!ok) {
        ++failures;
        if (failures < 40) std::printf("FAIL %s%s%s\n", what, detail.empty() ? "" : " -- ", detail.c_str());
    }
}
bool close(double a, double b, double rel = 2e-5, double abs_tol = 1e-6) {
    return std::fabs(a - b) <= abs_tol + rel * std::max(std::fabs(a), std::fabs(b));
}

std::mt19937 rng(20261205u);
float uni(float lo, float hi) { return std::uniform_real_distribution<float>(lo, hi)(rng); }
std::vector<float> randv(size_t n, float lo = -1.0f, float hi = 1.0f) {
    std::vector<float> v(n);
    for (auto& x : v) x = uni(lo, hi);
    return v;
}
uint16_t f2h(float f) {  // round-to-nearest fp16 for finite, normal-range values (test scales only)
    uint32_t b;
    std::memcpy(&b, &f, 4);
    const uint32_t s = (b >> 16) & 0x8000u;
    int e = static_cast<int>((b >> 23) & 0xff) - 127 + 15;
    uint32_t m = b & 0x7fffffu;
    if (e <= 0) return static_cast<uint16_t>(s);
    uint32_t h = s | (static_cast<uint32_t>(e) << 10) | (m >> 13);
    if (m & 0x1000u) ++h;
    return static_cast<uint16_t>(h);
}

// ---- IQ decoders -------------------------------------------------------------------------------------------------
void iq_decoders() {
    struct T { uint32_t type; DiskQuantType dq; const char* name; };
    const T types[] = {{16, DiskQuantType::IQ2_XXS, "IQ2_XXS"}, {22, DiskQuantType::IQ2_S, "IQ2_S"},
                       {18, DiskQuantType::IQ3_XXS, "IQ3_XXS"}, {23, DiskQuantType::IQ4_XS, "IQ4_XS"},
                       {20, DiskQuantType::IQ4_NL, "IQ4_NL"},   {42, DiskQuantType::Q2_0, "Q2_0"}};
    const auto& reg = vegajet::quant::DecoderRegistry::instance();
    for (const auto& t : types) {
        vm::IqLayout L;
        check(vm::iq_layout(t.type, L), "layout known", t.name);
        const auto segs = vegajet::quant::iq_block_segments(t.dq);
        uint32_t seg_total = 0;
        for (const auto& s : segs) seg_total += s.bytes;
        check(seg_total == L.block_bytes && segs.size() == L.n_segs, "segment table matches iq_block_segments", t.name);
        for (size_t i = 0; i < segs.size() && i < L.n_segs; ++i)
            check(segs[i].offset == L.segs[i].off && segs[i].bytes == L.segs[i].bytes &&
                      static_cast<uint8_t>(segs[i].plane) == L.segs[i].plane,
                  "segment matches", t.name);
        const uint32_t rows = 3, cols = 512;
        const uint64_t nblk = static_cast<uint64_t>(rows) * cols / L.block_elems;
        std::vector<uint8_t> disk(nblk * L.block_bytes);
        for (auto& b : disk) b = static_cast<uint8_t>(rng());
        for (uint64_t b = 0; b < nblk; ++b) {  // a finite, normal fp16 scale in every block
            const uint16_t h = f2h(uni(0.01f, 0.5f) * (rng() & 1 ? -1.0f : 1.0f));
            std::memcpy(&disk[b * L.block_bytes], &h, 2);
        }
        std::vector<float> ref(static_cast<size_t>(rows) * cols);
        for (uint32_t r = 0; r < rows; ++r)
            check(reg.decode_row_f32(t.dq, disk.data() + static_cast<uint64_t>(r) * cols / L.block_elems * L.block_bytes,
                                     ref.data() + static_cast<size_t>(r) * cols, cols),
                  "reference decodes", t.name);
        const auto packed = vegajet::quant::repack_to_vj_iq(t.dq, disk.data(), rows, cols);
        vm::IqBlocks B;
        B.plane[vm::kScale] = packed.scale_plane.data();
        B.plane[vm::kSign] = packed.sign_plane.data();
        B.plane[vm::kIndex] = packed.index_plane.data();
        B.type = t.type;
        check(vm::iq_dims(t.type, B.D) && B.D.block_bytes == L.block_bytes && B.D.block_elems == L.block_elems &&
                  B.D.plane_bytes[0] == L.plane_bytes[0] && B.D.plane_bytes[1] == L.plane_bytes[1] &&
                  B.D.plane_bytes[2] == L.plane_bytes[2],
              "iq_dims matches the segment table", t.name);
        bool map_ok = true;  // straight-line map == segment table, every byte
        for (uint32_t off = 0; off < L.block_bytes; ++off) {
            uint32_t in_plane[3] = {0, 0, 0}, want_plane = 9, want_off = 0;
            for (uint32_t sg = 0; sg < L.n_segs; ++sg) {
                const auto& g = L.segs[sg];
                if (off >= g.off && off < uint32_t(g.off + g.bytes)) { want_plane = g.plane; want_off = in_plane[g.plane] + off - g.off; }
                in_plane[g.plane] += g.bytes;
            }
            uint32_t pl = 0;
            const uint32_t o = vm::iq_map(t.type, off, pl);
            map_ok = map_ok && pl == want_plane && o == want_off;
        }
        check(map_ok, "iq_map equals the segment table for every byte", t.name);
        uint64_t mism = 0;
        for (uint64_t b = 0; b < nblk; ++b)
            for (uint32_t k = 0; k < L.block_elems; ++k) {
                const float got = vm::iq_weight(B, t.type, b, k), want = ref[b * L.block_elems + k];
                if (std::memcmp(&got, &want, 4) != 0) ++mism;
            }
        check(mism == 0, "the plane decoder is bit-exact against ggml's dequantize_row", std::string(t.name) + " " +
                                                                                            std::to_string(mism) + " mismatches");
    }
    vm::IqLayout L;
    check(!vm::iq_layout(10, L) && !vm::iq_layout(44, L), "an unsupported type has no layout (Q2_K, undefined 44)");
}

// ---- hyper-connections -------------------------------------------------------------------------------------------
void hyper_connections() {
    const uint32_t hc = 4, d = 96, lr = 16;
    const float eps = 1e-6f;
    auto x = randv(hc * d, -2, 2), gamma = randv(hc * d, 0.5f, 1.5f);
    auto wdown = randv(static_cast<size_t>(lr) * hc * d, -0.1f, 0.1f), wup = randv(static_cast<size_t>(hc) * d * lr, -0.3f, 0.3f);
    auto winj = randv(static_cast<size_t>(hc) * hc * d, -0.1f, 0.1f), out = randv(d);
    // reference: whole-tensor steps of build_hc_mix
    std::vector<double> xn(hc * d);
    for (uint32_t c = 0; c < hc; ++c) {
        double ss = 0;
        for (uint32_t i = 0; i < d; ++i) ss += double(x[c * d + i]) * x[c * d + i];
        const double inv = 1.0 / std::sqrt(ss / d + eps);
        for (uint32_t i = 0; i < d; ++i) xn[c * d + i] = x[c * d + i] * inv * gamma[c * d + i];
    }
    std::vector<double> lo(lr), gate(hc * d), inj(hc);
    for (uint32_t r = 0; r < lr; ++r) {
        double s = 0;
        for (uint32_t i = 0; i < hc * d; ++i) s += wdown[static_cast<size_t>(r) * hc * d + i] * xn[i];
        s /= hc;
        lo[r] = s / (1 + std::exp(-s));
    }
    for (uint32_t i = 0; i < hc * d; ++i) {
        double s = 0;
        for (uint32_t r = 0; r < lr; ++r) s += wup[static_cast<size_t>(i) * lr + r] * lo[r];
        gate[i] = s;
    }
    for (uint32_t c = 0; c < hc; ++c) {
        double s = 0;
        for (uint32_t i = 0; i < hc * d; ++i) s += winj[static_cast<size_t>(c) * hc * d + i] * xn[i];
        inj[c] = s;
    }
    // the VM pipeline: HcNorm (kernel reduction feeds rms_inv), GEMVs in float, HcActScale, HcReduce, HcPost
    std::vector<float> xnf(hc * d), lof(lr), gatef(hc * d), injf(hc);
    for (uint32_t c = 0; c < hc; ++c) {
        float ss = 0;
        for (uint32_t i = 0; i < d; ++i) ss += x[c * d + i] * x[c * d + i];
        const float inv = vm::rms_inv(ss, d, eps);
        for (uint32_t i = 0; i < d; ++i) xnf[c * d + i] = x[c * d + i] * inv * gamma[c * d + i];
    }
    for (uint32_t r = 0; r < lr; ++r) {
        float s = 0;
        for (uint32_t i = 0; i < hc * d; ++i) s += wdown[static_cast<size_t>(r) * hc * d + i] * xnf[i];
        lof[r] = vm::hc_act_scale(s, hc);
    }
    for (uint32_t i = 0; i < hc * d; ++i) {
        float s = 0;
        for (uint32_t r = 0; r < lr; ++r) s += wup[static_cast<size_t>(i) * lr + r] * lof[r];
        gatef[i] = s;
    }
    for (uint32_t c = 0; c < hc; ++c) {
        float s = 0;
        for (uint32_t i = 0; i < hc * d; ++i) s += winj[static_cast<size_t>(c) * hc * d + i] * xnf[i];
        injf[c] = s;
    }
    bool ok = true;
    for (uint32_t i = 0; i < d; ++i) {
        double want = 0;
        for (uint32_t c = 0; c < hc; ++c) want += xn[c * d + i] / (1 + std::exp(-gate[c * d + i]));
        want /= hc;
        ok = ok && close(vm::hc_gated_mean(xnf.data(), gatef.data(), hc, d, i), want, 1e-4, 1e-5);
    }
    check(ok, "gated HC mix: mean over streams of xn * sigmoid(gate)");
    ok = true;
    for (uint32_t c = 0; c < hc; ++c)
        for (uint32_t i = 0; i < d; ++i) {
            const double want = x[c * d + i] + out[i] * 2.0 / (1 + std::exp(-inj[c] / hc));
            ok = ok && close(x[c * d + i] + out[i] * vm::hc_post_weight_gated(injf.data(), hc, c), want, 1e-4, 1e-5);
        }
    check(ok, "gated HC combine: res + out * 2 sigmoid(inject / hc)");

    // iHC
    auto mixes = randv(2 * hc, -2, 2), base = randv(2 * hc), scale = randv(2, 0.2f, 1.5f);
    const float mag = 2.0f, heps = 1e-6f;
    ok = true;
    for (uint32_t i = 0; i < d; ++i) {
        double want = 0;
        for (uint32_t c = 0; c < hc; ++c) want += x[c * d + i] * (1 / (1 + std::exp(-(mixes[c] * scale[0] + base[c]))) + heps);
        ok = ok && close(vm::hc_weighted_sum(x.data(), mixes.data(), base.data(), scale.data(), hc, d, i, heps), want, 1e-5, 1e-6);
    }
    check(ok, "iHC pre: sum_c x[c] * (sigmoid(mix * scale_pre + base_pre) + eps)");
    ok = true;
    for (uint32_t c = 0; c < hc; ++c) {
        const double want = mag / (1 + std::exp(-(mixes[hc + c] * scale[1] + base[hc + c]))) + heps;
        ok = ok && close(vm::hc_post_weight_independent(mixes.data(), base.data(), scale.data(), hc, c, mag, heps), want);
    }
    check(ok, "iHC post: magnitude * sigmoid(mix * scale_post + base_post) + eps");
}

// ---- gated delta net ---------------------------------------------------------------------------------------------
void gated_delta_net() {
    const uint32_t nk = 2, nv = 6, dk = 16, dv = 16, K = 4;
    const uint32_t ch = 2 * nk * dk + nv * dv;
    const float eps = 1e-6f;
    auto w = randv(static_cast<size_t>(ch) * K, -0.5f, 0.5f);
    auto alpha = randv(nv), beta = randv(nv), dt = randv(nv), a = randv(nv, -3.0f, -0.1f);
    auto z = randv(nv * dv), nw = randv(dv, 0.5f, 1.5f);
    std::vector<float> conv_state(static_cast<size_t>(ch) * (K - 1), 0.0f), S(static_cast<size_t>(nv) * dv * dk, 0.0f);
    std::vector<double> ref_hist(static_cast<size_t>(ch) * (K - 1), 0.0), Sref(S.size(), 0.0);
    double max_err = 0;
    for (int step = 0; step < 5; ++step) {
        auto x = randv(ch, -2, 2);
        // reference: concat(state, x) then ggml_ssm_conv rowwise dot, silu
        std::vector<double> conv(ch);
        for (uint32_t c = 0; c < ch; ++c) {
            double s = 0;
            for (uint32_t k = 0; k < K; ++k) s += (k + 1 < K ? ref_hist[c * (K - 1) + k] : x[c]) * w[c * K + k];
            conv[c] = s / (1 + std::exp(-s));
            for (uint32_t k = 0; k + 2 < K; ++k) ref_hist[c * (K - 1) + k] = ref_hist[c * (K - 1) + k + 1];
            ref_hist[c * (K - 1) + K - 2] = x[c];
        }
        // VM: conv per channel then shift
        std::vector<float> convf(ch);
        for (uint32_t c = 0; c < ch; ++c) {
            convf[c] = vm::gdn_conv_channel(&conv_state[c * (K - 1)], &w[c * K], x[c], K);
            vm::gdn_conv_shift(&conv_state[c * (K - 1)], x[c], K);
        }
        bool ok = true;
        for (uint32_t c = 0; c < ch; ++c) ok = ok && close(convf[c], conv[c], 1e-5, 1e-6);
        check(ok, "GDN conv1d: silu(concat(state, x) . w)");
        // reference delta rule (ggml loop) on the reference conv output
        std::vector<double> out_ref(nv * dv), out_vm(nv * dv);
        for (uint32_t h = 0; h < nv; ++h) {
            const uint32_t kh = h % nk;
            double qs = 0, ks = 0;
            for (uint32_t i = 0; i < dk; ++i) {
                qs += conv[kh * dk + i] * conv[kh * dk + i];
                ks += conv[nk * dk + kh * dk + i] * conv[nk * dk + kh * dk + i];
            }
            // build_gdn_l2_norm: rms_norm(x, eps/n) * 1/sqrt(n)
            const double qn = 1.0 / std::sqrt(qs / dk + eps / dk) / std::sqrt(double(dk));
            const double kn = 1.0 / std::sqrt(ks / dk + eps / dk) / std::sqrt(double(dk));
            const double sp = alpha[h] + dt[h] > 20 ? alpha[h] + dt[h] : std::log1p(std::exp(alpha[h] + dt[h]));
            const double g = std::exp(sp * a[h]), bt = 1 / (1 + std::exp(-beta[h]));
            double* s = &Sref[static_cast<size_t>(h) * dv * dk];
            for (size_t i = 0; i < size_t(dv) * dk; ++i) s[i] *= g;
            std::vector<double> delta(dv);
            for (uint32_t j = 0; j < dv; ++j) {
                double sum = 0;
                for (uint32_t i = 0; i < dk; ++i) sum += s[j * dk + i] * conv[nk * dk + kh * dk + i] * kn;
                delta[j] = (conv[2 * nk * dk + h * dv + j] - sum) * bt;
            }
            for (uint32_t j = 0; j < dv; ++j)
                for (uint32_t i = 0; i < dk; ++i) s[j * dk + i] += conv[nk * dk + kh * dk + i] * kn * delta[j];
            for (uint32_t j = 0; j < dv; ++j) {
                double sum = 0;
                for (uint32_t i = 0; i < dk; ++i) sum += s[j * dk + i] * conv[kh * dk + i] * qn;
                out_ref[h * dv + j] = sum / std::sqrt(double(dv));
            }
            float qsf = 0, ksf = 0;
            for (uint32_t i = 0; i < dk; ++i) {
                qsf += convf[kh * dk + i] * convf[kh * dk + i];
                ksf += convf[nk * dk + kh * dk + i] * convf[nk * dk + kh * dk + i];
            }
            for (uint32_t j = 0; j < dv; ++j)
                out_vm[h * dv + j] = vm::gdn_column(convf.data(), alpha.data(), beta.data(), dt.data(), a.data(), S.data(), nk,
                                                    nv, dk, dv, h, j, vm::l2_inv(qsf, eps), vm::l2_inv(ksf, eps));
        }
        for (size_t i = 0; i < out_ref.size(); ++i) max_err = std::max(max_err, std::fabs(out_ref[i] - out_vm[i]));
        // gated norm of head 0
        double ss = 0;
        for (uint32_t j = 0; j < dv; ++j) ss += out_vm[j] * out_vm[j];
        const float inv = vm::rms_inv(static_cast<float>(ss), dv, eps);
        ok = true;
        for (uint32_t j = 0; j < dv; ++j) {
            const double want = out_vm[j] / std::sqrt(ss / dv + eps) * nw[j] / (1 + std::exp(-z[j]));
            ok = ok && close(vm::gated_norm_elem(static_cast<float>(out_vm[j]), inv, nw[j], z[j], false), want, 1e-4, 1e-6);
        }
        check(ok, "gated norm: rms(o) * w * sigmoid(z)");
    }
    check(max_err < 1e-4, "GDN delta rule tracks ggml gated_delta_net over 5 tokens (state carried)", std::to_string(max_err));
}

// ---- MLA absorb, window ------------------------------------------------------------------------------------------
void mla() {
    const uint32_t H = 3, nope = 12, rope = 4, kvl = 20, stride = nope + rope;
    auto q = randv(H * stride), wk = randv(static_cast<size_t>(H) * kvl * nope);
    std::vector<uint16_t> wk16(wk.size());
    for (size_t i = 0; i < wk.size(); ++i) wk16[i] = f2h(wk[i]);
    bool ok32 = true, ok16 = true;
    for (uint32_t h = 0; h < H; ++h)
        for (uint32_t r = 0; r < kvl; ++r) {
            double want = 0, want16 = 0;
            for (uint32_t n = 0; n < nope; ++n) {
                want += double(wk[(h * kvl + r) * nope + n]) * q[h * stride + n];
                want16 += double(vm::half_to_float(wk16[(h * kvl + r) * nope + n])) * q[h * stride + n];
            }
            ok32 = ok32 && close(vm::mla_absorb(q.data(), wk.data(), nullptr, h, r, nope, kvl, stride), want);
            ok16 = ok16 && close(vm::mla_absorb(q.data(), nullptr, wk16.data(), h, r, nope, kvl, stride), want16);
        }
    check(ok32 && ok16, "MLA absorb: q_nope @ wk_b per head (F32 and F16 weights)");
    check(vm::window_start(10, 0) == 0 && vm::window_start(10, 4) == 6 && vm::window_start(3, 4) == 0,
          "sliding window keeps the last `window` tokens");
    uint16_t samples[] = {0x3c00, 0xc000, 0x0001, 0x7bff, 0x0000, 0x8000, 0x3555};
    bool hok = true;
    for (uint16_t h : samples) {
        const float f = vm::half_to_float(h);
        _Float16 r;
        std::memcpy(&r, &h, 2);
        hok = hok && (f == static_cast<float>(r));
    }
    check(hok, "fp16 -> fp32 conversion is exact (normal, subnormal, zero, sign)");
}

// ---- indexers ----------------------------------------------------------------------------------------------------
void indexers() {
    const uint32_t heads = 4, dim = 16;
    auto q = randv(heads * dim), k = randv(dim), w = randv(heads);
    double want = 0, want_w = 0;
    for (uint32_t h = 0; h < heads; ++h) {
        double d = 0;
        for (uint32_t i = 0; i < dim; ++i) d += double(q[h * dim + i]) * k[i];
        want += std::max(0.0, d);
        want_w += w[h] * std::max(0.0, d);
    }
    check(close(vm::indexer_score(q.data(), k.data(), nullptr, heads, dim, 1.0f), want), "QSA score: sum_h relu(q_h . k)");
    const float sc = 1.0f / std::sqrt(float(dim * heads));
    check(close(vm::indexer_score(q.data(), k.data(), w.data(), heads, dim, sc), want_w * sc),
          "DSA score: sum_h w_h relu(q_h . k) / sqrt(dim * heads)");
    // ordering key: larger score first, then smaller index; negative and positive scores
    std::vector<float> s = {0.5f, -1.0f, 0.5f, 2.0f, -0.0f, 0.0f, -3.5f, 1e-30f};
    std::vector<uint32_t> idx(s.size());
    for (uint32_t i = 0; i < idx.size(); ++i) idx[i] = i;
    std::sort(idx.begin(), idx.end(), [&](uint32_t a, uint32_t b) { return vm::topk_key(s[a], a) > vm::topk_key(s[b], b); });
    check(idx == std::vector<uint32_t>({3, 0, 2, 7, 5, 4, 1, 6}) || idx == std::vector<uint32_t>({3, 0, 2, 7, 4, 5, 1, 6}),
          "top-k key orders by score then index");
    check(vm::topk_key(0.5f, 0) > vm::topk_key(0.5f, 2), "a tie keeps the smaller index first");
}

// ---- PLE ---------------------------------------------------------------------------------------------------------
void ple() {
    const uint32_t d = 32;
    for (float dot : {-50.0f, -1e-9f, 0.0f, 3e-7f, 7.0f}) {
        const double s = dot / std::sqrt(double(d));
        const double mag = std::sqrt(std::max(std::fabs(s), 1e-6));
        const double sg = s > 0 ? 1 : (s < 0 ? -1 : 0);
        check(close(vm::ple_gate(dot, d), 1 / (1 + std::exp(-sg * mag)), 1e-5, 1e-7), "PLE gate: sigmoid(sgn(s) sqrt(|s|))");
    }
    const uint32_t K = 4, dil = 3, H = (K - 1) * dil;
    auto w = randv(K);
    std::vector<float> hist(H, 0.0f), xs;
    bool ok = true;
    for (int t = 0; t < 20; ++t) {
        const float x = uni(-1, 1);
        xs.push_back(x);
        double want = 0;  // out[t] = sum_k w[k] x[t - (K-1-k)*dil], zero before the start
        for (uint32_t k = 0; k < K; ++k) {
            const int src = t - static_cast<int>((K - 1 - k) * dil);
            if (src >= 0) want += w[k] * xs[src];
        }
        ok = ok && close(vm::ple_conv_channel(hist.data(), w.data(), x, K, dil), want, 1e-5, 1e-6);
        vm::ple_conv_shift(hist.data(), x, K, dil);
    }
    check(ok, "PLE dilated causal conv over 20 tokens matches the shifted-copy sum");
}

}  // namespace

int main() {
    iq_decoders();
    hyper_connections();
    gated_delta_net();
    mla();
    indexers();
    ple();
    if (failures) {
        std::printf("test_vm_ops: %d of %d checks failed\n", failures, checks);
        return 1;
    }
    std::printf("test_vm_ops: all %d checks passed\n", checks);
    return 0;
}

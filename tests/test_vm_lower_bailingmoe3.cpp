// SPDX-License-Identifier: AGPL-3.0-only
// bailingmoe3 (Ling-3.2) parity and plan checks, on the CPU:
//   * vmmath::kda_gate / kda_column (the KdaDelta opcode) == llama.cpp bailingmoe3.cpp's gate and l2 norms feeding
//     ggml_compute_forward_gated_delta_net_one_chunk (ggml-cpu/ops.cpp, the fused op used with fused_gdn_ar and
//     n_rs_seq > 0), transcribed literally: key row i of S decays by exp(g_i);
//   * vmmath::router_sigmoid_group_topk (GroupLimitedRouter) == build_moe_ffn's sigmoid + exp_probs_b selection,
//     top-2 group scores, top n_group_used groups, -inf mask, top-k, unbiased weights, norm clamp and scale;
//   * vmmath::silu_clamp_post (SiluClampPost) == build_ffn / build_moe_ffn's non-swiglu_clamp branch;
//   * the lowering: family selection, launch / kernel shape (standalone KDA / grouped-router / K-quant expert launches),
//     no missing capability, KDA head-sharding at TP > 1 with MLA layers whole, the flags on exactly the layers that
//     need them, TP ArTiles, and the io annotations pass the dataflow invariants (core/vm_dataflow);
//   * core/vm_ling_dispatch: kernarg sizes, grids (work-items) and the fail-closed shape refusals;
//   * opt-in (VJ_REAL_GGUF_LING = first shard of a real Ling-3.2 GGUF): describe + check_tensors on the real header.
#include "core/gguf_reader.hpp"
#include "core/vm_activation_layout.hpp"
#include "core/vm_dataflow.hpp"
#include "core/vm_layer_program.hpp"
#include "core/vm_ling_dispatch.hpp"
#include "core/vm_lower_bailingmoe3.hpp"
#include "models/model_blueprints.hpp"
#include "ops/kernels/vj_ling_abi.hpp"
#include "ops/kernels/vj_ling_straight_abi.hpp"
#include "ops/kernels/vj_vm_router.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <functional>
#include <string>
#include <vector>

namespace {

int failures = 0;
void check(bool ok, const std::string& w) {
    if (!ok) {
        ++failures;
        std::printf("FAIL %s\n", w.c_str());
    }
}
namespace vmm = vegajet::vmmath;
namespace bp = vegajet::blueprint;
namespace vp = vegajet::vmplan;
namespace vm = vegajet::vm;

float sigm(float x) { return 1.0f / (1.0f + std::exp(-x)); }
float rel(float a, float b) { return std::fabs(a - b) / std::max(1e-6f, std::max(std::fabs(a), std::fabs(b))); }

// ---------------------------------------------------------------- KDA
// build_gdn_l2_norm: ggml_scale(ggml_rms_norm(x, eps / n), 1 / sqrt(n)); ggml_rms_norm sums in ggml_float (double).
void ref_l2(float* x, int n, float eps) {
    double sum = 0.0;
    for (int i = 0; i < n; ++i) sum += double(x[i]) * x[i];
    const float mean = float(sum / n);
    const float scale = 1.0f / std::sqrt(mean + eps / n);
    for (int i = 0; i < n; ++i) x[i] = x[i] * scale * (1.0f / std::sqrt(float(n)));
}

void test_kda() {
    const int H = 3, S = 16, T = 6;
    const float lb = -5.0f, eps = 1e-6f;
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> a(H), M_ref(size_t(H) * S * S, 0.0f), st(size_t(H) * S * S, 0.0f);
    for (float& x : a) x = std::exp(0.3f * nd(rng));  // ssm_a = exp(A_log) > 0
    std::vector<float> dt(size_t(H) * S);
    for (float& x : dt) x = 0.5f * nd(rng);
    float worst = 0.0f;
    for (int t = 0; t < T; ++t) {
        std::vector<float> q(H * S), k(H * S), v(H * S), f(H * S), beta(H);
        for (float& x : q) x = nd(rng);
        for (float& x : k) x = nd(rng);
        for (float& x : v) x = nd(rng);
        for (float& x : f) x = 2.0f * nd(rng);
        for (float& x : beta) x = nd(rng);
        // ---- reference: bailingmoe3.cpp prelude + the fused op, literally
        std::vector<float> rq = q, rk = k, g(H * S), out_ref(H * S);
        for (int h = 0; h < H; ++h) {
            ref_l2(&rq[h * S], S, eps);
            ref_l2(&rk[h * S], S, eps);
            for (int i = 0; i < S; ++i)
                g[h * S + i] = sigm((f[h * S + i] + dt[h * S + i]) * a[h]) * lb;  // ggml_scale(sigmoid(mul(gate, a)), lb)
        }
        const float scale = 1.0f / std::sqrt(float(S));
        for (int h = 0; h < H; ++h) {
            float* s_out = &M_ref[size_t(h) * S * S];  // s_out[j*S + i] = S[i][j]
            const float* q_d = &rq[h * S];
            const float* k_d = &rk[h * S];
            const float* v_d = &v[h * S];
            const float* g_d = &g[h * S];
            const float beta_val = sigm(beta[h]);
            std::vector<float> delta(S);
            for (int i = 0; i < S; ++i) delta[i] = std::exp(g_d[i]);
            for (int j = 0; j < S; ++j)
                for (int i = 0; i < S; ++i) s_out[j * S + i] *= delta[i];
            for (int j = 0; j < S; ++j) {
                float sum = 0.0f;
                for (int i = 0; i < S; ++i) sum += s_out[j * S + i] * k_d[i];
                delta[j] = (v_d[j] - sum) * beta_val;
            }
            for (int j = 0; j < S; ++j)
                for (int i = 0; i < S; ++i) s_out[j * S + i] += k_d[i] * delta[j];
            for (int j = 0; j < S; ++j) {
                float sum = 0.0f;
                for (int i = 0; i < S; ++i) sum += s_out[j * S + i] * q_d[i];
                out_ref[h * S + j] = sum * scale;
            }
        }
        // ---- VegaJet: the KdaDelta opcode math
        std::vector<float> gv(H * S), out(H * S);
        for (int h = 0; h < H; ++h)
            for (int i = 0; i < S; ++i) gv[h * S + i] = vmm::kda_gate(f[h * S + i], dt[h * S + i], a[h], lb);
        for (int h = 0; h < H; ++h) {
            float sq = 0.0f, sk = 0.0f;
            for (int i = 0; i < S; ++i) {
                sq += q[h * S + i] * q[h * S + i];
                sk += k[h * S + i] * k[h * S + i];
            }
            const float qi = vmm::l2_inv(sq, eps), ki = vmm::l2_inv(sk, eps);
            for (int j = 0; j < S; ++j)
                out[h * S + j] = vmm::kda_column(q.data(), k.data(), v.data(), gv.data(), beta.data(), st.data(), S, S,
                                                 uint32_t(h), uint32_t(j), qi, ki);
        }
        for (int i = 0; i < H * S; ++i) {
            worst = std::max(worst, rel(out[i], out_ref[i]));
            check(rel(gv[i], g[i]) < 1e-6f, "kda gate t" + std::to_string(t) + " i" + std::to_string(i));
        }
        for (size_t i = 0; i < st.size(); ++i) worst = std::max(worst, rel(st[i], M_ref[i]) * (std::fabs(M_ref[i]) > 1e-3f));
    }
    check(worst < 2e-4f, "kda output / state vs ggml fused gated_delta_net (worst rel " + std::to_string(worst) + ")");
    std::printf("kda: worst rel %.3g over %d tokens\n", worst, T);
}

// ---------------------------------------------------------------- group-limited router
// build_moe_ffn (gating SIGMOID, exp_probs_b, n_expert_groups > 1), argsort descending.
std::vector<int> argsort_desc(const std::vector<float>& v) {
    std::vector<int> i(v.size());
    std::iota(i.begin(), i.end(), 0);
    std::stable_sort(i.begin(), i.end(), [&](int a, int b) { return v[a] > v[b]; });
    return i;
}
void ref_router(const std::vector<float>& logits, const std::vector<float>& bias, int groups, int used, int k,
                bool norm, float scale, std::vector<int>& ids, std::vector<float>& w) {
    const int E = int(logits.size()), per = E / groups;
    std::vector<float> probs(E), sel(E);
    for (int e = 0; e < E; ++e) probs[e] = sigm(logits[e]), sel[e] = probs[e] + bias[e];
    std::vector<float> gs(groups);
    for (int gi = 0; gi < groups; ++gi) {
        std::vector<float> grp(sel.begin() + gi * per, sel.begin() + (gi + 1) * per);
        const auto o = argsort_desc(grp);
        gs[gi] = grp[o[0]] + grp[o[1]];
    }
    const auto go = argsort_desc(gs);
    std::vector<float> masked(E, -INFINITY);
    for (int u = 0; u < used; ++u)
        for (int e = go[u] * per; e < (go[u] + 1) * per; ++e) masked[e] = sel[e];
    const auto eo = argsort_desc(masked);
    ids.assign(eo.begin(), eo.begin() + k);
    w.resize(k);
    float sum = 0.0f;
    for (int j = 0; j < k; ++j) sum += (w[j] = probs[ids[j]]);
    if (norm) for (float& x : w) x /= std::max(sum, 6.103515625e-5f);
    if (scale != 0.0f && scale != 1.0f) for (float& x : w) x *= scale;
}

void test_router() {
    const int E = 512, G = 8, U = 4, K = 8;
    std::mt19937 rng(11);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    int mismatched = 0;
    float worst = 0.0f;
    for (int trial = 0; trial < 200; ++trial) {
        std::vector<float> lg(E), b(E);
        for (float& x : lg) x = 2.0f * nd(rng);
        for (float& x : b) x = 0.1f * nd(rng);
        std::vector<int> rid;
        std::vector<float> rw;
        ref_router(lg, b, G, U, K, true, 2.5f, rid, rw);
        std::vector<uint8_t> elig(E);
        uint32_t ids[K];
        float w[K];
        const bool ok = vmm::router_sigmoid_group_topk(lg.data(), b.data(), E, G, U, K, true, 2.5f, elig.data(), ids, w);
        check(ok, "group router accepted");
        for (int j = 0; j < K; ++j) {
            if (int(ids[j]) != rid[j]) ++mismatched;
            worst = std::max(worst, rel(w[j], rw[j]));
        }
        // every pick lies in one of the U kept groups and the weights sum to the scale
        std::vector<int> gseen;
        float sum = 0.0f;
        for (int j = 0; j < K; ++j) {
            gseen.push_back(int(ids[j]) / (E / G));
            sum += w[j];
        }
        std::sort(gseen.begin(), gseen.end());
        check(std::unique(gseen.begin(), gseen.end()) - gseen.begin() <= U, "picks span at most n_group_used groups");
        check(std::fabs(sum - 2.5f) < 1e-4f, "normalised weights sum to expert_weights_scale");
    }
    check(mismatched == 0, "group router ids vs build_moe_ffn (" + std::to_string(mismatched) + " mismatches)");
    check(worst < 1e-6f, "group router weights vs build_moe_ffn (worst rel " + std::to_string(worst) + ")");
    // the grouping changes the answer: ungrouped top-k over the same scores differs on some input
    int differs = 0;
    for (int trial = 0; trial < 50; ++trial) {
        std::vector<float> lg(E), b(E, 0.0f);
        for (float& x : lg) x = 2.0f * nd(rng);
        std::vector<uint8_t> elig(E);
        uint32_t a[K], c[K];
        float wa[K], wc[K];
        vmm::router_sigmoid_group_topk(lg.data(), b.data(), E, G, U, K, true, 2.5f, elig.data(), a, wa);
        vmm::router_sigmoid_topk(lg.data(), b.data(), E, K, true, 2.5f, c, wc);
        differs += !std::equal(a, a + K, c);
    }
    check(differs > 0, "group-limited selection differs from plain top-k on random logits");
    std::vector<uint8_t> elig(E);
    std::vector<float> z(E, 0.0f);
    uint32_t ids[K];
    float w[K];
    check(!vmm::router_sigmoid_group_topk(z.data(), nullptr, E, 7, 4, K, true, 1.0f, elig.data(), ids, w), "E % groups refused");
    check(!vmm::router_sigmoid_group_topk(z.data(), nullptr, E, 8, 8, K, true, 1.0f, elig.data(), ids, w), "used >= groups refused");
    check(!vmm::router_sigmoid_group_topk(z.data(), nullptr, E, 8, 0, K, true, 1.0f, elig.data(), ids, w), "used == 0 refused");
    std::printf("router: %d ids mismatched, worst weight rel %.3g, plain top-k differs on %d/50\n", mismatched, worst, differs);
}

// ---------------------------------------------------------------- post-SiLU clamp
void test_clamp() {
    const float L = 4.0f;
    for (float a : {-8.0f, -1.0f, 0.0f, 0.5f, 3.0f, 4.0f, 6.0f, 10.0f})
        for (float b : {-9.0f, -2.0f, 0.0f, 1.5f, 5.0f}) {
            const float up = std::min(std::max(b, -L), L);
            const float act = std::min(a / (1.0f + std::exp(-a)), L);  // ggml_clamp(silu, -inf, limit)
            check(rel(vmm::silu_clamp_post(a, b, L), act * up) < 1e-6f, "silu_clamp_post a=" + std::to_string(a));
            check(rel(vmm::silu_clamp_post(a, b, 0.0f), vmm::silu(a) * b) < 1e-6f, "no clamp at limit 0");
        }
    // not the swiglu_clamp form: silu(min(a, L)) * clamp(b) is smaller for large a
    const float post = vmm::silu_clamp_post(10.0f, 1.0f, L), pre = vmm::silu(std::min(10.0f, L)) * 1.0f;
    check(post == L && pre < L - 0.05f, "post-SiLU clamp differs from SwigluClamp (" + std::to_string(post) + " vs " +
                                            std::to_string(pre) + ")");
}

// ---------------------------------------------------------------- lowering
bp::Description tiny_ling() {
    bp::Description d;
    d.arch = "bailingmoe3";
    bp::Dims& D = d.dims;
    D.d_model = 256;
    D.vocab = 1024;
    D.n_layers = 6;
    D.nextn_layers = 1;
    D.n_q_heads = 4;
    D.n_kv_heads = 1;
    D.gdn_k_groups = D.gdn_v_heads = 4;
    D.gdn_k_dim = D.gdn_v_dim = 128;  // vj_kda_recur_chunk_kernel: 128-wide heads (sharded at TP=3)
    D.conv_kernel = 4;
    D.kv_lora = 128;
    D.qk_rope = 32;
    D.qk_nope = 64;
    D.v_head_dim = 64;
    D.dense_ff = 512;
    D.n_experts = 64;
    D.top_k = 4;
    D.expert_ff = 64;
    D.shared_ff = 64;
    D.leading_dense = 1;
    D.expert_gating = 2;
    D.expert_norm = 1;
    D.expert_scale = 2.5f;
    D.expert_groups = 8;
    D.expert_groups_used = 4;
    D.kda_gate_lower_bound = -5.0f;
    D.rope_interleaved = true;
    d.mixer = {bp::Mixer::Kda, bp::Mixer::Kda, bp::Mixer::Mla, bp::Mixer::Kda, bp::Mixer::Kda, bp::Mixer::Mla};
    d.ffn = {bp::Ffn::Dense, bp::Ffn::Moe, bp::Ffn::Moe, bp::Ffn::Moe, bp::Ffn::Moe, bp::Ffn::Moe};
    d.swiglu_clamp_exp = {0, 0, 0, 0, 4, 4};
    d.swiglu_clamp_shexp = {0, 0, 0, 5, 5, 7};
    d.tensors.push_back({"blk.1.ffn_up_shexp.weight", {{256, 64}}, true});
    return d;
}

const vp::Missing* gap(const vp::TokenPlan& p, const std::string& needle) {
    for (const auto& m : p.missing)
        if (m.capability.find(needle) != std::string::npos) return &m;
    return nullptr;
}

void test_plan() {
    const bp::Description d = tiny_ling();
    check(vp::is_kda_mla_family(d), "KDA + MLA family selected by metadata");
    const auto count = [](const vp::Launch& l, vm::Opcode op) { return std::count(l.ops.begin(), l.ops.end(), op); };
    const auto flagged = [](const vp::Launch& l, vm::Opcode op, uint32_t f) {
        for (size_t i = 0; i < l.ops.size(); ++i)
            if (l.ops[i] == op && i < l.flags.size() && (l.flags[i] & f)) return true;
        return false;
    };
    for (const bool fused : {true, false})  // VJ_LING_KQ_FUSED unset (default) / "0" (the A/B reference)
    for (const auto efmt : {vegajet::quant::NativeFormat::VJ_Q4_DOT8, vegajet::quant::NativeFormat::VJ_IQ_PACKED})
        for (uint32_t tp : {1u, 3u}) {
            const bool iq = efmt == vegajet::quant::NativeFormat::VJ_IQ_PACKED;
            if (fused) unsetenv("VJ_LING_KQ_FUSED");
            else setenv("VJ_LING_KQ_FUSED", "0", 1);
            const vp::TokenPlan p = vp::build_token_plan(d, efmt, tp);
            unsetenv("VJ_LING_KQ_FUSED");
            const std::string T = std::string(" (tp ") + std::to_string(tp) + (iq ? ", iq" : "") +
                                  (fused ? ", kq fused)" : ", kq 3-launch)");
            check(p.complete(), "no missing capability" + T + ": " + p.summary());
            // 4 KDA x 3 + 2 MLA x 1 + 1 dense FFN + 5 MoE x (3 | + 2 fused or 3 unfused K-quant expert launches) + head
            check(p.launches.size() == 4 * 3 + 2 + 1 + 5 * (iq ? (fused ? 5 : 6) : 3) + 1, "launch count" + T);
            size_t kq = 0, kq_requant = 0, kq_gu_q8 = 0;
            for (const auto& l : p.launches) {
                if (l.kernel != vp::Kernel::LingKq) continue;
                ++kq;
                if (count(l, vm::QuantizeF32) == 1 && l.ops.size() == 1) ++kq_requant;
                if (count(l, vm::GemvIqPacked) == 2 && count(l, vm::ActMulQ8) == 1 && count(l, vm::ActMulF32) == 0) {
                    ++kq_gu_q8;
                    for (size_t i = 0; i < l.ops.size(); ++i)
                        if (l.ops[i] == vm::ActMulQ8)
                            check(l.io[i] == "eq,es<eg,eu", "fused gu writes eq,es straight from eg,eu" + T + ": " + l.io[i]);
                }
                for (const auto& io : l.io)
                    if (fused) check(io.find("em") == std::string::npos, "fused: no FP32 em value at all" + T + ": " + io);
            }
            check(kq == (iq ? 5u * (fused ? 2u : 3u) : 0u), "vj_ling_kq launches per MoE layer" + T);
            check(kq_requant == (iq && !fused ? 5u : 0u) && kq_gu_q8 == (iq && fused ? 5u : 0u),
                  "requant launch only in the 3-launch reference" + T);
            // TP=3: the KDA layers are head-sharded, the MLA layers (and the nextn block) stay whole
            check(p.replicate_mixer == (tp == 1), "KDA head-sharded only at TP > 1" + T);
            if (tp > 1) check(p.replicated_layers == std::vector<uint32_t>({2, 5, 6}), "MLA layers replicated" + T);
            std::vector<uint32_t> kda_layers, router_layers, gate_layers, clamp_e, clamp_s;
            for (size_t li = 0; li < p.launches.size(); ++li) {
                const auto& l = p.launches[li];
                check(l.flags.size() == l.ops.size() && l.roles.size() == l.ops.size(), "flags / roles parallel to ops" + T);
                if (l.kernel == vp::Kernel::Kda) {
                    kda_layers.push_back(uint32_t(l.layer));
                    check(vp::is_standalone(l.kernel), "KDA launch is standalone" + T);
                    check(count(l, vm::GdnConv) == 3 && count(l, vm::KdaDelta) == 1 && count(l, vm::GatedNorm) == 1,
                          "KDA launch: three convs, the delta rule, the gated norm" + T);
                    const auto& o = p.launches[li + 1];
                    check(o.kernel == vp::Kernel::Gdn && count(o, vm::ArTile) == (tp > 1 ? 1 : 0),
                          "KDA output projection: an ArTile only when sharded" + T);
                }
                if (l.kernel == vp::Kernel::Mla) {
                    check(count(l, vm::ArTile) == 0, "no ArTile after a replicated MLA" + T);
                    if (flagged(l, vm::GatedNorm, vm::GateRowBroadcast)) gate_layers.push_back(uint32_t(l.layer));
                }
                if (l.kernel == vp::Kernel::LingRouter) {
                    check(l.ops.size() == 1 && flagged(l, vm::MoeRouterTopK, vm::GroupLimitedRouter),
                          "router launch: one GroupLimitedRouter MoeRouterTopK" + T);
                    router_layers.push_back(uint32_t(l.layer));
                }
                if (l.kernel == vp::Kernel::LingKq) check(iq, "vj_ling_kq launches only for in-place K-quant experts" + T);
                // A DOT8 4 / 3 / 2-bit expert GEMV reads Sub4 activations (packed int4 + {scale, sum}): its gate / up
                // must read the "efq,efs" quantisation of the FP32 FFN input, never ArResRmsQ8's plain fn,fs (the live
                // TP=3 garbage: wrong decode plus a read past the end of fs).
                for (size_t i = 0; i < l.ops.size(); ++i) {
                    if (l.ops[i] != vm::GemvQ4Dot8 || l.roles[i].find("_exps") == std::string::npos ||
                        l.roles[i].find("down") != std::string::npos)
                        continue;
                    check(l.io[i].find("<efq,efs,ids") != std::string::npos,
                          "Q4_DOT8 routed gate / up read the Sub4 efq,efs activation, not fn,fs" + T + ": " + l.io[i]);
                }
                if (!iq && l.layer >= 0 && count(l, vm::RmsF32) == 1 && count(l, vm::GemvF32) == 1) {
                    bool q = false;
                    for (size_t i = 0; i < l.ops.size(); ++i) q = q || (l.ops[i] == vm::QuantizeF32 && l.io[i] == "efq,efs<fr");
                    check(q, "Q4_DOT8 MoE layer quantises fr into efq,efs beside the router" + T);
                }
                if (iq)
                    for (size_t i = 0; i < l.ops.size(); ++i)
                        check(!(l.ops[i] == vm::QuantizeF32 && l.io[i] == "efq,efs<fr"), "no Sub4 quantisation in K-quant plans" + T);
                if (flagged(l, vm::ActMulQ8, vm::SiluClampPost) || flagged(l, vm::ActMulF32, vm::SiluClampPost)) {
                    for (size_t i = 0; i < l.ops.size(); ++i)
                        if ((l.ops[i] == vm::ActMulQ8 || l.ops[i] == vm::ActMulF32) && (l.flags[i] & vm::SiluClampPost))
                            (l.roles[i] == vp::kSharedClampRole ? clamp_s : clamp_e).push_back(uint32_t(l.layer));
                }
            }
            check(kda_layers == std::vector<uint32_t>({0, 1, 3, 4}), "KDA launches on the KDA layers" + T);
            check(router_layers == std::vector<uint32_t>({1, 2, 3, 4, 5}), "grouped router on the MoE layers" + T);
            check(gate_layers == std::vector<uint32_t>({2, 5}), "per-head gate on the MLA layers" + T);
            check(clamp_e == std::vector<uint32_t>({4, 5}) && clamp_s == std::vector<uint32_t>({3, 4, 5}),
                  "post-SiLU clamps on the clamped layers" + T);
            const auto flow = vegajet::vmflow::analyze(p, p.host_writes);
            check(flow.unannotated.empty(), "every op annotated" + T);
            check(flow.ok(), "dataflow invariants" + T + (flow.errors.empty() ? "" : ": " + flow.errors[0]));
            // The value the embedded-MTP drafter's hnorm() reads is the POST-head-norm hidden, never the raw residual
            // (llama.cpp bailingmoe3.cpp:371-373 publishes cb(cur, "h_nextn") after build_norm(inpL, output_norm), and
            // graph_mtp:418 normalises that with nextn.hnorm). vm_engine captures it by this name, so a rename or a
            // dropped pre-head norm would silently fall back to $res -- the pre-norm residual -- and the draft would
            // be wrong on every row.
            const std::string own_hn = "L" + std::to_string(d.dims.n_layers - 1) + ".hn";
            check(flow.values.count("H.hn") == 1 || flow.values.count(own_hn) == 1,
                  "the trunk plan publishes its post-head-norm hidden as H.hn / " + own_hn + T);
        }
    {  // the MTP draft step: an MLA nextn block (attn_norm .. head), $x written by r0.mtp's fuse
        const vp::TokenPlan m = vp::lower_bailingmoe3_mtp(d, vegajet::quant::NativeFormat::VJ_Q4_DOT8, 3);
        check(m.complete(), "nextn plan complete: " + m.summary());
        check(m.launches.size() == 5 && m.launches[0].layer == 6 && m.launches[0].kernel == vp::Kernel::Mla,
              "nextn plan: MLA, FFN (+ router), head on block n_layers");
        const auto flow = vegajet::vmflow::analyze(m, m.host_writes);
        check(flow.ok() && flow.unannotated.empty(), "nextn dataflow" + (flow.errors.empty() ? "" : ": " + flow.errors[0]));
        // The chained draft tap: llama.cpp graph_mtp ends on shared_head_norm and publishes that as t_h_nextn, which
        // the next step's hnorm() consumes. vm_engine feeds exactly this value (s.mtp.chain_h_va) for k > 0; $x (the
        // FFN combine output, no block residual, no head norm) is not a substitute.
        check(flow.values.count("L" + std::to_string(d.dims.n_layers) + ".hn") == 1,
              "the nextn plan publishes its post-shared_head_norm hidden as the chained draft tap");
        bp::Description none = d;
        none.dims.nextn_layers = 0;
        check(!vp::lower_bailingmoe3_mtp(none, vegajet::quant::NativeFormat::VJ_Q4_DOT8, 1).complete(), "no nextn: refused");
        // r0.mtp's one-layer clone (blk.<n_layers> renamed blk.0, mixer = the nextn block's MLA) stays in the family
        bp::Description clone = d;
        clone.dims.n_layers = 1;
        clone.mixer = {bp::Mixer::Mla};
        clone.ffn = {bp::Ffn::Moe};
        check(vp::is_kda_mla_family(clone), "the MLA-only MTP clone keeps the KDA + MLA lowering");
        check(vp::build_token_plan(clone, vegajet::quant::NativeFormat::VJ_Q4_DOT8, 1).complete(), "MTP clone plan complete");
    }
    {  // no clamps, no groups: the router stays inside the FFN launch, no clamp flag anywhere
        bp::Description e = d;
        e.swiglu_clamp_exp.clear();
        e.swiglu_clamp_shexp.clear();
        e.dims.expert_groups = 0;
        const vp::TokenPlan p = vp::build_token_plan(e, vegajet::quant::NativeFormat::VJ_Q4_DOT8, 1);
        bool router = false, clamp = false;
        for (const auto& l : p.launches) {
            router = router || l.kernel == vp::Kernel::LingRouter;
            for (size_t i = 0; i < l.ops.size(); ++i) clamp = clamp || (l.flags[i] & vm::SiluClampPost);
        }
        check(p.complete() && !router && !clamp, "flags only where needed: " + p.summary());
    }
    {  // the generic lowering refuses group-limited routing instead of ignoring it
        bp::Description q;
        q.arch = "qwen3moe";
        q.dims = d.dims;
        q.dims.n_layers = 2;
        q.dims.n_kv_heads = 4;
        q.dims.head_dim = 64;
        q.mixer.assign(2, bp::Mixer::Gqa);
        q.ffn.assign(2, bp::Ffn::Moe);
        check(!vp::is_kda_mla_family(q), "a GQA model is not the KDA family");
        const vp::TokenPlan p = vp::build_token_plan(q, vegajet::quant::NativeFormat::VJ_Q4_DOT8, 1);
        check(gap(p, "group-limited routing") != nullptr, "generic plan names group-limited routing: " + p.summary());
    }
}

// ---------------------------------------------------------------- standalone kernarg packing (core/vm_ling_dispatch)
void test_dispatch() {
    namespace vl = vegajet::vmling;
    std::string why;
    vl::Dispatch k;
    vl::KdaIn a;
    a.heads = 11;
    const uint64_t ch = 11 * 128 * 4;
    uint64_t va = 0x100000;
    for (uint64_t* p : {&a.q, &a.k, &a.v, &a.f, &a.g}) { *p = va; va += ch; }
    a.beta = va;
    va += 64;
    a.q_bytes = a.k_bytes = a.v_bytes = a.f_bytes = a.g_bytes = a.out_bytes = ch;
    a.beta_bytes = 44;
    a.conv_wq = 0x200000; a.conv_wk = 0x210000; a.conv_wv = 0x220000;
    a.conv = 0x300000; a.state = 0x400000; a.dt_bias = 0x500000; a.ssm_a = 0x510000; a.norm_w = 0x520000; a.out = 0x600000;
    a.conv_bytes = 3 * 11 * 128 * 3 * 4;
    a.state_bytes = 11ull * 128 * 128 * 4;
    a.gate_lower_bound = -5.0f;
    check(vl::pack_kda(a, &k, &why) && k.kernarg_bytes == 152 && k.args.size() == 152 && k.grid_x == 11 * 1024 &&
              k.wg_x == 1024 && k.symbol == "vj_kda_recur_chunk_kernel", "KDA: 152 B, grid = heads x 1024: " + why);
    vl::KdaIn short_beta = a;
    short_beta.beta_bytes = 8;
    check(!vl::pack_kda(short_beta, &k, &why), "KDA: a beta narrower than the heads is refused");
    // T > 1 chunk: vj_kda_recur_chunk_kernel carries the state across its token loop and materialises one snapshot per
    // snapped token (slot s = the state after token T-1-s), so the packer has to name the row strides and refuse
    // snapshot slots that would alias each other -- that aliasing is exactly what a verify rollback reads back.
    vl::KdaIn chunk = a;
    chunk.T = 4;
    chunk.n_snap = 4;
    chunk.proj_row_stride = 11u * 128u * 6u;
    chunk.out_row_stride = 11u * 128u;
    chunk.out_bytes = 4ull * ch;
    chunk.conv_slot_stride = 3u * 11u * 128u * 3u;
    chunk.state_slot_stride = 11u * 128u * 128u;
    check(vl::pack_kda(chunk, &k, &why) && k.kernarg_bytes == 152 && k.grid_x == 11 * 1024 && k.grid_y == 1,
          "KDA: a T = 4 chunk keeps the heads x 1024 geometry: " + why);
    {
        vjling::KdaArgs ka{};
        std::memcpy(&ka, k.args.data(), sizeof ka);
        check(ka.T == 4u && ka.n_snap == 4u && ka.proj_stride == 11u * 128u * 6u && ka.out_stride == 11u * 128u,
              "KDA: a T = 4 chunk carries T, n_snap and both row strides into the kernargs");
    }
    vl::KdaIn alias = chunk;
    alias.state_slot_stride = 11u * 128u * 128u - 1u;
    check(!vl::pack_kda(alias, &k, &why), "KDA: snapshot slots that would overlap are refused");
    vl::KdaIn over_snap = chunk;
    over_snap.n_snap = 5;
    check(!vl::pack_kda(over_snap, &k, &why), "KDA: more snapshot slots than tokens is refused");
    vl::RouterIn r;
    r.logits = 1 << 20; r.ids = 2 << 20; r.weights = 3 << 20;
    r.logits_bytes = 2048; r.ids_bytes = r.weights_bytes = 32;
    r.n_experts = 512; r.groups = 8; r.groups_used = 4; r.top_k = 8; r.scale = 2.5f;
    check(vl::pack_router(r, &k, &why) && k.kernarg_bytes == 48 && k.grid_x == 512 && k.wg_x == 512, "router: 48 B: " + why);
    r.groups_used = 3;
    check(!vl::pack_router(r, &k, &why), "router: a different group geometry is refused");
    vl::KqGuIn g;
    g.gate = 1 << 20; g.up = 2 << 20; g.ids = 3 << 20; g.xq = 4 << 20; g.xd = 5 << 20; g.mid = 6 << 20;
    g.gate_type = 12; g.up_type = 14; g.experts = 512; g.rows = 256; g.k = 2560; g.top_k = 8;
    g.gate_image = 512ull * 256 * 1440; g.up_image = 512ull * 256 * 2100;
    g.mid_bytes = 8 * 256 * 4; g.xq_bytes = 2560; g.xd_bytes = 320; g.ids_bytes = 32;
    check(vl::pack_kq_gu(g, &k, &why) && k.kernarg_bytes == 104 && k.symbol == "vj_ling_kq_gu_1214" &&
              k.grid_x == 32 * 64 && k.grid_y == 8 && k.wg_x == 64, "kq gu: 104 B, (rows / 8 x 64, top_k): " + why);
    g.k = 2048;
    check(!vl::pack_kq_gu(g, &k, &why), "kq gu: k != 2560 is refused (the gu loop is unrolled for 2560)");
    vl::KqGuQ8In gq;
    gq.gate = 1 << 20; gq.up = 2 << 20; gq.ids = 3 << 20; gq.xq = 4 << 20; gq.xd = 5 << 20; gq.q8 = 6 << 20; gq.d = 7 << 20;
    gq.gate_type = 12; gq.up_type = 14; gq.experts = 512; gq.rows = 256; gq.k = 2560; gq.top_k = 8;
    gq.gate_image = 512ull * 256 * 1440; gq.up_image = 512ull * 256 * 2100;
    gq.q8_bytes = 8 * 256; gq.d_bytes = 8 * 8 * 4; gq.xq_bytes = 2560; gq.xd_bytes = 320; gq.ids_bytes = 32;
    gq.clamp = 4.0f;
    check(vl::pack_kq_gu_q8(gq, &k, &why) && k.kernarg_bytes == 112 && k.symbol == "vj_ling_kq_gu_q8_1214" &&
              k.grid_x == 8 * 256 && k.grid_y == 8 && k.wg_x == 256 && k.args.size() == 112,
          "kq gu_q8: 112 B, (rows / 32 x 256, top_k): " + why);
    {
        vjling::VjLingKqGuQ8Args a{};
        std::memcpy(&a, k.args.data(), sizeof(a));
        check(a.out_q8 == reinterpret_cast<int8_t*>(6 << 20) && a.out_d == reinterpret_cast<float*>(7 << 20) &&
                  a.q8_stride == 256 && a.d_stride == 8 && a.gate_row_bytes == 1440 && a.up_row_bytes == 2100 &&
                  a.gate_expert_stride == 256ull * 1440 && a.nslots == 8 && a.clamp == 4.0f && a.rows == 256,
              "kq gu_q8: strides match vj_ling_kq_down's mid_stride / mid_d_stride");
    }
    gq.rows = 248;  // a multiple of 8 (the unfused gu accepts it) but not of the 32-row scale group
    gq.gate_image = 512ull * 248 * 1440; gq.up_image = 512ull * 248 * 2100;
    check(!vl::pack_kq_gu_q8(gq, &k, &why), "kq gu_q8: rows not a multiple of 32 are refused");
    gq.rows = 256; gq.gate_image = 512ull * 256 * 1440; gq.up_image = 512ull * 256 * 2100;
    gq.d_bytes = 8 * 8 * 4 - 4;
    check(!vl::pack_kq_gu_q8(gq, &k, &why), "kq gu_q8: a too small es value is refused");
    gq.d_bytes = 8 * 8 * 4; gq.up_type = 13;
    check(!vl::pack_kq_gu_q8(gq, &k, &why), "kq gu_q8: a type pair without an entry point is refused");
    vl::KqRequantIn q;
    q.mid = 1 << 20; q.q8 = 2 << 20; q.d = 3 << 20; q.rows = 256; q.top_k = 8;
    q.mid_bytes = 8 * 256 * 4; q.q8_bytes = 8 * 256; q.d_bytes = 8 * 8 * 4;
    check(vl::pack_kq_requant(q, &k, &why) && k.kernarg_bytes == 40 && k.grid_x == 64 && k.grid_y == 8, "kq requant: " + why);
    vl::KqDownIn dn;
    dn.w = 1 << 20; dn.ids = 2 << 20; dn.q8 = 3 << 20; dn.d = 4 << 20; dn.out = 5 << 20;
    dn.type = 13; dn.experts = 512; dn.d_model = 2560; dn.k = 256; dn.top_k = 8;
    dn.image = 512ull * 2560 * 176;
    dn.q8_bytes = 8 * 256; dn.d_bytes = 8 * 8 * 4; dn.out_bytes = 8 * 2560 * 4; dn.ids_bytes = 32;
    check(vl::pack_kq_down(dn, &k, &why) && k.kernarg_bytes == 80 && k.symbol == "vj_ling_kq_down_13" &&
              k.grid_x == 80 * 256 && k.grid_y == 8, "kq down: 80 B, (d_model / 32 x 256, top_k): " + why);
    dn.k = 128;
    check(!vl::pack_kq_down(dn, &k, &why), "kq down: a K slice inside a superblock is refused");
    check(vl::kq_row_bytes(12, 2560) == 1440 && vl::kq_row_bytes(14, 256) == 210 && vl::kq_row_bytes(8, 256) == 272 &&
              vl::kq_row_bytes(2, 256) == 144 && vl::kq_row_bytes(10, 256) == 0, "GGUF row bytes per type");
}

// ---------------------------------------------------------------- VJ_LING_FUSE_ROUTER (straight-line rewrite + packer)
// The grouped router folded into vj_ling_ffn_pre_q8: every Kernel::LingRouter launch disappears, its MoeRouterTopK
// (with the GroupLimitedRouter flag, the exp_probs_b role and the ids,wt<lg io) moves into the LingFfnPre launch of
// the same layer behind a phase break, nothing else changes, and the dataflow invariants still hold. Off, the plan is
// exactly the unfused rewrite. The bit parity of ids / wt is the CPU-emulator test of the work package.
void test_fuse_router() {
    namespace vl = vegajet::vmling;
    const bp::Description d = tiny_ling();
    const auto count_k = [](const vp::TokenPlan& p, vp::Kernel k) {
        return std::count_if(p.launches.begin(), p.launches.end(), [&](const vp::Launch& l) { return l.kernel == k; });
    };
    for (const auto efmt : {vegajet::quant::NativeFormat::VJ_Q4_DOT8, vegajet::quant::NativeFormat::VJ_IQ_PACKED})
        for (uint32_t tp : {1u, 3u}) {
            const std::string T = std::string(" (tp ") + std::to_string(tp) +
                                  (efmt == vegajet::quant::NativeFormat::VJ_IQ_PACKED ? ", iq)" : ")");
            const vp::TokenPlan base = vp::build_token_plan(d, efmt, tp);
            const auto routers = count_k(base, vp::Kernel::LingRouter);
            check(routers == 5, "five MoE layers, five router launches" + T);
            vp::TokenPlan off = base, on = base;
            std::string why_off, why_on;
            std::vector<std::string> log_on;
            const bool ok_off = vl::ling_straight_rewrite(&off, true, true, &why_off, nullptr, false);
            const bool ok_on = vl::ling_straight_rewrite(&on, true, true, &why_on, &log_on, true);
            check(ok_off && ok_on, "rewrite with and without the fused router" + T + ": " + why_off + " / " + why_on);
            if (!ok_off || !ok_on) continue;
            const auto pre = count_k(on, vp::Kernel::LingFfnPre);
            check(count_k(off, vp::Kernel::LingRouter) == routers, "VJ_LING_FUSE_ROUTER=0 keeps every router launch" + T);
            check(count_k(on, vp::Kernel::LingRouter) == 0, "fused: no router launch left" + T);
            check(on.launches.size() + size_t(routers) == off.launches.size(), "fused: exactly one launch less per MoE block" + T);
            check(pre == count_k(off, vp::Kernel::LingFfnPre), "same ffn_pre launches" + T);
            uint32_t fused = 0;
            for (const auto& l : on.launches) {
                check(l.flags.empty() || l.flags.size() == l.ops.size(), "flags parallel to ops" + T);
                if (l.kernel != vp::Kernel::LingFfnPre) continue;
                for (size_t i = 0; i < l.ops.size(); ++i) {
                    if (l.ops[i] != vm::MoeRouterTopK) continue;
                    ++fused;
                    check(i > 0 && l.ops[i - 1] == vm::GridBarrier, "fused top-8 after a phase break" + T);
                    check(i + 1 == l.ops.size(), "fused top-8 is the launch's last op" + T);
                    check(l.io[i] == "ids,wt<lg" && l.roles[i] == "exp_probs_b.bias", "fused top-8 io / role: " + l.io[i] + T);
                    check(i < l.flags.size() && (l.flags[i] & vm::GroupLimitedRouter), "fused top-8 keeps GroupLimitedRouter" + T);
                    check(vp::flag_implemented(l.kernel, vm::GroupLimitedRouter) && vp::kernel_runs(l.kernel, vm::MoeRouterTopK),
                          "LingFfnPre honours the router op and flag" + T);
                    bool router_gemv = false;
                    for (size_t j = 0; j < i; ++j) router_gemv = router_gemv || (l.ops[j] == vm::GemvF32 && l.io[j].rfind("lg<", 0) == 0);
                    check(router_gemv, "the same launch writes lg" + T);
                }
            }
            check(fused == uint32_t(routers), "every router moved into its ffn_pre launch" + T);
            // everything but the moved op is identical: drop the fused ops and compare with the unfused plan
            std::vector<vp::Launch> strip;
            for (size_t li = 0; li < off.launches.size(); ++li)
                if (off.launches[li].kernel != vp::Kernel::LingRouter) strip.push_back(off.launches[li]);
            bool same = strip.size() == on.launches.size();
            for (size_t li = 0; same && li < strip.size(); ++li) {
                vp::Launch a = on.launches[li];
                if (a.kernel == vp::Kernel::LingFfnPre && !a.ops.empty() && a.ops.back() == vm::MoeRouterTopK) {
                    for (int z = 0; z < 2; ++z) {  // the op and its phase break
                        a.ops.pop_back(); a.roles.pop_back(); a.io.pop_back();
                        if (!a.flags.empty()) a.flags.pop_back();
                        if (!a.activation_layout.empty()) a.activation_layout.pop_back();
                    }
                }
                same = a.kernel == strip[li].kernel && a.layer == strip[li].layer && a.ops == strip[li].ops &&
                       a.io == strip[li].io && a.roles == strip[li].roles;
            }
            check(same, "fused plan == unfused plan minus the router launches" + T);
            // The fusion must not add a dataflow error. (The unfused straight rewrite of a VJ_Q4_DOT8 expert plan
            // already reports `efq,efs<fr` reading an `fr` that vj_ling_ffn_pre_q8 no longer writes -- a pre-existing
            // finding of the rewrite, reported in this work package's SUMMARY.md, independent of the router.)
            const auto flow_off = vegajet::vmflow::analyze(off, off.host_writes);
            const auto flow_on = vegajet::vmflow::analyze(on, on.host_writes);
            check(flow_on.errors.size() == flow_off.errors.size() && flow_on.unannotated.empty(),
                  "fused router adds no dataflow error" + T + (flow_on.errors.empty() ? "" : ": " + flow_on.errors[0]));
            if (efmt == vegajet::quant::NativeFormat::VJ_IQ_PACKED)
                check(flow_on.ok(), "dataflow invariants after the fused rewrite" + T +
                                        (flow_on.errors.empty() ? "" : ": " + flow_on.errors[0]));
            check(!log_on.empty() && log_on.back().find("(5 with the fused router)") != std::string::npos,
                  "rewrite log names the fused routers" + T + ": " + (log_on.empty() ? "" : log_on.back()));
        }

    // ---- the packer: kernarg layout of the fused fields and the fail-closed refusals --------------------------------
    vl::FfnPreIn in;
    in.hidden = 1 << 20; in.delta = 2 << 20; in.hout = 3 << 20; in.gate = 4 << 20;
    in.rw = 5 << 20; in.logits = 6 << 20; in.logits_bytes = 2048;
    in.gw = 7 << 20; in.gs = 8 << 20; in.gy = 9 << 20; in.uw = 10 << 20; in.us = 11 << 20; in.uy = 12 << 20;
    in.gy_bytes = in.uy_bytes = 768 * 4;
    in.d = 2560; in.rrows = 512; in.grows = 768; in.urows = 768; in.rbf16 = 1; in.eps = 1e-6f;
    vl::Dispatch k;
    std::string why;
    check(vl::pack_ffn_pre(in, &k, &why) && k.kernarg_bytes == 176 && k.grid_x == (128 + 48) * 256,
          "ffn_pre: 176 B, 128 router + 48 shared work-groups: " + why);
    {
        vjling::straight::FfnPreArgs a{};
        std::memcpy(&a, k.args.data(), sizeof a);
        check(!a.ids && !a.wt && !a.rcount && !a.rbias, "ffn_pre: router fields null when the router is not fused");
    }
    vl::FfnPreIn f = in;
    f.ids = 13 << 20; f.wt = 14 << 20; f.rcount = 15 << 20; f.bias = 16 << 20;
    f.ids_bytes = f.wt_bytes = 32;
    f.n_experts = 512; f.groups = 8; f.groups_used = 4; f.top_k = 8; f.scale = 2.5f; f.norm_w = true; f.sigmoid = true;
    check(vl::pack_ffn_pre(f, &k, &why) && k.kernarg_bytes == 176 && k.grid_x == (128 + 48) * 256,
          "ffn_pre + fused router: same size, same grid: " + why);
    {
        vjling::straight::FfnPreArgs a{};
        std::memcpy(&a, k.args.data(), sizeof a);
        check(reinterpret_cast<uint64_t>(a.ids) == f.ids && reinterpret_cast<uint64_t>(a.wt) == f.wt &&
                  reinterpret_cast<uint64_t>(a.rcount) == f.rcount && reinterpret_cast<uint64_t>(a.rbias) == f.bias &&
                  a.rnorm_w == 1u && a.rscale == 2.5f && a.rrows == 512u,
              "ffn_pre + fused router: RouterArgs' fields at their kernarg offsets");
    }
    vl::FfnPreIn bad = f;
    bad.groups_used = 3;
    check(!vl::pack_ffn_pre(bad, &k, &why), "fused router: a different group geometry is refused");
    bad = f; bad.rrows = 256;
    check(!vl::pack_ffn_pre(bad, &k, &why), "fused router: a router of other than 512 rows is refused");
    bad = f; bad.rcount = 0;
    check(!vl::pack_ffn_pre(bad, &k, &why), "fused router: no arrival counter is refused");
    bad = f; bad.sigmoid = false;
    check(!vl::pack_ffn_pre(bad, &k, &why), "fused router: softmax gating is refused");
    bad = f; bad.wt_bytes = 16;
    check(!vl::pack_ffn_pre(bad, &k, &why), "fused router: a narrow wt is refused");
}

// ---------------------------------------------------------------- VJ_LING_FUSE_FFN_PRE_GU (rewrite, dataflow, packer)
// The routed gate / up launch folded into the FFN pre launch behind the fused router: one launch less per K-quant MoE
// block, the moved ops unchanged (io, roles, SiluClampPost), and no value the fused launch writes shares bytes with
// another value of the launch. Bit parity of the kernel is the CPU-emulator test of the work package.
void test_fuse_ffn_pre_gu() {
    namespace vl = vegajet::vmling;
    namespace vf = vegajet::vmflow;
    const bp::Description d = tiny_ling();
    const auto iq = vegajet::quant::NativeFormat::VJ_IQ_PACKED;
    const auto rewrite = [&](vp::TokenPlan p, const char* lever, bool router, std::vector<std::string>* log) {
        std::string why;
        if (lever) setenv("VJ_LING_FUSE_FFN_PRE_GU", lever, 1);
        check(vl::ling_straight_rewrite(&p, true, true, &why, log, router), "pre+gu rewrite: " + why);
        unsetenv("VJ_LING_FUSE_FFN_PRE_GU");
        return p;
    };
    const auto same_plan = [](const vp::TokenPlan& a, const vp::TokenPlan& b) {
        bool same = a.launches.size() == b.launches.size();
        for (size_t i = 0; same && i < a.launches.size(); ++i)
            same = a.launches[i].kernel == b.launches[i].kernel && a.launches[i].ops == b.launches[i].ops &&
                   a.launches[i].io == b.launches[i].io && a.launches[i].flags == b.launches[i].flags;
        return same;
    };
    for (uint32_t tp : {1u, 3u}) {
        const std::string T = " (tp " + std::to_string(tp) + ")";
        const vp::TokenPlan base = vp::build_token_plan(d, iq, tp);
        std::vector<std::string> log;
        const vp::TokenPlan off = rewrite(base, nullptr, true, nullptr), on = rewrite(base, "1", true, &log);
        check(same_plan(off, rewrite(base, "0", true, nullptr)), "pre+gu: any value but 1 is off" + T);
        check(same_plan(rewrite(base, nullptr, false, nullptr), rewrite(base, "1", false, nullptr)),
              "pre+gu: ignored without the fused router" + T);
        setenv("VEGAJET_DENSE_W4", "1", 1);
        const vp::TokenPlan off_w4 = rewrite(base, nullptr, true, nullptr);
        const vp::TokenPlan on_w4 = rewrite(base, "1", true, nullptr);
        unsetenv("VEGAJET_DENSE_W4");
        check(same_plan(on, on_w4), "pre+gu: dense W4 fuses the same launches as Q8" + T);
        check(on_w4.launches.size() + 5 == off_w4.launches.size(),
              "pre+gu: one launch less per MoE block under dense W4" + T);
        check(on.launches.size() + 5 == off.launches.size(), "pre+gu: one launch less per MoE block" + T);
        size_t fused = 0, clamped = 0;
        for (size_t i = 0, j = 0; i < on.launches.size(); ++i, ++j) {
            const vp::Launch& l = on.launches[i];
            const vp::Launch& o = off.launches[j];
            if (l.ops.size() == o.ops.size()) {
                check(l.kernel == o.kernel && l.ops == o.ops && l.io == o.io, "pre+gu: launch untouched" + T);
                continue;
            }
            ++fused;
            const vp::Launch& g = off.launches[++j];  // the launch that moved
            const size_t n = o.ops.size();
            check(l.kernel == vp::Kernel::LingFfnPre && g.kernel == vp::Kernel::LingKq && l.ops.size() == n + 5 &&
                      l.ops[n] == vm::GridBarrier && l.ops[n + 1] == vm::GemvIqPacked && l.ops[n + 2] == vm::GemvIqPacked &&
                      l.ops[n + 3] == vm::GridBarrier && l.ops[n + 4] == vm::ActMulQ8,
                  "pre+gu: [pre | router | gate, up | act]" + T);
            if (l.ops.size() != n + 5) continue;
            check(l.io[n + 1] == "eg<fn,fs,ids" && l.io[n + 2] == "eu<fn,fs,ids" && l.io[n + 4] == "eq,es<eg,eu" &&
                      l.roles[n + 1] == "ffn_gate_exps.weight" && l.roles[n + 2] == "ffn_up_exps.weight",
                  "pre+gu: io and roles move along: " + l.io[n + 1] + " " + l.io[n + 4] + T);
            const uint32_t want = g.flags.empty() ? 0u : g.flags.back();
            check(l.flags.size() == l.ops.size() && l.flags[n + 4] == want, "pre+gu: the routed clamp flag survives" + T);
            clamped += (l.flags[n + 4] & vm::SiluClampPost) != 0;
            for (const auto op : l.ops) check(op == vm::GridBarrier || vp::kernel_runs(l.kernel, op), "pre+gu: op table" + T);
            check(vp::flag_implemented(l.kernel, vm::SiluClampPost), "pre+gu: flag table" + T);
        }
        check(fused == 5 && clamped == 2, "pre+gu: five fused blocks, two with a routed clamp" + T);
        bool named = false;
        for (const auto& m : log) named = named || m.find("5 with the routed gate / up") != std::string::npos;
        check(named, "pre+gu: the rewrite log counts the fused launches" + T);

        auto flow = vf::analyze(on, on.host_writes);
        check(flow.ok() && flow.unannotated.empty(), "pre+gu: dataflow" + T + (flow.ok() ? "" : ": " + flow.errors[0]));
        // the engine's rule (VmEngine::create step 2): what a standalone launch reads lives to its last phase
        std::vector<uint32_t> last(on.launches.size(), 0u);
        for (const auto& o : flow.ops) last[o.launch] = std::max(last[o.launch], o.phase);
        for (const auto& o : flow.ops)
            if (vp::is_standalone(on.launches[o.launch].kernel))
                for (const auto& r : o.reads)
                    if (const auto it = flow.values.find(r); it != flow.values.end())
                        it->second.last = std::max(it->second.last, last[o.launch]);
        std::string why;
        check(vf::allocate(flow, [](const std::string&, int32_t) { return uint64_t(1024); }, 256, &why) &&
                  vf::check_layout(flow, &why), "pre+gu: layout" + T + ": " + why);
        size_t overlaps = 0;
        for (const auto& w : flow.ops)
            for (const auto& o : flow.ops) {
                if (w.launch != o.launch || on.launches[w.launch].kernel != vp::Kernel::LingFfnPre) continue;
                for (const auto& x : w.writes)
                    for (const auto* names : {&o.reads, &o.writes})
                        for (const auto& y : *names) {
                            const auto& a = flow.values.at(x);
                            const auto& b = flow.values.at(y);
                            overlaps += x != y && a.offset < b.offset + b.bytes && b.offset < a.offset + a.bytes;
                        }
            }
        check(overlaps == 0, "pre+gu: nothing the launch writes overlaps another of its values" + T);
    }

    // ---- the packer
    vl::FfnPreGuIn in;
    auto& p = in.pre;
    p.hidden = 1 << 20; p.delta = 2 << 20; p.hout = 3 << 20; p.gate = 4 << 20;
    p.rw = 5 << 20; p.logits = 6 << 20; p.logits_bytes = 2048;
    p.gw = 7 << 20; p.gs = 8 << 20; p.gy = 9 << 20; p.uw = 10 << 20; p.us = 11 << 20; p.uy = 12 << 20;
    p.gy_bytes = p.uy_bytes = 768 * 4;
    p.d = 2560; p.rrows = 512; p.grows = 768; p.urows = 768; p.rbf16 = 1; p.eps = 1e-6f;
    p.ids = 13 << 20; p.wt = 14 << 20; p.rcount = 15 << 20; p.bias = 16 << 20; p.ids_bytes = p.wt_bytes = 32;
    p.n_experts = 512; p.groups = 8; p.groups_used = 4; p.top_k = 8; p.scale = 2.5f;
    p.fn_q = 17 << 20; p.fn_q_bytes = 2560; p.fn_sc = 18 << 20; p.fn_sc_bytes = 320;
    auto& g = in.gu;
    g.gate = 1ull << 32; g.up = 2ull << 32; g.ids = p.ids; g.xq = p.fn_q; g.xd = p.fn_sc; g.q8 = 19 << 20; g.d = 20 << 20;
    g.gate_type = 12; g.up_type = 14; g.experts = 512; g.rows = 256; g.k = 2560; g.top_k = 8;
    g.gate_image = 512ull * 256 * 1440; g.up_image = 512ull * 256 * 2100;
    g.q8_bytes = 2048; g.d_bytes = 256; g.xq_bytes = 2560; g.xd_bytes = 320; g.ids_bytes = 32; g.clamp = 4.0f;
    in.sync = 21 << 20; in.status = 22 << 20;
    vl::Dispatch k, kp, kg;
    std::string why;
    check(vl::pack_ffn_pre_gu(in, &k, &why) && k.kernarg_bytes == 312 && k.args.size() == 312 && k.wg_x == 256 &&
              k.grid_x == (128 + 64 + 48) * 256 && k.grid_y == 1 && k.symbol == "vj_ling_ffn_pre_gu_1214" &&
              k.object == "vj_ling_ffn_pre_gu.hsaco", "pre+gu packer: 312 B, 128 router + 64 routed + 48 shared: " + why);
    check(vl::pack_ffn_pre(p, &kp, &why) && vl::pack_kq_gu_q8(g, &kg, &why) && k.args.size() == 312 &&
              !std::memcmp(k.args.data(), kp.args.data(), 176) && !std::memcmp(k.args.data() + 176, kg.args.data(), 112),
          "pre+gu packer: both structs embedded byte for byte");
    {
        vjling::straight::FfnPreGuArgs a{};
        std::memcpy(&a, k.args.data(), std::min(sizeof a, k.args.size()));
        check(a.n_gu == 64 && a.epoch == 0 && reinterpret_cast<uint64_t>(a.sync) == in.sync &&
                  reinterpret_cast<uint64_t>(a.status) == in.status && vl::ffn_pre_gu_epoch_offset() == 304,
              "pre+gu packer: flag, status, epoch word");
    }
    const auto refused = [&](const vl::FfnPreGuIn& x, const char* what) {
        check(!vl::pack_ffn_pre_gu(x, &k, &why), std::string("pre+gu packer refuses ") + what);
    };
    vl::FfnPreGuIn b = in; b.gu.q8 = p.fn_q + 2560 - 4; refused(b, "eq over fn");
    b = in; b.gu.d = p.hidden + 10240 - 4; refused(b, "es over the residual");
    b = in; b.gu.q8 = p.delta; refused(b, "eq over the residual delta");
    b = in; b.gu.d = b.gu.q8 + 1024; refused(b, "es inside eq");
    b = in; b.pre.gy = b.gu.q8; refused(b, "the shared gate over eq");
    b = in; b.sync = p.rcount; refused(b, "the flag on the arrival counter");
    b = in; b.gu.ids = p.ids + 4; refused(b, "foreign ids");
    b = in; b.sync = 0; refused(b, "no flag");
    b = in; b.pre.ids = 0; refused(b, "no fused router");
    b = in; b.gu.up_type = 13; refused(b, "a type pair without an entry point");
    setenv("VEGAJET_DENSE_W4", "1", 1);
    vl::Dispatch kw4, kpw4;
    check(vl::pack_ffn_pre_gu(in, &kw4, &why) && kw4.kernarg_bytes == 312 && kw4.args.size() == 312 &&
              kw4.wg_x == 256 && kw4.grid_x == (128 + 64 + 48) * 256 && kw4.grid_y == 1 &&
              kw4.symbol == "vj_ling_ffn_pre_gu_w4_1214" && kw4.object == "vj_ling_ffn_pre_gu.hsaco",
          "pre+gu packer: dense W4 twin symbol in the same object: " + why);
    check(vl::pack_ffn_pre(p, &kpw4, &why) && kpw4.symbol == "vj_ling_ffn_pre_w4" &&
              kpw4.object == "vj_ling_dense_w4.hsaco" && kw4.args.size() == 312 &&
              !std::memcmp(kw4.args.data(), kpw4.args.data(), 176) && !std::memcmp(kw4.args.data() + 176, kg.args.data(), 112),
          "pre+gu packer: dense W4 embeds the W4 pre and Q8-activation routed structs byte for byte");
    {
        // VEGAJET_LING_VERIFY=2..6 splits the W4 launch into vj_ling_ffn_pre_w4 + vj_ling_kq_gu_q8_*
        const auto& names = vl::verify_kernel_names();
        check(std::find(names.begin(), names.end(), "vj_ling_ffn_pre_w4") != names.end(),
              "pre+gu verify: vj_ling_ffn_pre_w4 is loaded for the M-token split");
        vl::VerifyEnv env;
        env.values = 1ull << 20;
        env.values_bytes = (24ull << 20) - env.values;
        env.batch_values = 1ull << 40;
        env.batch_M = 2;
        env.scratch = 1ull << 50;
        env.fused = [](const std::string&) { return uint64_t(64); };
        std::vector<vl::VerifyStep> s1, s2;
        std::string vw;
        vl::Dispatch dpre, dgu;
        const bool ok1 = vl::pack_ffn_pre(p, &dpre, &vw) && vl::pack_kq_gu_q8(g, &dgu, &vw) &&
                         vl::expand_verify(kw4, 64, env, 2, &s1, &vw);
        check(ok1 && !s1.empty(), "pre+gu verify: W4 launch expands for M = 2: " + vw);
        const bool ok2 = vl::expand_verify(dpre, 64, env, 2, &s2, &vw) &&
                         vl::expand_verify(dgu, 64, env, 2, &s2, &vw);
        check(ok2, "pre+gu verify: the W4 halves expand: " + vw);
        bool same = ok1 && ok2 && s1.size() == s2.size();
        for (size_t i = 0; same && i < s1.size(); ++i)
            same = s1[i].kind == s2[i].kind && s1[i].kernel_object == s2[i].kernel_object &&
                   s1[i].args == s2[i].args && s1[i].grid_x == s2[i].grid_x && s1[i].grid_y == s2[i].grid_y &&
                   s1[i].barrier == s2[i].barrier;
        check(same, "pre+gu verify: W4 steps identical to vj_ling_ffn_pre_w4 + vj_ling_kq_gu_q8_*");
    }
    unsetenv("VEGAJET_DENSE_W4");
}

// ---------------------------------------------------------------- VJ_LING_FUSE_KDA_FULL (straight-line rewrite + packer)
// The whole KDA block as one vj_ling_kda_full_q8 launch: one launch less per KDA layer than the recurrence + post fusion,
// the attn_output partial off `$x` (the block input of the same dispatch), everything else unchanged. Bit parity of the
// kernel is the CPU-emulator test of the work package.
void test_fuse_kda_full() {
    namespace vl = vegajet::vmling;
    namespace st = vjling::straight;
    const bp::Description d = tiny_ling();
    const auto count_k = [](const vp::TokenPlan& p, vp::Kernel k) {
        return std::count_if(p.launches.begin(), p.launches.end(), [&](const vp::Launch& l) { return l.kernel == k; });
    };
    for (uint32_t tp : {1u, 3u}) {
        const std::string T = " (tp " + std::to_string(tp) + ")";
        const vp::TokenPlan base = vp::build_token_plan(d, vegajet::quant::NativeFormat::VJ_IQ_PACKED, tp);
        vp::TokenPlan two = base, one = base;
        std::string why;
        std::vector<std::string> log;
        check(vl::ling_straight_rewrite(&two, true, true, &why, nullptr, true, true), "rewrite, recurrence + post" + T + ": " + why);
        check(vl::ling_straight_rewrite(&one, true, true, &why, &log, true, false, true), "rewrite, full KDA" + T + ": " + why);
        const auto kda = tp > 1 ? count_k(base, vp::Kernel::Kda) : 0;  // a replicated mixer has no ArTile: never fused
        check(count_k(one, vp::Kernel::LingKdaFull) == kda && (tp == 1 || kda == 4), "one full launch per sharded KDA layer" + T);
        check(one.launches.size() + size_t(kda) == two.launches.size(), "one launch less per KDA layer" + T);
        check(tp == 1 || (!count_k(one, vp::Kernel::LingKdaPre) && !count_k(one, vp::Kernel::LingKdaRecurPost) &&
                          !count_k(one, vp::Kernel::Kda)), "no KDA half left" + T);
        for (const auto& l : one.launches) {
            if (l.kernel != vp::Kernel::LingKdaFull) continue;
            bool ok = l.roles.size() == l.ops.size() && l.io.size() == l.ops.size() &&
                      (l.flags.empty() || l.flags.size() == l.ops.size()) && !vp::activation_layout_malformed(l);
            for (auto op : l.ops) ok = ok && vp::kernel_runs(l.kernel, op);
            size_t reads_x = 0;
            for (const auto& io : l.io) {
                const size_t lt = io.find('<');
                ok = ok && (lt == std::string::npos || io.substr(0, lt).find("$x") == std::string::npos);
                reads_x += lt != std::string::npos && io.find("$x", lt) != std::string::npos;
            }
            check(ok && reads_x == 1, "full KDA launch: well-formed, reads $x once (the fold) and never writes it" + T);
        }
        const auto flow = vegajet::vmflow::analyze(one, one.host_writes);
        check(flow.ok() && flow.unannotated.empty(), "dataflow invariants" + T + (flow.ok() ? "" : ": " + flow.errors[0]));
    }

    // ---- packer: Ling-3.2-Air rank 0 at TP=3 (11 heads, d 2560) -----------------------------------------------------
    vl::KdaFullIn in;
    auto& r = in.rp.r;
    auto& p = in.rp.p;
    uint64_t va = 1 << 20;
    const auto take = [&](uint64_t bytes) { const uint64_t at = va; va += (bytes + 255u) & ~255ull; return at; };
    for (uint64_t* q : {&r.q, &r.k, &r.v, &r.f, &r.g}) *q = take(5632);
    r.beta = take(44);
    r.q_bytes = r.k_bytes = r.v_bytes = r.f_bytes = r.g_bytes = r.out_bytes = 5632;
    r.beta_bytes = 44;
    r.heads = 11;
    r.conv_bytes = 11 * 128 * 36;
    r.state_bytes = 11 * 65536;
    r.conv = take(r.conv_bytes); r.state = take(r.state_bytes);
    r.conv_wq = r.conv_wk = r.conv_wv = take(1408 * 16);
    r.dt_bias = r.ssm_a = r.norm_w = take(5632);
    r.out = p.y = take(5632);
    r.gate_lower_bound = -5.0f;
    vegajet::vmar::ArTileDesc ar{};
    ar.n = 3; ar.epoch = 7;
    p.ar = &ar; p.y_bytes = 5632; p.k = 1408; p.rows = 2560; p.partial_bytes = p.hidden_bytes = 10240;
    p.partial = take(10240); p.hidden = take(10240);
    p.w = take(2560ull * 1408); p.ws = take(2560ull * 88);
    in.rp.sync_bytes = 256; in.rp.sync = take(256);
    in.pre_sync_bytes = 768; in.pre_sync = take(768);
    in.pre.hidden = take(10240); in.pre.delta = take(10240); in.pre.hout = p.hidden;
    in.pre.d = 2560; in.pre.eps = 1e-6f;
    const uint64_t ys[6] = {r.q, r.k, r.v, r.f, r.g, r.beta};
    for (int m = 0; m < 6; ++m) {
        in.pre.w[m] = take(1408ull * 2560); in.pre.ws[m] = take(1408ull * 160);
        in.pre.y[m] = ys[m]; in.pre.y_bytes[m] = m < 5 ? 5632 : 44; in.pre.rows[m] = m < 5 ? 1408 : 11;
    }
    vl::Dispatch k;
    std::string why;
    const bool packed = vl::pack_kda_full(in, &k, &why);
    check(packed && k.kernarg_bytes == 592 && k.wg_x == 256 && k.grid_x == (176 + 71) * 256, "full KDA: 592 B, 176 + 71 work-groups: " + why);
    if (!packed) return;
    st::KdaFullArgs a{};
    std::memcpy(&a, k.args.data(), sizeof a);
    uint32_t epoch = 0;
    std::memcpy(&epoch, k.args.data() + vl::kda_full_epoch_offset(), 4);
    check(a.n_pre == 176 && a.rp.n_prod == 44 && a.rp.shift_wg0 == 54 && epoch == 7, "full KDA: roles and the epoch word");
    const auto refuse = [&](const char* what, const std::function<void(vl::KdaFullIn&)>& f) {
        vl::KdaFullIn x = in;
        f(x);
        vl::Dispatch q;
        std::string w;
        check(!vl::pack_kda_full(x, &q, &w) && !w.empty(), std::string("full KDA refuses ") + what);
    };
    refuse("the partial on the block input", [](auto& x) { x.rp.p.partial = x.pre.delta; });
    refuse("the recurrence output on the residual input", [](auto& x) { x.rp.r.out = x.rp.p.y = x.pre.hidden; });
    refuse("flags on a projection", [](auto& x) { x.pre_sync = x.rp.r.g; });
    refuse("one array for both flag sets", [](auto& x) { x.pre_sync = x.rp.sync; });
    refuse("a short flag array", [](auto& x) { x.pre_sync_bytes = 175 * 4; });
    refuse("a fold the residual add does not update", [](auto& x) { x.pre.hout = x.rp.p.hidden + (1ull << 40); });
    refuse("projections the recurrence does not read", [](auto& x) { std::swap(x.pre.y[0], x.pre.y[1]); });
    refuse("a projection of another width", [](auto& x) { x.pre.rows[5] = 12; x.pre.y_bytes[5] = 48; });

    // ---- M-token verify: the same steps as the two launches it replaces ----------------------------------------------
    vl::Dispatch d_pre, d_rp;
    check(vl::pack_kda_pre(in.pre, &d_pre, &why) && vl::pack_kda_recur_post(in.rp, &d_rp, &why), "the two halves pack: " + why);
    vl::VerifyEnv env;
    env.values = 1 << 20; env.values_bytes = va - env.values;
    env.batch_values = (va + 4095u) & ~4095ull; env.batch_M = 2; env.scratch = env.batch_values + 2u * ((env.values_bytes + 4095u) & ~4095ull);
    env.fused = [](const std::string&) { return uint64_t(64); };
    env.snapshot = [](uint64_t live) { return live + (1ull << 42); };
    std::vector<vl::VerifyStep> s1, s2;
    // the recurrent state is outside the value arena in the engine; the snapshot map is all the expansion asks of it
    const bool e1 = vl::expand_verify(k, 64, env, 2, &s1, &why);
    check(e1, "full KDA expands for M = 2: " + why);
    check(vl::expand_verify(d_pre, 64, env, 2, &s2, &why) && vl::expand_verify(d_rp, 64, env, 2, &s2, &why), "the halves expand: " + why);
    bool same = e1 && !s1.empty() && s1.size() == s2.size();
    for (size_t i = 0; same && i < s1.size(); ++i)
        same = s1[i].kind == s2[i].kind && s1[i].args == s2[i].args && s1[i].grid_x == s2[i].grid_x &&
               s1[i].barrier == s2[i].barrier && s1[i].ar_at == s2[i].ar_at;
    check(same, "full KDA: verify steps identical to the two launches'");
}

// ---------------------------------------------------------------- W4 straight-line MLA (VJ_LING_W4_MLA_STRAIGHT)
// Under VEGAJET_DENSE_W4=1 the seven MLA blocks stop running vj_vm_mla_block: every bytecode MLA launch splits into
// the four barrier-free straight-line phases (proj / post / latent / out), and the gate fails closed when the W4
// MLA kernels or the supported q_lora=0 geometry are unavailable.
void test_mla_w4_straight() {
    namespace vl = vegajet::vmling;
    namespace vf = vegajet::vmflow;
    const bp::Description d = tiny_ling();
    const auto iq = vegajet::quant::NativeFormat::VJ_IQ_PACKED;
    // disabled: the lowering reports the missing capability (never silently keeps the bytecode MLA plan)
    setenv("VEGAJET_DENSE_W4", "1", 1);
    setenv("VJ_LING_W4_MLA_STRAIGHT", "0", 1);
    const vp::TokenPlan refused = vp::build_token_plan(d, iq, 3);
    unsetenv("VJ_LING_W4_MLA_STRAIGHT");
    check(!refused.complete(), "W4 MLA: VJ_LING_W4_MLA_STRAIGHT=0 fails closed under VEGAJET_DENSE_W4=1");
    // q_lora shapes are not covered by the W4 MLA kernels
    bp::Description ql = d;
    ql.dims.q_lora = 32;
    const vp::TokenPlan qlplan = vp::build_token_plan(ql, iq, 3);
    check(!qlplan.complete(), "W4 MLA: q_lora_rank != 0 fails closed under VEGAJET_DENSE_W4=1");

    for (uint32_t tp : {1u, 3u}) {
        const vp::TokenPlan base = vp::build_token_plan(d, iq, tp);
        vp::TokenPlan p = base;
        std::string why;
        std::vector<std::string> log;
        check(vl::ling_straight_rewrite(&p, true, true, &why, &log, true, false, false),
              "W4 MLA rewrite (tp " + std::to_string(tp) + "): " + why);
        size_t n_mla = 0, n_proj = 0, n_post = 0, n_lat = 0, n_out = 0;
        for (const auto& l : p.launches) {
            if (l.kernel == vp::Kernel::Mla) ++n_mla;
            if (l.kernel == vp::Kernel::LingMlaProj) ++n_proj;
            if (l.kernel == vp::Kernel::LingMlaPost) ++n_post;
            if (l.kernel == vp::Kernel::LingMlaLatent) ++n_lat;
            if (l.kernel == vp::Kernel::LingMlaOut) ++n_out;
            if (!vp::is_standalone(l.kernel)) continue;
            if (l.kernel != vp::Kernel::LingMlaProj && l.kernel != vp::Kernel::LingMlaPost &&
                l.kernel != vp::Kernel::LingMlaLatent && l.kernel != vp::Kernel::LingMlaOut)
                continue;
            bool ok = l.roles.size() == l.ops.size() && l.io.size() == l.ops.size() &&
                      (l.flags.empty() || l.flags.size() == l.ops.size()) &&
                      (l.activation_layout.empty() || l.activation_layout.size() == l.ops.size());
            // Standalone launches never execute their declared GridBarrier ops (the kernel is one dispatch); the
            // metadata barrier only separates producer / consumer phases for the dataflow checker.
            for (auto op : l.ops) ok = ok && (op == vm::GridBarrier || vp::kernel_runs(l.kernel, op));
            check(ok, "W4 MLA: " + std::string(vp::kernel_name(l.kernel)) + " launch is well-formed (one dispatch)");
        }
        // tiny_ling has two MLA layers (2, 5); each becomes 4 straight phases
        check(n_mla == 0 && n_proj == 2 && n_post == 2 && n_lat == 2 && n_out == 2,
              "W4 MLA: 2 layers -> 4 straight phases each (tp " + std::to_string(tp) + ")");
        auto flow = vf::analyze(p, p.host_writes);
        check(flow.ok() && flow.unannotated.empty(),
              "W4 MLA: dataflow invariants (tp " + std::to_string(tp) + ")" + (flow.ok() ? "" : ": " + flow.errors[0]));
        std::string lwhy;
        check(vf::allocate(flow, [](const std::string&, int32_t) { return uint64_t(1024); }, 256, &lwhy) &&
                  vf::check_layout(flow, &lwhy),
              "W4 MLA: value layout (tp " + std::to_string(tp) + "): " + lwhy);
        bool logged = false;
        for (const auto& m : log) logged = logged || m.find("mla blocks") != std::string::npos;
        check(logged, "W4 MLA: the rewrite log counts the MLA blocks");
        for (const auto& l : p.launches)
            if (l.kernel == vp::Kernel::LingMlaOut) {
                bool gn = false;
                for (size_t i = 0; i < l.ops.size(); ++i)
                    gn = gn || (l.ops[i] == vm::GatedNorm && i < l.flags.size() && (l.flags[i] & vl::kEpilogueMlaGateFlag));
                check(gn, "W4 MLA: the GatedNorm keeps its epilogue ownership flag");
            }
    }
    unsetenv("VEGAJET_DENSE_W4");

    // ---- packers --------------------------------------------------------------------------------------------------
    using Args = vjling::straight::MlaW4Args;
    vl::Dispatch dsp;
    std::string why;
    Args a{};
    a.hidden = 1 << 20; a.hout = 2 << 20; a.delta = 3 << 20; a.gate = 4 << 20; a.d = 2560;
    for (int m = 0; m < 5; ++m) {
        a.proj[m].w = (16 + m) << 20; a.proj[m].ws = (32 + m) << 20; a.proj[m].y = (48 + m) << 20;
        a.proj[m].rows = m < 2 ? 4096 : (m < 4 ? 576 : 32); a.proj[m].cols = 2560;
    }
    check(vl::pack_mla_proj_w4(a, &dsp, &why) && dsp.symbol == "vj_ling_mla_proj_w4" &&
              dsp.object == "vj_ling_mla_w4.hsaco" && dsp.grid_x == 240 * 256 && dsp.grid_y == 1 &&
              dsp.wg_x == 256 && dsp.kernarg_bytes == sizeof(Args) && dsp.args.size() == sizeof(Args),
          "mla_proj_w4 packer: 240 WGs x 256, kernarg == MlaW4Args: " + why);
    Args bad = a; bad.d = 2560 + 1;
    check(!vl::pack_mla_proj_w4(bad, &dsp, &why), "mla_proj_w4 refuses d % 32 != 0");
    bad = a; bad.hout = bad.hidden;
    check(!vl::pack_mla_proj_w4(bad, &dsp, &why), "mla_proj_w4 refuses hout == hidden");

    Args b{};
    b.kv_norm_gamma = 1 << 20; b.kvl = 2 << 20; b.kvn = 3 << 20; b.qn = 4 << 20; b.qp = 5 << 20;
    b.kpe = 6 << 20; b.qa = 7 << 20; b.kb = 8 << 20; b.rope_invf = 9 << 20;
    b.cache_k = 10 << 20; b.cache_v = 11 << 20; b.page_table = 12 << 20;
    b.kv_lora = 512; b.rope = 64; b.nope = 128; b.heads = 32; b.page_tokens = 4096;
    check(vl::pack_mla_post_w4(b, &dsp, &why) && dsp.symbol == "vj_ling_mla_post_w4" &&
              dsp.grid_x == 240 * 256 && dsp.kernarg_bytes == sizeof(Args),
          "mla_post_w4 packer: 240 WGs, kernarg == MlaW4Args: " + why);
    bad = b; bad.rope = 65;
    check(!vl::pack_mla_post_w4(bad, &dsp, &why), "mla_post_w4 refuses an over-wide rope");

    Args c{};
    c.lat_query = 1 << 20; c.lat_rot_query = 2 << 20; c.lat_latent = 3 << 20; c.lat_rot_key = 4 << 20;
    c.lat_vb = 5 << 20; c.lat_out = 6 << 20; c.lat_ws = 7 << 20;
    c.lat_heads = 32; c.lat_rank = 512; c.lat_rot_dim = 64; c.lat_out_dim = 128;
    c.lat_scale = 0.0625f;
    check(vl::pack_mla_latent_w4(c, &dsp, &why) && dsp.symbol == "vj_ling_mla_latent_w4" &&
              dsp.grid_x == 240 * 256 && dsp.kernarg_bytes == sizeof(Args),
          "mla_latent_w4 packer: 240 WGs, kernarg == MlaW4Args: " + why);
    bad = c; bad.lat_rank = 480;
    check(!vl::pack_mla_latent_w4(bad, &dsp, &why), "mla_latent_w4 refuses a non-64-multiple rank");

    Args o{};
    o.o_va = 1 << 20; o.gt_va = 2 << 20; o.attn_out_w = 3 << 20; o.attn_out_ws = 4 << 20;
    o.attn_out_y = 5 << 20; o.attn_out_rows = 2560; o.attn_out_cols = 4096; o.v_head_dim = 128;
    check(vl::pack_mla_out_w4(o, &dsp, &why) && dsp.symbol == "vj_ling_mla_out_w4" &&
              dsp.grid_x == 240 * 256 && dsp.kernarg_bytes == sizeof(Args),
          "mla_out_w4 packer: 240 WGs, kernarg == MlaW4Args: " + why);
    bad = o; bad.attn_out_cols = 4112;
    check(!vl::pack_mla_out_w4(bad, &dsp, &why), "mla_out_w4 refuses cols > 4096");

    // M-token verify forms (VEGAJET_LING_VERIFY=2..6): all four phases expand to one vj_ling_verify_m kernel,
    // remap only per-token arena values (weights / caches / workspace stay shared), and keep the base position.
    {
        vl::Dispatch dp, db, dc, dou;
        check(vl::pack_mla_proj_w4(a, &dp, &why) && vl::pack_mla_post_w4(b, &db, &why) &&
                  vl::pack_mla_latent_w4(c, &dc, &why) && vl::pack_mla_out_w4(o, &dou, &why),
              "mla_w4 M-token test: M=1 packers succeed: " + why);
        vl::VerifyEnv env;
        env.values = 1ull << 20;
        env.values_bytes = 100ull << 20;
        env.batch_values = 1ull << 40;
        env.batch_M = 6u;
        env.scratch = 1ull << 50;
        env.fused = [](const std::string& n) -> uint64_t {
            return n.find("_w4_m") != std::string::npos ? 64ull : 0ull;
        };
        const auto remap = [&](uint64_t va) { return env.batch_values + (va - env.values) * env.batch_M; };
        const char* syms[4] = {"vj_ling_mla_proj_w4_m", "vj_ling_mla_post_w4_m", "vj_ling_mla_latent_w4_m",
                               "vj_ling_mla_out_w4_m"};
        for (const char* n : syms) {
            const auto& names = vl::verify_kernel_names();
            check(std::find(names.begin(), names.end(), n) != names.end(), std::string("mla_w4 M-token: loaded ") + n);
        }
        for (const vl::Dispatch* d : {&dp, &db, &dc, &dou})
            for (uint32_t M : {2u, 3u, 4u, 5u, 6u}) {
                std::vector<vl::VerifyStep> st;
                const bool ok = vl::expand_verify(*d, 64, env, M, &st, &why);
                check(ok && st.size() == 1 && st[0].kind == vl::VerifyStep::Kind::Kernel && st[0].kernel_object == 64 &&
                          st[0].args.size() == sizeof(vjling::straight::MlaW4MArgs),
                      std::string("mla_w4 M-token: ") + d->symbol + " expands for M=" + std::to_string(M) + ": " + why);
                if (!ok || st.size() != 1) continue;
                vjling::straight::MlaW4MArgs am{};
                std::memcpy(&am, st[0].args.data(), sizeof am);
                check(am.M == M, std::string("mla_w4 M-token: ") + d->symbol + " carries M");
                if (d == &dp) {
                    check(am.p.hidden == remap(a.hidden) && am.p.proj[0].y == remap(a.proj[0].y) &&
                              am.p.gate == a.gate && am.p.proj[0].w == a.proj[0].w,
                          "mla_proj_w4_m remaps the activations and keeps the weights shared");
                } else if (d == &db) {
                    check(am.p.kvl == remap(b.kvl) && am.p.qn == remap(b.qn) && am.p.qa == remap(b.qa) &&
                              am.p.kb == b.kb && am.p.cache_k == b.cache_k && am.p.rope_invf == b.rope_invf,
                          "mla_post_w4_m remaps activations; attn_k_b, KV caches and the RoPE table stay shared");
                } else if (d == &dc) {
                    check(am.p.lat_query == remap(c.lat_query) && am.p.lat_rot_query == remap(c.lat_rot_query) &&
                              am.p.lat_out == remap(c.lat_out) && am.p.lat_latent == c.lat_latent &&
                              am.p.lat_vb == c.lat_vb && am.p.lat_ws == c.lat_ws && st[0].grid_x == 240u * 256u &&
                              st[0].wg_x == 256u,
                          "mla_latent_w4_m remaps queries/output; cache, attn_v_b and Split-KV workspace stay shared");
                } else {
                    check(am.p.o_va == remap(o.o_va) && am.p.gt_va == remap(o.gt_va) &&
                              am.p.attn_out_y == remap(o.attn_out_y) && am.p.attn_out_w == o.attn_out_w,
                          "mla_out_w4_m remaps GatedNorm operands and keeps attn_output shared");
                }
            }
        vl::Dispatch dpos = db;
        uint32_t pos = 37u;
        std::memcpy(dpos.args.data() + offsetof(vjling::straight::MlaW4Args, pos), &pos, 4);
        std::vector<vl::VerifyStep> st;
        vjling::straight::MlaW4MArgs am{};
        const bool pok = vl::expand_verify(dpos, 64, env, 6, &st, &why) && st.size() == 1;
        if (pok) std::memcpy(&am, st[0].args.data(), sizeof am);
        check(pok && am.p.pos == 37u, "mla_post_w4_m preserves the base token position from the M=1 struct");
    }
}

// ---------------------------------------------------------------- the real header (opt-in)
void test_real_header() {
    const char* path = std::getenv("VJ_REAL_GGUF_LING");
    if (!path || !*path) {
        std::printf("real header: SKIP (set VJ_REAL_GGUF_LING to the first shard)\n");
        return;
    }
    vegajet::GgufFile f;
    std::string err;
    check(vegajet::open_split_set(path, f, &err), "open split set: " + err);
    bp::Description d;
    check(bp::describe(f, d, &err), "describe: " + err);
    const auto tc = bp::check_tensors(f, d);
    check(tc.ok() && tc.unexpected == 0, "tensor map: " + std::to_string(tc.present) + " present, " +
                                             std::to_string(tc.unexpected) + " unexpected, " +
                                             std::to_string(tc.bad_shape) + " misshapen");
    uint64_t blocks = 0;
    check(d.blueprint == "ling3" && f.get_arch_u64("block_count", blocks) && d.dims.n_layers + d.dims.nextn_layers == blocks,
          "block_count = main stack + nextn");
    check(d.count(bp::Mixer::Kda) + d.count(bp::Mixer::Mla) == d.dims.n_layers, "every layer KDA or MLA");
    // llama.cpp: LLAMA_ROPE_TYPE_MROPE when sections[0] > 0 && sections[1] > 0 (NEOX pairs for text), else NORM
    std::vector<int64_t> sec;
    const bool mrope = f.read_int_array(d.arch + ".rope.dimension_sections", sec) && sec.size() >= 2 && sec[0] > 0 &&
                       sec[1] > 0;
    check(d.dims.rope_interleaved == !mrope, std::string("rope layout follows llama.cpp's rope type (") +
                                                 (mrope ? "MROPE -> split-half" : "NORM -> interleaved") + ")");
    std::printf("real header: %s, %u layers (%u KDA, %u MLA) + %u nextn, %u tensors checked, %u present\n",
                d.blueprint.c_str(), d.dims.n_layers, d.count(bp::Mixer::Kda), d.count(bp::Mixer::Mla),
                d.dims.nextn_layers, tc.checked, tc.present);
}

}  // namespace

int main() {
    test_kda();
    test_router();
    test_clamp();
    test_plan();
    test_dispatch();
    test_fuse_router();
    test_fuse_ffn_pre_gu();
    test_fuse_kda_full();
    test_mla_w4_straight();
    test_real_header();
    std::printf("%s (%d failure%s)\n", failures ? "FAILED" : "OK", failures, failures == 1 ? "" : "s");
    return failures ? 1 : 0;
}

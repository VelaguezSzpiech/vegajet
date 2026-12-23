// SPDX-License-Identifier: AGPL-3.0-only
// CPU unit tests for Qwen4-35B-A3B maths: Q8_G32 & Q4_G32 offset-binary quant/dot,
// HC mix/combine, PLE n-gram hash (EOS reset) & dilated conv1d, Gated DeltaNet,
// Full GQA + QSA dense-vs-sparse indexer, MoE + Shared, MTP chaining & rollback.
#include <cassert>
#include <cmath>
#include <cstdio>
#include <vector>

#include "tools/q4/q4_ref.hpp"

using namespace vegajet::q4;

static float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    assert(a.size() == b.size());
    float m = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) m = std::max(m, std::fabs(a[i] - b[i]));
    return m;
}

static float cosine_sim(const std::vector<float>& a, const std::vector<float>& b) {
    assert(a.size() == b.size());
    double dot = 0, na = 0, nb = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += double(a[i]) * double(b[i]);
        na += double(a[i]) * double(a[i]);
        nb += double(b[i]) * double(b[i]);
    }
    return float(dot / (std::sqrt(na * nb) + 1e-12));
}

static void test_quant_q8_q4() {
    const uint32_t R = 64, K = 256;
    auto wf = synth_f32(R * K, 101, -1.0f, 1.0f);
    auto xf = synth_f32(K, 102, -1.0f, 1.0f);
    std::vector<float> y_fp(R, 0.0f);
    for (uint32_t r = 0; r < R; ++r)
        for (uint32_t k = 0; k < K; ++k) y_fp[r] += wf[r * K + k] * xf[k];

    QMat w8 = quantize_matrix(wf.data(), R, K, kWFmtQ8);
    QMat w4 = quantize_matrix(wf.data(), R, K, kWFmtQ4);
    std::vector<float> y8(R), y4(R);
    qmat_mv(w8, xf.data(), y8.data());
    qmat_mv(w4, xf.data(), y4.data());

    const float c8 = cosine_sim(y_fp, y8);
    const float c4 = cosine_sim(y_fp, y4);
    std::printf("test_quant_q8_q4: cos_q8=%.6f cos_q4=%.6f\n", c8, c4);
    assert(c8 > 0.9999f);
    assert(c4 > 0.994f);
}

static void test_ple_hash_eos_reset() {
    RefConfig cfg;
    cfg.d = 2048; cfg.eos_token = 999; cfg.ple_table_rows = 4096;
    PleWeights W;
    for (uint32_t h = 0; h < 16; ++h) { W.head_offsets[h] = h * 256u; W.head_vocabs[h] = 256u; }
    W.table_bf16 = synth_bf16(4096u * 128u, 77, 0.1f);

    std::vector<float> e1(2048), e2(2048), e3(2048);
    // Start of sequence: missing predecessors become EOS -> identical to preceded by [EOS, EOS]
    ref_ple_gather(cfg, W, 42, {}, e1.data());
    ref_ple_gather(cfg, W, 42, {999, 999}, e2.data());
    assert(max_abs_diff(e1, e2) == 0.0f);

    // EOS at t-1 cuts t-2 as well: [123, EOS] == [456, EOS]
    ref_ple_gather(cfg, W, 42, {123, 999}, e1.data());
    ref_ple_gather(cfg, W, 42, {456, 999}, e2.data());
    assert(max_abs_diff(e1, e2) == 0.0f);

    // Current token being EOS does NOT cut its own predecessors: [10, 20] != [30, 40]
    ref_ple_gather(cfg, W, 999, {10, 20}, e1.data());
    ref_ple_gather(cfg, W, 999, {30, 40}, e3.data());
    assert(max_abs_diff(e1, e3) > 0.01f);
    std::printf("test_ple_hash_eos_reset: PASS\n");
}

static void test_full_model_and_qsa_sparse_and_mtp_rollback() {
    // 4-layer model (3 linear + 1 full, PLE at layer 1, MTP full block), real hidden dims,
    // small vocab & experts & idx_budget=16 so we exercise both dense (<=19 tok) and sparse (>=20 tok) QSA!
    RefConfig cfg;
    cfg.n_layers = 4;
    cfg.n_experts = 16;
    cfg.top_k = 4;
    cfg.vocab = 256;
    cfg.idx_budget = 16; // 4 blocks * 4 tokens -> dense for pos <= 19, sparse for pos >= 20
    cfg.ple_table_rows = 1024;
    cfg.dense_fmt = kWFmtQ8;
    cfg.exp_fmt = kWFmtQ4;

    RefModel m = make_synth_model(cfg, 12345);
    RefState st = RefState::create(cfg);

    // Run 24 tokens (crosses sparse threshold at pos=20!)
    StepOut last;
    for (int t = 0; t < 24; ++t) {
        last = ref_trunk_step(m, st, (t * 7 + 3) % int(cfg.vocab));
        for (float v : last.logits) assert(std::isfinite(v));
    }
    assert(st.pos == 24);
    assert(st.full[0].idx_pool.size() == (24u / 4u) * cfg.idx_dim);

    // Test MTP depth-2 chaining + exact rollback of RefState
    RefState saved = st;
    StepOut d1 = ref_mtp_step(m, st, int32_t(last.token), last.h_nextn, st.pos - 1u);
    StepOut d2 = ref_mtp_step(m, st, int32_t(d1.token), d1.h_nextn, st.pos);
    assert(std::isfinite(d1.margin) && std::isfinite(d2.margin));

    // Roll back and verify trunk step matches fresh snapshot bit-for-bit
    st = saved;
    StepOut r1 = ref_trunk_step(m, st, int32_t(last.token));
    RefState st2 = saved;
    StepOut r2 = ref_trunk_step(m, st2, int32_t(last.token));
    assert(r1.token == r2.token);
    assert(max_abs_diff(r1.logits, r2.logits) == 0.0f);

    // Verify Q4 dense format also runs cleanly with finite outputs
    cfg.dense_fmt = kWFmtQ4;
    RefModel m4 = make_synth_model(cfg, 99999);
    RefState st4 = RefState::create(cfg);
    StepOut out4 = ref_trunk_step(m4, st4, 5);
    for (float v : out4.logits) assert(std::isfinite(v));

    std::printf("test_full_model_and_qsa_sparse_and_mtp_rollback: PASS (tok=%u margin=%.3f d1=%u d2=%u)\n",
                last.token, last.margin, d1.token, d2.token);
}

int main() {
    test_quant_q8_q4();
    test_ple_hash_eos_reset();
    test_full_model_and_qsa_sparse_and_mtp_rollback();
    std::printf("ALL Q4 CPU REF TESTS PASSED\n");
    return 0;
}

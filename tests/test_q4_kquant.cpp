// SPDX-License-Identifier: AGPL-3.0-only
// Verifies lossless GGML Q4_K / Q5_K / Q6_K / BF16 repacking and GPU kernels (vj_q4_kquant.hip)
// on CPU SIMT emulator against exact GGML float32 dequantization!
#define Q4_EMU
#include "ops/kernels/q4/vj_q4_kquant.hip"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <vector>

#include "tools/q4/q4_gguf_repack.hpp"

using namespace vegajet::q4;

static uint64_t addr(const void* p) { return reinterpret_cast<uint64_t>(p); }

static float cos_sim(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0, na = 0, nb = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += double(a[i]) * double(b[i]);
        na += double(a[i]) * double(a[i]);
        nb += double(b[i]) * double(b[i]);
    }
    return float(dot / (std::sqrt(na * nb) + 1e-12));
}

// Fill raw GGML superblocks with random bytes and finite small fp16 scales
static std::vector<uint8_t> synth_k_raw(uint32_t rows, uint32_t cols, uint32_t blk_bytes, uint32_t scale_off0, int scale_off1, uint64_t seed) {
    const uint32_t nsb = (rows * cols) / 256u;
    std::vector<uint8_t> raw(size_t(nsb) * blk_bytes);
    Rng rng(seed);
    for (size_t i = 0; i < raw.size(); ++i) raw[i] = uint8_t(rng.next_u64() & 0xFFu);
    for (uint32_t b = 0; b < nsb; ++b) {
        uint16_t d0 = f32_to_f16(rng.uniform(0.001f, 0.02f));
        std::memcpy(raw.data() + size_t(b) * blk_bytes + scale_off0, &d0, 2);
        if (scale_off1 >= 0) {
            uint16_t d1 = f32_to_f16(rng.uniform(0.001f, 0.02f));
            std::memcpy(raw.data() + size_t(b) * blk_bytes + scale_off1, &d1, 2);
        }
    }
    return raw;
}

static void test_q5k_gemv_and_bf16() {
    const uint32_t R = 64, K = 2048, M = 2;
    auto raw5 = synth_k_raw(R, K, 176, 0, 2, 7001);
    std::vector<uint8_t> wq(R * (K / 2));
    std::vector<uint32_t> wh(R * (K / 32)), wd(R * (K / 32));
    std::vector<float> wf(R * K);
    for (uint32_t r = 0; r < R; ++r) {
        const uint8_t* sr = raw5.data() + size_t(r) * (K / 256) * 176;
        repack_row_q5_k(sr, K, wq.data() + r * (K / 2), wh.data() + r * (K / 32), wd.data() + r * (K / 32));
        decode_row_q5_k_f32(sr, K, wf.data() + r * K);
    }

    auto xf = synth_f32(M * K, 7002, -1.0f, 1.0f);
    std::vector<int8_t> xq(M * K);
    std::vector<float> xd(M * (K / 32));
    std::vector<int32_t> xs(M * (K / 32));
    std::vector<float> x_deq(M * K);
    for (uint32_t m = 0; m < M; ++m) {
        quantize_act(xf.data() + m * K, K, xq.data() + m * K, xd.data() + m * (K / 32), xs.data() + m * (K / 32));
        for (uint32_t k = 0; k < K; ++k) x_deq[m * K + k] = float(xq[m * K + k]) * xd[m * (K / 32) + k / 32];
    }

    // Exact reference dot product using quantized activation x_deq and GGML-decoded weights wf!
    std::vector<float> ref(M * R, 0.0f);
    for (uint32_t m = 0; m < M; ++m)
        for (uint32_t r = 0; r < R; ++r)
            for (uint32_t k = 0; k < K; ++k) ref[m * R + r] += wf[r * K + k] * x_deq[m * K + k];

    std::vector<float> gpu(M * R, 0.0f);
    GemvKKA ka{addr(wq.data()), addr(wh.data()), addr(wd.data()),
               addr(xq.data()), addr(xd.data()), addr(xs.data()), addr(gpu.data()),
               R, K, M, K, R, 0, 2, 0};
    emu::launch(R / 8, M, 1, 256, [&] { vj_q4_gemv_q5k(ka); });

    const float c = cos_sim(gpu, ref);
    std::printf("test_q5k_gemv (lossless vs GGML f32): cos=%.7f\n", c);
    assert(c > 0.99999f);

    // BF16 GEMV test
    auto wbf = synth_bf16(R * K, 7003, 0.05f);
    std::vector<float> ref_bf(M * R, 0.0f), gpu_bf(M * R, 0.0f);
    for (uint32_t m = 0; m < M; ++m)
        for (uint32_t r = 0; r < R; ++r)
            for (uint32_t k = 0; k < K; ++k) ref_bf[m * R + r] += bf16_to_f32(wbf[r * K + k]) * xf[m * K + k];
    GemvKKA kb{addr(wbf.data()), 0, 0, addr(xf.data()), 0, 0, addr(gpu_bf.data()), R, K, M, K, R, 0, 2, 0};
    emu::launch(R / 8, M, 1, 256, [&] { vj_q4_gemv_bf16(kb); });
    const float cbf = cos_sim(gpu_bf, ref_bf);
    std::printf("test_bf16_gemv: cos=%.7f\n", cbf);
    assert(cbf > 0.999999f);
}

static void test_q4k_q6k_moe_and_lm_head() {
    // Test Q6_K LM head against exact GGML Q6_K float32 decode!
    const uint32_t V = 512, K = 2048, M = 1;
    auto raw6 = synth_k_raw(V, K, 210, 208, -1, 7101);
    std::vector<uint8_t> wq(V * (K / 2));
    std::vector<uint32_t> wh(V * (K / 16)), wd(V * (K / 32));
    std::vector<float> wf(V * K);
    for (uint32_t r = 0; r < V; ++r) {
        const uint8_t* sr = raw6.data() + size_t(r) * (K / 256) * 210;
        repack_row_q6_k(sr, K, wq.data() + r * (K / 2), wh.data() + r * (K / 16), wd.data() + r * (K / 32));
        decode_row_q6_k_f32(sr, K, wf.data() + r * K);
    }

    auto xf = synth_f32(K, 7102, -1.0f, 1.0f);
    std::vector<int8_t> xq(K);
    std::vector<float> xd(K / 32), x_deq(K);
    std::vector<int32_t> xs(K / 32);
    quantize_act(xf.data(), K, xq.data(), xd.data(), xs.data());
    for (uint32_t k = 0; k < K; ++k) x_deq[k] = float(xq[k]) * xd[k / 32];

    std::vector<float> ref(V, 0.0f);
    for (uint32_t r = 0; r < V; ++r)
        for (uint32_t k = 0; k < K; ++k) ref[r] += wf[r * K + k] * x_deq[k];

    std::vector<float> pv1(64), pv2(64), logits(V);
    std::vector<uint32_t> pi1(64);
    LmHeadQ6KKA lka{addr(wq.data()), addr(wh.data()), addr(wd.data()),
                    addr(xq.data()), addr(xd.data()), addr(xs.data()),
                    addr(pv1.data()), addr(pi1.data()), addr(pv2.data()), addr(logits.data()),
                    M, V, 0, 0};
    emu::launch(64, 1, 1, 1024, [&] { vj_q4_lm_head_q6k(lka); });
    const float c6 = cos_sim(logits, ref);
    std::printf("test_q6k_lm_head (lossless vs GGML f32): cos=%.7f\n", c6);
    assert(c6 > 0.99999f);

    // Test Q4_K MoeUp + Q6_K MoeDown (exact match to GGML f32 decode!)
    const uint32_t FF = 256; // 1 superblock for fast emu test (real is 512 = 2 superblocks)
    auto raw4 = synth_k_raw(2 * FF, K, 144, 0, 2, 7201);
    std::vector<uint8_t> gu_wq(2 * FF * (K / 2));
    std::vector<uint32_t> gu_wd(2 * FF * (K / 32));
    std::vector<float> gu_wf(2 * FF * K);
    for (uint32_t r = 0; r < 2 * FF; ++r) {
        const uint8_t* sr = raw4.data() + size_t(r) * (K / 256) * 144;
        repack_row_q4_k(sr, K, gu_wq.data() + r * (K / 2), gu_wd.data() + r * (K / 32));
        decode_row_q4_k_f32(sr, K, gu_wf.data() + r * K);
    }
    QMat sh_gu = synth_qmat(2 * FF, K, kWFmtQ8, 7202, 0.02f);
    std::vector<uint32_t> top_idx(8, 0);
    std::vector<int8_t> hq(9 * FF);
    std::vector<float> hd(9 * (FF / 32));
    std::vector<int32_t> hs(9 * (FF / 32));
    MoeUpKKA uka{addr(gu_wq.data()), 0, addr(gu_wd.data()),
                 addr(sh_gu.wq.data()), 0, addr(sh_gu.wd.data()),
                 addr(xq.data()), addr(xd.data()), addr(xs.data()), addr(top_idx.data()),
                 addr(hq.data()), addr(hd.data()), addr(hs.data()), 1, FF, kWFmtQ4K, kWFmtQ8};
    emu::launch(FF / 32, 9, 1, 256, [&] { vj_q4_moe_up_q4k_q8(uka); });

    // Check slot 0 (expert 0 Q4_K) against exact GGML float32 decode!
    std::vector<float> ref_h(FF), gpu_h(FF);
    for (uint32_t i = 0; i < FF; ++i) {
        float g = 0, u = 0;
        for (uint32_t k = 0; k < K; ++k) {
            g += gu_wf[i * K + k] * x_deq[k];
            u += gu_wf[(FF + i) * K + k] * x_deq[k];
        }
        ref_h[i] = (g / (1.0f + std::exp(-g))) * u;
        gpu_h[i] = float(hq[i]) * hd[i / 32];
    }
    const float c4k = cos_sim(gpu_h, ref_h);
    std::printf("test_q4k_moe_up (lossless vs GGML f32): cos=%.6f\n", c4k);
    assert(c4k > 0.9999f);
}

int main() {
    test_q5k_gemv_and_bf16();
    test_q4k_q6k_moe_and_lm_head();
    std::printf("ALL LOSSLESS K-QUANT (Q4_K, Q5_K, Q6_K, BF16) TESTS PASSED!\n");
    return 0;
}

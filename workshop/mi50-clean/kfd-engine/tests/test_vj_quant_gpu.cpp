#include "kfd_runtime.hpp"
#include "quant_repacker.hpp"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

using namespace mi50;
using namespace vegajet::quant;

static double cos_sim(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0, na = 0, nb = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += double(a[i]) * b[i];
        na  += double(a[i]) * a[i];
        nb  += double(b[i]) * b[i];
    }
    return dot / (std::sqrt(na) * std::sqrt(nb) + 1e-12);
}

int main() {
    KfdRuntime rt;
    assert(rt.init(1.0, 32));
    assert(rt.load_hsaco(0, "build/mi50_megakernel.hsaco"));
    assert(rt.load_hsaco(0, "build/vj_quant_ops.hsaco"));

    std::mt19937 rng(123);
    std::normal_distribution<float> dist(0.0f, 0.35f);
    const uint32_t M = 32, N = 256, K = 512;
    std::vector<float> W(N * K), X(M * K), Y_ref(M * N, 0.0f);
    for (float& v : W) v = dist(rng);
    for (float& v : X) v = dist(rng);
    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t n = 0; n < N; ++n) {
            double acc = 0.0;
            for (uint32_t k = 0; k < K; ++k) acc += double(X[m * K + k]) * W[n * K + k];
            Y_ref[m * N + n] = static_cast<float>(acc);
        }
    }

    // 1. Test VJ_Q8_DP4A tiled GEMM (M=32, N=256, K=512) & M=1 GEMV
    {
        auto wq8 = pack_f32_to_vj_q8(W.data(), N, K);
        auto xq8 = pack_f32_to_vj_q8(X.data(), M, K);
        std::vector<float> xd_f32(xq8.ds.size());
        for (size_t i = 0; i < xq8.ds.size(); ++i) xd_f32[i] = fp16_to_f32(xq8.ds[i]);

        uint64_t d_wq = rt.vram_arena(0).alloc(wq8.qs.size(), 256);
        uint64_t d_wd = rt.vram_arena(0).alloc(wq8.ds.size() * 2, 256);
        uint64_t d_xq = rt.vram_arena(0).alloc(xq8.qs.size(), 256);
        uint64_t d_xd = rt.vram_arena(0).alloc(xd_f32.size() * 4, 256);
        uint64_t d_y  = rt.vram_arena(0).alloc(M * N * 4, 256);
        assert(rt.upload_to_vram(0, d_wq, wq8.qs.data(), wq8.qs.size()));
        assert(rt.upload_to_vram(0, d_wd, wq8.ds.data(), wq8.ds.size() * 2));
        assert(rt.upload_to_vram(0, d_xq, xq8.qs.data(), xq8.qs.size()));
        assert(rt.upload_to_vram(0, d_xd, xd_f32.data(), xd_f32.size() * 4));

        struct GemmQ8KA { uint64_t wq, wd, xq, xd, y; uint32_t N, K, M, s16; } ka{d_wq, d_wd, d_xq, d_xd, d_y, N, K, M, 0u};
        assert(rt.dispatch_sync(0, *rt.get_kernel(0, "vj_gemm_q8_dp4a_tiled_kernel"),
                                ((N + 31u) / 32u) * 256u, (M + 31u) / 32u, 1, 256, 1, 1, &ka, sizeof(ka)));
        std::vector<float> Y_got(M * N);
        assert(rt.download_from_vram(0, Y_got.data(), d_y, M * N * 4));
        double c = cos_sim(Y_ref, Y_got);
        std::printf("[GPU-PASS] vj_gemm_q8_dp4a_tiled_kernel (M=%u,N=%u,K=%u): cos_sim=%.6f\n", M, N, K, c);
        assert(c >= 0.9995);

        struct GemvQ8KA { uint64_t wq, wd, xq, xd, y; uint32_t rows, cols; } vka{d_wq, d_wd, d_xq, d_xd, d_y, N, K};
        assert(rt.dispatch_sync(0, *rt.get_kernel(0, "vj_gemv_q8_dp4a_kernel"),
                                ((N + 3u) / 4u) * 256u, 1, 1, 256, 1, 1, &vka, sizeof(vka)));
        std::vector<float> y0_got(N), y0_ref(Y_ref.begin(), Y_ref.begin() + N);
        assert(rt.download_from_vram(0, y0_got.data(), d_y, N * 4));
        double cv = cos_sim(y0_ref, y0_got);
        std::printf("[GPU-PASS] vj_gemv_q8_dp4a_kernel      (M=1,N=%u,K=%u): cos_sim=%.6f\n", N, K, cv);
        assert(cv >= 0.9995);
    }

    // 2. Test VJ_Q4_DOT8 + FWHT-64 online activation quant + native v_dot8_i32_i4 tiled GEMM & GEMV
    {
        auto wq4 = pack_f32_to_vj_q4_dot8(W.data(), N, K, true);
        uint64_t d_wq = rt.vram_arena(0).alloc(wq4.qs.size() * 4, 256);
        uint64_t d_wd = rt.vram_arena(0).alloc(wq4.ds.size() * 2, 256);
        uint64_t d_xf = rt.vram_arena(0).alloc(M * K * 4, 256);
        uint64_t d_xq = rt.vram_arena(0).alloc(M * (K / 8) * 4, 256);
        uint64_t d_xd = rt.vram_arena(0).alloc(M * (K / 32) * 4, 256);
        uint64_t d_y  = rt.vram_arena(0).alloc(M * N * 4, 256);
        assert(rt.upload_to_vram(0, d_wq, wq4.qs.data(), wq4.qs.size() * 4));
        assert(rt.upload_to_vram(0, d_wd, wq4.ds.data(), wq4.ds.size() * 2));
        assert(rt.upload_to_vram(0, d_xf, X.data(), M * K * 4));

        struct QActKA { uint64_t xf, xq, xd; uint32_t K, M, fwht; } qka{d_xf, d_xq, d_xd, K, M, 1u};
        assert(rt.dispatch_sync(0, *rt.get_kernel(0, "vj_quant_act_q4_dot8_kernel"),
                                (K / 64u) * 64u, M, 1, 64, 1, 1, &qka, sizeof(qka)));

        struct GemmQ4KA { uint64_t wq, wd, xq, xd, y; uint32_t N, K, M; } gka{d_wq, d_wd, d_xq, d_xd, d_y, N, K, M};
        assert(rt.dispatch_sync(0, *rt.get_kernel(0, "vj_gemm_q4_dot8_tiled_kernel"),
                                ((N + 31u) / 32u) * 256u, (M + 31u) / 32u, 1, 256, 1, 1, &gka, sizeof(gka)));
        std::vector<float> Y_got(M * N);
        assert(rt.download_from_vram(0, Y_got.data(), d_y, M * N * 4));
        double c = cos_sim(Y_ref, Y_got);
        std::printf("[GPU-PASS] vj_gemm_q4_dot8_tiled_kernel (FWHT-64, v_dot8_i32_i4): cos_sim=%.6f\n", c);
        assert(c >= 0.9900);

        struct GemvQ4KA { uint64_t wq, wd, xq, xd, y; uint32_t rows, cols; } vka{d_wq, d_wd, d_xq, d_xd, d_y, N, K};
        assert(rt.dispatch_sync(0, *rt.get_kernel(0, "vj_gemv_q4_dot8_kernel"),
                                ((N + 3u) / 4u) * 256u, 1, 1, 256, 1, 1, &vka, sizeof(vka)));
        std::vector<float> y0_got(N), y0_ref(Y_ref.begin(), Y_ref.begin() + N);
        assert(rt.download_from_vram(0, y0_got.data(), d_y, N * 4));
        double cv = cos_sim(y0_ref, y0_got);
        std::printf("[GPU-PASS] vj_gemv_q4_dot8_kernel      (FWHT-64, v_dot8_i32_i4): cos_sim=%.6f\n", cv);
        assert(cv >= 0.9850);
    }

    // 3. Test VJ_Q8_DP4A Vocab/LM-Head Argmax (M=1 & batched M=5, cols=2560, Q8_1_16 stride16!)
    {
        const uint32_t VM = 5, VN = 4096, VK = 2560, VBLKS = 32;
        std::vector<float> VW(VN * VK), VX(VM * VK);
        for (float& v : VW) v = dist(rng);
        for (float& v : VX) v = dist(rng);
        // Inject clear per-token argmax winners at distinct rows across [0..VN-1]
        const int32_t expected_ids[5] = {17, 1025, 2559, 3333, 4091};
        for (uint32_t m = 0; m < VM; ++m) {
            for (uint32_t k = 0; k < VK; ++k) VW[static_cast<size_t>(expected_ids[m]) * VK + k] = VX[m * VK + k] * 2.0f;
        }
        auto wq8 = pack_f32_to_vj_q8(VW.data(), VN, VK);
        // Quantize VX into b=16 Q8_1_16 micro-blocks
        std::vector<int8_t> xq(VM * VK);
        std::vector<float>  xd(VM * (VK / 16u));
        for (uint32_t m = 0; m < VM; ++m) {
            for (uint32_t b = 0; b < VK / 16u; ++b) {
                float amax = 0.0f;
                for (uint32_t j = 0; j < 16u; ++j) amax = std::max(amax, std::fabs(VX[m * VK + b * 16u + j]));
                float d = amax / 127.0f;
                float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                xd[m * (VK / 16u) + b] = d;
                for (uint32_t j = 0; j < 16u; ++j) {
                    int q = std::max(-127, std::min(127, static_cast<int>(std::lrintf(VX[m * VK + b * 16u + j] * id))));
                    xq[m * VK + b * 16u + j] = static_cast<int8_t>(q);
                }
            }
        }
        uint64_t d_wq = rt.vram_arena(0).alloc(wq8.qs.size(), 256);
        uint64_t d_wd = rt.vram_arena(0).alloc(wq8.ds.size() * 2, 256);
        uint64_t d_xq = rt.vram_arena(0).alloc(xq.size(), 256);
        uint64_t d_xd = rt.vram_arena(0).alloc(xd.size() * 4, 256);
        uint64_t d_bv = rt.vram_arena(0).alloc(VM * VBLKS * 4, 256);
        uint64_t d_bi = rt.vram_arena(0).alloc(VM * VBLKS * 4, 256);
        assert(rt.upload_to_vram(0, d_wq, wq8.qs.data(), wq8.qs.size()));
        assert(rt.upload_to_vram(0, d_wd, wq8.ds.data(), wq8.ds.size() * 2));
        assert(rt.upload_to_vram(0, d_xq, xq.data(), xq.size()));
        assert(rt.upload_to_vram(0, d_xd, xd.data(), xd.size() * 4));

        // M=1 argmax
        struct VocKA { uint64_t wq, wd, xq, xd, bv, bi, tr; uint32_t lr, cols, ro, vl, s16; } vka{d_wq, d_wd, d_xq, d_xd, d_bv, d_bi, 0ULL, VN, VK, 0u, VN, 1u};
        assert(rt.dispatch_sync(0, *rt.get_kernel(0, "vj_vocab_q8_dp4a_argmax_kernel"), VBLKS * 256u, 1, 1, 256, 1, 1, &vka, sizeof(vka)));
        std::vector<float> bv(VBLKS); std::vector<int32_t> bi(VBLKS);
        assert(rt.download_from_vram(0, bv.data(), d_bv, VBLKS * 4));
        assert(rt.download_from_vram(0, bi.data(), d_bi, VBLKS * 4));
        float best_v = -1e30f; int32_t best_id = -1;
        for (uint32_t i = 0; i < VBLKS; ++i) if (bv[i] > best_v) { best_v = bv[i]; best_id = bi[i]; }
        std::printf("[GPU-PASS] vj_vocab_q8_dp4a_argmax_kernel       (M=1,N=%u,K=%u): id=%d (exp=%d)\n", VN, VK, best_id, expected_ids[0]);
        assert(best_id == expected_ids[0]);

        // Batched M=5 argmax
        struct VocBKA { uint64_t wq, wd, xq, xd, bv, bi; uint32_t lr, cols, ro, vl, M, s16; } vbka{d_wq, d_wd, d_xq, d_xd, d_bv, d_bi, VN, VK, 0u, VN, VM, 1u};
        assert(rt.dispatch_sync(0, *rt.get_kernel(0, "vj_vocab_q8_dp4a_argmax_batch_kernel"), VBLKS * 256u, 1, 1, 256, 1, 1, &vbka, sizeof(vbka)));
        std::vector<float> bvm(VM * VBLKS); std::vector<int32_t> bim(VM * VBLKS);
        assert(rt.download_from_vram(0, bvm.data(), d_bv, VM * VBLKS * 4));
        assert(rt.download_from_vram(0, bim.data(), d_bi, VM * VBLKS * 4));
        for (uint32_t m = 0; m < VM; ++m) {
            float bvm0 = -1e30f; int32_t bim0 = -1;
            for (uint32_t i = 0; i < VBLKS; ++i) {
                float v = bvm[m * VBLKS + i]; int32_t id = bim[m * VBLKS + i];
                if (v > bvm0) { bvm0 = v; bim0 = id; }
            }
            assert(bim0 == expected_ids[m]);
        }
        std::printf("[GPU-PASS] vj_vocab_q8_dp4a_argmax_batch_kernel (M=%u,N=%u,K=%u): ALL 5/5 EXACT\n", VM, VN, VK);
    }

    // 4. Priority 1: GPU verify Universal Vega 20 TCC Anti-Camping GEMVs (K=4096: Q8 XOR swizzle + Q4 Odd-256B pad!)
    {
        const uint32_t TN = 64, TK = 4096;
        std::vector<float> TW(TN * TK), TX(TK), TY_ref(TN, 0.0f);
        for (float& v : TW) v = dist(rng);
        for (float& v : TX) v = dist(rng);
        for (uint32_t r = 0; r < TN; ++r) {
            float acc = 0.0f;
            for (uint32_t k = 0; k < TK; ++k) acc += TW[r * TK + k] * TX[k];
            TY_ref[r] = acc;
        }
        // 4a. VJ_Q8_DP4A K=4096 -> XorTileSwizzle (stride=4096, 0 B overhead, 1-cycle v_xor_b32!)
        auto tq8 = pack_f32_to_vj_q8(TW.data(), TN, TK);
        auto l8  = select_tcc_layout(TK);
        assert(l8.mode == TccLayoutMode::XorTileSwizzle && l8.stride_bytes == TK);
        assert(tcc_channel_spread_count(TN, l8, 0u) == 16u);
        auto swz_q8 = pack_tcc_deswizzled(reinterpret_cast<const uint8_t*>(tq8.qs.data()), TN, l8);
        auto tx_q8  = pack_f32_to_vj_q8(TX.data(), 1, TK);
        std::vector<float> tx_d(TK / 32u);
        for (uint32_t b = 0; b < TK / 32u; ++b) tx_d[b] = fp16_to_f32(tx_q8.ds[b]);
        uint64_t d_wq = rt.vram_arena(0).alloc(swz_q8.size(), 4096);
        uint64_t d_wd = rt.vram_arena(0).alloc(tq8.ds.size() * 2, 256);
        uint64_t d_xq = rt.vram_arena(0).alloc(tx_q8.qs.size(), 256);
        uint64_t d_xd = rt.vram_arena(0).alloc(tx_d.size() * 4, 256);
        uint64_t d_y  = rt.vram_arena(0).alloc(TN * 4, 256);
        assert(rt.upload_to_vram(0, d_wq, swz_q8.data(), swz_q8.size()));
        assert(rt.upload_to_vram(0, d_wd, tq8.ds.data(), tq8.ds.size() * 2));
        assert(rt.upload_to_vram(0, d_xq, tx_q8.qs.data(), tx_q8.qs.size()));
        assert(rt.upload_to_vram(0, d_xd, tx_d.data(), tx_d.size() * 4));
        struct TccQ8KA { uint64_t wq, wd, xq, xd, y; uint32_t rows, cols, stride, xor_en; } tka{d_wq, d_wd, d_xq, d_xd, d_y, TN, TK, l8.stride_bytes, 1u};
        assert(rt.dispatch_sync(0, *rt.get_kernel(0, "vj_gemv_q8_dp4a_tcc_xor_kernel"),
                                ((TN + 3u) / 4u) * 256u, 1, 1, 256, 1, 1, &tka, sizeof(tka)));
        std::vector<float> ty_got(TN);
        assert(rt.download_from_vram(0, ty_got.data(), d_y, TN * 4));
        double c8 = cos_sim(TY_ref, ty_got);
        std::printf("[GPU-PASS] vj_gemv_q8_dp4a_tcc_xor_kernel (K=4096 XOR 16/16 TCC): cos_sim=%.6f\n", c8);
        assert(c8 >= 0.9990);

        // 4b. VJ_Q4_DOT8 K=4096 -> PadOdd256 (stride=2304, gcd(16, 9)==1, 16/16 TCC!)
        auto tq4 = pack_f32_to_vj_q4_dot8(TW.data(), TN, TK, true);
        auto l4  = select_tcc_layout(TK / 2u);
        assert(l4.mode == TccLayoutMode::PadOdd256 && l4.stride_bytes == 2304u);
        assert(tcc_channel_spread_count(TN, l4, 0u) == 16u);
        auto swz_q4 = pack_tcc_deswizzled(reinterpret_cast<const uint8_t*>(tq4.qs.data()), TN, l4);
        auto tx_q4  = pack_f32_to_vj_q4_dot8(TX.data(), 1, TK, true);
        std::vector<float> tx_d4(TK / 32u);
        for (uint32_t b = 0; b < TK / 32u; ++b) tx_d4[b] = fp16_to_f32(tx_q4.ds[b]);
        uint64_t d_wq4 = rt.vram_arena(0).alloc(swz_q4.size(), 4096);
        uint64_t d_wd4 = rt.vram_arena(0).alloc(tq4.ds.size() * 2, 256);
        uint64_t d_xq4 = rt.vram_arena(0).alloc(tx_q4.qs.size() * 4, 256);
        uint64_t d_xd4 = rt.vram_arena(0).alloc(tx_d4.size() * 4, 256);
        assert(rt.upload_to_vram(0, d_wq4, swz_q4.data(), swz_q4.size()));
        assert(rt.upload_to_vram(0, d_wd4, tq4.ds.data(), tq4.ds.size() * 2));
        assert(rt.upload_to_vram(0, d_xq4, tx_q4.qs.data(), tx_q4.qs.size() * 4));
        assert(rt.upload_to_vram(0, d_xd4, tx_d4.data(), tx_d4.size() * 4));
        struct TccQ4KA { uint64_t wq, wd, xq, xd, y; uint32_t rows, cols, stride, xor_en; } tka4{d_wq4, d_wd4, d_xq4, d_xd4, d_y, TN, TK, l4.stride_bytes, 0u};
        assert(rt.dispatch_sync(0, *rt.get_kernel(0, "vj_gemv_q4_dot8_tcc_xor_kernel"),
                                ((TN + 3u) / 4u) * 256u, 1, 1, 256, 1, 1, &tka4, sizeof(tka4)));
        assert(rt.download_from_vram(0, ty_got.data(), d_y, TN * 4));
        double c4 = cos_sim(TY_ref, ty_got);
        std::printf("[GPU-PASS] vj_gemv_q4_dot8_tcc_xor_kernel (K=4096 Odd256 16/16 TCC): cos_sim=%.6f\n", c4);
        assert(c4 >= 0.9850);
    }

    return 0;
}

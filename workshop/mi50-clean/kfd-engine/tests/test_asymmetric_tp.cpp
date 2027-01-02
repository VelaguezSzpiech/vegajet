#include "asymmetric_tp.hpp"
#include "kfd_runtime.hpp"
#include "quant_repacker.hpp"

#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

using namespace vegajet::sharder;
using namespace vegajet::quant;

int main() {
    std::printf("=== Priority 4: BW-Proportional Asymmetric TP + GQA/MLA Sharder + Collective Router ===\n");

    // 1. Largest-remainder b=32 rounding tests across N={1,2,3,4} and real LLM matrix shapes
    {
        const std::vector<std::vector<double>> bw_cases = {
            {720.0},
            {707.6, 757.8},              // Real dual-MI50 1080/1140 MHz!
            {707.6, 757.8, 757.8},       // Real N=3 MI50 setup!
            {680.0, 720.0, 740.0, 760.0}
        };
        const uint32_t row_cases[] = {2560u, 3072u, 6656u, 8192u, 124160u, 248320u};
        for (const auto& bws : bw_cases) {
            for (uint32_t R : row_cases) {
                auto pl = plan_asymmetric_tp(R, bws, 32u);
                assert(pl.ranks.size() == bws.size());
                uint32_t sum = 0u, cur_off = 0u;
                for (const auto& rk : pl.ranks) {
                    assert(rk.row_offset == cur_off);
                    assert((rk.row_count % 32u) == 0u);
                    cur_off += rk.row_count;
                    sum += rk.row_count;
                }
                assert(sum == R);
            }
        }
        auto dual = plan_asymmetric_tp(248320u, {707.6, 757.8}, 32u);
        assert(dual.bw_recovery_pct > 3.0);
        std::printf("  [PASS] b=32 Largest-Remainder Sharder (N=2 1080/1140 MHz): GPU0=%u GPU1=%u rows (predicted +%.2f%% BW recovery)\n",
                    dual.ranks[0].row_count, dual.ranks[1].row_count, dual.bw_recovery_pct);
    }

    // 2. GQA Boundary Replication, Sequence-Sharded LSE (TP > num_kv_heads & MLA), MoE PureTP (B<16)
    {
        // GQA: 32 Q-heads, 8 KV-heads on asymmetric 2-GPU -> proportional Q-heads with boundary KV replication
        auto gqa = plan_attention_sharding(32, 8, false, {700.0, 800.0});
        assert(gqa.mode == AttentionShardMode::HeadParallelGqa);
        assert(gqa.ranks[0].q_head_count + gqa.ranks[1].q_head_count == 32u);
        assert(gqa.ranks[1].q_head_count > gqa.ranks[0].q_head_count);
        assert(gqa.ranks[0].replicated_boundary_kv && gqa.ranks[1].replicated_boundary_kv);

        // TP=4 > num_kv_heads=2 -> SequenceShardedLse; MLA -> SequenceShardedLse
        auto seq_gqa = plan_attention_sharding(24, 2, false, {720, 720, 720, 720});
        auto seq_mla = plan_attention_sharding(32, 32, true, {720, 750});
        assert(seq_gqa.mode == AttentionShardMode::SequenceShardedLse);
        assert(seq_mla.mode == AttentionShardMode::SequenceShardedLse);

        // Exact LSE merge verification against full softmax
        const uint32_t D = 16;
        std::vector<float> scores = {1.2f, -0.4f, 2.1f, 0.7f, -1.1f, 1.9f};
        std::vector<std::vector<float>> V(6, std::vector<float>(D));
        for (size_t t = 0; t < 6; ++t) for (uint32_t d = 0; d < D; ++d) V[t][d] = 0.1f * float(t + 1) - 0.05f * float(d);
        auto part_attn = [&](size_t beg, size_t end, std::vector<float>& o, float& lse) {
            float m = -1e30f;
            for (size_t t = beg; t < end; ++t) m = std::max(m, scores[t]);
            float denom = 0.0f;
            o.assign(D, 0.0f);
            for (size_t t = beg; t < end; ++t) {
                float w = std::exp(scores[t] - m);
                denom += w;
                for (uint32_t d = 0; d < D; ++d) o[d] += w * V[t][d];
            }
            for (uint32_t d = 0; d < D; ++d) o[d] /= denom;
            lse = m + std::log(denom);
        };
        std::vector<float> o_full, o_a, o_b, o_merged(D);
        float lse_full = 0, lse_a = 0, lse_b = 0, lse_m = 0;
        part_attn(0, 6, o_full, lse_full);
        part_attn(0, 3, o_a, lse_a);
        part_attn(3, 6, o_b, lse_b);
        merge_attention_lse(o_a.data(), lse_a, o_b.data(), lse_b, o_merged.data(), lse_m, D);
        float max_err = std::fabs(lse_full - lse_m);
        for (uint32_t d = 0; d < D; ++d) max_err = std::max(max_err, std::fabs(o_full[d] - o_merged[d]));
        assert(max_err < 1e-6f);

        // MoE rule: pure TP for B < 16, HybridEP for B >= 16
        assert(select_moe_parallel_mode(1, 2) == MoeParallelMode::PureTP);
        assert(select_moe_parallel_mode(8, 2) == MoeParallelMode::PureTP);
        assert(select_moe_parallel_mode(16, 2) == MoeParallelMode::HybridEP);

        // Collective router
        assert(route_collective(1, 5120).path == CollectivePath::CompileOutNoOp);
        assert(route_collective(2, 5120, true, true).path == CollectivePath::PushOnlyBar0Direct);
        assert(route_collective(2, 327680, true, false).path == CollectivePath::SdmaUserQueue);
        std::printf("  [PASS] GQA boundary-KV, SequenceShardedLse (max_err=%.2e), MoE PureTP(B<16), & CollectiveRouter verified!\n", max_err);
    }

    // 3. Live Dual-MI50 GPU Verification: Symmetric 50/50 TP vs BW-Proportional Asymmetric TP (1080/1140 MHz!)
    mi50::KfdRuntime rt;
    assert(rt.init(1.5, 64));
    assert(rt.num_gpus() == 2);
    for (size_t g = 0; g < 2; ++g) {
        assert(rt.load_hsaco(g, "build/mi50_megakernel.hsaco"));
        assert(rt.load_hsaco(g, "build/vj_quant_ops.hsaco"));
    }

    // Calibrate live per-GPU HBM2 bandwidth directly on the streaming GEMV kernel!
    // (Also avoids any DRM-card vs KFD-node ordering mismatch!)
    const uint32_t N_TOT = 131072u, K = 2560u;
    auto sym_plan = plan_asymmetric_tp(N_TOT, {1.0, 1.0}, 32u);

    std::mt19937 rng(77);
    std::normal_distribution<float> dist(0.0f, 0.25f);
    std::vector<float> X(K);
    for (float& v : X) v = dist(rng);
    auto xq8 = pack_f32_to_vj_q8(X.data(), 1, K);
    std::vector<float> xd(K / 32u);
    for (uint32_t b = 0; b < K / 32u; ++b) xd[b] = fp16_to_f32(xq8.ds[b]);

    // Allocate synthetic patterned weights on both GPUs (allow up to 60% of N_TOT per GPU)
    const uint32_t max_r = (N_TOT * 6u) / 10u;
    std::vector<int8_t>  w_qs_host(static_cast<size_t>(max_r) * K, 3);
    std::vector<uint16_t> w_ds_host(static_cast<size_t>(max_r) * (K / 32u), f32_to_fp16(0.01f));

    auto upload_chunked = [&](size_t g, uint64_t dst_va, const void* src, size_t bytes) {
        constexpr size_t kChunk = 4u * 1024u * 1024u;
        const auto* p = static_cast<const uint8_t*>(src);
        for (size_t off = 0; off < bytes; off += kChunk) {
            size_t n = std::min(kChunk, bytes - off);
            assert(rt.upload_to_vram(g, dst_va + off, p + off, n));
        }
    };

    uint64_t d_wq[2], d_wd[2], d_xq[2], d_xd[2], d_y[2];
    for (size_t g = 0; g < 2; ++g) {
        d_wq[g] = rt.vram_arena(g).alloc(w_qs_host.size(), 4096);
        d_wd[g] = rt.vram_arena(g).alloc(w_ds_host.size() * 2, 4096);
        d_xq[g] = rt.vram_arena(g).alloc(xq8.qs.size(), 256);
        d_xd[g] = rt.vram_arena(g).alloc(xd.size() * 4, 256);
        d_y[g]  = rt.vram_arena(g).alloc(static_cast<uint64_t>(max_r) * 4, 256);
        upload_chunked(g, d_wq[g], w_qs_host.data(), w_qs_host.size());
        upload_chunked(g, d_wd[g], w_ds_host.data(), w_ds_host.size() * 2);
        upload_chunked(g, d_xq[g], xq8.qs.data(), xq8.qs.size());
        upload_chunked(g, d_xd[g], xd.data(), xd.size() * 4);
    }

    struct GemvKA { uint64_t wq, wd, xq, xd, y; uint32_t rows, cols; };
    const auto* k0 = rt.get_kernel(0, "vj_gemv_q8_dp4a_kernel");
    const auto* k1 = rt.get_kernel(1, "vj_gemv_q8_dp4a_kernel");

    auto bench_solo = [&](size_t g, uint32_t rows, uint32_t iters) -> double {
        const auto* kn = (g == 0) ? k0 : k1;
        GemvKA ka{d_wq[g], d_wd[g], d_xq[g], d_xd[g], d_y[g], rows, K};
        for (int w = 0; w < 5; ++w) {
            assert(rt.dispatch_async(g, *kn, ((ka.rows + 3u) / 4u) * 256u, 1, 1, 256, 1, 1, &ka, sizeof(ka)));
            assert(rt.wait_idle(g));
        }
        auto t0 = std::chrono::steady_clock::now();
        for (uint32_t it = 0; it < iters; ++it) {
            assert(rt.dispatch_async(g, *kn, ((ka.rows + 3u) / 4u) * 256u, 1, 1, 256, 1, 1, &ka, sizeof(ka)));
            assert(rt.wait_idle(g));
        }
        double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        const double bytes = static_cast<double>(rows) * (K + (K / 32u) * 2u) * static_cast<double>(iters);
        return (bytes / 1e9) / sec;
    };

    double solo_bw0 = bench_solo(0, N_TOT / 2u, 40);
    double solo_bw1 = bench_solo(1, N_TOT / 2u, 40);
    std::printf("  [CALIB] KFD GPU0(loc=0x%x)=%.1f GB/s, GPU1(loc=0x%x)=%.1f GB/s\n",
                rt.gpu(0).location_id, solo_bw0, rt.gpu(1).location_id, solo_bw1);
    auto asym_plan = plan_asymmetric_tp(N_TOT, {solo_bw0, solo_bw1}, 32u);

    auto bench_plan = [&](const AsymmetricTpPlan& pl, uint32_t iters) -> double {
        GemvKA ka0{d_wq[0], d_wd[0], d_xq[0], d_xd[0], d_y[0], pl.ranks[0].row_count, K};
        GemvKA ka1{d_wq[1], d_wd[1], d_xq[1], d_xd[1], d_y[1], pl.ranks[1].row_count, K};
        // Warmup
        for (int w = 0; w < 5; ++w) {
            assert(rt.dispatch_async(0, *k0, ((ka0.rows + 3u) / 4u) * 256u, 1, 1, 256, 1, 1, &ka0, sizeof(ka0)));
            assert(rt.dispatch_async(1, *k1, ((ka1.rows + 3u) / 4u) * 256u, 1, 1, 256, 1, 1, &ka1, sizeof(ka1)));
            assert(rt.wait_idle(0) && rt.wait_idle(1));
        }
        auto t0 = std::chrono::steady_clock::now();
        for (uint32_t it = 0; it < iters; ++it) {
            assert(rt.dispatch_async(0, *k0, ((ka0.rows + 3u) / 4u) * 256u, 1, 1, 256, 1, 1, &ka0, sizeof(ka0)));
            assert(rt.dispatch_async(1, *k1, ((ka1.rows + 3u) / 4u) * 256u, 1, 1, 256, 1, 1, &ka1, sizeof(ka1)));
            assert(rt.wait_idle(0) && rt.wait_idle(1));
        }
        double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        const double total_bytes = static_cast<double>(N_TOT) * (K + (K / 32u) * 2u) * static_cast<double>(iters);
        return (total_bytes / 1e9) / sec;
    };

    double sym_gbs  = bench_plan(sym_plan, 60);
    double asym_gbs = bench_plan(asym_plan, 60);
    // Verify numerical exactness on both GPUs against CPU reference for the patterned weights
    float ref_y = 0.0f;
    const float w_scale = fp16_to_f32(f32_to_fp16(0.01f));
    for (uint32_t b = 0; b < K / 32u; ++b) {
        int32_t acc = 0;
        for (uint32_t i = 0; i < 32u; ++i) acc += 3 * static_cast<int32_t>(xq8.qs[b * 32u + i]);
        ref_y += static_cast<float>(acc) * (w_scale * xd[b]);
    }
    uint32_t verify_errs = 0;
    for (size_t g = 0; g < 2; ++g) {
        const uint32_t r = asym_plan.ranks[g].row_count;
        std::vector<float> y_host(r);
        assert(rt.download_from_vram(g, y_host.data(), d_y[g], static_cast<size_t>(r) * 4u));
        for (uint32_t i = 0; i < r; ++i) {
            if (std::fabs(y_host[i] - ref_y) > 1e-3f) ++verify_errs;
        }
    }
    assert(verify_errs == 0);
    double gain_pct = 100.0 * (asym_gbs - sym_gbs) / sym_gbs;
    std::printf("  [GPU-PASS] Live 2x MI50 (1080/1140 MHz) N=%u K=%u: Sym50/50=%.1f GB/s -> Asym(%u/%u)=%.1f GB/s (%+.2f%%) | verify_errs=%u\n",
                N_TOT, K, sym_gbs, asym_plan.ranks[0].row_count, asym_plan.ranks[1].row_count, asym_gbs, gain_pct, verify_errs);
    assert(asym_gbs > sym_gbs);

    std::printf("[PASS] All Priority 4 Asymmetric TP & Collective Router tests PASSED!\n");
    return 0;
}

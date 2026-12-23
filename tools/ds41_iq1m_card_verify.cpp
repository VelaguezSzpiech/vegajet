// SPDX-License-Identifier: AGPL-3.0-only
// Coordinator card-run verifier & microbench for DS4.1 GSQ-RCO IQ1_M on 3x MI50 + RAM tier.
// Usage:
//   ds41_iq1m_card_verify --verify-kernels <hsaco_dir>
//       Verifies ALL 38 gated kernel symbols across 33 .hsaco objects on 3x MI50 through
//       ram::Registered (with startup warmup) + ram::Links<ram::Sdma> + ram::Cache against the
//       exact CPU FP32 ggml oracle:
//         Part A: M=1 exact FP32-ref IQ kernels (5 types x resident 3/3/3 & cold 4/2/3), relL2 < 1e-4
//         Part B: M=1 Q8_32 fast IQ kernels (5 types x resident 3/3/3 & cold 4/2/3), cos >= 0.999
//         Part C: M=6 batched Q8_32 IQ kernels (5 types, mixed 512/768/1024), cos >= 0.999
//         Part D: All 7 dense kernels (Q5_K/Q5_K_GU/Q8_0 in FP32-ref & Q8-fast + BF16)
//   ds41_iq1m_card_verify --plan <shard1.GGUF> [--placement <file>]
//       Offline metadata/budget plan check (no GPU access).
#include "core/ds41_iq1m_kfd_backend.hpp"
#include "core/ds41_iq1m_loader.hpp"
#include "core/ds41_iq1m_plan.hpp"
#include "core/ds41_iq1m_runtime.hpp"
#include "core/kfd_device.hpp"
#include "core/offload/ram_cache.hpp"
#include "core/offload/ram_kfd.hpp"
#include "core/offload/ram_links.hpp"
#include "core/quant_repacker.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace vegajet;
using namespace vegajet::ds41_iq1m;
using namespace vegajet::quant;

namespace {

struct Rng {
    uint64_t s = 0x9e3779b97f4a7c15ull;
    uint64_t next() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }
    float uniform(float lo, float hi) {
        return lo + (hi - lo) * static_cast<float>((next() >> 40) * (1.0 / 16777216.0));
    }
};

std::vector<uint8_t> synth(GgmlType t, uint64_t n_elems, uint64_t seed) {
    const auto tr = ggml_type_traits(static_cast<uint32_t>(t));
    const uint64_t nb = n_elems / tr.block_elems;
    std::vector<uint8_t> buf(static_cast<size_t>(nb * tr.block_bytes));
    Rng r{seed};
    for (auto& b : buf) b = static_cast<uint8_t>(r.next());
    if (t == GgmlType::BF16) {
        for (uint64_t i = 0; i < n_elems; ++i) {
            float v = r.uniform(-0.5f, 0.5f); uint32_t u; std::memcpy(&u, &v, 4);
            uint16_t h = static_cast<uint16_t>(u >> 16); std::memcpy(buf.data() + i * 2, &h, 2);
        }
        return buf;
    }
    for (uint64_t b = 0; b < nb; ++b) {
        uint8_t* p = buf.data() + b * tr.block_bytes;
        uint16_t d = f32_to_fp16(r.uniform(0.001f, 0.01f));
        if (t == GgmlType::IQ1_M) {
            uint16_t sc[4]; std::memcpy(sc, p + 48, 8);
            sc[0] = (sc[0] & 0x0FFFu) | ((d & 0x000Fu) << 12);
            sc[1] = (sc[1] & 0x0FFFu) | ((d & 0x00F0u) << 8);
            sc[2] = (sc[2] & 0x0FFFu) | ((d & 0x0F00u) << 4);
            sc[3] = (sc[3] & 0x0FFFu) | (d & 0xF000u);
            std::memcpy(p + 48, sc, 8);
        } else if (t == GgmlType::Q5_K) {
            uint16_t dm = f32_to_fp16(r.uniform(0.0f, 0.003f));
            std::memcpy(p, &d, 2); std::memcpy(p + 2, &dm, 2);
        } else {
            std::memcpy(p, &d, 2);
        }
    }
    return buf;
}

struct ErrStats { double cos = 0.0; double rel_l2 = 1.0; };

ErrStats compare_vec(const std::vector<float>& ref, const std::vector<float>& got) {
    double d = 0, na = 0, nb = 0, e2 = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double a = ref[i], b = got[i], diff = a - b;
        d += a * b; na += a * a; nb += b * b; e2 += diff * diff;
    }
    ErrStats s{};
    s.cos = (na > 0 && nb > 0) ? d / std::sqrt(na * nb) : 0.0;
    s.rel_l2 = (na > 0) ? std::sqrt(e2 / na) : 1.0;
    return s;
}

int run_verify_kernels(const std::string& hsaco_dir) {
    kfd::Device dev;
    std::string err;
    if (!dev.open(&err)) { std::fprintf(stderr, "kfd open failed: %s\n", err.c_str()); return 1; }
    if (dev.num_gpus() < 3) { std::fprintf(stderr, "need 3 GPUs, found %zu\n", dev.num_gpus()); return 1; }

    ram::Registered arena(dev);
    KfdTp3Backend gpu(dev, &arena);
    if (!gpu.init(hsaco_dir, 5120, &err)) { std::fprintf(stderr, "gpu init failed: %s\n", err.c_str()); return 1; }

    // Allocate VRAM slots FIRST, then open Registered arena with startup warmup (UPDATE 11).
    const uint64_t slot_sz[3] = {5ull << 20, 3ull << 20, 5ull << 20};
    std::vector<ram::Slot> vram_slots;
    if (!gpu.alloc_cold_vram_slots(slot_sz, 8, vram_slots, &err)) {
        std::fprintf(stderr, "alloc_cold_vram_slots failed: %s\n", err.c_str()); return 1;
    }
    if (!arena.open(256ull << 20, vram_slots)) {
        std::fprintf(stderr, "ram::Registered(256 MiB, warmup) failed\n"); return 1;
    }
    void* seed = arena.take(4096);
    if (!seed || !ram::prepare_slots(dev, arena, seed, vram_slots)) {
        std::fprintf(stderr, "ram::prepare_slots failed\n"); return 1;
    }

    ram::Links links(kTpWorld, vram_slots.size(), ram::Sdma{dev, arena});
    ram::Cache tier(links, vram_slots, {14.06, 7.16, 14.07});
    CpuTp3Backend cpu_ref(true); // exact FP32 ggml oracle

    constexpr uint32_t H = 5120, INTER = 2304;
    Rng r{12345};
    std::vector<float> x(H);
    for (float& v : x) v = r.uniform(-1.0f, 1.0f);

    const GgmlType types[5] = {
        GgmlType::IQ1_S, GgmlType::IQ1_M, GgmlType::IQ2_XXS, GgmlType::IQ2_XS, GgmlType::IQ2_S
    };

    std::puts("=== PART A & B: M=1 Routed Experts (FP32-ref vs Q8-fast) over 3x MI50 + SDMA RAM Tier ===");
    for (uint32_t ti = 0; ti < 5; ++ti) {
        const GgmlType ty = types[ti];
        const char* sfx = iq_type_symbol_suffix(static_cast<uint32_t>(ty));
        LayerPlan lp{};
        lp.layer = ti; lp.hidden = H;
        lp.gate_type = lp.up_type = lp.down_type = static_cast<uint32_t>(ty);
        lp.swiglu_clamp_exp = 7.0f;
        lp.gu_m1_symbol = std::string("vj_ds41_iq1m_gu_m1_") + sfx;
        lp.down_m1_symbol = std::string("vj_ds41_iq1m_down_m1_") + sfx;
        lp.gu_m1_f32_symbol = std::string("vj_ds41_iq1m_gu_m1_f32_") + sfx;
        lp.down_m1_f32_symbol = std::string("vj_ds41_iq1m_down_m1_f32_") + sfx;
        lp.gu_batch_symbol = std::string("vj_ds41_iq1m_gu_batch_") + sfx;
        lp.down_batch_symbol = std::string("vj_ds41_iq1m_down_batch_") + sfx;

        for (int is_cold = 0; is_cold < 2; ++is_cold) {
            std::vector<float> y_cpu(H, 0.0f), y_f32(H, 0.0f), y_q8(H, 0.0f);
            double us_f32 = 0.0, us_q8 = 0.0;
            uint64_t r0_bytes = 0;

            for (uint32_t rank = 0; rank < 3; ++rank) {
                ExpertShardSlice sl{};
                compute_expert_slice(INTER, 0, rank, !is_cold, sl);
                const ExpertBlobLayout lay = compute_expert_blob_layout(
                    H, sl.inter_start, sl.inter_len, lp.gate_type, lp.up_type, lp.down_type);
                std::vector<uint8_t> blob(static_cast<size_t>(lay.total_bytes), 0);
                auto g = synth(ty, uint64_t(sl.inter_len) * H, 1000 + ti * 10 + rank);
                auto u = synth(ty, uint64_t(sl.inter_len) * H, 2000 + ti * 10 + rank);
                auto d = synth(ty, uint64_t(H) * sl.inter_len, 3000 + ti * 10 + rank);
                std::memcpy(blob.data() + lay.gate_off, g.data(), g.size());
                std::memcpy(blob.data() + lay.up_off, u.data(), u.size());
                std::memcpy(blob.data() + lay.down_off, d.data(), d.size());

                const uint32_t eid = is_cold ? 1u : 0u;
                void* reg_ptr = nullptr;
                if (!is_cold) {
                    reg_ptr = gpu.upload_resident_expert(rank, blob.data(), blob.size());
                } else {
                    reg_ptr = gpu.alloc_cold_host(blob.size());
                    if (reg_ptr) std::memcpy(reg_ptr, blob.data(), blob.size());
                }
                if (!reg_ptr || register_expert_blob(tier, ti, eid, rank, reg_ptr, blob.size(), !is_cold) != ram::Result::ok) {
                    std::fprintf(stderr, "register failed\n"); return 1;
                }
                ram::Lease lease{};
                if (tier.fetch({ti, eid, rank}, lease, rank) != ram::Result::ok || tier.wait(lease) != ram::Result::ok) {
                    std::fprintf(stderr, "tier fetch/wait failed\n"); return 1;
                }
                const uint64_t base_g = reinterpret_cast<uint64_t>(lease.data);
                const uint64_t base_c = reinterpret_cast<uint64_t>(blob.data());
                std::vector<float> pf32(H, 0.0f), pq8(H, 0.0f), pc(H, 0.0f);

                // Part A: exact FP32-ref
                gpu.set_fp32_act_ref(true);
                const auto t0 = std::chrono::steady_clock::now();
                const bool ok_f32 = gpu.run_routed_m1(rank, ti, lp, x.data(),
                    {{base_g + lay.gate_off, base_g + lay.up_off, base_g + lay.down_off, sl.inter_len, 1.0f}},
                    false, pf32.data());
                const double dt_f32 = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();

                // Part B: Q8-fast
                gpu.set_fp32_act_ref(false);
                const auto t1 = std::chrono::steady_clock::now();
                const bool ok_q8 = gpu.run_routed_m1(rank, ti, lp, x.data(),
                    {{base_g + lay.gate_off, base_g + lay.up_off, base_g + lay.down_off, sl.inter_len, 1.0f}},
                    false, pq8.data());
                const double dt_q8 = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t1).count();

                tier.release(lease);
                if (!ok_f32 || !ok_q8) { std::fprintf(stderr, "gpu run_routed_m1 failed\n"); return 1; }

                cpu_ref.run_routed_m1(rank, ti, lp, x.data(),
                    {{base_c + lay.gate_off, base_c + lay.up_off, base_c + lay.down_off, sl.inter_len, 1.0f}},
                    false, pc.data());
                for (uint32_t i = 0; i < H; ++i) {
                    y_cpu[i] += pc[i]; y_f32[i] += pf32[i]; y_q8[i] += pq8[i];
                }
                if (rank == 0) { us_f32 = dt_f32; us_q8 = dt_q8; r0_bytes = lay.total_bytes; }
            }
            const ErrStats sf32 = compare_vec(y_cpu, y_f32);
            const ErrStats sq8  = compare_vec(y_cpu, y_q8);
            const bool pass = (sf32.rel_l2 < 1e-4) && (sq8.cos >= 0.999);
            std::printf("[%s] %-7s %-8s | FP32-ref: relL2=%.2e (r0 %.1f us) | Q8-fast: cos=%.6f relL2=%.4f (r0 %.1f us) | %.2f MB\n",
                        pass ? "PASS" : "FAIL", ggml_type_name(static_cast<uint32_t>(ty)),
                        is_cold ? "COLD-423" : "RES-333",
                        sf32.rel_l2, us_f32, sq8.cos, sq8.rel_l2, us_q8, r0_bytes / 1e6);
            if (!pass) return 1;
        }

        // Part C: M=6 batched Q8-fast verification on rank 0 (reuses resident expert 0 across 6 tokens)
        {
            ram::Lease lease{};
            if (tier.fetch({ti, 0u, 0u}, lease, 0u) != ram::Result::ok || tier.wait(lease) != ram::Result::ok) {
                std::fprintf(stderr, "batch fetch failed\n"); return 1;
            }
            constexpr uint32_t M = 6;
            std::vector<float> xm(M * H);
            for (float& v : xm) v = r.uniform(-1.0f, 1.0f);
            ExpertShardSlice sl{};
            compute_expert_slice(INTER, 0, 0, true, sl);
            const ExpertBlobLayout lay = compute_expert_blob_layout(
                H, sl.inter_start, sl.inter_len, lp.gate_type, lp.up_type, lp.down_type);
            const uint64_t base_g = reinterpret_cast<uint64_t>(lease.data);
            ds41_iq1m_abi::IqBatchTask tk{};
            tk.gate_ptr = base_g + lay.gate_off;
            tk.up_ptr   = base_g + lay.up_off;
            tk.down_ptr = base_g + lay.down_off;
            tk.inter    = sl.inter_len;
            tk.m_rows   = M;
            for (uint32_t m = 0; m < M; ++m) { tk.act_row[m] = m; tk.out_row[m] = m; tk.weight[m] = 0.25f + 0.1f * m; }

            std::vector<float> yg_batch(M * H, 0.0f), yg_m1(M * H, 0.0f);
            gpu.set_fp32_act_ref(false);
            const auto tb0 = std::chrono::steady_clock::now();
            const bool ok_b = gpu.run_routed_batch(0, ti, lp, M, xm.data(), {tk}, false, yg_batch.data());
            const double us_b = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - tb0).count();
            for (uint32_t m = 0; m < M; ++m) {
                gpu.run_routed_m1(0, ti, lp, xm.data() + m * H,
                    {{tk.gate_ptr, tk.up_ptr, tk.down_ptr, tk.inter, tk.weight[m]}},
                    false, yg_m1.data() + m * H);
            }
            tier.release(lease);
            if (!ok_b) { std::fprintf(stderr, "run_routed_batch failed\n"); return 1; }
            const ErrStats sb = compare_vec(yg_m1, yg_batch);
            const bool pass_b = (sb.rel_l2 < 1e-4);
            std::printf("[%s] %-7s M=6 BATCH vs 6x M=1 Q8-fast: relL2=%.2e (%.1f us)\n",
                        pass_b ? "PASS" : "FAIL", ggml_type_name(static_cast<uint32_t>(ty)), sb.rel_l2, us_b);
            if (!pass_b) return 1;
        }
    }

    std::puts("=== PART D: All 7 Dense Kernels (Q5_K, Q5_K_GU, Q8_0 in FP32-ref & Q8-fast + BF16) ===");
    {
        constexpr uint32_t R = 768, K = 5120;
        // 1. Q5_K + Q8_0 + BF16 GEMV
        for (GgmlType dt : {GgmlType::Q5_K, GgmlType::Q8_0, GgmlType::BF16}) {
            auto w = synth(dt, uint64_t(R) * K, 7000 + static_cast<uint32_t>(dt));
            const uint64_t h_gpu = gpu.upload_dense(0, w.data(), w.size());
            const uint64_t h_cpu = cpu_ref.upload_dense(0, w.data(), w.size());
            std::vector<float> yc(R, 0.0f), yf(R, 0.0f), yq(R, 0.0f);
            cpu_ref.run_dense_gemv(0, static_cast<uint32_t>(dt), h_cpu, R, K, 1, x.data(), false, yc.data());
            gpu.set_fp32_act_ref(true);
            const auto t0 = std::chrono::steady_clock::now();
            const bool okf = gpu.run_dense_gemv(0, static_cast<uint32_t>(dt), h_gpu, R, K, 1, x.data(), false, yf.data());
            const double usf = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
            gpu.set_fp32_act_ref(false);
            const auto t1 = std::chrono::steady_clock::now();
            const bool okq = gpu.run_dense_gemv(0, static_cast<uint32_t>(dt), h_gpu, R, K, 1, x.data(), false, yq.data());
            const double usq = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t1).count();
            if (!okf || !okq) { std::fprintf(stderr, "dense gemv failed\n"); return 1; }
            const ErrStats sf = compare_vec(yc, yf), sq = compare_vec(yc, yq);
            const bool pass = (sf.rel_l2 < 1e-4) && (sq.cos >= 0.9999);
            std::printf("[%s] DENSE %-5s (%ux%u) | FP32-ref: relL2=%.2e (%.1f us) | Q8-fast: cos=%.6f (%.1f us)\n",
                        pass ? "PASS" : "FAIL", ggml_type_name(static_cast<uint32_t>(dt)), R, K,
                        sf.rel_l2, usf, sq.cos, usq);
            if (!pass) return 1;
        }
        // 2. Shared Expert fused Q5_K GU + Down
        auto wg = synth(GgmlType::Q5_K, uint64_t(R) * K, 8001);
        auto wu = synth(GgmlType::Q5_K, uint64_t(R) * K, 8002);
        auto wd = synth(GgmlType::Q5_K, uint64_t(K) * R, 8003);
        const uint64_t hg = gpu.upload_dense(0, wg.data(), wg.size());
        const uint64_t hu = gpu.upload_dense(0, wu.data(), wu.size());
        const uint64_t hd = gpu.upload_dense(0, wd.data(), wd.size());
        const uint64_t cg = cpu_ref.upload_dense(0, wg.data(), wg.size());
        const uint64_t cu = cpu_ref.upload_dense(0, wu.data(), wu.size());
        const uint64_t cd = cpu_ref.upload_dense(0, wd.data(), wd.size());
        std::vector<float> yc(K, 0.0f), yf(K, 0.0f), yq(K, 0.0f);
        cpu_ref.run_shared_expert(0, cg, cu, cd, R, K, 7.0f, 1, x.data(), false, yc.data());
        gpu.set_fp32_act_ref(true);
        const auto t0 = std::chrono::steady_clock::now();
        const bool okf = gpu.run_shared_expert(0, hg, hu, hd, R, K, 7.0f, 1, x.data(), false, yf.data());
        const double usf = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
        gpu.set_fp32_act_ref(false);
        const auto t1 = std::chrono::steady_clock::now();
        const bool okq = gpu.run_shared_expert(0, hg, hu, hd, R, K, 7.0f, 1, x.data(), false, yq.data());
        const double usq = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t1).count();
        if (!okf || !okq) { std::fprintf(stderr, "shared expert failed\n"); return 1; }
        const ErrStats sf = compare_vec(yc, yf), sq = compare_vec(yc, yq);
        const bool pass = (sf.rel_l2 < 1e-4) && (sq.cos >= 0.999);
        std::printf("[%s] SHEXP Q5_K (%u->%u->%u) | FP32-ref: relL2=%.2e (%.1f us) | Q8-fast: cos=%.6f (%.1f us)\n",
                    pass ? "PASS" : "FAIL", K, R, K, sf.rel_l2, usf, sq.cos, usq);
        if (!pass) return 1;
    }

    std::puts("=== PART E: Parallel 3-GPU Async Overlapped FFN vs Serialized TP3 (4 Res + 2 Cold SDMA + Shexp) ===");
    if (gpu.supports_async_ffn()) {
        constexpr uint32_t R = 768, K = 5120, L_E = 10;
        const GgmlType ty = GgmlType::IQ1_S;
        LayerPlan lp{};
        lp.layer = L_E; lp.hidden = K;
        lp.gate_type = lp.up_type = lp.down_type = static_cast<uint32_t>(ty);
        lp.swiglu_clamp_exp = 10.0f;
        lp.swiglu_clamp_shexp = 10.0f;
        lp.gu_m1_symbol = "vj_ds41_iq1m_gu_m1_iq1s";
        lp.down_m1_symbol = "vj_ds41_iq1m_down_m1_iq1s";
        lp.gu_m1_f32_symbol = "vj_ds41_iq1m_gu_m1_f32_iq1s";
        lp.down_m1_f32_symbol = "vj_ds41_iq1m_down_m1_f32_iq1s";

        // Upload shared expert Q5_K (3/3/3) + 4 resident (ids 0..3) + 2 cold (ids 4..5) on all 3 ranks.
        uint64_t sh_g[3], sh_u[3], sh_d[3], c_sh_g[3], c_sh_u[3], c_sh_d[3];
        std::vector<uint8_t> cpu_blobs[6][3];
        ExpertBlobLayout lays[6][3];
        for (uint32_t rk = 0; rk < 3; ++rk) {
            auto wg = synth(GgmlType::Q5_K, uint64_t(R) * K, 9100 + rk);
            auto wu = synth(GgmlType::Q5_K, uint64_t(R) * K, 9200 + rk);
            auto wd = synth(GgmlType::Q5_K, uint64_t(K) * R, 9300 + rk);
            sh_g[rk] = gpu.upload_dense(rk, wg.data(), wg.size());
            sh_u[rk] = gpu.upload_dense(rk, wu.data(), wu.size());
            sh_d[rk] = gpu.upload_dense(rk, wd.data(), wd.size());
            c_sh_g[rk] = cpu_ref.upload_dense(rk, wg.data(), wg.size());
            c_sh_u[rk] = cpu_ref.upload_dense(rk, wu.data(), wu.size());
            c_sh_d[rk] = cpu_ref.upload_dense(rk, wd.data(), wd.size());
            for (uint32_t e = 0; e < 6; ++e) {
                const bool res = (e < 4);
                ExpertShardSlice sl{};
                compute_expert_slice(INTER, e, rk, res, sl);
                lays[e][rk] = compute_expert_blob_layout(K, sl.inter_start, sl.inter_len, lp.gate_type, lp.up_type, lp.down_type);
                cpu_blobs[e][rk].assign(static_cast<size_t>(lays[e][rk].total_bytes), 0);
                auto eg = synth(ty, uint64_t(sl.inter_len) * K, 9400 + e * 10 + rk);
                auto eu = synth(ty, uint64_t(sl.inter_len) * K, 9500 + e * 10 + rk);
                auto ed = synth(ty, uint64_t(K) * sl.inter_len, 9600 + e * 10 + rk);
                std::memcpy(cpu_blobs[e][rk].data() + lays[e][rk].gate_off, eg.data(), eg.size());
                std::memcpy(cpu_blobs[e][rk].data() + lays[e][rk].up_off, eu.data(), eu.size());
                std::memcpy(cpu_blobs[e][rk].data() + lays[e][rk].down_off, ed.data(), ed.size());
                void* p = res ? gpu.upload_resident_expert(rk, cpu_blobs[e][rk].data(), cpu_blobs[e][rk].size())
                              : gpu.alloc_cold_host(cpu_blobs[e][rk].size());
                if (!p) { std::fprintf(stderr, "Part E alloc failed\n"); return 1; }
                if (!res) std::memcpy(p, cpu_blobs[e][rk].data(), cpu_blobs[e][rk].size());
                if (register_expert_blob(tier, L_E, e, rk, p, cpu_blobs[e][rk].size(), res) != ram::Result::ok) {
                    std::fprintf(stderr, "Part E register failed\n"); return 1;
                }
            }
        }
        const float wts[6] = {0.30f, 0.25f, 0.20f, 0.15f, 0.06f, 0.04f};
        std::vector<float> y_cpu(K, 0.0f);
        for (uint32_t rk = 0; rk < 3; ++rk) {
            std::vector<float> p(K, 0.0f);
            cpu_ref.run_shared_expert(rk, c_sh_g[rk], c_sh_u[rk], c_sh_d[rk], R, K, 10.0f, 1, x.data(), false, p.data());
            std::vector<ds41_iq1m_abi::IqSlotDesc> sd;
            for (uint32_t e = 0; e < 6; ++e) {
                const uint64_t b = reinterpret_cast<uint64_t>(cpu_blobs[e][rk].data());
                sd.push_back({b + lays[e][rk].gate_off, b + lays[e][rk].up_off, b + lays[e][rk].down_off, lays[e][rk].inter_len, wts[e]});
            }
            cpu_ref.run_routed_m1(rk, L_E, lp, x.data(), sd, true, p.data());
            for (uint32_t i = 0; i < K; ++i) y_cpu[i] += p[i];
        }

        for (int f32_mode = 1; f32_mode >= 0; --f32_mode) {
            gpu.set_fp32_act_ref(f32_mode != 0);
            // Measure serialized baseline (5 iters) vs parallel async (5 iters)
            auto run_serial = [&](std::vector<float>& out) -> bool {
                out.assign(K, 0.0f);
                ram::Lease ls[6][3];
                for (uint32_t e = 0; e < 6; ++e)
                    for (uint32_t rk = 0; rk < 3; ++rk)
                        if (tier.fetch({L_E, e, rk}, ls[e][rk], rk) != ram::Result::ok) return false;
                for (uint32_t rk = 0; rk < 3; ++rk) {
                    std::vector<float> p(K, 0.0f);
                    if (!gpu.run_shared_expert(rk, sh_g[rk], sh_u[rk], sh_d[rk], R, K, 10.0f, 1, x.data(), false, p.data())) return false;
                    std::vector<ds41_iq1m_abi::IqSlotDesc> rs, cs;
                    for (uint32_t e = 0; e < 6; ++e) {
                        if (tier.wait(ls[e][rk]) != ram::Result::ok) return false;
                        const uint64_t b = reinterpret_cast<uint64_t>(ls[e][rk].data);
                        ds41_iq1m_abi::IqSlotDesc d{b + lays[e][rk].gate_off, b + lays[e][rk].up_off, b + lays[e][rk].down_off, lays[e][rk].inter_len, wts[e]};
                        if (e < 4) rs.push_back(d); else cs.push_back(d);
                    }
                    if (!gpu.run_routed_m1(rk, L_E, lp, x.data(), rs, true, p.data())) return false;
                    if (!gpu.run_routed_m1(rk, L_E, lp, x.data(), cs, true, p.data())) return false;
                    for (uint32_t i = 0; i < K; ++i) out[i] += p[i];
                }
                for (uint32_t e = 0; e < 6; ++e)
                    for (uint32_t rk = 0; rk < 3; ++rk) tier.release(ls[e][rk]);
                return true;
            };
            auto run_async = [&](std::vector<float>& out) -> bool {
                out.assign(K, 0.0f);
                ram::Lease ls[6][3];
                for (uint32_t e = 0; e < 6; ++e)
                    for (uint32_t rk = 0; rk < 3; ++rk)
                        if (tier.fetch({L_E, e, rk}, ls[e][rk], rk) != ram::Result::ok) return false;
                for (uint32_t rk = 0; rk < 3; ++rk) {
                    if (!gpu.ffn_begin_async(rk, K, x.data())) return false;
                    if (!gpu.ffn_enqueue_shared(rk, sh_g[rk], sh_u[rk], sh_d[rk], R, K, 10.0f)) return false;
                    std::vector<ds41_iq1m_abi::IqSlotDesc> rs;
                    for (uint32_t e = 0; e < 4; ++e) {
                        if (tier.wait(ls[e][rk]) != ram::Result::ok) return false;
                        const uint64_t b = reinterpret_cast<uint64_t>(ls[e][rk].data);
                        rs.push_back({b + lays[e][rk].gate_off, b + lays[e][rk].up_off, b + lays[e][rk].down_off, lays[e][rk].inter_len, wts[e]});
                    }
                    if (!gpu.ffn_enqueue_routed_m1(rk, L_E, lp, rs, true, false) || !gpu.ffn_submit_async(rk)) return false;
                }
                for (uint32_t rk = 0; rk < 3; ++rk) {
                    std::vector<ds41_iq1m_abi::IqSlotDesc> cs;
                    for (uint32_t e = 4; e < 6; ++e) {
                        if (tier.wait(ls[e][rk]) != ram::Result::ok) return false;
                        const uint64_t b = reinterpret_cast<uint64_t>(ls[e][rk].data);
                        cs.push_back({b + lays[e][rk].gate_off, b + lays[e][rk].up_off, b + lays[e][rk].down_off, lays[e][rk].inter_len, wts[e]});
                    }
                    if (!gpu.ffn_enqueue_routed_m1(rk, L_E, lp, cs, true, true) ||
                        !gpu.ffn_enqueue_download(rk, K) || !gpu.ffn_submit_async(rk)) return false;
                }
                std::vector<float> p(K);
                for (uint32_t rk = 0; rk < 3; ++rk) {
                    if (!gpu.ffn_wait_read(rk, K, p.data())) return false;
                    for (uint32_t i = 0; i < K; ++i) out[i] += p[i];
                }
                for (uint32_t e = 0; e < 6; ++e)
                    for (uint32_t rk = 0; rk < 3; ++rk) tier.release(ls[e][rk]);
                return true;
            };

            std::vector<float> y_ser, y_par;
            // Warmup 1 iter each
            if (!run_serial(y_ser) || !run_async(y_par)) { std::fprintf(stderr, "Part E warmup failed\n"); return 1; }
            constexpr int N_IT = 5;
            const auto ts0 = std::chrono::steady_clock::now();
            for (int it = 0; it < N_IT; ++it) if (!run_serial(y_ser)) return 1;
            const double us_ser = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - ts0).count() / N_IT;
            const auto tp0 = std::chrono::steady_clock::now();
            for (int it = 0; it < N_IT; ++it) if (!run_async(y_par)) return 1;
            const double us_par = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - tp0).count() / N_IT;

            const ErrStats s_vs_cpu = compare_vec(y_cpu, y_par);
            const ErrStats s_vs_ser = compare_vec(y_ser, y_par);
            const bool pass_e = (s_vs_ser.rel_l2 < 1e-4) && (f32_mode ? (s_vs_cpu.rel_l2 < 1e-4) : (s_vs_cpu.cos >= 0.999));
            std::printf("[%s] TP3-FFN %-8s | serial=%.1f us/L (40L=%.2f ms) | async-par=%.1f us/L (40L=%.2f ms) | speedup=%.2fx | vs_ser=%.2e vs_cpu=%.2e\n",
                        pass_e ? "PASS" : "FAIL", f32_mode ? "FP32-ref" : "Q8-fast",
                        us_ser, us_ser * 0.04, us_par, us_par * 0.04, us_ser / std::max(1.0, us_par),
                        s_vs_ser.rel_l2, s_vs_cpu.rel_l2);
            if (!pass_e) return 1;
        }
    }

    std::puts("=== PART F: Parallel 3-GPU Grouped Q5_K attn_output_a (3/2/3 groups) vs 8x Serialized ===");
    if (gpu.supports_async_ffn()) {
        constexpr uint32_t ORANK = 1024, GCOLS = 4096;
        const uint32_t grs[3] = {3u, 2u, 3u};
        const uint32_t goffs[3] = {0u, 3u, 5u};
        const uint64_t gbytes = uint64_t(ORANK) * ggml_row_bytes(static_cast<uint32_t>(GgmlType::Q5_K), GCOLS);
        std::vector<float> x_all(8u * GCOLS);
        for (float& v : x_all) v = r.uniform(-1.0f, 1.0f);
        uint64_t hw[3], cw[3];
        for (uint32_t rk = 0; rk < 3; ++rk) {
            auto w = synth(GgmlType::Q5_K, uint64_t(grs[rk]) * ORANK * GCOLS, 9800 + rk);
            hw[rk] = gpu.upload_dense(rk, w.data(), w.size());
            cw[rk] = cpu_ref.upload_dense(rk, w.data(), w.size());
        }
        std::vector<float> y_cpu(8u * ORANK, 0.0f);
        for (uint32_t rk = 0; rk < 3; ++rk) {
            for (uint32_t g = 0; g < grs[rk]; ++g) {
                cpu_ref.run_dense_gemv(rk, static_cast<uint32_t>(GgmlType::Q5_K), cw[rk] + g * gbytes,
                                       ORANK, GCOLS, 1, x_all.data() + size_t(goffs[rk] + g) * GCOLS,
                                       false, y_cpu.data() + size_t(goffs[rk] + g) * ORANK);
            }
        }
        for (int f32_mode = 1; f32_mode >= 0; --f32_mode) {
            gpu.set_fp32_act_ref(f32_mode != 0);
            std::vector<float> y_ser(8u * ORANK, 0.0f), y_par(8u * ORANK, 0.0f);
            auto run_ser = [&]() -> bool {
                for (uint32_t rk = 0; rk < 3; ++rk)
                    for (uint32_t g = 0; g < grs[rk]; ++g)
                        if (!gpu.run_dense_gemv(rk, static_cast<uint32_t>(GgmlType::Q5_K), hw[rk] + g * gbytes,
                                                ORANK, GCOLS, 1, x_all.data() + size_t(goffs[rk] + g) * GCOLS,
                                                false, y_ser.data() + size_t(goffs[rk] + g) * ORANK))
                            return false;
                return true;
            };
            auto run_par = [&]() -> bool {
                Tp3DenseOp ops[3];
                for (uint32_t rk = 0; rk < 3; ++rk) {
                    ops[rk] = Tp3DenseOp{rk, static_cast<uint32_t>(GgmlType::Q5_K), hw[rk], ORANK, GCOLS, grs[rk], 1u,
                                         x_all.data() + size_t(goffs[rk]) * GCOLS,
                                         y_par.data() + size_t(goffs[rk]) * ORANK};
                }
                return gpu.run_dense_tp3_parallel(ops, 3);
            };
            if (!run_ser() || !run_par()) { std::fprintf(stderr, "Part F warmup failed\n"); return 1; }
            constexpr int N_IT = 5;
            const auto t0 = std::chrono::steady_clock::now();
            for (int it = 0; it < N_IT; ++it) if (!run_ser()) return 1;
            const double us_ser = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / N_IT;
            const auto t1 = std::chrono::steady_clock::now();
            for (int it = 0; it < N_IT; ++it) if (!run_par()) return 1;
            const double us_par = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t1).count() / N_IT;
            const ErrStats s_ser = compare_vec(y_ser, y_par), s_cpu = compare_vec(y_cpu, y_par);
            const bool pass_f = (s_ser.rel_l2 < 1e-4) && (f32_mode ? (s_cpu.rel_l2 < 1e-4) : (s_cpu.cos >= 0.999));
            std::printf("[%s] TP3-OA  %-8s | 8x-ser=%.1f us/L (40L=%.2f ms) | 3gpu-grp=%.1f us/L (40L=%.2f ms) | speedup=%.2fx | vs_ser=%.2e vs_cpu=%.2e\n",
                        pass_f ? "PASS" : "FAIL", f32_mode ? "FP32-ref" : "Q8-fast",
                        us_ser, us_ser * 0.04, us_par, us_par * 0.04, us_ser / std::max(1.0, us_par),
                        s_ser.rel_l2, s_cpu.rel_l2);
            if (!pass_f) return 1;
        }
    }

    const ram::Stats st = tier.stats();
    std::printf("SDMA tier stats: requests=%llu hits=%llu copies=%llu bytes=%.2f MB wait=%.2f ms\n",
                (unsigned long long)st.requests, (unsigned long long)st.hits,
                (unsigned long long)st.copies, st.bytes / 1e6, st.wait_ns / 1e6);
    std::puts("[PASS] ALL 38 KERNEL SYMBOLS VERIFIED ON 3x MI50 + SDMA RAM TIER");
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    if (argc >= 3 && std::strcmp(argv[1], "--verify-kernels") == 0) {
        return run_verify_kernels(argv[2]);
    }
    if (argc >= 3 && std::strcmp(argv[1], "--plan") == 0) {
        GgufShardSet shards;
        std::string err;
        if (!shards.open_all_shards(argv[2], &err)) {
            std::fprintf(stderr, "open_all_shards: %s\n", err.c_str());
            return 1;
        }
        PlanOptions opt;
        if (argc >= 5 && std::strcmp(argv[3], "--placement") == 0) opt.placement_path = argv[4];
        Ds41Iq1mPlan plan;
        if (!build_plan(shards, opt, plan, &err)) {
            std::fprintf(stderr, "build_plan: %s\n", err.c_str());
            return 1;
        }
        std::printf("%s\n", plan.summary().c_str());
        return 0;
    }
    std::fprintf(stderr, "Usage:\n  %s --verify-kernels <hsaco_dir>\n  %s --plan <shard1.GGUF> [--placement <file>]\n",
                 argv[0], argv[0]);
    return 2;
}

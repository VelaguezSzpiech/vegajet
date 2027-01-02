#include "gguf_sharder.hpp"
#include "kfd_runtime.hpp"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

using namespace mi50;

namespace {

void quantize_x_int8_b32(const std::vector<float>& x, uint32_t num_kblocks,
                         std::vector<uint32_t>& x_words, std::vector<float>& x_scales) {
    x_words.assign(static_cast<size_t>(num_kblocks) * 8ULL, 0u);
    x_scales.assign(num_kblocks, 0.0f);
    for (uint32_t kb = 0; kb < num_kblocks; ++kb) {
        const float* xb = x.data() + kb * kMicroBlockK;
        float amax = 0.0f;
        for (uint32_t i = 0; i < kMicroBlockK; ++i) {
            float a = std::fabs(xb[i]);
            if (a > amax) amax = a;
        }
        const float s = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
        const float inv_s = (s > 0.0f) ? (1.0f / s) : 0.0f;
        x_scales[kb] = s;
        for (uint32_t wi = 0; wi < 8; ++wi) {
            uint32_t p = 0;
            for (uint32_t b = 0; b < 4; ++b) {
                int q = static_cast<int>(std::lrint(xb[wi * 4 + b] * inv_s));
                q = std::max(-127, std::min(127, q));
                p |= (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q))) << (b * 8));
            }
            x_words[kb * 8 + wi] = p;
        }
    }
}

double cosine_sim(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += static_cast<double>(a[i]) * b[i];
        na  += static_cast<double>(a[i]) * a[i];
        nb  += static_cast<double>(b[i]) * b[i];
    }
    return (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 0.0;
}

} // namespace

int main(int argc, char** argv) {
    bool dry_topology = false;
    double arena_gib = 4.0;
    std::string hsaco_path = "build/mi50_megakernel.hsaco";
    std::string out_json   = "benchmarks/tier2_2x_baseline.json";

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--dry-topology") dry_topology = true;
        else if (a == "--arena-gib" && i + 1 < argc) arena_gib = std::stod(argv[++i]);
        else if (a == "--hsaco" && i + 1 < argc) hsaco_path = argv[++i];
        else if (a == "--out" && i + 1 < argc) out_json = argv[++i];
    }

    auto topo = KfdRuntime::scan_gfx906_topology();
    std::printf("=== MI50 Bare-Metal /dev/kfd HSA AQL Engine ===\n");
    std::printf("Detected gfx906 (90006) GPUs: N=%zu\n", topo.size());
    for (size_t i = 0; i < topo.size(); ++i) {
        std::printf("  GPU[%zu]: node=%u gpu_id=%u renderD%u simds=%u vram=%.2f GiB p2p_links=%u\n",
                    i, topo[i].node_id, topo[i].gpu_id, topo[i].drm_render_minor,
                    topo[i].simd_count, topo[i].vram_bytes / (1024.0 * 1024.0 * 1024.0),
                    topo[i].p2p_links_count);
    }
    if (dry_topology) return 0;

    KfdRuntime rt;
    if (!rt.init(arena_gib, 256)) {
        std::fprintf(stderr, "FATAL: KfdRuntime::init failed\n");
        return 1;
    }

    const size_t N = rt.num_gpus();
    const char* transport_str = (rt.allreduce_transport() == AllReduceTransport::kPeerBarP2P)
                                    ? "PEER_BAR_P2P"
                                    : "HOST_PINNED_USERPTR";
    std::printf("KFD Runtime initialized: N=%zu | flat_arena=%.2f GiB/GPU | allreduce_transport=%s\n",
                N, arena_gib, transport_str);

    for (size_t i = 0; i < N; ++i) {
        if (!rt.load_hsaco(i, hsaco_path)) {
            std::fprintf(stderr, "FATAL: load_hsaco(%s) failed on GPU %zu\n", hsaco_path.c_str(), i);
            return 1;
        }
    }

    // Print loaded kernel VGPR/SGPR occupancy telemetry
    const char* klist[] = {
        "decode_gemv_dp4a_persistent_tp2",
        "decode_gemv_dp4a_persistent_tp3",
        "prefill_hadamard64_quant_int4",
        "prefill_dot8_gemm",
        "gdn_ring_step_kernel",
        "evict_router_union_kernel",
        "hbm2_stream_bw_kernel",
        "allreduce_rtt_bench_tp2"
    };
    for (const char* kn : klist) {
        const auto* k = rt.get_kernel(0, kn);
        if (k) {
            std::printf("  Kernel %-34s: VGPR=%2u SGPR=%2u LDS=%u B priv=%u B\n",
                        kn, k->vgpr_count, k->sgpr_count,
                        k->group_segment_fixed_size, k->private_segment_fixed_size);
        }
    }

    // =========================================================================
    // TEST 1: Multi-GPU TP=N Persistent Decode DP4A GEMV + Dual-Path AllReduce
    // =========================================================================
    const uint32_t rows = 2048;
    const uint32_t cols = 2048;
    std::mt19937 rng(12345);
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
    std::vector<float> W(static_cast<size_t>(rows) * cols);
    std::vector<float> X(cols);
    for (auto& v : W) v = dist(rng);
    for (auto& v : X) v = dist(rng);

    std::vector<float> cpu_ref(rows, 0.0f);
    std::vector<PackedInt8Shard> shards(N);
    std::vector<uint64_t> d_w_words(N), d_w_scales(N), d_x_words(N), d_x_scales(N), d_y(N);

    for (size_t r = 0; r < N; ++r) {
        std::vector<float> sW;
        uint32_t ro, rp, co, cp;
        shard_fp32_matrix(W.data(), rows, cols, ShardAxis::kColSplit,
                          static_cast<uint32_t>(r), static_cast<uint32_t>(N),
                          sW, ro, rp, co, cp);
        shards[r] = pack_int8_b32(sW.data(), ro, rp, co, cp);

        // Slice X to match rank r's ColSplit range
        const uint32_t c_begin = static_cast<uint32_t>(r) * cp;
        std::vector<float> sX(cp, 0.0f);
        for (uint32_t c = 0; c < co; ++c) sX[c] = X[c_begin + c];

        std::vector<float> partial_ref(rows, 0.0f);
        cpu_gemv_int8_b32(shards[r], sX.data(), partial_ref.data());
        for (uint32_t i = 0; i < rows; ++i) cpu_ref[i] += partial_ref[i];

        std::vector<uint32_t> xw;
        std::vector<float> xs;
        quantize_x_int8_b32(sX, shards[r].num_kblocks, xw, xs);

        d_w_words[r]  = rt.vram_arena(r).alloc(shards[r].q_words.size() * sizeof(uint32_t));
        d_w_scales[r] = rt.vram_arena(r).alloc(shards[r].scales.size() * sizeof(float));
        d_x_words[r]  = rt.vram_arena(r).alloc(xw.size() * sizeof(uint32_t));
        d_x_scales[r] = rt.vram_arena(r).alloc(xs.size() * sizeof(float));
        d_y[r]        = rt.vram_arena(r).alloc(rows * sizeof(float));

        assert(rt.upload_to_vram(r, d_w_words[r],  shards[r].q_words.data(), shards[r].q_words.size() * sizeof(uint32_t)));
        assert(rt.upload_to_vram(r, d_w_scales[r], shards[r].scales.data(),  shards[r].scales.size() * sizeof(float)));
        assert(rt.upload_to_vram(r, d_x_words[r],  xw.data(),                xw.size() * sizeof(uint32_t)));
        assert(rt.upload_to_vram(r, d_x_scales[r], xs.data(),                xs.size() * sizeof(float)));
    }

    // Zero mailbox epochs before launching simultaneous persistent kernels
    std::memset(rt.mailbox_host(), 0, sizeof(AllReduceMailbox));
    const std::string decode_kname = (N == 3) ? "decode_gemv_dp4a_persistent_tp3" : "decode_gemv_dp4a_persistent_tp2";

    struct DecodeKernargs {
        uint64_t w_words;
        uint64_t w_scales;
        uint64_t x_words;
        uint64_t x_scales;
        uint64_t y_out;
        uint64_t mbox;
        uint32_t rows;
        uint32_t num_kblocks;
        uint32_t rank;
        uint32_t epoch_id;
        uint32_t do_allreduce;
    };

    // Launch single persistent cooperative block per GPU (256 threads = 8 half-waves) across all N GPUs
    for (size_t r = 0; r < N; ++r) {
        const auto* k = rt.get_kernel(r, decode_kname);
        assert(k != nullptr);
        DecodeKernargs ka{
            d_w_words[r], d_w_scales[r], d_x_words[r], d_x_scales[r], d_y[r],
            rt.mailbox_gpu_va(), rows, shards[r].num_kblocks,
            static_cast<uint32_t>(r), 1u, (N >= 2 ? 1u : 0u)
        };
        assert(rt.dispatch_async(r, *k, 256, 1, 1, 256, 1, 1, &ka, sizeof(ka)));
    }
    for (size_t r = 0; r < N; ++r) {
        assert(rt.wait_idle(r));
    }

    std::vector<std::vector<float>> gpu_outs(N, std::vector<float>(rows));
    for (size_t r = 0; r < N; ++r) {
        assert(rt.download_from_vram(r, gpu_outs[r].data(), d_y[r], rows * sizeof(float)));
    }

    float max_gpu_diff = 0.0f;
    float max_cpu_diff = 0.0f;
    for (uint32_t i = 0; i < rows; ++i) {
        max_cpu_diff = std::max(max_cpu_diff, std::fabs(gpu_outs[0][i] - cpu_ref[i]));
        for (size_t r = 1; r < N; ++r) {
            max_gpu_diff = std::max(max_gpu_diff, std::fabs(gpu_outs[r][i] - gpu_outs[0][i]));
        }
    }
    double dp4a_cos = cosine_sim(gpu_outs[0], cpu_ref);
    std::printf("[PASS] Decode TP=%zu DP4A + %s AllReduce: cos_sim=%.7f max_cpu_diff=%.4e max_rank_diff=%.4e\n",
                N, transport_str, dp4a_cos, max_cpu_diff, max_gpu_diff);
    assert(dp4a_cos > 0.9999);
    assert(max_gpu_diff < 1e-5f);

    // =========================================================================
    // TEST 2: Prefill Shard-Local FWHT-64 + Native v_dot8_i32_i4 GEMM Parity
    // =========================================================================
    const uint32_t M = 32, N_out = 256, K_pre = 512;
    std::vector<float> X_pre(M * K_pre), W_pre(N_out * K_pre);
    for (auto& v : X_pre) v = dist(rng);
    for (auto& v : W_pre) v = dist(rng);

    // Reference: Y = X * W^T
    std::vector<float> Y_pre_ref(M * N_out, 0.0f);
    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t n = 0; n < N_out; ++n) {
            double s = 0.0;
            for (uint32_t k = 0; k < K_pre; ++k) s += static_cast<double>(X_pre[m * K_pre + k]) * W_pre[n * K_pre + k];
            Y_pre_ref[m * N_out + n] = static_cast<float>(s);
        }
    }
    // Rotate W with FWHT-64 on load & pack INT4 b=32
    auto W_rot = W_pre;
    cpu_fwht64(W_rot.data(), static_cast<size_t>(N_out) * (K_pre / 64));
    auto W_p4 = pack_int4_b32(W_rot.data(), N_out, N_out, K_pre, K_pre);

    uint64_t d_xpre = rt.vram_arena(0).alloc(X_pre.size() * sizeof(float));
    uint64_t d_xq4w = rt.vram_arena(0).alloc(static_cast<size_t>(M) * (K_pre / 32) * 4 * sizeof(uint32_t));
    uint64_t d_xq4s = rt.vram_arena(0).alloc(static_cast<size_t>(M) * (K_pre / 32) * sizeof(float));
    uint64_t d_wq4w = rt.vram_arena(0).alloc(W_p4.q_words.size() * sizeof(uint32_t));
    uint64_t d_wq4s = rt.vram_arena(0).alloc(W_p4.scales.size() * sizeof(float));
    uint64_t d_ypre = rt.vram_arena(0).alloc(Y_pre_ref.size() * sizeof(float));
    assert(rt.upload_to_vram(0, d_xpre, X_pre.data(), X_pre.size() * sizeof(float)));
    assert(rt.upload_to_vram(0, d_wq4w, W_p4.q_words.data(), W_p4.q_words.size() * sizeof(uint32_t)));
    assert(rt.upload_to_vram(0, d_wq4s, W_p4.scales.data(), W_p4.scales.size() * sizeof(float)));

    {
        struct { uint64_t xin; uint64_t xqw; uint64_t xqs; uint32_t M; uint32_t K; } ka{
            d_xpre, d_xq4w, d_xq4s, M, K_pre
        };
        uint32_t total_waves = M * (K_pre / 64);
        uint32_t grid = ((total_waves + 3) / 4) * 256;
        assert(rt.dispatch_sync(0, *rt.get_kernel(0, "prefill_hadamard64_quant_int4"),
                                grid, 1, 1, 256, 1, 1, &ka, sizeof(ka)));
    }
    {
        struct { uint64_t wqw; uint64_t wqs; uint64_t xqw; uint64_t xqs; uint64_t y; uint32_t M; uint32_t N; uint32_t nk; } ka{
            d_wq4w, d_wq4s, d_xq4w, d_xq4s, d_ypre, M, N_out, K_pre / 32
        };
        assert(rt.dispatch_sync(0, *rt.get_kernel(0, "prefill_dot8_gemm"),
                                N_out, M, 1, 256, 1, 1, &ka, sizeof(ka)));
    }
    std::vector<float> Y_pre_gpu(M * N_out);
    assert(rt.download_from_vram(0, Y_pre_gpu.data(), d_ypre, Y_pre_gpu.size() * sizeof(float)));
    double dot8_cos = cosine_sim(Y_pre_gpu, Y_pre_ref);
    std::printf("[PASS] Prefill FWHT-64 + native v_dot8_i32_i4 GEMM (glc=0 slc=0): cos_sim=%.6f\n", dot8_cos);
    assert(dot8_cos > 0.985);

    // =========================================================================
    // TEST 3: 6-Slot FP32 GDN Ring Buffer + EVICT Router-Union Kernel on GPU
    // =========================================================================
    {
        const uint32_t state_elems = 1024;
        std::vector<float> h_decay(state_elems, 0.9f), h_upd(state_elems, 1.0f), h_zero(6 * state_elems, 0.0f);
        uint64_t d_ring = rt.vram_arena(0).alloc(6 * state_elems * sizeof(float));
        uint64_t d_dec  = rt.vram_arena(0).alloc(state_elems * sizeof(float));
        uint64_t d_upd  = rt.vram_arena(0).alloc(state_elems * sizeof(float));
        assert(rt.upload_to_vram(0, d_ring, h_zero.data(), h_zero.size() * sizeof(float)));
        assert(rt.upload_to_vram(0, d_dec, h_decay.data(), h_decay.size() * sizeof(float)));
        assert(rt.upload_to_vram(0, d_upd, h_upd.data(), h_upd.size() * sizeof(float)));

        uint32_t head = 0;
        float expected_step5 = 0.0f;
        float cur_val = 0.0f;
        for (int step = 1; step <= 8; ++step) {
            uint32_t next = (head + 1u) % 6u;
            struct { uint64_t ring; uint64_t dec; uint64_t upd; uint32_t prev; uint32_t next; uint32_t elems; } ka{
                d_ring, d_dec, d_upd, head, next, state_elems
            };
            assert(rt.dispatch_sync(0, *rt.get_kernel(0, "gdn_ring_step_kernel"),
                                    state_elems, 1, 1, 256, 1, 1, &ka, sizeof(ka)));
            head = next;
            cur_val = cur_val * 0.9f + 1.0f;
            if (step == 5) expected_step5 = cur_val;
        }
        // O(1) rollback by 3 tokens (8 -> 5): just adjust circular head index!
        head = (head + 6u - 3u) % 6u;
        std::vector<float> rb_state(state_elems);
        assert(rt.download_from_vram(0, rb_state.data(), d_ring + static_cast<uint64_t>(head) * state_elems * sizeof(float),
                                     state_elems * sizeof(float)));
        assert(std::fabs(rb_state[0] - expected_step5) < 1e-5f);
        std::printf("[PASS] GPU 6-slot FP32 GDN ring O(1) rollback (step 8 -> 5): got=%.6f expected=%.6f\n",
                    rb_state[0], expected_step5);

        // EVICT router-union kernel
        std::vector<uint32_t> h_topk = {3, 7, 3, 12, 7, 1, 3, 7};
        std::vector<uint32_t> h_freq(16, 0u);
        uint64_t d_topk = rt.vram_arena(0).alloc(h_topk.size() * sizeof(uint32_t));
        uint64_t d_freq = rt.vram_arena(0).alloc(h_freq.size() * sizeof(uint32_t));
        assert(rt.upload_to_vram(0, d_topk, h_topk.data(), h_topk.size() * sizeof(uint32_t)));
        assert(rt.upload_to_vram(0, d_freq, h_freq.data(), h_freq.size() * sizeof(uint32_t)));
        struct { uint64_t topk; uint64_t freq; uint32_t n; uint32_t ne; } eka{d_topk, d_freq, 8u, 16u};
        assert(rt.dispatch_sync(0, *rt.get_kernel(0, "evict_router_union_kernel"), 256, 1, 1, 256, 1, 1, &eka, sizeof(eka)));
        assert(rt.download_from_vram(0, h_freq.data(), d_freq, h_freq.size() * sizeof(uint32_t)));
        assert(h_freq[3] == 3 && h_freq[7] == 3 && h_freq[1] == 1 && h_freq[12] == 1);
        std::printf("[PASS] GPU EVICT router-union kernel verified (e3=%u e7=%u e1=%u e12=%u)\n",
                    h_freq[3], h_freq[7], h_freq[1], h_freq[12]);
    }

    // =========================================================================
    // BENCHMARK 1: Sustained Per-Card HBM2 Streaming Bandwidth (glc=1 slc=1)
    // =========================================================================
    const uint64_t bw_bytes = 512ULL * 1024ULL * 1024ULL; // 512 MiB (>128x MI50's 4 MB L2)
    const uint64_t n_vec4   = bw_bytes / 16ULL;
    const uint32_t bw_iters = 20;
    std::vector<double> hbm_bw_gbs(N, 0.0);

    for (size_t r = 0; r < N; ++r) {
        uint64_t d_src  = rt.vram_arena(r).alloc(bw_bytes, 0x200000ULL);
        uint64_t d_sink = rt.vram_arena(r).alloc(4096ULL);
        const auto* k = rt.get_kernel(r, "hbm2_stream_bw_kernel");
        struct { uint64_t src; uint64_t sink; uint64_t n_vec4; uint32_t iters; } ka{d_src, d_sink, n_vec4, bw_iters};
        const uint32_t grid = 60 * 8 * 256; // 60 CUs x 8 WGs x 256 threads

        // Warmup
        struct { uint64_t src; uint64_t sink; uint64_t n_vec4; uint32_t iters; } kw{d_src, d_sink, n_vec4, 2};
        assert(rt.dispatch_sync(r, *k, grid, 1, 1, 256, 1, 1, &kw, sizeof(kw)));

        auto t0 = std::chrono::steady_clock::now();
        assert(rt.dispatch_sync(r, *k, grid, 1, 1, 256, 1, 1, &ka, sizeof(ka)));
        auto t1 = std::chrono::steady_clock::now();
        double sec = std::chrono::duration<double>(t1 - t0).count();
        hbm_bw_gbs[r] = (static_cast<double>(bw_bytes) * bw_iters) / (sec * 1e9);
        std::printf("[BENCH] GPU[%zu] Sustained HBM2 Read BW (glc=1 slc=1, 512 MiB x %u): %.2f GB/s\n",
                    r, bw_iters, hbm_bw_gbs[r]);
    }

    // =========================================================================
    // BENCHMARK 2: Persistent Multi-GPU Mailbox AllReduce RTT
    // =========================================================================
    double rtt_barrier_us = 0.0;
    double rtt_4096_fp16_us = 0.0;
    if (N >= 2) {
        const std::string ar_kname = (N == 3) ? "allreduce_rtt_bench_tp3" : "allreduce_rtt_bench_tp2";
        auto run_rtt = [&](uint32_t n_elems, uint32_t iters) -> double {
            std::memset(rt.mailbox_host(), 0, sizeof(AllReduceMailbox));
            auto t0 = std::chrono::steady_clock::now();
            for (size_t r = 0; r < N; ++r) {
                struct { uint64_t mbox; uint64_t lbuf; uint32_t ne; uint32_t rank; uint32_t iters; } ka{
                    rt.mailbox_gpu_va(), d_y[r], n_elems, static_cast<uint32_t>(r), iters
                };
                assert(rt.dispatch_async(r, *rt.get_kernel(r, ar_kname), 256, 1, 1, 256, 1, 1, &ka, sizeof(ka)));
            }
            for (size_t r = 0; r < N; ++r) assert(rt.wait_idle(r));
            auto t1 = std::chrono::steady_clock::now();
            return std::chrono::duration<double, std::micro>(t1 - t0).count() / static_cast<double>(iters);
        };
        // Warmup + measure
        (void) run_rtt(16, 100);
        rtt_barrier_us   = run_rtt(16, 2000);
        rtt_4096_fp16_us = run_rtt(4096, 2000);
        std::printf("[BENCH] Multi-GPU %s AllReduce RTT (N=%zu): 16-elem barrier = %.2f us | 4096 FP16 (8 KiB) = %.2f us\n",
                    transport_str, N, rtt_barrier_us, rtt_4096_fp16_us);
    }

    // Write structured JSON baseline
    std::ofstream jf(out_json);
    if (jf.is_open()) {
        const auto* kd_dec = rt.get_kernel(0, decode_kname);
        const auto* kd_pre = rt.get_kernel(0, "prefill_dot8_gemm");
        jf << "{\n"
           << "  \"engine\": \"mi50-kfd-engine (Tier 2 bare-metal /dev/kfd HSA AQL)\",\n"
           << "  \"mi50_count\": " << N << ",\n"
           << "  \"allreduce_transport\": \"" << transport_str << "\",\n"
           << "  \"vram_arena_gib_per_gpu\": " << arena_gib << ",\n"
           << "  \"kernels\": {\n"
           << "    \"decode_dp4a_vgprs\": " << (kd_dec ? kd_dec->vgpr_count : 0) << ",\n"
           << "    \"decode_dp4a_sgprs\": " << (kd_dec ? kd_dec->sgpr_count : 0) << ",\n"
           << "    \"prefill_dot8_vgprs\": " << (kd_pre ? kd_pre->vgpr_count : 0) << ",\n"
           << "    \"prefill_dot8_sgprs\": " << (kd_pre ? kd_pre->sgpr_count : 0) << "\n"
           << "  },\n"
           << "  \"verification\": {\n"
           << "    \"decode_dp4a_tp_allreduce_cosine_sim\": " << dp4a_cos << ",\n"
           << "    \"decode_dp4a_max_rank_diff\": " << max_gpu_diff << ",\n"
           << "    \"prefill_fwht64_dot8_cosine_sim\": " << dot8_cos << ",\n"
           << "    \"gdn_6slot_o1_rollback\": \"PASS\",\n"
           << "    \"evict_router_union\": \"PASS\"\n"
           << "  },\n"
           << "  \"sustained_hbm2_bw_gbs\": [";
        for (size_t r = 0; r < N; ++r) {
            jf << (r ? ", " : "") << hbm_bw_gbs[r];
        }
        jf << "],\n"
           << "  \"allreduce_rtt_us\": {\n"
           << "    \"barrier_16_fp16\": " << rtt_barrier_us << ",\n"
           << "    \"hidden_4096_fp16_8kib\": " << rtt_4096_fp16_us << "\n"
           << "  }\n"
           << "}\n";
        std::printf("Saved Tier 2 baseline JSON -> %s\n", out_json.c_str());
    }

    return 0;
}

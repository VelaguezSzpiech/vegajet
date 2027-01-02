#include "kfd_runtime.hpp"
#include "qwen4exp_model.hpp"
#include "spec_engine.hpp"

#include <algorithm>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

using namespace mi50;

namespace {

struct StageTimingsUs {
    double emb_ple_host = 0.0;
    double hc_ops       = 0.0;
    double hc_ar_norm   = 0.0;
    double hc_down      = 0.0;
    double hc_inject    = 0.0;
    double hc_up        = 0.0;
    double gdn_proj     = 0.0;
    double gdn_recur    = 0.0;
    double qsa_attn     = 0.0;
    double moe_router   = 0.0;
    double moe_top10    = 0.0;
    double moe_gu       = 0.0;
    double moe_shgu     = 0.0;
    double moe_down     = 0.0;
    double moe_experts  = 0.0;
    double allreduce    = 0.0;
    double vocab_head   = 0.0;
    double total        = 0.0;
};

struct Qwen4ExpRunner {
    KfdRuntime& rt;
    Qwen4ExpModel& model;
    uint32_t ar_epoch = 1;
    uint32_t hc_bar_gen = 0;
    uint32_t ar_wire_mode = 1; // 0=INT8 b=32 (2.7 KiB), 1=FP16 (5.1 KiB, default fastest), 2=FP32 (10.2 KiB)
    uint32_t ring_head = 0;    // 6-slot FP32 GDN/conv/PLE ring head (0..5)
    double   last_host_ple_us = 0.0;
    double   last_step_wall_us = 0.0;

    // Cached kernel pointers per GPU [2]
    struct Kernels {
        const LoadedKernel* memcpy_u32;
        const LoadedKernel* hc_init;
        const LoadedKernel* hc_norm;
        const LoadedKernel* hc_down_inj;
        const LoadedKernel* hc_up_mix;
        const LoadedKernel* hc_mix_fused;
        const LoadedKernel* hc_combine;
        const LoadedKernel* ple_consumer;
        const LoadedKernel* gemv_q6k;
        const LoadedKernel* gemv_q8_0;
        const LoadedKernel* gemv_q8_v4;
        const LoadedKernel* gemv_f32;
        const LoadedKernel* gdn_conv;
        const LoadedKernel* gdn_recur;
        const LoadedKernel* gdn_gate;
        const LoadedKernel* qsa_qk_rope;
        const LoadedKernel* qsa_attn_splitk;
        const LoadedKernel* qsa_attn_reduce;
        const LoadedKernel* qsa_idx_proj;
        const LoadedKernel* qsa_idx_pool;
        const LoadedKernel* qsa_idx_score;
        const LoadedKernel* qsa_idx_topk;
        const LoadedKernel* router_f16;
        const LoadedKernel* router_top10;
        const LoadedKernel* moe_gu_iq2s;
        const LoadedKernel* moe_gu_iq3xxs;
        const LoadedKernel* moe_gu_iq4xs;
        const LoadedKernel* sh_gu_q6k;
        const LoadedKernel* sh_gu_q8_0;
        const LoadedKernel* moe_down_iq4nl;
        const LoadedKernel* moe_down_q2_0;
        const LoadedKernel* allreduce_f32;
        const LoadedKernel* allreduce_nc;
        const LoadedKernel* allreduce_nc_rtt;
        const LoadedKernel* vocab_argmax;
        const LoadedKernel* vocab_argmax_q8;
        const LoadedKernel* gdn_super;
        const LoadedKernel* qsa_super;
        const LoadedKernel* moe_super[3][2]; // [0=IQ2_S, 1=IQ3_XXS, 2=IQ4_XS][0=IQ4_NL, 1=Q2_0]
        // Step 4: MTP Q4_0 Kernels
        const LoadedKernel* mtp_eh_norm_cat;
        const LoadedKernel* mtp_eh_proj_q4;
        const LoadedKernel* gemv_q4_0;
        const LoadedKernel* hc_up_mix_q4;
        const LoadedKernel* moe_gu_q4;
        const LoadedKernel* moe_down_q4;
        const LoadedKernel* mtp_attn_super;
        const LoadedKernel* mtp_moe_super;
        const LoadedKernel* mtp_hc_head_q4;
        // Step 4: Unified Weight-Reuse Batched M-Token + EVICT + WY/Neumann Kernels
        const LoadedKernel* hc_init_batch;
        const LoadedKernel* hc_mix_batch_fused;
        const LoadedKernel* gemm_q8_batch_m5;
        const LoadedKernel* gemm_q8_batch;
        const LoadedKernel* gemm_f32_batch;
        const LoadedKernel* ple_ring_batch;
        const LoadedKernel* gdn_conv_ring_batch;
        const LoadedKernel* gdn_recur_ring_batch;
        const LoadedKernel* gdn_conv_recur_gate_batch;
        const LoadedKernel* gdn_body_batch_super;
        const LoadedKernel* gdn_wy_neumann;
        const LoadedKernel* gdn_gate_batch;
        const LoadedKernel* qsa_qk_rope_batch;
        const LoadedKernel* qsa_attn_batch;
        const LoadedKernel* qsa_attn_batch_reduce;
        const LoadedKernel* qsa_body_batch_super;
        const LoadedKernel* router_f16_batch;
        const LoadedKernel* moe_top10_group_evict;
        const LoadedKernel* moe_gu_iq2s_grouped;
        const LoadedKernel* moe_gu_iq3xxs_grouped;
        const LoadedKernel* moe_gu_iq4xs_grouped;
        const LoadedKernel* sh_gu_q8_batch;
        const LoadedKernel* moe_down_iq4nl_grouped;
        const LoadedKernel* moe_down_vj_q4_grouped;
        const LoadedKernel* moe_down_q2_0_grouped;
        const LoadedKernel* allreduce_nc_batch;
        const LoadedKernel* vocab_argmax_batch;
        const LoadedKernel* vocab_argmax_q8_batch;
        // Phase 3: VegaJet Multi-Token Prefill Overhaul (M <= 64, LDS-tiled L2-cached!)
        const LoadedKernel* vj_gemm_q8_tiled;
        const LoadedKernel* vj_gemm_q8_tiled_64x32;
        const LoadedKernel* vj_gemm_q8_tiled_32x32x128_splitk;
        const LoadedKernel* vj_gemm_f16_tiled;
        const LoadedKernel* hc_ar_norm_prefill;
        const LoadedKernel* hc_down_reduce_q8;
        const LoadedKernel* hc_up_mix_prefill;
        const LoadedKernel* gdn_wy_prefill_super;
        const LoadedKernel* qsa_attn_prefill;
        const LoadedKernel* sh_gu_q8_prefill_tiled;
        const LoadedKernel* moe_top10_prefill;
        const LoadedKernel* moe_evict_group_prefill;
        const LoadedKernel* moe_gu_iq2s_prefill;
        const LoadedKernel* moe_gu_iq3xxs_prefill;
        const LoadedKernel* moe_gu_iq4xs_prefill;
        const LoadedKernel* moe_down_iq4nl_prefill;
        const LoadedKernel* moe_down_vj_q4_prefill;
    } k[2];

    // Zero-copy pinned host staging offsets inside rt.host_pinned_arena() (64 MiB; sized for kMaxBatch=64!)
    uint8_t* pin_host = nullptr;
    uint64_t pin_va   = 0;
    static constexpr size_t kEmbOff      = 0;               // [64, 2560] floats (640 KiB)
    static constexpr size_t kPleOff      = 1024 * 1024;     // [64, 2560] floats (640 KiB)
    static constexpr size_t kArgmaxOff0  = 2 * 1024 * 1024; // [64, 480] vals + [64, 480] ids
    static constexpr size_t kArgmaxOff1  = 3 * 1024 * 1024;
    static constexpr size_t kArgmaxIdOff = 256 * 1024;      // offset within kArgmaxOff0/1 to int32 ids
    static constexpr uint32_t kVocabBlocks = 480;

    Qwen4ExpRunner(KfdRuntime& r, Qwen4ExpModel& m) : rt(r), model(m) {
        pin_host = reinterpret_cast<uint8_t*>(rt.host_pinned_arena().host_ptr);
        pin_va   = rt.host_pinned_arena().va;
        for (size_t g = 0; g < 2; ++g) {
            auto get = [&](const char* name) {
                const auto* kp = rt.get_kernel(g, name);
                if (!kp) { std::fprintf(stderr, "FATAL: missing kernel %s on GPU %zu\n", name, g); std::abort(); }
                return kp;
            };
            k[g].memcpy_u32     = get("kfd_memcpy_u32");
            k[g].hc_init        = get("hc_init_streams_kernel");
            k[g].hc_norm        = get("hc_norm_kernel");
            k[g].hc_down_inj    = get("hc_down_inject_q8_planar");
            k[g].hc_up_mix      = get("hc_up_mix_kernel");
            k[g].hc_mix_fused   = get("hc_mix_fused_kernel");
            k[g].hc_combine     = get("hc_combine_kernel");
            k[g].ple_consumer   = get("ple_consumer_kernel");
            k[g].gemv_q6k       = get("gemv_q6k_dp4a_f32");
            k[g].gemv_q8_0      = get("gemv_q8_planar_dp4a_f32");
            k[g].gemv_q8_v4     = get("gemv_q8_128_v4_kernel");
            k[g].gemv_f32       = get("gemv_f32_f32");
            k[g].gdn_conv       = get("gdn_conv_silu_l2norm_kernel");
            k[g].gdn_recur      = get("gdn_recurrence_wave64_kernel");
            k[g].gdn_gate       = get("gdn_norm_sigmoid_gate_kernel");
            k[g].qsa_qk_rope    = get("qsa_qk_norm_rope_kv_kernel");
            k[g].qsa_attn_splitk= get("qsa_gqa_attn_splitk_kernel");
            k[g].qsa_attn_reduce= get("qsa_gqa_attn_reduce_kernel");
            k[g].qsa_idx_proj   = get("qsa_idx_proj_f16_kernel");
            k[g].qsa_idx_pool   = get("qsa_idx_pool_rope_kernel");
            k[g].qsa_idx_score  = get("qsa_idx_score_pools_kernel");
            k[g].qsa_idx_topk   = get("qsa_idx_topk512_kernel");
            k[g].router_f16     = get("moe_router_f16_kernel");
            k[g].router_top10   = get("moe_router_top10_kernel");
            k[g].moe_gu_iq2s    = get("moe_gate_up_swiglu_iq2s");
            k[g].moe_gu_iq3xxs  = get("moe_gate_up_swiglu_iq3xxs");
            k[g].moe_gu_iq4xs   = get("moe_gate_up_swiglu_iq4xs");
            k[g].sh_gu_q6k      = get("shared_gate_up_swiglu_q6k");
            k[g].sh_gu_q8_0     = get("shared_gate_up_swiglu_q8_planar");
            k[g].moe_down_iq4nl = get("moe_down_accum_iq4nl_q8");
            k[g].moe_down_q2_0  = get("moe_down_accum_q2_0_q8");
            k[g].allreduce_f32    = get("tp2_allreduce_f32_mailbox");
            k[g].allreduce_nc     = get("tp2_allreduce_nc_kernel");
            k[g].allreduce_nc_rtt = get("tp2_allreduce_nc_rtt_bench");
            k[g].vocab_argmax     = get("vocab_q6k_argmax_kernel");
            k[g].vocab_argmax_q8  = get("vj_vocab_q8_dp4a_argmax_kernel");
            k[g].gdn_super        = get("layer_gdn_super_kernel");
            k[g].qsa_super        = get("layer_qsa_super_kernel");
            k[g].moe_super[0][0]  = get("layer_moe_super_iq2s_iq4nl");
            k[g].moe_super[1][0]  = get("layer_moe_super_iq3xxs_iq4nl");
            k[g].moe_super[2][0]  = get("layer_moe_super_iq4xs_iq4nl");
            k[g].moe_super[0][1]  = get("layer_moe_super_iq2s_q2_0");
            k[g].moe_super[1][1]  = get("layer_moe_super_iq3xxs_q2_0");
            k[g].moe_super[2][1]  = get("layer_moe_super_iq4xs_q2_0");
            // MTP Q4_0
            k[g].mtp_eh_norm_cat  = get("mtp_eh_norm_cat_kernel");
            k[g].mtp_eh_proj_q4   = get("mtp_eh_proj_q4_0_kernel");
            k[g].gemv_q4_0        = get("gemv_q4_0_planar_dp4a");
            k[g].hc_up_mix_q4     = get("hc_up_mix_q4_0_kernel");
            k[g].moe_gu_q4        = get("moe_gate_up_swiglu_q4_0");
            k[g].moe_down_q4      = get("moe_down_accum_q4_0");
            k[g].mtp_attn_super   = get("mtp_attn_super_kernel");
            k[g].mtp_moe_super    = get("mtp_moe_super_kernel");
            k[g].mtp_hc_head_q4   = get("mtp_hc_head_q4_kernel");
            // Batched M-Token + EVICT + WY/Neumann
            k[g].hc_init_batch         = get("hc_init_batch_kernel");
            k[g].hc_mix_batch_fused    = get("hc_mix_batch_fused_kernel");
            k[g].gemm_q8_batch_m5      = get("gemm_q8_128_batch_m5");
            k[g].gemm_q8_batch         = get("gemm_q8_planar_dp4a_batch");
            k[g].gemm_f32_batch        = get("gemm_f32_batch");
            k[g].ple_ring_batch        = get("ple_consumer_ring_batch_kernel");
            k[g].gdn_conv_ring_batch   = get("gdn_conv_ring_batch_kernel");
            k[g].gdn_recur_ring_batch  = get("gdn_recur_ring_batch_kernel");
            k[g].gdn_conv_recur_gate_batch = get("gdn_conv_recur_gate_batch_kernel");
            k[g].gdn_body_batch_super  = get("gdn_body_batch_super_kernel");
            k[g].gdn_wy_neumann        = get("gdn_chunked_wy_neumann_kernel");
            k[g].gdn_gate_batch        = get("gdn_gate_batch_kernel");
            k[g].qsa_qk_rope_batch     = get("qsa_qk_rope_batch_kernel");
            k[g].qsa_attn_batch        = get("qsa_gqa_attn_batch_kernel");
            k[g].qsa_attn_batch_reduce = get("qsa_gqa_attn_batch_reduce_kernel");
            k[g].qsa_body_batch_super  = get("qsa_body_batch_super_kernel");
            k[g].router_f16_batch      = get("moe_router_f16_batch_kernel");
            k[g].moe_top10_group_evict = get("moe_top10_group_evict_kernel");
            k[g].moe_gu_iq2s_grouped   = get("moe_gu_iq2s_grouped_kernel");
            k[g].moe_gu_iq3xxs_grouped = get("moe_gu_iq3xxs_grouped_kernel");
            k[g].moe_gu_iq4xs_grouped  = get("moe_gu_iq4xs_grouped_kernel");
            k[g].sh_gu_q8_batch        = get("sh_gu_q8_batch_kernel");
            k[g].moe_down_iq4nl_grouped= get("moe_down_iq4nl_grouped_kernel");
            k[g].moe_down_vj_q4_grouped= get("moe_down_vj_q4_grouped_kernel");
            k[g].moe_down_q2_0_grouped = get("moe_down_q2_0_grouped_kernel");
            k[g].allreduce_nc_batch    = get("tp2_allreduce_nc_batch_kernel");
            k[g].vocab_argmax_batch    = get("vocab_q6k_argmax_batch_kernel");
            k[g].vocab_argmax_q8_batch = get("vj_vocab_q8_dp4a_argmax_batch_kernel");
            // Phase 3 Prefill Overhaul
            k[g].vj_gemm_q8_tiled                 = get("vj_gemm_q8_dp4a_tiled_kernel");
            k[g].vj_gemm_q8_tiled_64x32           = get("vj_gemm_q8_dp4a_tiled_64x32_kernel");
            k[g].vj_gemm_q8_tiled_32x32x128_splitk= get("vj_gemm_q8_dp4a_tiled_32x32x128_splitk_kernel");
            k[g].vj_gemm_f16_tiled                = get("vj_gemm_f16_fdot2_tiled_kernel");
            k[g].hc_ar_norm_prefill               = get("hc_ar_norm_prefill_kernel");
            k[g].hc_down_reduce_q8                = get("hc_down_reduce_q8_kernel");
            k[g].hc_up_mix_prefill                = get("hc_up_mix_prefill_kernel");
            k[g].gdn_wy_prefill_super             = get("gdn_wy_prefill_super_kernel");
            k[g].qsa_attn_prefill                 = get("qsa_gqa_attn_prefill_kernel");
            k[g].sh_gu_q8_prefill_tiled           = get("sh_gu_q8_prefill_tiled_kernel");
            k[g].moe_top10_prefill                = get("moe_top10_prefill_kernel");
            k[g].moe_evict_group_prefill          = get("moe_evict_group_prefill_kernel");
            k[g].moe_gu_iq2s_prefill              = get("moe_gu_iq2s_prefill_kernel");
            k[g].moe_gu_iq3xxs_prefill            = get("moe_gu_iq3xxs_prefill_kernel");
            k[g].moe_gu_iq4xs_prefill             = get("moe_gu_iq4xs_prefill_kernel");
            k[g].moe_down_iq4nl_prefill           = get("moe_down_iq4nl_prefill_kernel");
            k[g].moe_down_vj_q4_prefill           = get("moe_down_vj_q4_prefill_kernel");
        }
    }

    void sync_ring_to_slot0() {
        if (ring_head == 0u) return;
        const auto& S0 = model.state(0);
        const auto& S1 = model.state(1);
        constexpr uint64_t kStateFloats = 36ULL * 24ULL * 128ULL * 128ULL;
        constexpr uint64_t kConvFloats  = 36ULL * 3ULL * 5120ULL;
        constexpr uint64_t kPleFloats   = 9ULL * 10240ULL;
        const uint64_t rh = static_cast<uint64_t>(ring_head);
        gpu_copy_both(S0.gdn_state_va, S0.gdn_state_va + rh * kStateFloats * sizeof(float),
                      S1.gdn_state_va, S1.gdn_state_va + rh * kStateFloats * sizeof(float), kStateFloats, true);
        gpu_copy_both(S0.gdn_conv_va,  S0.gdn_conv_va  + rh * kConvFloats * sizeof(float),
                      S1.gdn_conv_va,  S1.gdn_conv_va  + rh * kConvFloats * sizeof(float), kConvFloats, false);
        gpu_copy_both(S0.ple_conv_va,  S0.ple_conv_va  + rh * kPleFloats * sizeof(float),
                      S1.ple_conv_va,  S1.ple_conv_va  + rh * kPleFloats * sizeof(float), kPleFloats, false);
        assert(rt.submit_batch(0)); assert(rt.submit_batch(1));
        assert(rt.wait_idle(0));    assert(rt.wait_idle(1));
        ring_head = 0u;
    }

    void reset_state() {
        // Keep ar_epoch strictly monotonic across resets (prevents any stale-epoch race in COHERENT-WC mailboxes!)
        if (ar_epoch == 1u) rt.reset_allreduce_mailboxes();
        hc_bar_gen = 0;
        ring_head = 0;
        std::vector<uint8_t> zeros(4 * 1024 * 1024, 0);
        auto zero_va = [&](size_t g, uint64_t va, size_t bytes) {
            size_t done = 0;
            while (done < bytes) {
                size_t ch = std::min(bytes - done, zeros.size());
                assert(rt.upload_to_vram(g, va + done, zeros.data(), ch));
                done += ch;
            }
        };
        for (size_t g = 0; g < 2; ++g) {
            const auto& S = model.state(g);
            zero_va(g, S.gdn_state_va, static_cast<size_t>(kGdnRingSlots) * 36ULL * 24ULL * 128ULL * 128ULL * sizeof(float));
            zero_va(g, S.gdn_conv_va,  static_cast<size_t>(kGdnRingSlots) * 36ULL * 3ULL * 5120ULL * sizeof(float));
            zero_va(g, S.ple_conv_va,  static_cast<size_t>(kGdnRingSlots) * 9ULL * 10240ULL * sizeof(float));
            zero_va(g, S.hc_bar_va,    128 * sizeof(uint32_t));
            zero_va(g, S.sh_gate_va,   static_cast<size_t>(kMaxBatch) * 4ULL * sizeof(float));
            zero_va(g, S.idx_k_raw_va, 12ULL * 4ULL * 128ULL * sizeof(float));
            zero_va(g, S.mtp_h_va,     static_cast<size_t>(kMaxBatch + 2u) * 10240ULL * sizeof(float));
            zero_va(g, S.moe_n_uniq_va, 16ULL * sizeof(uint32_t));
            zero_va(g, S.super_trace_va, 128ULL * 16ULL * sizeof(uint64_t));
        }
    }

    void reset_n_uniq_stats() {
        uint32_t z[16] = {};
        for (size_t g = 0; g < 2; ++g) {
            assert(rt.upload_to_vram(g, model.state(g).moe_n_uniq_va, z, sizeof(z)));
        }
    }

    // Dispatch helper: if sync_stage is true, submits immediately and accumulates wall-clock us!
    template <typename KA>
    void launch_both(const LoadedKernel* k0, const LoadedKernel* k1,
                     uint32_t gx, uint32_t gy, uint32_t gz,
                     uint32_t bx, uint32_t by, uint32_t bz,
                     const KA& ka0, const KA& ka1,
                     bool barrier, bool profile_sync, double* accum_us) {
        if (!profile_sync) {
            assert(rt.enqueue_kernel(0, *k0, gx, gy, gz, bx, by, bz, &ka0, sizeof(KA), barrier));
            assert(rt.enqueue_kernel(1, *k1, gx, gy, gz, bx, by, bz, &ka1, sizeof(KA), barrier));
        } else {
            auto t0 = std::chrono::steady_clock::now();
            assert(rt.enqueue_kernel(0, *k0, gx, gy, gz, bx, by, bz, &ka0, sizeof(KA), barrier));
            assert(rt.enqueue_kernel(1, *k1, gx, gy, gz, bx, by, bz, &ka1, sizeof(KA), barrier));
            assert(rt.submit_batch(0));
            assert(rt.submit_batch(1));
            assert(rt.wait_idle(0));
            assert(rt.wait_idle(1));
            auto t1 = std::chrono::steady_clock::now();
            if (accum_us) *accum_us += std::chrono::duration<double, std::micro>(t1 - t0).count();
        }
    }

    int32_t step_token(int32_t tok_id, uint32_t pos, int32_t prev1, int32_t prev2,
                       bool compute_logits, bool profile_sync = false, StageTimingsUs* tm = nullptr) {
        const auto& hp = model.hparams();
        auto t_start = std::chrono::steady_clock::now();

        // 1. Zero-copy host lookup of token_embd[2560] and Layer-1 PLE[2560] directly into pinned USERPTR
        model.lookup_token_embd_f32(tok_id, reinterpret_cast<float*>(pin_host + kEmbOff));
        model.lookup_ple_f32(tok_id, prev1, prev2, reinterpret_cast<float*>(pin_host + kPleOff));
        __atomic_thread_fence(__ATOMIC_RELEASE);

        last_host_ple_us = std::chrono::duration<double, std::micro>(
            std::chrono::steady_clock::now() - t_start).count();
        if (tm) {
            tm->emb_ple_host += last_host_ple_us;
        }

        const auto& S0 = model.state(0);
        const auto& S1 = model.state(1);

        // 2. hc_init: replicate emb_2560 across 4 streams -> res_hc[10240] and stage ple_2560 + ple_q8 -> VRAM
        {
            struct KA { uint64_t emb, ple_in, res, ple_vram, ple_q8, ple_d, tr; };
            launch_both(k[0].hc_init, k[1].hc_init, 10 * 256, 1, 1, 256, 1, 1,
                        KA{pin_va + kEmbOff, pin_va + kPleOff, S0.res_hc_va, S0.ple_emb_va, S0.ple_emb_q8_va, S0.ple_emb_d_va,
                           S0.super_trace_va + 96ULL * 16ULL * sizeof(uint64_t)},
                        KA{pin_va + kEmbOff, pin_va + kPleOff, S1.res_hc_va, S1.ple_emb_va, S1.ple_emb_q8_va, S1.ple_emb_d_va,
                           S1.super_trace_va + 96ULL * 16ULL * sizeof(uint64_t)},
                        true, profile_sync, tm ? &tm->hc_ops : nullptr);
        }

        auto do_hc_mix = [&](const GpuTensorRef& norm0, const GpuTensorRef& norm1,
                             const GpuTensorRef& down0, const GpuTensorRef& down1,
                             const GpuTensorRef& up0,   const GpuTensorRef& up1,
                             uint64_t inj0,  uint64_t inj1, bool fuse_ar, uint32_t ar_split3 = 0u,
                             uint64_t tr0 = 0ULL, uint64_t tr1 = 0ULL) {
            struct FusedHcKA {
                uint64_t res, gamma, xn, xq, xd, dqs, dds, ylo, winj, yinj, uqs, uds, m, mf16, mq8, md, ms8, bar;
                uint64_t ar_payload, ar_flags, ar_branch;
                float eps;
                uint32_t base_gen, ar_rank, ar_ep, ar_mode, ar_split3;
                uint64_t trace_slot;
            };
            uint32_t ep = 0u;
            if (fuse_ar) {
                ep = ar_epoch;
                ar_epoch += 1u;
            }
            uint32_t bg = hc_bar_gen;
            hc_bar_gen += 2u;
            launch_both(k[0].hc_mix_fused, k[1].hc_mix_fused, 360 * 256, 1, 1, 256, 1, 1,
                        FusedHcKA{S0.res_hc_va, norm0.va, S0.xn_va, S0.xn_q8_va, S0.xn_d_va,
                                  down0.va, down0.scale_va, S0.hc_lo_va, inj0, S0.hc_inject_va,
                                  up0.va, up0.scale_va, S0.mixed_va, S0.mixed_f16_va, S0.mixed_q8_va, S0.mixed_d_va, S0.mixed_sum8_va,
                                  S0.hc_bar_va, rt.mailbox_payload_gpu_va(), rt.mailbox_flags_gpu_va(), S0.branch_va,
                                  hp.rms_eps, bg, 0u, ep, ar_wire_mode, ar_split3, tr0},
                        FusedHcKA{S1.res_hc_va, norm1.va, S1.xn_va, S1.xn_q8_va, S1.xn_d_va,
                                  down1.va, down1.scale_va, S1.hc_lo_va, inj1, S1.hc_inject_va,
                                  up1.va, up1.scale_va, S1.mixed_va, S1.mixed_f16_va, S1.mixed_q8_va, S1.mixed_d_va, S1.mixed_sum8_va,
                                  S1.hc_bar_va, rt.mailbox_payload_gpu_va(), rt.mailbox_flags_gpu_va(), S1.branch_va,
                                  hp.rms_eps, bg, 1u, ep, ar_wire_mode, ar_split3, tr1},
                        true, profile_sync, tm ? &tm->hc_ops : nullptr);
        };

        // Lever 2 Split-MTYPE (MTYPE_NC HugePage/P2P + MTYPE_UC Flags + Ping-Pong Single-Barrier + INT8/FP16/FP32 Wire!)
        auto do_allreduce_combine = [&](uint32_t split3) {
            struct ArNcKA { uint64_t payload, flags, br, res, inj, tr; uint32_t n, rank, ep, mode, split3; };
            uint32_t ep = ar_epoch;
            ar_epoch += 1u; // Single ping-pong barrier per AllReduce!
            launch_both(k[0].allreduce_nc, k[1].allreduce_nc, 256, 1, 1, 256, 1, 1,
                        ArNcKA{rt.mailbox_payload_gpu_va(), rt.mailbox_flags_gpu_va(), S0.branch_va, S0.res_hc_va, S0.hc_inject_va,
                               S0.super_trace_va + 97ULL * 16ULL * sizeof(uint64_t),
                               2560u, 0u, ep, ar_wire_mode, split3},
                        ArNcKA{rt.mailbox_payload_gpu_va(), rt.mailbox_flags_gpu_va(), S1.branch_va, S1.res_hc_va, S1.hc_inject_va,
                               S1.super_trace_va + 97ULL * 16ULL * sizeof(uint64_t),
                               2560u, 1u, ep, ar_wire_mode, split3},
                        true, profile_sync, tm ? &tm->allreduce : nullptr);
        };

        // 3. All 48 Transformer Layers — 2 Persistent 240-WG 60-CU Super-Kernels per Layer!
        uint32_t prev_moe_split3 = 0u;
        for (uint32_t il = 0; il < hp.n_layer; ++il) {
            const auto& L0 = model.layer(0, il);
            const auto& L1 = model.layer(1, il);

            // Layer-1 PLE injection
            if (L0.is_ple) {
                struct Q8V4KA { uint64_t qs, ds, xq, xd, y; uint32_t rows, cols; };
                launch_both(k[0].gemv_q8_v4, k[1].gemv_q8_v4, 480 * 256, 1, 1, 256, 1, 1,
                            Q8V4KA{L0.ple_key.va, L0.ple_key.scale_va, S0.ple_emb_q8_va, S0.ple_emb_d_va, S0.ple_key_va, 10240u, 2560u},
                            Q8V4KA{L1.ple_key.va, L1.ple_key.scale_va, S1.ple_emb_q8_va, S1.ple_emb_d_va, S1.ple_key_va, 10240u, 2560u},
                            true, profile_sync, tm ? &tm->hc_ops : nullptr);
                launch_both(k[0].gemv_q8_v4, k[1].gemv_q8_v4, 320 * 256, 1, 1, 256, 1, 1,
                            Q8V4KA{L0.ple_value.va, L0.ple_value.scale_va, S0.ple_emb_q8_va, S0.ple_emb_d_va, S0.ple_val_va, 2560u, 2560u},
                            Q8V4KA{L1.ple_value.va, L1.ple_value.scale_va, S1.ple_emb_q8_va, S1.ple_emb_d_va, S1.ple_val_va, 2560u, 2560u},
                            false, profile_sync, tm ? &tm->hc_ops : nullptr);
                struct PleKA {
                    uint64_t res, pk, pv, nk, nq, nc, cw, ch;
                    float eps;
                };
                launch_both(k[0].ple_consumer, k[1].ple_consumer, 4 * 256, 1, 1, 256, 1, 1,
                            PleKA{S0.res_hc_va, S0.ple_key_va, S0.ple_val_va,
                                  L0.ple_norm_key.va, L0.ple_norm_query.va, L0.ple_norm_conv.va,
                                  L0.ple_conv1d.va, S0.ple_conv_va, hp.rms_eps},
                            PleKA{S1.res_hc_va, S1.ple_key_va, S1.ple_val_va,
                                  L1.ple_norm_key.va, L1.ple_norm_query.va, L1.ple_norm_conv.va,
                                  L1.ple_conv1d.va, S1.ple_conv_va, hp.rms_eps},
                            true, profile_sync, tm ? &tm->hc_ops : nullptr);
            }

            const bool fuse_prev_ffn_ar = (il >= 2u);
            const uint32_t seq_len      = pos + 1u;
            const bool use_sparse_qsa   = (!L0.is_recr) && (seq_len > 2048u) && (L0.idx_qk_proj.va != 0);

            if (L0.is_recr) {
                // === SUPER-KERNEL 1: [AR+Split3] + HC + GDN (7 launches -> 1 launch!) ===
                const int ridx = model.rec_layer_idx(il);
                uint32_t ep = 0u;
                if (fuse_prev_ffn_ar) { ep = ar_epoch; ar_epoch += 1u; }
                uint32_t bg = hc_bar_gen;
                hc_bar_gen += 7u;
                struct GdnSuperKA {
                    uint64_t L_va, S_va;
                    uint32_t bg, rk, ep, wm, sp3;
                };
                const uint32_t wm_tr = (ar_wire_mode & 0xFFu) | ((il * 2u) << 8);
                launch_both(k[0].gdn_super, k[1].gdn_super, 240 * 256, 1, 1, 256, 1, 1,
                            GdnSuperKA{S0.gdn_desc_va + static_cast<uint64_t>(ridx) * sizeof(LayerGdnDesc),
                                       S0.super_rt_desc_va, bg, 0u, ep, wm_tr, fuse_prev_ffn_ar ? prev_moe_split3 : 0u},
                            GdnSuperKA{S1.gdn_desc_va + static_cast<uint64_t>(ridx) * sizeof(LayerGdnDesc),
                                       S1.super_rt_desc_va, bg, 1u, ep, wm_tr, fuse_prev_ffn_ar ? prev_moe_split3 : 0u},
                            true, profile_sync, tm ? &tm->gdn_proj : nullptr);
            } else if (!use_sparse_qsa) {
                // === SUPER-KERNEL 2: [AR+Split3] + HC + QSA Dense (7 launches -> 1 launch!) ===
                const int aidx = model.attn_layer_idx(il);
                uint32_t ep = 0u;
                if (fuse_prev_ffn_ar) { ep = ar_epoch; ar_epoch += 1u; }
                uint32_t bg = hc_bar_gen;
                hc_bar_gen += (seq_len >= 128u) ? 7u : 6u;
                struct QsaSuperKA {
                    uint64_t L_va, S_va;
                    uint32_t pos, bg, rk, ep, wm, sp3;
                };
                const uint32_t wm_tr = (ar_wire_mode & 0xFFu) | ((il * 2u) << 8);
                launch_both(k[0].qsa_super, k[1].qsa_super, 240 * 256, 1, 1, 256, 1, 1,
                            QsaSuperKA{S0.qsa_desc_va + static_cast<uint64_t>(aidx) * sizeof(LayerQsaDesc),
                                       S0.super_rt_desc_va, pos, bg, 0u, ep, wm_tr, fuse_prev_ffn_ar ? prev_moe_split3 : 0u},
                            QsaSuperKA{S1.qsa_desc_va + static_cast<uint64_t>(aidx) * sizeof(LayerQsaDesc),
                                       S1.super_rt_desc_va, pos, bg, 1u, ep, wm_tr, fuse_prev_ffn_ar ? prev_moe_split3 : 0u},
                            true, profile_sync, tm ? &tm->qsa_attn : nullptr);
            } else {
                // Sparse QSA fallback (seq_len > 2048)
                do_hc_mix(L0.hc_attn_norm, L1.hc_attn_norm,
                          L0.hc_attn_down, L1.hc_attn_down,
                          L0.hc_attn_up,   L1.hc_attn_up,
                          L0.hc_attn_inject.va, L1.hc_attn_inject.va, fuse_prev_ffn_ar,
                          fuse_prev_ffn_ar ? prev_moe_split3 : 0u);
                const int aidx = model.attn_layer_idx(il);
                const uint64_t kv_off = static_cast<uint64_t>(aidx) * S0.max_ctx * 256ULL * sizeof(uint16_t);
                struct Q8V4KA { uint64_t qs, ds, xq, xd, y; uint32_t rows, cols; };
                launch_both(k[0].gemv_q8_v4, k[1].gemv_q8_v4, 480 * 256, 1, 1, 256, 1, 1,
                            Q8V4KA{L0.attn_qkv.va, L0.attn_qkv.scale_va, S0.mixed_q8_va, S0.mixed_d_va, S0.q_full_va, 6656u, 2560u},
                            Q8V4KA{L1.attn_qkv.va, L1.attn_qkv.scale_va, S1.mixed_q8_va, S1.mixed_d_va, S1.q_full_va, 6656u, 2560u},
                            true, profile_sync, tm ? &tm->qsa_attn : nullptr);
                const uint64_t k_raw_off  = static_cast<uint64_t>(aidx) * 4ULL * 128ULL * sizeof(float);
                const uint64_t k_pool_off = static_cast<uint64_t>(aidx) * (S0.max_ctx / 4ULL) * 128ULL * sizeof(uint16_t);
                struct IdxProjKA { uint64_t w, x, out; uint32_t rstart, nrows; };
                launch_both(k[0].qsa_idx_proj, k[1].qsa_idx_proj, (640u / 4u) * 256u, 1, 1, 256, 1, 1,
                            IdxProjKA{L0.idx_qk_proj.va, S0.mixed_f16_va, S0.idx_qk_buf_va, 0u, 640u},
                            IdxProjKA{L1.idx_qk_proj.va, S1.mixed_f16_va, S1.idx_qk_buf_va, 0u, 640u},
                            false, profile_sync, tm ? &tm->qsa_attn : nullptr);
                struct IdxPoolKA { uint64_t qk, kraw, kpool, qn, kn; uint32_t pos; float eps, theta; };
                launch_both(k[0].qsa_idx_pool, k[1].qsa_idx_pool, 5u * 128u, 1, 1, 128, 1, 1,
                            IdxPoolKA{S0.idx_qk_buf_va, S0.idx_k_raw_va + k_raw_off, S0.idx_k_pool_va + k_pool_off,
                                      L0.idx_q_norm.va, L0.idx_k_norm.va, pos, hp.rms_eps, hp.rope_theta},
                            IdxPoolKA{S1.idx_qk_buf_va, S1.idx_k_raw_va + k_raw_off, S1.idx_k_pool_va + k_pool_off,
                                      L1.idx_q_norm.va, L1.idx_k_norm.va, pos, hp.rms_eps, hp.rope_theta},
                            true, profile_sync, tm ? &tm->qsa_attn : nullptr);
                uint32_t n_pool = seq_len >> 2;
                struct IdxScoreKA { uint64_t q, kp, sc; uint32_t np; };
                launch_both(k[0].qsa_idx_score, k[1].qsa_idx_score, ((n_pool + 3u) / 4u) * 256u, 1, 1, 256, 1, 1,
                            IdxScoreKA{S0.idx_qk_buf_va, S0.idx_k_pool_va + k_pool_off, S0.idx_scores_va, n_pool},
                            IdxScoreKA{S1.idx_qk_buf_va, S1.idx_k_pool_va + k_pool_off, S1.idx_scores_va, n_pool},
                            true, profile_sync, tm ? &tm->qsa_attn : nullptr);
                struct IdxTopKA { uint64_t sc, sel; uint32_t np, sl; };
                launch_both(k[0].qsa_idx_topk, k[1].qsa_idx_topk, 256, 1, 1, 256, 1, 1,
                            IdxTopKA{S0.idx_scores_va, S0.idx_sel_toks_va, n_pool, seq_len},
                            IdxTopKA{S1.idx_scores_va, S1.idx_sel_toks_va, n_pool, seq_len},
                            true, profile_sync, tm ? &tm->qsa_attn : nullptr);
                uint32_t n_attn_toks = 2048u + (seq_len & 3u);
                struct RopeKA { uint64_t qf, kc, vc, qn, kn, kvk, kvv, pt; uint32_t pos; float eps, theta; };
                launch_both(k[0].qsa_qk_rope, k[1].qsa_qk_rope, 13 * 256, 1, 1, 256, 1, 1,
                            RopeKA{S0.q_full_va, S0.k_cur_va, S0.v_cur_va, L0.attn_q_norm.va, L0.attn_k_norm.va,
                                   S0.kv_k_va + kv_off, S0.kv_v_va + kv_off, S0.kv_page_tbl_va, pos, hp.rms_eps, hp.rope_theta},
                            RopeKA{S1.q_full_va, S1.k_cur_va, S1.v_cur_va, L1.attn_q_norm.va, L1.attn_k_norm.va,
                                   S1.kv_k_va + kv_off, S1.kv_v_va + kv_off, S1.kv_page_tbl_va, pos, hp.rms_eps, hp.rope_theta},
                            true, profile_sync, tm ? &tm->qsa_attn : nullptr);
                struct SplitAttnKA { uint64_t qf, kvk, kvv, pt, sel, sbuf, out, oq8, od, os8; uint32_t n_toks, n_splits; };
                launch_both(k[0].qsa_attn_splitk, k[1].qsa_attn_splitk, 12 * 256, 8u, 1, 256, 1, 1,
                            SplitAttnKA{S0.q_full_va, S0.kv_k_va + kv_off, S0.kv_v_va + kv_off, S0.kv_page_tbl_va,
                                        S0.idx_sel_toks_va, S0.qsa_splitk_va, S0.attn_out_va, S0.attn_out_q8_va, S0.attn_out_d_va, S0.attn_out_sum8_va, n_attn_toks, 8u},
                            SplitAttnKA{S1.q_full_va, S1.kv_k_va + kv_off, S1.kv_v_va + kv_off, S1.kv_page_tbl_va,
                                        S1.idx_sel_toks_va, S1.qsa_splitk_va, S1.attn_out_va, S1.attn_out_q8_va, S1.attn_out_d_va, S1.attn_out_sum8_va, n_attn_toks, 8u},
                            true, profile_sync, tm ? &tm->qsa_attn : nullptr);
                struct ReduceAttnKA { uint64_t qf, sbuf, out, oq8, od, os8; uint32_t n_splits; };
                launch_both(k[0].qsa_attn_reduce, k[1].qsa_attn_reduce, 12 * 256, 1, 1, 256, 1, 1,
                            ReduceAttnKA{S0.q_full_va, S0.qsa_splitk_va, S0.attn_out_va, S0.attn_out_q8_va, S0.attn_out_d_va, S0.attn_out_sum8_va, 8u},
                            ReduceAttnKA{S1.q_full_va, S1.qsa_splitk_va, S1.attn_out_va, S1.attn_out_q8_va, S1.attn_out_d_va, S1.attn_out_sum8_va, 8u},
                            true, profile_sync, tm ? &tm->qsa_attn : nullptr);
                launch_both(k[0].gemv_q8_v4, k[1].gemv_q8_v4, 320 * 256, 1, 1, 256, 1, 1,
                            Q8V4KA{L0.attn_output.va, L0.attn_output.scale_va, S0.attn_out_q8_va, S0.attn_out_d_va, S0.branch_va, 2560u, 3072u},
                            Q8V4KA{L1.attn_output.va, L1.attn_output.scale_va, S1.attn_out_q8_va, S1.attn_out_d_va, S1.branch_va, 2560u, 3072u},
                            true, profile_sync, tm ? &tm->qsa_attn : nullptr);
            }

            // === SUPER-KERNEL 3: Post-Attn AR + HC + Router + Top10||ShGU + MoE GU + 960-wave MoE Down (5 launches -> 1 launch!) ===
            {
                const int et = (L0.ffn_gate_exps.type == QwenQuantType::IQ2_S) ? 0
                             : ((L0.ffn_gate_exps.type == QwenQuantType::IQ3_XXS) ? 1 : 2);
                const int dt = (L0.ffn_down_exps.type == QwenQuantType::VJ_Q4_DOT8 ||
                                L0.ffn_down_exps.type == QwenQuantType::Q2_0) ? 1 : 0;
                uint32_t ep = ar_epoch;
                ar_epoch += 1u;
                uint32_t bg = hc_bar_gen;
                hc_bar_gen += 5u;
                struct MoeSuperKA {
                    uint64_t L_va, S_va;
                    uint32_t bg, rk, ep, wm;
                };
                const uint32_t wm_tr = (ar_wire_mode & 0xFFu) | ((il * 2u + 1u) << 8);
                launch_both(k[0].moe_super[et][dt], k[1].moe_super[et][dt], 240 * 256, 1, 1, 256, 1, 1,
                            MoeSuperKA{S0.moe_desc_va + static_cast<uint64_t>(il) * sizeof(LayerMoeDesc),
                                       S0.super_rt_desc_va, bg, 0u, ep, wm_tr},
                            MoeSuperKA{S1.moe_desc_va + static_cast<uint64_t>(il) * sizeof(LayerMoeDesc),
                                       S1.super_rt_desc_va, bg, 1u, ep, wm_tr},
                            true, profile_sync, tm ? &tm->moe_experts : nullptr);
                prev_moe_split3 = 1u; // Both IQ4_NL & VJ_Q4_DOT8 use 960-wave 3-way Split-E!
            }

            // Post-FFN AllReduce: standalone only for il==0 (before Layer-1 PLE) or il==47 when !compute_logits
            if (il == 0u || (il == hp.n_layer - 1u && !compute_logits)) {
                do_allreduce_combine(prev_moe_split3);
                prev_moe_split3 = 0u;
            }
            // Streaming doorbell ring right after Layer 0 so GPUs start immediately while CPU enqueues Layers 1..47!
            if (!profile_sync && il == 0u) {
                rt.ring_doorbell(0);
                rt.ring_doorbell(1);
            }
        }

        // 4. Output Head (only when logits/next token needed!)
        int32_t next_tok = -1;
        if (compute_logits) {
            do_hc_mix(model.hc_head_norm(0), model.hc_head_norm(1),
                      model.hc_head_down(0), model.hc_head_down(1),
                      model.hc_head_up(0),   model.hc_head_up(1),
                      0, 0, true, prev_moe_split3,
                      S0.super_trace_va + 101ULL * 16ULL * sizeof(uint64_t),
                      S1.super_trace_va + 101ULL * 16ULL * sizeof(uint64_t));

            uint32_t half_vocab = hp.n_vocab / 2u;
            const auto& ow0 = model.output_weight(0);
            const auto& ow1 = model.output_weight(1);
            if (ow0.type == QwenQuantType::Q8_0) {
                struct VocabQ8KA { uint64_t wq, wd, xq, xd, bv, bi, tr; uint32_t lr, cols, ro, vl, s16; };
                launch_both(k[0].vocab_argmax_q8, k[1].vocab_argmax_q8, kVocabBlocks * 256, 1, 1, 256, 1, 1,
                            VocabQ8KA{ow0.va, ow0.scale_va, S0.mixed_q8_va, S0.mixed_d_va,
                                      pin_va + kArgmaxOff0, pin_va + kArgmaxOff0 + kArgmaxIdOff,
                                      S0.super_trace_va + 102ULL * 16ULL * sizeof(uint64_t),
                                      half_vocab, hp.n_embd, 0u, hp.n_vocab_valid, 1u},
                            VocabQ8KA{ow1.va, ow1.scale_va, S1.mixed_q8_va, S1.mixed_d_va,
                                      pin_va + kArgmaxOff1, pin_va + kArgmaxOff1 + kArgmaxIdOff,
                                      S1.super_trace_va + 102ULL * 16ULL * sizeof(uint64_t),
                                      half_vocab, hp.n_embd, half_vocab, hp.n_vocab_valid, 1u},
                            true, profile_sync, tm ? &tm->vocab_head : nullptr);
            } else {
                struct VocabKA { uint64_t ql, qh, sc, d, xq, xd, xs8, bv, bi, tr; uint32_t local_rows, row_off, valid_lim; };
                launch_both(k[0].vocab_argmax, k[1].vocab_argmax, kVocabBlocks * 256, 1, 1, 256, 1, 1,
                            VocabKA{ow0.va, ow0.aux_va, ow0.scale_va, ow0.d_va,
                                    S0.mixed_q8_va, S0.mixed_d_va, S0.mixed_sum8_va,
                                    pin_va + kArgmaxOff0, pin_va + kArgmaxOff0 + kArgmaxIdOff,
                                    S0.super_trace_va + 102ULL * 16ULL * sizeof(uint64_t),
                                    half_vocab, 0u, hp.n_vocab_valid},
                            VocabKA{ow1.va, ow1.aux_va, ow1.scale_va, ow1.d_va,
                                    S1.mixed_q8_va, S1.mixed_d_va, S1.mixed_sum8_va,
                                    pin_va + kArgmaxOff1, pin_va + kArgmaxOff1 + kArgmaxIdOff,
                                    S1.super_trace_va + 102ULL * 16ULL * sizeof(uint64_t),
                                    half_vocab, half_vocab, hp.n_vocab_valid},
                            true, profile_sync, tm ? &tm->vocab_head : nullptr);
            }
        }

        // Submit the entire 48-layer AQL burst with ONE doorbell ring per GPU!
        if (!profile_sync) {
            assert(rt.submit_batch(0));
            assert(rt.submit_batch(1));
            assert(rt.wait_idle(0));
            assert(rt.wait_idle(1));
        }

        if (compute_logits) {
            __atomic_thread_fence(__ATOMIC_ACQUIRE);
            float best_v = -1e30f;
            int32_t best_id = 0;
            for (size_t g = 0; g < 2; ++g) {
                size_t off = (g == 0) ? kArgmaxOff0 : kArgmaxOff1;
                const float* vals  = reinterpret_cast<const float*>(pin_host + off);
                const int32_t* ids = reinterpret_cast<const int32_t*>(pin_host + off + kArgmaxIdOff);
                for (uint32_t i = 0; i < kVocabBlocks; ++i) {
                    if (ids[i] >= 0 && (vals[i] > best_v || (vals[i] == best_v && ids[i] < best_id))) {
                        best_v = vals[i];
                        best_id = ids[i];
                    }
                }
            }
            next_tok = best_id;
        }

        last_step_wall_us = std::chrono::duration<double, std::micro>(
            std::chrono::steady_clock::now() - t_start).count();
        if (tm) {
            tm->total += last_step_wall_us;
        }
        return next_tok;
    }

    // Copy n_u32 uint32s on both GPUs via kfd_memcpy_u32
    void gpu_copy_both(uint64_t dst0, uint64_t src0, uint64_t dst1, uint64_t src1, uint64_t n_u32, bool barrier = true) {
        struct CpyKA { uint64_t dst, src, n; };
        uint32_t gx = static_cast<uint32_t>(((n_u32 + 255ULL) / 256ULL) * 256ULL);
        launch_both(k[0].memcpy_u32, k[1].memcpy_u32, gx, 1, 1, 256, 1, 1,
                    CpyKA{dst0, src0, n_u32}, CpyKA{dst1, src1, n_u32}, barrier, false, nullptr);
    }

    // =========================================================================
    // Fast TP=2 Persistent 160-WG Q4_0 MTP Super-Kernel (ALL 19 non-vocab ops in ONE launch!)
    // Catchup = 1 launch/tok (batched single-submit!), Draft = 2 launches/tok (super + vocab_argmax)!
    // =========================================================================
    int32_t step_mtp(int32_t tok_id, uint32_t pos, uint64_t h_in_va0, uint64_t h_in_va1, bool compute_logits,
                     bool do_submit = true, uint32_t emb_slot = 0u) {
        assert(model.has_mtp());
        const auto& hp = model.hparams();
        const auto& S0 = model.state(0);
        const auto& S1 = model.state(1);
        const auto& M0 = model.mtp_layer(0);
        const auto& M1 = model.mtp_layer(1);

        const size_t emb_off = kEmbOff + static_cast<size_t>(emb_slot) * 2560ULL * sizeof(float);
        model.lookup_token_embd_f32(tok_id, reinterpret_cast<float*>(pin_host + emb_off));
        __atomic_thread_fence(__ATOMIC_RELEASE);

        const uint32_t ep1 = ar_epoch++;
        const uint32_t ep2 = ar_epoch++;
        const uint32_t bg1 = hc_bar_gen;
        hc_bar_gen += 10u;
        const uint32_t bg2 = hc_bar_gen;
        hc_bar_gen += 7u;

        struct MtpAttnKA {
            uint64_t desc, emb, h_in;
            uint32_t pos, rank, ep1, wire_mode, bg;
        };
        launch_both(k[0].mtp_attn_super, k[1].mtp_attn_super, 160 * 256, 1, 1, 256, 1, 1,
                    MtpAttnKA{M0.desc_va, pin_va + emb_off, h_in_va0, pos, 0u, ep1, ar_wire_mode, bg1},
                    MtpAttnKA{M1.desc_va, pin_va + emb_off, h_in_va1, pos, 1u, ep1, ar_wire_mode, bg1},
                    true, false, nullptr);

        struct MtpMoeKA {
            uint64_t desc;
            uint32_t rank, ep2, wire_mode, bg;
        };
        launch_both(k[0].mtp_moe_super, k[1].mtp_moe_super, 160 * 256, 1, 1, 256, 1, 1,
                    MtpMoeKA{M0.desc_va, 0u, ep2, ar_wire_mode, bg2},
                    MtpMoeKA{M1.desc_va, 1u, ep2, ar_wire_mode, bg2},
                    true, false, nullptr);

        // MTP Output Head HC + Vocab Head (TP=2 -> 1,680 GB/s across both GPUs!)
        int32_t draft_tok = -1;
        if (compute_logits) {
            const uint32_t bg3 = hc_bar_gen;
            hc_bar_gen += 2u;
            struct MtpHeadKA { uint64_t desc; uint32_t bg; };
            launch_both(k[0].mtp_hc_head_q4, k[1].mtp_hc_head_q4, 160 * 256, 1, 1, 256, 1, 1,
                        MtpHeadKA{M0.desc_va, bg3}, MtpHeadKA{M1.desc_va, bg3}, true, false, nullptr);
            uint32_t half_vocab = hp.n_vocab / 2u;
            const auto& ow0 = model.output_weight(0);
            const auto& ow1 = model.output_weight(1);
            if (ow0.type == QwenQuantType::Q8_0) {
                struct VocabQ8KA { uint64_t wq, wd, xq, xd, bv, bi, tr; uint32_t lr, cols, ro, vl, s16; };
                launch_both(k[0].vocab_argmax_q8, k[1].vocab_argmax_q8, kVocabBlocks * 256, 1, 1, 256, 1, 1,
                            VocabQ8KA{ow0.va, ow0.scale_va, S0.mixed_q8_va, S0.mixed_d_va,
                                      pin_va + kArgmaxOff0, pin_va + kArgmaxOff0 + kArgmaxIdOff, 0ULL,
                                      half_vocab, hp.n_embd, 0u, hp.n_vocab_valid, 1u},
                            VocabQ8KA{ow1.va, ow1.scale_va, S1.mixed_q8_va, S1.mixed_d_va,
                                      pin_va + kArgmaxOff1, pin_va + kArgmaxOff1 + kArgmaxIdOff, 0ULL,
                                      half_vocab, hp.n_embd, half_vocab, hp.n_vocab_valid, 1u},
                            true, false, nullptr);
            } else {
                struct VocabKA { uint64_t ql, qh, sc, d, xq, xd, xs8, bv, bi, tr; uint32_t local_rows, row_off, valid_lim; };
                launch_both(k[0].vocab_argmax, k[1].vocab_argmax, kVocabBlocks * 256, 1, 1, 256, 1, 1,
                            VocabKA{ow0.va, ow0.aux_va, ow0.scale_va, ow0.d_va,
                                    S0.mixed_q8_va, S0.mixed_d_va, S0.mixed_sum8_va,
                                    pin_va + kArgmaxOff0, pin_va + kArgmaxOff0 + kArgmaxIdOff, 0ULL,
                                    half_vocab, 0u, hp.n_vocab_valid},
                            VocabKA{ow1.va, ow1.aux_va, ow1.scale_va, ow1.d_va,
                                    S1.mixed_q8_va, S1.mixed_d_va, S1.mixed_sum8_va,
                                    pin_va + kArgmaxOff1, pin_va + kArgmaxOff1 + kArgmaxIdOff, 0ULL,
                                    half_vocab, half_vocab, hp.n_vocab_valid},
                            true, false, nullptr);
            }
        }

        if (do_submit || compute_logits) {
            assert(rt.submit_batch(0));
            assert(rt.submit_batch(1));
            assert(rt.wait_idle(0));
            assert(rt.wait_idle(1));
        }

        if (compute_logits) {
            __atomic_thread_fence(__ATOMIC_ACQUIRE);
            float best_v = -1e30f;
            int32_t best_id = 0;
            for (size_t g = 0; g < 2; ++g) {
                size_t off = (g == 0) ? kArgmaxOff0 : kArgmaxOff1;
                const float* vals  = reinterpret_cast<const float*>(pin_host + off);
                const int32_t* ids = reinterpret_cast<const int32_t*>(pin_host + off + kArgmaxIdOff);
                for (uint32_t i = 0; i < kVocabBlocks; ++i) {
                    if (ids[i] >= 0 && (vals[i] > best_v || (vals[i] == best_v && ids[i] < best_id))) {
                        best_v = vals[i];
                        best_id = ids[i];
                    }
                }
            }
            draft_tok = best_id;
        }
        return draft_tok;
    }

    // =========================================================================
    // Step 4: Unified Weight-Reuse Batched Target Forward Pass (1 <= M <= 16)
    // - Adapted 100% to Step 2+3 layouts: 128-bit Q8_0 dense, coalesced uint4 hc_up,
    //   Subwave-16 dwordx4 EVICT grouped IQ2_S/IQ3_XXS/IQ4_XS, dwordx4 EVICT IQ4_NL Down!
    // - Fused 120-WG hc_mix_batch_fused (Phase-0 AllReduce + HC Norm/Down/Up)!
    // - Updates 6-slot GDN/Conv/PLE rings from ring_head -> (ring_head + 1..M) % 6
    // =========================================================================
    void step_batch(const std::vector<int32_t>& toks, uint32_t pos_base,
                    const std::vector<int32_t>& history_before,
                    bool compute_logits, bool save_all_ring_slots, bool use_wy_gdn,
                    std::vector<int32_t>& out_preds,
                    bool profile_sync = false, StageTimingsUs* tm = nullptr,
                    bool last_token_only = false) {
        const uint32_t M = static_cast<uint32_t>(toks.size());
        assert(M >= 1u && M <= kMaxBatch);
        const bool is_prefill_tiled = (M >= 16u);
        const auto& hp = model.hparams();
        const auto& S0 = model.state(0);
        const auto& S1 = model.state(1);
        auto t_start = std::chrono::steady_clock::now();

        // 1. Host lookup of M token embeddings + M PLE embeddings into pinned USERPTR
        for (uint32_t m = 0; m < M; ++m) {
            int32_t prev1 = -1, prev2 = -1;
            if (m == 0) {
                prev1 = (history_before.size() >= 1) ? history_before[history_before.size() - 1] : -1;
                prev2 = (history_before.size() >= 2) ? history_before[history_before.size() - 2] : -1;
            } else if (m == 1) {
                prev1 = toks[0];
                prev2 = (history_before.size() >= 1) ? history_before[history_before.size() - 1] : -1;
            } else {
                prev1 = toks[m - 1];
                prev2 = toks[m - 2];
            }
            model.lookup_token_embd_f32(toks[m], reinterpret_cast<float*>(pin_host + kEmbOff) + m * 2560u);
            model.lookup_ple_f32(toks[m], prev1, prev2, reinterpret_cast<float*>(pin_host + kPleOff) + m * 2560u);
        }
        __atomic_thread_fence(__ATOMIC_RELEASE);
        if (tm) tm->emb_ple_host += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t_start).count();

        {
            struct HcInitBKA { uint64_t emb, ple_in, res, ple_v, ple_q8, ple_d; uint32_t M; };
            launch_both(k[0].hc_init_batch, k[1].hc_init_batch, 10 * 256, M, 1, 256, 1, 1,
                        HcInitBKA{pin_va + kEmbOff, pin_va + kPleOff, S0.res_hc_va, S0.ple_emb_va, S0.ple_emb_q8_va, S0.ple_emb_d_va, M},
                        HcInitBKA{pin_va + kEmbOff, pin_va + kPleOff, S1.res_hc_va, S1.ple_emb_va, S1.ple_emb_q8_va, S1.ple_emb_d_va, M},
                        true, profile_sync, tm ? &tm->hc_ops : nullptr);
        }

        auto do_hc_batch = [&](const GpuTensorRef& norm0, const GpuTensorRef& norm1,
                               const GpuTensorRef& down0, const GpuTensorRef& down1,
                               const GpuTensorRef& up0,   const GpuTensorRef& up1,
                               uint64_t inj0, uint64_t inj1, bool fuse_ar, uint32_t trace_slot, uint32_t ar_split3 = 0u) {
            uint32_t ep = 0u;
            if (fuse_ar) {
                ep = ar_epoch++;
            }
            if (is_prefill_tiled) {
                // Phase 3 Prefill HC: 1-Fence M-WG AR(+Split3)+float4 Combine+Norm+Inject -> Split-K=8 HC Down -> Reduce+Q8 -> 160-WG 1.0x HC Up!
                struct HcArNormKA {
                    uint64_t res, gamma, xn, xq, xd, winj, yinj, ar_payload, ar_flags, ar_branch, hc_bar;
                    float eps;
                    uint32_t M, ar_rank, ar_ep, ar_mode, ar_split3;
                };
                launch_both(k[0].hc_ar_norm_prefill, k[1].hc_ar_norm_prefill, M * 256u, 1, 1, 256, 1, 1,
                            HcArNormKA{S0.res_hc_va, norm0.va, S0.xn_va, S0.xn_q8_va, S0.xn_d_va, inj0, S0.hc_inject_va,
                                       rt.mailbox_payload_gpu_va(), rt.mailbox_flags_gpu_va(), S0.branch_va, S0.hc_bar_va,
                                       hp.rms_eps, M, 0u, ep, ar_wire_mode, ar_split3},
                            HcArNormKA{S1.res_hc_va, norm1.va, S1.xn_va, S1.xn_q8_va, S1.xn_d_va, inj1, S1.hc_inject_va,
                                       rt.mailbox_payload_gpu_va(), rt.mailbox_flags_gpu_va(), S1.branch_va, S1.hc_bar_va,
                                       hp.rms_eps, M, 1u, ep, ar_wire_mode, ar_split3},
                            true, profile_sync, tm ? &tm->hc_ar_norm : nullptr);

                constexpr uint32_t kHcSplitK = 8u;
                struct HcDownSplitKA { uint64_t wq, wd, xq, xd, y; uint32_t N, K, M, s16, split_k; float sc; };
                launch_both(k[0].vj_gemm_q8_tiled_32x32x128_splitk, k[1].vj_gemm_q8_tiled_32x32x128_splitk,
                            (320u / 32u) * 256u, (M + 31u) / 32u, kHcSplitK, 256, 1, 1,
                            HcDownSplitKA{down0.va, down0.scale_va, S0.xn_q8_va, S0.xn_d_va, S0.hc_lo_va, 320u, 10240u, M, 1u, kHcSplitK, 0.25f},
                            HcDownSplitKA{down1.va, down1.scale_va, S1.xn_q8_va, S1.xn_d_va, S1.hc_lo_va, 320u, 10240u, M, 1u, kHcSplitK, 0.25f},
                            true, profile_sync, tm ? &tm->hc_down : nullptr);

                const uint64_t lo_q8_off = 8ULL * kMaxBatch * 320ULL * sizeof(float);
                const uint64_t lo_d_off  = lo_q8_off + static_cast<uint64_t>(kMaxBatch) * 320ULL;
                struct HcRedQ8KA { uint64_t y_sp, q8, d; uint32_t M, sk; };
                launch_both(k[0].hc_down_reduce_q8, k[1].hc_down_reduce_q8, M * 256u, 1, 1, 256, 1, 1,
                            HcRedQ8KA{S0.hc_lo_va, S0.hc_lo_va + lo_q8_off, S0.hc_lo_va + lo_d_off, M, kHcSplitK},
                            HcRedQ8KA{S1.hc_lo_va, S1.hc_lo_va + lo_q8_off, S1.hc_lo_va + lo_d_off, M, kHcSplitK},
                            true, profile_sync, tm ? &tm->hc_down : nullptr);

                struct HcUpPrefKA { uint64_t xn, loq, lod, uqs, uds, m, mf16, mq8, md, ms8; uint32_t M; };
                launch_both(k[0].hc_up_mix_prefill, k[1].hc_up_mix_prefill, ((M + 31u) / 32u) * 256u, 160u, 1, 256, 1, 1,
                            HcUpPrefKA{S0.xn_va, S0.hc_lo_va + lo_q8_off, S0.hc_lo_va + lo_d_off, up0.va, up0.scale_va,
                                       S0.mixed_va, S0.mixed_f16_va, S0.mixed_q8_va, S0.mixed_d_va, 0ULL, M},
                            HcUpPrefKA{S1.xn_va, S1.hc_lo_va + lo_q8_off, S1.hc_lo_va + lo_d_off, up1.va, up1.scale_va,
                                       S1.mixed_va, S1.mixed_f16_va, S1.mixed_q8_va, S1.mixed_d_va, 0ULL, M},
                            true, profile_sync, tm ? &tm->hc_up : nullptr);
                return;
            }

            struct HcBatchFusedKA {
                uint64_t res, gamma, xn, xq, xd, dqs, dds, ylo, winj, yinj, uqs, uds, m, mf16, mq8, md, ms8, bar;
                uint64_t ar_payload, ar_flags, ar_branch;
                float eps;
                uint32_t M, base_gen, ar_rank, ar_ep, ar_mode, ar_split3;
                uint64_t trace_buf;
                uint32_t trace_slot;
            };
            uint32_t bg = hc_bar_gen;
            hc_bar_gen += 2u;
            uint64_t tb0 = (M == 5u && !profile_sync) ? S0.super_trace_va : 0ULL;
            uint64_t tb1 = (M == 5u && !profile_sync) ? S1.super_trace_va : 0ULL;
            launch_both(k[0].hc_mix_batch_fused, k[1].hc_mix_batch_fused, 164 * 256, 1, 1, 256, 1, 1,
                        HcBatchFusedKA{S0.res_hc_va, norm0.va, S0.xn_va, S0.xn_q8_va, S0.xn_d_va,
                                       down0.va, down0.scale_va, S0.hc_lo_va, inj0, S0.hc_inject_va,
                                       up0.va, up0.scale_va, S0.mixed_va, S0.mixed_f16_va, S0.mixed_q8_va, S0.mixed_d_va, S0.mixed_sum8_va,
                                       S0.hc_bar_va, rt.mailbox_payload_gpu_va(), rt.mailbox_flags_gpu_va(), S0.branch_va,
                                       hp.rms_eps, M, bg, 0u, ep, ar_wire_mode, ar_split3, tb0, trace_slot},
                        HcBatchFusedKA{S1.res_hc_va, norm1.va, S1.xn_va, S1.xn_q8_va, S1.xn_d_va,
                                       down1.va, down1.scale_va, S1.hc_lo_va, inj1, S1.hc_inject_va,
                                       up1.va, up1.scale_va, S1.mixed_va, S1.mixed_f16_va, S1.mixed_q8_va, S1.mixed_d_va, S1.mixed_sum8_va,
                                       S1.hc_bar_va, rt.mailbox_payload_gpu_va(), rt.mailbox_flags_gpu_va(), S1.branch_va,
                                       hp.rms_eps, M, bg, 1u, ep, ar_wire_mode, ar_split3, tb1, trace_slot},
                        true, profile_sync, tm ? &tm->hc_ops : nullptr);
        };

        auto do_ar_batch = [&](uint32_t split3 = 0u) {
            struct ArBKA { uint64_t payload, flags, br, res, inj; uint32_t M, rank, ep, mode, split3; };
            uint32_t ep = ar_epoch++;
            launch_both(k[0].allreduce_nc_batch, k[1].allreduce_nc_batch, 256, 1, 1, 256, 1, 1,
                        ArBKA{rt.mailbox_payload_gpu_va(), rt.mailbox_flags_gpu_va(), S0.branch_va, S0.res_hc_va, S0.hc_inject_va, M, 0u, ep, ar_wire_mode, split3},
                        ArBKA{rt.mailbox_payload_gpu_va(), rt.mailbox_flags_gpu_va(), S1.branch_va, S1.res_hc_va, S1.hc_inject_va, M, 1u, ep, ar_wire_mode, split3},
                        true, profile_sync, tm ? &tm->allreduce : nullptr);
        };

        auto launch_q8_batch = [&](const GpuTensorRef& w0, const GpuTensorRef& w1,
                                   uint64_t xq0, uint64_t xd0, uint64_t y0,
                                   uint64_t xq1, uint64_t xd1, uint64_t y1,
                                   uint32_t rows, uint32_t cols, bool barrier, double* accum_us) {
            if (is_prefill_tiled) {
                struct Q8TiledKA { uint64_t wq, wd, xq, xd, y; uint32_t N, K, M, s16; };
                launch_both(k[0].vj_gemm_q8_tiled_64x32, k[1].vj_gemm_q8_tiled_64x32,
                            ((M + 31u) / 32u) * 256u, (rows + 63u) / 64u, 1, 256, 1, 1,
                            Q8TiledKA{w0.va, w0.scale_va, xq0, xd0, y0, rows, cols, M, 1u},
                            Q8TiledKA{w1.va, w1.scale_va, xq1, xd1, y1, rows, cols, M, 1u},
                            barrier, profile_sync, accum_us);
            } else if (M == 5u) {
                struct Q8M5KA { uint64_t qs, ds, xq, xd, y; uint32_t rows, cols; };
                uint32_t wgs = std::min<uint32_t>(480u, rows / 8u);
                launch_both(k[0].gemm_q8_batch_m5, k[1].gemm_q8_batch_m5, wgs * 256u, 1, 1, 256, 1, 1,
                            Q8M5KA{w0.va, w0.scale_va, xq0, xd0, y0, rows, cols},
                            Q8M5KA{w1.va, w1.scale_va, xq1, xd1, y1, rows, cols},
                            barrier, profile_sync, accum_us);
            } else {
                struct Q8BKA { uint64_t qs, ds, xq, xd, y; uint32_t rows, cols, M; };
                launch_both(k[0].gemm_q8_batch, k[1].gemm_q8_batch, (rows / 4u) * 256u, 1, 1, 256, 1, 1,
                            Q8BKA{w0.va, w0.scale_va, xq0, xd0, y0, rows, cols, M},
                            Q8BKA{w1.va, w1.scale_va, xq1, xd1, y1, rows, cols, M},
                            barrier, profile_sync, accum_us);
            }
        };

        uint32_t prev_moe_split3 = 0u;
        for (uint32_t il = 0; il < hp.n_layer; ++il) {
            const auto& L0 = model.layer(0, il);
            const auto& L1 = model.layer(1, il);

            if (L0.is_ple) {
                launch_q8_batch(L0.ple_key, L1.ple_key, S0.ple_emb_q8_va, S0.ple_emb_d_va, S0.ple_key_va,
                                S1.ple_emb_q8_va, S1.ple_emb_d_va, S1.ple_key_va, 10240u, 2560u, true, tm ? &tm->hc_ops : nullptr);
                launch_q8_batch(L0.ple_value, L1.ple_value, S0.ple_emb_q8_va, S0.ple_emb_d_va, S0.ple_val_va,
                                S1.ple_emb_q8_va, S1.ple_emb_d_va, S1.ple_val_va, 2560u, 2560u, false, tm ? &tm->hc_ops : nullptr);
                struct PleRingKA { uint64_t res, pk, pv, nk, nq, nc, cw, cring; uint32_t rh, M, wall; float eps; };
                launch_both(k[0].ple_ring_batch, k[1].ple_ring_batch, 4 * 256, 1, 1, 256, 1, 1,
                            PleRingKA{S0.res_hc_va, S0.ple_key_va, S0.ple_val_va, L0.ple_norm_key.va, L0.ple_norm_query.va,
                                      L0.ple_norm_conv.va, L0.ple_conv1d.va, S0.ple_conv_va, ring_head, M, save_all_ring_slots ? 1u : 0u, hp.rms_eps},
                            PleRingKA{S1.res_hc_va, S1.ple_key_va, S1.ple_val_va, L1.ple_norm_key.va, L1.ple_norm_query.va,
                                      L1.ple_norm_conv.va, L1.ple_conv1d.va, S1.ple_conv_va, ring_head, M, save_all_ring_slots ? 1u : 0u, hp.rms_eps},
                            true, profile_sync, tm ? &tm->hc_ops : nullptr);
            }

            // Pre-Attn HC (fuses previous layer's post-FFN AllReduce + split3 sum for il >= 2!)
            do_hc_batch(L0.hc_attn_norm, L1.hc_attn_norm, L0.hc_attn_down, L1.hc_attn_down,
                        L0.hc_attn_up, L1.hc_attn_up, L0.hc_attn_inject.va, L1.hc_attn_inject.va, il >= 2u, il * 2u,
                        (il >= 2u) ? prev_moe_split3 : 0u);

            if (L0.is_recr) {
                const uint32_t ridx = static_cast<uint32_t>(model.rec_layer_idx(il));
                if (use_wy_gdn && !save_all_ring_slots && M > 1u) {
                    // Phase 3: 1-Launch 192-WG Persistent 6-in-1 Fused Chunked WY/Neumann GDN Super-Kernel!
                    // Collapses attn_qkvz + ssm_ab + gdn_conv + Chunked WY/Neumann (C=16) + gdn_gate + ssm_out -> 1 launch!
                    struct GdnWySuperKA {
                        uint64_t qkvz_qs, qkvz_ds, ssm_ab, mq8, md, mf32, qkv, ab;
                        uint64_t cwq, cwk, cwv, cring, qkn, sa, dt, sring, out, nw, oq8, od, os8;
                        uint64_t out_qs, out_ds, br, bar, wy_scr, trace_out;
                        uint32_t ridx, rh, M, bg;
                        float eps;
                    };
                    uint32_t bg = hc_bar_gen;
                    hc_bar_gen += 5u;
                    uint64_t tr0 = profile_sync ? (S0.super_trace_va + static_cast<uint64_t>(ridx) * 8ULL * sizeof(uint64_t)) : 0ULL;
                    uint64_t tr1 = profile_sync ? (S1.super_trace_va + static_cast<uint64_t>(ridx) * 8ULL * sizeof(uint64_t)) : 0ULL;
                    launch_both(k[0].gdn_wy_prefill_super, k[1].gdn_wy_prefill_super, 192 * 256, 1, 1, 256, 1, 1,
                                GdnWySuperKA{L0.attn_qkvz.va, L0.attn_qkvz.scale_va, L0.ssm_ab.va,
                                             S0.mixed_q8_va, S0.mixed_d_va, S0.mixed_va, S0.qkv_local_va, S0.alpha_va,
                                             L0.ssm_conv1d_q.va, L0.ssm_conv1d_k.va, L0.ssm_conv1d_v.va, S0.gdn_conv_va, S0.qk_norm_va,
                                             L0.ssm_a.va, L0.ssm_dt_bias.va, S0.gdn_state_va, S0.gdn_out_va, L0.ssm_norm.va,
                                             S0.gdn_out_q8_va, S0.gdn_out_d_va, S0.gdn_out_sum8_va,
                                             L0.ssm_out.va, L0.ssm_out.scale_va, S0.branch_va, S0.hc_bar_va, S0.qsa_splitk_va, tr0,
                                             ridx, ring_head, M, bg, hp.rms_eps},
                                GdnWySuperKA{L1.attn_qkvz.va, L1.attn_qkvz.scale_va, L1.ssm_ab.va,
                                             S1.mixed_q8_va, S1.mixed_d_va, S1.mixed_va, S1.qkv_local_va, S1.alpha_va,
                                             L1.ssm_conv1d_q.va, L1.ssm_conv1d_k.va, L1.ssm_conv1d_v.va, S1.gdn_conv_va, S1.qk_norm_va,
                                             L1.ssm_a.va, L1.ssm_dt_bias.va, S1.gdn_state_va, S1.gdn_out_va, L1.ssm_norm.va,
                                             S1.gdn_out_q8_va, S1.gdn_out_d_va, S1.gdn_out_sum8_va,
                                             L1.ssm_out.va, L1.ssm_out.scale_va, S1.branch_va, S1.hc_bar_va, S1.qsa_splitk_va, tr1,
                                             ridx, ring_head, M, bg, hp.rms_eps},
                                true, profile_sync, tm ? &tm->gdn_proj : nullptr);
                } else {
                    // PASS 2B: 192-WG 768-Wave Persistent GDN Body Super-Kernel (6 launches -> 1 launch = -144 launches/verify!)
                    struct GdnBodyKA {
                        uint64_t qkvz_qs, qkvz_ds, ssm_ab, mq8, md, mf32, qkv, ab;
                        uint64_t cwq, cwk, cwv, cring, qkn, sa, dt, sring, out, nw, oq8, od, os8;
                        uint64_t out_qs, out_ds, br, bar;
                        uint32_t ridx, rh, M, wall, bg;
                        float eps;
                    };
                    uint32_t bg = hc_bar_gen;
                    hc_bar_gen += 4u;
                    launch_both(k[0].gdn_body_batch_super, k[1].gdn_body_batch_super, 192 * 256, 1, 1, 256, 1, 1,
                                GdnBodyKA{L0.attn_qkvz.va, L0.attn_qkvz.scale_va, L0.ssm_ab.va,
                                          S0.mixed_q8_va, S0.mixed_d_va, S0.mixed_va, S0.qkv_local_va, S0.alpha_va,
                                          L0.ssm_conv1d_q.va, L0.ssm_conv1d_k.va, L0.ssm_conv1d_v.va, S0.gdn_conv_va, S0.qk_norm_va,
                                          L0.ssm_a.va, L0.ssm_dt_bias.va, S0.gdn_state_va, S0.gdn_out_va, L0.ssm_norm.va,
                                          S0.gdn_out_q8_va, S0.gdn_out_d_va, S0.gdn_out_sum8_va,
                                          L0.ssm_out.va, L0.ssm_out.scale_va, S0.branch_va, S0.hc_bar_va,
                                          ridx, ring_head, M, save_all_ring_slots ? 1u : 0u, bg, hp.rms_eps},
                                GdnBodyKA{L1.attn_qkvz.va, L1.attn_qkvz.scale_va, L1.ssm_ab.va,
                                          S1.mixed_q8_va, S1.mixed_d_va, S1.mixed_va, S1.qkv_local_va, S1.alpha_va,
                                          L1.ssm_conv1d_q.va, L1.ssm_conv1d_k.va, L1.ssm_conv1d_v.va, S1.gdn_conv_va, S1.qk_norm_va,
                                          L1.ssm_a.va, L1.ssm_dt_bias.va, S1.gdn_state_va, S1.gdn_out_va, L1.ssm_norm.va,
                                          S1.gdn_out_q8_va, S1.gdn_out_d_va, S1.gdn_out_sum8_va,
                                          L1.ssm_out.va, L1.ssm_out.scale_va, S1.branch_va, S1.hc_bar_va,
                                          ridx, ring_head, M, save_all_ring_slots ? 1u : 0u, bg, hp.rms_eps},
                                true, profile_sync, tm ? &tm->gdn_proj : nullptr);
                }
            } else {
                const int aidx = model.attn_layer_idx(il);
                const uint64_t kv_off = static_cast<uint64_t>(aidx) * S0.max_ctx * 256ULL * sizeof(uint16_t);
                if (is_prefill_tiled) {
                    // Phase 3 Prefill QSA: LDS-tiled QKV -> RoPE+KV -> FlashAttention-2 Tiled Causal GQA -> LDS-tiled Out!
                    launch_q8_batch(L0.attn_qkv, L1.attn_qkv, S0.mixed_q8_va, S0.mixed_d_va, S0.q_full_va,
                                    S1.mixed_q8_va, S1.mixed_d_va, S1.q_full_va, 6656u, 2560u, true, tm ? &tm->qsa_attn : nullptr);
                    struct QsaRopeBKA { uint64_t qf, qn, kn, kvk, kvv, pt; uint32_t pb, M; float eps, theta; };
                    launch_both(k[0].qsa_qk_rope_batch, k[1].qsa_qk_rope_batch, 13 * 256, M, 1, 256, 1, 1,
                                QsaRopeBKA{S0.q_full_va, L0.attn_q_norm.va, L0.attn_k_norm.va, S0.kv_k_va + kv_off, S0.kv_v_va + kv_off, S0.kv_page_tbl_va, pos_base, M, hp.rms_eps, hp.rope_theta},
                                QsaRopeBKA{S1.q_full_va, L1.attn_q_norm.va, L1.attn_k_norm.va, S1.kv_k_va + kv_off, S1.kv_v_va + kv_off, S1.kv_page_tbl_va, pos_base, M, hp.rms_eps, hp.rope_theta},
                                true, profile_sync, tm ? &tm->qsa_attn : nullptr);
                    struct QsaPrefAttnKA { uint64_t qf, kvk, kvv, pt, out, oq8, od, os8; uint32_t pb, M; };
                    launch_both(k[0].qsa_attn_prefill, k[1].qsa_attn_prefill, 12 * 256, (M + 3u) / 4u, 1, 256, 1, 1,
                                QsaPrefAttnKA{S0.q_full_va, S0.kv_k_va + kv_off, S0.kv_v_va + kv_off, S0.kv_page_tbl_va, S0.attn_out_va, S0.attn_out_q8_va, S0.attn_out_d_va, S0.attn_out_sum8_va, pos_base, M},
                                QsaPrefAttnKA{S1.q_full_va, S1.kv_k_va + kv_off, S1.kv_v_va + kv_off, S1.kv_page_tbl_va, S1.attn_out_va, S1.attn_out_q8_va, S1.attn_out_d_va, S1.attn_out_sum8_va, pos_base, M},
                                true, profile_sync, tm ? &tm->qsa_attn : nullptr);
                    launch_q8_batch(L0.attn_output, L1.attn_output, S0.attn_out_q8_va, S0.attn_out_d_va, S0.branch_va,
                                    S1.attn_out_q8_va, S1.attn_out_d_va, S1.branch_va, 2560u, 3072u, true, tm ? &tm->qsa_attn : nullptr);
                } else {
                    // PASS 2B: 192-WG 768-Wave Persistent QSA Body Super-Kernel (5 launches -> 1 launch = -48 launches/verify!)
                    struct QsaBodyKA {
                        uint64_t qkv_qs, qkv_ds, mq8, md, qf, qn, kn, kvk, kvv, pt, sbuf;
                        uint64_t out, oq8, od, os8, out_qs, out_ds, br, bar;
                        uint32_t pb, M, bg;
                        float eps, theta;
                    };
                    uint32_t bg = hc_bar_gen;
                    hc_bar_gen += 4u;
                    launch_both(k[0].qsa_body_batch_super, k[1].qsa_body_batch_super, 192 * 256, 1, 1, 256, 1, 1,
                                QsaBodyKA{L0.attn_qkv.va, L0.attn_qkv.scale_va, S0.mixed_q8_va, S0.mixed_d_va, S0.q_full_va,
                                          L0.attn_q_norm.va, L0.attn_k_norm.va, S0.kv_k_va + kv_off, S0.kv_v_va + kv_off,
                                          S0.kv_page_tbl_va, S0.qsa_splitk_va, S0.attn_out_va, S0.attn_out_q8_va, S0.attn_out_d_va, S0.attn_out_sum8_va,
                                          L0.attn_output.va, L0.attn_output.scale_va, S0.branch_va, S0.hc_bar_va,
                                          pos_base, M, bg, hp.rms_eps, hp.rope_theta},
                                QsaBodyKA{L1.attn_qkv.va, L1.attn_qkv.scale_va, S1.mixed_q8_va, S1.mixed_d_va, S1.q_full_va,
                                          L1.attn_q_norm.va, L1.attn_k_norm.va, S1.kv_k_va + kv_off, S1.kv_v_va + kv_off,
                                          S1.kv_page_tbl_va, S1.qsa_splitk_va, S1.attn_out_va, S1.attn_out_q8_va, S1.attn_out_d_va, S1.attn_out_sum8_va,
                                          L1.attn_output.va, L1.attn_output.scale_va, S1.branch_va, S1.hc_bar_va,
                                          pos_base, M, bg, hp.rms_eps, hp.rope_theta},
                                true, profile_sync, tm ? &tm->qsa_attn : nullptr);
                }
            }

            // Pre-FFN HC (fuses post-Attn AllReduce into Phase 0!)
            do_hc_batch(L0.hc_ffn_norm, L1.hc_ffn_norm, L0.hc_ffn_down, L1.hc_ffn_down,
                        L0.hc_ffn_up, L1.hc_ffn_up, L0.hc_ffn_inject.va, L1.hc_ffn_inject.va, true, il * 2u + 1u);

            if (is_prefill_tiled) {
                // Phase 3 Prefill MoE: L2-cached Tiled Router || Tiled ShGU+Q8 -> Top10+EVICT -> Persistent 480-WG MoE GU -> 4-Way Split-E LDS MoE Down!
                struct RtrTiledKA { uint64_t wf, xf, y, shg; uint32_t N, K, M; };
                launch_both(k[0].vj_gemm_f16_tiled, k[1].vj_gemm_f16_tiled,
                            ((513u + 15u) / 16u) * 256u, (M + 31u) / 32u, 1, 256, 1, 1,
                            RtrTiledKA{L0.ffn_gate_inp.va, S0.mixed_f16_va, S0.router_logits_va, S0.sh_gate_va, 513u, 2560u, M},
                            RtrTiledKA{L1.ffn_gate_inp.va, S1.mixed_f16_va, S1.router_logits_va, S1.sh_gate_va, 513u, 2560u, M},
                            true, profile_sync, tm ? &tm->moe_router : nullptr);

                struct ShGuTiledKA { uint64_t wgq, wgd, wuq, wud, xq, xd, out, oq8, od; uint32_t N, K, M; };
                launch_both(k[0].sh_gu_q8_prefill_tiled, k[1].sh_gu_q8_prefill_tiled,
                            (320u / 16u) * 256u, (M + 31u) / 32u, 1, 256, 1, 1,
                            ShGuTiledKA{L0.ffn_gate_shexp.va, L0.ffn_gate_shexp.scale_va, L0.ffn_up_shexp.va, L0.ffn_up_shexp.scale_va,
                                        S0.mixed_q8_va, S0.mixed_d_va, S0.sh_inter_va, S0.sh_inter_q8_va, S0.sh_inter_d_va, 320u, 2560u, M},
                            ShGuTiledKA{L1.ffn_gate_shexp.va, L1.ffn_gate_shexp.scale_va, L1.ffn_up_shexp.va, L1.ffn_up_shexp.scale_va,
                                        S1.mixed_q8_va, S1.mixed_d_va, S1.sh_inter_va, S1.sh_inter_q8_va, S1.sh_inter_d_va, 320u, 2560u, M},
                            false, profile_sync, tm ? &tm->moe_shgu : nullptr);

                struct Top10PrefKA { uint64_t logits, ids, wts; uint32_t M; };
                launch_both(k[0].moe_top10_prefill, k[1].moe_top10_prefill,
                            ((M + 3u) / 4u) * 256u, 1, 1, 256, 1, 1,
                            Top10PrefKA{S0.router_logits_va, S0.expert_ids_va, S0.expert_wts_va, M},
                            Top10PrefKA{S1.router_logits_va, S1.expert_ids_va, S1.expert_wts_va, M},
                            true, profile_sync, tm ? &tm->moe_top10 : nullptr);

                struct EvictPrefKA { uint64_t ids, uids, ucnt, uoff, tslots, nu; uint32_t M; };
                launch_both(k[0].moe_evict_group_prefill, k[1].moe_evict_group_prefill,
                            256, 1, 1, 256, 1, 1,
                            EvictPrefKA{S0.expert_ids_va, S0.moe_uniq_ids_va, S0.moe_uniq_cnt_va,
                                        S0.moe_uniq_off_va, S0.moe_tok_slots_va, S0.moe_n_uniq_va, M},
                            EvictPrefKA{S1.expert_ids_va, S1.moe_uniq_ids_va, S1.moe_uniq_cnt_va,
                                        S1.moe_uniq_off_va, S1.moe_tok_slots_va, S1.moe_n_uniq_va, M},
                            true, profile_sync, tm ? &tm->moe_top10 : nullptr);

                const LoadedKernel* gu0 = (L0.ffn_gate_exps.type == QwenQuantType::IQ2_S) ? k[0].moe_gu_iq2s_prefill
                                        : ((L0.ffn_gate_exps.type == QwenQuantType::IQ3_XXS) ? k[0].moe_gu_iq3xxs_prefill : k[0].moe_gu_iq4xs_prefill);
                const LoadedKernel* gu1 = (L1.ffn_gate_exps.type == QwenQuantType::IQ2_S) ? k[1].moe_gu_iq2s_prefill
                                        : ((L1.ffn_gate_exps.type == QwenQuantType::IQ3_XXS) ? k[1].moe_gu_iq3xxs_prefill : k[1].moe_gu_iq4xs_prefill);
                struct GuGrpKA { uint64_t wgu, xq, xd, uids, ucnt, uoff, tslots, nu, of32, oq8, od; uint32_t ffn; };
                launch_both(gu0, gu1, 480u * 256u, 1, 1, 256, 1, 1,
                            GuGrpKA{L0.ffn_gate_exps.va, S0.mixed_q8_va, S0.mixed_d_va,
                                    S0.moe_uniq_ids_va, S0.moe_uniq_cnt_va, S0.moe_uniq_off_va, S0.moe_tok_slots_va, S0.moe_n_uniq_va,
                                    S0.moe_inter_va, S0.moe_inter_q8_va, S0.moe_inter_d_va, 320u},
                            GuGrpKA{L1.ffn_gate_exps.va, S1.mixed_q8_va, S1.mixed_d_va,
                                    S1.moe_uniq_ids_va, S1.moe_uniq_cnt_va, S1.moe_uniq_off_va, S1.moe_tok_slots_va, S1.moe_n_uniq_va,
                                    S1.moe_inter_va, S1.moe_inter_q8_va, S1.moe_inter_d_va, 320u},
                            true, profile_sync, tm ? &tm->moe_gu : nullptr);

                struct DownPrefKA {
                    uint64_t wd_qs, wd_ds, mi_q8, mi_d, wts, uids, ucnt, uoff, tslots, nu;
                    uint64_t wsh_qs, wsh_ds, shiq8, shid, shg, br;
                    uint32_t M;
                };
                const bool is_vjq4 = (L0.ffn_down_exps.type == QwenQuantType::VJ_Q4_DOT8);
                const LoadedKernel* dn0 = is_vjq4 ? k[0].moe_down_vj_q4_prefill : k[0].moe_down_iq4nl_prefill;
                const LoadedKernel* dn1 = is_vjq4 ? k[1].moe_down_vj_q4_prefill : k[1].moe_down_iq4nl_prefill;
                launch_both(dn0, dn1, 80 * 256, 3, 1, 256, 1, 1,
                            DownPrefKA{L0.ffn_down_exps.va, L0.ffn_down_exps.scale_va,
                                       S0.moe_inter_q8_va, S0.moe_inter_d_va, S0.expert_wts_va,
                                       S0.moe_uniq_ids_va, S0.moe_uniq_cnt_va, S0.moe_uniq_off_va, S0.moe_tok_slots_va, S0.moe_n_uniq_va,
                                       L0.ffn_down_shexp.va, L0.ffn_down_shexp.scale_va, S0.sh_inter_q8_va, S0.sh_inter_d_va, S0.sh_gate_va, S0.branch_va, M},
                            DownPrefKA{L1.ffn_down_exps.va, L1.ffn_down_exps.scale_va,
                                       S1.moe_inter_q8_va, S1.moe_inter_d_va, S1.expert_wts_va,
                                       S1.moe_uniq_ids_va, S1.moe_uniq_cnt_va, S1.moe_uniq_off_va, S1.moe_tok_slots_va, S1.moe_n_uniq_va,
                                       L1.ffn_down_shexp.va, L1.ffn_down_shexp.scale_va, S1.sh_inter_q8_va, S1.sh_inter_d_va, S1.sh_gate_va, S1.branch_va, M},
                            true, profile_sync, tm ? &tm->moe_down : nullptr);
                prev_moe_split3 = 1u;
            } else {
                // Decode / MTP Verify M <= 15 path (100% untouched!)
                struct RouterShGuTopBKA {
                    uint64_t w, x, logits, shg;
                    uint64_t wg_qs, wg_ds, wu_qs, wu_ds, xq, xd, sh_f32, sh_q8, sh_d;
                    uint64_t ids, wts, uids, ucnt, uoff, tslots, nu, bar;
                    uint32_t M, bg;
                };
                uint32_t bg = hc_bar_gen;
                hc_bar_gen += 1u;
                launch_both(k[0].router_f16_batch, k[1].router_f16_batch, 169 * 256, 1, 1, 256, 1, 1,
                            RouterShGuTopBKA{L0.ffn_gate_inp.va, S0.mixed_f16_va, S0.router_logits_va, S0.sh_gate_va,
                                             L0.ffn_gate_shexp.va, L0.ffn_gate_shexp.scale_va, L0.ffn_up_shexp.va, L0.ffn_up_shexp.scale_va,
                                             S0.mixed_q8_va, S0.mixed_d_va, S0.sh_inter_va, S0.sh_inter_q8_va, S0.sh_inter_d_va,
                                             S0.expert_ids_va, S0.expert_wts_va, S0.moe_uniq_ids_va, S0.moe_uniq_cnt_va,
                                             S0.moe_uniq_off_va, S0.moe_tok_slots_va, S0.moe_n_uniq_va, S0.hc_bar_va, M, bg},
                            RouterShGuTopBKA{L1.ffn_gate_inp.va, S1.mixed_f16_va, S1.router_logits_va, S1.sh_gate_va,
                                             L1.ffn_gate_shexp.va, L1.ffn_gate_shexp.scale_va, L1.ffn_up_shexp.va, L1.ffn_up_shexp.scale_va,
                                             S1.mixed_q8_va, S1.mixed_d_va, S1.sh_inter_va, S1.sh_inter_q8_va, S1.sh_inter_d_va,
                                             S1.expert_ids_va, S1.expert_wts_va, S1.moe_uniq_ids_va, S1.moe_uniq_cnt_va,
                                             S1.moe_uniq_off_va, S1.moe_tok_slots_va, S1.moe_n_uniq_va, S1.hc_bar_va, M, bg},
                            true, profile_sync, tm ? &tm->moe_router : nullptr);

                const LoadedKernel* gu0 = (L0.ffn_gate_exps.type == QwenQuantType::IQ2_S) ? k[0].moe_gu_iq2s_grouped
                                        : ((L0.ffn_gate_exps.type == QwenQuantType::IQ3_XXS) ? k[0].moe_gu_iq3xxs_grouped : k[0].moe_gu_iq4xs_grouped);
                const LoadedKernel* gu1 = (L1.ffn_gate_exps.type == QwenQuantType::IQ2_S) ? k[1].moe_gu_iq2s_grouped
                                        : ((L1.ffn_gate_exps.type == QwenQuantType::IQ3_XXS) ? k[1].moe_gu_iq3xxs_grouped : k[1].moe_gu_iq4xs_grouped);
                struct GuGrpKA { uint64_t wgu, xq, xd, uids, ucnt, uoff, tslots, nu, of32, oq8, od; uint32_t ffn; };
                launch_both(gu0, gu1, 20 * 256, M * 10u, 1, 256, 1, 1,
                            GuGrpKA{L0.ffn_gate_exps.va, S0.mixed_q8_va, S0.mixed_d_va,
                                    S0.moe_uniq_ids_va, S0.moe_uniq_cnt_va, S0.moe_uniq_off_va, S0.moe_tok_slots_va, S0.moe_n_uniq_va,
                                    S0.moe_inter_va, S0.moe_inter_q8_va, S0.moe_inter_d_va, 320u},
                            GuGrpKA{L1.ffn_gate_exps.va, S1.mixed_q8_va, S1.mixed_d_va,
                                    S1.moe_uniq_ids_va, S1.moe_uniq_cnt_va, S1.moe_uniq_off_va, S1.moe_tok_slots_va, S1.moe_n_uniq_va,
                                    S1.moe_inter_va, S1.moe_inter_q8_va, S1.moe_inter_d_va, 320u},
                            true, profile_sync, tm ? &tm->moe_gu : nullptr);

                if (L0.ffn_down_exps.type == QwenQuantType::Q2_0) {
                    struct DownQ2GrpKA {
                        uint64_t wd, mi_f32, wts, uids, ucnt, uoff, tslots, nu;
                        uint64_t wsh_qs, wsh_ds, shiq8, shid, shg, br;
                        uint32_t M;
                    };
                    launch_both(k[0].moe_down_q2_0_grouped, k[1].moe_down_q2_0_grouped, 640 * 256, 1, 1, 256, 1, 1,
                                DownQ2GrpKA{L0.ffn_down_exps.va, S0.moe_inter_va, S0.expert_wts_va,
                                            S0.moe_uniq_ids_va, S0.moe_uniq_cnt_va, S0.moe_uniq_off_va, S0.moe_tok_slots_va, S0.moe_n_uniq_va,
                                            L0.ffn_down_shexp.va, L0.ffn_down_shexp.scale_va, S0.sh_inter_q8_va, S0.sh_inter_d_va, S0.sh_gate_va, S0.branch_va, M},
                                DownQ2GrpKA{L1.ffn_down_exps.va, S1.moe_inter_va, S1.expert_wts_va,
                                            S1.moe_uniq_ids_va, S1.moe_uniq_cnt_va, S1.moe_uniq_off_va, S1.moe_tok_slots_va, S1.moe_n_uniq_va,
                                            L1.ffn_down_shexp.va, L1.ffn_down_shexp.scale_va, S1.sh_inter_q8_va, S1.sh_inter_d_va, S1.sh_gate_va, S1.branch_va, M},
                                true, profile_sync, tm ? &tm->moe_down : nullptr);
                    prev_moe_split3 = 0u;
                } else {
                    struct DownGrpKA {
                        uint64_t wd_qs, wd_ds, mi_q8, mi_d, wts, uids, ucnt, uoff, tslots, nu;
                        uint64_t wsh_qs, wsh_ds, shiq8, shid, shg, br;
                        uint32_t M;
                    };
                    const bool is_vjq4 = (L0.ffn_down_exps.type == QwenQuantType::VJ_Q4_DOT8);
                    const LoadedKernel* dn0 = is_vjq4 ? k[0].moe_down_vj_q4_grouped : k[0].moe_down_iq4nl_grouped;
                    const LoadedKernel* dn1 = is_vjq4 ? k[1].moe_down_vj_q4_grouped : k[1].moe_down_iq4nl_grouped;
                    const bool use_pref_dn = (M > 10u);
                    if (use_pref_dn) {
                        dn0 = is_vjq4 ? k[0].moe_down_vj_q4_prefill : k[0].moe_down_iq4nl_prefill;
                        dn1 = is_vjq4 ? k[1].moe_down_vj_q4_prefill : k[1].moe_down_iq4nl_prefill;
                    }
                    launch_both(dn0, dn1, (use_pref_dn ? 80u : 240u) * 256u, use_pref_dn ? 3u : 1u, 1, 256, 1, 1,
                                DownGrpKA{L0.ffn_down_exps.va, L0.ffn_down_exps.scale_va,
                                          S0.moe_inter_q8_va, S0.moe_inter_d_va, S0.expert_wts_va,
                                          S0.moe_uniq_ids_va, S0.moe_uniq_cnt_va, S0.moe_uniq_off_va, S0.moe_tok_slots_va, S0.moe_n_uniq_va,
                                          L0.ffn_down_shexp.va, L0.ffn_down_shexp.scale_va, S0.sh_inter_q8_va, S0.sh_inter_d_va, S0.sh_gate_va, S0.branch_va, M},
                                DownGrpKA{L1.ffn_down_exps.va, L1.ffn_down_exps.scale_va,
                                          S1.moe_inter_q8_va, S1.moe_inter_d_va, S1.expert_wts_va,
                                          S1.moe_uniq_ids_va, S1.moe_uniq_cnt_va, S1.moe_uniq_off_va, S1.moe_tok_slots_va, S1.moe_n_uniq_va,
                                          L1.ffn_down_shexp.va, L1.ffn_down_shexp.scale_va, S1.sh_inter_q8_va, S1.sh_inter_d_va, S1.sh_gate_va, S1.branch_va, M},
                                true, profile_sync, tm ? &tm->moe_down : nullptr);
                    prev_moe_split3 = 1u;
                }
            }

            // Post-FFN AllReduce: standalone ONLY for il==0 (before Layer-1 PLE) or il==47 when !compute_logits
            if (il == 0u || (il == hp.n_layer - 1u && !compute_logits)) {
                do_ar_batch(prev_moe_split3);
                prev_moe_split3 = 0u;
            }
            if (!profile_sync && il == 0u) {
                rt.ring_doorbell(0);
                rt.ring_doorbell(1);
            }
        }

        out_preds.assign(M, -1);
        if (compute_logits) {
            // Fuses Layer 47's post-FFN AllReduce + split3 sum into Phase 0!
            do_hc_batch(model.hc_head_norm(0), model.hc_head_norm(1),
                        model.hc_head_down(0), model.hc_head_down(1),
                        model.hc_head_up(0),   model.hc_head_up(1), 0, 0, true, 96u, prev_moe_split3);
            // Save L47 post-FFN res_hc [M, 10240] -> S.mtp_h_va (overlapped with vocab_argmax!)
            if (model.has_mtp()) {
                gpu_copy_both(S0.mtp_h_va, S0.res_hc_va, S1.mtp_h_va, S1.res_hc_va, static_cast<uint64_t>(M) * 10240ULL, true);
            }
            uint32_t half_vocab = hp.n_vocab / 2u;
            const auto& ow0 = model.output_weight(0);
            const auto& ow1 = model.output_weight(1);
            if (last_token_only) {
                // Prefill only needs the LAST token (M-1) -> 1.0x vocab read instead of 13x!
                const uint64_t q8_off  = static_cast<uint64_t>(M - 1u) * 2560ULL;
                const uint64_t d_off   = static_cast<uint64_t>(M - 1u) * 160ULL * sizeof(float);
                const uint64_t s8_off  = static_cast<uint64_t>(M - 1u) * 320ULL * sizeof(int16_t);
                if (ow0.type == QwenQuantType::Q8_0) {
                    struct VocabQ8KA { uint64_t wq, wd, xq, xd, bv, bi, tr; uint32_t lr, cols, ro, vl, s16; };
                    launch_both(k[0].vocab_argmax_q8, k[1].vocab_argmax_q8, kVocabBlocks * 256, 1, 1, 256, 1, 1,
                                VocabQ8KA{ow0.va, ow0.scale_va, S0.mixed_q8_va + q8_off, S0.mixed_d_va + d_off,
                                          pin_va + kArgmaxOff0, pin_va + kArgmaxOff0 + kArgmaxIdOff, 0ULL,
                                          half_vocab, hp.n_embd, 0u, hp.n_vocab_valid, 1u},
                                VocabQ8KA{ow1.va, ow1.scale_va, S1.mixed_q8_va + q8_off, S1.mixed_d_va + d_off,
                                          pin_va + kArgmaxOff1, pin_va + kArgmaxOff1 + kArgmaxIdOff, 0ULL,
                                          half_vocab, hp.n_embd, half_vocab, hp.n_vocab_valid, 1u},
                                !model.has_mtp(), profile_sync, tm ? &tm->vocab_head : nullptr);
                } else {
                    struct VocabKA { uint64_t ql, qh, sc, d, xq, xd, xs8, bv, bi, tr; uint32_t local_rows, row_off, valid_lim; };
                    launch_both(k[0].vocab_argmax, k[1].vocab_argmax, kVocabBlocks * 256, 1, 1, 256, 1, 1,
                                VocabKA{ow0.va, ow0.aux_va, ow0.scale_va, ow0.d_va,
                                        S0.mixed_q8_va + q8_off, S0.mixed_d_va + d_off, S0.mixed_sum8_va + s8_off,
                                        pin_va + kArgmaxOff0, pin_va + kArgmaxOff0 + kArgmaxIdOff, 0ULL,
                                        half_vocab, 0u, hp.n_vocab_valid},
                                VocabKA{ow1.va, ow1.aux_va, ow1.scale_va, ow1.d_va,
                                        S1.mixed_q8_va + q8_off, S1.mixed_d_va + d_off, S1.mixed_sum8_va + s8_off,
                                        pin_va + kArgmaxOff1, pin_va + kArgmaxOff1 + kArgmaxIdOff, 0ULL,
                                        half_vocab, half_vocab, hp.n_vocab_valid},
                                !model.has_mtp(), profile_sync, tm ? &tm->vocab_head : nullptr);
                }
            } else if (ow0.type == QwenQuantType::Q8_0) {
                struct VocabQ8BKA { uint64_t wq, wd, xq, xd, bv, bi; uint32_t lr, cols, ro, vl, M, s16; };
                launch_both(k[0].vocab_argmax_q8_batch, k[1].vocab_argmax_q8_batch, kVocabBlocks * 256, 1, 1, 256, 1, 1,
                            VocabQ8BKA{ow0.va, ow0.scale_va, S0.mixed_q8_va, S0.mixed_d_va,
                                       pin_va + kArgmaxOff0, pin_va + kArgmaxOff0 + kArgmaxIdOff,
                                       half_vocab, hp.n_embd, 0u, hp.n_vocab_valid, M, 1u},
                            VocabQ8BKA{ow1.va, ow1.scale_va, S1.mixed_q8_va, S1.mixed_d_va,
                                       pin_va + kArgmaxOff1, pin_va + kArgmaxOff1 + kArgmaxIdOff,
                                       half_vocab, hp.n_embd, half_vocab, hp.n_vocab_valid, M, 1u},
                            !model.has_mtp(), profile_sync, tm ? &tm->vocab_head : nullptr);
            } else {
                struct VocabBKA { uint64_t ql, qh, sc, d, xq, xd, xs8, bv, bi; uint32_t lr, ro, vl, M; };
                launch_both(k[0].vocab_argmax_batch, k[1].vocab_argmax_batch, kVocabBlocks * 256, 1, 1, 256, 1, 1,
                            VocabBKA{ow0.va, ow0.aux_va, ow0.scale_va, ow0.d_va,
                                     S0.mixed_q8_va, S0.mixed_d_va, S0.mixed_sum8_va,
                                     pin_va + kArgmaxOff0, pin_va + kArgmaxOff0 + kArgmaxIdOff,
                                     half_vocab, 0u, hp.n_vocab_valid, M},
                            VocabBKA{ow1.va, ow1.aux_va, ow1.scale_va, ow1.d_va,
                                     S1.mixed_q8_va, S1.mixed_d_va, S1.mixed_sum8_va,
                                     pin_va + kArgmaxOff1, pin_va + kArgmaxOff1 + kArgmaxIdOff,
                                     half_vocab, half_vocab, hp.n_vocab_valid, M},
                            !model.has_mtp(), profile_sync, tm ? &tm->vocab_head : nullptr);
            }
        } else if (model.has_mtp()) {
            gpu_copy_both(S0.mtp_h_va, S0.res_hc_va, S1.mtp_h_va, S1.res_hc_va, static_cast<uint64_t>(M) * 10240ULL, true);
        }

        if (!profile_sync) {
            assert(rt.submit_batch(0));
            assert(rt.submit_batch(1));
            assert(rt.wait_idle(0));
            assert(rt.wait_idle(1));
        }
        if (tm) tm->total += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t_start).count();

        if (compute_logits) {
            __atomic_thread_fence(__ATOMIC_ACQUIRE);
            const uint32_t m_beg = last_token_only ? (M - 1u) : 0u;
            for (uint32_t m = m_beg; m < M; ++m) {
                const uint32_t slot_m = last_token_only ? 0u : m;
                float best_v = -1e30f;
                int32_t best_id = 0;
                for (size_t g = 0; g < 2; ++g) {
                    size_t off = (g == 0) ? kArgmaxOff0 : kArgmaxOff1;
                    const float* vals  = reinterpret_cast<const float*>(pin_host + off) + slot_m * kVocabBlocks;
                    const int32_t* ids = reinterpret_cast<const int32_t*>(pin_host + off + kArgmaxIdOff) + slot_m * kVocabBlocks;
                    for (uint32_t i = 0; i < kVocabBlocks; ++i) {
                        if (ids[i] >= 0 && (vals[i] > best_v || (vals[i] == best_v && ids[i] < best_id))) {
                            best_v = vals[i];
                            best_id = ids[i];
                        }
                    }
                }
                out_preds[m] = best_id;
            }
        }
    }
};

} // namespace

int main(int argc, char** argv) {
    std::string hsaco = "build/qwen4exp_kernels.hsaco";
    std::string shard_dir = "$AI_MODELS/flash-next-unsloth-ud-iq3xxs/UD-IQ3_XXS";
    std::string mtp_path;
    bool do_profile = false;
    bool do_suite = false;
    bool do_bench_ar = false;
    bool do_bench_suffix = false;
    bool hybrid_spec = false;
    bool use_wy_gdn = true;
    bool vocab_q8 = true;
    uint32_t ar_wire_mode = 1; // 0=int8, 1=fp16, 2=fp32 (auto-selects fp32 for raw M=1 over PEER_BAR_P2P!)
    bool ar_wire_explicit = false;
    uint32_t draft_k = 4;      // MTP draft tokens per cycle (1..5)
    uint32_t prefill_chunk = 64; // Phase 3 batched prefill chunk size (1..kMaxBatch)
    int bench_decode = 32;
    int bench_prefill = 0;
    int soak_seconds = 0;
    std::vector<int32_t> prompt_toks = {760, 6511, 314, 9338, 369}; // default: "The capital of France is"

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--hsaco" && i + 1 < argc) hsaco = argv[++i];
        else if (a == "--shard-dir" && i + 1 < argc) shard_dir = argv[++i];
        else if (a == "--mtp" && i + 1 < argc) mtp_path = argv[++i];
        else if (a == "--draft-k" && i + 1 < argc) draft_k = std::max(1, std::min(5, std::atoi(argv[++i])));
        else if (a == "--prefill-chunk" && i + 1 < argc) prefill_chunk = static_cast<uint32_t>(std::max(1, std::min<int>(static_cast<int>(kMaxBatch), std::atoi(argv[++i]))));
        else if (a == "--bench-prefill" && i + 1 < argc) bench_prefill = std::atoi(argv[++i]);
        else if (a == "--soak" && i + 1 < argc) soak_seconds = std::atoi(argv[++i]);
        else if (a == "--no-wy") use_wy_gdn = false;
        else if (a == "--vocab-q6k") vocab_q8 = false;
        else if (a == "--profile") do_profile = true;
        else if (a == "--suite") do_suite = true;
        else if (a == "--bench-ar") do_bench_ar = true;
        else if (a == "--bench-suffix") do_bench_suffix = true;
        else if (a == "--hybrid-spec") hybrid_spec = true;
        else if (a == "--ar-wire" && i + 1 < argc) {
            std::string wm = argv[++i];
            if (wm == "int8") { ar_wire_mode = 0; ar_wire_explicit = true; }
            else if (wm == "fp16") { ar_wire_mode = 1; ar_wire_explicit = true; }
            else if (wm == "fp32") { ar_wire_mode = 2; ar_wire_explicit = true; }
        }
        else if (a == "--bench-decode" && i + 1 < argc) bench_decode = std::atoi(argv[++i]);
        else if (a == "--tokens" && i + 1 < argc) {
            prompt_toks.clear();
            std::stringstream ss(argv[++i]);
            std::string item;
            while (std::getline(ss, item, ',')) {
                if (!item.empty()) prompt_toks.push_back(std::stoi(item));
            }
        }
    }

    std::vector<std::string> shards = {
        shard_dir + "/Qwen3.8-Flash-Next-UD-IQ3_XXS-00001-of-00004.gguf",
        shard_dir + "/Qwen3.8-Flash-Next-UD-IQ3_XXS-00002-of-00004.gguf",
        shard_dir + "/Qwen3.8-Flash-Next-UD-IQ3_XXS-00003-of-00004.gguf",
        shard_dir + "/Qwen3.8-Flash-Next-UD-IQ3_XXS-00004-of-00004.gguf",
    };

    KfdRuntime rt;
    if (!rt.init(30.5, 64)) {
        std::fprintf(stderr, "FATAL: KfdRuntime::init(30.5 GiB, 64 MiB) failed\n");
        return 1;
    }
    for (size_t g = 0; g < rt.num_gpus(); ++g) {
        if (!rt.load_hsaco(g, hsaco)) {
            std::fprintf(stderr, "FATAL: load_hsaco(%s) failed on GPU %zu\n", hsaco.c_str(), g);
            return 1;
        }
    }

    if (do_bench_ar) {
        const char* tr = (rt.allreduce_transport() == AllReduceTransport::kPeerBarP2P) ? "PEER_BAR_P2P" : "HOST_PINNED_USERPTR";
        uint64_t err0 = rt.vram_arena(0).alloc(256, 256);
        uint64_t err1 = rt.vram_arena(1).alloc(256, 256);
        uint32_t z = 0;
        auto run_rtt = [&](uint32_t n_u4, uint32_t iters, uint32_t& total_errs) -> double {
            rt.reset_allreduce_mailboxes();
            assert(rt.upload_to_vram(0, err0, &z, 4));
            assert(rt.upload_to_vram(1, err1, &z, 4));
            struct RttKA { uint64_t p, f, eo; uint32_t nu4, rank, iters; };
            auto t0 = std::chrono::steady_clock::now();
            RttKA ka0{rt.mailbox_payload_gpu_va(), rt.mailbox_flags_gpu_va(), err0, n_u4, 0u, iters};
            RttKA ka1{rt.mailbox_payload_gpu_va(), rt.mailbox_flags_gpu_va(), err1, n_u4, 1u, iters};
            assert(rt.dispatch_async(0, *rt.get_kernel(0, "tp2_allreduce_nc_rtt_bench"), 256, 1, 1, 256, 1, 1, &ka0, sizeof(ka0)));
            assert(rt.dispatch_async(1, *rt.get_kernel(1, "tp2_allreduce_nc_rtt_bench"), 256, 1, 1, 256, 1, 1, &ka1, sizeof(ka1)));
            assert(rt.wait_idle(0));
            assert(rt.wait_idle(1));
            auto t1 = std::chrono::steady_clock::now();
            uint32_t e0 = 0, e1 = 0;
            assert(rt.download_from_vram(0, &e0, err0, 4));
            assert(rt.download_from_vram(1, &e1, err1, 4));
            total_errs = e0 + e1;
            return std::chrono::duration<double, std::micro>(t1 - t0).count() / static_cast<double>(iters);
        };
        uint32_t ew = 0, e_bar = 0, e_int8 = 0, e_5k = 0, e_8k = 0;
        (void) run_rtt(1, 200, ew);
        double r_bar  = run_rtt(1,   4000, e_bar);  // 16 B barrier
        double r_int8 = run_rtt(170, 4000, e_int8); // 2,720 B (2560 b=32 INT8)
        double r_5k   = run_rtt(320, 4000, e_5k);   // 5,120 B (2560 FP16)
        double r_8k   = run_rtt(512, 4000, e_8k);   // 8,192 B (4096 FP16 standard)
        std::printf("[BENCH-AR] %s Split-MTYPE (COHERENT-WC %s + MTYPE_UC flags + Ping-Pong):\n",
                    tr, rt.mailbox_payload_hugetlb() ? "2MiB-HUGETLB" : "P2P/THP");
        std::printf("  16 B barrier     : %6.2f us | verify_errs=%u\n", r_bar, e_bar);
        std::printf("  2.7 KiB (INT8)   : %6.2f us (96x = %.2f ms/tok) | verify_errs=%u\n", r_int8, r_int8 * 96.0 / 1000.0, e_int8);
        std::printf("  5.1 KiB (FP16)   : %6.2f us (96x = %.2f ms/tok) | verify_errs=%u\n", r_5k,   r_5k   * 96.0 / 1000.0, e_5k);
        std::printf("  8.0 KiB (4K FP16): %6.2f us (baseline was 25.40 us!) | verify_errs=%u\n", r_8k, e_8k);
        return (e_bar + e_int8 + e_5k + e_8k == 0) ? 0 : 1;
    }

    Qwen4ExpModel model;
    if (!model.load_shards(shards)) return 1;
    if (!model.upload_tp2(rt, 16384, vocab_q8)) return 1;
    if (!mtp_path.empty()) {
        if (!model.load_mtp_tp2(rt, mtp_path)) return 1;
    }

    if (!ar_wire_explicit && !model.has_mtp() && rt.allreduce_transport() == AllReduceTransport::kPeerBarP2P) {
        ar_wire_mode = 2; // FP32 wire is fastest (zero quant/dequant ALU) & lossless on Push-Only Dual-BAR P2P M=1!
    }
    Qwen4ExpRunner runner(rt, model);
    runner.ar_wire_mode = ar_wire_mode;
    const char* wire_names[3] = {"INT8(b=32, 2.7KiB)", "FP16(5.1KiB)", "FP32(10.2KiB)"};
    std::printf("[qwen4exp] AllReduce wire mode: %s | MTP=%s (draft_k=%u) | WY_GDN=%s\n",
                wire_names[ar_wire_mode], model.has_mtp() ? "ON" : "OFF", draft_k, use_wy_gdn ? "ON" : "OFF");

    // Batched Prefill helper (Phase 3: M<=64 chunks with 1-launch Fused Chunked WY/Neumann GDN & LDS-tiled GEMMs!)
    auto run_prefill_batch = [&](const std::vector<int32_t>& ptoks, bool need_last_logit,
                                 bool feed_mtp, double* out_pp_tps) -> int32_t {
        runner.reset_state();
        const auto& S0 = model.state(0);
        const auto& S1 = model.state(1);
        const uint64_t h_stride = 10240ULL * sizeof(float);
        const uint64_t pend0 = S0.mtp_h_va + static_cast<uint64_t>(kMaxBatch)      * h_stride;
        const uint64_t pend1 = S1.mtp_h_va + static_cast<uint64_t>(kMaxBatch)      * h_stride;
        const uint64_t zero0 = S0.mtp_h_va + static_cast<uint64_t>(kMaxBatch + 1u) * h_stride;
        const uint64_t zero1 = S1.mtp_h_va + static_cast<uint64_t>(kMaxBatch + 1u) * h_stride;

        std::vector<int32_t> history;
        std::vector<int32_t> preds;
        int32_t last_pred = -1;
        uint32_t pos = 0;

        auto t0 = std::chrono::steady_clock::now();
        size_t i = 0;
        while (i < ptoks.size()) {
            size_t chunk = std::min<size_t>(prefill_chunk, ptoks.size() - i);
            std::vector<int32_t> sub(ptoks.begin() + i, ptoks.begin() + i + chunk);
            bool is_last = (i + chunk == ptoks.size());
            runner.step_batch(sub, pos, history, need_last_logit && is_last, false, use_wy_gdn, preds, false, nullptr, true);
            runner.ring_head = (runner.ring_head + static_cast<uint32_t>(chunk)) % kGdnRingSlots;
            if (feed_mtp && model.has_mtp()) {
                for (size_t j = 0; j < chunk; ++j) {
                    uint64_t h0 = (j == 0) ? ((pos == 0) ? zero0 : pend0) : (S0.mtp_h_va + (j - 1) * h_stride);
                    uint64_t h1 = (j == 0) ? ((pos == 0) ? zero1 : pend1) : (S1.mtp_h_va + (j - 1) * h_stride);
                    (void) runner.step_mtp(sub[j], pos + static_cast<uint32_t>(j), h0, h1, false, false, static_cast<uint32_t>(j));
                }
                runner.gpu_copy_both(pend0, S0.mtp_h_va + (chunk - 1) * h_stride,
                                     pend1, S1.mtp_h_va + (chunk - 1) * h_stride, 10240ULL);
                assert(rt.submit_batch(0)); assert(rt.submit_batch(1));
                assert(rt.wait_idle(0));    assert(rt.wait_idle(1));
            }
            for (int32_t t : sub) history.push_back(t);
            pos += static_cast<uint32_t>(chunk);
            if (is_last && need_last_logit) last_pred = preds.back();
            i += chunk;
        }
        auto t1 = std::chrono::steady_clock::now();
        double sec = std::chrono::duration<double>(t1 - t0).count();
        if (out_pp_tps) *out_pp_tps = ptoks.size() / std::max(sec, 1e-9);
        return last_pred;
    };

    // Step 4: Built-In MTP Speculative Decode + 6-Slot Ring O(1) Rollback + Batched K+1 EVICT Verify!
    struct MtpStats {
        double tps = 0.0;
        double accept_rate = 0.0;
        double mean_toks_per_cycle = 0.0;
        uint32_t total_drafted = 0;
        uint32_t total_accepted = 0;
        uint32_t cycles = 0;
        std::vector<int32_t> draft_trace;
    };
    auto run_prompt_mtp = [&](const std::vector<int32_t>& ptoks, int n_gen, MtpStats* st_out) -> std::vector<int32_t> {
        assert(model.has_mtp());
        const auto& S0 = model.state(0);
        const auto& S1 = model.state(1);
        const uint64_t h_stride = 10240ULL * sizeof(float);
        const uint64_t pend0 = S0.mtp_h_va + static_cast<uint64_t>(kMaxBatch) * h_stride;
        const uint64_t pend1 = S1.mtp_h_va + static_cast<uint64_t>(kMaxBatch) * h_stride;

        int32_t first_pred = run_prefill_batch(ptoks, true, true, nullptr);
        std::vector<int32_t> history = ptoks;
        std::vector<int32_t> gen_toks;
        gen_toks.push_back(first_pred);
        uint32_t pos = static_cast<uint32_t>(ptoks.size());

        uint32_t total_drafted = 0, total_accepted = 0, cycles = 0, suffix_cycles = 0;
        double draft_ms = 0.0, verify_ms = 0.0, catchup_ms = 0.0;
        vegajet::spec::SuffixDecodingEngine hybrid_sde(1.0, 0.30);
        vegajet::spec::AdaptiveMoeGovernor  hybrid_gov(draft_k, 10.95, 0.50, 16u);
        if (hybrid_spec) {
            hybrid_sde.reset_request(ptoks);
            hybrid_sde.on_committed({first_pred});
        }
        if (n_gen >= 120) runner.reset_n_uniq_stats();
        auto t0 = std::chrono::steady_clock::now();

        while (static_cast<int>(gen_toks.size()) < n_gen) {
            int rem = n_gen - static_cast<int>(gen_toks.size());
            uint32_t K = std::min<uint32_t>(draft_k, static_cast<uint32_t>(std::max(1, rem - 1)));
            if (hybrid_spec) {
                uint32_t k_gov = hybrid_gov.select_k(1.0, 0.0);
                K = std::min<uint32_t>(K, std::max<uint32_t>(1u, k_gov));
            }
            int32_t cur_tok = gen_toks.back();

            // 1. Hybrid Mode: query zero-VRAM SuffixDecoding FIRST (<1 us); fall back to TP=2 Q4_0 MTP on miss!
            auto td0 = std::chrono::steady_clock::now();
            std::vector<int32_t> drafts;
            drafts.reserve(K);
            bool used_suffix = false;
            if (hybrid_spec && K >= 1u) {
                std::vector<int32_t> ctx = history;
                ctx.push_back(cur_tok);
                auto sdr = hybrid_sde.query_suffix(ctx, K);
                if (!sdr.tokens.empty() && sdr.confidence >= 0.50) {
                    drafts = std::move(sdr.tokens);
                    K = static_cast<uint32_t>(drafts.size());
                    used_suffix = true;
                    ++suffix_cycles;
                    if (st_out) for (int32_t dt : drafts) st_out->draft_trace.push_back(dt);
                }
            }
            if (!used_suffix) {
                int32_t d_in = cur_tok;
                for (uint32_t j = 0; j < K; ++j) {
                    uint64_t h0 = (j == 0) ? pend0 : S0.mtp_res_hc_va;
                    uint64_t h1 = (j == 0) ? pend1 : S1.mtp_res_hc_va;
                    int32_t d_next = runner.step_mtp(d_in, pos + j, h0, h1, true, true, 0u);
                    drafts.push_back(d_next);
                    if (st_out) st_out->draft_trace.push_back(d_next);
                    d_in = d_next;
                }
            }
            draft_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
            total_drafted += K;

            // 2. Verify M = K + 1 tokens [cur_tok, d_0..d_{K-1}] in ONE batched weight-reused pass!
            auto tv0 = std::chrono::steady_clock::now();
            std::vector<int32_t> v_toks;
            v_toks.reserve(K + 1u);
            v_toks.push_back(cur_tok);
            for (int32_t dt : drafts) v_toks.push_back(dt);
            std::vector<int32_t> t_preds;
            runner.step_batch(v_toks, pos, history, true, true, false, t_preds);
            double this_vms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tv0).count();
            verify_ms += this_vms;

            // 3. Exact lossless greedy comparison + O(1) 6-slot GDN ring commit/rollback!
            uint32_t accepted = 0;
            while (accepted < K && t_preds[accepted] == drafts[accepted]) {
                ++accepted;
            }
            total_accepted += accepted;
            cycles += 1u;
            if (hybrid_spec) {
                hybrid_gov.record_cycle(vegajet::spec::GovernorSample{K, accepted, this_vms, 2.5, 0.0});
            }

            uint32_t n_commit = accepted + 1u;
            history.push_back(cur_tok);
            std::vector<int32_t> newly_committed;
            for (uint32_t j = 0; j < accepted; ++j) {
                gen_toks.push_back(drafts[j]);
                history.push_back(drafts[j]);
                newly_committed.push_back(drafts[j]);
            }
            if (static_cast<int>(gen_toks.size()) < n_gen) {
                gen_toks.push_back(t_preds[accepted]);
                newly_committed.push_back(t_preds[accepted]);
            }
            if (hybrid_spec) hybrid_sde.on_committed(newly_committed);
            runner.ring_head = (runner.ring_head + n_commit) % kGdnRingSlots;

            // 4. Batched SINGLE-SUBMIT TP=2 MTP KV catchup (all accepted tokens in ONE doorbell ring!)
            //    Note: if suffix drafted this cycle, step_mtp(cur_tok) wasn't run yet so start catchup at j=0!
            auto tc0 = std::chrono::steady_clock::now();
            if (static_cast<int>(gen_toks.size()) < n_gen) {
                if (used_suffix) {
                    (void) runner.step_mtp(cur_tok, pos, pend0, pend1, false, false, 0u);
                }
                for (uint32_t j = 1; j <= accepted; ++j) {
                    uint64_t h0 = S0.mtp_h_va + (j - 1u) * h_stride;
                    uint64_t h1 = S1.mtp_h_va + (j - 1u) * h_stride;
                    (void) runner.step_mtp(v_toks[j], pos + j, h0, h1, false, false, j);
                }
                runner.gpu_copy_both(pend0, S0.mtp_h_va + accepted * h_stride,
                                     pend1, S1.mtp_h_va + accepted * h_stride, 10240ULL);
                assert(rt.submit_batch(0)); assert(rt.submit_batch(1));
                assert(rt.wait_idle(0));    assert(rt.wait_idle(1));
            }
            catchup_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tc0).count();
            pos += n_commit;
        }
        if (hybrid_spec && cycles > 0) {
            std::printf("  [HYBRID-SPEC] suffix_cycles=%u/%u | gov_alpha=%.2f | gov_K*=%u\n",
                        suffix_cycles, cycles, hybrid_gov.current_alpha(), hybrid_gov.select_k(1.0, 0.0));
        }
        auto t1 = std::chrono::steady_clock::now();
        double sec = std::chrono::duration<double>(t1 - t0).count();
        if (st_out) {
            st_out->tps = (n_gen - 1) / std::max(sec, 1e-9);
            st_out->accept_rate = (total_drafted > 0) ? (100.0 * total_accepted / total_drafted) : 0.0;
            st_out->mean_toks_per_cycle = (cycles > 0) ? (static_cast<double>(n_gen - 1) / cycles) : 0.0;
            st_out->total_drafted = total_drafted;
            st_out->total_accepted = total_accepted;
            st_out->cycles = cycles;
        }
        if (n_gen >= 120 && cycles > 0) {
            std::printf("  [MTP-TIMING] per-cycle avg: draft=%.2f ms | verify(M=%u)=%.2f ms | catchup=%.2f ms | total=%.2f ms\n",
                        draft_ms / cycles, draft_k + 1u, verify_ms / cycles, catchup_ms / cycles,
                        (draft_ms + verify_ms + catchup_ms) / cycles);
        }
        return gen_toks;
    };

    if (bench_prefill > 0) {
        std::vector<int32_t> long_prompt(static_cast<size_t>(bench_prefill));
        for (int i = 0; i < bench_prefill; ++i) long_prompt[i] = prompt_toks[i % prompt_toks.size()];
        // Warmup run (also warms up clocks & L2!)
        (void) run_prefill_batch(long_prompt, true, false, nullptr);
        if (do_profile) {
            StageTimingsUs btm{};
            std::vector<int32_t> bp;
            std::vector<int32_t> chunk_toks(long_prompt.begin(), long_prompt.begin() + std::min<size_t>(prefill_chunk, long_prompt.size()));
            runner.reset_state();
            runner.step_batch(chunk_toks, 0, {}, true, false, use_wy_gdn, bp, true, &btm, true);
            uint32_t nu_stats[16] = {};
            rt.download_from_vram(0, nu_stats, model.state(0).moe_n_uniq_va, sizeof(nu_stats));
            double mean_nu = (nu_stats[2] > 0u) ? (static_cast<double>(nu_stats[1]) / nu_stats[2]) : 0.0;
            std::printf("\n=== Batched Prefill M=%zu Synchronized Stage Profile (48 layers, TP=2 | mean_nuniq=%.1f/%zu) ===\n",
                        chunk_toks.size(), mean_nu, chunk_toks.size() * 10u);
            std::printf("  Host Emb+PLE        : %8.2f ms\n", btm.emb_ple_host / 1000.0);
            std::printf("  Hyper-Connections   : %8.2f ms (PLE+init=%.2f | AR+Norm=%.2f | Down=%.2f | Inj=%.2f | Up=%.2f)\n",
                        (btm.hc_ops + btm.hc_ar_norm + btm.hc_down + btm.hc_inject + btm.hc_up) / 1000.0,
                        btm.hc_ops / 1000.0, btm.hc_ar_norm / 1000.0, btm.hc_down / 1000.0, btm.hc_inject / 1000.0, btm.hc_up / 1000.0);
            std::printf("  GDN (Fused WY Super): %8.2f ms", btm.gdn_proj / 1000.0);
            {
                std::vector<uint64_t> gtr(36 * 8, 0);
                rt.download_from_vram(0, gtr.data(), model.state(0).super_trace_va, gtr.size() * sizeof(uint64_t));
                double p0=0, p1=0, p2a=0, p2b=0, p3=0, p4=0;
                for (uint32_t r = 0; r < 36u; ++r) {
                    const uint64_t* t = &gtr[r * 8u];
                    if (t[5] > t[0]) {
                        p0  += (t[1] - t[0]) * 0.00004;
                        p1  += (t[2] - t[1]) * 0.00004;
                        p2a += (t[6] - t[2]) * 0.00004;
                        p2b += (t[3] - t[6]) * 0.00004;
                        p3  += (t[4] - t[3]) * 0.00004;
                        p4  += (t[5] - t[4]) * 0.00004;
                    }
                }
                std::printf(" (P0_qkvz=%.2f | P1_conv=%.2f | P2A_T=%.2f | P2B_S=%.2f | P3_gate=%.2f | P4_out=%.2f)\n", p0, p1, p2a, p2b, p3, p4);
            }
            std::printf("  GDN Recur (extra)   : %8.2f ms\n", btm.gdn_recur / 1000.0);
            std::printf("  QSA Attention       : %8.2f ms\n", btm.qsa_attn / 1000.0);
            std::printf("  MoE Router          : %8.2f ms\n", btm.moe_router / 1000.0);
            std::printf("  MoE Shared GU       : %8.2f ms\n", btm.moe_shgu / 1000.0);
            std::printf("  MoE Top10+EVICT     : %8.2f ms\n", btm.moe_top10 / 1000.0);
            std::printf("  MoE Experts GU      : %8.2f ms\n", btm.moe_gu / 1000.0);
            std::printf("  MoE Experts Down    : %8.2f ms\n", btm.moe_down / 1000.0);
            std::printf("  TP=2 AllReduce (st) : %8.2f ms\n", btm.allreduce / 1000.0);
            std::printf("  Vocab Head          : %8.2f ms\n", btm.vocab_head / 1000.0);
            std::printf("  Batched Sync Total  : %8.2f ms (%.1f tok/s sync)\n", btm.total / 1000.0, chunk_toks.size() * 1e6 / std::max(btm.total, 1.0));
        }

        // Live hwmon telemetry during active prefill benchmark!
        struct GpuTelem {
            int samples = 0;
            double pwr_sum = 0, pwr_max = 0;
            double tmem_sum = 0, tmem_max = 0;
            double sclk_sum = 0, sclk_min = 1e9, sclk_max = 0;
            double mclk_last = 0;
        };
        GpuTelem telem[2];
        std::atomic<bool> stop_telem{false};
        auto read_num = [](const std::string& p) -> double {
            std::ifstream f(p);
            double v = 0.0;
            if (f >> v) return v;
            return -1.0;
        };
        std::thread telem_thr([&]() {
            const char* pci_devs[2] = {"/sys/bus/pci/devices/<pci-45>/hwmon/", "/sys/bus/pci/devices/<pci-48>/hwmon/"};
            std::string hwmons[2];
            for (int g = 0; g < 2; ++g) {
                for (int h = 0; h < 32; ++h) {
                    std::string cand = std::string(pci_devs[g]) + "hwmon" + std::to_string(h) + "/";
                    std::ifstream probe(cand + "power1_input");
                    if (probe.good()) { hwmons[g] = cand; break; }
                }
            }
            while (!stop_telem.load(std::memory_order_relaxed)) {
                for (int g = 0; g < 2; ++g) {
                    if (hwmons[g].empty()) continue;
                    std::string hw = hwmons[g];
                    double pw = read_num(hw + "power1_input") * 1e-6;
                    double tm = read_num(hw + "temp3_input")  * 1e-3;
                    double sc = read_num(hw + "freq1_input")  * 1e-6;
                    double mc = read_num(hw + "freq2_input")  * 1e-6;
                    if (pw > 0.0 && tm > 0.0 && sc > 0.0) {
                        telem[g].samples++;
                        telem[g].pwr_sum += pw; if (pw > telem[g].pwr_max) telem[g].pwr_max = pw;
                        telem[g].tmem_sum += tm; if (tm > telem[g].tmem_max) telem[g].tmem_max = tm;
                        telem[g].sclk_sum += sc; if (sc < telem[g].sclk_min) telem[g].sclk_min = sc; if (sc > telem[g].sclk_max) telem[g].sclk_max = sc;
                        telem[g].mclk_last = mc;
                    }
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(50));
            }
        });

        double pp_tps = 0.0;
        int32_t last_p = run_prefill_batch(long_prompt, true, false, &pp_tps);
        stop_telem.store(true, std::memory_order_relaxed);
        telem_thr.join();

        std::printf("[BENCH-PREFILL] pp%d (M=%u, WY_GDN=%s, 0 SOLVE_TRI): %.2f tok/s (%.2f ms total) | next_tok=%d\n",
                    bench_prefill, prefill_chunk, use_wy_gdn ? "ON" : "OFF", pp_tps,
                    1000.0 * bench_prefill / std::max(pp_tps, 1e-9), last_p);
        const char* bdfs[2] = {"card1 (<pci-45> x8 )", "card2 (<pci-48> x16)"};
        for (int g = 0; g < 2; ++g) {
            int n = std::max(1, telem[g].samples);
            std::printf("  [TELEM] %s [n=%2d]: Pwr avg=%5.1fW max=%5.1fW | TMem avg=%4.1fC max=%4.1fC | SCLK avg=%4.0f (min=%4.0f max=%4.0f) MHz | MCLK=%.0f MHz\n",
                        bdfs[g], telem[g].samples, telem[g].pwr_sum / n, telem[g].pwr_max,
                        telem[g].tmem_sum / n, telem[g].tmem_max,
                        telem[g].sclk_sum / n, telem[g].sclk_min < 1e8 ? telem[g].sclk_min : 0.0, telem[g].sclk_max,
                        telem[g].mclk_last);
        }
        return 0;
    }

    if (soak_seconds > 0) {
        std::printf("[SOAK] Starting %d-second continuous full-arena prefill + %s decode soak...\n",
                    soak_seconds, model.has_mtp() ? "MTP" : "unspeculated");
        std::vector<int32_t> pp512(512);
        for (int i = 0; i < 512; ++i) pp512[i] = prompt_toks[i % prompt_toks.size()];
        std::vector<int32_t> ref_out;
        std::vector<int32_t> ref_drafts;
        auto t_start = std::chrono::steady_clock::now();
        int iters = 0;
        double sum_pp = 0.0, sum_tg = 0.0;
        while (std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count() < soak_seconds) {
            double pp_tps = 0.0;
            (void) run_prefill_batch(pp512, false, false, &pp_tps);
            sum_pp += pp_tps;
            double tg_tps = 0.0;
            std::vector<int32_t> got;
            MtpStats ms{};
            if (model.has_mtp()) {
                got = run_prompt_mtp(prompt_toks, 129, &ms);
                tg_tps = ms.tps;
            } else {
                runner.reset_state();
                uint32_t pos = 0;
                std::vector<int32_t> hist;
                int32_t lp = -1;
                for (size_t i = 0; i < prompt_toks.size(); ++i) {
                    lp = runner.step_token(prompt_toks[i], pos++, i >= 1 ? hist[i-1] : -1, i >= 2 ? hist[i-2] : -1, i + 1 == prompt_toks.size());
                    hist.push_back(prompt_toks[i]);
                }
                got.push_back(lp);
                auto d0 = std::chrono::steady_clock::now();
                for (int s = 1; s < 129; ++s) {
                    int32_t tok = got.back();
                    int32_t nxt = runner.step_token(tok, pos++, hist.back(), hist.size() >= 2 ? hist[hist.size()-2] : -1, true);
                    hist.push_back(tok); got.push_back(nxt);
                }
                tg_tps = 128.0 / std::chrono::duration<double>(std::chrono::steady_clock::now() - d0).count();
            }
            sum_tg += tg_tps;
            if (iters == 0) {
                ref_out = got;
                ref_drafts = ms.draft_trace;
                std::printf("[SOAK] iter=0 | pp512=%.1f tok/s | tg128=%.1f tok/s | ref_len=%zu drafts=%zu first4=%d,%d,%d,%d\n",
                            pp_tps, tg_tps, ref_out.size(), ref_drafts.size(),
                            ref_out.size() > 0 ? ref_out[0] : -1, ref_out.size() > 1 ? ref_out[1] : -1,
                            ref_out.size() > 2 ? ref_out[2] : -1, ref_out.size() > 3 ? ref_out[3] : -1);
                std::fflush(stdout);
            } else if (got != ref_out) {
                size_t first_diff = 0;
                while (first_diff < got.size() && first_diff < ref_out.size() && got[first_diff] == ref_out[first_diff]) ++first_diff;
                size_t first_ddiff = 0;
                while (first_ddiff < ms.draft_trace.size() && first_ddiff < ref_drafts.size() && ms.draft_trace[first_ddiff] == ref_drafts[first_ddiff]) ++first_ddiff;
                std::fprintf(stderr, "[SOAK] FATAL: non-deterministic output mismatch at iter %d (first_diff=%zu/%zu: ref=%d got=%d | first_draft_diff=%zu/%zu: ref=%d got=%d)!\n",
                             iters, first_diff, ref_out.size(),
                             first_diff < ref_out.size() ? ref_out[first_diff] : -1,
                             first_diff < got.size() ? got[first_diff] : -1,
                             first_ddiff, ref_drafts.size(),
                             first_ddiff < ref_drafts.size() ? ref_drafts[first_ddiff] : -1,
                             first_ddiff < ms.draft_trace.size() ? ms.draft_trace[first_ddiff] : -1);
                return 3;
            }
            ++iters;
            double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
            if (iters % 5 == 0 || el >= soak_seconds) {
                std::printf("[SOAK] iter=%d elapsed=%.1fs/%ds | avg_pp512=%.1f tok/s | avg_tg128=%.1f tok/s | deterministic=PASS\n",
                            iters, el, soak_seconds, sum_pp / iters, sum_tg / iters);
                std::fflush(stdout);
            }
        }
        std::printf("[SOAK] COMPLETE: %d iterations in %.1fs | deterministic=PASS\n",
                    iters, std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count());
        return 0;
    }

    auto run_prompt = [&](const std::vector<int32_t>& ptoks, int n_gen, double* out_tps,
                          bool run_profile, StageTimingsUs* out_tm) -> std::vector<int32_t> {
        runner.reset_state();
        int32_t last_pred = -1;
        uint32_t pos = 0;
        std::vector<int32_t> history;
        for (size_t i = 0; i < ptoks.size(); ++i) {
            int32_t prev1 = (history.size() >= 1) ? history[history.size() - 1] : -1;
            int32_t prev2 = (history.size() >= 2) ? history[history.size() - 2] : -1;
            bool need_logit = (i + 1 == ptoks.size());
            last_pred = runner.step_token(ptoks[i], pos++, prev1, prev2, need_logit, false, nullptr);
            history.push_back(ptoks[i]);
        }
        std::vector<int32_t> gen_toks;
        gen_toks.push_back(last_pred);
        auto t0 = std::chrono::steady_clock::now();
        for (int step = 1; step < n_gen; ++step) {
            int32_t tok = gen_toks.back();
            int32_t prev1 = (history.size() >= 1) ? history[history.size() - 1] : -1;
            int32_t prev2 = (history.size() >= 2) ? history[history.size() - 2] : -1;
            int32_t nxt = runner.step_token(tok, pos++, prev1, prev2, true, false, nullptr);
            history.push_back(tok);
            gen_toks.push_back(nxt);
        }
        auto t1 = std::chrono::steady_clock::now();
        double sec = std::chrono::duration<double>(t1 - t0).count();
        if (out_tps) *out_tps = (n_gen > 1) ? ((n_gen - 1) / sec) : 0.0;
        if (run_profile && out_tm) {
            int32_t tok = gen_toks.back();
            int32_t prev1 = (history.size() >= 1) ? history[history.size() - 1] : -1;
            int32_t prev2 = (history.size() >= 2) ? history[history.size() - 2] : -1;
            (void) runner.step_token(tok, pos++, prev1, prev2, true, true, out_tm);
        }
        return gen_toks;
    };

    if (do_bench_suffix) {
        // Priority 3: Model-Free Zero-VRAM SuffixDecoding + AdaptiveMoEGovernor A/B vs Raw M=1 (NO --mtp!)
        // Repetitive Python code & repetitive text prompts to verify lossless parity & real speedup
        struct SuffixCase { const char* name; std::vector<int32_t> prompt; int n_gen; };
        const std::vector<SuffixCase> scases = {
            {"repetitive_code",
             {727, 51184, 1393, 1590, 198, 262, 413, 307, 606, 220, 15, 25, 198, 285, 460, 220, 16, 198,
              262, 745, 25, 198, 285, 460, 307, 348, 51184, 1393, 12, 16, 8, 271,
              727, 51184, 1393, 1590, 198},
             96},
            {"repetitive_list",
             {760, 6511, 314, 9338, 369, 11751, 13, 561, 6511, 314, 9564, 369, 19241, 13,
              561, 6511, 314, 14898, 369},
             96},
        };
        vegajet::spec::SuffixDecodingEngine sde(1.0, 0.25);
        int all_ok = 1;
        for (const auto& sc : scases) {
            // 1. Raw M=1 baseline
            double raw_tps = 0.0;
            auto raw_out = run_prompt(sc.prompt, sc.n_gen, &raw_tps, false, nullptr);

            // 2. Zero-VRAM SuffixDecoding + AdaptiveMoeGovernor (NO MTP!)
            runner.reset_state();
            sde.reset_request(sc.prompt);
            vegajet::spec::AdaptiveMoeGovernor gov(4u, 1000.0 / std::max(1.0, raw_tps), 0.52, 16u);
            uint32_t pos = 0;
            std::vector<int32_t> history;
            int32_t lp = -1;
            for (size_t i = 0; i < sc.prompt.size(); ++i) {
                int32_t p1 = (history.size() >= 1) ? history[history.size() - 1] : -1;
                int32_t p2 = (history.size() >= 2) ? history[history.size() - 2] : -1;
                lp = runner.step_token(sc.prompt[i], pos++, p1, p2, i + 1 == sc.prompt.size());
                history.push_back(sc.prompt[i]);
            }
            std::vector<int32_t> spec_out;
            spec_out.push_back(lp);
            sde.on_committed({lp});
            uint64_t drafted_tot = 0, accepted_tot = 0, suffix_hits = 0, raw_steps = 0;
            auto t0 = std::chrono::steady_clock::now();
            while (static_cast<int>(spec_out.size()) < sc.n_gen) {
                const uint32_t rem = static_cast<uint32_t>(sc.n_gen - static_cast<int>(spec_out.size()));
                std::vector<int32_t> ctx = history;
                ctx.push_back(spec_out.back());
                uint32_t k_gov = gov.select_k(1.0, 0.0);
                uint32_t max_k = std::min<uint32_t>({k_gov, 4u, (rem > 1u) ? (rem - 1u) : 0u});
                vegajet::spec::SuffixDraftResult dr{};
                if (max_k > 0u) dr = sde.query_suffix(ctx, max_k);
                if (dr.tokens.empty()) {
                    // Fallback smoothly to raw M=1 step (sync ring slot -> 0 once if needed, ZERO speculative penalty!)
                    runner.sync_ring_to_slot0();
                    int32_t tok = spec_out.back();
                    int32_t p1 = (history.size() >= 1) ? history[history.size() - 1] : -1;
                    int32_t p2 = (history.size() >= 2) ? history[history.size() - 2] : -1;
                    int32_t nxt = runner.step_token(tok, pos++, p1, p2, true);
                    history.push_back(tok);
                    spec_out.push_back(nxt);
                    sde.on_committed({nxt});
                    ++raw_steps;
                } else {
                    ++suffix_hits;
                    const uint32_t dk = static_cast<uint32_t>(dr.tokens.size());
                    std::vector<int32_t> v_toks;
                    v_toks.reserve(1u + dk);
                    v_toks.push_back(spec_out.back());
                    for (int32_t dt : dr.tokens) v_toks.push_back(dt);
                    std::vector<int32_t> t_preds;
                    auto tv0 = std::chrono::steady_clock::now();
                    runner.step_batch(v_toks, pos, history, true, true, false, t_preds);
                    double vms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tv0).count();
                    uint32_t acc = 0;
                    while (acc < dk && t_preds[acc] == dr.tokens[acc]) ++acc;
                    drafted_tot  += dk;
                    accepted_tot += acc;
                    gov.record_cycle(vegajet::spec::GovernorSample{dk, acc, vms, 2.5, 0.0});

                    history.push_back(spec_out.back());
                    std::vector<int32_t> newly_committed;
                    for (uint32_t j = 0; j < acc; ++j) {
                        spec_out.push_back(dr.tokens[j]);
                        history.push_back(dr.tokens[j]);
                        newly_committed.push_back(dr.tokens[j]);
                    }
                    if (static_cast<int>(spec_out.size()) < sc.n_gen) {
                        spec_out.push_back(t_preds[acc]);
                        newly_committed.push_back(t_preds[acc]);
                    }
                    sde.on_committed(newly_committed);
                    const uint32_t n_commit = acc + 1u;
                    runner.ring_head = (runner.ring_head + n_commit) % kGdnRingSlots;
                    pos += n_commit;
                }
            }
            double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            double suf_tps = (sc.n_gen - 1) / std::max(sec, 1e-9);
            int first_diff = -1;
            for (int i = 0; i < sc.n_gen; ++i) {
                if (spec_out[i] != raw_out[i]) { first_diff = i; break; }
            }
            if (first_diff != -1) all_ok = 0;
            std::printf("[SUFFIX-DECODE %-15s] raw=%.2f tok/s | suffix=%.2f tok/s (%.2fx) | lossless=%s (first_diff=%d) | hits=%llu raw_steps=%llu accept=%llu/%llu | 0 B VRAM\n",
                        sc.name, raw_tps, suf_tps, suf_tps / std::max(raw_tps, 1e-6),
                        (first_diff == -1) ? "EXACT" : "DIFF", first_diff,
                        static_cast<unsigned long long>(suffix_hits), static_cast<unsigned long long>(raw_steps),
                        static_cast<unsigned long long>(accepted_tot), static_cast<unsigned long long>(drafted_tot));
        }
        return all_ok ? 0 : 2;
    }

    if (do_suite) {
        struct GoldenCase {
            const char* name;
            std::vector<int32_t> prompt;
            std::vector<int32_t> expected;
        };
        const std::vector<GoldenCase> cases = {
            {"simple",
             {760, 6511, 314, 9338, 369},
             {11751, 13, 561, 6511, 314, 9564, 369, 19241, 13, 561, 6511, 314, 14898, 369, 21047, 13,
              561, 6511, 314, 17163, 369, 23327, 13, 561, 6511, 314, 32208, 369, 77916, 13, 561, 6511}},
            {"code",
             {727, 51184, 1393, 1590, 198},
             {262, 413, 307, 606, 220, 15, 25, 198, 285, 460, 220, 16, 198, 262, 745, 25,
              198, 285, 460, 307, 348, 51184, 1393, 12, 16, 8, 271, 727, 1822, 4406, 198, 262}},
            {"math",
             {248045, 846, 198, 3710, 369, 220, 23, 19, 348, 220, 18, 593, 220, 17, 30, 21134, 3413, 284, 943, 13, 248046, 198, 248045, 74455, 198, 248068, 198},
             {760, 1156, 6587, 264, 4145, 33633, 21261, 25, 220, 23, 19, 348, 220, 18, 593, 220,
              17, 13, 271, 23, 19, 348, 220, 18, 283, 220, 17, 20, 17, 198, 17, 20}},
        };

        int total_match = 0, total_toks = 0;
        for (const auto& c : cases) {
            double tps = 0.0;
            auto got = run_prompt(c.prompt, static_cast<int>(c.expected.size()), &tps, false, nullptr);
            int match = 0;
            int first_diff = -1;
            for (size_t i = 0; i < c.expected.size(); ++i) {
                if (got[i] == c.expected[i]) ++match;
                else if (first_diff < 0) first_diff = static_cast<int>(i);
            }
            total_match += match;
            total_toks += static_cast<int>(c.expected.size());
            std::printf("[GOLDEN %-6s] %d/%zu exact match (first_diff=%d) | %.2f tok/s\n",
                        c.name, match, c.expected.size(), first_diff, tps);
            if (first_diff >= 0) {
                std::printf("  expected[%d]=%d got[%d]=%d\n", first_diff, c.expected[first_diff], first_diff, got[first_diff]);
                if (do_profile) {
                    // Re-run up to first_diff to inspect exact GPU top-5 vocab block logits & top-2 delta!
                    auto rr = run_prompt(c.prompt, first_diff + 1, nullptr, false, nullptr);
                    std::printf("  [LOGIT-DIFF %s[%d]] deterministic_rerun=%s (rerun_tok=%d vs orig_got=%d)\n",
                                c.name, first_diff, (rr.back() == got[first_diff]) ? "EXACT" : "MISMATCH",
                                rr.back(), got[first_diff]);
                    std::vector<std::pair<float, int32_t>> cands;
                    cands.reserve(2 * Qwen4ExpRunner::kVocabBlocks);
                    for (size_t g = 0; g < 2; ++g) {
                        size_t off = (g == 0) ? Qwen4ExpRunner::kArgmaxOff0 : Qwen4ExpRunner::kArgmaxOff1;
                        const float* vals  = reinterpret_cast<const float*>(runner.pin_host + off);
                        const int32_t* ids = reinterpret_cast<const int32_t*>(runner.pin_host + off + Qwen4ExpRunner::kArgmaxIdOff);
                        for (uint32_t bi = 0; bi < Qwen4ExpRunner::kVocabBlocks; ++bi) {
                            if (ids[bi] >= 0) cands.emplace_back(vals[bi], ids[bi]);
                        }
                    }
                    std::sort(cands.begin(), cands.end(), [](const auto& a, const auto& b) {
                        return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
                    });
                    std::printf("  [LOGIT-DIFF %s[%d]] Top-5 GPU %s logits:", c.name, first_diff,
                                (model.output_weight(0).type == QwenQuantType::Q8_0) ? "VJ_Q8" : "Q6_K");
                    for (int k = 0; k < 5 && k < static_cast<int>(cands.size()); ++k) {
                        std::printf(" #%d:id=%d(%s)=%.4f", k + 1, cands[k].second,
                                    model.decode_token(cands[k].second).c_str(), cands[k].first);
                    }
                    std::printf("\n");
                    if (cands.size() >= 2) {
                        std::printf("  [LOGIT-DIFF %s[%d]] top1-top2 delta = %.5f (top1=%d vs top2=%d)\n",
                                    c.name, first_diff, cands[0].first - cands[1].first, cands[0].second, cands[1].second);
                    }
                    int exp_id = c.expected[first_diff];
                    for (size_t k = 0; k < cands.size(); ++k) {
                        if (cands[k].second == exp_id) {
                            std::printf("  [LOGIT-DIFF %s[%d]] expected id=%d(%s) rank=#%zu logit=%.4f (delta vs top1 = %.5f)\n",
                                        c.name, first_diff, exp_id, model.decode_token(exp_id).c_str(),
                                        k + 1, cands[k].first, cands[0].first - cands[k].first);
                            break;
                        }
                    }
                }
            }
        }
        std::printf("[GOLDEN TOTAL] %d/%d exact token parity vs llama-qwen4exp-mtp\n", total_match, total_toks);

        // tg128 benchmark on simple prompt
        double tg128_tps = 0.0;
        auto unspec_tg128 = run_prompt(cases[0].prompt, 129, &tg128_tps, false, nullptr);
        std::printf("[BENCH] Bare-Metal /dev/kfd TP=2 tg128: %.2f tok/s (%.2f ms/tok) | Roofline=%.1f%%\n",
                    tg128_tps, (tg128_tps > 0.0) ? (1000.0 / tg128_tps) : 0.0, 100.0 * tg128_tps / 332.0);
        if (model.has_mtp()) {
            std::printf("\n=== Step 4: Built-in MTP + 6-Slot GDN Ring + EVICT Batched Verify (draft_k=%u) ===\n", draft_k);
            int lossless_ok = 1;
            for (const auto& c : cases) {
                auto ref_u = run_prompt(c.prompt, static_cast<int>(c.expected.size()), nullptr, false, nullptr);
                MtpStats ms{};
                auto got_m = run_prompt_mtp(c.prompt, static_cast<int>(c.expected.size()), &ms);
                int exact = 0, fdiff = -1;
                for (size_t i = 0; i < ref_u.size(); ++i) {
                    if (got_m[i] == ref_u[i]) ++exact;
                    else if (fdiff < 0) fdiff = static_cast<int>(i);
                }
                if (exact != static_cast<int>(ref_u.size())) lossless_ok = 0;
                std::printf("[MTP %-6s] lossless_vs_unspec=%d/%zu (first_diff=%d) | accept=%.1f%% (%u/%u) | tok/cyc=%.2f | %.2f tok/s\n",
                            c.name, exact, ref_u.size(), fdiff, ms.accept_rate, ms.total_accepted, ms.total_drafted, ms.mean_toks_per_cycle, ms.tps);
                if (fdiff >= 0) {
                    std::printf("  diff[%d]: unspec=%d vs mtp=%d (golden=%d)\n", fdiff, ref_u[fdiff], got_m[fdiff], c.expected[fdiff]);
                }
            }
            MtpStats ms128{}, ms512{};
            auto mtp_tg128 = run_prompt_mtp(cases[0].prompt, 129, &ms128);
            int m128_exact = 0, m128_fdiff = -1;
            for (size_t i = 0; i < unspec_tg128.size(); ++i) {
                if (mtp_tg128[i] == unspec_tg128[i]) ++m128_exact;
                else if (m128_fdiff < 0) m128_fdiff = static_cast<int>(i);
            }
            std::printf("[BENCH-MTP] tg128: %.2f tok/s | accept=%.1f%% | tok/cyc=%.2f | lossless=%d/129 (first_diff=%d)\n",
                        ms128.tps, ms128.accept_rate, ms128.mean_toks_per_cycle, m128_exact, m128_fdiff);
            if (m128_fdiff >= 0) {
                std::printf("  tg128 diff[%d]: unspec=%d vs mtp=%d\n", m128_fdiff, unspec_tg128[m128_fdiff], mtp_tg128[m128_fdiff]);
            }

            // Dump ZERO-OVERHEAD 25 MHz s_memrealtime() unsynced trace + mean unique experts from real tg128 M=K+1 verify!
            {
                uint32_t nu_stats[16] = {};
                rt.download_from_vram(0, nu_stats, model.state(0).moe_n_uniq_va, sizeof(nu_stats));
                double mean_nuniq = (nu_stats[2] > 0u) ? (static_cast<double>(nu_stats[1]) / nu_stats[2]) : 0.0;
                std::printf("\n=== UNSYNCED M=%u VERIFY HARDWARE s_memrealtime() TRACE (last tg128 cycle, 25 MHz = 40ns/tick) ===\n", draft_k + 1u);
                std::printf("  [EVICT] Mean unique experts/layer: %.2f / %u (vs 10 at M=1; %.2fx weight reuse across M=%u)\n",
                            mean_nuniq, (draft_k + 1u) * 10u,
                            (mean_nuniq > 0.0) ? ((draft_k + 1u) * 10.0 / mean_nuniq) : 0.0, draft_k + 1u);
                for (size_t g = 0; g < 2; ++g) {
                    std::vector<uint64_t> tr(128 * 8, 0);
                    rt.download_from_vram(g, tr.data(), model.state(g).super_trace_va, tr.size() * sizeof(uint64_t));
                    const double us_pt = 0.04;
                    double ar_ms = 0, norm_ms = 0, hcdn_ms = 0, hcup_ms = 0;
                    double gdn_ms = 0, qsa_ms = 0, moe_ms = 0, l0_tail_ms = 0;
                    int n_ar = 0, n_hc = 0, n_gdn = 0, n_qsa = 0, n_moe = 0;
                    for (uint32_t s = 0; s <= 96u; ++s) {
                        const uint64_t* r = &tr[s * 8u];
                        if (r[7] != s || r[4] < r[0]) continue;
                        n_hc++;
                        if (r[1] > r[0]) { ar_ms += (r[1] - r[0]) * us_pt / 1000.0; n_ar++; }
                        norm_ms += (r[2] - r[1]) * us_pt / 1000.0;
                        hcdn_ms += (r[3] - r[2]) * us_pt / 1000.0;
                        hcup_ms += (r[4] - r[3]) * us_pt / 1000.0;
                        if (s < 96u) {
                            const uint64_t* rn = &tr[(s + 1u) * 8u];
                            if (rn[7] == s + 1u && rn[0] >= r[4]) {
                                double gap_ms = (rn[0] - r[4]) * us_pt / 1000.0;
                                uint32_t il = s / 2u;
                                if ((s & 1u) == 0u) {
                                    if (model.layer(0, il).is_recr) { gdn_ms += gap_ms; n_gdn++; }
                                    else { qsa_ms += gap_ms; n_qsa++; }
                                } else {
                                    if (il == 0u) { l0_tail_ms += gap_ms; }
                                    else { moe_ms += gap_ms; n_moe++; }
                                }
                            }
                        }
                    }
                    double span_ms = (tr[96u * 8u + 4u] > tr[0]) ? ((tr[96u * 8u + 4u] - tr[0]) * us_pt / 1000.0) : 0.0;
                    double hc_tot  = norm_ms + hcdn_ms + hcup_ms;
                    std::printf("  GPU %zu (M=%llu | span hc0..hc96 = %.2f ms | slots=%d, ar=%d):\n",
                                g, static_cast<unsigned long long>(tr[6]), span_ms, n_hc, n_ar);
                    std::printf("    AllReduce (95x fused)   : %6.2f ms (%4.1f%%) | %.1f us/call\n", ar_ms, 100.0 * ar_ms / std::max(span_ms, 1e-6), n_ar ? ar_ms * 1000.0 / n_ar : 0.0);
                    std::printf("    HC Mix (97x Norm/Dn/Up) : %6.2f ms (%4.1f%%) | Norm=%.2f Dn=%.2f Up=%.2f ms\n", hc_tot, 100.0 * hc_tot / std::max(span_ms, 1e-6), norm_ms, hcdn_ms, hcup_ms);
                    std::printf("    GDN (36L unsynced)      : %6.2f ms (%4.1f%%) | %.1f us/layer\n", gdn_ms, 100.0 * gdn_ms / std::max(span_ms, 1e-6), n_gdn ? gdn_ms * 1000.0 / n_gdn : 0.0);
                    std::printf("    QSA (12L unsynced)      : %6.2f ms (%4.1f%%) | %.1f us/layer\n", qsa_ms, 100.0 * qsa_ms / std::max(span_ms, 1e-6), n_qsa ? qsa_ms * 1000.0 / n_qsa : 0.0);
                    std::printf("    MoE (47L L1..L47)       : %6.2f ms (%4.1f%%) | %.1f us/layer\n", moe_ms, 100.0 * moe_ms / std::max(span_ms, 1e-6), n_moe ? moe_ms * 1000.0 / n_moe : 0.0);
                    std::printf("    L0 MoE+AR+L1 PLE        : %6.2f ms (%4.1f%%)\n", l0_tail_ms, 100.0 * l0_tail_ms / std::max(span_ms, 1e-6));
                }
            }

            // Sample live hwmon telemetry (sclk, mclk, socclk, power1_input, TMem) every 20 ms DURING active tg512 M=K+1 verify!
            struct GpuTelem {
                int samples = 0;
                double pwr_sum = 0, pwr_max = 0;
                double tmem_sum = 0, tmem_max = 0;
                double sclk_sum = 0, sclk_min = 1e9, sclk_max = 0;
                double mclk_last = 0, soc_last = 0;
            };
            GpuTelem telem[2];
            std::atomic<bool> stop_telem{false};
            auto read_num = [](const std::string& p) -> double {
                std::ifstream f(p);
                double v = 0.0;
                if (f >> v) return v;
                return -1.0;
            };
            std::thread telem_thr([&]() {
                const char* pci_devs[2] = {"/sys/bus/pci/devices/<pci-45>/hwmon/", "/sys/bus/pci/devices/<pci-48>/hwmon/"};
                std::string hwmons[2];
                for (int g = 0; g < 2; ++g) {
                    for (int h = 0; h < 32; ++h) {
                        std::string cand = std::string(pci_devs[g]) + "hwmon" + std::to_string(h) + "/";
                        std::ifstream probe(cand + "power1_input");
                        if (probe.good()) { hwmons[g] = cand; break; }
                    }
                }
                while (!stop_telem.load(std::memory_order_relaxed)) {
                    for (int g = 0; g < 2; ++g) {
                        if (hwmons[g].empty()) continue;
                        std::string hw = hwmons[g];
                        double pw = read_num(hw + "power1_input") * 1e-6;
                        double tm = read_num(hw + "temp3_input")  * 1e-3;
                        double sc = read_num(hw + "freq1_input")  * 1e-6;
                        double mc = read_num(hw + "freq2_input")  * 1e-6;
                        if (pw > 0.0 && tm > 0.0 && sc > 0.0) {
                            telem[g].samples++;
                            telem[g].pwr_sum += pw; if (pw > telem[g].pwr_max) telem[g].pwr_max = pw;
                            telem[g].tmem_sum += tm; if (tm > telem[g].tmem_max) telem[g].tmem_max = tm;
                            telem[g].sclk_sum += sc; if (sc < telem[g].sclk_min) telem[g].sclk_min = sc; if (sc > telem[g].sclk_max) telem[g].sclk_max = sc;
                            telem[g].mclk_last = mc; telem[g].soc_last = 971.0;
                        }
                    }
                    std::this_thread::sleep_for(std::chrono::milliseconds(100));
                }
            });
            (void) run_prompt_mtp(cases[0].prompt, 513, &ms512);
            stop_telem.store(true, std::memory_order_relaxed);
            telem_thr.join();
            std::printf("[BENCH-MTP] tg512: %.2f tok/s | accept=%.1f%% | tok/cyc=%.2f | lossless_suite=%s\n",
                        ms512.tps, ms512.accept_rate, ms512.mean_toks_per_cycle, lossless_ok ? "PASS" : "DIFF");
            {
                uint32_t nu_stats[16] = {};
                rt.download_from_vram(0, nu_stats, model.state(0).moe_n_uniq_va, sizeof(nu_stats));
                double mean_nuniq = (nu_stats[2] > 0u) ? (static_cast<double>(nu_stats[1]) / nu_stats[2]) : 0.0;
                std::vector<uint64_t> tr(128 * 8, 0);
                rt.download_from_vram(0, tr.data(), model.state(0).super_trace_va, tr.size() * sizeof(uint64_t));
                const double us_pt = 0.04;
                double ar_ms=0, hc_ms=0, gdn_ms=0, qsa_ms=0, moe_ms=0;
                for (uint32_t s = 0; s <= 96u; ++s) {
                    const uint64_t* r = &tr[s * 8u];
                    if (r[7] != s || r[4] < r[0]) continue;
                    if (r[1] > r[0]) ar_ms += (r[1] - r[0]) * us_pt / 1000.0;
                    hc_ms += (r[4] - r[1]) * us_pt / 1000.0;
                    if (s < 96u) {
                        const uint64_t* rn = &tr[(s + 1u) * 8u];
                        if (rn[7] == s + 1u && rn[0] >= r[4]) {
                            double gap_ms = (rn[0] - r[4]) * us_pt / 1000.0;
                            uint32_t il = s / 2u;
                            if ((s & 1u) == 0u) { if (model.layer(0, il).is_recr) gdn_ms += gap_ms; else qsa_ms += gap_ms; }
                            else if (il > 0u) moe_ms += gap_ms;
                        }
                    }
                }
                double span_ms = (tr[96u * 8u + 4u] > tr[0]) ? ((tr[96u * 8u + 4u] - tr[0]) * us_pt / 1000.0) : 0.0;
                std::printf("  [tg512 GPU0 TRACE] span=%.2f ms | nuniq=%.2f/50 | AR=%.2f HC=%.2f GDN=%.2f QSA=%.2f MoE=%.2f ms\n",
                            span_ms, mean_nuniq, ar_ms, hc_ms, gdn_ms, qsa_ms, moe_ms);
            }
            const char* bdfs[2] = {"card1 (<pci-45> x8 )", "card2 (<pci-48> x16)"};
            std::printf("=== LIVE TELEMETRY DURING ACTIVE M=%u VERIFY (tg512, 20ms poll) ===\n", draft_k + 1u);
            for (int g = 0; g < 2; ++g) {
                int n = std::max(1, telem[g].samples);
                std::printf("  %s [n=%3d]: Pwr avg=%5.1fW max=%5.1fW | TMem avg=%4.1fC max=%4.1fC | SCLK avg=%4.0f (min=%4.0f max=%4.0f) MHz | MCLK=%.0f | SOCCLK=%.0f MHz\n",
                            bdfs[g], telem[g].samples, telem[g].pwr_sum / n, telem[g].pwr_max,
                            telem[g].tmem_sum / n, telem[g].tmem_max,
                            telem[g].sclk_sum / n, telem[g].sclk_min < 1e8 ? telem[g].sclk_min : 0.0, telem[g].sclk_max,
                            telem[g].mclk_last, telem[g].soc_last);
            }
            double pp_tps = 0.0;
            int32_t wy_simple = run_prefill_batch(cases[0].prompt, true, false, &pp_tps);
            int32_t wy_math   = run_prefill_batch(cases[2].prompt, true, false, nullptr);
            std::printf("[WY-PREFILL PARITY] simple=%d (exp %d %s) | math=%d (exp %d %s)\n",
                        wy_simple, cases[0].expected[0], wy_simple == cases[0].expected[0] ? "EXACT" : "DIFF",
                        wy_math,   cases[2].expected[0], wy_math   == cases[2].expected[0] ? "EXACT" : "DIFF");
            if (do_profile) {
                StageTimingsUs btm{};
                std::vector<int32_t> bp;
                std::vector<int32_t> m5 = {760, 6511, 314, 9338, 369};
                runner.reset_state();
                runner.step_batch(m5, 0, {}, true, true, false, bp, true, &btm);
                std::printf("\n=== Batched M=5 Verify Synchronized Stage Profile (48 layers, TP=2) ===\n");
                std::printf("  Host Emb+PLE        : %8.2f ms\n", btm.emb_ple_host / 1000.0);
                std::printf("  Hyper-Connections   : %8.2f ms\n", btm.hc_ops / 1000.0);
                std::printf("  GDN Projections     : %8.2f ms\n", btm.gdn_proj / 1000.0);
                std::printf("  GDN Conv+Recurrence : %8.2f ms\n", btm.gdn_recur / 1000.0);
                std::printf("  QSA Attention       : %8.2f ms\n", btm.qsa_attn / 1000.0);
                std::printf("  MoE Router          : %8.2f ms\n", btm.moe_router / 1000.0);
                std::printf("  MoE Top10+EVICT     : %8.2f ms\n", btm.moe_top10 / 1000.0);
                std::printf("  MoE Experts GU      : %8.2f ms\n", btm.moe_gu / 1000.0);
                std::printf("  MoE Shared GU       : %8.2f ms\n", btm.moe_shgu / 1000.0);
                std::printf("  MoE Experts Down    : %8.2f ms\n", btm.moe_down / 1000.0);
                std::printf("  TP=2 AllReduce      : %8.2f ms\n", btm.allreduce / 1000.0);
                std::printf("  Vocab Head Q6_K     : %8.2f ms\n", btm.vocab_head / 1000.0);
                std::printf("  Batched M=5 SyncTot : %8.2f ms\n", btm.total / 1000.0);
            }
        }
        if (do_profile && !model.has_mtp()) {
            // Dump EXACT ZERO-OVERHEAD 25 MHz s_memrealtime() breakdown across ALL 103 M=1 dispatches of the last tg128 token!
            const double us_per_tick = 0.04; // Vega 20 s_memrealtime = 25 MHz (40 ns/tick)
            const double wall_ms = (tg128_tps > 0.0) ? (1000.0 / tg128_tps) : (runner.last_step_wall_us / 1000.0);
            const double host_ple_ms = runner.last_host_ple_us / 1000.0;
            for (size_t g = 0; g < 2; ++g) {
                std::vector<uint64_t> tr(128 * 16, 0);
                rt.download_from_vram(g, tr.data(), model.state(g).super_trace_va, tr.size() * sizeof(uint64_t));

                const uint64_t* r_init  = &tr[96u  * 16u];
                const uint64_t* r_l0ar  = &tr[97u  * 16u];
                const uint64_t* r_hchd  = &tr[101u * 16u];
                const uint64_t* r_voc   = &tr[102u * 16u];
                const uint64_t* r_l1gdn = &tr[2u   * 16u];

                double gpu_span_ms = (r_voc[9] > r_init[0]) ? ((r_voc[9] - r_init[0]) * us_per_tick / 1000.0) : 0.0;
                double init_ms  = (r_init[9] > r_init[0]) ? ((r_init[9] - r_init[0]) * us_per_tick / 1000.0) : 0.0;
                double l0ar_ms  = (r_l0ar[9] > r_l0ar[0]) ? ((r_l0ar[9] - r_l0ar[0]) * us_per_tick / 1000.0) : 0.0;
                double ple_win_ms = (r_l1gdn[0] > r_l0ar[9]) ? ((r_l1gdn[0] - r_l0ar[9]) * us_per_tick / 1000.0) : 0.0;
                double hchd_ar_ms = (r_hchd[1] > r_hchd[0]) ? ((r_hchd[1] - r_hchd[0]) * us_per_tick / 1000.0) : 0.0;
                double hchd_hc_ms = (r_hchd[9] > r_hchd[1]) ? ((r_hchd[9] - r_hchd[1]) * us_per_tick / 1000.0) : 0.0;
                double vocab_ms = (r_voc[9] > r_voc[0]) ? ((r_voc[9] - r_voc[0]) * us_per_tick / 1000.0) : 0.0;

                // Aggregate all 96 super-kernels (slots 0..95)
                struct Acc { int n=0; double p[11]{}; };
                Acc gdn{}, qsa{}, m2{}, m3{}, m4{}, mq2{};
                double sum_ar_ms = l0ar_ms + hchd_ar_ms;
                double sum_hc_ms = hchd_hc_ms;
                double sum_gdn_ms = 0.0, sum_qsa_ms = 0.0;
                double sum_moe_rtr_ms = 0.0, sum_moe_top10_ms = 0.0;
                double sum_moe_iq2s_ms = 0.0, sum_moe_iq3x_ms = 0.0, sum_moe_iq4x_ms = 0.0;
                double sum_moe_dn_iq4nl_ms = 0.0, sum_moe_dn_q2_0_ms = 0.0;
                double sum_super_k_ms = 0.0;
                double sum_super_gap_ms = 0.0;
                int n_gaps = 0;

                for (uint32_t s = 0u; s < 96u; ++s) {
                    const uint64_t* r = &tr[s * 16u];
                    uint64_t kind = r[14];
                    if (kind == 0ULL || r[9] < r[0]) continue;
                    double d01 = (r[1] >= r[0]) ? (r[1] - r[0]) * us_per_tick : 0.0; // AR
                    double d12 = (r[2] >= r[1]) ? (r[2] - r[1]) * us_per_tick : 0.0; // Norm+B1
                    double d23 = (r[3] >= r[2]) ? (r[3] - r[2]) * us_per_tick : 0.0; // HCDn+B2
                    double d34 = (r[4] >= r[3]) ? (r[4] - r[3]) * us_per_tick : 0.0; // HCUp||Inj+B3
                    double d45 = (r[5] >= r[4]) ? (r[5] - r[4]) * us_per_tick : 0.0; // QKVZ / QKV / Rtr||ShGU
                    double d56 = (r[6] >= r[5]) ? (r[6] - r[5]) * us_per_tick : 0.0; // Conv / RoPE / Top10
                    double d67 = (r[7] >= r[6]) ? (r[7] - r[6]) * us_per_tick : 0.0; // Rec  / Attn / MoE GU
                    double d78 = (r[8] >= r[7]) ? (r[8] - r[7]) * us_per_tick : 0.0; // Gate / Red  / 0
                    double d89 = (r[9] >= r[8]) ? (r[9] - r[8]) * us_per_tick : 0.0; // Out  / Out  / MoE Down
                    double kdur = (r[9] - r[0]) * us_per_tick;
                    double gap = 0.0;
                    if (s + 1u < 96u && s != 1u) { // s==1 is L0 MoE followed by L0 AR + L1 PLE!
                        const uint64_t* rn = &tr[(s + 1u) * 16u];
                        if (rn[0] >= r[9]) { gap = (rn[0] - r[9]) * us_per_tick; sum_super_gap_ms += gap / 1000.0; n_gaps++; }
                    }
                    sum_super_k_ms += kdur / 1000.0;
                    sum_ar_ms += d01 / 1000.0;
                    sum_hc_ms += (d12 + d23 + d34) / 1000.0;

                    Acc* a = nullptr;
                    if (kind == 1ULL) {
                        a = &gdn;
                        sum_gdn_ms += (d45 + d56 + d67 + d78 + d89) / 1000.0;
                    } else if (kind == 2ULL) {
                        a = &qsa;
                        sum_qsa_ms += (d45 + d56 + d67 + d78 + d89) / 1000.0;
                    } else {
                        bool is_q2 = (kind >= 10ULL);
                        uint64_t et = is_q2 ? (kind - 13ULL) : (kind - 3ULL);
                        a = is_q2 ? &mq2 : ((et == 0ULL) ? &m2 : ((et == 1ULL) ? &m3 : &m4));
                        sum_moe_rtr_ms   += d45 / 1000.0;
                        sum_moe_top10_ms += d56 / 1000.0;
                        if (et == 0ULL)      sum_moe_iq2s_ms += d67 / 1000.0;
                        else if (et == 1ULL) sum_moe_iq3x_ms += d67 / 1000.0;
                        else                 sum_moe_iq4x_ms += d67 / 1000.0;
                        if (is_q2) sum_moe_dn_q2_0_ms  += d89 / 1000.0;
                        else       sum_moe_dn_iq4nl_ms += d89 / 1000.0;
                    }
                    a->n++;
                    a->p[0]+=d01; a->p[1]+=d12; a->p[2]+=d23; a->p[3]+=d34;
                    a->p[4]+=d45; a->p[5]+=d56; a->p[6]+=d67; a->p[7]+=d78;
                    a->p[8]+=d89; a->p[9]+=kdur; a->p[10]+=gap;
                }
                double sum_moe_tot_ms = sum_moe_rtr_ms + sum_moe_top10_ms + sum_moe_iq2s_ms + sum_moe_iq3x_ms + sum_moe_iq4x_ms + sum_moe_dn_iq4nl_ms + sum_moe_dn_q2_0_ms;
                // Estimate L1 PLE kernel time as ple_win_ms minus ~4 average CP launch gaps (3 PLE kernels + transition)
                double avg_gap_us = (n_gaps > 0) ? (sum_super_gap_ms * 1000.0 / n_gaps) : 0.0;
                double ple_gpu_ms = std::max(0.0, ple_win_ms - 4.0 * avg_gap_us / 1000.0);
                double sum_all_kernels_ms = init_ms + l0ar_ms + ple_gpu_ms + sum_super_k_ms + hchd_ar_ms + hchd_hc_ms + vocab_ms;
                double cp_gap_gpu_ms = gpu_span_ms - sum_all_kernels_ms;
                double cp_gap_wall_ms = wall_ms - sum_all_kernels_ms;
                double eff_bw_gbs = 5.18 / (wall_ms * 1e-3);

                std::printf("\n=== GPU %zu CLEAN-KERNEL RAW M=1 s_memrealtime() BREAKDOWN (103 dispatches, 25 MHz) ===\n", g);
                std::printf("  Per-Super-Kernel Mean Phases (us):\n");
                auto pr = [](const char* nm, const Acc& a, const char* l4, const char* l5, const char* l6, const char* l7, const char* l8) {
                    if (!a.n) return;
                    double d = a.n;
                    std::printf("    %-10s (n=%2d): kern=%6.1fus gap=%4.1f | AR=%4.1f Norm=%4.1f HCDn=%4.1f HCUp=%4.1f | %s=%4.1f %s=%4.1f %s=%4.1f %s=%3.1f %s=%4.1f\n",
                                nm, a.n, a.p[9]/d, a.p[10]/d, a.p[0]/d, a.p[1]/d, a.p[2]/d, a.p[3]/d,
                                l4, a.p[4]/d, l5, a.p[5]/d, l6, a.p[6]/d, l7, a.p[7]/d, l8, a.p[8]/d);
                };
                pr("GDN",      gdn, "QKVZ", "Conv", "Rec",  "Gate", "Out");
                pr("QSA",      qsa, "QKV",  "RoPE", "Attn", "Red",  "Out");
                pr("MoE-IQ2S", m2,  "RtrS", "Top10","GU",   "-",    "Dn");
                pr("MoE-IQ3X", m3,  "RtrS", "Top10","GU",   "-",    "Dn");
                pr("MoE-IQ4X", m4,  "RtrS", "Top10","GU",   "-",    "Dn");
                pr("MoE-VJQ4", mq2, "RtrS", "Top10","GU",   "-",    "Dn");
                std::printf("  Per-Bucket Token Breakdown (wall=%.3f ms = %.2f tok/s | gpu_span=%.3f ms):\n", wall_ms, tg128_tps, gpu_span_ms);
                std::printf("    MoE Experts Total (48L) : %6.3f ms (%4.1f%%) | Rtr||ShGU=%.3f Top10=%.3f IQ2_S=%.3f IQ3_XXS=%.3f IQ4_XS=%.3f Down_IQ4NL=%.3f Down_VJQ4=%.3f\n",
                            sum_moe_tot_ms, 100.0 * sum_moe_tot_ms / wall_ms,
                            sum_moe_rtr_ms, sum_moe_top10_ms, sum_moe_iq2s_ms, sum_moe_iq3x_ms, sum_moe_iq4x_ms, sum_moe_dn_iq4nl_ms, sum_moe_dn_q2_0_ms);
                std::printf("    GDN Body (36L)          : %6.3f ms (%4.1f%%)\n", sum_gdn_ms, 100.0 * sum_gdn_ms / wall_ms);
                std::printf("    HC Mix (97x)            : %6.3f ms (%4.1f%%) | super=%.3f hc_head=%.3f\n", sum_hc_ms, 100.0 * sum_hc_ms / wall_ms, sum_hc_ms - hchd_hc_ms, hchd_hc_ms);
                std::printf("    QSA Attention (12L)     : %6.3f ms (%4.1f%%)\n", sum_qsa_ms, 100.0 * sum_qsa_ms / wall_ms);
                std::printf("    AllReduce (96x P2P)     : %6.3f ms (%4.1f%%) | %.2f us/call (L0=%.1fus hc_head=%.1fus)\n",
                            sum_ar_ms, 100.0 * sum_ar_ms / wall_ms, sum_ar_ms * 1000.0 / 96.0, l0ar_ms * 1000.0, hchd_ar_ms * 1000.0);
                std::printf("    Vocab %-6s (248K)     : %6.3f ms (%4.1f%%)\n",
                            (model.output_weight(0).type == QwenQuantType::Q8_0) ? "VJ_Q8" : "Q6_K",
                            vocab_ms, 100.0 * vocab_ms / wall_ms);
                std::printf("    L1 PLE (3x) + hc_init   : %6.3f ms (%4.1f%%) | PLE=%.3f init=%.3f\n", ple_gpu_ms + init_ms, 100.0 * (ple_gpu_ms + init_ms) / wall_ms, ple_gpu_ms, init_ms);
                std::printf("    Host PLE + Emb lookup   : %6.3f ms (%4.1f%%)\n", host_ple_ms, 100.0 * host_ple_ms / wall_ms);
                std::printf("    Sum(T_kernels) (103x)   : %6.3f ms (%4.1f%%)\n", sum_all_kernels_ms, 100.0 * sum_all_kernels_ms / wall_ms);
                std::printf("    CP Launch Gap (GPU span): %6.3f ms (%4.1f%%) | mean_super_gap=%.2f us (%d transitions)\n",
                            cp_gap_gpu_ms, 100.0 * cp_gap_gpu_ms / wall_ms, avg_gap_us, n_gaps);
                std::printf("    Total Gap (Wall-SumK)   : %6.3f ms (%4.1f%%) | host_overhead=%.3f ms (wall - gpu_span)\n",
                            cp_gap_wall_ms, 100.0 * cp_gap_wall_ms / wall_ms, wall_ms - gpu_span_ms);
                std::printf("    HBM2 Bandwidth Achieved : %.1f GB/s (5.18 GB/tok) = %.1f%% of 1,452 GB/s clean-kernel stream\n",
                            eff_bw_gbs, 100.0 * eff_bw_gbs / 1452.0);
            }
        }
        return (total_match == total_toks) ? 0 : 2;
    }

    std::printf("=== Running Qwen3.8-Flash-Next-UD-IQ3_XXS on Bare-Metal /dev/kfd TP=2 ===\n");
    std::printf("Prompt tokens (%zu):", prompt_toks.size());
    for (int32_t t : prompt_toks) std::printf(" %d", t);
    std::printf("\n");

    double tps = 0.0;
    StageTimingsUs tm{};
    auto gen_toks = run_prompt(prompt_toks, bench_decode, &tps, do_profile, &tm);

    std::printf("Generated tokens (%zu):", gen_toks.size());
    for (int32_t t : gen_toks) std::printf(" %d", t);
    std::printf("\nDecoded text: ");
    for (int32_t t : gen_toks) std::printf("%s", model.decode_token(t).c_str());
    std::printf("\n[BENCH] Bare-Metal /dev/kfd TP=2 Decode (%d steps): %.2f tok/s (%.2f ms/tok)\n",
                bench_decode - 1, tps, (tps > 0.0) ? (1000.0 / tps) : 0.0);

    if (do_profile) {
        std::printf("\n=== Per-Stage Synchronized Profile (1 token across 48 layers, TP=2) ===\n");
        std::printf("  Host Emb+PLE lookup : %8.2f ms\n", tm.emb_ple_host / 1000.0);
        std::printf("  Hyper-Connections   : %8.2f ms\n", tm.hc_ops / 1000.0);
        std::printf("  GDN Projections     : %8.2f ms\n", tm.gdn_proj / 1000.0);
        std::printf("  GDN Conv+Recurrence : %8.2f ms\n", tm.gdn_recur / 1000.0);
        std::printf("  QSA Attention       : %8.2f ms\n", tm.qsa_attn / 1000.0);
        std::printf("  MoE Router+Top10    : %8.2f ms\n", tm.moe_router / 1000.0);
        std::printf("  MoE Experts (G/U/D) : %8.2f ms\n", tm.moe_experts / 1000.0);
        std::printf("  TP=2 AllReduce (96x): %8.2f ms\n", tm.allreduce / 1000.0);
        std::printf("  Vocab Head Q6_K     : %8.2f ms\n", tm.vocab_head / 1000.0);
        std::printf("  Profiled Wall Total : %8.2f ms (includes per-kernel sync overhead)\n", tm.total / 1000.0);
    }

    return 0;
}

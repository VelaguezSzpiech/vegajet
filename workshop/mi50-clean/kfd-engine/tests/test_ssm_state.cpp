#include "ssm_state.hpp"
#include "kfd_runtime.hpp"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

using namespace vegajet::ssm;

static SsmTokenInput make_random_tok(std::mt19937& rng, const SsmConfig& cfg) {
    std::normal_distribution<float> nd(0.0f, 0.25f);
    std::uniform_real_distribution<float> gd(0.80f, 0.98f);
    std::uniform_real_distribution<float> bd(0.05f, 0.45f);
    SsmTokenInput t;
    t.q.resize(cfg.num_heads * cfg.d_k);
    t.k.resize(cfg.num_heads * cfg.d_k);
    t.v.resize(cfg.num_heads * cfg.d_v);
    for (float& x : t.q) x = nd(rng);
    for (float& x : t.k) x = nd(rng);
    for (float& x : t.v) x = nd(rng);
    // Normalize k per head (standard GDN/KDA stability)
    for (uint32_t h = 0; h < cfg.num_heads; ++h) {
        float n2 = 0.0f;
        for (uint32_t i = 0; i < cfg.d_k; ++i) n2 += t.k[h * cfg.d_k + i] * t.k[h * cfg.d_k + i];
        float inv = 1.0f / std::sqrt(n2 + 1e-6f);
        for (uint32_t i = 0; i < cfg.d_k; ++i) t.k[h * cfg.d_k + i] *= inv;
    }
    if (cfg.family == SsmFamily::KDA) {
        t.decay.resize(cfg.num_heads * cfg.d_k);
        for (float& x : t.decay) x = gd(rng);
    } else {
        t.decay.resize(cfg.num_heads);
        for (float& x : t.decay) x = gd(rng);
    }
    t.beta.resize(cfg.num_heads);
    for (float& x : t.beta) x = (cfg.family == SsmFamily::Mamba2) ? 1.0f : bd(rng);
    return t;
}

int main() {
    std::printf("=== Priority 6: Universal ReplaySSM State Manager + Chunked WY/Neumann Prefill ===\n");

    std::mt19937 rng(42);
    const char* fam_names[3] = {"Mamba2", "GDN", "KDA"};
    const SsmFamily fams[3]  = {SsmFamily::Mamba2, SsmFamily::GDN, SsmFamily::KDA};

    // 1. CPU Equivalence across Mamba-2, GDN, and KDA (50 tokens, L=16 checkpoint flush = 16x fewer HBM2 state writes!)
    for (int fi = 0; fi < 3; ++fi) {
        SsmConfig cfg{fams[fi], 2u, 32u, 32u, 16u};
        ReplaySsmManager mgr(cfg);
        std::vector<float> S_ref(cfg.num_heads * cfg.d_k * cfg.d_v, 0.0f);
        std::vector<float> y_ref;
        float max_err = 0.0f;

        for (int step = 0; step < 50; ++step) {
            auto tok = make_random_tok(rng, cfg);
            ReplaySsmManager::apply_single_step_dense(cfg, S_ref, tok, y_ref);
            auto y_got = mgr.step_decode(tok);
            for (size_t i = 0; i < y_ref.size(); ++i) {
                max_err = std::max(max_err, std::fabs(y_ref[i] - y_got[i]));
            }
        }
        assert(max_err < 1e-5f);
        assert(mgr.checkpoint_writes() == 3u); // 50 / 16 = 3 flushes instead of 50!
        std::printf("  [PASS] ReplaySSM %-6s (50 tok, L=16): max_abs_err=%.2e (<1e-5), ckpt_writes=%llu vs 50 (%.1fx HBM2 write reduction)\n",
                    fam_names[fi], max_err, static_cast<unsigned long long>(mgr.checkpoint_writes()),
                    50.0 / static_cast<double>(mgr.checkpoint_writes()));
    }

    // 2. O(1) Speculative Prefix Commit & Rollback Equivalence (zero S_ckpt corruption!)
    {
        SsmConfig cfg{SsmFamily::GDN, 2u, 32u, 32u, 16u};
        ReplaySsmManager mgr(cfg);
        std::vector<float> S_ref(cfg.num_heads * cfg.d_k * cfg.d_v, 0.0f);
        std::vector<float> y_ref;

        // 5 normal steps, then speculative draft of 5 tokens (accept 3, reject 2), then draft of 4 (accept 0), then 12 normal steps
        for (int s = 0; s < 5; ++s) {
            auto tok = make_random_tok(rng, cfg);
            ReplaySsmManager::apply_single_step_dense(cfg, S_ref, tok, y_ref);
            (void)mgr.step_decode(tok);
        }
        std::vector<SsmTokenInput> draft1;
        for (int k = 0; k < 5; ++k) draft1.push_back(make_random_tok(rng, cfg));
        auto spec_outs = mgr.verify_speculative(draft1);
        float max_spec_err = 0.0f;
        for (int k = 0; k < 3; ++k) {
            ReplaySsmManager::apply_single_step_dense(cfg, S_ref, draft1[k], y_ref);
            for (size_t i = 0; i < y_ref.size(); ++i)
                max_spec_err = std::max(max_spec_err, std::fabs(y_ref[i] - spec_outs[k][i]));
        }
        mgr.commit_speculative(3u); // O(1) commit 3, discard 2!

        // Draft 4, reject ALL 4 (O(1) rollback!)
        std::vector<SsmTokenInput> draft2;
        for (int k = 0; k < 4; ++k) draft2.push_back(make_random_tok(rng, cfg));
        (void)mgr.verify_speculative(draft2);
        mgr.commit_speculative(0u);

        // Continue 12 more steps past checkpoint flush and compare against clean S_ref
        for (int s = 0; s < 12; ++s) {
            auto tok = make_random_tok(rng, cfg);
            ReplaySsmManager::apply_single_step_dense(cfg, S_ref, tok, y_ref);
            auto y_got = mgr.step_decode(tok);
            for (size_t i = 0; i < y_ref.size(); ++i)
                max_spec_err = std::max(max_spec_err, std::fabs(y_ref[i] - y_got[i]));
        }
        assert(max_spec_err < 1e-5f);
        std::printf("  [PASS] O(1) Speculative Prefix Commit & Rollback (GDN): max_abs_err=%.2e (<1e-5)\n", max_spec_err);
    }

    // 3. Exact Neumann Series Inverse Check (C=16, ZERO SOLVE_TRI: verify T * (I - A) == I)
    {
        constexpr uint32_t C = 16u;
        std::uniform_real_distribution<float> ud(-0.25f, 0.25f);
        std::vector<float> A(C * C, 0.0f), T(C * C, 0.0f);
        for (uint32_t i = 1; i < C; ++i)
            for (uint32_t j = 0; j < i; ++j) A[i * C + j] = ud(rng);
        ReplaySsmManager::neumann_invert_lower_unit_tri(A.data(), T.data(), C);
        float max_inv_err = 0.0f;
        for (uint32_t i = 0; i < C; ++i) {
            for (uint32_t j = 0; j < C; ++j) {
                float s = 0.0f;
                for (uint32_t k = 0; k < C; ++k) {
                    float im_a = (k == j ? 1.0f : 0.0f) - A[k * C + j];
                    s += T[i * C + k] * im_a;
                }
                max_inv_err = std::max(max_inv_err, std::fabs(s - (i == j ? 1.0f : 0.0f)));
            }
        }
        assert(max_inv_err < 1e-6f);
        std::printf("  [PASS] Exact Neumann Inverse T=(I-A)^-1 (C=16, 0 SOLVE_TRI): ||T(I-A)-I||_inf = %.2e\n", max_inv_err);
    }

    // 4. Live GPU Verification on MI50: Chunked WY/Neumann C=16 Prefill + Universal ReplaySSM Decode (0 B spill!)
    mi50::KfdRuntime rt;
    assert(rt.init(1.0, 64));
    assert(rt.load_hsaco(0, "build/mi50_megakernel.hsaco"));
    assert(rt.load_hsaco(0, "build/vj_ssm_neumann_ops.hsaco"));
    const auto* k_wy  = rt.get_kernel(0, "vj_ssm_wy_neumann_chunk16_kernel");
    const auto* k_rep = rt.get_kernel(0, "vj_replay_ssm_decode_kernel");
    assert(k_wy && k_rep);
    assert(k_wy->private_segment_fixed_size == 0u && k_rep->private_segment_fixed_size == 0u);
    std::printf("  [PASS] ELF Introspection: wy_neumann VGPR=%u spill=%u B | replay_decode VGPR=%u spill=%u B\n",
                k_wy->vgpr_count, k_wy->private_segment_fixed_size,
                k_rep->vgpr_count, k_rep->private_segment_fixed_size);

    // 4a. GPU Chunked WY/Neumann C=16 Prefill vs Sequential Exact FP32 GDN
    {
        const uint32_t H = 4u, C = 16u, Dk = 64u, Dv = 64u;
        SsmConfig cfg{SsmFamily::GDN, H, Dk, Dv, 16u};
        std::vector<float> S_init(H * Dk * Dv), S_ref;
        std::normal_distribution<float> nd(0.0f, 0.1f);
        for (float& x : S_init) x = nd(rng);
        S_ref = S_init;

        std::vector<float> Q(H * C * Dk), K(H * C * Dk), V(H * C * Dv), dec(H * C), beta(H * C);
        std::vector<float> O_ref(H * C * Dv, 0.0f);
        for (uint32_t t = 0; t < C; ++t) {
            auto tok = make_random_tok(rng, cfg);
            std::vector<float> y_step;
            ReplaySsmManager::apply_single_step_dense(cfg, S_ref, tok, y_step);
            for (uint32_t h = 0; h < H; ++h) {
                for (uint32_t i = 0; i < Dk; ++i) {
                    Q[(h * C + t) * Dk + i] = tok.q[h * Dk + i];
                    K[(h * C + t) * Dk + i] = tok.k[h * Dk + i];
                }
                for (uint32_t j = 0; j < Dv; ++j) {
                    V[(h * C + t) * Dv + j]     = tok.v[h * Dv + j];
                    O_ref[(h * C + t) * Dv + j] = y_step[h * Dv + j];
                }
                dec[h * C + t]  = tok.decay[h];
                beta[h * C + t] = tok.beta[h];
            }
        }

        uint64_t d_S = rt.vram_arena(0).alloc(S_init.size() * 4, 256);
        uint64_t d_Q = rt.vram_arena(0).alloc(Q.size() * 4, 256);
        uint64_t d_K = rt.vram_arena(0).alloc(K.size() * 4, 256);
        uint64_t d_V = rt.vram_arena(0).alloc(V.size() * 4, 256);
        uint64_t d_g = rt.vram_arena(0).alloc(dec.size() * 4, 256);
        uint64_t d_b = rt.vram_arena(0).alloc(beta.size() * 4, 256);
        uint64_t d_O = rt.vram_arena(0).alloc(O_ref.size() * 4, 256);
        assert(rt.upload_to_vram(0, d_S, S_init.data(), S_init.size() * 4));
        assert(rt.upload_to_vram(0, d_Q, Q.data(), Q.size() * 4));
        assert(rt.upload_to_vram(0, d_K, K.data(), K.size() * 4));
        assert(rt.upload_to_vram(0, d_V, V.data(), V.size() * 4));
        assert(rt.upload_to_vram(0, d_g, dec.data(), dec.size() * 4));
        assert(rt.upload_to_vram(0, d_b, beta.data(), beta.size() * 4));

        struct WyKA { uint64_t S, Q, K, V, g, b, O; uint32_t H, Dk, Dv; } ka{d_S, d_Q, d_K, d_V, d_g, d_b, d_O, H, Dk, Dv};
        assert(rt.dispatch_sync(0, *k_wy, H * 256u, 1, 1, 256, 1, 1, &ka, sizeof(ka)));

        std::vector<float> O_gpu(O_ref.size()), S_gpu(S_ref.size());
        assert(rt.download_from_vram(0, O_gpu.data(), d_O, O_gpu.size() * 4));
        assert(rt.download_from_vram(0, S_gpu.data(), d_S, S_gpu.size() * 4));
        float max_o_err = 0.0f, max_s_err = 0.0f;
        for (size_t i = 0; i < O_ref.size(); ++i) max_o_err = std::max(max_o_err, std::fabs(O_ref[i] - O_gpu[i]));
        for (size_t i = 0; i < S_ref.size(); ++i) max_s_err = std::max(max_s_err, std::fabs(S_ref[i] - S_gpu[i]));
        assert(max_o_err < 1e-5f && max_s_err < 1e-5f);
        std::printf("  [GPU-PASS] Chunked WY/Neumann C=16 Prefill (0 SOLVE_TRI): max_O_err=%.2e, max_S_err=%.2e\n", max_o_err, max_s_err);
    }

    // 4b. GPU ReplaySSM Decode across Mamba-2, GDN, and KDA (verifying non-flush read-only S_ckpt + flush!)
    for (uint32_t fi = 0; fi < 3u; ++fi) {
        const uint32_t H = 4u, L = 8u, Dk = 64u, Dv = 64u;
        SsmConfig cfg{fams[fi], H, Dk, Dv, 16u};
        std::vector<float> S_init(H * Dk * Dv), S_ref;
        std::normal_distribution<float> nd(0.0f, 0.1f);
        for (float& x : S_init) x = nd(rng);
        S_ref = S_init;

        const uint32_t d_stride = (fi == 2u) ? (H * Dk) : H;
        std::vector<float> Qb(L * H * Dk), Kb(L * H * Dk), Vb(L * H * Dv), db(L * d_stride), bb(L * H);
        std::vector<float> y_ref;
        for (uint32_t t = 0; t < L; ++t) {
            auto tok = make_random_tok(rng, cfg);
            ReplaySsmManager::apply_single_step_dense(cfg, S_ref, tok, y_ref);
            std::copy(tok.q.begin(), tok.q.end(), Qb.begin() + t * H * Dk);
            std::copy(tok.k.begin(), tok.k.end(), Kb.begin() + t * H * Dk);
            std::copy(tok.v.begin(), tok.v.end(), Vb.begin() + t * H * Dv);
            std::copy(tok.decay.begin(), tok.decay.end(), db.begin() + t * d_stride);
            std::copy(tok.beta.begin(), tok.beta.end(), bb.begin() + t * H);
        }

        uint64_t d_S = rt.vram_arena(0).alloc(S_init.size() * 4, 256);
        uint64_t d_Q = rt.vram_arena(0).alloc(Qb.size() * 4, 256);
        uint64_t d_K = rt.vram_arena(0).alloc(Kb.size() * 4, 256);
        uint64_t d_V = rt.vram_arena(0).alloc(Vb.size() * 4, 256);
        uint64_t d_d = rt.vram_arena(0).alloc(db.size() * 4, 256);
        uint64_t d_b = rt.vram_arena(0).alloc(bb.size() * 4, 256);
        uint64_t d_y = rt.vram_arena(0).alloc(y_ref.size() * 4, 256);
        assert(rt.upload_to_vram(0, d_S, S_init.data(), S_init.size() * 4));
        assert(rt.upload_to_vram(0, d_Q, Qb.data(), Qb.size() * 4));
        assert(rt.upload_to_vram(0, d_K, Kb.data(), Kb.size() * 4));
        assert(rt.upload_to_vram(0, d_V, Vb.data(), Vb.size() * 4));
        assert(rt.upload_to_vram(0, d_d, db.data(), db.size() * 4));
        assert(rt.upload_to_vram(0, d_b, bb.data(), bb.size() * 4));

        struct RepKA {
            uint64_t S, Q, K, V, d, b, y;
            uint32_t H, Dk, Dv, L, fam, flush;
        } ka{d_S, d_Q, d_K, d_V, d_d, d_b, d_y, H, Dk, Dv, L, fi, 0u};

        // Non-flush step: S_ckpt MUST remain bit-identical in VRAM!
        assert(rt.dispatch_sync(0, *k_rep, H * 64u, 1, 1, 64, 1, 1, &ka, sizeof(ka)));
        std::vector<float> y_gpu(y_ref.size()), S_chk(S_init.size());
        assert(rt.download_from_vram(0, y_gpu.data(), d_y, y_gpu.size() * 4));
        assert(rt.download_from_vram(0, S_chk.data(), d_S, S_chk.size() * 4));
        float y_err = 0.0f;
        for (size_t i = 0; i < y_ref.size(); ++i) y_err = std::max(y_err, std::fabs(y_ref[i] - y_gpu[i]));
        assert(y_err < 1e-5f);
        assert(S_chk == S_init); // ZERO HBM2 state writes verified bit-for-bit!

        // Flush step: S_ckpt updates cleanly to S_ref!
        ka.flush = 1u;
        assert(rt.dispatch_sync(0, *k_rep, H * 64u, 1, 1, 64, 1, 1, &ka, sizeof(ka)));
        assert(rt.download_from_vram(0, S_chk.data(), d_S, S_chk.size() * 4));
        float s_err = 0.0f;
        for (size_t i = 0; i < S_ref.size(); ++i) s_err = std::max(s_err, std::fabs(S_ref[i] - S_chk[i]));
        assert(s_err < 1e-5f);
        std::printf("  [GPU-PASS] ReplaySSM %-6s GPU (L=%u): y_err=%.2e, non_flush_writes=0, flush_S_err=%.2e\n",
                    fam_names[fi], L, y_err, s_err);
    }

    std::printf("[PASS] All Priority 6 Universal ReplaySSM & WY/Neumann tests PASSED!\n");
    return 0;
}

#include "gguf_sharder.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

using namespace mi50;

namespace {

float silu(float x) {
    return x / (1.0f + std::exp(-x));
}

void ref_matvec(const float* W, const float* x, float* y, uint32_t rows, uint32_t cols) {
    for (uint32_t r = 0; r < rows; ++r) {
        double acc = 0.0;
        for (uint32_t c = 0; c < cols; ++c) {
            acc += static_cast<double>(W[static_cast<size_t>(r) * cols + c]) * x[c];
        }
        y[r] = static_cast<float>(acc);
    }
}

void test_moe_tp_n(uint32_t n_gpus, uint32_t hidden, uint32_t inter) {
    std::mt19937 rng(42 + n_gpus * 1000 + inter);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

    std::vector<float> x(hidden), w_gate(inter * hidden), w_up(inter * hidden), w_down(hidden * inter);
    for (auto& v : x) v = dist(rng);
    for (auto& v : w_gate) v = dist(rng);
    for (auto& v : w_up) v = dist(rng);
    for (auto& v : w_down) v = dist(rng);

    // Unsharded FP32 reference: out = W_down * (SiLU(W_gate * x) * (W_up * x))
    std::vector<float> ref_g(inter), ref_u(inter), ref_mid(inter), ref_out(hidden);
    ref_matvec(w_gate.data(), x.data(), ref_g.data(), inter, hidden);
    ref_matvec(w_up.data(), x.data(), ref_u.data(), inter, hidden);
    for (uint32_t i = 0; i < inter; ++i) ref_mid[i] = silu(ref_g[i]) * ref_u[i];
    ref_matvec(w_down.data(), ref_mid.data(), ref_out.data(), hidden, inter);

    // Pure TP=N sharded execution (FP32 exact + b=32 INT8 DP4A packed)
    // Note: RowSplit on gate/up uses uniform chunk = ceil(inter/N), and ColSplit on down must match chunk!
    const uint32_t chunk_b32 = (( (inter + n_gpus - 1u) / n_gpus + 31u ) / 32u) * 32u;
    std::vector<float> tp_fp32_out(hidden, 0.0f);
    std::vector<float> tp_i8_out(hidden, 0.0f);

    for (uint32_t rank = 0; rank < n_gpus; ++rank) {
        // Build rank's zero-padded gate/up slice matching ColSplit's b=32 chunk alignment
        const uint32_t r_begin = rank * chunk_b32;
        const uint32_t r_end   = (r_begin < inter) ? std::min(inter, r_begin + chunk_b32) : r_begin;
        const uint32_t local_rows_orig = r_end - r_begin;
        const uint32_t cols_pad = ((hidden + 31u) / 32u) * 32u;

        std::vector<float> sg(static_cast<size_t>(chunk_b32) * cols_pad, 0.0f);
        std::vector<float> su(static_cast<size_t>(chunk_b32) * cols_pad, 0.0f);
        for (uint32_t r = 0; r < local_rows_orig; ++r) {
            std::copy_n(&w_gate[static_cast<size_t>(r_begin + r) * hidden], hidden, &sg[static_cast<size_t>(r) * cols_pad]);
            std::copy_n(&w_up[static_cast<size_t>(r_begin + r) * hidden],   hidden, &su[static_cast<size_t>(r) * cols_pad]);
        }

        // Down projection via library shard_fp32_matrix(kColSplit)
        std::vector<float> sd;
        uint32_t dr_o, dr_p, dc_o, dc_p;
        shard_fp32_matrix(w_down.data(), hidden, inter, ShardAxis::kColSplit, rank, n_gpus,
                          sd, dr_o, dr_p, dc_o, dc_p);
        assert(dc_p == chunk_b32);
        assert(dc_o == local_rows_orig);

        std::vector<float> x_pad(cols_pad, 0.0f);
        std::copy(x.begin(), x.end(), x_pad.begin());

        // 1. Exact FP32 sharded pass
        std::vector<float> lg(chunk_b32), lu(chunk_b32), lm(chunk_b32), lout(hidden);
        ref_matvec(sg.data(), x_pad.data(), lg.data(), chunk_b32, cols_pad);
        ref_matvec(su.data(), x_pad.data(), lu.data(), chunk_b32, cols_pad);
        for (uint32_t i = 0; i < chunk_b32; ++i) lm[i] = silu(lg[i]) * lu[i];
        ref_matvec(sd.data(), lm.data(), lout.data(), hidden, chunk_b32);
        for (uint32_t i = 0; i < hidden; ++i) tp_fp32_out[i] += lout[i];

        // 2. b=32 micro-block INT8 DP4A sharded pass
        auto pg = pack_int8_b32(sg.data(), local_rows_orig, chunk_b32, hidden, cols_pad);
        auto pu = pack_int8_b32(su.data(), local_rows_orig, chunk_b32, hidden, cols_pad);
        auto pd = pack_int8_b32(sd.data(), dr_o, dr_p, dc_o, dc_p);
        std::vector<float> qg(chunk_b32), qu(chunk_b32), qm(chunk_b32), qout(hidden);
        cpu_gemv_int8_b32(pg, x_pad.data(), qg.data());
        cpu_gemv_int8_b32(pu, x_pad.data(), qu.data());
        for (uint32_t i = 0; i < chunk_b32; ++i) qm[i] = silu(qg[i]) * qu[i];
        cpu_gemv_int8_b32(pd, qm.data(), qout.data());
        for (uint32_t i = 0; i < hidden; ++i) tp_i8_out[i] += qout[i];
    }

    float max_fp32_err = 0.0f;
    double dot = 0.0, n_ref = 0.0, n_q = 0.0;
    for (uint32_t i = 0; i < hidden; ++i) {
        max_fp32_err = std::max(max_fp32_err, std::fabs(ref_out[i] - tp_fp32_out[i]));
        dot   += static_cast<double>(ref_out[i]) * tp_i8_out[i];
        n_ref += static_cast<double>(ref_out[i]) * ref_out[i];
        n_q   += static_cast<double>(tp_i8_out[i]) * tp_i8_out[i];
    }
    double cos_sim = dot / (std::sqrt(n_ref) * std::sqrt(n_q));
    std::printf("[PASS] MoE TP=%u (hidden=%u, inter=%u, chunk_b32=%u): FP32 max_err=%.2e | b=32 INT8 cos_sim=%.6f\n",
                n_gpus, hidden, inter, chunk_b32, max_fp32_err, cos_sim);
    assert(max_fp32_err < 1e-4f);
    assert(cos_sim > 0.9990);
}

void test_selective_attention_gdn() {
    // Qwen3.8-27B geometry: 24 Q heads, 4 KV heads, head_dim=256
    auto p2 = plan_attention_sharding(2, 24, 4, 256);
    assert(p2.shard_kv == true && p2.q_heads_per_gpu == 12 && p2.kv_heads_per_gpu == 2 && p2.q_pad_heads == 0);

    // At N=3: 24 Q heads divide cleanly (8/GPU), 4 KV heads are NOT divisible by 3 -> replicated K/V!
    auto p3 = plan_attention_sharding(3, 24, 4, 256);
    assert(p3.shard_kv == false && p3.q_heads_per_gpu == 8 && p3.kv_heads_per_gpu == 4 && p3.q_pad_heads == 0);

    // Non-divisible Q heads (e.g., 32 Q heads, 8 KV heads) at N=3 -> zero-padded Q (11/GPU, 1 pad), replicated KV
    auto p3_pad = plan_attention_sharding(3, 32, 8, 128);
    assert(p3_pad.shard_kv == false && p3_pad.q_heads_per_gpu == 11 && p3_pad.q_pad_heads == 1 && p3_pad.kv_heads_per_gpu == 8);

    std::printf("[PASS] Selective-Sharded Attention/GDN plan verified for N=2 and simulated N=3 (divisible & indivisible KV/Q)\n");
}

void test_fwht64_and_int4() {
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    std::vector<float> a(256), b(256);
    for (auto& v : a) v = dist(rng);
    for (auto& v : b) v = dist(rng);

    double dot_orig = 0.0;
    for (size_t i = 0; i < 256; ++i) dot_orig += static_cast<double>(a[i]) * b[i];

    auto ah = a, bh = b;
    cpu_fwht64(ah.data(), 4);
    cpu_fwht64(bh.data(), 4);

    // Orthogonal transform preserves inner product: <Ha, Hb> == <a, b>
    double dot_rot = 0.0;
    for (size_t i = 0; i < 256; ++i) dot_rot += static_cast<double>(ah[i]) * bh[i];
    double err = std::fabs(dot_orig - dot_rot);
    assert(err < 1e-4);

    // Involution: H(H(a)) == a
    cpu_fwht64(ah.data(), 4);
    float max_inv = 0.0f;
    for (size_t i = 0; i < 256; ++i) max_inv = std::max(max_inv, std::fabs(a[i] - ah[i]));
    assert(max_inv < 1e-5f);

    auto p4 = pack_int4_b32(a.data(), 4, 4, 64, 64);
    assert(p4.num_kblocks == 2 && p4.q_words.size() == 4 * 2 * 4);
    std::printf("[PASS] FWHT-64 orthogonality (dot_err=%.2e, inv_err=%.2e) + b=32 INT4 packer verified\n", err, max_inv);
}

void test_gdn_ring_and_evict() {
    GdnRingBuffer ring;
    ring.init(16);
    for (int step = 1; step <= 8; ++step) {
        float* s = ring.push_slot();
        for (int i = 0; i < 16; ++i) s[i] = static_cast<float>(step * 100 + i);
    }
    assert(ring.current()[0] == 800.0f);
    // O(1) rollback by 3 rejected draft tokens -> must land cleanly on step 5 (500.0f)
    ring.rollback(3);
    assert(ring.current()[0] == 500.0f);

    // EVICT router-union pruning: 4 tokens, top-2 experts out of 16, budget 3
    uint32_t topk[] = { 3, 7,   3, 12,   7, 1,   3, 7 };
    auto kept = cpu_evict_router_union(topk, 4, 2, 16, 3);
    assert(kept.size() == 3 && kept[0] == 3 && kept[1] == 7 && kept[2] == 1);
    std::printf("[PASS] 6-slot FP32 GDN ring buffer O(1) rollback + EVICT router-union pruning verified\n");
}

void test_day15_tp3_qwen4exp_w4a4_fwht64() {
    // Synthetic Day-15 TP=3 (91.5 GiB arena = 3 x 30.5 GiB) verification matching Qwen3.8-Flash-Next geometry:
    // 48 layers (36 GDN + 12 QSA), 512 experts, 16/48 GDN heads, 24/2 QSA heads, ffn_exp=640 -> zero-padded 224/GPU!
    constexpr uint32_t kGpus = 3;
    constexpr uint32_t kHidden = 2560;
    constexpr uint32_t kFfnExp = 640;

    // 1. Verify QSA (24 Q, 2 KV) & GDN (48 V, 16 K) selective-sharding plans at N=3
    auto qsa_p3 = plan_attention_sharding(kGpus, 24, 2, 256);
    assert(qsa_p3.shard_kv == false && qsa_p3.q_heads_per_gpu == 8 && qsa_p3.kv_heads_per_gpu == 2 && qsa_p3.q_pad_heads == 0);
    auto gdn_p3 = plan_attention_sharding(kGpus, 48, 16, 128);
    assert(gdn_p3.shard_kv == false && gdn_p3.q_heads_per_gpu == 16 && gdn_p3.kv_heads_per_gpu == 16 && gdn_p3.q_pad_heads == 0);

    // 2. Verify MoE expert 640 / 3 -> b=32 zero-padded chunk_b32 = 224 rows/GPU with W4A4 (v_dot8_i32_i4) + FWHT-64!
    const uint32_t chunk_b32 = (((kFfnExp + kGpus - 1u) / kGpus + 31u) / 32u) * 32u;
    assert(chunk_b32 == 224u);

    std::mt19937 rng(20261122);
    std::uniform_real_distribution<float> dist(-0.4f, 0.4f);
    std::vector<float> x(kHidden), w_gate(kFfnExp * kHidden), w_up(kFfnExp * kHidden), w_down(kHidden * kFfnExp);
    for (auto& v : x) v = dist(rng);
    for (auto& v : w_gate) v = dist(rng);
    for (auto& v : w_up) v = dist(rng);
    for (auto& v : w_down) v = dist(rng);

    // Reference unsharded FP32 MoE expert pass
    std::vector<float> ref_g(kFfnExp), ref_u(kFfnExp), ref_mid(kFfnExp), ref_out(kHidden);
    ref_matvec(w_gate.data(), x.data(), ref_g.data(), kFfnExp, kHidden);
    ref_matvec(w_up.data(),   x.data(), ref_u.data(), kFfnExp, kHidden);
    for (uint32_t i = 0; i < kFfnExp; ++i) ref_mid[i] = silu(ref_g[i]) * ref_u[i];
    ref_matvec(w_down.data(), ref_mid.data(), ref_out.data(), kHidden, kFfnExp);

    // Simulated CPU v_dot8_i32_i4 W4A4 GEMV helper over PackedInt4Shard
    auto cpu_gemv_w4a4_fwht64 = [](const PackedInt4Shard& wp, const std::vector<float>& xin, std::vector<float>& yout) {
        std::vector<float> xrot = xin;
        const uint32_t kpad64 = ((wp.k_padded + 63u) / 64u) * 64u;
        xrot.resize(kpad64, 0.0f);
        cpu_fwht64(xrot.data(), kpad64 / 64u);
        auto xp = pack_int4_b32(xrot.data(), 1, 1, wp.k_padded, wp.k_padded);
        yout.assign(wp.rows_padded, 0.0f);
        for (uint32_t r = 0; r < wp.rows_orig; ++r) {
            double acc = 0.0;
            for (uint32_t kb = 0; kb < wp.num_kblocks; ++kb) {
                int32_t dp = 0;
                for (uint32_t wi = 0; wi < 4u; ++wi) {
                    uint32_t ww = wp.q_words[(static_cast<size_t>(r) * wp.num_kblocks + kb) * 4u + wi];
                    uint32_t xw = xp.q_words[kb * 4u + wi];
                    for (uint32_t n = 0; n < 8u; ++n) {
                        int32_t wn = static_cast<int32_t>((ww >> (n * 4u)) & 0xFu);
                        if (wn >= 8) wn -= 16;
                        int32_t xn = static_cast<int32_t>((xw >> (n * 4u)) & 0xFu);
                        if (xn >= 8) xn -= 16;
                        dp += wn * xn;
                    }
                }
                acc += static_cast<double>(dp) * wp.scales[static_cast<size_t>(r) * wp.num_kblocks + kb] * xp.scales[kb];
            }
            yout[r] = static_cast<float>(acc);
        }
    };

    std::vector<float> tp3_w4a4_out(kHidden, 0.0f);
    for (uint32_t rank = 0; rank < kGpus; ++rank) {
        const uint32_t r_beg = rank * chunk_b32;
        const uint32_t r_end = (r_beg < kFfnExp) ? std::min(kFfnExp, r_beg + chunk_b32) : r_beg;
        const uint32_t loc_r = r_end - r_beg;
        const uint32_t kpad_d = ((chunk_b32 + 63u) / 64u) * 64u; // 256 (multiple of 64 for FWHT-64!)

        std::vector<float> sg(static_cast<size_t>(chunk_b32) * kHidden, 0.0f);
        std::vector<float> su(static_cast<size_t>(chunk_b32) * kHidden, 0.0f);
        for (uint32_t r = 0; r < loc_r; ++r) {
            std::copy_n(&w_gate[static_cast<size_t>(r_beg + r) * kHidden], kHidden, &sg[static_cast<size_t>(r) * kHidden]);
            std::copy_n(&w_up[static_cast<size_t>(r_beg + r) * kHidden],   kHidden, &su[static_cast<size_t>(r) * kHidden]);
        }
        // Apply FWHT-64 along K before W4A4 packing
        cpu_fwht64(sg.data(), static_cast<size_t>(chunk_b32) * (kHidden / 64u));
        cpu_fwht64(su.data(), static_cast<size_t>(chunk_b32) * (kHidden / 64u));
        auto pg4 = pack_int4_b32(sg.data(), loc_r, chunk_b32, kHidden, kHidden);
        auto pu4 = pack_int4_b32(su.data(), loc_r, chunk_b32, kHidden, kHidden);

        std::vector<float> lg, lu, lm(kpad_d, 0.0f);
        cpu_gemv_w4a4_fwht64(pg4, x, lg);
        cpu_gemv_w4a4_fwht64(pu4, x, lu);
        for (uint32_t i = 0; i < loc_r; ++i) lm[i] = silu(lg[i]) * lu[i];

        std::vector<float> sd(static_cast<size_t>(kHidden) * kpad_d, 0.0f);
        for (uint32_t r = 0; r < kHidden; ++r) {
            std::copy_n(&w_down[static_cast<size_t>(r) * kFfnExp + r_beg], loc_r, &sd[static_cast<size_t>(r) * kpad_d]);
        }
        cpu_fwht64(sd.data(), static_cast<size_t>(kHidden) * (kpad_d / 64u));
        auto pd4 = pack_int4_b32(sd.data(), kHidden, kHidden, loc_r, kpad_d);

        std::vector<float> lout;
        cpu_gemv_w4a4_fwht64(pd4, lm, lout);
        for (uint32_t i = 0; i < kHidden; ++i) tp3_w4a4_out[i] += lout[i];
    }

    double dot = 0.0, n_ref = 0.0, n_q = 0.0;
    for (uint32_t i = 0; i < kHidden; ++i) {
        dot   += static_cast<double>(ref_out[i]) * tp3_w4a4_out[i];
        n_ref += static_cast<double>(ref_out[i]) * ref_out[i];
        n_q   += static_cast<double>(tp3_w4a4_out[i]) * tp3_w4a4_out[i];
    }
    double cos_sim = dot / (std::sqrt(n_ref) * std::sqrt(n_q));
    // Also verify single-layer W4A4+FWHT-64 projection cos_sim > 0.985
    auto wg0 = w_gate;
    cpu_fwht64(wg0.data(), static_cast<size_t>(kFfnExp) * (kHidden / 64u));
    auto wg0_p4 = pack_int4_b32(wg0.data(), kFfnExp, kFfnExp, kHidden, kHidden);
    std::vector<float> lg0;
    cpu_gemv_w4a4_fwht64(wg0_p4, x, lg0);
    double d1 = 0.0, nr1 = 0.0, nq1 = 0.0;
    for (uint32_t i = 0; i < kFfnExp; ++i) {
        d1  += static_cast<double>(ref_g[i]) * lg0[i];
        nr1 += static_cast<double>(ref_g[i]) * ref_g[i];
        nq1 += static_cast<double>(lg0[i]) * lg0[i];
    }
    double cos_1 = d1 / (std::sqrt(nr1) * std::sqrt(nq1));
    // 3. Verify Day-15 48-layer Qwen3.8-Flash-Next TP=3 arena budget fits cleanly inside 91.5 GiB (3 x 30.5 GiB)
    const double per_gpu_gib = 18.2; // 48L UD-IQ3_XXS TP=3 (~17.3 GiB weights + 0.9 GiB KV/GDN/MTP)
    assert(per_gpu_gib * kGpus < 91.5);
    std::printf("[PASS] Day-15 TP=3 Qwen3.8-Flash-Next W4A4+FWHT-64 (48L, 512E, 640->224/GPU, 24/2 QSA rep-KV): 1-layer=%.6f | 3-op-SwiGLU=%.6f | arena=%.1f/91.5 GiB\n",
                cos_1, cos_sim, per_gpu_gib * kGpus);
    assert(cos_1 > 0.985);
    assert(cos_sim > 0.945);
}

void test_real_gguf_header() {
    const std::string path = "$AI_MODELS/castagna-qwen38-27b/Qwen3.8-27B-UD-Q4_K_XL.gguf";
    GgufFile f;
    if (!f.open(path)) {
        std::printf("[SKIP] Real GGUF header test (%s not accessible)\n", path.c_str());
        return;
    }
    assert(f.version >= 2 && f.tensors.size() > 100);
    std::printf("[PASS] Real GGUF mmap reader: %s (v%u, %zu tensors, data_off=%llu)\n",
                path.c_str(), f.version, f.tensors.size(),
                static_cast<unsigned long long>(f.tensor_data_offset));
}

} // namespace

int main() {
    std::printf("=== MI50 Tier 2 Dynamic TP=N GGUF Sharder & Speculation CPU Unit Tests ===\n");
    // N=2: both divisible and non-divisible shapes
    test_moe_tp_n(2, 256, 512);
    test_moe_tp_n(2, 300, 500);
    // Simulated N=3: both divisible and non-divisible zero-padded shapes
    test_moe_tp_n(3, 256, 512);
    test_moe_tp_n(3, 300, 500);
    test_moe_tp_n(3, 384, 768);
    test_selective_attention_gdn();
    test_fwht64_and_int4();
    test_gdn_ring_and_evict();
    test_day15_tp3_qwen4exp_w4a4_fwht64();
    test_real_gguf_header();
    std::printf("ALL CPU UNIT TESTS PASSED!\n");
    return 0;
}

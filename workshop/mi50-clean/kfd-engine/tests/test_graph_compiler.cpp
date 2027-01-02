#include "graph_compiler.hpp"
#include "kfd_runtime.hpp"
#include "quant_repacker.hpp"

#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

using namespace vegajet::compiler;
using namespace vegajet::quant;

static double cosine_sim(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += static_cast<double>(a[i]) * b[i];
        na  += static_cast<double>(a[i]) * a[i];
        nb  += static_cast<double>(b[i]) * b[i];
    }
    return dot / (std::sqrt(na * nb) + 1e-12);
}

int main() {
    std::printf("=== Priority 7: Declarative Micro-IR + Fusion PassManager + Persistent Bytecode VM ===\n");

    // 1. Full 48-Layer Hybrid Transformer + MoE Graph Lowering, Workspace Interval Packing & SHA-256 Fingerprinting
    {
        VjIrGraph g;
        g.name = "Qwen3.8-48L-Hybrid-MoE";
        uint32_t h_res = g.add_tensor("h_res", true, 1, 2560, 4);
        uint32_t w_rms = g.add_tensor("w_rms", true, 0, 2560, 4);
        uint32_t w_qkv = g.add_tensor("w_qkv", true, 0, 2560, 1);
        uint32_t w_moe = g.add_tensor("w_moe", true, 0, 2560, 1);
        uint32_t kv_pg = g.add_tensor("kv_pages", true, 0, 256, 2);

        for (uint32_t L = 0; L < 48u; ++L) {
            // Attention/SSM pre-norm block: AllReduce -> ResidualAdd -> RMSNorm -> Quantize
            uint32_t t_ar  = g.add_tensor("ar_" + std::to_string(L), false, 1, 2560, 4);
            uint32_t t_res = g.add_tensor("res_" + std::to_string(L), false, 1, 2560, 4);
            uint32_t t_rms = g.add_tensor("rms_" + std::to_string(L), false, 1, 2560, 4);
            uint32_t t_q8  = g.add_tensor("q8_" + std::to_string(L), false, 1, 2560, 1);
            uint32_t t_d   = g.add_tensor("d_" + std::to_string(L), false, 1, 80, 4);
            g.add_node(VjIrOpKind::AllReduce,   "ar",   {h_res},        {t_ar},  1, 2560);
            g.add_node(VjIrOpKind::ResidualAdd, "res",  {t_ar, h_res},  {t_res}, 1, 2560);
            g.add_node(VjIrOpKind::RMSNorm,     "rms",  {t_res, w_rms}, {t_rms}, 1, 2560);
            g.add_node(VjIrOpKind::Quantize,    "qnt",  {t_rms},        {t_q8, t_d}, 1, 2560);

            if ((L % 4u) == 3u) {
                // QSA Attention layer: QKV -> QkNorm -> RoPE -> PagedKvWrite -> Attention
                uint32_t t_qkv = g.add_tensor("qkv_" + std::to_string(L), false, 1, 4608, 4);
                uint32_t t_qn  = g.add_tensor("qn_" + std::to_string(L), false, 1, 4608, 4);
                uint32_t t_rp  = g.add_tensor("rp_" + std::to_string(L), false, 1, 4608, 4);
                uint32_t t_att = g.add_tensor("att_" + std::to_string(L), false, 1, 2560, 4);
                g.add_node(VjIrOpKind::Linear,       "qkv", {w_qkv, t_q8}, {t_qkv}, 4608, 2560);
                g.add_node(VjIrOpKind::QkNorm,       "qkn", {t_qkv, w_rms}, {t_qn}, 16, 256);
                g.add_node(VjIrOpKind::RoPE,         "rope",{t_qn}, {t_rp}, 16, 256, 128u);
                g.add_node(VjIrOpKind::PagedKvWrite, "kvw", {t_rp, kv_pg}, {t_att}, 16, 256);
                g.add_node(VjIrOpKind::Attention,    "attn",{t_att, kv_pg}, {h_res}, 16, 256);
            } else {
                // GDN/SSM layer
                g.add_node(VjIrOpKind::SSM, "gdn", {t_q8, t_d}, {h_res}, 2560, 2560);
            }

            // MoE FFN block: MoERouter -> SharedExpert -> MoEFFN
            uint32_t t_rt = g.add_tensor("rt_" + std::to_string(L), false, 1, 512, 4);
            uint32_t t_sh = g.add_tensor("sh_" + std::to_string(L), false, 1, 2560, 4);
            g.add_node(VjIrOpKind::MoERouter,    "router", {t_q8, w_moe}, {t_rt}, 512, 2560);
            g.add_node(VjIrOpKind::SharedExpert, "shared", {t_q8, w_moe}, {t_sh}, 2560, 2560);
            g.add_node(VjIrOpKind::MoEFFN,       "moeffn", {t_q8, t_rt, t_sh, w_moe}, {h_res}, 2560, 2560);
        }

        // Compile for M=1 (streaming glc/slc ON) and M=16 (L2 cached ON)
        VjIrGraph g_m16 = g;
        auto art1  = VjGraphCompiler::compile(g, 1u, 0x1000000000ULL, 2u);
        auto art16 = VjGraphCompiler::compile(g_m16, 16u, 0x1000000000ULL, 2u);

        assert(art1.fusion.fused_ar_res_rms_quant == 48u);
        assert(art1.fusion.fused_qkv_rope_kv == 12u);
        assert(art1.fusion.fused_mono_moe == 48u);
        assert(art1.fusion.ops_after < art1.fusion.ops_before / 2u);
        assert(art1.workspace.packed_bytes < art1.workspace.naive_sum_bytes / 10u);
        assert((art1.workspace.arena_2m_bytes % (2ULL * 1024ULL * 1024ULL)) == 0ULL);
        assert(art1.sha256_hex.size() == 64u && art1.sha256_hex != art16.sha256_hex);
        assert(!art1.bytecode.empty() && (art1.bytecode[0].flags & kVmFlagNonTemporalW) != 0u);
        assert(!art16.bytecode.empty() && (art16.bytecode[0].flags & kVmFlagNonTemporalW) == 0u);

        std::printf("  [PASS] 48L Hybrid Fusion PassManager: %u -> %u ops (%.2fx collapse | AR+RMS+Q=%u, QKV+RoPE+KV=%u, MonoMoE=%u)\n",
                    art1.fusion.ops_before, art1.fusion.ops_after,
                    static_cast<double>(art1.fusion.ops_before) / art1.fusion.ops_after,
                    art1.fusion.fused_ar_res_rms_quant, art1.fusion.fused_qkv_rope_kv, art1.fusion.fused_mono_moe);
        std::printf("  [PASS] Symbolic Workspace Packing (M=1): %.1f KiB packed vs %.1f KiB naive (%.1fx savings, 2 MiB static arena) | SHA256=%s...\n",
                    art1.workspace.packed_bytes / 1024.0, art1.workspace.naive_sum_bytes / 1024.0,
                    static_cast<double>(art1.workspace.naive_sum_bytes) / art1.workspace.packed_bytes,
                    art1.sha256_hex.substr(0, 12).c_str());
    }

    // 2. Live MI50 GPU Verification: Execute Full Compiled Multi-Op FFN Block in ONE Single AQL Dispatch!
    //    Chain: ResidualAdd -> RMSNorm -> Quantize -> Linear(Gate) -> Linear(Up) -> ActMul(SiLU+Quant) -> Linear(Down)
    //    7 canonical IR ops lowered to 5 bytecode ops executed inside 1 SINGLE vegajet_megakernel_vm AQL dispatch!
    mi50::KfdRuntime rt;
    assert(rt.init(1.0, 64));
    assert(rt.load_hsaco(0, "build/mi50_megakernel.hsaco"));
    assert(rt.load_hsaco(0, "build/vegajet_megakernel_vm.hsaco"));
    const auto* k_vm = rt.get_kernel(0, "vegajet_megakernel_vm");
    assert(k_vm);
    assert(k_vm->private_segment_fixed_size == 0u);
    assert(k_vm->vgpr_count <= 64u);
    std::printf("  [PASS] ELF Introspection vegajet_megakernel_vm: VGPR=%u (<=64) SGPR=%u spill=%u B\n",
                k_vm->vgpr_count, k_vm->sgpr_count, k_vm->private_segment_fixed_size);

    const uint32_t D = 1024u, FF = 512u;
    std::mt19937 rng(2027);
    std::normal_distribution<float> nd(0.0f, 0.25f);

    std::vector<float> x_in(D), res_in(D), w_rms(D);
    for (uint32_t i = 0; i < D; ++i) { x_in[i] = nd(rng); res_in[i] = nd(rng); w_rms[i] = 0.8f + 0.2f * nd(rng); }
    std::vector<float> Wg_f(FF * D), Wu_f(FF * D), Wd_f(D * FF);
    for (float& v : Wg_f) v = nd(rng);
    for (float& v : Wu_f) v = nd(rng);
    for (float& v : Wd_f) v = nd(rng);

    auto Wg = pack_f32_to_vj_q8(Wg_f.data(), FF, D);
    auto Wu = pack_f32_to_vj_q8(Wu_f.data(), FF, D);
    auto Wd = pack_f32_to_vj_q8(Wd_f.data(), D, FF);

    // Allocate external weights/IO and ONE static 2 MiB-aligned workspace arena on GPU 0
    uint64_t d_x     = rt.vram_arena(0).alloc(D * 4, 256);
    uint64_t d_res   = rt.vram_arena(0).alloc(D * 4, 256);
    uint64_t d_wrms  = rt.vram_arena(0).alloc(D * 4, 256);
    uint64_t d_wg_q  = rt.vram_arena(0).alloc(Wg.qs.size(), 256);
    uint64_t d_wg_d  = rt.vram_arena(0).alloc(Wg.ds.size() * 2, 256);
    uint64_t d_wu_q  = rt.vram_arena(0).alloc(Wu.qs.size(), 256);
    uint64_t d_wu_d  = rt.vram_arena(0).alloc(Wu.ds.size() * 2, 256);
    uint64_t d_wd_q  = rt.vram_arena(0).alloc(Wd.qs.size(), 256);
    uint64_t d_wd_d  = rt.vram_arena(0).alloc(Wd.ds.size() * 2, 256);
    uint64_t d_yout  = rt.vram_arena(0).alloc(D * 4, 256);
    uint64_t d_ws    = rt.vram_arena(0).alloc(2ULL * 1024ULL * 1024ULL, 2ULL * 1024ULL * 1024ULL);
    uint64_t d_bar   = rt.vram_arena(0).alloc(256, 256);

    assert(rt.upload_to_vram(0, d_x, x_in.data(), D * 4));
    assert(rt.upload_to_vram(0, d_res, res_in.data(), D * 4));
    assert(rt.upload_to_vram(0, d_wrms, w_rms.data(), D * 4));
    assert(rt.upload_to_vram(0, d_wg_q, Wg.qs.data(), Wg.qs.size()));
    assert(rt.upload_to_vram(0, d_wg_d, Wg.ds.data(), Wg.ds.size() * 2));
    assert(rt.upload_to_vram(0, d_wu_q, Wu.qs.data(), Wu.qs.size()));
    assert(rt.upload_to_vram(0, d_wu_d, Wu.ds.data(), Wu.ds.size() * 2));
    assert(rt.upload_to_vram(0, d_wd_q, Wd.qs.data(), Wd.qs.size()));
    assert(rt.upload_to_vram(0, d_wd_d, Wd.ds.data(), Wd.ds.size() * 2));
    std::vector<uint32_t> zbar(64, 0u);
    assert(rt.upload_to_vram(0, d_bar, zbar.data(), zbar.size() * 4));

    // Build declarative Micro-IR for the 7-op block and compile via VjGraphCompiler!
    VjIrGraph fg;
    fg.name = "LiveGpuFfnBlock";
    auto ext = [&](const char* nm, uint64_t va, uint32_t cols, uint32_t eb) {
        uint32_t id = fg.add_tensor(nm, true, 0, cols, eb);
        fg.tensors[id].external_va = va;
        return id;
    };
    uint32_t tx    = ext("x", d_x, D, 4);
    uint32_t tres  = ext("res", d_res, D, 4);
    uint32_t twrms = ext("wrms", d_wrms, D, 4);
    uint32_t twgq  = ext("wgq", d_wg_q, FF * D, 1);
    uint32_t twgd  = ext("wgd", d_wg_d, FF * (D / 32), 2);
    uint32_t twuq  = ext("wuq", d_wu_q, FF * D, 1);
    uint32_t twud  = ext("wud", d_wu_d, FF * (D / 32), 2);
    uint32_t twdq  = ext("wdq", d_wd_q, D * FF, 1);
    uint32_t twdd  = ext("wdd", d_wd_d, D * (FF / 32), 2);
    uint32_t tyout = ext("yout", d_yout, D, 4);

    // Intermediates packed automatically into d_ws!
    uint32_t t_h    = fg.add_tensor("h", false, 1, D, 4);
    uint32_t t_nrm  = fg.add_tensor("nrm", false, 1, D, 4);
    uint32_t t_xq8  = fg.add_tensor("xq8", false, 1, D, 1);
    uint32_t t_xd   = fg.add_tensor("xd", false, 1, D / 32, 4);
    uint32_t t_gate = fg.add_tensor("gate", false, 1, FF, 4);
    uint32_t t_up   = fg.add_tensor("up", false, 1, FF, 4);
    uint32_t t_mq8  = fg.add_tensor("mq8", false, 1, FF, 1);
    uint32_t t_md   = fg.add_tensor("md", false, 1, FF / 32, 4);

    fg.add_node(VjIrOpKind::ResidualAdd, "res",  {tx, tres},  {t_h}, 1, D);
    fg.add_node(VjIrOpKind::RMSNorm,     "rms",  {t_h, twrms}, {t_nrm}, 1, D, 0, 1e-6f);
    fg.add_node(VjIrOpKind::Quantize,    "qnt",  {t_nrm}, {t_xq8, t_xd}, 1, D);
    fg.add_node(VjIrOpKind::Linear,      "gate", {twgq, twgd, t_xq8, t_xd}, {t_gate}, FF, D);
    fg.add_node(VjIrOpKind::Linear,      "up",   {twuq, twud, t_xq8, t_xd}, {t_up},   FF, D);
    fg.add_node(VjIrOpKind::ActMul,      "silu", {t_gate, t_up}, {t_mq8, t_md}, 1, FF);
    fg.add_node(VjIrOpKind::Linear,      "down", {twdq, twdd, t_mq8, t_md}, {tyout},  D, FF);

    auto compiled = VjGraphCompiler::compile(fg, 1u, d_ws, 2u);
    assert(compiled.bytecode.size() == 5u); // 7 canonical ops -> 5 fused VM ops -> 1 SINGLE AQL DISPATCH!

    uint64_t d_prog = rt.vram_arena(0).alloc(compiled.bytecode.size() * sizeof(VjVmOpDesc), 256);
    assert(rt.upload_to_vram(0, d_prog, compiled.bytecode.data(), compiled.bytecode.size() * sizeof(VjVmOpDesc)));

    struct VmKA { uint64_t prog; uint32_t num_ops; uint32_t pad; uint64_t bar; } vka{
        d_prog, static_cast<uint32_t>(compiled.bytecode.size()), 0u, d_bar
    };
    // 60 persistent WGs x 256 threads = 1 full MI50 GPU executing ALL 5 ops in ONE AQL dispatch!
    assert(rt.dispatch_sync(0, *k_vm, 60u * 256u, 1, 1, 256, 1, 1, &vka, sizeof(vka)));

    std::vector<float> y_gpu(D);
    assert(rt.download_from_vram(0, y_gpu.data(), d_yout, D * 4));

    // Exact FP32 CPU reference
    std::vector<float> h(D), nrm(D), gate(FF, 0.0f), up(FF, 0.0f), mid(FF), y_ref(D, 0.0f);
    double ss = 0.0;
    for (uint32_t i = 0; i < D; ++i) { h[i] = x_in[i] + res_in[i]; ss += h[i] * h[i]; }
    float inv_r = 1.0f / std::sqrt(static_cast<float>(ss / D) + 1e-6f);
    for (uint32_t i = 0; i < D; ++i) nrm[i] = h[i] * inv_r * w_rms[i];
    for (uint32_t r = 0; r < FF; ++r) {
        float sg = 0.0f, su = 0.0f;
        for (uint32_t c = 0; c < D; ++c) { sg += Wg_f[r * D + c] * nrm[c]; su += Wu_f[r * D + c] * nrm[c]; }
        gate[r] = sg; up[r] = su;
        mid[r] = (sg / (1.0f + std::exp(-sg))) * su;
    }
    for (uint32_t r = 0; r < D; ++r) {
        float sd = 0.0f;
        for (uint32_t c = 0; c < FF; ++c) sd += Wd_f[r * FF + c] * mid[c];
        y_ref[r] = sd;
    }
    double cs = cosine_sim(y_ref, y_gpu);
    assert(cs > 0.999);
    std::printf("  [GPU-PASS] Single-AQL-Dispatch Persistent Bytecode VM (7 IR ops -> %zu VM ops -> 1 dispatch): cos=%.6f!\n",
                compiled.bytecode.size(), cs);

    // 3. Live Dual-MI50 Push-Only Dual-BAR0 P2P Fused AR+Res+RMS+Quant -> FFN in ONE Single AQL Dispatch/GPU!
    //    Also compares persistent single-dispatch VM latency vs separate hand-tuned dispatches!
    if (rt.num_gpus() >= 2) {
        assert(rt.load_hsaco(1, "build/mi50_megakernel.hsaco"));
        assert(rt.load_hsaco(1, "build/vegajet_megakernel_vm.hsaco"));
        assert(rt.load_hsaco(0, "build/vj_quant_ops.hsaco"));
        const auto* k_vm1   = rt.get_kernel(1, "vegajet_megakernel_vm");
        const auto* k_gemv0 = rt.get_kernel(0, "vj_gemv_q8_dp4a_kernel");
        assert(k_vm1 && k_gemv0);

        struct VjVmArDescHost {
            uint64_t x_partial_va, peer_tx_va, local_rx_va, peer_flag_va, local_flag_va;
            uint32_t epoch, pad;
        };
        rt.reset_allreduce_mailboxes();

        std::vector<float> x_p0(D), x_p1(D);
        for (uint32_t i = 0; i < D; ++i) { x_p0[i] = 0.6f * x_in[i]; x_p1[i] = 0.4f * x_in[i]; }

        uint64_t d_xp[2], d_res_g[2], d_wrms_g[2], d_q8_g[2], d_d_g[2], d_ar_desc[2], d_prog_g[2], d_bar_g[2];
        const uint64_t pay_base = rt.mailbox_payload_gpu_va();
        const uint64_t flg_base = rt.mailbox_flags_gpu_va();
        for (size_t g = 0; g < 2; ++g) {
            d_xp[g]      = rt.vram_arena(g).alloc(D * 4, 256);
            d_res_g[g]   = rt.vram_arena(g).alloc(D * 4, 256);
            d_wrms_g[g]  = rt.vram_arena(g).alloc(D * 4, 256);
            d_q8_g[g]    = rt.vram_arena(g).alloc(D, 256);
            d_d_g[g]     = rt.vram_arena(g).alloc((D / 32u) * 4, 256);
            d_ar_desc[g] = rt.vram_arena(g).alloc(sizeof(VjVmArDescHost), 64);
            d_prog_g[g]  = rt.vram_arena(g).alloc(sizeof(VjVmOpDesc), 64);
            d_bar_g[g]   = rt.vram_arena(g).alloc(256, 256);
            assert(rt.upload_to_vram(g, d_xp[g], (g == 0) ? x_p0.data() : x_p1.data(), D * 4));
            assert(rt.upload_to_vram(g, d_res_g[g], res_in.data(), D * 4));
            assert(rt.upload_to_vram(g, d_wrms_g[g], w_rms.data(), D * 4));
            assert(rt.upload_to_vram(g, d_bar_g[g], zbar.data(), zbar.size() * 4));

            const size_t peer = 1u - g;
            VjVmArDescHost ard{};
            ard.x_partial_va  = d_xp[g];
            ard.peer_tx_va    = pay_base + peer * 2ULL * 1048576ULL;
            ard.local_rx_va   = pay_base + g    * 2ULL * 1048576ULL;
            ard.peer_flag_va  = flg_base + peer * 4096ULL;
            ard.local_flag_va = flg_base + g    * 4096ULL;
            ard.epoch         = 1u;
            assert(rt.upload_to_vram(g, d_ar_desc[g], &ard, sizeof(ard)));

            VjVmOpDesc op{};
            op.opcode = VM_OP_AR_RES_RMS_QUANT;
            op.flags  = kVmFlagNonTemporalW | kVmFlagSurgicalGlc;
            op.rows   = 1u;
            op.cols   = D;
            op.ptr0   = d_ar_desc[g];
            op.ptr1   = d_res_g[g];
            op.ptr2   = d_wrms_g[g];
            op.ptr3   = d_q8_g[g];
            op.ptr4   = d_d_g[g];
            op.eps    = 1e-6f;
            assert(rt.upload_to_vram(g, d_prog_g[g], &op, sizeof(op)));
        }

        VmKA vka0{d_prog_g[0], 1u, 0u, d_bar_g[0]};
        VmKA vka1{d_prog_g[1], 1u, 0u, d_bar_g[1]};
        assert(rt.dispatch_async(0, *k_vm,  60u * 256u, 1, 1, 256, 1, 1, &vka0, sizeof(vka0)));
        assert(rt.dispatch_async(1, *k_vm1, 60u * 256u, 1, 1, 256, 1, 1, &vka1, sizeof(vka1)));
        assert(rt.wait_idle(0) && rt.wait_idle(1));

        std::vector<int8_t> q0(D), q1(D);
        std::vector<float>  s0(D / 32u), s1(D / 32u);
        assert(rt.download_from_vram(0, q0.data(), d_q8_g[0], D));
        assert(rt.download_from_vram(1, q1.data(), d_q8_g[1], D));
        assert(rt.download_from_vram(0, s0.data(), d_d_g[0], (D / 32u) * 4));
        assert(rt.download_from_vram(1, s1.data(), d_d_g[1], (D / 32u) * 4));
        uint32_t p2p_errs = 0;
        std::vector<float> deq0(D);
        for (uint32_t i = 0; i < D; ++i) {
            if (q0[i] != q1[i]) ++p2p_errs;
            deq0[i] = static_cast<float>(q0[i]) * s0[i >> 5];
        }
        double p2p_cos = cosine_sim(nrm, deq0);
        assert(p2p_errs == 0 && p2p_cos > 0.9995);

        // Latency A/B: 1-dispatch Persistent Bytecode VM (3 chained GEMVs) vs 3 separate AQL dispatches
        VjVmOpDesc chain3[3];
        chain3[0] = compiled.bytecode[1]; // Gate
        chain3[1] = compiled.bytecode[2]; // Up
        chain3[2] = compiled.bytecode[4]; // Down
        chain3[0].flags |= kVmFlagBarrierAfter;
        chain3[1].flags |= kVmFlagBarrierAfter;
        chain3[2].flags &= ~kVmFlagBarrierAfter;
        uint64_t d_c3 = rt.vram_arena(0).alloc(sizeof(chain3), 64);
        assert(rt.upload_to_vram(0, d_c3, chain3, sizeof(chain3)));
        VmKA cka{d_c3, 3u, 0u, d_bar};
        struct GemvKA { uint64_t wq, wd, xq, xd, y; uint32_t rows, cols; };
        GemvKA gka0{d_wg_q, d_wg_d, chain3[0].ptr2, chain3[0].ptr3, chain3[0].ptr4, FF, D};
        GemvKA gka1{d_wu_q, d_wu_d, chain3[1].ptr2, chain3[1].ptr3, chain3[1].ptr4, FF, D};
        GemvKA gka2{d_wd_q, d_wd_d, chain3[2].ptr2, chain3[2].ptr3, chain3[2].ptr4, D, FF};

        constexpr int kIt = 200;
        for (int w = 0; w < 10; ++w) assert(rt.dispatch_sync(0, *k_vm, 60u * 256u, 1, 1, 256, 1, 1, &cka, sizeof(cka)));
        auto tv0 = std::chrono::steady_clock::now();
        for (int it = 0; it < kIt; ++it) assert(rt.dispatch_sync(0, *k_vm, 60u * 256u, 1, 1, 256, 1, 1, &cka, sizeof(cka)));
        double vm_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - tv0).count() / kIt;

        auto ts0 = std::chrono::steady_clock::now();
        for (int it = 0; it < kIt; ++it) {
            assert(rt.enqueue_kernel(0, *k_gemv0, ((FF + 3u) / 4u) * 256u, 1, 1, 256, 1, 1, &gka0, sizeof(gka0)));
            assert(rt.enqueue_kernel(0, *k_gemv0, ((FF + 3u) / 4u) * 256u, 1, 1, 256, 1, 1, &gka1, sizeof(gka1)));
            assert(rt.enqueue_kernel(0, *k_gemv0, ((D  + 3u) / 4u) * 256u, 1, 1, 256, 1, 1, &gka2, sizeof(gka2)));
            assert(rt.submit_batch(0) && rt.wait_idle(0));
        }
        double sep_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - ts0).count() / kIt;

        std::printf("  [GPU-PASS] Dual-MI50 P2P Fused AR+Res+RMS+Quant: cos=%.6f, verify_errs=%u | Persistent VM (1 dispatch)=%.1f us vs 3 separate=%.1f us (%.2fx)\n",
                    p2p_cos, p2p_errs, vm_us, sep_us, sep_us / std::max(vm_us, 0.1));
    }

    std::printf("[PASS] All Priority 7 Graph Compiler & Persistent Bytecode VM tests PASSED!\n");
    return 0;
}

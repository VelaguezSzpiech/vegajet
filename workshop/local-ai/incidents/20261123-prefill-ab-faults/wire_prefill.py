#!/usr/bin/env python3
# Wire the prefill kernels (vj_prefill_fa2 / vj_prefill_gemm / vj_prefill_gdn) into the batch step behind options.
import os
os.chdir('$MNT/coding/projects/vegajet')

def sub(p, pairs):
    s = open(p).read()
    for o, n, c in pairs:
        assert s.count(o) == c, (p, o[:70], s.count(o))
        s = s.replace(o, n)
    open(p, 'w').write(s)

sub('CMakeLists.txt', [
    ('        vj_add_hsaco(vj_moe_dot8       ops/kernels/vj_moe_dot8.hip)\n',
     '        vj_add_hsaco(vj_moe_dot8       ops/kernels/vj_moe_dot8.hip)\n'
     '        vj_add_hsaco(vj_prefill_fa2    ops/kernels/vj_prefill_fa2.hip)\n'
     '        vj_add_hsaco(vj_prefill_gemm   ops/kernels/vj_prefill_gemm.hip)\n'
     '        vj_add_hsaco(vj_prefill_gdn    ops/kernels/vj_prefill_gdn.hip)\n', 1)])
sub('core/kfd_runtime.cpp', [('        "vj_moe_dot8.hsaco",\n',
     '        "vj_moe_dot8.hsaco",\n        "vj_prefill_fa2.hsaco",\n        "vj_prefill_gemm.hsaco",\n        "vj_prefill_gdn.hsaco",\n', 1)])
open('ops/kernels/hsaco_gates.txt', 'a').write(
    'vj_prefill_fa2_quant_kernel tiled\nvj_prefill_fa2_quant_f32q_kernel tiled\n'
    'vj_prefill_gemm_q4a8_64x128_kernel tiled\nvj_prefill_gemm_q4a8_64x64_kernel tiled\nvj_prefill_moe_gu_iq2s_tiled_kernel tiled\n'
    'vj_prefill_gdn_splitv_batch_kernel tiled\nvj_prefill_gdn_normq_kernel tiled\nvj_prefill_gdn_wy_split_kernel tiled\n')

sub('models/ornith/ornith_gpu.hpp', [
    ('    bool        pp_stages       = false;',
     '    bool        pf_fa2          = false;   // M >= 16: head-packed FlashAttention-2 tile kernel\n'
     '    uint32_t    pf_gemm         = 0;       // M >= 16 dense W4A8 GEMM: 0 current, 64 = 64x64 tile, 128 = 64x128 tile\n'
     '    uint32_t    pf_gdn          = 0;       // M >= 16 GDN: 0 current WY (32 WGs), 1 Split-V batch (128 WGs), 2 split WY (128 WGs)\n'
     '    bool        pf_gu_tiled     = false;   // M >= 16 routed Gate+Up: LDS-tiled kernel with a work queue\n'
     '    bool        pp_stages       = false;', 1)])
sub('cli/bench.cpp', [
    ('    uint32_t back_wgs = 180, sfx_max = 11, dgp = 0, dgv = 0;',
     '    uint32_t back_wgs = 180, sfx_max = 11, dgp = 0, dgv = 0, pf_gemm = 0, pf_gdn = 0;\n    bool pf_fa2 = false, pf_gu = false;', 1),
    ('        else if (a == "--pp-stages") pp_stages = true;',
     '        else if (a == "--pp-stages") pp_stages = true;\n'
     '        else if (a == "--pf-fa2") pf_fa2 = true;\n'
     '        else if (a == "--pf-gu-tiled") pf_gu = true;\n'
     '        else if (a == "--pf-gemm") { const int v = std::atoi(next().c_str()); if (v != 0 && v != 64 && v != 128) { std::fprintf(stderr, "--pf-gemm takes 0, 64 or 128\\n"); return 2; } pf_gemm = static_cast<uint32_t>(v); }\n'
     '        else if (a == "--pf-gdn") { const int v = std::atoi(next().c_str()); if (v < 0 || v > 2) { std::fprintf(stderr, "--pf-gdn takes 0, 1 or 2\\n"); return 2; } pf_gdn = static_cast<uint32_t>(v); }', 1),
    ('        gopt.pp_stages = pp_stages;',
     '        gopt.pp_stages = pp_stages;\n        gopt.pf_fa2 = pf_fa2;\n        gopt.pf_gemm = pf_gemm;\n        gopt.pf_gdn = pf_gdn;\n        gopt.pf_gu_tiled = pf_gu;', 1)])

P = 'models/ornith/ornith_gpu.cpp'
s = open(P).read()
rep = [
    # kernel handles
    ('    const kfd::LoadedKernel* moe_down_d8 = nullptr;\n',
     '    const kfd::LoadedKernel* moe_down_d8 = nullptr;\n'
     '    const kfd::LoadedKernel* pf_fa2 = nullptr;          // prefill kernels (optional modules, see OrnithGpuOptions::pf_*)\n'
     '    const kfd::LoadedKernel* pf_gemm = nullptr;\n    const kfd::LoadedKernel* pf_gu = nullptr;\n'
     '    const kfd::LoadedKernel* pf_gdn_sv = nullptr;\n    const kfd::LoadedKernel* pf_gdn_wy = nullptr;\n    const kfd::LoadedKernel* pf_gdn_nq = nullptr;\n'),
    ('        K[g].moe_down_d8      = need_k("vj_moe_down_dot8_kernel");\n',
     '        K[g].moe_down_d8      = need_k("vj_moe_down_dot8_kernel");\n'
     '        if (opt.pf_fa2)           K[g].pf_fa2  = need_k("vj_prefill_fa2_quant_f32q_kernel");\n'
     '        if (opt.pf_gemm == 64u)   K[g].pf_gemm = need_k("vj_prefill_gemm_q4a8_64x64_kernel");\n'
     '        if (opt.pf_gemm == 128u)  K[g].pf_gemm = need_k("vj_prefill_gemm_q4a8_64x128_kernel");\n'
     '        if (opt.pf_gu_tiled)      K[g].pf_gu   = need_k("vj_prefill_moe_gu_iq2s_tiled_kernel");\n'
     '        if (opt.pf_gdn == 1u)     K[g].pf_gdn_sv = need_k("vj_prefill_gdn_splitv_batch_kernel");\n'
     '        if (opt.pf_gdn == 2u)   { K[g].pf_gdn_wy = need_k("vj_prefill_gdn_wy_split_kernel"); K[g].pf_gdn_nq = need_k("vj_prefill_gdn_normq_kernel"); }\n'),
    # state buffers
    ('    uint64_t moe_sorted_ms_va = 0;\n',
     '    uint64_t moe_sorted_ms_va = 0;\n    uint64_t pf_fo_va = 0, pf_sq_va = 0, pf_gdn_bar_va = 0, pf_gu_queue_va = 0;\n'),
    ('        S[g].moe_sorted_ms_va = alloc(kMaxBatch * 8u * 4u);\n',
     '        S[g].moe_sorted_ms_va = alloc(kMaxBatch * 8u * 4u);\n'
     '        if (opt.pf_gdn != 0u) {\n'
     '            S[g].pf_fo_va      = alloc(kMaxBatch * 32ull * 128ull * 4ull, 4096);\n'
     '            S[g].pf_sq_va      = alloc(kMaxBatch * 32ull * 64ull * 4ull, 4096);\n'
     '            S[g].pf_gdn_bar_va = alloc(256u, 256);\n'
     '        }\n'
     '        if (opt.pf_gu_tiled) S[g].pf_gu_queue_va = alloc(256u, 256);\n'),
    ('            zero_buf(S[g].gdn_bar_va, 256u);\n',
     '            zero_buf(S[g].gdn_bar_va, 256u);\n'
     '            if (S[g].pf_gdn_bar_va)  zero_buf(S[g].pf_gdn_bar_va, 256u);\n'
     '            if (S[g].pf_gu_queue_va) zero_buf(S[g].pf_gu_queue_va, 256u);\n'),
    ('    constexpr uint32_t kDownGrpMin = 2u;', '    uint32_t pf_gdn_sense = 0u;\n    constexpr uint32_t kDownGrpMin = 2u;'),
    # dense GEMM
    ('                const uint32_t gx = ((w.rows + 7u) / 8u) * 256u;\n'
     '                assert(rt.enqueue_kernel(g, *K[g].gemm_q4_tcc, gx, (M + 15u) / 16u, 1, 256, 1, 1, &ka, sizeof(ka), barrier));\n',
     '                if (K[g].pf_gemm && M >= 16u && opt.pf_gemm == 128u) {\n'
     '                    assert(rt.enqueue_kernel(g, *K[g].pf_gemm, ((w.rows + 63u) / 64u) * 512u, (M + 127u) / 128u, 1, 512, 1, 1, &ka, sizeof(ka), barrier));\n'
     '                } else if (K[g].pf_gemm && M >= 16u) {\n'
     '                    assert(rt.enqueue_kernel(g, *K[g].pf_gemm, ((w.rows + 63u) / 64u) * 256u, (M + 63u) / 64u, 1, 256, 1, 1, &ka, sizeof(ka), barrier));\n'
     '                } else {\n'
     '                const uint32_t gx = ((w.rows + 7u) / 8u) * 256u;\n'
     '                assert(rt.enqueue_kernel(g, *K[g].gemm_q4_tcc, gx, (M + 15u) / 16u, 1, 256, 1, 1, &ka, sizeof(ka), barrier));\n'
     '                }\n'),
    # attention
    ('                    for (uint32_t r = 0; r < reps_of(5u); ++r)\n'
     '                    assert(rt.enqueue_kernel(g, *K[g].attn_flash, 16u * 256u, M, 1, 256, 1, 1, &fka, sizeof(fka), true));\n',
     '                    if (K[g].pf_fa2 && M >= 16u) {\n'
     '                        assert(rt.enqueue_kernel(g, *K[g].pf_fa2, M * 256u, 1, 1, 256, 1, 1, &fka, sizeof(fka), true));\n'
     '                    } else\n'
     '                    for (uint32_t r = 0; r < reps_of(5u); ++r)\n'
     '                    assert(rt.enqueue_kernel(g, *K[g].attn_flash, 16u * 256u, M, 1, 256, 1, 1, &fka, sizeof(fka), true));\n'),
    # GDN
    ('                    if (use_wy && M >= 8u && !use_ring) {\n',
     '                    if (opt.pf_gdn == 1u && use_wy && M >= 16u && !use_ring) {\n'
     '                        // Split-V batch recurrence, 128 workgroups, one grid barrier per dispatch, norm fused.\n'
     '                        struct SvbKA { uint64_t sring, cq, gab, dec, bs, nw, oq, od, bar, fo, sq;\n'
     '                                       uint32_t M, nk, nv, cdim, strd, zoff, rhead, uring, sense; float eps; uint32_t fuse; };\n'
     '                        if (g == 0) ++pf_gdn_sense;\n'
     '                        const SvbKA ska{S[g].gdn_ssm_ring_va[gi], S[g].gdn_conv_va, S[g].gdn_qkv_gab_va, S[g].gdn_dec_va, S[g].gdn_bsig_va,\n'
     '                                        lw.ssm_norm_va, S[g].mid_q8_va, S[g].mid_ds_va, S[g].pf_gdn_bar_va, S[g].pf_fo_va, S[g].pf_sq_va,\n'
     '                                        M, 8u, 32u, 6144u, 10304u, 6144u, ring_head, 0u, pf_gdn_sense, eps, 1u};\n'
     '                        assert(rt.enqueue_kernel(g, *K[g].pf_gdn_sv, 128u * 256u, 1, 1, 256, 1, 1, &ska, sizeof(ska), true));\n'
     '                    } else if (opt.pf_gdn == 2u && use_wy && M >= 16u && !use_ring) {\n'
     '                        const uint64_t s_cur = S[g].gdn_ssm_ring_va[gi] + static_cast<uint64_t>(ring_head) * 32ULL * 128ULL * 128ULL * 4ULL;\n'
     '                        struct WsKA { uint64_t S, cq, dec, bs, fo, sq; uint32_t M, nk, nv, cdim; };\n'
     '                        const WsKA wska{s_cur, S[g].gdn_conv_va, S[g].gdn_dec_va, S[g].gdn_bsig_va, S[g].pf_fo_va, S[g].pf_sq_va, M, 8u, 32u, 6144u};\n'
     '                        assert(rt.enqueue_kernel(g, *K[g].pf_gdn_wy, 128u * 256u, 1, 1, 256, 1, 1, &wska, sizeof(wska), true));\n'
     '                        struct NqKA { uint64_t fo, sq, gab, nw, oq, od; uint32_t M, nv, strd, zoff; float eps; };\n'
     '                        const NqKA nqka{S[g].pf_fo_va, S[g].pf_sq_va, S[g].gdn_qkv_gab_va, lw.ssm_norm_va, S[g].mid_q8_va, S[g].mid_ds_va, M, 32u, 10304u, 6144u, eps};\n'
     '                        assert(rt.enqueue_kernel(g, *K[g].pf_gdn_nq, 128u * 256u, 1, 1, 256, 1, 1, &nqka, sizeof(nqka), true));\n'
     '                    } else if (use_wy && M >= 8u && !use_ring) {\n'),
    # routed Gate+Up
    ('                    assert(rt.enqueue_kernel(g, *K[g].moe_gu_iq2s_grp, (local_ff / 32u) * 256u, 256u, 1, 256, 1, 1, &ggka, sizeof(ggka), true));\n',
     '                    if (K[g].pf_gu && local_ff % 64u == 0u) {\n'
     '                        struct GuTKA { uint64_t wgu, xq, xds, off, cnt, sms, mq, md, queue; uint32_t lff, D; };\n'
     '                        const GuTKA gt{lw.w_gu_iq2s_va, S[g].x_q8_va, S[g].x_ds_va, S[g].moe_exp_off_va, S[g].moe_exp_cnt_va, S[g].moe_sorted_ms_va,\n'
     '                                       S[g].moe_q8_va, S[g].moe_d_va, S[g].pf_gu_queue_va, local_ff, D};\n'
     '                        assert(rt.enqueue_kernel(g, *K[g].pf_gu, 240u * 256u, 1, 1, 256, 1, 1, &gt, sizeof(gt), true));\n'
     '                    } else\n'
     '                    assert(rt.enqueue_kernel(g, *K[g].moe_gu_iq2s_grp, (local_ff / 32u) * 256u, 256u, 1, 256, 1, 1, &ggka, sizeof(ggka), true));\n'),
]
for o, n in rep:
    assert s.count(o) == 1, o[:80]
    s = s.replace(o, n)
open(P, 'w').write(s)
print('prefill wired')

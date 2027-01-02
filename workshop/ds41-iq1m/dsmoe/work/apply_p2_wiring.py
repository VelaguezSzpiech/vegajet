from pathlib import Path
R=Path('/srv/dev/projects/ds41-iq1m/dsmoe/src')
def rep(path, old, new, count=1):
    p=R/path; s=p.read_text()
    if new in s: return
    if old not in s: raise SystemExit(f'pattern not found in {path}: {old[:80]!r}')
    s=s.replace(old,new,count); p.write_text(s)

# switches
rep('core/ds41_iq1m_switches.hpp',
    '    kRow1Pairs   = 1u << 26, // one row: fuse O_A+O_B and shared GU+down into two resident launch pairs\n',
    '    kRow1Pairs   = 1u << 26, // one row: fuse O_A+O_B and shared GU+down into two resident launch pairs\n    kRow1P2      = 1u << 27, // one row Q5_K/Q8_0: 2-ahead software-pipelined dense kernels\n')
rep('core/ds41_iq1m_switches.hpp',
    '    {"row1pairs", kRow1Pairs, nullptr},\n',
    '    {"row1pairs", kRow1Pairs, nullptr},     {"row1p2", kRow1P2, nullptr},\n')

# manifest
rep('cmake/hsaco_manifest.cmake',
    'vj_hsaco_register(NAME vj_ds41_iq1m_dense_row1_pairs SRC ops/kernels/vj_ds41_iq1m_dense_row1_pairs.hip LANE ds41_step0)\n',
    'vj_hsaco_register(NAME vj_ds41_iq1m_dense_row1_pairs SRC ops/kernels/vj_ds41_iq1m_dense_row1_pairs.hip LANE ds41_step0)\nvj_hsaco_register(NAME vj_ds41_iq1m_dense_row1_pipe2 SRC ops/kernels/vj_ds41_iq1m_dense_row1_pipe2.hip LANE ds41_step0 FLAGS -DVJ_ROW1_VGPR=64 -DVJ_ROW1_WAVES=4)\n')

# gate table
rep('ops/kernels/hsaco_gates.txt',
    'vj_ds41_iq1m_dense_q5k_row1_q8prep_f32 tiled\n',
    'vj_ds41_iq1m_dense_q5k_row1_q8prep_f32 tiled\nvj_ds41_iq1m_dense_q5k_row1_p2_f32 tiled\nvj_ds41_iq1m_dense_q5k_gu_row1_p2_f32 tiled\nvj_ds41_iq1m_dense_q8_0_row1_p2_f32 stream\n')

# backend header fields
rep('core/ds41_iq1m_kfd_backend.hpp',
    '        const kfd::LoadedKernel* q5k_row1_q8prep = nullptr;\n',
    '        const kfd::LoadedKernel* q5k_row1_q8prep = nullptr;\n        const kfd::LoadedKernel* q5k_row1_p2 = nullptr;\n        const kfd::LoadedKernel* q5k_gu_row1_p2 = nullptr;\n        const kfd::LoadedKernel* q8_row1_p2 = nullptr;\n')

# backend load and resolve
rep('core/ds41_iq1m_kfd_backend.cpp',
    '            (void)load_opt(r, dir + "/vj_ds41_iq1m_dense_row1_q8prep.hsaco");\n',
    '            (void)load_opt(r, dir + "/vj_ds41_iq1m_dense_row1_q8prep.hsaco");\n            (void)load_opt(r, dir + "/vj_ds41_iq1m_dense_row1_pipe2.hsaco");\n')
rep('core/ds41_iq1m_kfd_backend.cpp',
    '        kc.q5k_row1_q8prep = kernel(r, "vj_ds41_iq1m_dense_q5k_row1_q8prep_f32");\n',
    '        kc.q5k_row1_q8prep = kernel(r, "vj_ds41_iq1m_dense_q5k_row1_q8prep_f32");\n        kc.q5k_row1_p2 = kernel(r, "vj_ds41_iq1m_dense_q5k_row1_p2_f32");\n        kc.q5k_gu_row1_p2 = kernel(r, "vj_ds41_iq1m_dense_q5k_gu_row1_p2_f32");\n        kc.q8_row1_p2 = kernel(r, "vj_ds41_iq1m_dense_q8_0_row1_p2_f32");\n')
rep('core/ds41_iq1m_kfd_backend.cpp',
    '    if (std::strcmp(name, "vj_ds41_iq1m_dense_q5k_row1_q8prep_f32") == 0) return kc.q5k_row1_q8prep;\n',
    '    if (std::strcmp(name, "vj_ds41_iq1m_dense_q5k_row1_q8prep_f32") == 0) return kc.q5k_row1_q8prep;\n    if (std::strcmp(name, "vj_ds41_iq1m_dense_q5k_row1_p2_f32") == 0) return kc.q5k_row1_p2;\n    if (std::strcmp(name, "vj_ds41_iq1m_dense_q5k_gu_row1_p2_f32") == 0) return kc.q5k_gu_row1_p2;\n    if (std::strcmp(name, "vj_ds41_iq1m_dense_q8_0_row1_p2_f32") == 0) return kc.q8_row1_p2;\n')

# flow: q5k_wide symbol selection
rep('core/ds41_iq1m_flow_m6.hpp',
    '        a.add_to_out = (groups << 8) | 2u;\n        return launch("vj_ds41_iq1m_dense_q5k_row1_f32", groups * block, ng, a, block);',
    '        a.add_to_out = (groups << 8) | 2u;\n        const char* sym = (flowsw::on(flowsw::kRow1P2) && dense_m1(a.m_tokens))\n            ? "vj_ds41_iq1m_dense_q5k_row1_p2_f32" : "vj_ds41_iq1m_dense_q5k_row1_f32";\n        return launch(sym, groups * block, ng, a, block);')
# flow: GU row1 symbol selection
rep('core/ds41_iq1m_flow_m6.hpp',
    '                gu_ok = launch("vj_ds41_iq1m_dense_q5k_gu_row1_f32", kGuG * 320u, 1u, gu, 320u);',
    '                const char* gsym = flowsw::on(flowsw::kRow1P2)\n                    ? "vj_ds41_iq1m_dense_q5k_gu_row1_p2_f32" : "vj_ds41_iq1m_dense_q5k_gu_row1_f32";\n                gu_ok = launch(gsym, kGuG * 320u, 1u, gu, 320u);')
# flow: q8 row1 symbol selection (standalone launch_q8; q8prep pair branch remains old-phase for now)
rep('core/ds41_iq1m_flow_m6.hpp',
    '        const char* q8_sym = q8_row1 ? "vj_ds41_iq1m_dense_q8_0_row1_f32"\n                                     : (use_q8_m6 ? "vj_ds41_iq1m_dense_q8_0_m6_f32" : "vj_ds41_iq1m_dense_q8_0_f32");',
    '        const char* q8_sym = q8_row1 ? (flowsw::on(flowsw::kRow1P2) ? "vj_ds41_iq1m_dense_q8_0_row1_p2_f32"\n                                                                  : "vj_ds41_iq1m_dense_q8_0_row1_f32")\n                                     : (use_q8_m6 ? "vj_ds41_iq1m_dense_q8_0_m6_f32" : "vj_ds41_iq1m_dense_q8_0_f32");')
print('p2 wiring applied')

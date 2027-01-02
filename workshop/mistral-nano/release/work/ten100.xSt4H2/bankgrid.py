from pathlib import Path
src=Path('origin')
out=Path('staged/ops/kernels/m5n')
p=(src/'vj_m5n_gemv_m_body.hiph').read_text()
i=p.index('// 1024 columns and more')
j=p.index('// fmv_bf16_wg',i)
s=p[i:j]
s=s.replace('template <uint32_t MM, uint32_t W = 4u>','''// Tiled groups reuse the same N block for adjacent M tiles in L2. They have two complete rows per wave,
// separate scales or fixed 3072-column inline scales, and no activation epilogue.
template <uint32_t MM, uint32_t W = 4u, bool Tiled = false, bool Fixed = false>''')
s=s.replace('const uint32_t K = seg.cols;', '''constexpr int cache = Tiled ? (MM == 6 ? 1 : 0) : 3;
    const uint32_t K = Fixed ? 3072u : seg.cols;''')
s=s.replace('if (K == 512u)', 'if (!Tiled && K == 512u)')
s=s.replace('const uint32_t qs = seg.xd ? K : K + (nb << 2), ds = seg.xd ? nb << 2 : qs;', '''const bool separate = Tiled ? !Fixed : seg.xd != nullptr;
    const uint32_t qs = separate ? K : K + (nb << 2), ds = separate ? nb << 2 : qs;''')
s=s.replace('make_srd(seg.xd ?','make_srd(separate ?')
s=s.replace('const bool has0 = r0 < rows, has1 = p + 1u < rg && r1 < rows;','const bool has0 = Tiled || r0 < rows, has1 = Tiled || (p + 1u < rg && r1 < rows);')
s=s.replace('if (has0 && lane < n16)', 'if (Fixed || (has0 && lane < n16))')
s=s.replace('buf<uint4, 3>','buf<uint4, cache>').replace('buf<uint16_t, 3>','buf<uint16_t, cache>')
s=s.replace('L.xq[i] = buf<uint4>(sq, (i >> 6) * qs +','L.xq[i] = buf<uint4>(sq, ((i >> 6) & 255u) * (qs & 0x00ffffffu) +')
s=s.replace('L.xd[i] = buf<float>(sd, (i >> 5) * ds +','L.xd[i] = buf<float>(sd, ((i >> 5) & 255u) * (ds & 0x00ffffffu) +')
s=s.replace('                    VJ_SCHED_BARRIER();\n                }','                    if (!Tiled || t % 2 == 1) VJ_SCHED_BARRIER();\n                }')
s=s.replace('        if (has1) emit_', '        if constexpr (Tiled) VJ_SCHED_BARRIER();\n        if (has1) emit_')
s=s.replace('    if (seg.flags & kSegQ8Out)', '    if (!Tiled && (seg.flags & kSegQ8Out))')
s=s.replace('wave, seg.flags,','wave, Tiled ? 0u : seg.flags,')
(out/'vj_m5n_gemv_m_body.hiph').write_text(p[:i]+s+p[j:])
p=Path('grid3.hip').read_text()
p=p[:p.index('// Each lane')] + '''// Interleave M tiles within each block of eight outputs to keep Q8 weights in L2.
#include "ops/kernels/m5n/vj_m5n_gemv_m_body.hiph"
''' + p[p.index('#include "ops/kernels/vj_m5n_gdp_stage.hiph"'):]
p=p.replace('void tile2d(', 'void vj_m5n_grid(')
p=p.replace('    const auto* a =','''    constexpr unsigned WIDTH = M5N_GRID_M, RB = 8;
    static_assert(WIDTH == 8 || WIDTH == 6);
#ifdef M5N_GRID_FIXED
    constexpr bool fixed=true;
#else
    constexpr bool fixed=false;
#endif
    const auto* a =''')
p=p.replace('seg_wg<WIDTH>', 'seg_wg<WIDTH,4,true,fixed>')
(out/'vj_m5n_grid.hip').write_text(p)

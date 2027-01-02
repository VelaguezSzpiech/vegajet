from pathlib import Path
import re
dest=Path("finish")
for f in ['ops/kernels/m5n','tools/m5n']:(dest/f).mkdir(parents=True,exist_ok=True)
s=Path('flagx.hip').read_text()
s=s.replace('// One tag per row or per producer wave.', '// One release flag per row, following the 6 KiB payload.')
s=re.sub(r'#if BITS==32\n(.*?)#else\n.*?#endif\n',r'\1',s,flags=re.S)
s=s.replace(', leader=WAVE?(i&63u):i','').replace('2*768+(WAVE?(i>>6)*16:0)','2*768').replace('unsigned fail[16];','unsigned fail;').replace('#if !WAVE\n    __syncthreads();\n#endif','    __syncthreads();').replace('if(!leader)','if(!i)').replace('fail[WAVE?i>>6:0]','fail')
s=re.sub(r'    if\(fail\) \{.*?    \}\n','    if(fail)return false;  // uniform across the workgroup, host rejects status before consuming results\n',s,flags=re.S)
s=s.replace('void flagx(', 'void vj_m5n_row_mix(')
p=dest/'ops/kernels/m5n/vj_m5n_row_mix.hip';p.write_text(s)
src=Path('bank/tools/m5n/vj_m5n_engine.cpp').read_text()
def repl(a,b):
 global src
 assert src.count(a)==1,(a,src.count(a));src=src.replace(a,b)
repl('    vjhsa::Kernel recent;', '    vjhsa::Kernel row_mix, recent;')
repl('        s.pick = K("rf8", "vj_m5n_pick");','        s.row_mix = K("vj_m5n_row_mix", "vj_m5n_row_mix");\n        s.pick = K("rf8", "vj_m5n_pick");')
repl('    std::array<uint32_t, kLaneCellClasses> used{}, used_done{};', '''    // Row flags need independent banks. A tagged activation word could otherwise look like a ready flag.
    static constexpr uint32_t cell_layouts = kLaneCellClasses + (kCompact ? vm::kLaneMaxRows - 8 : 0);
    std::array<uint32_t, cell_layouts> used{}, used_done{};''')
repl('size_t(lanes > 1 ? kLaneCellClasses : vm::kCellClasses)','size_t(lanes > 1 ? cell_layouts : vm::kCellClasses)')
repl('        a.tag = used[layout] & 0xFFFFu;', '''        if (layout >= kLaneCellClasses) a.seq = used[layout];  // 32-bit epoch for this width, including after a recorded-step discard
        a.tag = used[layout] & 0xFFFFu;''')
repl('        const uint32_t layout = M == 1 ? (norm ? kMixLat1 : kMix1) : mix_layout(M) + (norm ? 1 : 0);  // norm: M <= 4','''        const bool row_mix = kCompact && lanes>1 && M>=9 && M<=vm::kLaneMaxRows && fast_m() && cells && half && merged();
        const uint32_t layout = row_mix ? kLaneCellClasses + M - 9 : M == 1 ? (norm ? kMixLat1 : kMix1) : mix_layout(M) + (norm ? 1 : 0);''')
repl('s.q.dispatch(s.k.ar_mix_fast, vm::MixFastKA', 's.q.dispatch(row_mix ? s.row_mix : s.k.ar_mix_fast, vm::MixFastKA')
(dest/'tools/m5n/vj_m5n_engine.cpp').write_text(src)
b=Path('bank/tools/m5n/build_engine.sh').read_text().replace('for name in up4 up8 down4 down8','for name in row_mix up4 up8 down4 down8').replace('            up*) k=compact;', '            row_mix) k=row_mix; flags="-DVJ_GEMV_ROWS=2 -DM5N_PACKED";;\n            up*) k=compact;')
(dest/'tools/m5n/build_engine.sh').write_text(b)
(dest/'tools/m5n/compact_abi.txt').write_text(Path('bank/tools/m5n/compact_abi.txt').read_text()+'vj_m5n_row_mix=280\n')

from pathlib import Path
src=Path('../../src/tools/m5n')
p=src/'build_engine.sh'
s=p.read_text()
i=s.index('    else\n        long_flag="$long_flag -DM5N_COW"')
if 'M5N_WAVE_SPLIT' not in s:p.write_text(s[:i]+Path('splitbuild').read_text()+s[i:])
p=src/'vj_m5n_engine.cpp'
s=p.read_text()
if 'M5N_WAVE_SPLIT' in s:raise SystemExit()
s=s.replace('struct Rank {','''struct Rank {
#ifdef M5N_WAVE_SPLIT
    vjhsa::Kernel split[4][3], pure5;
    int8_t* norm_q;
    float *norm_d, *partial;
#endif''')
s=s.replace('        Kernels& k = s.k;','''        Kernels& k = s.k;
#ifdef M5N_WAVE_SPLIT
        constexpr const char* names[] = {"vj_m5n_wave_up10", "vj_m5n_wave_up_wide", "vj_m5n_wave_out20", "vj_m5n_wave_out30"};
        for (unsigned j = 0; j < 4; ++j) {
            s.split[j][0] = K(names[j], "wave64");
            s.split[j][1] = K(names[j], "merge64");
            if (j >= 2) s.split[j][2] = K(names[j], "norm64");
        }
        s.pure5 = K("vj_m5n_wave_five", "pure5");
        s.norm_q = static_cast<int8_t*>(s.q.alloc(30 * 512));
        s.norm_d = f(s, 30 * 16);
        s.partial = f(s, 3072 * 30 * 2);
#endif''',1)
i=s.index('        if (t.a.m > 8) {')
s=s[:i]+'''#ifdef M5N_WAVE_SPLIT
        // Only the measured single-product shapes. Keep BF16 router and GDP gate work fused.
        if (lane_step && t.a.nseg == 1 && !t.a.gate_wgs && !t.a.router_wgs &&
            (t.a.m == 10 || t.a.m == 20 || t.a.m == 30)) {
            auto a = t.a;
            auto& g = a.seg[0];
            const unsigned m = a.m;
            const bool up = g.cols == 3072 && (g.rows == 1376 || g.rows == 1344) && g.flags == (vm::kSegCrelu2 | vm::kSegQ8Out);
            const bool out = g.cols == 512 && g.rows == 3072 && g.flags == vm::kSegHNorm && m >= 20;
            if (up || out) {
                const unsigned idx = up ? (m == 10 ? 0 : 1) : (m == 20 ? 2 : 3);
                const auto& z = s.split[idx];
                if (out) {
                    a.gdp.proj = uint64_t(s.norm_q);
                    a.gdp.rec = uint64_t(s.norm_d);
                    s.q.dispatch(z[2], a, true, m, 1, 1, 128);
                    g.xq = s.norm_q;
                    g.xd = s.norm_d;
                }
                const unsigned tiles = (g.rows + 63) / 64, split = idx == 0 ? 4 : 2;
                const unsigned waves = std::max((m + 3) / 4, (239 + tiles * split) / (tiles * split));
                g.wg_end = tiles;
                a.gdp.proj = uint64_t(s.partial);
                // One float per lane, row and level of the binary reduction stack.
                const unsigned bytes = waves * 64 * 4 * sizeof(float) * (split == 4 ? 4 : 5);
                s.q.dispatch(z[0], a, true, tiles, split, 1, waves * 64, bytes);
                s.q.dispatch(z[1], a, true, tiles, m, 1, 64);
                return;
            }
            if (m == 10 && !g.flags && g.rows == 3072 &&
                (g.cols == 1536 || g.cols == 1600 || g.cols == 1632 || g.cols == 4096)) {
                g.wg_end = g.rows;
                s.q.dispatch(s.pure5, a, true, g.rows, 1, 1, 128);
                return;
            }
        }
#endif
'''+s[i:]
p.write_text(s)

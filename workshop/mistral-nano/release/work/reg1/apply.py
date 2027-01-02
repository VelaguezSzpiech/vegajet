from pathlib import Path
src=Path('../../src')
t=src/'tools/m5n'
kern=src/'ops/kernels/m5n'
p=kern/'vj_m5n_lanes_abi.hpp'
s=p.read_text()
needle='inline constexpr uint32_t kLaneRuns'
s=s.replace(needle,'''// A draft needs two (score, id) pairs in the target's two-word result buffer.
inline constexpr uint32_t kDraftBatch = kLaneMaxRows == 30 ? kLaneMaxLanes : 4;
static_assert(2 * kDraftBatch <= kLaneMaxRows);
'''+needle)
p.write_text(s)
p=t/'m5n_wide_sched.hpp'
s=p.read_text().replace('start += 4','start += kDraftBatch').replace('start + 4','start + size_t(kDraftBatch)')
p.write_text(s)
p=src/'tests/test_m5n_wide_sched.cpp'
s=p.read_text().replace('draft_h[4]','draft_h[kDraftBatch]').replace('draft_lane[4]','draft_lane[kDraftBatch]').replace('rows.size() <= 4','rows.size() <= kDraftBatch').replace('from[t] < 4','from[t] < kDraftBatch')
p.write_text(s)
p=t/'vj_m5n_engine.cpp'
s=p.read_text().replace('constexpr uint32_t kDraftLanes = 4;  // chats in one draft launch; the host\'s result page holds as many','constexpr uint32_t kDraftLanes = vm::kDraftBatch;')
s=s.replace('split[4][3], pure5;', 'split[4][3], pure5, direct[vm::kLaneMaxRows + 1], ep;')
s=s.replace('        s.pure5 = K(','''        for (unsigned m = 8; m <= vm::kLaneMaxRows; ++m)
            s.direct[m] = K(("vj_m5n_reg" + std::to_string(m)).c_str(), "direct");
        s.ep = K("vj_m5n_reg8", "ep");
        s.pure5 = K(''')
s=s.replace('        // Only the measured single-product shapes. Keep BF16 router and GDP gate work fused.', '''        // Direct Q8 reads one weight block per wave across the active batch.
        // Narrower down and vocabulary projections benefit through 17 rows.
        if (lane_step && t.a.nseg == 1 && !t.a.gate_wgs && !t.a.router_wgs && t.a.m >= 8 && t.a.m <= vm::kLaneMaxRows) {
            auto a = t.a;
            auto& g = a.seg[0];
            const unsigned m = a.m;
            const bool up = g.cols == 3072 && (g.rows == 1376 || g.rows == 1344 || g.rows == 4096) &&
                            g.flags == (vm::kSegCrelu2 | vm::kSegQ8Out);
            const bool down = !g.flags && g.rows == 3072 &&
                              (g.cols == 1536 || g.cols == 1600 || g.cols == 1632 || g.cols == 4096);
            const bool vocab = !g.flags && g.cols == 3072 && g.rows >= 87000;
            if ((up || ((down || vocab) && m <= 17)) && !(g.rows % 8)) {
                g.wg_end = g.rows / 8;
                s.q.dispatch(s.direct[m], a, true, g.wg_end, 1, 1, 512);
                if (up) s.q.dispatch(s.ep, a, true, (g.rows + 255) / 256, m);
                return;
            }
        }
        // Keep the existing paths for other shapes and grouped router work.''')
assert 's.direct[m] = K' in s and 'kDraftLanes = vm' in s
p.write_text(s)
p=t/'build_engine.sh'
s=p.read_text()
i=s.index('        for variant in up10')
s=s[:i]+'''        for m in $(seq 8 30); do
            case "$m" in 8|10|16) ilp=2;; *) ilp=1;; esac
            l1=0
            if [ "$m" -ge 18 ]; then l1=1; fi
            n=long20_vj_m5n_reg$m
            "$rocm/bin/hipcc" --offload-arch=gfx906 --genco -fuse-cuid=none -O3 -std=c++17 -I"$src" $long_flag \\
                -DWIDTH="$m" -DILP="$ilp" -DL1="$l1" -x hip "$src/ops/kernels/m5n/vj_m5n_reg.hip" -o "$out/$n.hsaco"
            "$rocm/lib/llvm/bin/clang-offload-bundler" --type=o --unbundle --input="$out/$n.hsaco" \\
                --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --output="$out/$n.co"
        done
'''+s[i:]
p.write_text(s)
(kern/'vj_m5n_reg.hip').write_text(Path('release.hip').read_text().replace('{\n\n            ','{\n            '))

# SPDX-License-Identifier: AGPL-3.0-only
"""Build two separate CPU fixtures, without mixing kernel headers or linking the TUs."""
from pathlib import Path
import subprocess

fixture = Path('extra_far_refine.cpp').read_text()
layout = Path('src/core/hy41_attn_layout.hpp').read_text()
row = layout[layout.index('struct ScreenRowsKA {'):layout.index('static_assert(sizeof(ScreenRowsKA)')]
for tree in ('stock', 'src'):
    text = (fixture[:fixture.index('        // Save the unscreened')] +
            fixture[fixture.index('        run(vj_hy41_far_screen_rows'):])
    if tree == 'src':
        text = text.replace('"ops/kernels/vj_hy41_stripe_index.hip"', '"../addon.hip"')
    else:
        # Only the test's grouping struct is needed; no D02 kernel in this executable.
        text = text.replace('int main() {', row + '\nint main() {')
        text = text.replace('run(vj_hy41_far_screen_rows,a,(screen_union(a)+255)/256);', '')
        text = text.replace('run(vj_hy41_far_refine,s,kIGroups);',
                            's.screen=a.screen; run(vj_hy41_stripe_scan,s,kIGroups);')
        if 'vj_hy41_far_' in text:
            raise ValueError('unexpected candidate reference')
    text = text[:text.index('            alignas(16) decltype(out) expected;')] + text[text.index('            printf("pos='):]
    start = text.index('            printf("pos=')
    text = text[:start] + '''            assert(fwrite(&count,sizeof count,1,stdout)==1);
            assert(fwrite(out,sizeof out,1,stdout)==1);
''' + text[text.index('            std::vector<Pick> best;'):]
    text = text.replace('printf("PASS %u', 'fprintf(stderr,"PASS %u')
    path = Path(tree + '-build/control.cpp')
    path.write_text(text)
    exe = path.with_suffix('')
    subprocess.run(['clang++','-std=c++20','-O2','-march=native','-ffp-contract=off',
                    '-fno-stack-protector','-DHY41_EMU',f'-I{tree}/tests/hy41_hip_emu',
                    f'-I{tree}',f'-I{tree}/include','-pthread','-Wno-everything',path,'-o',exe],check=True)
    with open(tree+'.cells','xb') as f:
        subprocess.run([exe],stdout=f,check=True)
raw = Path('stock.cells').read_bytes()
if len(raw) != 67*(4+3*512*16) or raw != Path('src.cells').read_bytes():
    raise ValueError('control mismatch')
print('PASS independent stock TU vs split TU: 67 counts and 67 x 3 x 512 cells including guard')

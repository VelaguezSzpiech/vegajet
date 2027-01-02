#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Check rolling loop scheduling and that owner probes embed the gated ISA."""
from pathlib import Path
import re, subprocess


def dump(*args):
    return subprocess.check_output(['llvm-objdump', *args], text=True)


def symbol(path):
    data = dump('-d','--mcpu=gfx906','--disassemble-symbols=roll_strip4',path)
    code = []
    for line in data.splitlines():
        if '//' not in line: continue
        asm, words = line.split('//',1)
        code.append(words.split(':',1)[1].strip())
        if asm.strip() == 's_endpgm': break
    assert code and asm.strip() == 's_endpgm', path
    return code


for m in range(4,13):
    path = Path(f'obj/long20_roll{m}.co')
    isa = path.with_suffix('.isa').read_text()
    entry = int(re.search(r'([0-9a-fA-F]+) <roll_strip4>:',isa)[1],16)
    back = re.search(r's_cbranch_scc0\s+65\d+.*<roll_strip4\+0x([0-9a-fA-F]+)>',isa)
    start = entry + int(back[1],16)
    begin = isa.rindex('\n',0,isa.index(f'// {start:012X}:'))
    pre,loop,drain = isa[:begin],isa[begin:back.start()],isa[back.end():]
    for part in (pre,loop):
        assert part.count('buffer_load_dwordx4') == 2 and part.count('buffer_load_ushort') == 1
    assert 'buffer_load' not in drain and 'v_dot4' not in pre
    for part in (loop,drain):
        assert part.count('v_dot4_i32_i8') == 8*m and part.count('v_fmac_f32') == m
        assert part.count('v_mul_f32') == m and part.count('v_cvt_f32_i32') == m
    assert 'ds_' not in loop and isa.count('s_barrier') == 1
    assert loop.count('s_load_dwordx8') == m
    span = loop[loop.rindex('buffer_load'):].split('vmcnt(')[0]
    covered = span.count('v_dot4_i32_i8')
    assert covered == 8*m, (m,covered)
    gated = symbol(path)
    for kind in ('sim','cold'):
        exe = Path(f'obj/{kind}{m}')
        dump('--offloading',exe)
        embedded = Path(str(exe)+'.0.hipv4-amdgcn-amd-amdhsa--gfx906')
        assert gated == symbol(embedded), exe
    print(f'M={m} LDS_dynamic={1024*m} bytes; 2x16+2 bytes/lane/block, '
          f'{covered} DOTs before next VM wait; SMEM waits={loop.count("lgkmcnt(")}; '
          'sim/cold instructions equal gated kernel PASS')

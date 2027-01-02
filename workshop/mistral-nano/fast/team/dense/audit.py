#!/usr/bin/env python3
"""Offline gfx906 code shape checks; not a timing prediction."""
from pathlib import Path
import re
for m in range(2,13):
    text=Path(f'obj/long20_once{m}.isa').read_text()
    parts=re.split(r'(?m)^\w+ <once_strip([48])>:\s*$',text)
    assert len(parts)==5
    for s,body in zip(parts[1::2],parts[2::2]):
        expected={'buffer_load_dwordx4':2,'buffer_load_ushort':1,'v_dot4_i32_i8':8*m,
                  'v_fmac_f32':m,'s_barrier':1,'s_load_dwordx8':m}
        for op,n in expected.items():
            count=len(re.findall(r'(?m)^\s*'+op,body))
            assert count==n,(m,s,op,count,n)
        assert not re.search(r'(?m)^\s*(flat_|global_load|scratch_|v_mul_lo_u32|.*atomic_)',body)
        print(f'M{m} S{s}: 2 x 16B + 2B weights, {8*m} dot4 + {m} fmac per iteration, one CTA barrier PASS')
    for exe in ('sim','cold'):
        assert Path(f'obj/{exe}{m}').is_file()
print('DERIVED isolated GDP projection with router (6912 output rows, K=3072)')
for m in range(2,13):
    h=2 if m<8 else {10:5,12:6}.get(m,4)
    passes=(m+h-1)//h
    size=6912*3072*34//32
    print(f'M{m} stock_weight_bytes={size*passes} once_weight_bytes={size} stock_partial_R+W={2*4*m*6912*4} once_partial_global=0')

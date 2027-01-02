#!/usr/bin/env python3
"""regs.py OBJ...   registers, local memory and possible waves per SIMD, read from the object's metadata"""
import re, subprocess, sys
for f in sys.argv[1:]:
    t = subprocess.run(['/opt/rocm-6.4.1/llvm/bin/llvm-readelf', '--notes', f], capture_output=True, text=True).stdout
    for b in re.split(r'\n\s*- \.a', t)[1:]:
        g = lambda k: int(re.search(rf'\.{k}:\s+(\d+)', b)[1])
        n = re.search(r'\.name:\s+(vj\w+)', b)
        if n: v = g('vgpr_count'); print(f"{n[1]:28s} VGPR {v:3d} SGPR {g('sgpr_count'):3d} LDS {g('group_segment_fixed_size'):6d} spills {g('vgpr_spill_count')}/{g('sgpr_spill_count')} waves per SIMD {min(10, 256//((v+3)//4*4))}")

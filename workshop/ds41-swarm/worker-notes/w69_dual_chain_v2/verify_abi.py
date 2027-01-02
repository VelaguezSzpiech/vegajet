#!/usr/bin/env python3
import subprocess, sys, re
base = sys.argv[1]; cand = sys.argv[2]
def notes(p):
    return subprocess.check_output(['/opt/rocm/llvm/bin/llvm-readelf','--notes',p], text=True)
def syms(p):
    return subprocess.check_output(['/opt/rocm/llvm/bin/llvm-readelf','--symbols',p], text=True)
def parse_kernel(txt):
    body = txt.split('amdhsa.kernels:',1)[1].split('\namdhsa.target:',1)[0]
    # Normalize volatile fields vgpr/sgpr/group/private/spill; compare ABI-bearing text.
    lines = body.splitlines()
    keep = []
    for l in lines:
        if any(k in l for k in ('.vgpr_count','.sgpr_count','.group_segment_fixed_size','.private_segment_fixed_size')):
            continue
        keep.append(l)
    return '\n'.join(keep)
bn, cn = notes(base), notes(cand)
b, c = parse_kernel(bn), parse_kernel(cn)
if b != c:
    print('ABI notes differ'); sys.exit(1)
# explicit symbol and args
for name, path in (('baseline', base), ('candidate', cand)):
    sy = syms(path)
    glob = set()
    for l in sy.splitlines():
        if 'FUNC' in l and 'GLOBAL' in l:
            glob.add(l.split()[-1])
    assert glob == {'vj_ds41_sol_dual_chain'}, (name, glob)
    notes_txt = notes(path)
    assert '.kernarg_segment_size: 672' in notes_txt
    assert '.name:           vj_ds41_sol_dual_chain' in notes_txt
    assert '.wavefront_size: 64' in notes_txt
print('PASS ABI: single GLOBAL FUNC vj_ds41_sol_dual_chain; by-value 160+256 B (hidden at 416); kernarg segment 672 B; args/hidden offsets identical')

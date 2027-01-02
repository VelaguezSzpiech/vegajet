#!/usr/bin/env python3
"""Check only the offline lane's gfx906 ELF objects and derive launch totals."""
from pathlib import Path
import hashlib, re, subprocess
root = Path(__file__).resolve().parent
kernels = {'rows_q8s16': (1024,136), 'rows_q8s8': (512,136), 'rmq': (512,256), 'split_first2_walk4': (768,216)}

def metrics(f):
    note = subprocess.check_output(['llvm-readelf-18','-n',str(f)],text=True)
    asm = subprocess.check_output(['llvm-objdump-18','--mcpu=gfx906','-h','-d',str(f)],text=True)
    fields = {k:int(v) for k,v in re.findall(r'\.(\w+):\s+(\d+)',note)}
    assert 'amdgcn-amd-amdhsa--gfx906' in note and fields['wavefront_size'] == 64
    assert re.search(r'\.name:\s+'+re.escape(f.stem)+r'\s',note)
    assert '.uses_dynamic_stack: false' in note
    assert all(fields[k]==0 for k in ('sgpr_spill_count','vgpr_spill_count','private_segment_fixed_size'))
    assert not re.search(r'^\s*(?:scratch_|buffer_(?:load|store)|global_load_.*\blds\b)',asm,re.M)
    return (fields['vgpr_count'], fields['sgpr_count'],fields['group_segment_fixed_size'],
            int(re.search(r'^\s*\d+\s+\.text\s+([0-9a-f]+)',asm,re.M).group(1),16),
            asm.count('s_barrier'), fields['max_flat_workgroup_size'],fields['kernarg_segment_size'])

print('GFX906 before -> after: VGPR SGPR LDS_bytes text_bytes static_barrier_sites block arg_bytes')
for k, (block, arg) in kernels.items():
    f=root/f'vj_hy41_{k}_m12.hsaco'
    old,new=metrics(root/'before'/f.name),metrics(f)
    print(k,' '.join(f'{a}->{b}' for a,b in zip(old,new)))
    assert new[0]<=40 and new[2]<=4096 and new[3]<24576 and new[5:]==(block,arg) and old[6]==arg
    for m in (8,12):
        tiles=(m+3)//4
        for nh in ((10,11,21,22) if k=='rmq' else (0,)):
            width = 4*nh if nh else 240 if k.startswith('split') else 48
            norm = m if nh else 0
            print(f'  M={m} nh={nh or "-"}: waves {(width+norm)*old[5]//64}->{(width*tiles+norm)*block//64}')
    print('  sha256',hashlib.sha256(f.read_bytes()).hexdigest())
print('PASS: zero SGPR/VGPR spills, zero private bytes, no scratch or direct-to-LDS loads, all static budgets met.')

#!/usr/bin/env python3
import hashlib, json, os, re, subprocess
from pathlib import Path
os.environ.update(VJ_ALLOW_GPU='0', TMPDIR=os.getcwd(), PYTHONDONTWRITEBYTECODE='1')
base = Path('../w59_astra_dual/tile_pair.hip')
assert hashlib.sha256(base.read_bytes()).hexdigest() == 'd9645bdca2869b3c9529308f2e25e0531f634956f0c763bd74c83d13d0c44595'
src = Path('vj_ds41_sol_dual.hip')
obj = src.with_suffix('.hsaco')
cpu = Path('oracle.cpp').read_text()
for path, name in [(base,'tile_pair'),(src,'candidate')]:
    body = path.read_text().split('const unsigned lane = t & 31, base = dual_block(row, lane);')[1].split('a0 = tb_half_sum')[0]
    body = re.sub(r'asm volatile\(.*?;', '', body, flags=re.S)
    body = re.sub(r'(?m)^\s*(?:#pragma|//|auto words =|q.lo =).*$', '', body)
    assert ''.join(body.split()) in ''.join(cpu.split('Pair '+name+'(')[1].split('return {a0,a1};')[0].split())
print('W59 and candidate lane loops match CPU source', flush=True)
subprocess.run('nice -n 15 g++ -std=c++17 -O2 -ffp-contract=off -fno-strict-aliasing -I../repo -I../repo/ops/kernels oracle.cpp -o oracle'.split(),check=True)
subprocess.run(['./oracle'],check=True)
subprocess.run(['python3','../repo/tools/vj_strict_gate.py','--max-vgpr','40','--max-lds','12288','--src',src,obj],check=True)
llvm='/opt/rocm/llvm/bin/llvm-'
notes=subprocess.check_output([llvm+'readelf','-Sn',obj],text=True)
for field,value in [('offset',0),('size',160),('value_kind','by_value'),('kernarg_segment_size',160),('wavefront_size',64),('max_flat_workgroup_size',512),('sgpr_spill_count',0),('vgpr_spill_count',0),('private_segment_fixed_size',0)]:
    assert re.search(r'\.'+field+r':\s+'+str(value)+r'\b',notes)
text=int(re.search(r'\.text\s+PROGBITS\s+\w+\s+\w+\s+(\w+)',notes)[1],16)
gate=json.loads(Path('gate.json').read_text())
assert gate['ok'] and gate['hazards']==0 and gate['x4_per_wait']>=1.8 and text<=16384
isa=subprocess.check_output([llvm+'objdump','-d','--no-show-raw-insn',obj],text=True)
assert 's_bfe_i64' not in isa
proj=isa[isa.index('buffer_load_dwordx4'):].split('global_store')[0]
loads=proj.count('buffer_load_dwordx4'); waits=proj.count('vmcnt(0)')
burst=proj.split('s_waitcnt')[0].count('buffer_load_dwordx4')
print(f'ELF .text {text} B; projection {loads} x4, {waits} vmcnt(0), {burst} x4 before first wait')
assert loads==10 and proj.count('buffer_load_ushort')==10 and burst>=2

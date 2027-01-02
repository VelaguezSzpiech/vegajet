from pathlib import Path
import subprocess,re,os
os.environ['VJ_ALLOW_GPU']='0'
from collections import Counter
def run(tool,*args):return subprocess.check_output(['/opt/rocm/llvm/bin/'+tool,*args],text=True)
def norm(s):return re.sub(r'^    \.(vgpr_count|group_segment_fixed_size):.*$', '',s,flags=re.M)
for n in ['macro_attn','woa_v3_m12']:
    f=Path('vj_ds41_verify_'+n+'.hsaco'); b=Path('../repo/build-gpu/hsaco')/f
    notes=run('llvm-readelf','--notes',f)
    assert norm(notes)==norm(run('llvm-readelf','--notes',b))
    assert 'gfx906' in notes
    for field,limit in [('vgpr_count',40),('group_segment_fixed_size',12288),('private_segment_fixed_size',0),('vgpr_spill_count',0),('sgpr_spill_count',0)]:
        assert max(map(int,re.findall(r' \.'+field+r': +(\d+)',notes)))<=limit
    assert set(re.findall(r'\.wavefront_size: +(\d+)',notes))=={'64'}
    size=int(re.search(r'\.text +PROGBITS +\w+ +\w+ +(\w+)',run('llvm-readelf','-SW',f))[1],16)
    assert size<24576
    isa=run('llvm-objdump','-d',f); base=run('llvm-objdump','-d',b)
    assert not re.search(r'\b(flat_|scratch_|s_bfe_i64|v_mul_lo_u32|slc)',isa)
    if n=='macro_attn':
        hist=lambda s:Counter(re.findall(r'^\s*(v_\w*f32\w*|s_barrier)\s',s,re.M))
        assert hist(isa)==hist(base) and isa.count('s_barrier')==4
    else:
        assert isa.count('v_dot4_i32_i8')==base.count('v_dot4_i32_i8')==96
        assert isa.count('quad_perm:[2,3,0,1]')==isa.count('quad_perm:[1,0,3,2]')==12
    print(f,'PASS ABI (full notes except VGPR/LDS), Wave64, ISA, .text',size,'bytes')

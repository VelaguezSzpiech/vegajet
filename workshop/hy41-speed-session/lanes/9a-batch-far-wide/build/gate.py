from pathlib import Path
import re, subprocess
root=Path(__file__).parent
manifest=(root.parent/'source/ops/kernels/hsaco_gates.txt').read_text().splitlines()
for op in ('store','pack','query','direct','merge','gather'):
    stem=f'vj_hy41_far_{op}_wide'
    f=root/(stem+'.hsaco')
    n=subprocess.check_output(['llvm-readelf','-n',f],text=True)
    d=subprocess.check_output(['llvm-objdump','-h','-d',f],text=True)
    assert manifest.count(stem+' stream')==1 and re.findall(r'\.name:\s+(\w+)',n)==[stem]
    def val(k):return int(re.search(r'\.'+k+r':\s+(\d+)',n)[1])
    assert 'amdgcn-amd-amdhsa--gfx906' in n and val('wavefront_size')==64
    size=int(re.search(r'\.text\s+([0-9a-f]+)\s+',d)[1],16)
    vg=val('vgpr_count'); lds=val('group_segment_fixed_size'); ka=val('kernarg_segment_size')
    assert 0<vg<=40 and lds<=12288 and 0<size<24576 and ka<=256
    assert val('private_segment_fixed_size')==val('sgpr_spill_count')==val('vgpr_spill_count')==0
    assert not re.search(r'\bscratch_|\bs_sleep|load_dword.*\blds\b',d)
    assert d.count('global_atomic_add')==int(op=='direct')
    print(f'PASS {f.name} ka={ka} vgpr={vg} lds={lds} scratch=0 spills=0 text={size}')

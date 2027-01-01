# Full 6-slot lower bound. Omit table fill, pointer setup, slot combination,
# reduction, output and issue stalls, count only 18 inner iterations.
import re, subprocess
from pathlib import Path
from collections import Counter
sets=['../../main/work/hs42','../../main/work/hs48','iq1-biased-pairs','iq1-scalar-down-46','iq2-wave-down-46','iq2-scalar-down']
for d in sets:
    for f in sorted(Path(d).glob('*down_m1_f32_iq*.hsaco')):
        instr={};loops=[]
        for line in subprocess.check_output(['/opt/rocm-6.4.1/llvm/bin/llvm-objdump','-d',f],text=True).splitlines():
            m=re.search('// ([0-9A-Fa-f]+):',line)
            if not m: continue
            pc=int(m[1],16); op=line.split('//')[0].strip();instr[pc]=op.split()[0]
            if op.startswith('s_cbranch') and int(op.split()[1])>32768:
                lo=pc+4+(int(op.split()[1])-65536)*4
                assert lo in instr
                ops=Counter(v for k,v in instr.items() if k>=lo)
                loops.append((sum(v for k,v in ops.items() if k.startswith('v_')),lo,pc,ops))
        v,start,end,c=max(loops,key=lambda t:t[0]);fmas=sum(n for k,n in c.items() if k.startswith('v_fma'))
        if fmas<16: print('skip',d,f.name,'not paired');continue
        print('DERIVED',Path(d).name,f.stem.split('_')[-1],hex(start),hex(end),'v',v,'pairs',c['v_fma_mix_f32']//2,'perm',c['ds_bpermute_b32'],'us',round(v*18*1280/103500,3))

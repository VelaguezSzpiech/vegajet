from pathlib import Path
import re
from collections import Counter
root=Path(__file__).parent
print('Static gfx906 ISA by symbol (one copy of loops/branches, not execution counts)')
print('kernel                   bytes   insn   vld   vst   sld   dsRD  dsWR bar  VGPR SGPR    LDS WGs/CU waves/CU')
for base in ('rows_q8s16','rows_q8s8','rows_lane8','rmq'):
    for variant in ('k4','old','new'):
        name='vj_hy41_'+base+('_k4' if variant=='k4' else '_m12')
        f=(root if variant=='new' else root/'before')/(name if variant!='k4' else 'vj_hy41_'+base.split('_')[0])
        meta=f.with_suffix('.meta').read_text()
        asm=f.with_suffix('.isa').read_text()
        k=next(x for x in meta.split('  - .args:')[1:] if '.name:           '+name+'\n' in x)
        def field(s): return int(re.search(r'\.'+s+r':\s+(\d+)',k)[1])
        m=re.search(r'(\w+)\s+(\d+) FUNC\s+GLOBAL.*\s'+name+r'\n',meta)
        start,size=int(m[1],16),int(m[2]); ops=Counter()
        for op,addr in re.findall(r'^\s*([a-z0-9_]+)\s+[^\n]*?// ([0-9A-Fa-f]+):',asm,re.M):
            if start<=int(addr,16)<start+size:ops[op]+=1
        def count(*prefix): return sum(n for op,n in ops.items() if op.startswith(prefix))
        v,s,l=field('vgpr_count'),field('sgpr_count'),field('group_segment_fixed_size')
        w=field('max_flat_workgroup_size')//64
        simd=min(10,256//((v+3)//4*4),800//((s+15)//16*16))
        groups=min(16,simd*4//w,65536//l)
        if variant=='new':
            assert size<24576 and v<=40 and l<=12288 and ops['s_barrier']<=2 and w==8 and field('wavefront_size')==64
            assert field('private_segment_fixed_size')==field('vgpr_spill_count')==field('sgpr_spill_count')==0
        print(f"{base+' '+variant:23} {size:6} {sum(ops.values()):6} {count('global_load','flat_load','buffer_load'):5} {count('global_store','flat_store','buffer_store'):5} {count('s_load','s_buffer_load'):5} {count('ds_read'):6} {count('ds_write'):5} {ops['s_barrier']:3} {v:5} {s:4} {l:6} {groups:6} {groups*w:8}")
print('WGs/CU and waves/CU are theoretical full-block resource limits (VGPR granule 4, SGPR granule 16, 64 KiB LDS); not measured occupancy.')
print('vld/vst = vector memory loads/stores; sld = scalar loads including kernargs; dsRD/dsWR = explicit LDS reads/writes.')
print('M=8 dynamic barriers per workgroup, derived from source (old -> new):')
print('q8s16 88 rec: 96 -> 2; q8s8 24 rec: 28 -> 1; lane8: 36 -> 1; rmq Q+K: 29 -> 1; rotary: 21 -> 1; cache: unchanged 0/1.')
print('M=9..12 uses a tail round for rows 8..11: four barriers for q8s16, two for q8s8/lane8/rmq projection. No per-record barriers.')

from pathlib import Path
from collections import Counter
import re

def inspect(root):
    root=Path(root)
    code=(root/'isa.txt').read_text()
    sym=(root/'symbols.txt').read_text()
    metadata=(root/'metadata.txt').read_text()
    rows={}
    for block in metadata.split('  - .args:')[1:]:
        d=dict(re.findall(r'^    \.(\w+):\s+(\S+)',block,re.M))
        name=d['name']
        assert name not in rows
        vg,sg,lds,priv,vsp,ssp,abi=[int(d[k]) for k in ('vgpr_count','sgpr_count','group_segment_fixed_size','private_segment_fixed_size','vgpr_spill_count','sgpr_spill_count','kernarg_segment_size')]
        syms=set(re.findall(r'\b([\da-fA-F]+)\s+(\d+) FUNC\s+GLOBAL\s+PROTECTED\s+\d+ '+name+'$',sym,re.M))
        assert len(syms)==1
        addr,size=syms.pop(); addr=int(addr,16); size=int(size)
        assert 0<vg<=40 and 0<lds<=12288 and 0<size<24576 and priv==vsp==ssp==0 and abi==(176 if 'rmqi' in name else 256)
        ins=[(int(pc,16),op) for op,pc in re.findall(r'^\s*([a-z][a-z0-9_]+)\s+.*?//\s*([0-9A-Fa-f]+):',code,re.M) if addr<=int(pc,16)<addr+size]
        assert ins and ins[0][0]==addr
        counts=Counter(op for _,op in ins)
        assert counts['s_endpgm'] and not counts['s_bfe_i64']
        if 'rmpi' in name:
            assert counts['buffer_load_ushort' if 'win' in name else 'buffer_load_dwordx2']==(36 if 'win' in name else 9)
        vals=[vg,sg,lds,size]+[sum(n for op,n in counts.items() if op.startswith(k)) for k in ('global_load','buffer_load','ds_read','ds_write','s_barrier')]
        rows[name]=vals
        with (root/(name+'.counts')).open('w') as f:
            for k,v in sorted(counts.items()): print(k,v,file=f)
    return rows

a,b=inspect('build/before'),inspect('build')
assert set(a)==set(b)=={f'vj_hy41_{p}_k{k}' for p in ('rmqi','rmpi_sp','rmpi_win') for k in range(2,5)}
print('| Symbol | VGPR | SGPR | LDS B | .text B | global_load | buffer_load | ds_read | ds_write | s_barrier |')
print('|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
for n in sorted(a):
    if 'rmpi' in n: assert a[n][-1]==9 and b[n][-1]==7
    else: assert a[n]==b[n]
    print('| `'+n+'` | '+' | '.join(str(x) if x==y else f'{x}→{y}' for x,y in zip(a[n],b[n]))+' |')

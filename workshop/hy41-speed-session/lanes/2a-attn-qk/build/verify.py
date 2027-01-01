from pathlib import Path
import re, hashlib
build=Path('build')
meta=(build/'metadata.txt').read_text()
sym=(build/'symbols.txt').read_text()
kernels={}
for section in meta.split('  - .args:')[1:]:
    fields=dict(re.findall(r'^    \.(\w+):\s+(\S+)',section,re.M))
    n=fields['name']
    assert n not in kernels
    keys=['vgpr_count','sgpr_count','group_segment_fixed_size','private_segment_fixed_size','sgpr_spill_count','vgpr_spill_count','kernarg_segment_size']
    v,s,l,p,ss,vs,a=[int(fields[x]) for x in keys]
    sizes=set(int(x) for x in re.findall(r'\b(\d+) FUNC\s+GLOBAL\s+PROTECTED\s+\d+ '+re.escape(n)+r'$',sym,re.M))
    assert len(sizes)==1
    t=sizes.pop()
    assert v<=40 and l<=12288 and 0<t<24576 and p==ss==vs==0 and a==(176 if 'rmqi' in n else 256), (n,fields)
    kernels[n]=(v,s,l,t,p,ss,vs)
assert set(kernels)=={f'vj_hy41_{kind}_k{k}' for kind in ['rmqi','rmpi_win','rmpi_sp'] for k in [2,3,4]}
print('| Symbol | VGPR | SGPR | LDS B | .text B | Private B | SGPR spills | VGPR spills |')
print('|---|---:|---:|---:|---:|---:|---:|---:|')
for n in sorted(kernels):print('| `'+n+'` | '+' | '.join(map(str,kernels[n]))+' |')
h=build/'vj_hy41_indep_attn.hsaco'
assert h.read_bytes()[:4]==b'\x7fELF'
(build/'SHA256SUMS').write_text(f'{hashlib.sha256(h.read_bytes()).hexdigest()} {h.stat().st_size} {h.name}\n')

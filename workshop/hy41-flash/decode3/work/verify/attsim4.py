"""attsim.py   attend+gate of 2 to 4 rows: the whole launch, the core alone (no gate tiles), the gate alone (no heads). SIMULATED, addresses of today's lists."""
import sys; sys.path[:0]=['/srv/dev/projects/irongate/sim','/srv/dev/projects/hy41-flash/decode3/work/en2new']
from real import *
E='/srv/dev-bulk/builds/hy41/decode3/en3k/'; fn=load(['/srv/dev-bulk/builds/hy41/decode3/hand-en3k/mod']); print(card.version())
N='qh cache sinks lat sel'.split()
import re
src=open('/srv/dev-bulk/builds/hy41/decode3/w-early/core/hy41_beside.hpp').read(); m=re.search(r'struct BesideKA \{(.*?)\};',src,re.S); body=re.sub(r'//[^\n]*','',m[1]); off=0; F={}
for t,names in re.findall(r'(uint64_t|uint32_t)\s+([^;]+);',body):
    for n in names.split(','):
        s=8 if t=='uint64_t' else 4; off=(off+s-1)//s*s; F[n.strip()]=(off,s); off+=s
print({k:v[0] for k,v in F.items()})
g4=lambda ka,n: struct.unpack_from('<I',ka,F[n][0])[0]
def go(M,x,ka,gx): return M.launch(fn,(*x[:4],gx,*x[5:7],bytes(ka)),{'dram':520.})['us']
new=load(['/srv/dev-bulk/builds/hy41/decode3/verify/gsplit'])
for k in (3,4):                                       # window kernel with one gate tile a group, rows shared between the two halves of the group
    M=Mem(E+f'new-c1-k{k}.txt'); x=next(r for r in M.runs if 'rmc_win' in r[2]); ka=bytearray(x[7]); q=bytearray(ka); struct.pack_into('<I',q,F['nh'][0],0)
    f=lambda a,gx: M.launch(new,(*x[:4],gx,*x[5:7],bytes(a)),{'dram':520.})['us']
    print(k,'today',round(go(M,x,ka,x[4]),2),'gate alone',round(go(M,x,q,42),2),'| split rows: whole',round(f(ka,180),2),'gate alone',round(f(q,84),2),flush=True)

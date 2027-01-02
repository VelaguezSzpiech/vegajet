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
for k in (2,3,4):
    M=Mem(E+f'new-c1-k{k}.txt')
    for tag in ('rmc_win','sparse'):
        x=next((r for r in M.runs if ('rmc_win' in r[2] if tag=='rmc_win' else ('rmc_sp' in r[2] or 'rmk_core' in r[2]))),None)
        if not x: continue
        ka=bytearray(x[7]); nh,gt,rows,pos,sub,st=(g4(ka,n) for n in ('nh','gate_tiles','rows','pos','sub','store'))
        r=[m_['us'] for m_ in [M.launch(fn,x,{'dram':520.})]]
        out=f'rows {k} {x[2]}: grid {x[4]} nh {nh} gate tiles {gt} core rows {rows} sub {sub} pos {pos} store {st}: whole {r[0]:.2f}'
        if 'rmc' in x[2]:
            H=4 if k==2 else 2; ch=-(-nh//H); core=max(-(-(-(-min(pos+j+1,128 if tag=="rmc_win" else 1<<30)//16))//sub) for j in range(k))*ch
            q=bytearray(ka); struct.pack_into('<I',q,F['gate_tiles'][0],0); gx=min(180,core+(k if st else 0)); c=M.launch(fn,(*x[:4],gx,*x[5:7],bytes(q)),{'dram':520.})
            q=bytearray(ka); struct.pack_into('<I',q,F['nh'][0],0); struct.pack_into('<I',q,F['store'][0],0); ng=x[4]-core-(k if st else 0) if x[4]<180 else (60 if k==4 and tag=='rmc_win' and sub>=2 else (gt if tag!='rmc_win' and k>2 else (gt+1)//2)); g=M.launch(fn,(*x[:4],ng,*x[5:7],bytes(q)),{'dram':520.})
            out+=f' | core alone ({gx} groups) {c["us"]:.2f} | gate alone ({ng} groups) {g["us"]:.2f}'
        print(out,flush=True)

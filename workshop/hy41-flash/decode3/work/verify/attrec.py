"""attrec.py   attend+gate of 2 to 4 rows: the whole launch, the core alone (no gate tiles), the gate alone (no heads). SIMULATED, addresses of today's lists."""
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
OUT='/srv/dev-bulk/builds/hy41/decode3/verify/rec/'
def at(ka,p,k,sparse):                                      # beside_move of core/hy41_beside.hpp for another position; returns the grid of the attention alone
    q=bytearray(ka); s=lambda n,v: struct.pack_into('<I',q,F[n][0],v); nh=g4(ka,'nh'); up=lambda a,b: -(-a//b)
    def rows(pp):
        first=0 if sparse or pp<512 else pp-511; n=pp+1-first; b=up(n,16); sub=1
        while sub<4 and up(b,sub)*up(nh,4)>100: sub*=2
        return first,n,b,sub,up(b,sub)
    f,n,b,sub,r=rows(p)
    for name,v in zip(('first','n','blocks','sub','rows','chunks','core','pos'),(f,n,b,sub,r,up(nh,4),r*up(nh,4),p)): s(name,v)
    st=(p&3)==3 and g4(ka,'store') if False else g4(ka,'store')
    most=max(up(up(min(p+j+1,512) if not sparse else p+j+1,16),sub) for j in range(k))
    return q,most*up(nh,4 if k==2 else 2)+(k if st else 0),sub
M={k:Mem(E+f'new-c1-k{k}.txt') for k in (2,3,4)}
def rec(tag,k,kind,p,mode):
    x=next(r for r in M[k].runs if f'rmc_{kind}_k{k}' in r[2]); q,g,sub=at(x[7],p,k,kind=='sp'); f=OUT+f'{tag}.rec'
    if mode=='core': struct.pack_into('<I',q,F['gate_tiles'][0],0); g=min(179,g)
    elif mode=='gate': struct.pack_into('<I',q,F['nh'][0],0); struct.pack_into('<I',q,F['store'][0],0); g=g4(x[7],'gate_tiles') if kind=='sp' else (60 if k==4 and sub>=2 else 42)
    else: g=min(180,g+(g4(x[7],'gate_tiles') if kind=='sp' else (60 if k==4 and sub>=2 else 42)))
    m=M[k]; own={}
    for v in struct.unpack(f'<{len(q)//8}Q',q[:len(q)//8*8]):
        o=m.get(v) if v>=1<<40 else None
        if o: own[o[0]]=o[1]
    r=card.launch(fn[x[2]],x[2],bytes(q),(g*x[6],1,1),(x[6],1,1),list(own.items()),threads=1,dry=False,save=f)
    print(tag,'groups',g,'sub',sub,{a:(round(v,2) if isinstance(v,float) else v) for a,v in r.items() if a in ('us','alu','lds','dram_b','l2_b','l1_b','vmem','ta','stall_mem','stall_lds','instr','waves_simd')},flush=True)
J=[(k,'win') for k in (4,3,2)]+[(k,'sp') for k in (4,3)]
for p in (152,200,72,264):
    for k,kind in J: rec(f'core-{kind}{k}-{p}',k,kind,p,'core')
for k,kind in J: rec(f'gate-{kind}{k}',k,kind,152,'gate')
for k,kind in J: rec(f'whole-{kind}{k}-152',k,kind,152,'whole')

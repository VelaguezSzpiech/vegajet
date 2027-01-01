#!/usr/bin/env python3
"""Table of one draft and its bound. Times of card 0 (starts and ends last): MEASURED (drafttrace1, mean of 48 drafts, a completion signal on every launch). Bytes DERIVED from the shapes in ds41_dspark_body.hpp / tp3_split.hpp."""
import io,contextlib,collections as C
from statistics import mean
with contextlib.redirect_stdout(io.StringIO()): import dtable as d
MB=1e6; BW=842e3 # bytes per us
W=2050.; LF=4.2; WIRE=2*102400/6.85e3; WIRE2=(4/3)*102400/6.85e3
ew,es=768*5120//32*12,768*5120//64*4; shw=768*5120//2+768*5120//16
def w4(r,c): return r*c//2+r*c//16          # 16 B codes + 2 B scale per 32 weights
def gu(n): return n*2*(ew+es)+2*shw
def dn(n): return n*(ew+es)+shw
# name -> (bytes on card 0, kind)
def b(k,occ,n):
    if k=='fp8_qkv_u4': return (1280+512)*5120//2
    if k=='tile_w4a4_v2': return w4(24*512,1280) if occ%2==0 else w4(5120,3072)
    if k=='woa_w4_v2': return 3*w4(1024,4096)
    if k=='router_bf16': return 128*5120*2
    if k=='v5_gu': return gu(n)
    if k=='v5_down': return dn(n)
    if k=='attn_split': return 24*133*512*4//24 # ring 128+5 rows x 512 floats, shared by the heads
    if k=='base_approx_packed_m5': return 43094*20*176
    return 0
rows=[]; occ=C.Counter()
for i in range(68):
    v=[d.T[r,i] for r in range(3)]; k=v[0][0][2].replace('vj_dspark_','').replace('vj_ds41_dspark_','').replace('@vram','')
    t=[mean(x[1]-x[0] for x in y) for y in v]; rows.append((k,occ[k],t)); occ[k]+=1
g=C.OrderedDict()
for k,o,t in rows:
    n=k if k!='tile_w4a4_v2' else ('q_b (tile_w4a4)' if o%2==0 else 'o_b (tile_w4a4)')
    e=g.setdefault(n,[0,[0,0,0],0]); e[0]+=1; e[2]+=b(k,o,15)
    for r in range(3): e[1][r]+=t[r]
span=[sum(e[1][r] for e in g.values()) for r in range(3)]
print(f'{"launch":24s} n   us card 0/1/2 (sum of the draft)   MB read, card 0   us at 842 GB/s'); 
for k,(n,t,by) in g.items(): print(f'{k:24s}{n:3d}  {t[0]:7.1f}{t[1]:7.1f}{t[2]:7.1f}      {by/MB:9.2f} {by/BW:9.1f}')
print(f'sum of the launches {span[0]:.0f}/{span[1]:.0f}/{span[2]:.0f}; wait without trace {W:.0f} (prose1.log, MEASURED), rest {W-span[0]:.0f} = commit of the kept rows on the cards, submit, wake-up (DERIVED)')
def bound(n,lf,wire,chain,rest,fused):
    s=0
    for k,o,t in rows:
        f=b(k,o,n)/BW
        if k=='tp3_ar_post': f=wire
        elif k.startswith('chain'): f=chain
        elif f==0 or not fused: f=max(f,lf)
        if fused and b(k,o,n)==0 and k!='tp3_ar_post' and not k.startswith('chain'): f=0
        s+=min(f,t[0])
    return s+rest
R=W-span[0]; mp=15360*5120//2/BW
print(f'read of the commit {mp:.0f} us')
for name,a in {
 'A every launch at its limit, order as today, 15 different experts':(15,LF,WIRE,5*2*LF,min(R,mp+2*LF+LF),False),
 'A with 10 different experts':(10,LF,WIRE,5*2*LF,min(R,mp+3*LF),False),
 'B plus: every launch without a matrix costs nothing, exchange in two rounds of thirds, 15 experts':(15,0,WIRE2,5*LF,mp,True),
 'B with 10 different experts':(10,0,WIRE2,5*LF,mp,True)}.items():
    x=bound(*a); print(f'{name}: {x:.0f} us left, gain {W-x:.0f}')
mat=[k for k in ('fp8_qkv_u4','q_b (tile_w4a4)','o_b (tile_w4a4)','woa_w4_v2','router_bf16','v5_gu','v5_down','base_approx_packed_m5')]
print('matrices: run',round(sum(g[k][1][0] for k in mat)),'read limit',round(sum(g[k][2]/BW for k in mat)))
for q in (.6,.7,.85): print(f'matrices at {q:.0%} of the read limit where they are slower today: gain',round(sum(max(0,g[k][1][0]-g[k][2]/BW/q) for k in mat)))

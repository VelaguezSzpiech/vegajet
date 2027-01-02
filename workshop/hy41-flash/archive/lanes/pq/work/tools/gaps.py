#!/usr/bin/env python3
"""Per launch of a 128-row batch: measured time, floor, gap. Input: prefill/work/cards/v7-128-c0.log (MEASURED).
Floor (DERIVED) = max(multiply-adds / 6.624 T/s, bytes read once per 32 rows / 842 GB/s) + 3 us launch. Whole model: 30 window, 12 sparse (mean of pos 0 and 1920), 41 FFN."""
import re, collections
P, B, N = 6.624e6, 842e3, 128          # per us
def f(mac, byt=0): return max(mac/P, byt/B)+3
q8 = lambda r, c, mats=1: f(r*c*mats*N, r*mats*(c+c/16)*N/32)
def attn(nh, keys, tag):               # floors in launch order
    nv = nh*256
    return [('site mix',f(4*3072*N*3)),('site out',f(4*3072*N*2)),('site norm',f(3072*N*2)),('Q8 q_a+gate',q8(1024+nv,3072)),('Q8 kv_a',q8(576,3072)),('query',f(1600*N*4)),
     ('Q8 q_b',q8(nv,1024)),('Q8 k_b',q8(512,192,nh)),('turn',f(nh*64*N*2)),('score',f(nh*N*keys*576)),('values',f(nh*N*keys*512)),('Q8 v_b',q8(256,512,nh)),('gate mul',f(nv*N*4)),
     ('Q8 out',q8(3072,nv)),('site part',f(3072*N*3)),('site mix',f(4*3072*N*3)),('site out',f(4*3072*N*2)),('site norm',f(3072*N*2))]
up, dn = 2048*2*512*1536, 2048*512*1536
T = [201*8, 132*4, 60*2, 104]; s = sum(T); tasks = [201,132,60,104]
eb = 512*1536*136/256                  # bytes of one third of an IQ4_XS matrix
ffn = [('router F32',f(512*3072*N,512*3072*4*4)),('Q8 routed_down+shared',q8(2560,3072)),('top 16',f(0)),('act',f(0)),('plan',f(0)),('gather',f(0))] + \
      [('experts up',f(up*t/s,2*k*eb)) for t,k in zip(T,tasks)]+[('act',f(0))]+[('experts down',f(dn*t/s,k*eb)) for t,k in zip(T,tasks)] + \
      [('Q8 shared down',q8(3072,512)),('combine',f(2048*1536)),('Q8 routed_up',q8(3072,1536))]
lines = open('/srv/dev/projects/hy41-flash/prefill/work/cards/v7-128-c0.log').read().split('MEASURED ')
tot = collections.defaultdict(lambda: [0,0]); 
for tag, w, fl in (('attention layer 2,',30,attn(22,512+N/2,'')),('attention layer 1,',6,attn(11,N/2,'')),('attention layer 1,',6,attn(11,1920+N/2,'')),('FFN layer 30, 128',41,ffn)):
    secs = [x for x in lines if x.startswith(tag)]; sec = secs[-1] if w == 6 and fl[9][1] > 200 else secs[0]
    us = [(m[1], float(m[2])) for m in re.finditer(r'(vj_\S+)\s+\d+ x \d+\s+([\d.]+) us', sec)][:len(fl)]
    assert len(us) == len(fl), (tag, len(us), len(fl))
    print(f'\n{sec.splitlines()[0][:70]}  (x {w} layers)\n{"launch":38}{"what":24}{"us":>8}{"floor":>8}{"gap":>8}{"us/token":>10}')
    for (k, u), (n, g) in zip(us, fl):
        print(f'{k:38}{n:24}{u:8.1f}{g:8.1f}{u-g:8.1f}{(u-g)*w/N:10.1f}'); fam = n.split()[0] if n[:2] in ('Q8','ex','si') else n
        tot[fam][0] += u*w/N; tot[fam][1] += g*w/N
print(f'\n{"whole model, us per token":32}{"now":>8}{"floor":>8}{"gap":>8}')
for k, (u, g) in sorted(tot.items(), key=lambda t: t[1][1]-t[1][0]): print(f'{k:32}{u:8.1f}{g:8.1f}{u-g:8.1f}')
u, g = (sum(v[i] for v in tot.values()) for i in (0,1)); print(f'{"sum":32}{u:8.1f}{g:8.1f}{u-g:8.1f}   = {1e6/u:.0f} tok/s now, {1e6/g:.0f} at the FP32 floor, without exchange')

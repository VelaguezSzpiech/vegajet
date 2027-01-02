"""table.py   us a token at positions 0 to 383, one card: go.log (values), kb.log, joined.log -> full waves | uneven | stalls inside the code | memory"""
import re,glob
T={}; seen=set()
for f in ('go.log','kb.log','joined.log'):
    for l in open(f):
        m=re.match(r'(64|128) (\S+) (\d+) n (\d+) \d+s (.*) waves/simd \d+ alu/60 ([\d.]+)',l)
        if not m or (f=='go.log' and m[2]!='values') or (m[1],m[2],m[3],m[4]) in seen: continue
        seen.add((m[1],m[2],m[3],m[4])); N=int(m[1]); q=m[5].split(); s=dict(zip(q[::2],map(float,q[1::2]))); a=float(m[6]); k=int(m[4])/3/N; t=T.setdefault((m[2],N),[0]*8)
        for i,x in enumerate((s['full'],a,s['no_stall']-a,s['no_memory']-s['no_stall'],s['full']-s['no_memory'],s['full']-s['no_scalar'],s['full']-s['no_latency'],1)): t[i]+=k*x
for k,t in sorted(T.items()): print('%-16s %3d rows: sim %.1f = full waves %.1f + uneven %.1f + inside the code %.1f + memory %.1f (scalar reads alone %.1f, latency alone %.1f); launches a token %.3f'%(*k,*t))

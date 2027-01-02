"""en2_trace.py LOG: stamped steps (RANGE blocks) of the arms side by side, us per step (mean over the cards): totals per part, and the parts of the layers around the Engram layers."""
import re,sys
from collections import defaultdict as dd
arms=[]
for l in open(sys.argv[1],errors='replace'):
    if l.startswith('RANGE '): arms.append((re.search(r'arm=(\S+)',l)[1],dd(float)))
    elif arms and (m:=re.match(r'MRI layer=(-?\d+) part=(\S+) card=(\d) us=([\d.]+) launches=(\d+)\s*$',l)): arms[-1][1][int(m[1]),m[2],int(m[3])]+=float(m[4])
name=lambda a:'engram2l' if '+engram2l' in a else 'engram2' if '+engram2' in a else 'base'
print('arms',[name(a) for a,_ in arms]); mean=lambda d,l,p:sum(d.get((l,p,c),0) for c in range(3))/3
parts=sorted({k[1] for _,d in arms for k in d}); L=sorted({k[0] for _,d in arms for k in d})
def row(t,v): print(f'{t:34}'+''.join(f'{x:10.2f}' for x in v)+''.join(f'{x-v[0]:+9.2f}' for x in v[1:]))
print('WHOLE STEP by part'); 
for p in parts: row(p,[sum(mean(d,l,p) for l in L) for _,d in arms])
row('sum',[sum(mean(d,l,p) for l in L for p in parts) for _,d in arms])
for e in (1,11,21,31):
    print('AROUND LAYER',e)
    for l in range(max(e-2,-1),e+1):
        for p in parts:
            v=[mean(d,l,p) for _,d in arms]
            if any(v) and max(v)-min(v)>=0.7: row(f'  layer {l} {p}',v)
    row('  sum of layers',[sum(mean(d,l,p) for l in range(max(e-2,0),e+1) for p in parts) for _,d in arms])

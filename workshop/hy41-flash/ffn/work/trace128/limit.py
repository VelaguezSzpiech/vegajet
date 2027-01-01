"""limit.py   limit of prefill with 128 rows and exact sums, DERIVED. Mean of the two traced ranges.
a) floors alone (sheet.py). b) products, attend, latents at the best share of the floor any arithmetic block has on the cards (Engram kv); experts: products AND unpacking (206 us a token at 64 rows, decode3, by tiles) at the same share of vector work;
exchange, waiting and the blocks without arithmetic as MEASURED in trace64b, host part per batch halved."""
import re,sys,io
sys.path.insert(0,'../trace'); import sheet
def rd(f):
    o=[]
    for l in open(f):
        if l.startswith('== '): o.append({})
        m=re.match(r'  (.{34}) +(\d+) +(-?[\d.]+) +([\d.]+) +([\d.]+) +([\d.]+) +(-?[\d.]+)',l)
        if m and o: o[-1][m[1].strip()]=tuple(map(float,m.groups()[2:]))
    return o
A=rd('../trace/trace64b.sheet'); B=rd('synth-rows128all.log'); O='/srv/dev-bulk/builds/hy41/ffn/'
def ntiles(t,l):
    sheet.load(t,l); s=[0]*4
    for (p,y) in sheet.E:
        if y<41: s=[a+b for a,b in zip(s,sheet.tiles(p,y)[0])]
    return s
t64=ntiles(O+'engine_trace2/dump-trace64b/trace.txt','../trace/lists/bundle.txt'); t128=ntiles(O+'engine_trace3/real128.txt','lists/rows128all.txt'); U=(62,43,38,63)
r=[a/b for a,b in zip(t128,t64)]; un=sum(u*x for u,x in zip(U,r)); print('tiles a token 8 4 2 1, 128 / 64 rows:',[round(x,2) for x in r],' unpacking 206 -> %.0f'%un)
res=[]
for a,b in zip(A,B):
    best=max((v[3]/v[0],k) for k,v in a.items() if v[0]>5 and v[2]>v[1] and v[3]==v[2]); ar={k for k,v in b.items() if v[2]>v[1]}; ex={'expert up','expert down'}; s=best[0]
    vec=min(1.,s*37/32); prod=sum(b[k][3] for k in ar-ex); e=(sum(b[k][2] for k in ex)+un)/vec; rest=sum(v[0]*(0.5 if k.startswith('between') else 1) for k,v in a.items() if k not in ar|ex)
    n=prod/s+e+rest; f=sum(v[3] for v in b.values()); res.append((f,n)); print('best share %.2f (%s), of all vector work %.2f | products etc. %.0f, experts %.0f, exchange and rest %.0f, sum %.0f | floor alone %.0f'%(*best,vec,prod/s,e,rest,n,f))
f,n=[sum(x)/2 for x in zip(*res)]; print('mean: floor %.0f us = %.0f tok/s; at the best measured share %.0f us = %.0f tok/s'%(f,1e6/f,n,1e6/n))

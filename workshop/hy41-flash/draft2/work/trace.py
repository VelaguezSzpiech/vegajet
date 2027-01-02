#!/usr/bin/env python3
"""trace.py LOG [CASE]   where a merged verify pass spends its time, from the @mri arms: us per kernel for k = 2, 3, 4 (sum over layers of the slowest card),
distinct experts with bytes, GB/s per expert kernel and format, share of start, end and difference between the cards, C(k) of the arms that count."""
import collections, re, sys
F={16:'IQ2_XXS',22:'IQ2_S',18:'IQ3_XXS',21:'IQ3_S',23:'IQ4_XS'}; CARD=862.0
lay={int(a[0]):tuple(int(v) for v in a[1:6]) for a in map(str.split,open('/srv/dev-bulk/builds/hy41/draft2/vr/exb.txt'))}
log=sys.argv[1]; case=sys.argv[2] if len(sys.argv)>2 else 'en'
t=collections.defaultdict(dict); D=collections.defaultdict(dict); head={}; lines=open(log,errors='replace').read().split('\n')
for s in lines:
    d=dict(re.findall(r'(\w+)=(\S+)',s))
    if s.startswith('MRI layer=') and d.get('case')==case:
        part=re.search(r'part=(.*?) card=',s).group(1); t[int(d['rows']),part,int(d['layer'])][int(d['card'])]=(float(d['us']),float(d['launches']))
    elif s.startswith('EXPERTS') and d.get('case')==case: D[int(d['rows']),int(d['layer'])][int(d['card'])]=float(d['distinct'])
    elif s.startswith('MRI rows=') and d.get('case')==case: head[int(d['rows'])]=(int(d['stamped']),int(d['noted']))
ks=sorted(head); print(f'{case}: passes with stamps / with noted experts:',{k:head[k] for k in ks})
P=sorted({p for _,p,_ in t},key=lambda p:-sum(max(u for u,_ in v.values()) for (k,q,_),v in t.items() if q==p and k==max(ks)))
S=lambda k,p,f:sum(f([u for u,_ in v.values()]) for (kk,q,_),v in t.items() if q==p and kk==k)
print('\n| part | '+' | '.join(f'k={k} us' for k in ks)+' | further row us | layers | cards apart us, k='+str(max(ks))+' |\n|---|'+'---|'*(len(ks)+3))
tot=collections.Counter(); apart=collections.Counter()
for p in P:
    v=[S(k,p,max) for k in ks]
    for k,x in zip(ks,v): tot[k]+=x; apart[k]+=x-S(k,p,min)
    n=len({l for kk,q,l in t if q==p}); fr=(v[-1]-v[0])/(ks[-1]-ks[0]) if len(ks)>1 else 0
    print(f'| {p} | '+' | '.join(f'{x:.0f}' for x in v)+f' | {fr:.0f} | {n} | {v[-1]-S(ks[-1],p,min):.0f} |')
print('| SUM | '+' | '.join(f'{tot[k]:.0f}' for k in ks)+' |  |  | '+f'{apart[ks[-1]]:.0f} |')
print('\nExperts: distinct a layer (mean over layers, per card) and bytes a pass and card')
for k in ks:
    d={l:D[k,l] for l in lay if (k,l) in D}
    if not d: continue
    m=[sum(x[c] for x in d.values())/len(d) for c in range(3)]; g=sum(max(x.values())*lay[l][3] for l,x in d.items()); w=sum(max(x.values())*lay[l][4] for l,x in d.items())
    print(f'k={k}: distinct {m[0]:.1f} {m[1]:.1f} {m[2]:.1f}; gate/up {g/1e6:.0f} MB, floor {g/CARD/1e3:.0f} us; down {w/1e6:.0f} MB, floor {w/CARD/1e3:.0f} us')
    for part,fi,bi in ((r'gate/up',(0,1),3),(r'down',(2,),4)):
        for p in [q for q in P if q.startswith('expert') and part in q]:
            G=collections.defaultdict(lambda:[0,0,0,0.])
            for l in d:
                if (k,p,l) in t:
                    f='+'.join(dict.fromkeys(F[lay[l][i]] for i in fi)); e=max(d[l].values()); x=G[f]; x[0]+=1; x[1]+=max(u for u,_ in t[k,p,l].values()); x[2]+=e*lay[l][bi]; x[3]+=e
            for f,x in sorted(G.items()): print(f'   {p:16} {f:15} {x[0]:2} layers {x[3]/x[0]:5.1f} experts {x[1]/x[0]:7.2f} us a layer {x[2]/x[0]/1e6:6.2f} MB {x[2]/max(x[1],1e-9)/1e3:5.0f} GB/s ({x[2]/max(x[1],1e-9)/10/CARD:.0f} % of {CARD:.0f})')
print('\nC(k), arms that count, NEW tokens, median us a pass, host included')
for s in lines:
    m=re.match(r'MEASURED ROWS entry (\d+) \S+?(@k\d\S*) case (\S+) rows (\d), NEW tokens: (\d+) passes, median ([\d.]+)',s)
    if m and m[3]==case and '@mri' not in m[2]: print(f'  {m[2]:36} rows {m[4]}: {m[6]:>8} us ({m[5]} passes)')
for s in lines:
    m=re.match(r'MEASURED SPEC entry (\d+) \S+?(@k\d\S*) (case .*)',s)
    if m and f'case {case}:' in m[3]: print('  ',m[2],m[3])

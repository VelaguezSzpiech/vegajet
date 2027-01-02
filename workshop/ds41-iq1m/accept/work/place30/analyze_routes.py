import collections, json, math, sys
from pathlib import Path
ROOT=Path('/srv/dev/projects/ds41-iq1m')
W=Path(__file__).resolve().parent
OUT=W/'out1'
DOCS=(W/'docs.txt').read_text().strip().split(',')
# load segments and trace
seg={}
for l in (OUT/'segments').read_text().splitlines():
    a=l.split(); seg[a[0]]=(int(a[1]),int(a[2]))
rows=collections.defaultdict(dict)
for line in open(OUT/'all.trace'):
    a=list(map(int,line.split())); rows[a[0]][a[1]]=tuple(a[2:])
docs={}
for name in DOCS:
    key='full@'+name
    if key not in seg: raise SystemExit('missing segment '+key)
    first,n=seg[key]
    tok=[]
    for p in range(n):
        tok.append([rows[first+p][l] for l in range(40)])
    docs[name]=tok
print('docs',len(docs),'tokens', {name:len(t) for name,t in list(docs.items())[:3]}, 'min',min(len(t) for t in docs.values()),'max',max(len(t) for t in docs.values()))
PL={
 'S315':ROOT/'dsdense/work/qual6/place/S315_draft240GiB.place',
 'GENPROSE':ROOT/'accept/work/S315_draft240GiB_genprose.place',
 'BAL_w025':ROOT/'accept/work/S315_draft240GiB_bal_w025.place',
 'BAL_w05':ROOT/'accept/work/S315_draft240GiB_bal_w05.place',
 'BAL_w10':ROOT/'accept/work/S315_draft240GiB_bal_w10.place',
 'BAL_w15':ROOT/'accept/work/S315_draft240GiB_bal_w15.place',
 'BAL_w20':ROOT/'accept/work/S315_draft240GiB_bal_w20.place',
}
def load_hot(p): return {(int(a),int(b)) for a,b,_,h in (x.split() for x in open(p)) if h=='1'}
def sim(tok, hot, m, slots):
    steps=[]
    if m==1:
        groups=[[t] for t in tok]
    else:
        groups=[tok[i:i+m] for i in range(0,len(tok)-m+1,m)]
    cache=collections.OrderedDict()
    for g in groups:
        step_miss=0
        for l in range(40):
            keys=[]
            seen=set()
            for t in g:
                for e in t[l]:
                    k=(l,e)
                    if k not in hot and k not in seen:
                        seen.add(k); keys.append(k)
            for k in keys:
                if k in cache:
                    cache.move_to_end(k)
                else:
                    step_miss+=1
                    if len(cache)>=slots: cache.popitem(last=False)
                    cache[k]=1
        steps.append(step_miss)
    return steps
def summarize(vals):
    s=sorted(vals)
    k=max(1,math.ceil(len(s)/10))
    return sum(s)/len(s), sum(s[-k:])/k, s[int(0.9*(len(s)-1))]
for slots in (36,236):
    print(f'\n=== SLOTS={slots} (LRU, per-document cold start) ===')
    print(f'{"placement":10s} | M1 miss/step mean worst10% p90 | M1 ms/step* mean worst | M6 miss/step mean worst10% p90 | M6 ms/step* mean worst')
    for pname,ppath in PL.items():
        hot=load_hot(ppath)
        m1=[]; m6=[]
        for name,tok in docs.items():
            s1=sim(tok,hot,1,slots); s6=sim(tok,hot,6,slots)
            # per step average for doc
            m1.append(sum(s1)/len(s1)); m6.append(sum(s6)/len(s6))
        a1=summarize(m1); a6=summarize(m6)
        print(f'{pname:10s} | {a1[0]:5.2f} {a1[1]:5.2f} {a1[2]:5.2f} | {a1[0]*0.295:5.2f} {a1[1]*0.295:5.2f} | {a6[0]:5.2f} {a6[1]:5.2f} {a6[2]:5.2f} | {a6[0]*0.267:5.2f} {a6[1]*0.267:5.2f}')
# cold-start analysis for S315 and BAL_w05 (slots 236)
print('\n=== cold-start: M1 misses per token first 8 vs rest (slots=236) ===')
for pname in ('S315','GENPROSE','BAL_w05'):
    hot=load_hot(PL[pname]); first=[]; rest=[]
    for name,tok in docs.items():
        s=sim(tok,hot,1,236)
        first.append(sum(s[:8])/min(8,len(s)))
        rest.append(sum(s[8:])/max(1,len(s)-8))
    print(f'{pname:10s} first8={sum(first)/len(first):.2f} rest={sum(rest)/len(rest):.2f}')
# category misses for S315 vs BAL_w05 at slots236
print('\n=== per-doc M6 misses/step (slots=236), S315 vs BAL_w05 ===')
hot0=load_hot(PL['S315']); hotn=load_hot(PL['BAL_w05'])
vals=[]
for name,tok in docs.items():
    a=sum(sim(tok,hot0,6,236)); a=a/len(sim(tok,hot0,6,236))
    b=sum(sim(tok,hotn,6,236)); b=b/len(sim(tok,hotn,6,236))
    vals.append((b-a,name,a,b))
for d,n,a,b in sorted(vals)[:8]: print(f'  best {n:24s} {a:5.2f}->{b:5.2f} ({d:+.2f})')
for d,n,a,b in sorted(vals)[-8:]: print(f'  worst {n:24s} {a:5.2f}->{b:5.2f} ({d:+.2f})')

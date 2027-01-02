import collections, math, sys
from pathlib import Path
ROOT=Path('/srv/dev/projects/ds41-iq1m')
def load_trace(path):
    rows=collections.defaultdict(dict)
    for line in open(path):
        a=list(map(int,line.split())); rows[a[0]][a[1]]=tuple(a[2:])
    return [[rows[p][l] for l in range(40)] for p in sorted(rows)]
# held-out texts (not in S315 qual6 nor genplace fit/test? test/ref texts not in any placement)
Q=ROOT/'dsdense/work/qual6/place'; S=ROOT/'iq1s/work/splitS'
srcs=[]
srcs.append(('test-prose',load_trace(S/'test-prose/trace')))
srcs.append(('test-code',load_trace(S/'test-code/trace')))
# noram q-ref1: positions start 16? segments full@ref-code 16+975, k83 991+1024, giga 2015+1024; chat maybe positions 3031..3359 if in trace?
seg={}
for l in (ROOT/'noram/work/out/q-ref1/segments').read_text().splitlines():
    a=l.split(); seg[a[0]]=(int(a[1]),int(a[2]))
allrows=collections.defaultdict(dict)
for line in open(ROOT/'noram/work/out/q-ref1/all.trace'):
    a=list(map(int,line.split())); allrows[a[0]][a[1]]=tuple(a[2:])
maxp=max(allrows)
print('noram segments',seg,'maxpos',maxp)
for nm,first,n in [('ref-code',16,975),('k83-code',991,1024),('giga-code',2015,1024)]:
    if first+n<=maxp+1:
        srcs.append((nm,[[allrows[p][l] for l in range(40)] for p in range(first,first+n)]))
# chat range 3031..3359
if maxp>=3031:
    n=min(329,maxp-3030)
    if n>32: srcs.append(('q-ref1-chat',[[allrows[p][l] for l in range(40)] for p in range(3031,3031+n)]))
print('sources:',[(n,len(t)) for n,t in srcs])
# make 30 non-overlapping windows
total=sum(len(t) for _,t in srcs)
NW=30
# evenly partition each source sequentially into windows of ~total/30
wins=[]
for name,tok in srcs:
    # number of windows proportional to length, at least 1
    k=max(1,round(len(tok)*NW/total))
    step=max(1,len(tok)//k)
    pos=0
    for i in range(k):
        end=len(tok) if i==k-1 else min(len(tok),pos+step)
        if end-pos>=32: wins.append((f'{name}:{i}',tok[pos:end]))
        pos=end
# fix count to exactly 30: if <30 split longest, if >30 merge smallest
while len(wins)<NW:
    j=max(range(len(wins)),key=lambda i:len(wins[i][1]))
    name,tok=wins.pop(j); mid=len(tok)//2
    wins.append((name+'a',tok[:mid])); wins.append((name+'b',tok[mid:]))
while len(wins)>NW:
    # drop last shortest? keep 30 by merging two shortest adjacent impossible; just trim list
    wins.pop()
print('windows',len(wins),'total tokens',sum(len(t) for _,t in wins),'lengths',min(len(t) for _,t in wins),max(len(t) for _,t in wins))
def load_hot(p): return {(int(a),int(b)) for a,b,_,h in (x.split() for x in open(p)) if h=='1'}
PL={
 'S315':ROOT/'dsdense/work/qual6/place/S315_draft240GiB.place',
 'GENPROSE':ROOT/'accept/work/S315_draft240GiB_genprose.place',
 'BAL_w01':ROOT/'accept/work/S315_draft240GiB_bal_w01.place',
 'BAL_w025':ROOT/'accept/work/S315_draft240GiB_bal_w025.place',
 'BAL_w05':ROOT/'accept/work/S315_draft240GiB_bal_w05.place',
 'BAL_w10':ROOT/'accept/work/S315_draft240GiB_bal_w10.place',
 'BAL_w20':ROOT/'accept/work/S315_draft240GiB_bal_w20.place',
}
HOTS={k:load_hot(v) for k,v in PL.items()}
def sim(tok,hot,m,slots):
    groups=[[t] for t in tok] if m==1 else [tok[i:i+m] for i in range(0,len(tok)-m+1,m)]
    cache=collections.OrderedDict(); out=[]
    for g in groups:
        miss=0
        for l in range(40):
            seen=set(); keys=[]
            for t in g:
                for e in t[l]:
                    k=(l,e)
                    if k not in hot and k not in seen: seen.add(k); keys.append(k)
            for k in keys:
                if k in cache: cache.move_to_end(k)
                else:
                    miss+=1
                    if len(cache)>=slots: cache.popitem(last=False)
                    cache[k]=1
        out.append(miss)
    return out
def stat(vals):
    s=sorted(vals); k=max(1,math.ceil(len(s)/10))
    return sum(s)/len(s), sum(s[-k:])/k, s[max(0,int(math.ceil(0.9*len(s)))-1)]
# Build table
for slots in (36,236):
    print(f'\n=== SLOTS={slots} LRU cold-start per 30 held-out windows (M1 cost 295 us/miss, M6 267 us/miss) ===')
    print(f'{"placement":9s} | {"M1 miss":>7s} {"worst10":>7s} | {"M1 ms":>6s} {"worst":>6s} | {"M6 miss":>7s} {"worst10":>7s} | {"M6 ms":>6s} {"worst":>6s} | {"M1 fs":>6s} {"M1 rest":>7s}')
    for pname,hot in HOTS.items():
        m1doc=[]; m6doc=[]; first8=[]; rest=[]
        for _,tok in wins:
            s1=sim(tok,hot,1,slots); s6=sim(tok,hot,6,slots)
            m1doc.append(sum(s1)/len(s1)); m6doc.append(sum(s6)/len(s6))
            if len(s1)>=16:
                first8.append(sum(s1[:8])/8); rest.append(sum(s1[8:])/(len(s1)-8))
        a=stat(m1doc); b=stat(m6doc)
        print(f'{pname:9s} | {a[0]:7.2f} {a[1]:7.2f} | {a[0]*0.295:6.2f} {a[1]*0.295:6.2f} | {b[0]:7.2f} {b[1]:7.2f} | {b[0]*0.267:6.2f} {b[1]*0.267:6.2f} | {sum(first8)/len(first8):6.2f} {sum(rest)/len(rest):7.2f}')

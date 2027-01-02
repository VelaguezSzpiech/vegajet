#!/usr/bin/env python3
"""Additional misses when the state on all cards takes card memory from the experts. Recorded IQ1_S routes (iq1s/work/splitS), placement by counts as makeS.py."""
import collections,sys
R='/srv/dev/projects/ds41-iq1m/iq1s/work/'
sz={};s302=set()
for l in open(R+'place/S302.place'):
    a,b,c,h=l.split(); sz[int(a),int(b)]=int(c)
    if h=='1': s302.add((int(a),int(b)))
cnt=collections.Counter()
for d in('fit-code','fit-prose'):
    for l in open(R+f'splitS/{d}/counts'): a,b,c=map(int,l.split()); cnt[a,b]+=c
order=sorted(sz,key=lambda k:(-cnt[k],k))
def hotset(room):
    h=set()
    for k in order:
        if sz[k]<=room: h.add(k); room-=sz[k]
    return h
cap=sum(sz[k] for k in s302); print('S302 again from the counts:',hotset(cap)==s302,len(s302),'experts',cap/3e9,'GB per card')
def trace(t):
    T=collections.defaultdict(dict)
    for r in open(R+f'splitS/{t}/trace'): p,l,*e=map(int,r.split()); T[p][l]=e
    return [T[p] for p in sorted(T)]
def run(T,hot,rows,step,slots=36):   # step = tokens the text advances per step
    lru=collections.OrderedDict(); n=miss=b=0
    for i in range(0,len(T)-rows+1,step):
        n+=1
        for l in range(40):
            for e in dict.fromkeys(x for t in T[i:i+rows] for x in t[l]):
                k=(l,e)
                if k in hot: continue
                if k in lru: lru.move_to_end(k); continue
                miss+=1; b+=sz[k]; lru[k]=1
                if len(lru)>slots: lru.popitem(last=False)
    return miss/n,b/n/3e6
# us per miss from spec_trace_m9_p12b (prose1 against prose2): one row (14.18-11.83 ms)/(12.51-3.82), six rows (42.92-33.42)/(43.85-15.00). Rough: two prompts only.
US={1:270.,6:330.}
EXTRA=[('287 MB, q_a+KV cut and mix weights',287e6),('157 MB, mix weights alone',157.3e6),('130 MB, q_a+KV third alone',130e6)]
# with the draft model the cards hold 12,615 experts
room=cap; dcap=0; n=0
for k in order:
    if n<12615: dcap+=sz[k]; n+=1
for name,c in(('plain, S302',cap),('with draft, 12,615 experts',dcap)):
    base=hotset(c); print('==',name,len(base),'experts')
    for t in('test-code','test-prose'):
        T=trace(t)
        for rows,step in((1,1),(6,3)):
            m0,b0=run(T,base,rows,step); out=[]
            for w,x in EXTRA:
                h=hotset(c-3*x); m1,b1=run(T,h,rows,step); out.append(f'{w}: -{len(base)-len(h)} experts, {m1-m0:+.2f} misses = {(m1-m0)*US[rows]:+.0f} us')
            print(f'{t} rows {rows}: misses per step {m0:.2f} ({b0:.1f} MB per card) | '+' | '.join(out))

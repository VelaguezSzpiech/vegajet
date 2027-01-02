"""order.py  relay exchange: random order of waves and cards, few places a card. Every list must end, no box is overwritten before all its readers are done, every card ends with the same sum (p0+p1)+p2.
Launch J: card 1 sends its halves (never waits). Cards 0 and 2: first the gated senders (wait for card 1's cell i, send the own part i to the other adder), then the adders (wait for both parts, send the sum). Launch R: take the sums."""
import random,sys
def run(seed,K=12,T=9,places=3,adders_first=False,boxes=2,free1=False):
    g=random.Random(seed); box={}; read={}; val=lambda c,t,h,i:g0[c,t,h,i]; g0={(c,t,h,i):g.uniform(-1,1)*10**g.randint(-3,3) for c in range(3) for t in range(T) for h in(0,2) for i in range(K)}; got={}
    L=[]
    for c in range(3):
        l=[]
        for t in range(T):
            if c==1: J=[('send',t,h,i) for i in range(K) for h in (0,2)]
            else:
                a=[('gate',t,2-c,i) for i in range(K)]; b=[('add',t,c,i) for i in range(K)]; J=b+a if adders_first else a+b
            l+= [J] if free1 and c==1 else [J,[('take',t,h,i) for h in (0,2) if h!=c for i in range(K)]]
        L.append(l)
    at=[0]*3; run_=[[] for _ in range(3)]; todo=[list(l[0]) for l in L]
    readers={'P':lambda s,d:2 if s==1 else 1,'S':lambda s,d:1}
    def put(kind,s,d,t,i,v):
        k=(kind,s,d,t%boxes,i)
        if k in box and read.get(k,0)<readers[kind](s,d): raise RuntimeError('overwritten')
        box[k]=(t,v); read[k]=0
    def get(kind,s,d,t,i):
        k=(kind,s,d,t%boxes,i); b=box.get(k); return b[1] if b and b[0]==t else None
    def done(kind,s,d,t,i): k=(kind,s,d,t%boxes,i); read[k]+=1
    idle=0
    while any(at[c]<len(L[c]) for c in range(3)):
        c=g.randrange(3)
        if at[c]>=len(L[c]): continue
        while todo[c] and len(run_[c])<places: run_[c].append(todo[c].pop(0))
        if not run_[c]:
            at[c]+=1
            if at[c]<len(L[c]): todo[c]=list(L[c][at[c]])
            continue
        w=g.choice(run_[c]); k,t,h,i=w; ok=True
        if k=='send': put('P',1,h,t,i,val(1,t,h,i))
        elif k=='gate':
            ok=get('P',1,c,t,i) is not None
            if ok: done('P',1,c,t,i); put('P',c,h,t,i,val(c,t,h,i))
        elif k=='add':
            x,y=get('P',1,c,t,i),get('P',2-c,c,t,i); ok=x is not None and y is not None
            if ok:
                done('P',1,c,t,i); done('P',2-c,c,t,i); o=val(c,t,h,i); s=(o+x)+y if c==0 else (y+x)+o; got[c,t,h,i]=s; put('S',c,1,t,i,s); put('S',c,2-c,t,i,s)
        else:
            s=get('S',h,c,t,i); ok=s is not None
            if ok: done('S',h,c,t,i); got[c,t,h,i]=s
        if ok: run_[c].remove(w); idle=0
        else:
            idle+=1
            if idle>5000: raise RuntimeError('stuck')
    for (c,t,h,i),s in got.items(): assert s==(g0[0,t,h,i]+g0[1,t,h,i])+g0[2,t,h,i]
    assert len(got)==3*T*2*K
for s in range(300): run(s,places=random.Random(s).choice((1,2,3,8,99)))
print('PASS 300 random orders, 1 to 99 places a card: all end, nothing overwritten unread, same sum in all cards')
for lab,kw in (('adders before the gated senders, 3 places',dict(adders_first=True)),('one box instead of two',dict(boxes=1)),('card 1 never takes the sums',dict(free1=True))):
    r=[]
    for s in range(100):
        try: run(s,**kw); r.append('ok')
        except RuntimeError as e: r.append(str(e))
    print('control,',lab+':',{x:r.count(x) for x in set(r)})

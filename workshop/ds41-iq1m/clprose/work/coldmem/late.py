"""late.py TRACE: how long a layer's fetches hold the step, and how much time lies between the start of a layer's attention and its router (the head start an early fetch would get)."""
import sys,collections,statistics as st
M=collections.defaultdict(list)
for x in open(sys.argv[1]):
    f=x.rstrip('\n').split('\t')
    if f[0]=='M': M[int(f[1]),int(f[2])].append((f[3],int(f[4])/1e3))
for m in (1,6):
    A=[];H=[];n=0
    for k,v in M.items():
        if k[1]!=m: continue
        n+=1; last=None; sub=None
        for name,t in v:
            if name=='chain_enqueued': last=t
            if name=='routed_submitted': sub=t
            if name=='host_ready':
                if sub: A.append(t-sub)
                H.append(t)
    print('rows',m,'steps',n,'marks',collections.Counter(a for k,v in M.items() if k[1]==m for a,_ in v).most_common(5),'| from the submit of a layer\'s experts to the next router ready: quartiles us',[round(x) for x in st.quantiles(A,n=4)] if len(A)>4 else A)

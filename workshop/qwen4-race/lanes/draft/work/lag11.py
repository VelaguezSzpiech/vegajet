# Synthetic K1 offers. Calibrated to score10.log widths, approximate acceptance, timings.
import random,statistics as st
for n in (16,20,24):
 for cap in (range(26,31) if n==16 else [32]):
  for bias in (0,.025,.06,.12):
   scores=[]
   for seed in range(16):
    g=random.Random(seed); lag=[0]*n; got=[0]*n; ms=width=0
    for step in range(100):
     bids=[]
     for i in range(n):
      q=g.random();p=min(.985,.74+.32*i/n+.19*g.random()) if q<.85 else .62
      if q<.94:bids.append((p,i,g.random()<p))
     bids.sort(reverse=True);m=min(len(bids),cap-n)
     # Mode 0: top offers. Others: recency bonus with bounded total loss.
     if bias:
      order=sorted(bids,key=lambda b:b[0]-bias*lag[b[1]],reverse=True)
      while sum(b[0] for b in order[:m])<sum(b[0] for b in bids[:m])-.14:
       loser=min(set(order[:m])-set(bids[:m]));win=max(set(bids[:m])-set(order[:m]));order[order.index(loser)]=win
      bids=order
     lag=[.94*x for x in lag];width+=n+m
     for p,i,held in bids[:m]:got[i]+=held;lag[i]+=held
     ms+=({16:23.36,20:25.11,24:25.57}[n]+.49*(n+m-{16:29.17,20:31.9,24:32}[n])-.45*((m==cap-n)-{16:.542,20:.979,24:1}[n]))
    scores.append([ms/100,width/100,1+st.mean(got)/100,(100+st.mean(got))*1000/ms,(100+min(got))*1000/ms])
   print('DERIVED',n,cap,bias,'ms/rows/tokens/avg/min',*[round(st.mean(a),3) for a in zip(*scores)])

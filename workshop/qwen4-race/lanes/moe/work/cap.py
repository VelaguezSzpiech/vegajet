import csv,numpy as np
f='/srv/dev/projects/qwen4-race/swarm/mri/trace_launches.csv'
L=[r for r in csv.DictReader(open(f)) if r['context']=='118K' and r['chats']=='30' and r['drafts']=='0' and r['card']=='1' and r['part'].startswith('experts')]
idx=np.fromfile('idx','u1').reshape(40,64,8)
for M in [16,30,64]:
 for cap in [8,12,14,16,24,32]:
  samples=[]
  for l in range(40):
   names=' '.join(r['kernel'] for r in L if int(r['layer'])==l)
   b=192*2048//32
   up=b*2*(20 if 'up_q4k' in names else 24);dn=b*(28 if 'q6k' in names else 24)
   a=np.array([np.bincount(chunk.ravel(),minlength=256) for chunk in np.array_split(idx[l,:M],1+(M>32))])
   T=((a+cap-1)//cap).sum(); S=(1+(M>32))*((min(M,32)+cap-1)//cap)
   samples.append([T,S,((a>8)&(a<=cap)).sum(),(T*up+S*b*68)/842000,(T*dn+S*b*34)/842000])
  T,S,C,U,D=np.mean(samples,axis=0); tot=(U+D)*40
  if cap==8: baseline=tot
  print('rows %d cap %d routed %.1f shared %.1f newly single %.1f up %.0f dn %.0f total %.0f saving %.0f'%(M,cap,T,S,C,40*U,40*D,tot,baseline-tot))

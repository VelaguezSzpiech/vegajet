import csv,statistics as st
rows=list(csv.reader(open('../../swarm/mri/trace_layers.csv')))
for n in (16,20,30):
 a=[r for r in rows if r[:3]==['118K',str(n),'0']]; full={r[3] for r in a if r[4]=='full out'}
 x=[r for r in a if r[4].startswith('exchange')]; assert len(x)==80
 for name in ['linear','full','experts','total']:
  v=[list(map(float,r[7:])) for r in x if name in ('total','experts' if 'experts' in r[4] else 'full' if r[3] in full else 'linear')]
  print(n,name,len(v),*(round(st.mean(c),2) for c in zip(*v)), 'min-card',round(st.mean(min(z[:3]) for z in v),2))
 old=sum(float(r[-1]) for r in x); wire=n*2*4128/6500; new=n*2*2336/6500
 print('step',round(old,1),'wire',round(wire,2),'resid',round(old/80-wire,2),'new',round(old-80*(wire-new),1))

import re,glob
P='/srv/dev/projects/ds41-iq1m/'
def arm(f,pat):
  t=open(P+f,errors='replace').read(); out={}
  for m in re.finditer(r'^MEASURED SPEC counts (dspark\S*|chat) ?(\S*): per step rows ([\d.]+), accepted words ([\d.]+), RAM experts ([\d.]+) \(most \d+, none in \d+ of (\d+) steps\), wait for them (\d+) us; .*?by rows steps/experts/wait us (.*)$',t,re.M):
    if not re.fullmatch(pat,m[1]): continue
    d=out.setdefault(m[2],[]); d.append((int(m[6]),float(m[5]),int(m[7]),{int(a):(int(b),float(c),int(w)) for a,b,c,w in re.findall(r'(\d):(\d+)/([\d.]+)/(\d+)',m[8])}))
  return out
tot=[]
for a,b in (('score1m_on','score1m_stack'),('score1n_on','score1n_stack')):
  A=arm(f'clprefill/work/cards/{a}.log','dspark-lazy-prune-new'); B=arm(f'clprefill/work/cards/{b}.log','dspark-lazy-prune')
  for k in A:
    def pool(L):
      r={}
      for n,x,w,q in L:
        for i,(c,e,u) in q.items(): z=r.setdefault(i,[0,0,0]); z[0]+=c; z[1]+=c*e; z[2]+=c*u
      return r
    p,q=pool(A[k]),pool(B[k]); com=[i for i in p if i in q]; 
    raw=lambda r,j:sum(z[j] for z in r.values())/sum(z[0] for z in r.values())
    # weight: row mix of the stack arm
    n=sum(q[i][0] for i in com); sv=sum(q[i][0]*(p[i][2]/p[i][0]-q[i][2]/q[i][0]) for i in com)/n; ex=sum(q[i][0]*(p[i][1]/p[i][0]) for i in com)/n; ey=sum(q[i][1] for i in com)/n
    n2=sum(p[i][0] for i in com); sv2=sum(p[i][0]*(p[i][2]/p[i][0]-q[i][2]/q[i][0]) for i in com)/n2
    print(f'{k}: wait/step {raw(p,2):.0f} -> {raw(q,2):.0f} raw; same row mix saved {sv:.0f} (mix of 188) {sv2:.0f} (mix of 36); experts {ex:.1f} -> {ey:.1f}; us per expert {raw(p,2)/raw(p,1):.0f}, {raw(q,2)/raw(q,1):.0f}'); tot.append((sv,sv2,raw(p,2),raw(q,2)))
m=[sum(x[i] for x in tot)/len(tot) for i in range(4)]; print('mean of 4 places: %.0f %.0f, %.0f -> %.0f'%tuple(m)); print('x0.641: %.0f %.0f'%(m[0]*.641,m[1]*.641))
for f in ('ms1_r1c','far1m_one','far1m_two','far1m_three'):
  print(f,[(k,x[0],x[1],x[2]) for k,v in arm(f'main/work/cards/{f}.log','chat').items() for x in v])

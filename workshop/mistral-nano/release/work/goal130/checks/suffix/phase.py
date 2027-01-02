from tiles import *
r=metrics();a=widths('sparse7.log')
for key,rows in sorted(r.items()):
 s=key[0]
 bounds=np.array(phases[key]);early=np.array(first64[key])
 q=r[s,2,5];ref=sum(v+d for m,y,v,d,*_ in q)/sum(y for m,y,*_ in q)
 yref=sum(y for m,y,*_ in q)/len(q)
 print('ARM',key,'columns policy offers hits global gain phase gain first64 gain and local gain relative to W7 p5, early hits')
 nodes={i:st.median(a[s,i,False]) for i in [15,20,24,30] if a[s,i,False]}
 xp=sorted(nodes);ys=[nodes[i] for i in xp]
 y=np.array([row[1] for row in rows]);v=np.array([row[2]+row[3] for row in rows]);m=np.array([row[0] for row in rows])
 for label in ('L1','L2','L3','L4','L5','U1','U2','U3','Q1','Q2','R1','R2','P1','P2','P3','P4','T1','T2','T3','J1','J2','J3'):
  k=2048,label
  b=np.array([sum(k in i for i in z[-1])for z in rows]);h=np.array([sum(i.get(k,0)for i in z[-1])for z in rows])
  c=np.interp(m+b,xp,ys)-np.interp(m,xp,ys)
  def gain(groups):
   new=sum(((v+c)[i].sum()*y[i].sum()/(y+h)[i].sum()) for i in groups)
   return yref*(ref-new/y.sum())
  print(label,b.sum(),h.sum(),*np.round([gain([np.ones(len(rows),bool)]),gain([bounds,~bounds]),gain([early,~early]),yref*(ref-((v+c)*y/(y+h)).sum()/y.sum())],4),h[bounds].sum(),h[early].sum())

import re
for p in (16,1200):
  st={}
  for l in open(f'traces/mega6-trace.p{p}.tsv'):
    t=l.split('\t')
    if t[0]=='M' and t[3] in('begin','end'): st.setdefault((int(t[2]),int(t[1])),[]).append(int(t[4])/1e6)
  for m in(1,6):
    print(p,m,[(s,round(v[1]-v[0],2)) for (mm,s),v in sorted(st.items()) if mm==m])

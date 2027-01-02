import sys,json,collections as c,statistics as st
d=c.defaultdict(list);k=None
for l in open(sys.argv[1]+'.log'):
 if l.startswith('CASE '):
    _,n,v=l.split();k=(int(n),int(v));buf=[]
 if l.startswith('row probe'):break
 if not k or k[1] not in [25,26] or not l.startswith('PART '):continue
 _,kind,m,ms,*ops=l.split()
 if kind=='V':d[k].append((int(m),float(ms),sum(buf)));buf=[]
 if kind=='D':buf.append(float(ms))
for k,vs in d.items():
 for sl in [vs[1:32],vs[32:64],vs[64:112],vs[112:144]]:
    if len(sl)<8:continue
    print(k,len(sl),*[round(st.mean(a),2)for a in zip(*sl)],'V16',','.join(str(round(t,1)) for m,t,_ in sl if m==16)[:53])

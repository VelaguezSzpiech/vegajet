import re,collections,sys
ops={}
for l in open(sys.argv[1]):
    m=re.match(r'\s+(\S+).*// ([0-9A-F]+):',l)
    if m: ops[int(m[2],16)]=m[1]
G=[float(x) for x in sys.argv[2].split(',')]
for f in sys.argv[3:]:
  D=collections.defaultdict(list)
  for l in open(f):
    a=l.split(); D[float(a[0])].append((int(a[1],16),float(a[2]),float(a[3])))
  ends=[v[-1][2] for v in D.values()]; print(f,'end min/mean/max',int(min(ends)),int(sum(ends)/len(ends)),int(max(ends)))
  for g in G:
    R=D[g]; st=collections.Counter()
    for r in R: st[ops.get(r[0],'?')]+=r[2]-r[1]
    print(' group',g,len(R),'end',int(R[-1][2]),dict((k,int(v)) for k,v in st.most_common(9)))
    print('   ',[(ops[r[0]][:9],int(r[1]),int(r[2]-r[1])) for r in R if ops.get(r[0]) in('s_barrier',) ], 'units at',[int(r[1]) for i,r in enumerate(R) if ops.get(r[0])=='buffer_load_dwordx4' and ops.get(R[i-1][0])!='buffer_load_dwordx4' and all(ops.get(q[0])!='buffer_load_dwordx4' for q in R[max(0,i-40):i])])

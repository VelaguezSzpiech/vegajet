import re,sys
ops={}
for l in open(sys.argv[1]):
    m=re.match(r'\s+(\S+)(.*?)// ([0-9A-F]+):',l)
    if m: ops[int(m[3],16)]=m[1]+' '+m[2].strip()
R=[]
for l in open(sys.argv[2]):
    a=l.split()
    if a[0]==sys.argv[3]: R.append((int(a[1],16),float(a[2]),float(a[3])))
T=float(sys.argv[4]) if len(sys.argv)>4 else 500
print(len(R),'instructions, end',R[-1][2])
for i in range(1,len(R)):
    if R[i][1]-R[i-1][1]>T: print(i,int(R[i-1][1]),ops.get(R[i-1][0])[:40],'->',int(R[i][1]),ops.get(R[i][0])[:40])
import collections; c=collections.Counter()
for i in range(1,len(R)): c[ops[R[i-1][0]].split()[0]]+=R[i][1]-R[i-1][1]
print({k:int(v) for k,v in c.most_common(10)})

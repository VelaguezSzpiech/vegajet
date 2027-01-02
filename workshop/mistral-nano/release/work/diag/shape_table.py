import re,collections,statistics,csv,sys
from pathlib import Path
src=Path(sys.argv[1])
d=collections.defaultdict(list);counts=collections.Counter()
shapes=[]
for l in src.read_text().splitlines():
 if l.startswith("shape 10 "):
    _,m,rg,n,r,c,f,g,h=l.split()
    shapes.append((int(n),r+"x"+c))
 elif l.startswith("ARM "):
    x=l.split();arm=x[1];width=int(x[2].split("=")[1])
    print(arm,width,*x[5:8])
    if width==10 and shapes and not counts:
        i=0
        while i<len(shapes):
            n=shapes[i][0]
            key="_".join(k for _,k in shapes[i:i+n])
            counts[key]+=1;i+=n
    shapes=[]
 elif l.startswith("TAG_MRI "):
    _,m,r,k,ms,_=l.split()
    if k.startswith(('gemv_set_fast_','once10_')):
        key=k.removeprefix('gemv_set_fast_').removeprefix('once10_')
        d[int(r),int(m),arm,key].append(float(ms))
rows=[]
for r in range(3):
 keys={k for rr,w,a,k in d if rr==r}
 for k in keys:
    z=[]
    for w,a in [(8,"baseMRI"),(10,"baseMRI"),(20,"baseMRI"),(10,"onceMRI"),(20,"onceMRI")]:
        values=d[r,w,a,k]
        z.append(round(statistics.mean(values),5) if values else 0)
    rows.append([r,k,counts[k] if r==0 else '',*z,round(z[1]-z[3],5)])
rows.sort(key=lambda t:(t[0],-t[4]))
with open("shape.csv","w") as f:
 out=csv.writer(f);out.writerow(['rank','NxK','logical_calls_rank0','base8','base10','base20','trial10','trial20','saved10']);out.writerows(rows)
for row in rows:
 if not row[0]:print(*row[1:])
for r in range(3):
 print('sum',r,[round(sum(row[i] for row in rows if row[0]==r),4)for i in range(3,9)])

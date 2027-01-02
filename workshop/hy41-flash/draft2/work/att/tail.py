# tail.py ISA TL CORE [CORE...]: per launch, where the core groups spend their time (wave 0)
import re,sys
from collections import defaultdict
txt={}
for l in open(sys.argv[1]):
    m=re.match(r'\s+(\S.*?)\s*// ([0-9A-F]+):',l)
    if m: txt[int(m[2],16)]=re.sub(' +',' ',m[1])
bars=sorted(a for a in txt if txt[a].startswith('s_barrier'))
f,core=sys.argv[2],int(sys.argv[3]); g=defaultdict(list)
for l in open(f):
    a=l.split(); g[int(a[0])].append((int(a[1],16),int(a[2])/1725,int(a[3])/1725))
lo=min(r[0] for v in g.values() for r in v); base=0 if lo in txt else lo-min(txt)
end={k:max(r[2] for r in v) for k,v in g.items()}
c=sorted((k for k in g if k<core),key=lambda k:end[k])
print(f,'core groups end',[round(end[k],1) for k in c][::max(1,len(c)//12)],'last',[(k,round(end[k],1)) for k in c[-8:]])
print('  other groups end',sorted(round(end[k],1) for k in g if k>=core)[::12])
for k in c[-1:]+c[len(c)//2:len(c)//2+1]:
    v=g[k]; print('  group',k,'starts %.2f ends %.2f, %d instructions; barriers at'%(v[0][1],end[k],len(v)),[round(r[1],2) for r in v if 's_barrier' in txt.get(r[0]-base,'')])
    if k==c[-1]:
        t=[r for r in v if r[1]>end[k]-6]; prev=None
        for r in t:
            x=txt.get(r[0]-base,'?')
            if r[2]-r[1]>.05 or 'atomic' in x or 'barrier' in x: print('     %.2f %.2f %s'%(r[1],r[2],x[:60]))

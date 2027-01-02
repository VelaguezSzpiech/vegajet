import re,sys
from statistics import median as md
f,F=sys.argv[1:3]; R=[];prev=None
for l in open(f,errors='replace'):
    m=re.match(rf'SPEC STEP (\S+) (\S+)@{F} s=(\d+) rows=(\d) keep=(\d) wall=([\d.]+)ms target=([\d.]+)ms eng=([\d.]+)ms.*?ram=(\d+) ram_wait=(\d+)us drafted=(\d+)',l)
    if not m: continue
    a,p,s,r,k,w,t,e,n,q,d=m.groups();s=int(s)
    if not prev or prev[:2]!=(a,p) or s<=prev[2]: R.append((a,p,[]))
    prev=(a,p,s); R[-1][2].append((s,int(r),float(w),float(t),float(e),int(n),int(q)/1e3,int(d)))
for a,p,S in R:
    print(p,a,len(S),'steps')
    for r in(1,2,3,4,5,6):
        x=[z for z in S if z[1]==r]
        if len(x)<3: continue
        n=len(x);T=[z[3]-z[6] for z in x]; b=[md(T[i*n//4:(i+1)*n//4]) if T[i*n//4:(i+1)*n//4] else 0 for i in range(4)]
        dr=[z[2]-z[3] for z in x]
        print(f'  rows {r} n={n} target-noRAM median {md(T):.2f} min {min(T):.2f} quarters',' '.join('%.2f'%v for v in b),f'| draft+rest {md(dr):.2f} eng {md([z[4] for z in x]):.2f} ram {md([z[5] for z in x])}')

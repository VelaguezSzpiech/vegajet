import re
from statistics import median as md, mean
L='/srv/dev/projects/ds41-iq1m/clprefill/work/cards/draft1m.log'
P=[];cur=None
for l in open(L,errors='replace'):
    m=re.match(r'SPEC STEP (\S+) p1m@1047744 s=(\d+) rows=(\d+) keep=(\d+) wall=([\d.]+)ms target=([\d.]+)ms eng=([\d.]+)ms.*? ram=(\d+) ram_wait=(\d+)us',l)
    if m:
        a,s,r,k,w,t,e,n,rw=m.groups();s=int(s)
        if s==0 or cur is None or s<=cur[-1][0]: cur=[];P.append((a,cur))
        cur.append((s,int(r),float(w),float(t),float(e),int(n),float(rw)/1e3))
P=[p for p in P if len(p[1])>50]
print([(a,len(c)) for a,c in P])
new=[c for a,c in P if a.endswith('-new')][:2]
ref={r:md([z[3]-z[6] for z in new[1] if z[1]==r]) for r in {z[1] for z in new[1]}}
S=[z for z in new[0] if z[1] in ref and z[3]-z[6]-ref[z[1]]>1.5]; F=[z for z in new[0] if z[1] in ref and z[3]-z[6]-ref[z[1]]<=.8]
print('slow',len(S),'normal',len(F))
for r in sorted(ref):
    a=[z for z in S if z[1]==r];b=[z for z in F if z[1]==r];c=[z for z in new[1] if z[1]==r]
    f=lambda q,g:f'{md([g(z) for z in q]):6.2f}({len(q)})' if q else '   -  '
    g1=lambda z:z[3]-z[6]; g2=lambda z:z[2]-z[3]
    ex=md([g1(z) for z in a])-ref[r] if a else 0
    print('rows',r,'excess %+.2f ms = %+.0f%%'%(ex,100*ex/ref[r]),'| rest of step (draft etc.): slow',f(a,g2),'normal',f(b,g2),'pass2',f(c,g2))
for n,q in(('slow',S),('normal',F),('pass2',new[1])):
    print(n,'RAM wait us per expert, sum/sum:',round(1e3*sum(z[6] for z in q)/max(1,sum(z[5] for z in q)),1),' mean ram',round(mean(z[5] for z in q),1))

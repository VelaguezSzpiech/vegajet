"""Upper bounds: tokens/s of today's rule, fixed depth, the rule with knowledge of the future (draft or not and depth), perfect draft."""
import numpy as np
from plan import T,A,PROSE,CODE,THINK
src=open('/srv/dev/projects/ds41-iq1m/accept/work/explore_c3_mega12.py').read().split("modes = [")[0]
g={}; exec(compile(src,'x','exec'),g); sim=g['sim_prompt']; tr=g['traces']
# V = target step incl. Engram wait; B draft; C commit+loop
CV={
 'TODAY  c4 card run            ':dict(V=[0,12.4,19.7,23.0,28.7,33.4,34.2],B=2.6,C=.9),
 'NEW    c0eaeaf9 + dspark v8   ':dict(V=[0,11.9,19.2,22.5,28.1,32.4,32.7],B=2.2,C=.35),
 'NEW, rows 2..5 on the line    ':dict(V=[0,11.9,16.1,20.2,24.4,28.5,32.7],B=2.2,C=.35),
 'NEW, no Engram wait           ':dict(V=[0,11.3,18.8,21.6,26.9,30.5,30.6],B=2.2,C=.35),
 'GOAL   6.67 .. 15 ms          ':dict(V=[0,6.67,8.4,10.0,11.7,13.3,15.0],B=2.0,C=.3),
 'GOAL one row, six rows 20 ms  ':dict(V=[0,6.67,9.4,12.0,14.7,17.3,20.0],B=2.0,C=.3),
}
def orc(ac,V,B,C,skip=True):
    n=len(ac); f=np.zeros(n+7)
    for i in range(n-1,-1,-1):
        best=V[1]+(C if not skip else .3*C)+f[i+1] + (0 if skip else B)
        for k in range(1,6):
            e=1+min(k,ac[i]); best=min(best,B+C+V[k+1]+f[min(n,i+e)]*1.0)
        f[i]=best
    return n,f[0]
if __name__=='__main__':
    print('%-32s %6s %6s %6s %6s %6s %8s'%('prose, 6 captures (tok/s)','plain','D5','ship','rule','ORACLE','perfect'))
    for G,gn in ((PROSE,'PROSE'),(CODE,'CODE'),(THINK,'THINK')):
        print(gn)
        for n,c in CV.items():
            cc=dict(c,skip_eng=0.0); r=[1000/(c['V'][1]+.1)]
            for m in ('D5','SHIPPED','V3_CURR'):
                x=[sim(tr[p],cc,m) for p in G]; r.append(1000*sum(a[0] for a in x)/sum(a[1] for a in x))
            x=[orc(A[p],**c) for p in G]; r.append(1000*sum(a for a,_ in x)/sum(b for _,b in x)); r.append(6000/(c['V'][6]+c['B']+c['C']))
            print('%-32s '%n+' '.join('%6.1f'%v for v in r))

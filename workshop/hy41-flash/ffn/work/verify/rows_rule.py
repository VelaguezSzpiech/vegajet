#!/usr/bin/env python3
"""The rule of core/hy41_draft_rows.hpp in Python: calibrated confidences, C(k) as a table, own time per token, pause after bad rounds. `rows_rule.py FILE` writes the cases for the C++ test."""
import sys, policy as p; from policy import *
PRIOR,WIN,PAUSE=32.,32,32
class Rule:
    def __init__(s,cost,draft,cal): s.c=cost; s.d=draft; s.cal=cal; s.tok=PRIOR; s.ms=PRIOR*cost[0]; s.win=[]; s.wait=0
    def want(s):
        if s.wait: s.wait-=1; return False
        return True
    def rows(s,conf):
        T=s.ms/s.tok; reach=tok=1.; best=1-s.c[0]/T; r=1
        for i in range(3):
            q=min(max(float(conf[i]),.01),.99); reach*=1/(1+np.exp(-(s.cal[0]+s.cal[1]*np.log(q/(1-q))))); tok+=reach; v=tok-s.c[i+1]/T
            if v>best: best=v; r=i+2
        return r
    def done(s,drafted,rows,tokens):
        ms=s.c[rows-1]+(s.d if drafted else 0); s.tok+=tokens; s.ms+=ms
        if drafted:
            s.win=(s.win+[(tokens,ms)])[-WIN:]
            if len(s.win)==WIN and sum(m for _,m in s.win)>s.c[0]*sum(t for t,_ in s.win): s.wait=PAUSE; s.win=s.win[WIN//2:]
def run_rule(x,C,dr,cal,pause=True,wrong=False,log=None):
    tok=ms=0; cost=[C[k] for k in (1,2,3,4)]
    for o in range(8):
        R=Rule(cost,dr,cal); a=x.A[0]+o
        while a<=x.A[-1]:
            d=R.want() if pause else True; k=R.rows(x.conf[a]) if d else 1; n=0 if wrong else int(x.ok[a][:k-1].sum())
            if log is not None: log.append((o,d,k,n+1,*[float(c) for c in x.conf[a][:3]]))
            R.done(d,k,n+1); tok+=n+1; ms+=cost[k-1]+(dr if d else 0); a+=n+1
    return 1e3*tok/ms
if __name__=="__main__":
    T=load(); dr=DRAFT+HOST; N=list(T); two=fit([T['tool'],T['de']])[0]
    print('constants a, b of the calibration: tool + de %.3f %.3f; all four %.3f %.3f'%(*two,*fit(list(T.values()))[0]))
    if len(sys.argv)>1:
        cal=[round(float(v),3) for v in two]
        with open(sys.argv[1],'w') as f:
            for n in N:
                L=[]; run_rule(T[n],{1:7.64,2:11.,3:14.,4:17.},dr,cal,log=L)
                for r in L: f.write(' '.join(str(int(v)) for v in r[:4])+' '+' '.join(v.hex() for v in r[4:])+'\n')
        print('cal in the file',cal); sys.exit()
    for name,C in (('today',CURVES['today'][0]),('next load 11/14/17',{1:7.64,2:11.,3:14.,4:17.}),('next load, one row at 8.5',{1:8.5,2:11.,3:14.,4:17.}),('plan 15.3',CURVES['plan 15.3'][0]),('floor x 1.5',CURVES['floor x 1.5'][0])):
        p.PLAIN0=C[1]; print(f'\n{name}; plain {1e3/C[1]:.0f}\n| rule | '+' | '.join(N)+' | mean |\n|---|---|---|---|---|---|')
        J=(('row choice, no pause',(False,False)),('row choice',(True,False)),('every draft made wrong, no pause',(False,True)),('every draft made wrong',(True,True)))
        out={'fixed 0.80':[],'threshold from the other three':[],**{q:[] for q,_ in J}}
        for n in N:
            tr=[T[o] for o in N if o!=n]; cal=fit(tr)[0]; th=max([i/20 for i in range(4,20)],key=lambda h:(lambda r:r[0]/r[1])(play(tr,thr(h),C,dr,4)))
            for q,h in (('fixed 0.80',.8),('threshold from the other three',th)): r=play([T[n]],thr(h),C,dr); out[q].append(1e3*r[0]/r[1])
            for q,a in J: out[q].append(run_rule(T[n],C,dr,cal,*a))
        for q,v in out.items(): print(f'| {q} | '+' | '.join(f'{x:.0f}' for x in v)+f' | {4/sum(1/x for x in v):.1f} |')
        print('calibration from tool + de only, judged on en, code: '+', '.join(f'{run_rule(T[n],C,dr,two):.0f}' for n in ('en','code')))

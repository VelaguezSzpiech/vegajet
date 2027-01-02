"""odds2.py: rules that learn during the text, each text judged with tables from the other texts. Forecasts."""
from oddsn import *
import oddsn
class Learn:
    """p(held | margin) from the table; p(next holds) = running share of held drafts; speed = running tokens per ms"""
    def __init__(s,t,w,dec,q0,scale=1): s.h=t[0]; s.w=w; s.a=q0*w; s.n=w; s.dec=dec; s.T=15; s.M=55; s.scale=scale
    def p(s,d,m): return s.h[b(m)]
    def rate(s): return s.T/s.M*s.scale
    def keep(s,k,r,m): s.cur=(k,m); return r*s.h[b(m)]>s.rate()*(C[k+1]-C[k])
    def more(s,k,r,m): return k<7 and r*s.h[b(m)]*(s.a/s.n)>s.rate()*(C[k+2]-C[k+1]+D)
    def seen(s,held,judged,tok,ms):
        s.a=s.a*s.dec**judged+held; s.n=s.n*s.dec**judged+judged; s.T=s.T*.97+tok; s.M=s.M*.97+ms
src=open('odds.py').read(); i=src.index('def play('); j=src.index('EXTRA='); f=src[i:j].replace('            tok+=a+1;',"            if hasattr(rule,'seen'): rule.seen(a,min(a+1,made),a+1,D*made+cost[k+1]+EXTRA)\n            tok+=a+1;")
exec(f)
res={}
for i,(name,s) in enumerate(texts):
    o=table([r for j,(_,q) in enumerate(texts) if j!=i for r in q])
    rules={f'fixed {n}':Fixed(n) for n in (2,3)}
    for w in (10,):
        for sc in (.4,.5,.6,.7,.8,.9): rules[f'learn w{w} x{sc}']=Learn(o,w,.98,.7,sc)
    for k,ru in rules.items():
        t,m,u=play(s,ru); res.setdefault(k,[]).append((t*1e3/m,t,m,name))
print(' '*14,' '.join('%6s'%n for n,_ in texts),'  mean  all')
for k,v in sorted(res.items(),key=lambda x:-sum(y[1] for y in x[1])/sum(y[2] for y in x[1])): print('%-14s'%k,' '.join('%6.0f'%x[0] for x in v),'%6.1f'%(sum(x[0] for x in v)/len(v)),'%6.1f'%(1e3*sum(x[1] for x in v)/sum(x[2] for x in v)))

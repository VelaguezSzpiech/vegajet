from sim import *
S={}
for t in ('code','en'): S[t]=npz(t)
S['tool']=loop('loop3','tool'); S['de']=loop('loop2','de')
def show(name,pol,**kw):
    r={t:sim(*S[t],NG[t],pol,**kw) for t in S}
    print(f'{name:28}'+' '.join(f'{t} {r[t]["toks"]:6.1f} ({r[t]["rounds"]},{r[t]["acc"]:.2f}/{r[t]["off"]:.2f})' for t in S)+f'  gm {np.exp(np.mean([np.log(r[t]["toks"]) for t in S])):.1f}')
for th in (0,.1,.2,.3,.4,.5,.6,.7,.75,.8,.85,.9,.95): show(f'thr {th}',rows_for(th))
for lamtps in (150,180,200,220,250,280,320):
    for g in (1,1.5,2):
        show(f'cost lam={lamtps} g={g}',cost_aware(lamtps/1e6,g))

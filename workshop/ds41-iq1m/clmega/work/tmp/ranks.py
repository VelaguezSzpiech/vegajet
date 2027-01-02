import sys
src=open('../../clmri/src/tools/vj_step_crit.py').read()
for p,m,near in((16,1,10.52),(16,6,29.048),(1200,1,12.35),(1200,6,33.849)):
    sys.argv=['x',f'traces/mega6-trace.p{p}.tsv',str(m),'--pairs','--near',str(near),'--top','0']
    import io,contextlib
    ns={}
    with contextlib.redirect_stdout(io.StringIO()): exec(src,ns)
    o=[]
    for r in range(3):
        busy=wait=wall=0
        for (T,*_),_,_,Q in ns['res']:
            end=0; wall+=T
            for k in sorted((k for k in Q[r] if k.s is not None),key=lambda k:k.s):
                d=max(0,k.e-max(end,k.s)); end=max(end,k.e)
                if k.n=='p2p_wait_m6': wait+=d
                else: busy+=d
        n=ns['N']; o.append(f'card{r}: work {busy/n:.0f} wait {wait/n:.0f} idle {(wall-busy-wait)/n:.0f}')
    print(p,m,' | '.join(o))

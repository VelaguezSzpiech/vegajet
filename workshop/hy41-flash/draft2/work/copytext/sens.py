import sys; sys.argv=['x']; import replay as R
Z=R.texts(); NEU={'copyedit':46/13,'toolloop':2.55,'long':2.55,'own':2.55}
for base4,tag in ((14491,'pass times of ram1b'),(None,'all passes x 1.08')):
    for X in (800,1200,2000,2800,3600,4400):
        f=1 if base4 else 1.08
        C0={1:7868*f,2:10250*f,3:12595*f,4:14491*f}; R.C={**C0,**{k:C0[4]+X*(k-4) for k in range(5,9)}}; s=f'{tag}, +{X} us a row (8 rows {R.C[8]/1e3:.1f} ms):'
        for n in ('copyedit','toolloop','long','tool','code'):
            a=R.play(Z[n],lambda l:3,neural=NEU.get(n,0),off=4); 
            o=[1e6*r[0]/r[1] for r in [a]+[R.play(Z[n],lambda l,m=m:m if l>=8 else 3,neural=NEU.get(n,0),off=4) for m in (4,5,7)]]
            s+=f' {n} '+'/'.join(f'{v:.0f}' for v in o)
        print(s,'   (3/4/5/7 drafts from length 8)',flush=True)

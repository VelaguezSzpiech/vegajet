import sys,numpy as np
src=open('/srv/dev/projects/hy41-flash/core/src/tools/hy41_accuracy_report.py').read().split("def rel(")[0]
sys.argv=['x','/srv/dev-bulk/builds/hy41/core/dump-acc']; exec(src)
R={f'{d}/{s}':read(f'{D}/{d}/{s}.hyg') for d,ss in(('plain',('o200','v200','o1m','v1m','o200n','v200n','o1mn','v1mn')),('multi/e0',('o200','v200','o1m','v1m')),('multi/e1',('o200','v200','o1m','v1m'))) for s in ss}
for d in('plain','multi/e0','multi/e1'):
    for z in('200','1m'):
        a,b=R[f'{d}/o{z}'][0],R[f'{d}/v{z}'][0]; q=[i for i,p in enumerate(sorted(a)) if np.array_equal(a[p],b[p])]
        print(d,z,'original against varied seed: identical positions',q,'relL2 of the others',['%.1e'%(np.linalg.norm(a[p]-b[p])/np.linalg.norm(a[p])) for i,p in enumerate(sorted(a)) if i not in q][:6])
for s in('o200','v200','o1m','v1m'):
    P,Pb=R['plain/'+s]; N=R['plain/'+s+'n'][0]
    rn=np.array([np.linalg.norm(N[p]-P[p])/np.linalg.norm(P[p]) for p in sorted(P)])
    for d in('multi/e0','multi/e1'):
        X=R[d+'/'+s][0]; r=np.array([np.linalg.norm(X[p]-P[p])/np.linalg.norm(P[p]) for p in sorted(P)])
        bad=[(i,'%.1e/%.1e=%.1f'%(r[i],rn[i],r[i]/rn[i])) for i in range(len(r)) if r[i]>3*rn[i]]
        mg=min(np.diff(np.sort(P[p])[-2:])[0] for p in P)
        md=max(abs(X[p]-P[p]).max() for p in P)
        print(s,d,'over 3x nudge at',len(bad),'of',len(r),bad,'| max/max %.2f, rms/rms %.2f'%(r.max()/rn.max(),np.sqrt((r**2).mean()/(rn**2).mean())),'| smallest lead of the best token %.4f, largest diff %.4f'%(mg,md))
    a,b=R['multi/e0/'+s][0],R['multi/e1/'+s][0]; print('  e1 = e0 bit-equal positions',[i for i,p in enumerate(sorted(a)) if np.array_equal(a[p],b[p])])

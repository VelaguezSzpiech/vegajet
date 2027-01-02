from data import *
for src,t in [('npz','code'),('npz','en'),('npz','tool'),('loop2','code'),('loop2','en'),('loop2','de'),('loop3','code'),('loop3','en'),('loop3','tool')]:
    F,nin,D=npz(t) if src=='npz' else loop(src,t)
    P=[[],[],[]]; acc=[]; n=0; agree=0
    for a,(d,c) in D.items():
        if a+4>len(F): continue
        k=0
        for m in range(3):
            hit=d[m]==F[a+1+m]
            P[m].append((c[m],hit))
            if not hit: break
            k+=1
        acc.append(k)
    print(src,t,len(acc),'acc of 3 %.3f'%np.mean(acc))
    for m in range(3):
        x=np.array(P[m]); 
        bins=[0,.1,.2,.3,.4,.5,.6,.7,.8,.9,.95,1.01]
        x=x.reshape(-1,2); h=np.histogram(x[:,0],bins)[0]; s=np.histogram(x[:,0],bins,weights=x[:,1])[0]
        print('  slot',m,' '.join(f'{lo:.2f}:{int(si)}/{hi}' for lo,hi,si in zip(bins,h,s)))

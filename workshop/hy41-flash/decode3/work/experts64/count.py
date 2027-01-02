from data import *
r=ids(); print('positions',r.shape)
for N,rng in ((32,(0,1280)),(64,(0,384)),(64,(1152,1280)),(64,(0,1280)),(128,(0,1280))):
    S=[];G=[];D=[]
    for p in range(rng[0],rng[1],N):
        for l in range(1,42):
            c=counts(r,l,p,N); S.append(tiles(c)); G.append(tiles(c,True)); D.append(((c>0).sum(),np.minimum(c,8).sum()))
    S=np.array(S);G=np.array(G);m=S.mean(0);T=np.array(CL); pairs=16*N; slots=(S*T).sum(1).mean()
    print(f'N={N} pos {rng}: tiles 8/4/2/1 {np.round(m,1)} sum {m.sum():.0f}, distinct {np.mean([d[0] for d in D]):.0f}, slots {slots:.0f} for {pairs} pairs = {pairs/slots:.3f} full; rounds up {np.round(np.ceil(S*4/240).mean(0),2)} down {np.round(np.ceil(S*6/360).mean(0),2)}; share of last round used {np.round((S*4/240/np.maximum(1,np.ceil(S*4/240))).mean(0),2)}; pairs16 {G[:,0].mean():.1f} rest8 {G[:,1].mean():.1f}')

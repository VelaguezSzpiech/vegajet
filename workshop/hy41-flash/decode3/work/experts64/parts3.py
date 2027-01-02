from model3 import *
mx=max(max(D[(d,l,c)] for c in range(3))/min(D[(d,l,c)] for c in range(3))-1 for d in ('up','down') for l in range(1,42)); print(f'three cards differ by at most {mx*100:.1f} % in a layer (MEASURED, 32 rows)')
for h in (1,0):
    q=unpack(np.load(f'x3_{h}.npy'))
    for dr in ('up','down'):
        z=np.zeros(8); B,G=(6,4) if dr=='up' else (2,6)
        for l in range(1,42):
            fs=fm(l,dr); sh=1/len(fs)
            for i in range(6):
                n=TI[64][l][i]; c=counts(r,l,64*i,64); w=n*G
                for f,_ in fs:
                    z[0]+=B*256*CY*1024*G*sh/60; z[1]+=B*256*CY*((w*CL).sum()-1024*G)*sh/60; z[2]+=sum(B*(ops(f,T)-256*T)*CY*a for T,a in zip(CL,w))*sh/60
                    z[5]+=n.sum()*G*256*B*BY[f]*sh/BW; z[6]+=n.sum()*G*256*B*LN[(f,B)]*64*sh/BW; z[7]+=(c>0).sum()*G*256*B*BY[f]*sh/BW
                t=layer(q,l,dr,n); z[3]+=4*len(fs)*C(q,dr); z[4]+=t-(joined(q,l,dr,n)+(4*len(fs)-1)*C(q,dr)); z=z.copy(); T_=t; 
                tot=globals().setdefault(('t',h,dr).__str__(),[0]); tot[0]+=t
        z/=384; t=globals()[('t',h,dr).__str__()][0]/384
        print(f'fit {h} {dr:4} {t:.0f} = pairs {z[0]:.0f} + empty places {z[1]:.0f} + unpacking {z[2]:.0f} + launches {z[3]:.0f} + unfilled rounds {z[4]:.0f} + waiting for x and lines {t-z[:5].sum():.0f} || reading: weights {z[5]:.0f}, whole lines {z[6]:.0f}, each expert once {z[7]:.0f}')
    q2=dict(q,l0=dict.fromkeys(F,q['l0']['iq4xs']))
    for l in (3,10,17,20,30):
        for i in (0,18): n=TI[64][l][i]; print(f'  layer {l} {gf(l)}/{df(l)} pos {64*i} tiles {n}:',' '.join(f'{d}: today {layer(q,l,d,n):.0f} A {joined(q,l,d,n):.0f} B {layer(q2,l,d,n):.0f} A+B {joined(q2,l,d,n):.0f};' for d in ('up','down')))

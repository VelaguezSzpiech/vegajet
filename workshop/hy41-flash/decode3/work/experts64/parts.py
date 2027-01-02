# parts.py   where the time of the expert products goes at 64 rows: model of fit.py taken apart, floors from the real choices
from fit import *
q=unpack(np.load('x_all.npy')); U=1/64.
for a,b in ((0,384),(1152,1280)):
    R={}
    for dr in ('up','down'):
        z=np.zeros(9)
        for l in range(1,42):
            fm=[(df(l),1.)] if dr=='down' else [(gf(l),1.)] if gf(l)==uf(l) else [(gf(l),.5),(uf(l),.5)]
            B,per=(6,4) if dr=='up' else (2,6)
            for p in range(a,b,64):
                c=counts(r,l,p,64); n=tiles(c); w=n*per; pairs=1024*per
                for f1,sh in fm:
                    real=B*MAC*pairs*sh/60; slots=B*MAC*(w*CL).sum()*sh/60; dec=B*q['a0'][f1]*w.sum()*sh/60
                    z[:3]+=(real,slots-real,dec); by=2*512*1536*BY[f1]/256 if dr=='up' else 512*1536*BY[f1]/256
                    z[3]+=by*n.sum()*sh/842e3; z[4]+=by*(c>0).sum()*sh/842e3
                t=layer(q,l,dr,n); nl=4*(2 if dr=='up' and gf(l)!=uf(l) else 1); z[5]+=t; z[6]+=nl*(q['c0'] if dr=='up' else q['cd'])
                # last rounds: time of them, and the work in them
                for T,m in zip(CL,n):
                    most=240 if dr=='up' else 360; s=min(most,m*per); 
                    f1=fm[0][0]; full,rest=divmod(int(m*per),most)
                    if rest: v=launch(q,f1,T,rest/per,dr,False)-(q['c0'] if dr=='up' else q['cd']); z[7]+=v; z[8]+=(q['a0'][f1]+MAC*T)*B*rest/60
        z/=(b-a)/64*64; R[dr]=z
        print(f'pos {a}..{b-1} {dr:4}: total {z[5]:.0f} = arithmetic of the pairs {z[0]:.0f} + empty places {z[1]:.0f} + unpacking {z[2]:.0f} + launches {z[6]:.0f} + waiting (rest) {z[5]-z[:3].sum()-z[6]:.0f} | reading at 842 GB/s: today {z[3]:.0f}, each expert once {z[4]:.0f} | unfilled rounds take {z[7]:.0f}, hold work for {z[8]:.0f}')

"""slots1m_user.py: residents against slots with mixed sizes (40 % of the bytes 2.5 MB, 60 % 3.2 MB), for the user's number. SIMULATED."""
import io,contextlib
src=open('slots1m_mix.py').read(); exec(src[:src.index("for lent,where in")])
heat=(sum(S.C.values())/len(S.C)+sum(S.B)/len(S.B)); b={n:run(RF[n],[(S.BIG,36)],0,False) for n in RF}; H0=S.H.copy()
order=sorted((heat[L,e]/S.siz[L],L,e) for L in range(40) for e in range(384) if H0[L,e])
show('28 full more, existing setting',{n:run(RF[n],[(S.BIG,64)],0,False) for n in RF},b); show('52 of 2.5 MB more',{n:run(RF[n],[(F,52),(S.BIG,36)],0,False) for n in RF},b)
for N in(0,50,100,200,300,400):
    H=H0.copy(); free=0.
    for _,L,e in order[:N]: H[L,e]=False; free+=S.siz[L]/3e6
    S.H[:]=H; R={n:Q.refs(v,s,False) for n,(v,s) in S.T.items()}; m=131.8+free
    for a in(.4,.7): show(f'{N} fewer residents, {free:.0f} MB + 132, {int(a*100)} % small',{n:run(R[n],[(F,int(m*a/F)),(3.195,int(m*(1-a)/3.195)),(S.BIG,36)],0,True) for n in R},b)

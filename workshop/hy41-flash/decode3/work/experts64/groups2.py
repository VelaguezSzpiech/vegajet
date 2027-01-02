# groups2.py   groups.json on real tile counts: one number of groups per form for all launches (the host fixes it before the plan runs), and the best per launch as a limit. DERIVED
import io,contextlib
with contextlib.redirect_stdout(io.StringIO()): exec(open('groups.py').read())
def cnt(hs,keep):
    c=sum(hs)
    if not keep: r=c%8; return {8:int((c//8+(r>4)).sum()),4:int(((r>2)&(r<5)).sum()),2:int((r==2).sum()),1:int((r==1).sum())}
    f=lambda q:np.where((q%8==1)|(q%8==2),q%8,0); w=sum(f(q) for q in hs); a=c-w; r=a%8; return {8:int((a//8+(r>4)).sum()),4:int(((r>0)&(r<5)).sum()),2:int((w>>1).sum()),1:int((w&1).sum())}
ps=sorted({p for p,_ in E_}); SETS={128:[(p,) for p in ps],256:[(a,b) for a,b in zip(ps,ps[1:]) if b==a+128]}; forms=sorted({(q[1],q[2],q[3]) for q in R}); G_=(120,180,240,300,360,420,480)
import functools
tm=functools.lru_cache(None)(lambda d,f,t,n_,g: 1.8+bare(d,f,t)*run(n_,g,places(d,f,t),*F[d,f,t]))
meas={k:0. for k in F}; modl=dict(meas)
for i,q in enumerate(R): meas[q[2],q[3],q[4]]+=y[i]/u; modl[q[2],q[3],q[4]]+=tm(q[2],q[3],q[4],int(G[i]),240 if q[2]=='up' else 360)/u
print('model / measured at 128 rows: up %.3f, down %.3f'%tuple(sum(v_ for k,v_ in modl.items() if k[0]==d)/sum(v_ for k,v_ in meas.items() if k[0]==d) for d in ('up','down')))
for N in (128,256):
    T_=collections.defaultdict(lambda:np.zeros(len(G_))); lim=collections.defaultdict(float); cn=collections.defaultdict(list)
    for S_ in SETS[N]:
        for l_,d,f in forms:
            c=cnt([h for p in S_ for h in E_[p,l_]],l_ in KEEP); per=6 if d=='down' else 2 if len(M.GF[l_,d])==2 else 4
            for t_ in (8,4,2,1):
                n_=c[t_]*per; cn[d,f,t_].append(c[t_])
                if not n_: continue
                z=np.array([tm(d,f,t_,n_,g) for g in G_])*meas[d,f,t_]/modl[d,f,t_]/(N*len(SETS[N])); T_[d,f,t_]+=z; lim[d,f,t_]+=z.min()
    tot=collections.defaultdict(float); big=0.
    print('=====',N,'rows')
    for k in sorted(T_):
        z=T_[k]; b=z[G_.index(240 if k[0]=='up' else 360)]; i=int(z.argmin()); s_=b-z[i]; tot[k[0]]+=s_; tot[k[0]+' limit']+=b-lim[k]; tot[k[0]+' now']+=b
        if s_/b>(.13 if k[0]=='up' else .086): big+=s_
        print('%-4s %-6s t%d tiles %4d..%4d | now %5.1f us a token | best %3d groups, saves %4.1f (%.1f %%)'%(*k,min(cn[k]),max(cn[k]),b,G_[i],s_,100*s_/b),'| down at 240: %.1f'%(b-z[2]) if k[0]=='down' else '')
    print({k:round(v_,1) for k,v_ in tot.items()},'| clearly larger than the error: %.1f, x0.85 %.1f'%(big,.85*big))

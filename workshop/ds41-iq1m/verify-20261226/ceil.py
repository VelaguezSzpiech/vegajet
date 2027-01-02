# ceil.py : how much of the step disappears when several proposed parts drop to their floor together (replay of look1h, same method as rank1m/replay.py)
import sys,io,contextlib,collections,os
R1='/srv/dev/projects/ds41-iq1m/clprefill/work/rank1m'; sys.path.insert(0,R1); sys.path.insert(0,'/srv/dev/projects/ds41-iq1m/clprefill/work/steptrace'); sys.dont_write_bytecode=True
import replay
replay.TMP='/dev/shm/clprefill/verify-%d.tsv'%os.getpid()
TR='/srv/dev-bulk/builds/ds41-iq1m-clprefill/steptrace/look1h.tsv'
SETS={'attention core+matrices+posts (proposal: cliffs and card 0)':('attention core','attention matrices','posts, state mix, prepare','front q_a+KV'),
 'all of those + index':('attention core','attention matrices','posts, state mix, prepare','front q_a+KV','index'),
 'all of those + experts':('attention core','attention matrices','posts, state mix, prepare','front q_a+KV','index','routed gate/up','routed Down','shared expert'),
 'copies, pushes, waits (proposal: xGMI)':('copies, pushes, waits',)}
def study(text,only):
    out={}
    for m,d,X,g in replay.steps(TR,text):
        if m not in only: continue
        acc=collections.defaultdict(list)
        for q in d['res']:
            N,dep,pure,role,Q,T,first,ht,by=d['build'](q); yes=lambda q,i:True; run=lambda p,D=dep:d['span'](N,D,p,Q,first,yes)[0]+ht; base=run(pure); info={k:replay.WHO[k.r,k.i] for k in N}; x=info[N[0]][1]; ex=replay.EX_(g)
            nl=collections.Counter((k.r,info[k][0][3],info[k][0][2]) for k in N); blk={k:info[k][0][2] for k in N}
            def flo(k,v):
                j=info[k][0]
                if j[1]=='p2p_wait_m6': return min(v,3.1)
                return g['floor'](j[1],j[2],m,j[3],v,x['B'][k.r,'q8']/j[7] if j[2]=='front q_a+KV' else nl[k.r,j[3],j[2]],ex,j[6] if k.r==0 or j[6]!='y' else 'o')
            f={k:min(v,flo(k,v)) for k,v in pure.items()}; acc['base'].append(base); acc['EVERYTHING at floor'].append(base-run(f))
            D=collections.defaultdict(list,{k:[(p,0. if g_>0 else g_) for p,g_ in v] for k,v in dep.items()}); acc['EVERYTHING at floor, no host waits'].append(base-run(f,D))
            for n,s in SETS.items(): acc[n].append(base-run({k:f[k] if blk[k] in s else v for k,v in pure.items()}))
        out[m]={k:sum(v)/len(v)/1e3 for k,v in acc.items()}
    return out
R=study('pn1m',{1,2,3}); R.update(study('p1m',{4,5,6}))
names=list(R[4])
print('ms saved per pass of the main model (no draft, no RAM wait beyond what the trace holds), by rows 1..6; then mix-weighted')
MIX={1:47.6,2:16.5,3:20.3,4:10.6,5:2.9,6:2.0}
for n in names: print('%-62s'%n,' '.join('%6.2f'%R[m][n] for m in sorted(R)),' mix %6.2f'%(sum(MIX[m]*R[m][n] for m in R)/sum(MIX.values())))

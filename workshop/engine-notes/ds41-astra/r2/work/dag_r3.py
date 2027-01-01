#!/usr/bin/env python3
"""dag.py TRACE ROWS ARM [LAYER]: step time from true data dependencies with the measured time of every launch.
'queue' = dependencies + order of each card's queue: must reproduce the measured step. 'free' = dependencies only, every independent
launch at the same time at its measured time (optimistic: launches that share a card slow each other down). Between them: one kind of queue order removed.
Also per card: time in which its queue does real work (a lower limit when launches can not speed each other up)."""
import sys,runpy,io,contextlib,statistics as st,collections
f,rows,arm=sys.argv[1],int(sys.argv[2]),int(sys.argv[3])
sys.argv=['c',f,str(rows),'--arm',str(arm),'--top','1']
with contextlib.redirect_stdout(io.StringIO()): G=runpy.run_path('/srv/dev/projects/ds41-iq1m/clmri/src/tools/vj_step_crit.py')
POST=G['POST']; res=G['res']
def build(x):
    (T,_,_,_),M,marks,Q=x; hr=marks['host_ready']; N=[]
    for r in (0,1,2):
        for k in Q[r]:
            if k.s is not None: N.append(k)
    by=collections.defaultdict(list)
    for k in N: by[k.r,k.layer,k.part].append(k)
    dep=collections.defaultdict(list); lag={}   # dep[k]=[(p,lag)]
    pure={}
    for k in N:
        p=max((q.e for q in k.pubs),default=-1e9); pure[k]=max(0.,k.e-max(k.s,p))
        for q in k.pubs: dep[k].append((q,0.))
    pubr=[G['router_publisher'](by,l) for l in range(40)]
    role={}
    prev_end=[]   # last nodes of the layer before, per rank
    for l in range(40):
        fin=[]
        for r in (0,1,2):
            c=by[r,l,'chain']; rt=by[r,l,'routed']; n=lambda k:k.n
            before=[p for p in prev_end if p.r==r]
            if r==0:
                posts=[i for i,k in enumerate(c) if k.n in POST]; pr=next(i for i,k in enumerate(c) if k.n in('prepare_m6','state_prepare')); qa=max(i for i in range(pr) if c[i].n.startswith(('dense_','mixpair_'))); cs=next(i for i,k in enumerate(c) if k.n.startswith(('csa_m', 'csa_rows')) and 'union' not in k.n)
                p2=posts[-1]; d=lambda a,*b:dep[a].extend((q,0.) for q in b if q is not a)
                last=before
                for k in c[:pr+1]: d(k,*last); last=[k]; role[k]='front'     # serial by data: post, q_a+KV, prepare
                H=c[qa-1] if qa else c[0]; P=c[pr]; mid=c[pr+1:cs]; C=c[cs]
                qb=[k for k in mid if k.n.startswith(('dense_','mixpair_'))][-1]; d(qb,P); role[qb]='q_b'
                idx=[k for k in mid if k is not qb]; comp=[]; proj=[]; tail=None
                for k in idx:
                    role[k]='index'
                    if k.n.startswith('bf16_k4'): d(k,H); comp.append(k); role[k]='compressor'
                    elif k.n.startswith('compress'): d(k,P,*comp); comp=[k]; role[k]='compressor'
                    elif k.n.startswith('bf16'): d(k,P); proj.append(k)
                    else: d(k,P,*comp,*proj,*([tail] if tail else [])); tail=k
                d(C,qb,P,*comp,*proj,*([tail] if tail else [])); role[C]='csa'
                last=C
                for k in c[cs+1:p2+1]: d(k,last); last=k; role[k]='o_a o_b post'
                X=c[p2]; sh=[k for k in c[p2+1:]]
            else:
                w=[i for i,k in enumerate(c) if k.n=='p2p_wait_m6']; d=lambda a,*b:dep[a].extend((q,0.) for q in b if q is not a)
                cs=next(i for i,k in enumerate(c) if k.n.startswith(('csa_m', 'csa_rows')) and 'union' not in k.n)
                for i,k in enumerate(c[:w[0]+1]): role[k]='wait'
                qb=next(k for k in c[w[0]:cs] if k.n.startswith('dense_')); d(qb,c[w[0]]); role[qb]='q_b'; tail=None
                for k in c[w[0]+1:cs]:
                    if k is qb: continue
                    if k.n!='p2p_wait_m6': d(k,tail or c[w[0]])
                    tail=k; role[k]='wait'
                C=c[cs]; d(C,qb,*([tail] if tail else [])); role[C]='csa'; last=C
                for k in c[cs+1:w[-1]]: d(k,last); last=k; role[k]='o_a o_b post'
                X=c[w[-1]]; role[X]='wait'; rest=c[w[-1]+1:]
                if rest and rest[0].n=='kfd_memcpy_u32': d(rest[0],X); role[rest[0]]='wait'; X=rest[0]; rest=rest[1:]
                sh=rest
            last=X; rl=X
            for k in sh:
                if k.n.startswith(('bf16','state_router')) or k is pubr[l] or k.n=='gtt_pub_m6': d(k,rl); rl=k; role[k]='router'
                else: d(k,last); last=k; role[k]='shared'
            shared=last; last=X; ends=[shared]
            for k in rt:
                lagh=max(0.,k.enq-pubr[l].e); dep[k].append((pubr[l],lagh)); d(k,last); role[k]='routed'
                if l<39 and k is rt[-1] and k.n=='kfd_memcpy_u32' and not k.hdr>>8&1: role[k]='side'; continue
                if k.n in('gtt_pub_m6','p2p_pub_m6') or l==39: d(k,shared)
                last=k
            fin+= [last] if last is not X and rt else [shared]
            fin+= [shared]
        prev_end=fin
    host_tail=T-max(k.e for k in N)
    first=min(N,key=lambda k:k.s).s
    return N,dep,pure,role,Q,T,first,host_tail,by
def span(N,dep,pure,Q,first,keep,want=False):
    qp={}
    for q in Q.values():
        q=[k for k in q if k.s is not None]
        for i,k in enumerate(q):
            if i and keep(q,i): # barrier: after all before; otherwise beside the one before it
                j=i-1
                qp[k]=q[j] if k.hdr>>8&1 else (q[j-1] if j else None)
    E={};why={}
    def end(k):
        st=[k]
        while st:
            a=st[-1]
            if a in E: st.pop(); continue
            ps=[p for p,_ in dep[a]]+([qp[a]] if qp.get(a) else [])
            todo=[p for p in ps if p not in E]
            if todo: st.extend(todo); continue
            s=first;w=None
            for p,g in dep[a]+([(qp[a],0.)] if qp.get(a) else []):
                if E[p]+g>s: s=E[p]+g;w=p
            E[a]=s+pure[a]; why[a]=w; st.pop()
        return E[k]
    for k in N: end(k)
    m=max(N,key=lambda k:E[k])
    path=collections.Counter(); k=m
    while k is not None and want: 
        w=why[k]; path[k.r,k.n+(' R' if k.part=='routed' else '')]+=pure[k]
        if w is not None: path['x','start after end (host, flags)']+=E[k]-pure[k]-E[w]
        k=w
    return E[m],path
def main():
    out=collections.defaultdict(list); paths=collections.Counter(); busy=collections.defaultdict(list)
    for x in res:
        N,dep,pure,role,Q,T,first,ht,by=build(x)
        out['measured'].append(T); allq=lambda q,i:True
        out['queue (check)'].append(span(N,dep,pure,Q,first,allq)[0]+ht)
        def drop(*rs):   # these roles leave the queue: nothing waits for them because of the order, they wait only for their data
            def keep(q,i): return True
            Q2={r:[k for k in q if k.s is not None and role.get(k) not in rs] for r,q in Q.items()}
            return span(N,dep,pure,Q2,first,keep)[0]+ht
        out['q_b beside the index stage'].append(drop('q_b')); out['shared expert beside router and routed'].append(drop('shared'))
        out['compressor beside the rest'].append(drop('compressor')); out['router beside shared'].append(drop('router'))
        out['q_b, shared, compressor together'].append(drop('q_b','shared','compressor'))
        def sub(name,f,lagf=None,off=()):   # changed times, queue order as measured (off: roles that leave the queue)
            p2={k:f(k,v) for k,v in pure.items()}
            d2=dep if lagf is None else {k:[(p,lagf(k,p,g)) for p,g in v] for k,v in dep.items()}
            D=collections.defaultdict(list,d2); Q2={r:[k for k in q if k.s is not None and role.get(k) not in off] for r,q in Q.items()}
            out[name].append(span(N,D,p2,Q2,first,allq)[0]+ht)
        rc=lambda k:k.part=='routed' and k.layer<39 and k.n=='kfd_memcpy_u32' and role[k]!='side'
        yc=lambda k:k.r>0 and k.part=='chain' and k.n=='kfd_memcpy_u32' and role[k]=='wait'
        host=lambda k,p,g:min(g,2.) if g>0 else g
        sub('WHAT IF task list copy costs nothing',lambda k,v:0. if rc(k) else v)
        sub('WHAT IF y copy of cards 1, 2 costs nothing',lambda k,v:0. if yc(k) else v)
        sub('WHAT IF router to routed launch takes 2 us',lambda k,v:v,host)
        sub('  the same, task copy gone',lambda k,v:0. if rc(k) else v,host)
        sub('  the same, task copy gone, shared expert beside',lambda k,v:0. if rc(k) else v,host,('shared',))
        third=lambda k,v:v/3 if k.n.startswith(('mixpair_qa','wave_score','bf16_m6','bf16_multi')) else v
        sub('WHAT IF q_a+KV and index work of card 0 cut in three, exchange free',third)
        sub('  q_a+KV alone',lambda k,v:v/3 if k.n.startswith(('mixpair_qa','dense_q8_0')) else v)
        sub('  with 6 us exchange per cut launch',lambda k,v:v/3+6 if k.n.startswith(('mixpair_qa','dense_q8_0')) else v)
        # every card holds the four streams and runs both posts itself; q_a+KV rows in three parts, exchanged before prepare
        def rgu(gu_us,pub_us,extra=None,off=()):   # card 1: router and shared gate/up start together in one launch
            p2=dict(pure) if extra is None else extra; Q2={r:[k for k in q if k.s is not None and role.get(k) not in off] for r,q in Q.items()}
            rt={k for k in Q2[1] if role.get(k)=='router' and k.part=='chain'}; Q2[1]=[k for k in Q2[1] if k not in rt]
            for k in rt: p2[k]=pub_us
            for k in Q2[1]:
                if k.n.startswith('dense_q5k_gu_row1') and k.part=='chain': p2[k]=gu_us
            return span(N,dep,p2,Q2,first,allq)[0]+ht
        if rows!=1: e,p=span(N,dep,pure,Q,first,lambda q,i:False,True); out['free'].append(e+ht); [busy[r].append(sum(pure[k] for k in N if k.r==r and k.n!='p2p_wait_m6')) for r in (0,1,2)]; continue
        if rows==1:
            out['ROUTER + SHARED GATE/UP IN ONE LAUNCH, 18.4 us, logits visible after 12'].append(rgu(18.4,12.))
            out['  logits visible after 15'].append(rgu(18.4,15.)); out['  logits visible only at its end'].append(rgu(18.4,18.4))
            z={k:(0. if rc(k) else v) for k,v in pure.items()}; out['  after 12, task copy gone'].append(rgu(18.4,12.,z))
            z={k:(0. if rc(k) else v) for k,v in pure.items()}; out['  after 12, task copy gone, q_b beside the index stage'].append(rgu(18.4,12.,z,('q_b',)))
        posts=[k for k in N if k.r==0 and k.n in POST and k.part=='chain' and k.layer<40]
        first_post={}; second_post={}
        for l in range(40):
            z=[k for k in posts if k.layer==l]
            if len(z)>=2: first_post[l],second_post[l]=z[-2],z[-1]
        PM=st.mean(pure[k] for k in first_post.values())            # post without a push of y, measured
        PUB=st.mean(pure[k] for k in N if k.r>0 and k.n=='p2p_pub_m6'); FLAG=st.mean(pure[k] for k in N if k.r>0 and k.n=='p2p_wait_m6' and k.pubs and k.pubs[0].e>k.s)
        PREP=st.mean(pure[k] for k in N if k.n in('prepare_m6','state_prepare'))
        def variant(qa_us,extra_pub=2.,own_pub=True,cut=True,rep=True,idx3=False,rcopy=False,fuse=False,off=()):
            p2=dict(pure); D=collections.defaultdict(list,{k:list(v) for k,v in dep.items()})
            for l in range(40):
                if l not in second_post: continue
                P1,P2=first_post[l],second_post[l]; c=by[0,l,'chain']; j=c.index(P2)
                if rep:
                    p2[P2]=PM
                    ob0=c[j-1]; p2[ob0]=pure[ob0]+(PUB+extra_pub if own_pub else 0)      # card 0 must now publish its own part too
                    for r in (1,2):
                        q=by[r,l,'chain']; w=[k for k in q if k.n=='p2p_wait_m6']; W=w[-1]
                        for k in q:
                            if k.n=='p2p_pub_m6': p2[k]=pure[k]+extra_pub
                        D[W]=[(p,g) for p,g in D[W] if p is not P2]+[(p,FLAG) for p,_ in dep[P2]]   # waits for the same parts as card 0
                        p2[W]=PM; i=q.index(W)
                        if i+1<len(q) and q[i+1].n=='kfd_memcpy_u32': p2[q[i+1]]=0.
                if cut:
                    qa=next((k for k in c if k.n.startswith(('mixpair_qa','dense_q8_0'))),None); pr=next(k for k in c if k.n in('prepare_m6','state_prepare'))
                    if qa: p2[qa]=qa_us+PUB+FLAG                                        # own third, publish, wait for the others
                    for r in (1,2):                                                     # peers run prepare themselves, start with card 0
                        w=[k for k in by[r,l,'chain'] if k.n=='p2p_wait_m6']; p2[w[0]]=0.
                if idx3:
                    for k in c:
                        if k.n.startswith('wave_score'): p2[k]=pure[k]/3+PUB+FLAG
            if rcopy:
                for k in N:
                    if rc(k): p2[k]=0.
            Q2={r:[k for k in q if k.s is not None and role.get(k) not in off] for r,q in Q.items()}
            if fuse:
                rt={k for k in Q2[1] if role.get(k)=='router' and k.part=='chain'}; Q2[1]=[k for k in Q2[1] if k not in rt]
                for k in rt: p2[k]=12.
                for k in Q2[1]:
                    if k.n.startswith('dense_q5k_gu_row1') and k.part=='chain': p2[k]=18.4
            return span(N,D,p2,Q2,first,allq)[0]+ht
        out['STATE ON ALL CARDS, posts only'].append(variant(0,cut=False))
        for q in (8.,11.): out[f'STATE ON ALL CARDS, q_a+KV third {q:.0f} us'].append(variant(q))
        out['  the same (11 us) + task copy gone'].append(variant(11.,rcopy=True))
        out['BOTH: state on all cards, router launch shared, task copy gone'].append(variant(11.,rcopy=True,fuse=True))
        out['  the same + index scorer in three'].append(variant(11.,rcopy=True,idx3=True))
        out['[constants x1000: post '+''].append(1000*PM); out['  pub'].append(1000*PUB); out['  flag'].append(1000*FLAG); out['  prepare]'].append(1000*PREP)
        nx=[k for k in N if rc(k)]; out['   launches of the task copy, us each x1000'].append(1000*st.mean(pure[k] for k in nx))
        e,p=span(N,dep,pure,Q,first,lambda q,i:False,True); out['free'].append(e+ht)
        for k,v in p.items(): paths[k]+=v/len(res)
        for r in (0,1,2): busy[r].append(sum(pure[k] for k in N if k.r==r and k.n!='p2p_wait_m6'))
    b=st.mean(out['queue (check)'])
    for k,v in out.items(): print(f'{st.mean(v):9.0f} us  {st.mean(v)-b:+7.0f}  {k}')
    print('work per card without waiting:',{r:round(st.mean(v)) for r,v in busy.items()})
    print('chain of the free step:'); 
    for k,v in paths.most_common(24): print(f'{v:8.0f}  {k[0]} {k[1]}')


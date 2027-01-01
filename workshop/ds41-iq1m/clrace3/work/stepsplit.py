"""stepsplit.py : ONE mean draft step at 1,047,744 and 12,480 words with every kernel kept so far: where the time goes and how far each part is above its floor.
Pass: launches of the traces targetrows2 (2 to 5 rows) and comb2 (1 and 6), changed to today's kernels as clctx/work/m1/draft.py does (p8 MEASURED on one card, gu_deal and down_toks, csarows, idxscan at its MEASURED whole-model saving), replayed with true dependencies,
then scaled to the MEASURED whole pass (all1b arm 1 minus whole1). Path shares add up to the pass. 12,480 uses the trace of 1,200 words. Rest of the step: MEASURED on real text (slotstwo1 s188 passes; prose2 new arm).
Floors DERIVED: matrices read once at 842 GB/s or one FMA per weight and row; every other launch 3.1 us, plus wire for the post that sends y (20,480 bytes a row at 6.85 GB/s) and the push of partial sums (a third), plus 4.9 us a row of arithmetic in the attention core (clattn),
plus 7 us for an index scan cut in three and 4.7 for the router. Gap = saving in the replay when ONLY this part drops to its floor."""
import re,io,contextlib,sys,collections,statistics as st,noise
P='/srv/dev/projects/ds41-iq1m/'; s=open(P+'clctx/work/m1/draft.py').read()
def cut(a,b): global s; assert s.count(a)==1,(a,s.count(a)); s=s.replace(a,b)
cut("MIX={2:9,3:20,4:12,5:8,6:4}","MIX={1:1,2:9,3:20,4:12,5:8,6:4}"); cut("GU={2:","GU={1:1.,2:")
cut("if m==6 else (R2+","if m in(1,6) else (R2+"); cut(".tsv','6','1')",".tsv',str(m),'1')")
cut("R={(o,int(m))","W1={m:v/1e3 for m,v in {1:0,2:806,3:816,4:998,5:1334,6:1026}.items()}; IDXM=dict(re.findall(r'x',''))\nR={(o,int(m))")
cut("IDX={2:1282,3:1508,4:1764,5:2020,6:2276}","IDX=IDXS")
cut("if o=='dn':","if o=='dn' and m>1:"); cut("mix6=lambda k:m==6 and","mix6=lambda k:m==6 and")
i=s.index("        nxt=step(p); acc['next']"); j=s.index("        half=lambda k,v:"); lim=s[s.index("        def lim(k,v):"):j]
s=s[:i]+lim+'''        csa=lambda k:k.n.startswith('csa_'); glue=lambda k:k.n in('kfd_memcpy_u32','p2p_pub_m6','gtt_pub_m6','p2p_wait_m6'); small=lambda k:k.n.startswith(('state_mix','post_','state_prepare','collapse','hc_')) and k.r==0
        def fam(k):
            o=op.get(k)
            if o: return {'gu':'routed gate/up','dn':'routed Down','q_b':'attention matrices q_b, o_a, o_b','o_a':'attention matrices q_b, o_a, o_b','o_b':'attention matrices q_b, o_a, o_b','gu_sh':'shared expert','dn_sh':'shared expert','q8':'front q_a+KV'}[o]
            return 'attention core' if csa(k) else 'index' if idx(k) else 'copies, pushes, waits' if glue(k) else 'posts, state mix, prepare (card 0)' if small(k) else 'router, head, Engram, other'
        def flo(k,v):
            if k in op: return lim(k,v)
            f=3.1
            if csa(k): f+=4.9*m
            elif k.n.startswith('wave_score'): f+=7.
            elif small(k) and k.n.startswith('post') and role.get(k)=='o_a o_b post': f+=2.99*m
            elif k.n=='p2p_pub_m6': f+=m
            elif k.n.startswith('bf16'): f+=4.7
            return min(v,f)
        gg['FAM']=fam; e,path=g['span'](N,dep,p,Q,first,allq,True); nxt=e+ht; path=collections.Counter(path); path['host and start']+=nxt-sum(path.values()); F=sorted({fam(k) for k in N})
        OUT[m].append((nxt,path,{f:nxt-step({k:flo(k,v) if fam(k)==f else v for k,v in p.items()}) for f in F},nxt-step({k:flo(k,v) for k,v in p.items()}),base))
'''
s=s.replace("g={'__name__':'x'}","g={'__name__':'x'}; gg=g").replace("src=open(R2+'dag_r3.py').read()","src=open(R2+'dag_r3.py').read(); K1=\"path[k.r,k.n+(' R' if k.part=='routed' else '')]\"; assert src.count(K1)==1; src=src.replace(K1,'path[FAM(k)]').replace(\"path['x','start after end (host, flags)']\",\"path['host and start']\")")
def arm(f,pos): return {int(m):float(v) for m,q,a,v in re.findall(r'MEASURED ARM m=(\d+) pos=(\d+) arm=(\d+) .*?median=([\d.]+)',open(P+f,errors='replace').read()) if int(q)==pos and a=='1'}
W1={1:0,2:.806,3:.816,4:.998,5:1.334,6:1.026}; ib=open(P+'clctx/work/cards/idx1b.log',errors='replace').read()
def saved(pos):
    d={(int(m),a):float(v) for m,q,a,v in re.findall(r'MEASURED ARM m=(\d+) pos=(\d+) arm=(\d+) .*?median=([\d.]+)',ib) if int(q)==pos}; return {m:1e3*(d[m,'0']-d[m,'1']) for m in range(1,7) if (m,'0') in d}
for ctx,pos,run,arm_,place in((1047856,1047856,'slotstwo1','dspark-lazy-prune-new-s188','p1m@1047744'),(1200,1200,'prose2','dspark-lazy-prune-new','p12k_on@12480')):
    o=collections.defaultdict(list); idx=saved(1047856); g={'OUT':o,'IDXS':idx,'__name__':'q'}; sys.argv=['d',str(ctx)]
    with contextlib.redirect_stdout(io.StringIO()):
        try: exec(compile(s,'d','exec'),g)
        except (KeyError,IndexError,NameError,st.StatisticsError,ValueError) as e: err=e
    assert sorted(o)==[1,2,3,4,5,6],(sorted(o),err)
    meas=arm('clctx/work/cards/all1b.log',pos); pool=[x for r in noise.D if r[2]==place and '-new' in r[1] for x in r[3]]; n=collections.Counter(x[0] for x in pool); tot=sum(n.values()); w={m:n[m]/tot for m in range(1,7)}
    S=[x for r in noise.D if r[0]==run and r[1]==arm_ and r[2]==place for x in r[3]]; A=lambda i:{m:st.mean([x[i] for x in S if x[0]==m] or [0]) for m in range(1,7)}; wall,tar,eng,ram=A(2),A(3),A(4),A(6); mx=lambda d:sum(w[m]*d[m] for m in w)
    log=open(P+('clrace3' if run=='slotstwo1' else 'clprefill')+f'/work/cards/{run}.log',errors='replace').read(); dr=[tuple(map(float,x)) for x in re.findall(r'SPEC draft cost '+re.escape(arm_)+r': \d+ drafts, enqueue (\d+) us, wait (\d+) us, read (\d+) us; commit (\d+) us',log)]; dr=[st.mean(c)/1e3 for c in zip(*dr)]
    rep={m:st.mean(x[0] for x in o[m])/1e3 for m in o}; syn={m:meas[m]-W1[m] for m in meas}; k={m:syn[m]/rep[m] for m in rep}
    print(f'\n===== {place}: mean of {tot} draft steps, rows 1..6 in % '+' '.join(f'{100*w[m]:.0f}' for m in w)+f', words per step {sum(x[1] for x in pool)/tot:.2f}')
    print('pass without RAM waits, ms at 1..6 rows: replay '+' '.join(f'{rep[m]:.2f}' for m in w)+' | MEASURED on repeated text '+' '.join(f'{syn[m]:.2f}' for m in w)+' | real text, target minus RAM wait '+' '.join(f'{tar[m]-ram[m]:.2f}' for m in w))
    F=sorted({f for m in o for x in o[m] for f in x[1]}); avg=lambda f:{m:k[m]*st.mean(f(x) for x in o[m])/1e3 for m in o}
    pa={f:avg(lambda x:x[1][f]) for f in F}; ga={f:avg(lambda x:x[2].get(f,0)) for f in F}; al=avg(lambda x:x[3])
    rows=[(f,mx(pa[f]),mx(ga[f])) for f in F]+[('RAM waits (experts not on the cards)',mx(ram),mx(ram)),('real text over repeated text',mx(tar)-mx(ram)-mx(syn),0.),('Engram wait',mx(eng),mx(eng)),('draft model: wait for the cards',dr[1],1.01),('draft: enqueue, read, commit',dr[0]+dr[2]+dr[3],dr[0]+dr[2]+dr[3])]
    rows.append(('other host time',mx(wall)-sum(r[1] for r in rows),0.)); print(f'{"part":42s} ms on the path   gap above the floor, alone')
    for f,a,b in sorted(rows,key=lambda r:-r[2]): print(f'{f:42s} {a:8.2f} {b:12.2f}'+('' if f not in ga else '      by rows '+' '.join(f'{ga[f][m]:.2f}' for m in w)))
    print(f'{"SUM = step":42s} {mx(wall):8.2f}   pass {mx(tar):.2f}, outside {mx(wall)-mx(tar):.2f}; all launches at the floor together save {mx(al):.2f}')

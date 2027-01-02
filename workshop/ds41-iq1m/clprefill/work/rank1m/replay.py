"""replay.py TRACE TEXT : the measured split of the main model's pass, launch by launch, replayed with true dependencies (dag_r3.py of astra2, vj_step_crit.py, both read only) on the stamped steps of the default program.
A step is cut to its pass: from the host mark "verify" to "verify over"; launches put in the queue before "verify" belong to the draft and are left out. Times MEASURED, dependencies READ from the code (dag_r3), floors DERIVED (read.py).
Block and floor of every launch are those of read.py. gap alone = the pass gets shorter by this much when only this block drops to its floor and everything else keeps its time, its order in the queue and what it waits for."""
import sys,io,contextlib,collections,os,statistics as st
import measured
CRIT=open('/srv/dev/projects/ds41-iq1m/clmri/src/tools/vj_step_crit.py').read(); a_='res=res[:max(1,len(res)*3//4)]'; assert CRIT.count(a_)==1; CRIT=CRIT.replace(a_,'pass')   # all steps, not the fastest three quarters
SRC=open('/srv/dev-bulk/builds/ds41-iq1m-astra/r2/work/dag_r3.py').read(); a_="G=runpy.run_path('/srv/dev/projects/ds41-iq1m/clmri/src/tools/vj_step_crit.py')"; assert SRC.count(a_)==1; SRC=SRC.replace(a_,"G={'__name__':'c'}; exec(compile(CRIT,'crit','exec'),G)"); TMP='/dev/shm/clprefill/rank.tsv'
WHO={}   # (card, packet number) -> launch of read.py and its step
def cut(trace,text):   # {rows: file}, order of steps kept
    S,g=measured.load(trace,text); want={}; F={}
    for x in S: want[x['pos'],x['m']]=x
    cur=None; buf=[]; WHO.clear()
    out=collections.defaultdict(list); n=collections.Counter(); order=collections.defaultdict(list)
    def flush(i,b):
        s=next(l for l in b if l[0]=='S')
        if not s[2].startswith(text+'@'): return
        m=int(s[4]); mk=[l for l in b if l[0]=='M']; v=next(int(l[4]) for l in mk if l[3]=='verify'); e=next(int(l[4]) for l in mk if l[3]=='verify over'); k=n[m]; n[m]+=1; order[m].append(want[int(s[3]),m]); o=out[m]
        o.append(f'M\t{k}\t{m}\tbegin\t{v}\n'); o.extend(f'M\t{k}\t{m}\t{l[3]}\t{l[4]}\n' for l in mk if l[3] in('chain_enqueued','host_ready','routed_submitted') and v<=int(l[4])<=e); o.append(f'M\t{k}\t{m}\tend\t{e}\n')
        x=want[int(s[3]),m]; at={r:[j for j in x['J'] if j[0]==r] for r in(0,1,2)}; c=collections.Counter()
        for l in b:
            if l[0] in('P','A') and l[4]!='BARRIER': r=int(l[2]); WHO[r,int(l[3])]=(at[r][c[r]],x,int(l[3])); assert at[r][c[r]][1]==l[4].split('@')[0].replace('vj_ds41_iq1m_','').replace('vj_',''); c[r]+=1
        for l in b:
            if l[0]=='C': o.append('\t'.join(['C',str(k),*l[2:]])+'\n')
            elif l[0]=='P' and l[4]!='BARRIER' and int(l[9])>=v: o.append('\t'.join(['P',str(k),*l[2:]])+'\n')
    for line in open(trace):
        a=line.rstrip('\n').split('\t')
        if cur is not None and a[1]!=cur and buf: flush(cur,buf); buf=[]
        cur=a[1]; buf.append(a)
    if buf: flush(cur,buf)
    return out,order,g
def steps(trace,text):
    out,order,g=cut(trace,text)
    for m in sorted(out):
        open(TMP,'w').writelines(out[m]); sys.argv=['d',TMP,str(m),'0']; d={'__name__':'x','CRIT':CRIT}
        with contextlib.redirect_stdout(io.StringIO()): exec(compile(SRC,'dag','exec'),d)
        os.unlink(TMP); yield m,d,order[m],g
MIX={1:47.6,2:16.5,3:20.3,4:10.6,5:2.9,6:2.0}   # share of the steps by rows, four places of score1m/score1n_stack (RANK-1M.md)
def study(trace,text,only=None):   # {rows: (steps, {name: mean us})}
    R={}
    for m,d,X,g in steps(trace,text):
        if only and m not in only: continue
        acc=collections.defaultdict(list)
        for q in d['res']:
            N,dep,pure,role,Q,T,first,ht,by=d['build'](q); yes=lambda q,i:True; run=lambda p,D=dep:d['span'](N,D,p,Q,first,yes)[0]+ht; base=run(pure); info={k:WHO[k.r,k.i] for k in N}; x=info[N[0]][1]; ex=EX_(g)
            nl=collections.Counter((k.r,info[k][0][3],info[k][0][2]) for k in N); blk={k:info[k][0][2] for k in N}
            def flo(k,v):
                j=info[k][0]
                if j[1]=='p2p_wait_m6': return min(v,3.1)
                return g['floor'](j[1],j[2],m,j[3],v,x['B'][k.r,'q8']/j[7] if j[2]=='front q_a+KV' else nl[k.r,j[3],j[2]],ex,j[6] if k.r==0 or j[6]!='y' else 'o')
            f={k:min(v,flo(k,v)) for k,v in pure.items()}; A=lambda n,v:acc[n].append(v); A('T',T); A('replay',base); put=lambda sel,val:base-run({k:val(k,v) if sel(k) else v for k,v in pure.items()})
            for b in set(blk.values()):
                on=lambda k:blk[k]==b
                A('gap|'+b,put(on,lambda k,v:f[k])); A('card0|'+b,put(lambda k:on(k) and k.r==0,lambda k,v:f[k])); A('start|'+b,put(on,lambda k,v:max(0.,f[k]-3.1))); A('zero|'+b,put(on,lambda k,v:0.))
                w=collections.defaultdict(list); [w[k.layer,k.r].append(k) for k in N if on(k) and blk[k] in('routed gate/up','routed Down')]; p=dict(pure)
                for l in {l for l,_ in w}:
                    s_=[sum(pure[k] for k in w[l,r]) for r in(0,1,2)]
                    for r in(0,1,2):
                        for k in w[l,r]: p[k]=pure[k]*(sum(s_)/3)/s_[r] if s_[r] else pure[k]
                if w: A('even|'+b,base-run(p))
                A('n|'+b,sum(on(k) and k.r==0 for k in N)); A('own|'+b,sum(pure[k] for k in N if on(k) and k.r==0)); A('hid|'+b,sum(k.e-k.s-pure[k] for k in N if on(k) and k.r==0))
            A('gap|EVERYTHING',base-run(f)); D={k:[(p,0. if g_>0 else g_) for p,g_ in v] for k,v in dep.items()}; D=collections.defaultdict(list,D); A('zero|host between router and routed launch',base-run(pure,D))
            c0=collections.defaultdict(list); [c0[k.layer].append(k) for k in sorted((k for k in N if k.r==0),key=lambda k:k.i)]; tag={}
            for l,ks in c0.items():
                sm=[k for k in ks if k.n=='state_mix_m6']; py=[k for k in ks if k.n in('post_y_m6','post_hc_m6')]
                csa=next((k.i for k in ks if k.n.startswith('csa_') and 'union' not in k.n),0)
                for k in ks:
                    if blk[k].startswith('posts'): tag[k]=k.n+(' before the attention core' if k.i<csa else ' behind it, first' if k.n.startswith('state_mix') and k is next((z for z in sm if z.i>csa),0) else ' behind it, later' if k.n.startswith('state_mix') else ' behind it')
            for t in set(tag.values()): z=[k for k in tag if tag[k]==t]; A('post floor|'+t,put(lambda k:tag.get(k)==t,lambda k,v:f[k])); A('post zero|'+t,put(lambda k:tag.get(k)==t,lambda k,v:0.)); A('post own|'+t,sum(pure[k] for k in z)); A('post hid|'+t,sum(k.e-k.s-pure[k] for k in z)); A('post n|'+t,len(z))
            for t in {(blk[k],k.n) for k in N if blk[k] in FIVE}: A('kern|%s|%s'%t,put(lambda k:(blk[k],k.n)==t,lambda k,v:f[k]))
        R[m]=(len(d['res']),{k:sum(v)/len(d['res']) for k,v in acc.items()})
    return R
FIVE=('routed gate/up','posts, state mix, prepare','attention matrices','routed Down','index')
def EX_(g):
    import csv
    if 'EXD' not in g: g['EXD']={int(r['layer']):r for r in csv.DictReader(open(g['EX']))}
    return g['EXD']
if __name__=='__main__':
    import json; TR=sys.argv[1]; R=study(TR,'pn1m'); R.pop(4,None); R.update({m:v for m,v in study(TR,'p1m').items() if m>=4}); json.dump(R,open(os.path.dirname(os.path.abspath(__file__))+'/replay.json','w'))
    print('rows: steps, pass MEASURED, replay (ms); rows 1 to 3 from pn1m (passed its rule), 4 to 6 from p1m (few steps, see the second column)'); [print('  ',m,R[m][0],'%.2f %.2f'%(R[m][1]['T']/1e3,R[m][1]['replay']/1e3)) for m in sorted(R)]
    W=sum(MIX.values()); mean=lambda k:sum(MIX[m]*R[m][1].get(k,0) for m in R)/W/1e3; mid=lambda k:(16.5*R[2][1].get(k,0)+20.3*R[3][1].get(k,0))/36.8/1e3
    print('\nms a step, mix of 1 to 6 rows: launches on card 0 | their pure time | waiting inside them | GAP ALONE all cards | card 0 only | after 0.641 | launch start too | block gone | three cards even | gap by rows 1..6')
    for b in sorted({k[4:] for k in R[2][1] if k.startswith('gap|')},key=lambda b:-mean('gap|'+b)): print(f"  {b:28s} {mean('n|'+b)*1e3:6.1f} "+' '.join(f"{v:6.2f}" for v in(mean('own|'+b),mean('hid|'+b),mean('gap|'+b),mean('card0|'+b),.641*mean('gap|'+b),mean('start|'+b),mean('zero|'+b),mean('even|'+b)))+'   '+' '.join(f"{R[m][1].get('gap|'+b,0)/1e3:.2f}" for m in sorted(R)))
    print('  host between router and routed launch gone: %.2f'%mean('zero|host between router and routed launch'))
    print('\nposts one by one: launches | pure time | waiting inside | gap alone | gone')
    for t in sorted({k.split('|')[1] for m in R for k in R[m][1] if k.startswith('post n|')},key=lambda t:-mean('post floor|'+t)): print(f"  {t:48s} {mean('post n|'+t)*1e3:6.1f} "+' '.join(f"{mean(p+t):6.2f}" for p in('post own|','post hid|','post floor|','post zero|')))
    print('\nkernels of the first five, gap alone, mix | 2 and 3 rows of pn1m')
    for k in sorted({k for m in R for k in R[m][1] if k.startswith('kern|')},key=lambda k:-mean(k))[:32]: print(f"  {k[5:]:60s} {mean(k):6.2f} | {mid(k):6.2f}")

"""look.py LOG TRACE | --test : why does the host see card 1's flag late? Lines "SPEC LOOK" (VJ_SPEC_LOOK=1) against the stamped steps. Rule fixed on 26 Dec BEFORE the run (coordinator):
 late wait = stamped step, flag seen more than 100 us behind the end of card 1's signal launch (as in late.py).
 STOOD   the largest gap without a look in the wait of that layer covers at least half the lateness (the part of it behind the end of the signal): the host thread stood still.
 WRITE   no gap above 100 us in that wait, lateness above 200 us, looks of the step at a normal pace (ns a look <= 2 x median), and the counter covers the waits of the step: the host looked on, the flag came late.
 UNCLEAR anything else.
 Verdict by lost time over all stamped passes: at least half STOOD -> THE HOST THREAD STANDS STILL; at least half WRITE -> THE WRITE COMES LATE; else OPEN. Under 20 late waits: OPEN, it did not happen in this run.
 CHANGED on 26 Dec, still before the run (clctx, AUDIT-LOOK.md): a gap counts from the mark chain_enqueued to the mark host_ready (program), so a stop before the first look is one; only its part behind the signal counts, before the whole gap did;
 WRITE wants the time of the counter within 100 us of the marks of the step (an older build that opens late fails this); a tie is OPEN. A single load that hangs on the bus looks like a standing host: the counter cannot tell the two apart.
 GRID, also fixed before the run (coordinator): do the late waits start on the 144 Hz grid seen in steptrace1? Start = end of card 1's signal, period 6.9445 ms, NOT searched again. Phase agreement = length of the mean phase vector. >= 0.8 with >= 20 late waits CONFIRMED, < 0.5 REFUTED, else OPEN.
 Taken text by text (each with >= 20 late waits), then the mean weighted by waits: minutes lie between the texts, and an error of the period in its last digit would turn the phase between them. No text with 20: OPEN. The value over both texts at once is told.
 PROCESSOR, told: at each late wait the processor of the host thread against the one on which the graphics card's interrupt rose in that step (same, sibling = other thread of the core, other, none came), beside the same count over all other waits.
 Told beside it, decides nothing: DISPLACED if run-queue wait or forced switches carry half the lost time; interrupts of the own processor and of the graphics card in late and other steps; gaps in the unstamped passes."""
import sys,re,importlib.util,statistics as st,bisect,collections,cmath,math,random
PERIOD=6.9445e6 # ns
D='/srv/dev/projects/ds41-iq1m/clprefill/work/steptrace/'
def reader(): sp=importlib.util.spec_from_file_location('read',D+'read.py'); R=importlib.util.module_from_spec(sp); sp.loader.exec_module(R); return R
def late(x):   # [(lateness us, layer, end of the signal ns, host_ready ns)] and number of waits with a signal found
    M=x['M']; g0,h0,g1,h1=x['C'][1]; f=(h1-h0)/(g1-g0); one=x['m']==1; E=sorted(h0+(k[6]-g0)*f for k in x['K'][1] if (k[1].startswith('bf16_row1_pub') if one else (k[1]=='gtt_pub_m6' and k[2]==256))); o=[]; ce=None; l=-1; n=0
    for a,t in M:
        if a=='chain_enqueued': ce=t; l+=1
        if a=='host_ready':
            i=bisect.bisect_right(E,t+8000)-1
            if i>=0 and E[i]>ce-8000: n+=1; o+=[((t-E[i])/1e3,l,E[i],t)]*(t-E[i]>1e5)
    return o,n
LK=re.compile(r'SPEC LOOK (\S+) (\S+) s=(\d+) waits=(\d+) lost=(\d+) wait_us=(\d+) looks=(\d+) ns_a_look=(\d+) gap_us=([\d.]+)\((-?\d+),(-?\d+)\) cpu=(-?\d+) moved=(\d+) gaps_ms=([\d.]+) voluntary=(\d+) forced=(\d+) minflt=(\d+) majflt=(\d+) over100=(-|\[[^\]]*\]) cpus=(\S+) irq=(\S+) screen=(-?\d+)@(-?\d+)')
def parse(lines):   # passes in order: [arm, text, {step: dict}], with run_delay from the SPEC STEP lines
    P=[]; q={}
    for l in lines:
        if l.startswith('SPEC STEP '):
            m=re.match(r'SPEC STEP (\S+) (\S+) s=(\d+) rows=(\d+) keep=(\d+) wall=([\d.]+)ms.*run_delay=(-?\d+)us',l)
            if m:
                if m[3]=='1': q={}
                q[int(m[3])]=(int(m[4]),float(m[6]),int(m[7]))
        m=LK.match(l)
        if not m: continue
        if m[3]=='1': P.append((m[1],m[2],{}))
        g={int(a):(float(b),w,int(e)) for a,b,_,w,e in (w.split(':') for w in m[19].strip('[]').split())} if m[19]!='-' else {}; at=[int(z.split(':')[1]) for z in m[20].split(',') for _ in range(int(z.split(':')[0].split('-')[0]),int(z.split(':')[0].split('-')[1])+1)] if m[20]!='-' else []; s=int(m[3]); P[-1][2][s]=dict(waits=int(m[4]),wait=int(m[6]),at=at,to=int(m[23]),lost=int(m[5]),pace=int(m[8]),gap=float(m[9]),cpu=int(m[12]),moved=int(m[13]),gaps=float(m[14]),forced=int(m[16]),flt=int(m[17])+int(m[18]),over=g,irq=m[21],screen=int(m[22]),rows=q[s][0],wall=q[s][1],delay=q[s][2])
    return P
def stood(g,sig,t): return max(0.,(min(g[2],t)-max(g[2]-g[0]*1e3,sig))/1e3) if g else 0.   # us of the gap between the end of the signal and the mark host_ready
def judge(W,pace):   # W: [(lateness us, largest gap us or 0, its part behind the signal us, ns a look, us of the waits of the step the counter did not see)]; pace: median ns a look
    c=collections.Counter(); k=collections.Counter()
    for lt,g,b,p,un in W: q='STOOD' if b>=lt/2 and b>0 else 'WRITE' if not g and lt>200 and p<=2*pace and abs(un)<=100 else 'UNCLEAR'; c[q]+=lt; k[q]+=1
    t=sum(c.values()); v='OPEN, it did not happen in this run' if len(W)<20 else 'OPEN, a tie' if c['STOOD']==c['WRITE']>0 else STILL if c['STOOD']>=t/2 else 'THE WRITE COMES LATE' if c['WRITE']>=t/2 else 'OPEN'; return v,c,k
STILL='THE HOST THREAD STANDS STILL (or one load hangs on the bus: the counter cannot tell)'
def agree(T): return abs(sum(cmath.exp(2j*math.pi*((t-T[0])%PERIOD)/PERIOD) for t in T))/len(T) if T else 0.
def grid(Q):   # Q: {text: [start ns]}
    U=[T for T in Q.values() if len(T)>=20]; n=sum(map(len,U)); a=sum(len(T)*agree(T) for T in U)/n if n else 0.; return 'OPEN, too few late waits' if not n else 'CONFIRMED' if a>=.8 else 'REFUTED' if a<.5 else 'OPEN',a,n
def pair(host,irq): return 'none came' if irq<0 else 'same' if host==irq else 'sibling' if abs(host-irq)==12 else 'other'   # 12 cores, thread n and n+12
def main(log,trace):
    R=reader(); S=list(R.load(open(trace).read().splitlines(),R.fields())[0].values()); P=parse(open(log,errors='replace').read().splitlines()); W=[]; A=[]; Q=collections.defaultdict(list); H=collections.defaultdict(list); near=[collections.Counter(),collections.Counter()]
    if not any(p[2] for p in P): print('VERDICT: OPEN, the log has no SPEC LOOK lines'); return
    pace=st.median(s['pace'] for p in P for s in p[2].values() if s['pace'])
    for arm,text,s in P:
        bad=[k for k,v in s.items() if v['waits']!=40 or v['lost']]
        if bad: print(f'{text} {arm}: {len(bad)} steps do not have 40 waits: NOT USED'); continue
        v=list(s.values()); print(f"{text:15s} {arm:28s} {len(v):4d} steps: gaps above 100 us {sum(len(x['over']) for x in v):4d}, {sum(x['gaps'] for x in v):7.1f} ms, in {sum(bool(x['over']) for x in v)} steps; run-queue wait {sum(max(0,x['delay']) for x in v)/1e3:.1f} ms, forced {sum(x['forced'] for x in v)}, page faults {sum(x['flt'] for x in v)}; graphics card interrupts {sum(max(0,x['screen']) for x in v)}; processors {dict(collections.Counter(x['cpu'] for x in v).most_common(5))}, ns a look {st.median(x['pace'] for x in v):.0f}")
        H[text]+=[g[2]-g[0]*1e3 for x in v for g in x['over'].values() if '-trace' not in arm]
        if '-trace' not in arm: continue
        X=[x for x in S if x['text']==text]
        if len(X)!=len(v) or any(x['m']!=y['rows'] or abs(x['wall']/1e3-y['wall'])>.02 for x,y in zip(X,v)): print('   trace and log do not fit step by step: NOT USED'); continue
        for x,y in zip(X,v):
            o,n=late(x); A.append((o,y)); M=x['M']; un=(sum(t for a,t in M if a=='host_ready')-sum(t for a,t in M if a=='chain_enqueued'))/1e3-y['wait']; hit={l for _,l,_,_ in o}
            for lt,l,sig,t in o:
                g=y['over'].get(l); b=stood(g,sig,t); W.append((lt,g[0] if g else 0,b,y['pace'],un)); Q[text].append(sig)
                print(f"   late wait {text} step {x['pos']} layer {l}: {lt:.0f} us, gap {f'{g[0]:.0f} us ({g[1]}), {b:.0f} behind the signal' if g else 'none above 100 us'}; host on {y['at'][l]}, graphics card interrupt on {y['to']}: {pair(y['at'][l],y['to'])}")
            for l,h in enumerate(y['at']): near[l not in hit][pair(h,y['to'])]+=1
    v,c,k=judge(W,pace); t=sum(c.values()); print(f"late waits {len(W)}, lost {t/1e3:.1f} ms: "+', '.join(f'{a} {q/1e3:.1f} ms in {k[a]} waits' for a,q in c.items()))
    L=[y for o,y in A if o]; N=[y for o,y in A if not o]
    if L and t: print(f"   late steps {len(L)}: run-queue wait {sum(max(0,y['delay']) for y in L)/1e3:.1f} ms, forced {sum(y['forced'] for y in L)} -> host displaced: {'yes' if sum(max(0,y['delay']) for y in L)>=t/2 or sum(y['forced']>0 for y in L)>=len(L)/2 else 'no'}")
    for nm,Y in(('late',L),('other',N)):
        if Y:
            i=collections.Counter()
            for y in Y:
                for z in y['irq'].split(','):
                    if '+' in z: a,b=z.rsplit('+',1); i[a]+=int(b)
            print(f"   {nm} steps {len(Y)}: graphics card interrupts a step {sum(max(0,y['screen']) for y in Y)/len(Y):.2f}; on the own processor a step "+', '.join(f'{a} {b/len(Y):.2f}' for a,b in i.most_common(6)))
    for nm,q in zip(('late','other'),near):
        if q: print(f'   processor of the host against the graphics card interrupt, {nm} waits {sum(q.values())}: '+', '.join(f'{a} {b} ({100*b/sum(q.values()):.0f} %)' for a,b in q.most_common()))
    print('VERDICT:',v); w,a,n=grid(Q); print(f'GRID 144 Hz: {w}; phase agreement {a:.3f} over {n} late waits in texts with 20 or more ('+', '.join(f'{x} {len(T)}: {agree(T):.3f}' for x,T in Q.items())+f'), all at once {agree([t for T in Q.values() for t in T]):.3f}; told: starts of the gaps in the passes without stamps '+(', '.join(f'{x} {len(T)}: {agree(T):.3f}' for x,T in H.items() if T) or 'none')); return v,w
def test():
    J=lambda W:judge(W,50)[0]; w=lambda lt,g,b,p=50,un=0:(lt,g,b,p,un)
    assert J([w(800,750,750)]*30)==STILL and J([w(800,0,0)]*30)=='THE WRITE COMES LATE' and J([w(800,300,300)]*30)=='OPEN' and J([w(800,0,0,200)]*30)=='OPEN' and J([w(150,0,0)]*30)=='OPEN'
    assert J([w(800,750,750)]*19).startswith('OPEN, it') and J([])[:4]=='OPEN' and J([w(800,750,750)]*15+[w(800,0,0)]*14)==STILL and J([w(800,400,400)]*30)==STILL and J([w(800,750,750)]*15+[w(800,0,0)]*15)=='OPEN, a tie'
    assert J([w(800,750,0)]*30)=='OPEN','a gap that ended before the signal'
    assert J([w(800,0,0,50,800)]*30)=='OPEN','30 waits of 800 us without a gap that the counter did not see (stop before the first look, build look1)'
    S=1000000; assert stood((800.,'b',S+800000),S,S+800000)==800 and stood((500.,'m',S-1000),S,S+800000)==0 and stood((500.,'m',S+100000),S,S+800000)==100 and stood(None,S,S+1)==0
    l=['SPEC STEP a-trace t@1 s=1 rows=2 keep=1 wall=20.00ms target=1ms at=x run_delay=7us forced=0','SPEC LOOK a-trace t@1 s=1 waits=40 lost=0 wait_us=9000 looks=100000 ns_a_look=90 gap_us=812.4(7,15) cpu=15 moved=2 gaps_ms=1.300 voluntary=0 forced=1 minflt=0 majflt=0 over100=[7:812:15:b:123456 9:488:15:m:223456] cpus=0-7:15,8-39:3 irq=138/nvidia+3,LOC+20 screen=3@15']
    p=parse(l)[0][2][1]; assert p['over']=={7:(812.,'b',123456),9:(488.,'m',223456)} and p['delay']==7 and p['screen']==3 and p['to']==15 and p['rows']==2 and p['cpu']==15 and p['wait']==9000 and len(p['at'])==40 and p['at'][7:9]==[15,3],p
    assert parse([l[0],l[1].replace('[7:812:15:b:123456 9:488:15:m:223456]','-').replace('138/nvidia+3,LOC+20 screen=3@15','- screen=-1@-1')])[0][2][1]['over']=={}
    assert [pair(3,15),pair(15,15),pair(4,15),pair(4,-1)]==['sibling','same','other','none came']
    r=random.Random(1); on=lambda n,j,o=0:[int(o+PERIOD*r.randrange(400)+r.gauss(0,j)) for _ in range(n)]; un=lambda n:[r.randrange(int(3e9)) for _ in range(n)]
    assert grid({'a':on(40,2e5),'b':on(30,2e5,3e6)})[0]=='CONFIRMED' and grid({'a':on(19,2e5),'b':on(19,2e5)})[0].startswith('OPEN') and grid({})[0].startswith('OPEN') and all(grid({'a':un(20),'b':un(40)})[0]=='REFUTED' for _ in range(200)) and grid({'a':on(4000,1.12e6)})[0]=='OPEN'
    assert grid({'a':[int(7.1e6*k) for k in range(60)]})[0]=='REFUTED','another period'
    R=reader(); T='/srv/dev-bulk/builds/ds41-iq1m-clprefill/steptrace/steptrace1.tsv'; X=[x for x in R.load(open(T).read().splitlines(),R.fields())[0].values()]; o=[late(x)[0] for x in X]; assert sum(map(len,o))==145 and all(0<=k[1]<40 for q in o for k in q),sum(map(len,o))
    Q=collections.defaultdict(list); [Q[x['text']].append(k[2]) for x,q in zip(X,o) for k in q]; g=grid(Q)
    import tempfile,os,io,contextlib   # the whole program on the real trace with made look lines: a gap over every late wait, none, none seen by a counter that opens late
    def whole(kind):
        L=[]; n=collections.Counter()
        for x,q in zip(X,o):
            n[x['text']]+=1; M=x['M']; w=(sum(t for a,t in M if a=='host_ready')-sum(t for a,t in M if a=='chain_enqueued'))/1e3; late_=sum(k[0] for k in q); G=[f'{l}:{lt:.0f}:3:m:{t-1000}' for lt,l,sig,t in q] if kind=='gap' else []
            L+=[f"SPEC STEP d-trace {x['text']} s={n[x['text']]} rows={x['m']} keep={x['keep']} wall={x['wall']/1e3:.2f}ms target=1ms at=x run_delay=0us forced=0",f"SPEC LOOK d-trace {x['text']} s={n[x['text']]} waits=40 lost=0 wait_us={w-(late_ if kind=='unseen' else 0):.0f} looks=100000 ns_a_look=90 gap_us=1.0(7,3) cpu=3 moved=0 gaps_ms=0.000 voluntary=0 forced=0 minflt=0 majflt=0 over100={'['+' '.join(G)+']' if G else '-'} cpus=0-39:3 irq=- screen=2@{15 if q else 14}"]
        f=tempfile.NamedTemporaryFile('w',dir='/dev/shm',suffix='.log',delete=False); f.write('\n'.join(L)); f.close(); b=io.StringIO()
        try:
            with contextlib.redirect_stdout(b): z=main(f.name,T)
        finally: os.unlink(f.name)
        return z,b.getvalue()
    z,b=whole('gap'); assert z==(STILL,'CONFIRMED') and 'late waits 145: sibling 145' in b and b.count('late wait pn1m')==145,(z,b[-900:])
    z,b=whole('none'); assert z==('THE WRITE COMES LATE','CONFIRMED'),(z,b[-900:])
    z,b=whole('unseen'); assert z==('OPEN','CONFIRMED'),(z,b[-900:])
    print('look.py: own test PASS (rule, line of the program, 145 late waits of steptrace1 found again); on steptrace1, which the grid was found on, the grid rule gives',g[0],'%.3f over %d'%g[1:],{k:(len(v),round(agree(v),3)) for k,v in Q.items()},'all at once %.3f'%agree([t for v in Q.values() for t in v]))
if __name__=='__main__': test() if sys.argv[1:]==['--test'] else main(*sys.argv[1:3])

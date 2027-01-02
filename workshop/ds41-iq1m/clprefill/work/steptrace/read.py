"""read.py LOG TRACE | --test : trace of whole drafted steps (tools/iq_step_trace.hpp). Where every instant of a stamped step goes, and which block is furthest above its floor in steps of 2 to 4 rows.
Every instant of the clocked part of a step belongs to exactly one block: the launch card 0 is running; if that is a wait for a peer, the launch of the other cards that ends last; if card 0 has nothing, the same;
if no card works, a RAM copy under way; else the host. So the parts add up to the step by construction, and what is tested is whether the stamped step is the real one.
RULE, fixed on 26 Dec before any run: per text, over the steps that pass 1 (drafts, no stamps) and pass 2 (stamps) have in common (same position, rows, kept words): at least 80 % of the steps of pass 2 are common,
and the sum of the parts is within 3 % of the clocked time of pass 1 on them. Pass 3 (no stamps) only shows the drift. Each text is judged alone: a cut or faulty text is not read, the other one is.
THE RANKING COMES FROM pn1m ALONE (coordinator, 26 Dec, before the run). p1m is told with its numbers and only counts as confirmation if it passes the same limits itself. If pn1m fails, there is no ranking.
Launches: packet numbers of a card and step without a gap; none starts before it was put in the queue or ends behind the end mark (2 us), which catches a shifted card clock. UNSEEN inside a step: a launch missing at the very edge of a window (its first or last packet); it is only told as a jump of the numbers between two steps.
GAP here = charged time x (1 - floor / duration) of each launch, mean per step of 2 to 4 rows. The gap of RANK-1M is another one: the saving in a replay with dependencies when only this part drops to its floor. Do not compare the numbers.
Floors DERIVED as in RANK-1M (stepsplit.py): matrices once at 842 GB/s or one FMA per weight and row, 3.1 us a launch, attention core 4.9 us a row, the post that sends y 2.99 us a row; zero for RAM, host and waits.
CHANGED AFTER THE RUN steptrace1 (26 Dec 16:56), before its ranking was looked at. Only the check of the host marks: the reader wanted 40 marks routed_submitted, the run has 38, and both texts were refused at their first step.
 Why 38 is right: the program sets this mark only where it pushes the partial sums without waiting (flow_m6_ffn_finish_push_async). Before an Engram layer (1 and 14) it pushes card by card and waits for them (flow_m6_ffn_finish_push, no mark),
 unless the switch `engram` is on (prefill_engine.hpp: `!next_engram || engram_ahead`). The default has it off, so layers 0 and 13 never have the mark. The older traces had it on: 40. No launch is missing: packet numbers without a gap, 40 layers with gate/up, Down and push on every card in all 237 steps.
 New: the marks are wanted layer by layer, 40 x chain_enqueued, host_ready, routed_submitted, the last one missing exactly at layers 0 and 13 (NOMARK); before, only their number was counted. New and stricter: every layer on every card needs gate/up, Down and a push.
 The form 32/32/24 is no longer accepted (index layers outside the chain, before kLongChain; the note here said the opposite).
 SECOND CHANGE AFTER THE RUN, also before any ranking: with the marks repaired both texts were refused again (NOT READ, no numbers printed): 123 attention matrices on card 0 in a one-row step. The rule "dense launch of 400,000 items or more = output matrix / Engram" only fits 2 to 6 rows (689,664 and 409,600).
 With 1 row the same three launches run as dense_q5k_row1_f32 with 288,000 items (output matrix: right before argmax_m6 in all steps) and 30,720 (Engram: behind layers 0 and 13, two a step on every card). flow_m6.hpp q5k_row1_shape. New: these two sizes of this kernel are "router, head, Engram, other" (ROW1). 46,080 stays shared Down.
 The test hid it: it gave these launches of the real lists 409,600 made-up items. It now uses the real sizes. The floor of this block does not hold the bytes of the output matrix, for any row count, as before the run: its gap is too large. Not changed.
 THIRD CHANGE, 26 Dec, before the run of look.sh (clctx, AUDIT-LOOK.md): a step whose end was stamped too late moves as a whole and no check saw it. New: the clock of a step with a draft starts at its mark "draft begin" (steptrace1: 0.2 to 11 us behind it in 232 of 232 steps), without a draft 89 to 111 us before "verify" (5 steps).
 More than 50 us beside "draft begin", or not 0 to 500 us before "verify" (START): told; in more than 2 % of the steps the text is refused, as with lost steps. 80 %, 3 %, TOL unchanged.
 Known before the first two changes: number and order of the marks, names and numbers of the launches, and from the log the mean target times per width (line SPEC DIAG, seen while the switches were read). NOT looked at: any time in the trace, any block, the 80 % and the 3 %. Limits, TOL and "ranking from pn1m alone" are as before the run."""
import sys,re,csv,json,collections,statistics as st
P='/srv/dev/projects/ds41-iq1m/'; SRC='/srv/dev-bulk/builds/ds41-iq1m-clprefill/st-trace/tools/iq_step_trace.hpp'; EX=P+'mri/mri_experts.csv'; LISTS=P+'clprefill/work/steptrace/lists.json'; RANK='pn1m'
BW=842e3; FMA=3840*1.725*1e3; NEXP={1:6,2:10.3,3:14.1,4:17.6,5:20.8,6:23.9}
MB={'q_b':1153.4,'o':1038.1,'gu_sh':648.8,'dn_sh':324.4,'q8':389.9}; WT={'q_b':1280*32768,'o':(4096*8192+8192*5120)//2,'gu_sh':2*5120*2304,'dn_sh':2304*5120,'q8':5120*1792}
class Bad(Exception): pass
def bad(c,w):
    if c: raise Bad(w)
def fields():   # number of columns of the S and R lines, counted in the program text
    s=open(SRC).read(); o={}
    for t in 'SR':
        m=re.findall(r'"('+t+r'\\t[^"]*)\\n"',s); bad(len(m)!=1,f'{len(m)} formats of {t} lines in the program text'); o[t]=m[0].count('\\t')+1
    return o
def load(lines,F):   # steps by number; a fault in the lines of a step is kept with the step ('bad'). Steps without an S line (lost inside the dump, or the program was killed) come back by number
    S={}; new=lambda:dict(M=[],C={},K=[[],[],[]],R=[],N=collections.defaultdict(list),bad=None); cur=collections.defaultdict(new); L=lines if isinstance(lines,list) else list(lines)
    for z,l in enumerate(L):
        a=l.rstrip('\n').split('\t'); t=a[0]
        try:
            i=int(a[1])
            if i in S: S[i]['bad']=f'step {i}: lines behind its S line'; continue
            c=cur[i]
            if t=='M': c['M'].append((a[3],int(a[4])))
            elif t=='C': c['C'][int(a[2])]=tuple(map(int,a[3:7])); bad(len(a)!=7,'C line')
            elif t in('P','A'):
                c['N'][t,int(a[2])].append(int(a[3]))
                if a[4]!='BARRIER': c['K'][int(a[2])].append((t,a[4].split('@')[0].replace('vj_ds41_iq1m_','').replace('vj_',''),int(a[5]),int(a[6]),int(a[9]),int(a[10]),int(a[11])))
            elif t=='R': bad(len(a)!=F['R'],f'R line with {len(a)} columns'); c['R'].append((int(a[2]),int(a[3]),int(a[4]),int(a[5]),a[6],*map(int,a[7:12])))
            elif t=='S': bad(len(a)!=F['S'],f'S line with {len(a)} columns'); S[i]=dict(text=a[2],pos=int(a[3]),m=int(a[4]),keep=int(a[5]),dr=int(a[6]),wall=float(a[7]),tar=float(a[8]),eng=float(a[9]),rw=float(a[10]),nr=int(a[11]),lost=int(a[12]),b=int(a[13]),o=int(a[14]),**c); del cur[i]
            else: raise ValueError
        except (ValueError,IndexError,Bad) as e:
            if z==len(L)-1: continue   # the file ends inside a line: the program was killed while it wrote
            bad(len(a)<2 or not a[1].isdigit() or t not in('M','C','P','A','R','S'),'unknown line '+l[:40]); cur[int(a[1])]['bad']=f'step {a[1]}: {t} line not understood: {e}'
    bad(not S,'no step in the trace'); return S,cur
DR=('dspark_','ds41_dspark_')
ROW1=(30720,288000)
def kind(n,gx,st_):   # block of a launch; st_: what the card has seen of this layer
    if n.startswith('dspark_'): return 'draft: body'
    if n.startswith('ds41_dspark_'): return 'draft: head'
    if st_.get('draft'): return 'draft: copies'
    if n.startswith(('gu_','lut_gu','down_','lut_down')): st_['a']=0   # the next dense launch belongs to the next layer
    if n.startswith(('gu_','lut_gu')): return 'routed gate/up'
    if n.startswith(('down_','lut_down')): return 'routed Down'
    if n.startswith(('dense_q8_0','mixpair_qa')): st_['a']=0; return 'front q_a+KV'
    if n.startswith(('dense_q5k_gu','mixpair_gu')) or (n.startswith('dense_q5k') and '_h_' in n and '_p8_' not in n): st_['a']=3; return 'shared expert'
    if n.startswith(('dense_','mixpair')):
        if gx>=400000 or (n=='dense_q5k_row1_f32' and gx in ROW1): return 'router, head, Engram, other'
        if st_.get('a')==3: return 'shared expert'
        return 'attention matrices'
    if n.startswith('csa_'): st_['a']=1 if 'union' not in n else st_.get('a',0); return 'attention core' if 'union' not in n else 'index'
    if n.startswith(('wave_score','radix','cut_','idx_','long_sel','gather','union_order','hist','digit','emit','count')): return 'index'
    if n in('kfd_memcpy_u32','p2p_pub_m6','gtt_pub_m6','p2p_wait_m6','gtt_pub','peer_post','compact'): return 'copies, pushes, waits'
    if n.startswith(('state_mix','post_','state_prepare','state_post','prepare','collapse','hc_')): return 'posts, state mix, prepare'
    if n.startswith(('bf16','compress','state_router','engram','flow_begin','argmax','act_quant','cvt_')): return 'router, head, Engram, other'
    raise Bad('unknown kernel '+n)
def floor(n,b,m,layer,d,nl,ex,mat):
    if b=='routed gate/up' or b=='routed Down':
        g=b=='routed gate/up'; by=float(ex[layer]['gate_up_MB_a_card' if g else 'down_MB_a_card'])*1e6/BW*NEXP[m]/6; f=6*m*5120*2304*(2 if g else 1)/3/FMA; return min(d,max(by,f)/nl+3.1)
    o={'attention matrices':mat,'front q_a+KV':'q8','shared expert':'gu_sh' if 'gu' in n or '_h_' in n else 'dn_sh'}.get(b)
    if o: s=nl if o=='q8' else 3 if 'oaob' not in n else 1.5; return min(d,max(MB[o]/40/s*1e6/BW,WT[o]*m/s/FMA)+3.1)   # q8: nl = q_a+KV of a layer over the part of this launch; oaob: o_a and o_b in one launch
    if b.startswith('draft'): return d   # its floor is not derived: no gap is claimed, the time is shown
    f=3.1+(4.9*m if b=='attention core' else 2.99*m if mat=='y' else 7. if n.startswith('wave_score') else m if n=='p2p_pub_m6' else 4.7 if n.startswith('bf16') else 0.)
    return 0. if n=='p2p_wait_m6' else min(d,f)
WAIT=('p2p_wait_m6',); NOMARK=(0,13); CH=('chain_enqueued','host_ready','routed_submitted')
def chain(nomark): return [c for l in range(40) for c in CH if c!=CH[2] or l not in nomark]
TOL=(100000,5000,5000) # ns per card: card 0 is off by up to 38 us in older real traces, 51 us at worst in drafttrace1, cards 1 and 2 by 3 us (clctx, AUDIT-STEPTRACE2.md); set before any run
START=(50000,0,500000) # ns: largest distance of the clock start from 'draft begin'; least and largest distance to 'verify' in a step without a draft
def start(x):   # does the clock of the step start where the program starts it?
    t0=x['o']-x['wall']*1e3; t=dict(x['M']); return abs(t['draft begin']-t0)<=START[0] if x['dr'] else START[1]<=t['verify']-t0<=START[2]
def step(x,ex,nomark=NOMARK):   # nomark: layers without routed_submitted; None (old.py only): older programs, not asked
    bad(x['bad'],x['bad'])
    i=f"step at {x['pos']}"; M=x['M']; L=[a for a,_ in M]; bad(L[:1]!=['begin'] or L[-1:]!=['end'] or L.count('verify')!=1 or L.count('verify over')!=1,i+': host marks '+','.join(L[:4])); bad(any(b[1]<a[1] for a,b in zip(M,M[1:])),i+': marks out of order')
    if x['dr']: bad([a for a in L if a in('draft begin','enqueued','cards over','draft read')]!=['draft begin','enqueued','cards over','draft read'],i+': draft marks')
    got=[a for a in L if a in CH]; bad(nomark is not None and got!=chain(nomark),f'{i}: marks of the chains {tuple(got.count(a) for a in CH)}, not layer by layer as the program sets them')
    bad(sorted(x['C'])!=[0,1,2],i+': clocks of the cards'); bad(x['nr']!=len(x['R']) or x['lost'],f"{i}: {len(x['R'])} RAM lines, the program counted {x['nr']}, {x['lost']} lost")
    t0,t1=x['o']-x['wall']*1e3,x['o']; bad(t0<x['b']-2e4,i+': clock begins before the window'); t=dict((a,b) for a,b in M if a not in('chain_enqueued','host_ready','routed_submitted'))
    J=[]; x['room']={}; x['B']={}
    for (tag,r),v in x['N'].items(): bad(any(q!=p+1 for p,q in zip(v,v[1:])),f'{i}: packet numbers of card {r} have a gap')
    for r in(0,1,2):
        g0,h0,g1,h1=x['C'][r]; bad(g1<=g0 or h1<=h0,f'{i}: clock of card {r}'); f=(h1-h0)/(g1-g0); bad(abs(f-40)>.4,f'{i}: clock rate of card {r} {f:.2f} ns'); s={}; l=-1; Q8=0; B=collections.Counter()
        for (tag,n,gx,gy,q,s0,e0) in x['K'][r]:
            bad(not s0 or e0<s0,f'{i}: times of {n} on card {r}'); s['draft']='draft begin' in t and t['draft begin']<=q<t['draft read']; a0=s.get('a',0); b=kind(n,gx,s); l+=b=='attention core'; B[b]+=1+(b=='attention matrices' and 'oaob' in n); Q8+=gx*(b=='front q_a+KV'); h,h2=h0+(s0-g0)*f,h0+(e0-g0)*f; bad(h<q-TOL[r],f'{i}: {n} on card {r} starts {(q-h)/1e3:.0f} us before it was put in the queue'); bad(h2>M[-1][1]+TOL[r],f'{i}: {n} on card {r} ends {(h2-M[-1][1])/1e3:.0f} us behind the end mark'); u=x['room'].get(r,(1e18,1e18)); x['room'][r]=(min(u[0],h-q),min(u[1],M[-1][1]-h2)); J.append([r,n,b,max(l,0),h,h2,'y' if r==0 and n.startswith('post') and a0==1 else 'q_b' if b=='attention matrices' and a0==0 else 'o',gx])
        bad(B['attention core']!=40 or not 118<=B['attention matrices']<=122 or not B['routed gate/up'],f'{i}: launches of card {r} are not those of 40 layers: {dict(B)}'); x['B'][r]=B; x['B'][r,'q8']=Q8/40
    have={(j[0],j[3],j[2]) for j in J}|{(j[0],j[3],'push') for j in J if j[1]=='gtt_pub_m6'}; miss=[(r,l,b) for r in(0,1,2) for l in range(40) for b in('routed gate/up','routed Down','push') if (r,l,b) not in have]; bad(miss,f'{i}: card, layer without {miss[:3]}')
    bad(not J,i+': no launches'); nl=collections.Counter((j[0],j[3],j[2]) for j in J); T=collections.Counter(); G=collections.Counter()
    ev=sorted({t0,t1,*(min(max(v,t0),t1) for j in J for v in j[4:6]),*(min(max(v,t0),t1) for c in x['R'] for v in(c[6],c[7]) if v)}); by=[sorted((j for j in J if j[0]==r),key=lambda j:j[4]) for r in(0,1,2)]
    at=[0,0,0]; run=[[],[],[]]; cop=sorted((c[6],c[7]) for c in x['R'])
    for a,b in zip(ev,ev[1:]):
        for r in(0,1,2):
            while at[r]<len(by[r]) and by[r][at[r]][4]<=a: run[r].append(by[r][at[r]]); at[r]+=1
            run[r]=[j for j in run[r] if j[5]>a]
        j=next((j for j in run[0] if j[1] not in WAIT),None); u=(b-a)/1e3
        if j is None: w=[k for r in(1,2) for k in run[r] if k[1] not in WAIT]; j=max(w,key=lambda k:k[5]) if w else None
        if j is None and run[0]: j=run[0][0]
        if j: d=(j[5]-j[4])/1e3; fl=floor(j[1],j[2],x['m'],j[3],d,x['B'][0,'q8']/j[7] if j[2]=='front q_a+KV' and j[0]==0 else nl[j[0],j[3],j[2]],ex,j[6]); T[j[2]]+=u; G[j[2]]+=u*(1-fl/d) if d>0 else 0
        elif any(p<=a<q for p,q in cop): T['RAM copy, no card works']+=u; G['RAM copy, no card works']+=u
        else: k='host: draft part' if 'draft begin' in t and t['draft begin']<=a<t['draft read'] else 'host: main model' if t['verify']<=a<t['verify over'] else 'host: around'; T[k]+=u; G[k]+=u
    if x['dr']:
        e=[t[k] for k in('draft begin','enqueued','cards over','draft read')]; x['draft']=[(q-p)/1e3 for p,q in zip(e,e[1:])]
    x['T'],x['G']=T,G; x['sum']=sum(T.values()); bad(abs(x['sum']-x['wall'])>max(2,1e-3*x['wall']),f"{i}: parts {x['sum']:.0f} us, step {x['wall']:.0f}"); return x
RE=re.compile(r'SPEC STEP (\S+) (\S+) s=(\d+) rows=(\d) keep=(\d) wall=([\d.]+)ms target=([\d.]+)ms .*?ram=(\d+) ram_wait=(\d+)us drafted=(\d+)')
def passes(log):
    R=[]; tr={}
    for l in log:
        if m:=RE.match(l):
            if m[3]=='1': at=int(re.search(r'@(\d+)',m[2])[1]); R.append(dict(arm=m[1],text=m[2],s=[])); 
            R[-1]['s'].append((at,int(m[4]),int(m[5]),float(m[6])*1e3,int(m[8]))); at+=int(m[5])
        elif m:=re.match(r'MEASURED SPEC TRACE (\S+) (\S+): (\d+) of (\d+) steps written, (\d+) lost',l): tr[m[2]]=tuple(map(int,m.groups()[2:]))
    return R,tr
def judge(t,X,dropped,tr,D,ex,out):   # one text; returns (passes the rule, blocks of 2 to 4 rows by gap)
        bad(t not in tr,f'the stamped pass did not come to its end ({len(X)} steps in the trace)'); w,n,lost=tr[t]; bad(len(D)<2 or not D[1]['arm'].endswith('-trace') or any(D[k]['arm'].endswith('-trace') for k in(0,2) if k<len(D)) or len(D)>3,f'passes {[r["arm"] for r in D]}')
        bad(w!=len(X) or w+lost!=n or n!=len(D[1]['s']) or dropped>lost,f'{len(X)} steps in the trace and {dropped} without an S line, the program wrote {w} of {n} and lost {lost}, the log has {len(D[1]["s"])}'); bad(lost>.02*n,f'{lost} of {n} steps lost'); bad(not X,'no step')
        same=lambda x,s:(x['m'],x['keep'])==(s[1],s[2]) and abs(x['wall']-s[3])<=6; o=collections.Counter(x['pos']-s[0] for x in X for s in D[1]['s'] if same(x,s)); bad(not o,'steps of trace and log differ'); off=o.most_common(1)[0][0]
        at={s[0]+off:s for s in D[1]['s']}; bad(len({x['pos'] for x in X})!=len(X) or any(x['pos'] not in at or not same(x,at[x['pos']]) for x in X),'position, rows, kept words or time of trace and log differ')
        for x in X: step(x,ex)
        moved=[x['pos'] for x in X if not start(x)]; bad(len(moved)>.02*len(X),f'the clock of {len(moved)} of {len(X)} steps does not start at the first mark of the step (first at {moved[:1]})')
        ref=[{(s[0]+off,s[1],s[2]):s[3] for s in r['s']} for r in(D[0],D[2] if len(D)>2 else dict(s=[]))]; c=[x for x in X if (x['pos'],x['m'],x['keep']) in ref[0]]; share=len(c)/len(X); a=sum(x['sum'] for x in c); b=sum(ref[0][x['pos'],x['m'],x['keep']] for x in c)
        c3=[x for x in c if (x['pos'],x['m'],x['keep']) in ref[1]]; b3=sum(ref[1][x['pos'],x['m'],x['keep']] for x in c3); b1=sum(ref[0][x['pos'],x['m'],x['keep']] for x in c3); ok=bool(share>=.8 and b and abs(a/b-1)<=.03); top=[]
        out(f'\n===== {t}: {n} steps, {lost} lost, {100*share:.0f} % of them also in pass 1; with stamps {a/len(c)/1e3 if c else 0:.2f} ms a step, without {b/len(c)/1e3 if c else 0:.2f} ({100*(a/b-1) if b else 0:+.1f} %); pass 3 against pass 1 '+(f'{100*(b3/b1-1):+.1f} %' if b1 else 'not known'))
        jump=sum(q['N'][k][0]!=p['N'][k][-1]+1 for p,q in zip(X,X[1:]) for k in q['N'] if p['N'].get(k)); out(f'packet numbers: no gap inside a step, {jump} jumps between steps (a launch missing at the edge of a window would only show there)')
        out('error of the card clocks that would NOT be seen, us: '+', '.join(f"card {r} {-min(x['room'][r][0] for x in X)/1e3-TOL[r]/1e3:.0f} to +{min(x['room'][r][1] for x in X)/1e3+TOL[r]/1e3:.0f}" for r in(0,1,2)))
        out(f'steps whose clock starts beside their first mark: {len(moved)}'); out('RULE '+('PASS' if ok else 'FAIL: the numbers below are told, they count for nothing'))
        for lab,sel in [(f'{m} rows',lambda x,m=m:x['m']==m) for m in range(1,7)]+[('2 to 4 rows',lambda x:2<=x['m']<=4),('all',lambda x:True)]:
            Y=[x for x in X if sel(x)]
            if not Y: out(f'{lab}: no step'); continue
            mean=lambda k,b:sum(x[k][b] for x in Y)/len(Y)/1e3; B=sorted({b for x in Y for b in x['T']},key=lambda b:-mean('G',b)); out(f"-- {lab}: {len(Y)} steps, kept {st.mean(x['keep'] for x in Y):.2f}, MEASURED {st.mean(x['wall'] for x in Y)/1e3:.2f} ms; block: ms a step, gap above the floor, charged time x (1 - floor / duration), not the replay gap of RANK-1M (floors DERIVED)")
            for b in B: out(f"   {b:30s} {mean('T',b):7.2f} {'no floor' if b.startswith('draft') else format(mean('G',b),'8.2f')}")
            if lab=='2 to 4 rows': top=[(b,mean('G',b)) for b in B if not b.startswith('draft')][:3]
        d=[x['draft'] for x in X if x['dr']]; out('draft, MEASURED ms: enqueue %.2f, cards %.2f, read %.2f over %d drafts'%(*(st.mean(v)/1e3 for v in zip(*d)),len(d)) if d else 'no draft')
        C=[(x,c) for x in X for c in x['R']]; W=[(x,c) for x,c in C if c[9]-c[8]>5000]; out(f"RAM experts, MEASURED: {len(C)} copies ({sum(c[4]=='first' for _,c in C)} first use in the pass, {sum(c[4]=='again' for _,c in C)} again), {len(W)} waited for, {sum(c[9]-c[8] for _,c in W)/1e6/len(X):.2f} ms a step (sum over cards)")
        out('   waited by card '+' '.join(f'{r}:{sum(c[2]==r for _,c in W)}' for r in(0,1,2))+'; by layer '+' '.join(f'{l}:{n}' for l,n in collections.Counter(c[0] for _,c in W).most_common(12)))
        return ok,top
def read(log,trace,ex,out=print):
    F=fields(); R,tr=passes(log); S,rest=load(trace,F); texts=list(dict.fromkeys([x['text'] for _,x in sorted(S.items())]+[r['text'] for r in R])); drop=collections.Counter(S[max((k for k in S if k<i),default=min(S))]['text'] for i in rest); res={}
    for t in texts:
        X=[S[i] for i in sorted(S) if S[i]['text']==t]
        try: res[t]=judge(t,X,drop[t],tr,[r for r in R if r['text']==t and not r['arm'].startswith('plain')],ex,out)
        except Bad as e: res[t]=str(e); out(f'\n===== {t}: NOT READ: {e}')
    say=lambda top:', '.join(f'{b} {g:.2f}' for b,g in top); one=[t for t in texts if t.split('@')[0]==RANK]
    if len(one)!=1: v=f'NO RANKING: {len(one)} texts named {RANK}'
    elif isinstance(res[one[0]],str): v=f'NO RANKING: {RANK} was not read: {res[one[0]]}'
    elif not res[one[0]][0]: v=f'NO RANKING: {RANK} does not pass the rule'
    elif not res[one[0]][1]: v=f'NO RANKING: {RANK} has no step of 2 to 4 rows'
    else:
        top=res[one[0]][1]; v=f'RANKING from {one[0]}, 2 to 4 rows: {top[0][0]} is furthest above its floor ({say(top)} ms a step)'
        for t in texts:
            if t!=one[0]: q=res[t]; v+=f'; {t}: '+('not read, no confirmation' if isinstance(q,str) else f'does not pass the rule, no confirmation ({say(q[1])})' if not q[0] else ('CONFIRMS' if q[1] and q[1][0][0]==top[0][0] else 'passes but does NOT confirm')+f' ({say(q[1])})')
    out('\n'+v); return v
# ---- its own test: a small run made up here, then one fault at a time
Z=lambda c,o:[('dense_q5k_p8_m2_f32',196608,c+2,c+o,c+o+9000),('csa_rows_p2h4_f32',6144,c+3,c+o+9000,c+o+19000),('dense_q5k_p8_m2_f32',16384,c+5,c+o+19000,c+o+21000),('dense_q5k_p8_m2_f32',81920,c+6,c+o+21000,c+o+23000)]
def made(slow=1.,n=12):
    T=[]; log=[]; F=[]; h=10**9; no=[0,0,0]; i=0; W=[(1+k%4,1+k%2 if k%4 else 1) for k in range(n)]
    for text in('pn1m@1000','p1m@1000'):
        for arm in('plain','d','d-trace','d'):
            pos=1000
            for k,(m,kp) in enumerate(W):
                if arm=='plain': m=kp=1
                wall=9000.+900*m; 
                if arm=='d-trace':
                    wall*=slow; b=h; q=b+50000; M=[('begin',b)]; dr=m>1
                    if dr: M+=[('draft begin',q),('enqueued',q+90000),('commit over',q+91000),('cards over',q+900000),('draft read',q+950000)]
                    v=q+(1000000 if dr else 50000); M+=[('verify',v)]; K=[[],[],[]]; g=lambda ns:int((ns-b)/40)+777; e=[]
                    if dr: K[0]+=[('dspark_v5_gu',256,q+1000,q+100000,q+500000),('ds41_dspark_topk_m5',256,q+2000,q+500000,q+890000)]
                    for l in range(40):
                        c=v+l*200000; K[0]+=[('dense_q8_0_m6_f32',40960,c+1,c+2000,c+15000),('dense_q8_0_m6_f32',16384,c+1,c+15000,c+22000),('dense_q5k_p8_m2_f32',196608,c+2,c+22000,c+40000),('csa_rows_p2h4_f32',6144,c+3,c+40000,c+90000),('state_mix_m6',256,c+4,c+90000,c+95000),('gu_m6_f32_iq1s',256,c+110000,c+120000,c+170000)]
                        K[0][-1:-1]=[('dense_q5k_p8_m2_f32',16384,c+5,c+95000,c+97000),('dense_q5k_p8_m2_f32',81920,c+6,c+97000,c+99000)]; K[1]+=[('p2p_wait_m6',256,c+1,c+2000,c+40000),*Z(c,40000),('gu_m6_f32_iq1s',256,c+110000,c+119000,c+120000),('down_toks_f32_iq1s',256,c+110001,c+120000,c+180000)]; K[2]+=[('gtt_pub_m6',256,c+1,c+2000,c+3000),*Z(c,3000),('gu_m6_f32_iq1s',256,c+110000,c+120000,c+170000)]; M+=[('chain_enqueued',c+50),('host_ready',c+100000),*([('routed_submitted',c+115000)] if l not in NOMARK else [])]; P=lambda e:[('down_toks_f32_iq1s',256,c+110002,c+e,c+e+3000),('gtt_pub_m6',256,c+110003,c+e+3000,c+e+4000)]; K[0]+=P(170000); K[1]+=P(180000)[1:]; K[2]+=P(170000)
                    o=int(b+40000+wall*1e3); M+=[('verify over',o-20000),('end',o+30000)]; T+=[f'M\t{i}\t{m}\t{a}\t{x}' for a,x in M]
                    for r in(0,1,2): K[r].append(('state_mix_m6',256,o-30000,o-25000,o-22000))
                    for r in(0,1,2): T.append(f'C\t{i}\t{r}\t{g(b)}\t{b}\t{g(o+100000)}\t{o+100000}'); T+=[f'P\t{i}\t{r}\t{no[r]+z}\tvj_{"" if "dspark" in a or "kfd" in a else "ds41_iq1m_"}{a}@vram\t{gx}\t1\t256\t2818\t{en}\t{g(s)}\t{g(e_)}\t1\t1\t1\t0\t8\t00' for z,(a,gx,en,s,e_) in enumerate(K[r])]; no[r]+=len(K[r]); T.append(f'P\t{i}\t{r}\t{no[r]}\tBARRIER'+'\t0'*7); no[r]+=1
                    T.append(f'R\t{i}\t7\t99\t1\t5000\t{"again" if k else "first"}\t{v}\t{v+185000}\t{v+199000}\t{v+100000}\t{v+199000}'); T.append(f'S\t{i}\t{text}\t{pos+500}\t{m}\t{kp}\t{4 if dr else 0}\t{wall:.1f}\t{wall-1000:.1f}\t9.0\t99.0\t1\t0\t{b}\t{o}'); i+=1; h=o+10**6
                log.append(f'SPEC STEP {arm} {text} s={k+1} rows={m} keep={kp} wall={wall/1e3:.2f}ms target=1.00ms eng=0.01ms(x) ram=1 ram_wait=9us drafted=4 at=x'); pos+=kp
            if arm=='d-trace': log.append(f'MEASURED SPEC TRACE {arm} {text}: {n} of {n} steps written, 0 lost; writing them took 9 ms outside the clock')
    return log,T
def listed(q,m,J):   # one step out of trace1's own launch lists with made-up times: every launch 8 us, one after another on its card
    N=J['names']; b=10**9; v=b+20000; K=[[N[z] for z in J['step'][f'{q}{m}{r}']] for r in(0,1,2)]; end=v+max(map(len,K))*8000+20000; g=lambda ns:int((ns-b)/40)+777; T=[('begin',b),('verify',v-9000)]+[(a,v) for a in chain(NOMARK)]+[('verify over',end-9000),('end',end)]
    size=lambda z,n,k:8192 if not n.endswith('*') else (409600 if any(x.endswith('*') for x in k[z+1:]) else 689664) if 'row1' not in n else ROW1[not any(x.endswith('*') for x in k[z+1:])]   # sizes as in the run; the last one of a step is the output matrix
    L=[f'M\t0\t{m}\t{a}\t{t}' for a,t in T]
    for r in(0,1,2): L.append(f'C\t0\t{r}\t{g(b)}\t{b}\t{g(end)}\t{end}'); L+=[f"P\t0\t{r}\t{z}\tvj_{'' if 'kfd' in n else 'ds41_iq1m_'}{n.rstrip('*')}@vram\t{size(z,n,K[r])}\t1\t256\t2818\t{v+z*8000-3000}\t{g(v+z*8000)}\t{g(v+z*8000+7900)}\t1\t1\t1\t0\t8\t00" for z,n in enumerate(K[r])]
    return L+[f'S\t0\tx\t1\t{m}\t1\t0\t{(end-b)/1e3:.1f}\t0\t0\t0\t0\t0\t{b}\t{end}']
def test():
    ex={l:{'gate_up_MB_a_card':9.,'down_MB_a_card':5.} for l in range(40)}; quiet=lambda *a:None; log,T=made(); v=read(log,T,ex,quiet); assert v.startswith('RANKING from pn1m') and 'p1m@1000: CONFIRMS' in v,v; n=0; A,B='pn1m@1000','p1m@1000'
    # the real launch lists, both forms of the matrices, 1 to 6 rows
    J=json.load(open(LISTS)); w=0
    for q in(0,1):
        for m in range(1,7):
            x=step(load(listed(q,m,J),fields())[0][0],ex); w+=1
            for r in(0,1,2): c=x['B'][r]; assert (c['attention core'],c['attention matrices'],c['shared expert'])==(40,120,80),(q,m,r,c)
    assert [kind('dense_q5k_row1_f32',g,{}) for g in(30720,288000,46080)]==['router, head, Engram, other']*2+['attention matrices'] and kind('dense_q5k_row1_f32',46080,{'a':3})=='shared expert'
    first=lambda t,s='':next(i for i,l in enumerate(T) if l.startswith(t) and s in l)
    def sub(i,f,v): a=T[i].split('\t'); a[f]=str(v(a[f])); return T[:i]+['\t'.join(a)]+T[i+1:]
    drop=lambda i:T[:i]+T[i+1:]; p=first('P\t0\t0'); s=first('S\t'); r=first('R\t'); c=first('C\t'); num=lambda l:int(l.split('\t')[1])
    def shift(card,ns,steps): return ['\t'.join([*a[:4],str(int(a[4])+ns),a[5],str(int(a[6])+ns)]) if (a:=l.split('\t'))[0]=='C' and a[2]==str(card) and int(a[1]) in steps else l for l in T]
    # the marks: where the program sets them, read in its text; the launch lists hold no host marks, that is why the test with them could not see it
    core=SRC.replace('tools/iq_step_trace.hpp','core/'); be=open(core+'ds41_iq1m_kfd_backend.cpp').read(); fn=lambda n:be[be.index('bool KfdTp3Backend::'+n+'('):].split('\n}\n')[0]; pe=open(core+'ds41_iq1m_prefill_engine.hpp').read()
    assert be.count('timeline_mark("routed_submitted")')==1 and 'timeline_mark("routed_submitted")' in fn('flow_m6_ffn_finish_push_async') and 'timeline_mark' not in fn('flow_m6_ffn_finish_push') and '(!next_engram || engram_ahead)' in pe
    ms=[i for i,l in enumerate(T) if l.startswith('M\t0\t') and l.split('\t')[3] in CH]; ch=chain(NOMARK); nth=lambda layer,c:ms[[i for i,a in enumerate(ch) if a==CH[0]][layer]+CH.index(c)]; add=lambda k,l:T[:k+1]+['\t'.join([*T[k].split('\t')[:3],CH[2],T[k].split('\t')[4]])]+l
    # faults in the first text: pn1m is refused, so there is no ranking, and p1m is still judged by itself
    F={'attention core missing':drop(first('P\t0\t2','csa_')),'S line missing':drop(s),'mark verify missing':drop(first('M\t','\tverify\t')),'a chain mark missing':drop(first('M\t','chain_enq')),'mark routed_submitted of layer 5 missing':drop(nth(5,CH[2])),'host_ready of layer 13 missing':drop(nth(13,CH[1])),'a mark too many, layer 0':add(nth(0,CH[1]),T[nth(0,CH[1])+1:]),'38 marks, but layer 5 without and layer 0 with':(lambda a,b:add(a,T[a+1:b]+T[b+1:]))(nth(0,CH[1]),nth(5,CH[2])),'draft mark missing':drop(first('M\t','cards over')),'clock of a card missing':drop(c),'clock runs at another rate':sub(c,5,lambda x:int(x)*2),
     'RAM line missing':drop(r),'RAM lines lost':sub(s,12,lambda x:3),'launch ends before it starts':sub(p,11,lambda x:1),'launch without a time':sub(p,10,lambda x:0),'unknown kernel':sub(p,4,lambda x:'vj_ds41_iq1m_new_thing@vram'),'column too many':T[:s]+[T[s]+'\t1']+T[s+1:],
     'other rows than the log':sub(s,4,lambda x:6),'other kept words':sub(s,5,lambda x:6),'other time than the log':sub(s,7,lambda x:float(x)+50),'step twice':T[:s+1]+[T[s]]+T[s+1:],'whole step gone':[l for l in T if num(l)!=5],'text gone':[l for l in T if num(l)>=12],'window opens after the clock':sub(s,13,lambda x:int(x)+90000),
     'p8 matrix with the name of a shared expert':[l.replace('dense_q5k_p8_m2_f32','dense_q5k_m2_h_f32') for l in T]}
    for r_ in(0,1,2):
        for d in(-10**6,10**6): F[f'clock of card {r_} shifted by {d//1000} us']=shift(r_,d,range(12))
    for d in(-1000000,-200000,200000,1000000): F[f'end of every step stamped {d//1000} us late']=['\t'.join([*a[:14],str(int(a[14])+d)]) if (a:=l.split('\t'))[0]=='S' else l for l in T]
    sd=open(SRC.replace('iq_step_trace','iq_spec_decode')).read(); i_=sd.index('const uint64_t over='); assert i_<sd.index('looked.after()') and sd.rindex('loop.step(',0,i_)>0,'the end of a step is stamped behind a reading'
    F['a whole layer without Down, numbers closed']=(lambda z:[('\t'.join([*a[:3],str(int(a[3])-1),*a[4:]]) if i>z and (a:=l.split('\t'))[0]=='P' and a[2]=='2' else l) for i,l in enumerate(T) if i!=z])(first('P\t0\t2','down_toks'))
    for k,a in {'gate/up':('0','gu_m6'),'Down':('1','down_toks'),'state mix':('0','state_mix'),'q_a':('0','dense_q8'),'attention matrix':('2','dense_q5k'),'draft head':('0','ds41_dspark'),'wait':('1','p2p_wait')}.items():
        z=next(i for i,l in enumerate(T) if l.startswith('P\t') and l.split('\t')[2]==a[0] and a[1] in l and num(l)==1 and '\t'.join(l.split('\t')[:3])==('\t'.join(T[i-1].split('\t')[:3]))); F['missing launch: '+k]=drop(z)
    for k,t in F.items():
        v=read(log,t,ex,quiet); assert v.startswith('NO RANKING: pn1m was not read' if k!='text gone' else 'NO RANKING'),('NOT REFUSED',k,v); n+=1
    for k,t in {'unknown line':T+['Q\t99\t1',T[0]],'empty':[]}.items():
        try: read(log,t,ex,quiet)
        except Bad: n+=1; continue
        raise SystemExit('NOT REFUSED: '+k)
    # the one case that stays unseen: the first or last packet of a window. It is only told, as a jump between two steps
    for z in(next(i for i,l in enumerate(T) if l.startswith('P\t1\t2\t')),max(i for i,l in enumerate(T) if l.startswith('P\t1\t2\t'))):
        told=[]; v=read(log,drop(z),ex,lambda *a:told.append(a[0])); assert v.startswith('RANKING') and any('step, 1 jumps' in x for x in told) and any('step, 0 jumps' in x for x in told),(v,[x for x in told if 'jumps' in x]); n+=1
    # faults in the second text leave the ranking of the first alone
    cut=[x for x in log if '-trace '+B not in x]; k3=max(i for i,x in enumerate(log) if x.startswith('SPEC STEP d '+B) and ' s=1 ' in x); e=max(i for i,l in enumerate(T) if l.startswith('S\t15\t'))
    for k,(l,t,w_) in {'no pass 3':(log[:k3],T,'CONFIRMS'),'killed inside the stamped pass':([x for x in cut[:k3] if not x.startswith('SPEC STEP d-trace '+B)],T[:e+400],'not read'),'killed inside a line':([x for x in cut[:k3] if not x.startswith('SPEC STEP d-trace '+B)],T[:e+400]+[T[e+400][:9]],'not read'),
                         'stamped pass without its line':(cut,T,'not read'),'text 2 never came':([x for x in log if B not in x or A in x],[l for l in T if num(l)<12],None),'one step of text 2 without its S line':(log,drop(first('S\t15\t')),'not read'),'text 2 slow':(log,T,'CONFIRMS')}.items():
        v=read(l,t,ex,quiet); assert v.startswith('RANKING from pn1m') and (w_ is None and '; ' not in v or w_ and f'{B}: {w_}' in v),(k,v); n+=1
    # a step lost inside the dump: its S line is missing and the log says so; allowed up to 2 % of the steps
    l,t=made(1.,60); z=next(i for i,x in enumerate(t) if x.startswith('S\t7\t')); t=t[:z]+t[z+1:]; l=[x.replace('60 of 60 steps written, 0 lost','59 of 60 steps written, 1 lost') if A in x and '-trace' in x else x for x in l]; v=read(l,t,ex,quiet); assert v.startswith('RANKING from pn1m') and 'CONFIRMS' in v,v; n+=1
    l=[x.replace('12 of 12 steps written, 0 lost','11 of 12 steps written, 1 lost') for x in log]; v=read(l,drop(s),ex,quiet); assert v.startswith('NO RANKING: pn1m was not read: 1 of 12 steps lost'),v; n+=1
    for q,w_ in((1.025,1),(1.035,0),(.965,0)):
        l,t=made(q); v=read(l,t,ex,quiet); assert v.startswith('RANKING')==bool(w_),(q,v); n+=1
    def other(name,keep=3):   # pass 1 of this text takes other steps
        seen=0; o=[]
        for x in log:
            if x.startswith('SPEC STEP plain'): seen=0
            if x.startswith('SPEC STEP d ') and ' s=1 ' in x: seen+=1
            o.append(re.sub(r'keep=\d','keep=3',x) if x.startswith('SPEC STEP d '+name) and seen==1 else x)
        return o
    v=read(other(A),T,ex,quiet); assert v=='NO RANKING: pn1m does not pass the rule',v; n+=1
    v=read(other(B),T,ex,quiet); assert v.startswith('RANKING from pn1m') and 'p1m@1000: does not pass the rule, no confirmation' in v,v; n+=1
    # the floor of the post that sends y: 2.99 us a row, only behind the attention core on card 0
    assert abs(floor('post_y_m6','posts, state mix, prepare',3,0,99.,1,ex,'y')-12.07)<1e-9 and floor('post_y_m6','posts, state mix, prepare',3,0,99.,1,ex,'o')==3.1; y=[]
    f0=globals()['floor']; globals()['floor']=lambda n_,b,m,l,d,nl,e_,mat:(y.append((n_,mat)) if n_.startswith('post') else None,f0(n_,b,m,l,d,nl,e_,mat))[1]
    try: step(load(listed(1,3,J),fields())[0][0],ex)
    finally: globals()['floor']=f0
    q=[floor('dense_q8_0_m6_f32','front q_a+KV',3,0,99.,57344/g_,ex,'o')-3.1 for g_ in(40960,16384,57344)]; assert abs(q[0]+q[1]-q[2])<1e-9 and abs(q[2]-MB['q8']/40*1e6/BW)<1e-9,q   # q_a and KV apart or together: the same floor
    y=collections.Counter(m for _,m in y); assert y['y']==40 and y['o']+y['q_b']==43,y; n+=1
    print(f'read.py: own test PASS, {n} planted faults and limits handled, {w} steps from the real launch lists read; columns in the program text {fields()}')
if __name__=='__main__':
    try:
        if sys.argv[1:]==['--test']: test()
        else: read(open(sys.argv[1],errors='replace'),open(sys.argv[2]),{int(r['layer']):r for r in csv.DictReader(open(EX))})
    except Bad as e: print('NOT READ: '+str(e)); sys.exit(1)

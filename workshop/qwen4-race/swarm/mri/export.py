#!/usr/bin/env python3
"""export.py [OUTDIR]  All Qwen4 swarm telemetry: page (qwen4-swarm.html), csv tables, zip with the raw logs. Reads ../log only."""
import re,os,sys,csv,json,glob,time,zipfile,collections,statistics
H=os.path.dirname(os.path.abspath(__file__)); L=os.path.join(H,'..','log'); OUT=sys.argv[1] if len(sys.argv)>1 else H
GBS=862
SW={'VJ_Q4_SHARED_ATTN':'shared attention','VJ_Q4_WIDE_SELECT':'wide select','VJ_Q4_DENSE_ROWS':'dense rows','VJ_Q4_HC_ROWS':'mixer rows','VJ_Q4_AR_PACKED':'packed exchange','VJ_Q4_HEAD16':'head 16'}
CACHE={**{k:'full (fp16)' for k in 'sweep long attn1 audit audit-stopped prof clk clk2 rows1 arp1 head1 draft1 ps0 au fx_full often_full sh_full tw_full when_new when_old pr_on pr_off quality1 pq0 pl0'.split()},
       **{k:'compressed' for k in 'ps1 pq1 pl1 often_packed odd_packed sh_packed tw_packed'.split()},
       **{k:'compressed, split' for k in 'ss sf sq pc pc2 r120 r120b fx_split often_split odd_split sh_split tw_split mri_short mri_long'.split()}}
FIXED={'fx_full','fx_split','pc','r120b','mri_short','mri_long'}   # programs with own memory for the packed exchange
NOTE={'fx_full':'proof of the fix','fx_split':'proof of the fix','au':'search for the wrong tokens','clk':'clock sweep','clk2':'clock sweep, new kernels'}
NEW=time.mktime((2026,12,25,22,50,0,0,0,-1))   # from here on every program has the fixed exchange and, by its run script, the compressed cache split over two cards
def cache(n,p): return CACHE.get(n) or ('compressed, split' if os.path.getmtime(p)>NEW else '?')
NOTE.update({'ablit1':'abliterated weights','clk3':'clock test at 118K, 60 s','full1':'final table of this export','table7':'table 7','park1':'saved chats test','park2':'start loaded from the SSD','copy1':'copied drafts test','tiles':'attention kernels, each alone','cert1':'final table, exact against old','cert2':'final table, turbo against exact'})
logs=sorted(glob.glob(L+'/*.log'),key=os.path.getmtime)
def name(p): return os.path.basename(p)[:-4]
def hhmm(p): return time.strftime('%d %b %H:%M',time.localtime(os.path.getmtime(p)))
parks=[];exact=[];runs=[];prefill=[];quality=[];steps=[];old=[];traces={};clock={};rounds={}
num=lambda s:float(s)
for p in logs:
    n=name(p); on=set(); clk='1725'; shared=False; traced=False; entry=0; case=None
    LV={'8':'1725','7':'1606','6':'1485','5':'1386','4':'1282'}
    state={}; disk=0
    for l in open(p,errors='replace'):
        m=re.match(r'DISK reads since the last result: (\d+)',l)
        if m: disk=int(m[1])
        m=re.match(r'SWITCH (\w+)=(\S*)',l)
        if m:
            state[m[1]]=m[2]
            if m[1] in SW: (on.add if m[2] else on.discard)(m[1])
            if m[1]=='VJ_Q4_AR_SHARED_CELLS': shared=bool(m[2])
        m=re.match(r'CLOCK level or CAP (\S+)',l)
        if m: clk=LV.get(m[1],clk)
        m=re.match(r'RESULT chats=(\d+) K=(\d+) secs=(\d+) ctx=(\d+) \| wall: ([\d.]+) per chat, ([\d.]+) total \| no pauses: ([\d.]+) per chat, ([\d.]+) slowest, ([\d.]+) total \| step median ([\d.]+) p95 ([\d.]+) ms, rows ([\d.]+) \| drafts held (\d+)/(\d+) \| pause (\d+) ms \| restarts (\d+) \((\d+) ms\) \| C(.*)',l)
        if m:
            entry+=1; pf=traced; traced=False; clk=('1725','1606','1485','1386','1282','1725')[entry-1] if n=='clk' else clk; k='all new' if len(on)==6 else 'old' if not on else ', '.join(SW[x] for x in SW if x in on)
            t=dict(re.findall(r'(\w\w):(\d+/\d+)',m[18]))
            ver='turbo' if state.get('VJ_Q4_GDN_HALF')=='1' else 'old' if state.get('VJ_Q4_ROW_OWNER')=='0' else 'exact'
            if state.get('VJ_Q4_SWARM_LOOKUP'): ver+=', copied drafts'
            runs.append(dict(version=ver if n in('cert1','cert2') else '',disk_reads=disk,log=n,time=hhmm(p),entry=entry,chats=int(m[1]),drafts=int(m[2]),ctx=int(m[4]),cache=cache(n,p),kernels=k,mhz=int(clk),per_chat=num(m[7]),slowest=num(m[8]),total=num(m[9]),per_chat_wall=num(m[5]),total_wall=num(m[6]),step_ms=num(m[10]),p95_ms=num(m[11]),rows=num(m[12]),
              drafts_kept=round(100*int(m[13])/int(m[14]),1) if int(m[14]) else None,secs=int(m[3]),pause_ms=int(m[15]),restarts=int(m[16]),c0=t.get('0c'),c1=t.get('45'),c2=t.get('48'),
              exchange='-' if 'VJ_Q4_AR_PACKED' not in on else 'own memory' if (n in FIXED or os.path.getmtime(p)>NEW) and not shared else 'shared (faulty)',note='with profiler' if pf else 'warm-up after loading, not averaged' if n in('full1','park2') and entry<=2 else NOTE.get(n,'')))
        m=re.match(r'(PREFILL|PINNED|READ(?: \(profiled\))?) (\d+)(?: new)? tokens(?: in ([\d.]+) s)?(.*)',l)
        if m:
            w=re.search(r'([\d.]+)(?: tok/s)? without heat pauses',m[4]) ; w2=re.search(r'([\d.]+) tok/s',m[4])
            prefill.append(dict(log=n,time=hhmm(p),kind={'PREFILL':'all chats, start copied' if n in('r120','r120b','pc','pc2','mri_long') else 'all chats','PINNED':'shared start'}.get(m[1],'one chat, traced' if 'prof' in m[1] else 'one chat'),tokens=int(m[2]),secs=num(m[3]) if m[3] else None,tok_s=num((w or w2)[1]) if (w or w2) else None,cache=cache(n,p)))
        m=re.match(r'PARKTEST prompt (\d+) drafts (\d): (\d+) tokens kept in (\d+) ms .*?back in (\d+) ms \(file (\d+)\), (\d+) bytes differ, (\d+) tokens (\w+): (\w+)',l)
        if m: parks.append((n,hhmm(p),int(m[1]),'yes' if m[2]=='1' else 'no',*map(int,m.group(3,4,5,6,7,8)),m[9].lower(),m[10]))
        m=re.match(r'EXACT: (\d+) tokens compared.*?, (\d+) runs differ',l)
        if m: exact.append((n,hhmm(p),int(m[1]),int(m[2])))
        m=re.match(r'QUALITY mode=(\d+) text=(\d+) tokens=(\d+) \| right next token ([\d.]+) % \(fp16 ([\d.]+) %\) \| same as fp16 ([\d.]+) % \| clear ones changed (\d+) of (\d+) \| (\d+)',l)
        if m: quality.append(dict(log=n,mode=int(m[1]),text=int(m[2]),tokens=int(m[3]),right=num(m[4]),fp16=num(m[5]),same=num(m[6]),changed=int(m[7]),clear=int(m[8]),tok_s=int(m[9]),cache=cache(n,p)))
        m=re.match(r'STEP chats=(\d+) ctx=(\d+)( \(profiled\))?: ([\d.]+) ms without pauses: inputs ([\d.]+), upload and recording ([\d.]+), cards ([\d.]+), reading ([\d.]+)',l)
        if m: steps.append(dict(log=n,time=hhmm(p),chats=int(m[1]),drafts=0,ctx=int(m[2]),profiled=bool(m[3]),ms=num(m[4]),inputs=num(m[5]),upload=num(m[6]),cards=num(m[7]),reading=num(m[8])))
        m=re.match(r'ROUND chats=(\d+) K=(\d+)( \(profiled\))? rounds=(\d+): inputs ([\d.]+), upload and recording ([\d.]+), cards ([\d.]+), reading ([\d.]+)',l)
        if m: traced=bool(m[3]); steps.append(dict(log=n,time=hhmm(p),chats=int(m[1]),drafts=int(m[2]),ctx=118080 if 'long' in n else 2480,profiled=bool(m[3]),ms=round(sum(map(num,m.group(5,6,7,8))),3),inputs=num(m[5]),upload=num(m[6]),cards=num(m[7]),reading=num(m[8])))
        m=re.match(r'READ( \(profiled\))? (\d+) tokens, ([\d.]+) ms a chunk of 32, cards ([\d.]+)',l)
        if m: steps.append(dict(log=n,time=hhmm(p),chats=1,drafts=-1,ctx=int(m[2]),profiled=bool(m[1]),ms=num(m[3]),inputs=None,upload=None,cards=num(m[4]),reading=None))
        m=re.match(r'([012]) (\d+)\s+([\d.]+) us  (\S+?)/(\d+) \(n=(\d+)\)',l)
        if m: old.append((n,int(m[2]),int(m[1]),m[4],int(m[5]),int(m[6]),num(m[3])))
        m=re.match(r'TRACE case=(\S+) ctx=(\d+) rounds=(\d+)',l)
        if m: case=(('118K' if int(m[2])>1e5 else '2.5K'),m[1]); traces[case]=dict(log=n,time=hhmm(p),ctx=int(m[2]),rounds=int(m[3]),rows=[])
        m=re.match(r'MRI layer=(-?\d+) part=(\w+):(\S+) card=(\d) us=([\d.]+) launches=([\d.]+) groups=(\d+) order=(\d+)',l)
        if m: traces[case]['rows'].append((int(m[1]),m[2],m[3],int(m[4]),num(m[5]),num(m[6]),int(m[7]),int(m[8])))
if not traces: sys.exit('no TRACE lines yet')
# ---- parts
WHAT=collections.OrderedDict([
 ('undo','take back drafts that were wrong'),('begin','embeddings into the four streams'),('ngram','n-gram table rows into layer input'),('draft in','inputs of the draft layer'),
 ('mix in, attention','hyper-connection: four streams into one, before attention'),('linear in','linear attention: input matrices'),('linear conv','linear attention: short convolution'),('linear state','linear attention: running state'),('linear norm','linear attention: norm and gate'),
 ('full in','full attention: query, key, value and index matrices'),('full store','full attention: norms, compress and store keys and values'),('index scan','full attention: score of every block of 4 tokens, grows with context'),('select','full attention: pick the best 512 blocks'),('scores','full attention: scores of the picked tokens'),('values','full attention: weighted values'),
 ('linear out','linear attention: output matrix'),('full out','full attention: output matrix'),('exchange, attention','cards add up their parts and mix them back, with waiting'),
 ('mix in, experts','hyper-connection: four streams into one, before the experts'),('router','choice of 8 of 256 experts for every token, plan of the expert launches'),('experts up','experts: gate and up matrices'),('experts down','experts: down matrices with the shared expert, and the sum'),('exchange, experts','cards add up their parts and mix them back, with waiting'),
 ('mix in, head','hyper-connection before the output'),('head','output matrix over 248,320 tokens'),('pick','best token')])
def part(st,k):
    d=st.startswith('draft_'); s=st[6:] if d else st; h=s not in('site_attn','site_moe','in','out','ngram') and (re.search(r'hc_|down_(three|five|six)|draft_mix|gemv_m4_q8_4w|norm_q8|mix_(late|up|chain|down)',k) or s in('moe','head') and 'gemv' in k)
    if 'rollback' in k or 'back_batch' in k: return 'undo'
    if 'rows_share' in k: return 'exchange, experts' if s=='moe' else 'exchange, attention'  # row owners: the owner mixes and sends the bytes
    if 'rows_streams' in k: return 'draft in'
    if s=='begin': return 'begin'
    if s=='in': return 'draft in'
    if s=='ngram': return 'ngram'
    if s=='site_attn': return 'exchange, attention'
    if s=='site_moe': return 'exchange, experts'
    if s=='out': return None
    if s in('linear','full') and h: return 'mix in, attention'
    if s=='moe':
        if h: return 'mix in, experts'
        if 'router' in k or 'plan' in k or 'mix_four' in k: return 'router'
        if re.search(r'moe_dn|down|_dn|reduce',k): return 'experts down'
        return 'experts up'
    if s=='head': return 'mix in, head' if h else 'pick' if 'argmax' in k else 'head'
    if s=='linear':
        if 'verify_' in k or 'gdn' in k: return 'linear state'
        if 'conv' in k: return 'linear conv'
        if 'lin_norm' in k: return 'linear norm'
        return 'linear in'
    if s=='full':
        if 'block' in k or 'index_plane' in k or 'index_dpp' in k: return 'index scan'
        if 'select' in k: return 'select'
        if 'score' in k: return 'scores'
        if 'value' in k or k=='vj_q4_full_attn': return 'values'
        if 'weights' in k: return 'scores'
        if re.search(r'prep|pool|query_packed|kv_packed',k): return 'full store'
        return 'full in'
    sys.exit(f'no part for {st}:{k}')
GROUP={'begin':'rest','undo':'rest','ngram':'rest','draft in':'rest','pick':'rest','head':'head'}
for p in WHAT:
    if p.startswith('mix in'): GROUP[p]='mixing the four streams'
    elif p.startswith('linear'): GROUP[p]='linear attention'
    elif p.startswith('exchange'): GROUP[p]='exchange and waiting'
    elif p.startswith(('expert','router')): GROUP[p]='experts'
    elif p not in GROUP: GROUP[p]='full attention'
GORD=['linear attention','full attention','experts','mixing the four streams','exchange and waiting','head','rest']
# least time for the weights of one step at the best memory speed, slowest card, each matrix read once (DERIVED from the model file)
MB=1e6; FL={'linear in':30*26.88*.375,'linear out':30*8.913*.375,'full in':10*22.68*.5,'full out':10*8.913*.5,'mix in, attention':40*2.263,'mix in, experts':40*2.263,'router':40*1.049,'head':417.2/3}
FL={k:round(v*MB/(GBS*1e3),1) for k,v in FL.items()}; IDX=lambda ctx,M:10*M*(ctx/4)*132/(GBS*1e3)
C={}; layer_rows=[]; part_rows=[]; launch_rows=[]
ref={}   # measuring cost of a launch, from plain steps with and without stamps
for (c,cs),T in traces.items():
    a,b=cs.split('x') if 'x' in cs else ('1','0'); N,K=int(a),int(b)-1
    lg=T['log']
    s=[x for x in steps if x['log']==lg and x['chats']==N and x['drafts']==K and (K>=0 or cs=='read')]
    pl=[x for x in s if not x['profiled']]; pr=[x for x in s if x['profiled']]
    n0=sum(r[5] for r in T['rows'] if r[3]==0)
    T.update(N=N,K=K,plain=pl[-1] if pl else None,prof=pr[-1] if pr else None,launches=round(n0,1))
def build(c,cs,T,stamp,out):
    N,K=T['N'],T['K']; full_layers={r[0] for r in T['rows'] if r[1] in('full','draft_full')}; per=collections.defaultdict(lambda:[0,0,0])
    P=collections.OrderedDict(); byL=collections.defaultdict(lambda:collections.defaultdict(lambda:[0,0,0])); cnt=collections.Counter(); kn=collections.defaultdict(set); order=collections.defaultdict(dict)
    for l,st,k,card,us,n,g,o in sorted(T['rows'],key=lambda r:r[7]):
        p=part(st,k) or ('full out' if l in full_layers else 'linear out')
        L2=40 if l==-2 else 41 if l==-1 and p not in('begin','undo') else l
        u=max(us-stamp*n,0); byL[p][L2][card]+=u
        per[p,L2][card]+=n
        kn[p,L2].add(k.replace('vj_q4_','')); order[L2].setdefault(p,o); out and launch_rows.append((c,N,K,L2,p,k,card,g,round(n,3),round(us,2),round(u,2)))
    for x,v in per.items(): cnt[x]=max(v)
    # critical path: between two exchanges the card that works longest counts, with its own exchange time
    crit=collections.Counter(); seg_total=0; critL=collections.defaultdict(dict)
    for l in sorted({x for p in byL for x in byL[p]}):
        for parts in ([p for p in WHAT if p in byL and l in byL[p] and p in('undo','begin','ngram','draft in','mix in, attention') or p in byL and l in byL[p] and p.startswith(('linear','full','index','select','scores','values','exchange, a'))],[p for p in WHAT if p in byL and l in byL[p] and p.startswith(('mix in, e','router','experts','exchange, e'))],[p for p in('mix in, head','head','pick') if p in byL and l in byL[p]]):
            if not parts: continue
            work=[sum(byL[p][l][q] for p in parts if not p.startswith('exchange')) for q in range(3)]; q=work.index(max(work))
            for p in parts: crit[p]+=byL[p][l][q]; critL[p][l]=round(byL[p][l][q],2)
    if not out: return sum(crit.values())
    ps=[]
    for p in WHAT:
        if p not in byL: continue
        cards=[round(sum(v[q] for v in byL[p].values()),1) for q in range(3)]; n=sum(cnt[p,l] for l in byL[p])
        f=FL.get(p) if K<=0 else None
        if p=='index scan': f=round(IDX(T['ctx'],N if K==0 else 32 if K<0 else N),1) if K<=0 else None
        if p=='index scan' and f and crit[p]<f: f=None   # floor of the old full scan; the split plane reads less
        ps.append(dict(p=p,g=GROUP[p],what=WHAT[p],n=round(n,1),cards=cards,path=round(crit[p],1),floor=f))
        part_rows.append((c,N,K,p,GROUP[p],WHAT[p],round(n,1),*cards,round(crit[p],1),f))
        for l in sorted(byL[p]): layer_rows.append((c,N,K,l,p,' + '.join(sorted(kn[p,l])),round(cnt[p,l],2),*[round(x,2) for x in byL[p][l]],critL[p].get(l)))
    C[c+' '+cs]=dict(log=T['log'],time=T['time'],c=c,N=N,K=K,ctx=T['ctx'],rounds=T['rounds'],stamp=round(stamp,2),launches=T['launches'],plain=T['plain'],prof=T['prof'],parts=ps,sum=round(sum(crit.values())),
        layers={p:{l:[round(x,1) for x in v] for l,v in byL[p].items()} for p in byL},kern={f'{l}|{p}':' + '.join(sorted(v)) for (p,l),v in kn.items()},cnt={f'{l}|{p}':round(v,2) for (p,l,*_),v in cnt.items()},seq={l:[p for p in WHAT if p in v] for l,v in order.items()})
ref={}
for (c,cs),T in traces.items():
    if T['K']<=0 and T['plain']:
        x=T['plain']['cards']*1e3; lo,hi=-1.0,6.0   # negative: the pauses between launches cost more than the stamps
        for _ in range(12):
            m=(lo+hi)/2
            if build(c,cs,T,m,False)>x: lo=m
            else: hi=m
        ref[c,cs]=lo
avg=statistics.median(ref.values()) if ref else 0
for (c,cs),T in traces.items(): build(c,cs,T,ref.get((c,cs),avg),True)
# ---- temperatures
temps={}
for p in sorted(glob.glob(L+'/*.temps'),key=os.path.getmtime):
    n=os.path.basename(p)[:-6]; T=[]
    for l in open(p):
        a=l.rstrip('\n').split('\t')
        if len(a)!=11: continue
        d={a[i]:(float(a[i+1]),float(a[i+2])) for i in(2,5,8)}
        if set(d)=={'0c','45','48'}: T.append([a[0],round(float(a[1]),1),*[x for k in('0c','45','48') for x in d[k]]])
    temps[n]=T
def w(f,head,rows):
    with open(os.path.join(H,f),'w',newline='') as h: x=csv.writer(h); x.writerow(head); x.writerows(rows)
w('runs.csv',list(runs[0]),[list(r.values()) for r in runs]); w('steps.csv',list(steps[0]),[list(r.values()) for r in steps]); w('prefill.csv',list(prefill[0]),[list(r.values()) for r in prefill]); w('quality.csv',list(quality[0]),[list(r.values()) for r in quality])
w('trace_parts.csv',['context','chats','drafts','part','group','what','launches','card0_us','card1_us','card2_us','critical_path_us','floor_us'],part_rows)
w('trace_layers.csv',['context','chats','drafts','layer','part','kernels','launches','card0_us','card1_us','card2_us','critical_path_us'],layer_rows)
w('trace_launches.csv',['context','chats','drafts','layer','part','kernel','card','groups','launches','us_with_stamp','us'],launch_rows)
w('saved_chats.csv',['log','time','prompt','drafts','tokens','save_ms','back_ms','file_ms','bytes_differ','next_tokens','next_tokens_result','result'],parks); w('exactness.csv',['log','time','tokens_compared','runs_that_differ'],exact)
w('kernel_totals_earlier.csv',['log','chats','card','kernel','groups','launches','us_a_step'],old)
w('temperatures.csv',['log','phase','second','card0_junction','card0_memory','card1_junction','card1_memory','card2_junction','card2_memory'],[(n,*r) for n,T in temps.items() for r in T])
thin={n:T if len(T)<500 else T[::2] for n,T in temps.items() if len(T)>20}
D=dict(made=time.strftime('%d %b %Y, %H:%M'),cases=C,runs=runs,steps=steps,prefill=prefill,parks=parks,exact=exact,quality=quality,temps=thin,gord=GORD,old=[r for r in old if r[6]>=100])
open(os.path.join(H,'qwen4-swarm.html'),'w').write(open(os.path.join(H,'page.html')).read().replace('/*DATA*/null',json.dumps(D,separators=(',',':')).replace('</','<\\/')))
CS='runs steps prefill quality trace_parts trace_layers trace_launches kernel_totals_earlier temperatures saved_chats exactness'.split()
with zipfile.ZipFile(os.path.join(OUT,'qwen4-swarm-data.zip'),'w',zipfile.ZIP_DEFLATED) as z:
    for f in CS: z.write(os.path.join(H,f+'.csv'),f+'.csv')
    z.write(os.path.join(H,'..','TRIALS.md'),'TRIALS.md')
    for p in logs+sorted(glob.glob(L+'/*.temps')): z.write(p,'log/'+os.path.basename(p))
print(len(runs),'runs',len(steps),'steps',len(prefill),'prefills',len(quality),'quality',len(old),'old kernels',sum(map(len,temps.values())),'temperature lines')
for k,v in C.items(): print(f"{k:12s} plain {(v['plain'] or {}).get('cards')} profiled {(v['prof'] or {}).get('cards')} ms, stamp {v['stamp']} us x {v['launches']}, critical path {v['sum']} us")

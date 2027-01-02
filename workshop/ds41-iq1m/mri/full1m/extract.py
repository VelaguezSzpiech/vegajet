#!/usr/bin/env python3
"""extract.py LOG TRACE OUT : every step, launch, RAM fetch and host mark of a stamped drafted pass -> OUT.json (for page) and OUT_*.csv.gz. Reader and charging rule = clprefill/work/steptrace/read.py, only written down. Files only."""
import sys,collections,csv,json,re,gzip,bisect,statistics as st
P='/srv/dev/projects/ds41-iq1m/clprefill/work/steptrace/'
def reader():
    s=open(P+'read.py').read()
    for a,b in (("T[j[2]]+=u; G[j[2]]+=","x.setdefault('Z',[]).append((j,u,fl,a)); T[j[2]]+=u; G[j[2]]+="),
                ("nl=collections.Counter((j[0],j[3],j[2]) for j in J);","nl=collections.Counter((j[0],j[3],j[2]) for j in J); x['J']=J; x['nl']=nl;"),
                ("elif any(p<=a<q for p,q in cop): ","elif any(p<=a<q for p,q in cop): x.setdefault('H',[]).append(('RAM copy, no card works',u,a)); "),
                ("T[k]+=u; G[k]+=u","T[k]+=u; G[k]+=u; x.setdefault('H',[]).append((k,u,a))")):
        assert s.count(a)==1,(s.count(a),a); s=s.replace(a,b)
    g={'__name__':'read'}; exec(compile(s,'read.py','exec'),g); return g
g=reader(); logf,trf,out=sys.argv[1:4]
fix=lambda s:re.sub(r'\b(p-anne|p-trial|p-immensee)(?=[\s:])',r'\1@1200',s)
log=[fix(l) for l in open(logf,errors='replace')]; tr=[fix(l) for l in open(trf)]
said=[]; ex={int(r['layer']):r for r in csv.DictReader(open(g['EX']))}
S,_=g['load'](tr,g['fields']()); R,trl=g['passes'](log); texts=list(dict.fromkeys(x['text'] for _,x in sorted(S.items())))
D={}
gz=lambda n:csv.writer(gzip.open(f'{out}_{n}.csv.gz','wt',newline=''))
wl=gz('launches'); wl.writerow(['text','position','rows','card','layer','block','kernel','work_items','start_us','length_us','decided_the_step_us','floor_us'])
wr=gz('ram'); wr.writerow(['text','position','rows','layer','expert','card','MB','use','copy_start_us','copy_end_us','wanted_us','ready_us','waited_us'])
wm=gz('marks'); wm.writerow(['text','position','rows','mark','at_us'])
wp=gz('steps'); hp=None
LOOK=collections.defaultdict(dict)
for l in log:
    m=re.match(r'SPEC LOOK (\S+) (\S+) s=(\d+) (.*)',l)
    if m: LOOK[m[1],m[2]][int(m[3])]=dict(re.findall(r'(\w+)=(\S+)',m[4]))
q=lambda v,p:sorted(v)[min(len(v)-1,int(p*len(v)))]
for t in texts:
    X=[S[i] for i in sorted(S) if S[i]['text']==t]; pas=[r for r in R if r['text']==t]; msgs=[]
    try: ok,_top=g['judge'](t,X,0,trl,[r for r in pas if not r['arm'].startswith('plain')],ex,msgs.append); why=None
    except g['Bad'] as e: ok=False; why=str(e)
    if why and any('T' not in x for x in X): print(t,'NOT READ:',why); D[t]=dict(bad=why); continue
    d=dict(ok=ok,why=why,rule=[m.strip() for m in msgs if 'steps,' in m or 'RULE' in m],n=len(X)); t0s=[x['o']-x['wall']*1e3 for x in X]
    steps=[]; LB=collections.defaultdict(lambda:collections.defaultdict(float)); LG=collections.defaultdict(lambda:collections.defaultdict(float)); OWN=collections.defaultdict(lambda:collections.defaultdict(float)); KER=collections.defaultdict(list); KC=collections.Counter(); LKG=collections.Counter(); BUSY=collections.defaultdict(list); real={}
    LR=collections.defaultdict(lambda:[0,0,0.,0]) # layer: fetches, waited, us, first
    blocks=sorted({b for x in X for b in x['T']})
    lk=LOOK.get((next((r['arm'] for r in pas if r['arm'].endswith('-trace')),''),t),{})
    for i,(x,t0) in enumerate(zip(X,t0s)):
        m=x['m']; dec=collections.Counter(); flo={}
        for j,u,fl,a in x['Z']:
            dec[id(j)]+=u; flo[id(j)]=fl; dd=(j[5]-j[4])/1e3; lay=-1 if j[2].startswith('draft') else j[3]; ga=u*(1-fl/dd) if dd>0 else 0
            LB[m][j[2],lay]+=u; LG[m][j[2],lay]+=ga; KC[j[1],j[2],m]+=u; LKG[j[1],j[2],m]+=ga
        c0=sorted((j[4],j[3]) for j in x['J'] if j[0]==0 and not j[2].startswith('draft')); ks=[a for a,_ in c0]
        for k,u,a in x.get('H',[]):
            z=bisect.bisect_right(ks,a)-1; lay=-1 if k in('host: around','host: draft part') or z<0 else c0[z][1]; LB[m][k,lay]+=u; LG[m][k,lay]+=u
        busy=[0,0,0]; wait=[0,0,0]; L=[]
        for j in sorted(x['J'],key=lambda j:(j[0],j[4])):
            dd=(j[5]-j[4])/1e3; lay=-1 if j[2].startswith('draft') else j[3]; s_=(j[4]-t0)/1e3
            if j[1]=='p2p_wait_m6': wait[j[0]]+=dd
            KER[j[1],j[2],j[0],m].append(dd); OWN[m][j[2],lay,j[0]]+=0 if j[1]=='p2p_wait_m6' else dd
            wl.writerow([t,x['pos'],m,j[0],lay,j[2],j[1],j[7],f'{s_:.2f}',f'{dd:.2f}',f'{dec[id(j)]:.2f}',f"{flo[id(j)]:.2f}" if id(j) in flo and not j[2].startswith('draft') else '']); L.append([j[0],lay,j[1],j[2],round(s_,1),round(dd,1),round(dec[id(j)],1)])
        for r in (0,1,2):
            iv=sorted((j[4],j[5]) for j in x['J'] if j[0]==r and j[1]!='p2p_wait_m6'); e=0; u=0
            for a,b in iv:
                a=max(a,e,t0); 
                if b>a: u+=b-a; e=b
            busy[r]=u/1e3
        for r in (0,1,2): BUSY[m,r].append(100*busy[r]/x['wall'])
        ww=0; nw=0
        for c in x['R']:
            w=(c[9]-c[8])/1e3 if c[9]>c[8] else 0; w=w if w>5 else 0; e=LR[c[0]]; e[0]+=1; e[1]+=w>0; e[2]+=w; e[3]+=c[4]=='first'; ww+=w; nw+=w>0
            wr.writerow([t,x['pos'],m,c[0],c[1],c[2],round(c[3]/1e6,3),c[4],*[f'{(v-t0)/1e3:.1f}' if v else '' for v in (c[6],c[7],c[8],c[9])],f'{w:.1f}'])
        for a,v in x['M']: wm.writerow([t,x['pos'],m,a,f'{(v-t0)/1e3:.1f}'])
        o=lk.get(i+1,{}); ref=[p['s'][i][3]/1e3 if i<len(p['s']) and p['s'][i][1:3]==(m,x['keep']) else None for p in pas if p['arm'].startswith('dspark') and not p['arm'].endswith('-trace')]
        row=dict(pos=x['pos'],rows=m,kept=x['keep'],offered=x['dr'],ms=round(x['wall']/1e3,3),ms_no_stamps_1=ref[0] if ref else None,ms_no_stamps_2=ref[1] if len(ref)>1 else None,ram=x['nr'],ram_waited=nw,ram_wait_ms=round(x['rw']/1e3,3),engram_ms=round(x['eng']/1e3,3),
            draft_put_ms=round(x['draft'][0]/1e3,3) if x['dr'] else 0,draft_cards_ms=round(x['draft'][1]/1e3,3) if x['dr'] else 0,draft_read_ms=round(x['draft'][2]/1e3,3) if x['dr'] else 0,busy0=round(100*busy[0]/x['wall'],1),busy1=round(100*busy[1]/x['wall'],1),busy2=round(100*busy[2]/x['wall'],1),wait0_us=round(wait[0]),wait1_us=round(wait[1]),wait2_us=round(wait[2]),
            launches=len(x['J']),host_gap_ms=float(o.get('gaps_ms',0) or 0),host_cpu=o.get('cpu',''),parts={b:round(x['T'][b]) for b in blocks if x['T'][b]})
        if hp is None: hp=[k for k in row if k!='parts']; ALLB=list(blocks); wp.writerow(['text',*hp,*[b+'_us' for b in ALLB]])
        wp.writerow([t,*[row[k] for k in hp],*[row['parts'].get(b,0) for b in ALLB]]); assert set(blocks)<=set(ALLB),set(blocks)-set(ALLB)
        steps.append(row); real.setdefault(m,[]).append((x['wall'],i,L,[[c[0],c[1],c[2],round((c[6]-t0)/1e3,1),round((c[7]-t0)/1e3,1),c[4]] for c in x['R']],[[a,round((v-t0)/1e3,1)] for a,v in x['M'] if a in('draft begin','enqueued','cards over','draft read','verify','verify over','end')]))
    d['steps']=steps; cnt=collections.Counter(x['m'] for x in X); d['cnt']=cnt
    d['parts']={m:{b:[round(sum(x['T'][b] for x in X if x['m']==m)/cnt[m],1),round(sum(x['G'][b] for x in X if x['m']==m)/cnt[m],1)] for b in blocks} for m in cnt}
    d['layers']={m:[[b,l,round(v/cnt[m],1),round(LG[m][b,l]/cnt[m],1)] for (b,l),v in sorted(LB[m].items())] for m in cnt}
    d['own']={m:[[b,l,r,round(v/cnt[m],1)] for (b,l,r),v in sorted(OWN[m].items())] for m in cnt}
    d['kernels']=[[k,b,r,m,round(len(v)/cnt[m],2),round(st.mean(v),2),round(q(v,.5),2),round(q(v,.95),2),round(max(v),2),round(sum(v)/cnt[m],1)] for (k,b,r,m),v in sorted(KER.items())]
    d['kdec']=[[k,b,m,round(v/cnt[m],1),round(LKG[k,b,m]/cnt[m],1)] for (k,b,m),v in sorted(KC.items())]
    d['ram']=[[l,*[round(z,1) for z in LR[l]]] for l in sorted(LR)]
    d['busy']={f'{m}.{r}':round(st.mean(v),1) for (m,r),v in BUSY.items()}
    d['real']={}
    for m,v in real.items():
        v.sort(key=lambda z:z[0]); w,i,L,C,M=v[(len(v)-1)//2]; ns=sorted({z[2] for z in L}); bs=sorted({z[3] for z in L}); d['real'][m]=dict(pos=steps[i]['pos'],ms=round(w/1e3,2),kept=steps[i]['kept'],names=ns,blocks=bs,L=[[z[0],z[1],ns.index(z[2]),bs.index(z[3]),*z[4:]] for z in L],ram=C,marks=M)
    d['passes']=[]
    for l in log:
        z=re.match(r'MEASURED SPEC (\S+) (\S+) prompt=(\d+) tokens=(\d+) steps=(\d+) raw=(\d+) tok/step=([\d.]+) ms/token=([\d.]+) tok/s=([\d.]+) .*kept=(\S+)',l)
        if z and z[2]==t: d['passes'].append([z[1],int(z[4]),int(z[5]),float(z[7]),float(z[8]),float(z[9]),z[10]])
        z=re.match(r'MEASURED SPEC counts (\S+) (\S+): .*per word RAM experts ([\d.]+), wait (\d+) us',l)
        if z and z[2]==t: d['passes'][-1]+=[float(z[3]),int(z[4])]
    tot=sum(x['wall'] for x in X); chk=sum(v for m in LB for v in LB[m].values()); assert abs(chk-tot)<1e-3*tot,(t,chk,tot)
    print(t,d['rule'],'steps',len(X),'launches',sum(len(x['J']) for x in X),'ram',sum(len(x['R']) for x in X),'layers add up to the step:',round(chk/tot,6)); D[t]=d
json.dump(D,open(out+'.json','w'),separators=(',',':'))

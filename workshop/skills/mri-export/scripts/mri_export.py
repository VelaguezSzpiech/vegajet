#!/usr/bin/env python3
"""mri_export.py [config.json]   Full view of a measured timeline (MRI): mri.html and csv files in the current folder. Reads logs only."""
import re,json,csv,collections,os,sys,time
FM={16:'IQ2_XXS',22:'IQ2_S',18:'IQ3_XXS',21:'IQ3_S',23:'IQ4_XS'}
HERE=os.path.dirname(os.path.abspath(__file__)); X=json.load(open(sys.argv[1] if len(sys.argv)>1 else 'config.json')); C=X['cards_dir'].rstrip('/')+'/'; GBS=X['gbs']; PLAIN=X['plain_us']
lay={int(a[0]):[int(v) for v in a[1:6]] for a in map(str.split,open(X['layer_bytes']))} if X.get('layer_bytes') else {}
def mri(f,rows=None,case=None):
    o=[]
    for l in open(f,errors='replace'):
        m=re.match(r'MRI layer=(-?\d+) part=(.*?) card=(\d) us=([\d.]+) launches=([\d.]+)',l)
        if not m: continue
        d=dict(re.findall(r'(\w+)=(\S+)',l))
        if rows and (d.get('rows')!=str(rows) or d.get('case')!=case): continue
        o.append((int(m[1]),m[2],int(m[3]),float(m[4]),float(m[5])))
    return o
def joined(M):                                                 # parts that are one launch in one of the two traces: one part in both
    t=collections.defaultdict(lambda:[0,0])
    for l,p,c,u,n in M: x=t[l,X['merge_parts'].get(p,p),c]; x[0]+=u; x[1]+=n
    return [(l,p,c,u,n) for (l,p,c),(u,n) in t.items()]
A=joined(mri(C+X['trace'])); B=joined(mri(C+X['before'])) if X.get('before') else []
if not A: sys.exit('no MRI lines in '+C+X['trace']+': run the engine with --profile (one text: --profile-case NAME)')
F4=X.get('four_tokens'); K4={c:mri(C+F4['log'],4,c) for c in F4['cases']} if F4 else {}
FL=X['floors']                                               # us a step at the best memory speed, DERIVED
FQ=X['floor_q_a']                                          # both q_a forms together
ORDER=X['order']
WHAT=X['what']
KER={}
NEW=X['kernels']
for l in open(X['order_file']):
    m=re.match(r'USE (\S+) (\d+) \S+ \| (.*?) \| .* layer (\d+)',l)
    if m and m[3] not in X['skip_kernel_parts']: KER[(int(m[4]) if int(m[4])<42 else -1, m[3].replace(' ','_'))]=(NEW.get(m[1],m[1]),int(m[2]))
def table(M):
    t=collections.defaultdict(dict)
    for l,p,c,u,n in M: t[p].setdefault(l,[0,0,0])[c]=u
    return t
tA,tB=table(A),table(B)
STAMP=X.get('stamp_us') or (sum(max(v) for L in tA.values() for v in L.values())-PLAIN)/sum(n for l,p,c,u,n in A if c==0)
CNT=collections.Counter()
for l,p,c,u,n in A:
    if c==0: CNT[l,p]+=n
SEQ=collections.defaultdict(list)
for x in open(X['order_file']):
    m=re.match(r'USE (\S+) (\d+) \S+ \| (.*?) \| .* layer (\d+)',x)
    if m and m[3].replace(' ','_') not in SEQ[int(m[4])]: SEQ[int(m[4])].append(m[3].replace(' ','_'))
parts=[]
missing=[p for p in tA if p not in ORDER]
if missing: sys.exit('parts without a place in "order": '+', '.join(missing))
for p in ORDER:
    if p not in tA: continue
    L=tA[p]; per=[sum(v[c] for v in L.values()) for c in range(3)]; worst=sum(max(v) for v in L.values()); n=round(sum(CNT[l,p] for l in L))
    if p=='expert_gate/up' and lay: fl=sum(16*lay[l][3] for l in L)/(GBS*1e3)
    elif p=='expert_down' and lay: fl=sum(16*lay[l][4] for l in L)/(GBS*1e3)
    elif p.startswith('q_a'): fl=FQ*len(L)/42
    else: fl=FL.get(p)
    ly=len(L)
    b=sum(max(v) for v in tB.get(p,{}).values())
    parts.append(dict(p=p,what=WHAT.get(p,''),n=n,cards=[round(x,1) for x in per],worst=round(worst,1),net=round(max(worst-STAMP*n,0),1),floor=None if fl is None else round(fl,1),b=round(b,1),one=round(worst/n,2),skew=round(sum(max(v)-min(v) for v in L.values()),1)))
layers={p:{l:v for l,v in L.items()} for p,L in tA.items()}
kern={f'{l}|{p}':KER.get((l,p)) or KER.get((l,p.replace('_',' '))) for p in tA for l in tA[p]}
k4={}
for c,M in K4.items():
    t=table(M); k4[c]={p:round(sum(max(v) for v in L.values()),1) for p,L in t.items()}
ex=collections.defaultdict(list)
for l in open(C+F4['log'],errors='replace') if F4 else ():
    m=re.match(r'EXPERTS rows=4 .*case=code layer=(\d+) card=(\d) distinct=([\d.]+)',l)
    if m: ex[int(m[1])].append(float(m[3]))
exp=[]
for l in sorted(lay) if 'expert_gate/up' in tA else ():
    if l not in tA['expert_gate/up']: continue
    g,d=max(tA['expert_gate/up'][l]),max(tA['expert_down'][l]); gb,db=16*lay[l][3],16*lay[l][4]
    exp.append(dict(l=l,gf=FM[lay[l][0]]+('' if lay[l][0]==lay[l][1] else '+'+FM[lay[l][1]]),df=FM[lay[l][2]],g=g,d=d,gmb=round(gb/1e6,2),dmb=round(db/1e6,2),ggb=round(gb/1e3/(g-STAMP)),dgb=round(db/1e3/(d-STAMP)),dist=round(max(ex[l]),1) if ex.get(l) else None))
runs=[]
short=lambda s:re.sub(r'^\S*?gu64','base',s).replace('@card@lines','')
for f in X['runs']:
    if not os.path.exists(C+f+'.log'): continue
    for l in open(C+f+'.log',errors='replace'):
        m=re.match(r'MEASURED entry (\d+) (\S+) case (\S+), NEW tokens: (\d+) steps, median ([\d.]+) us on the cards, token to token ([\d.]+)',l)
        if m: runs.append(dict(run=f,entry=int(m[1]),arm=short(m[2]),case=m[3],kind='raw',us=float(m[6]),toks=round(1e6/float(m[6]),1)))
        m=re.match(r'MEASURED SPEC entry (\d+) (\S+) case (\S+): .*?, ([\d.]+) us per token = ([\d.]+) tok/s; accepted ([\d.]+)',l)
        if m: runs.append(dict(run=f,entry=int(m[1]),arm=short(m[2]),case=m[3],kind='drafts',us=float(m[4]),toks=float(m[5]),acc=float(m[6])))
waits=[]
for l in open(C+X['waits_log'],errors='replace') if X.get('waits_log') else ():
    m=re.match(r'MEASURED entry (\d+) (\S+) case (\S+),',l)
    if m: cur=(int(m[1]),short(m[2]),m[3])
    m=re.match(r'MEASURED wait for rows before layer (\d+), new tokens: median (\d+) us, worst (\d+) us; released (\d+) us.*for (\d+) us \(median',l)
    if m: waits.append(dict(arm=cur[1],entry=cur[0],case=cur[2],layer=int(m[1]),wait=int(m[2]),worst=int(m[3]),released=int(m[4]),idle=int(m[5])))
FC=X['forecasts']; SENS=X['simulator']
launches=[[l,p,round(CNT[l,p]),*(KER.get((l,p)) or ('',0)),*tA[p][l],*(tB.get(p,{}).get(l) or [None]*3)] for p in tA for l in tA[p]]
launches.sort(key=lambda x:(x[0] if x[0]>=0 else 99, SEQ[x[0]].index(x[1]) if x[1] in SEQ[x[0]] else 50))
D=dict(all=launches,seq=SEQ,cnt={f'{l}|{p}':round(v) for (l,p),v in CNT.items()},parts=parts,layers=layers,kern=kern,k4=k4,exp=exp,runs=runs,waits=waits,fc=FC,sens=SENS,order=[p['p'] for p in parts],stamp=STAMP,plain=PLAIN,page=X['page'],model=X['model'],beforelog=X.get('before'),made=time.strftime('%d %b %Y, %H:%M'))
def w(name,head,rows):
    with open(name,'w',newline='') as h: c=csv.writer(h); c.writerow(head); c.writerows(rows)
w('mri_layers.csv',['run','layer','part','card','us_with_stamp','kernel','waves'],[(r,l,p,c,u,*(KER.get((l,p)) or KER.get((l,p.replace('_',' '))) or ('',''))) for r,M in ((X['trace'],A),(X.get('before'),B)) for l,p,c,u,n in M])
w('mri_parts.csv',['part','what','launches','card0_us','card1_us','card2_us','slowest_card_us','net_of_stamps_us','floor_us','before_us','us_a_launch','card_skew_us'],[(x['p'],x['what'],x['n'],*x['cards'],x['worst'],x['net'],x['floor'],x['b'],x['one'],x['skew']) for x in parts])
w('mri_experts.csv',['layer','gate_up_format','down_format','gate_up_us','down_us','gate_up_MB_a_card','down_MB_a_card','gate_up_GBs','down_GBs','distinct_experts_4_tokens'],[tuple(x.values()) for x in exp])
w('mri_4_tokens.csv',['case','layer','part','card','us_with_stamp'],[(c,l,p,k,u) for c,M in K4.items() for l,p,k,u,n in M])
w('runs.csv',['run','entry','arm','case','kind','us_per_token','tok_s','accepted_drafts'],[(r['run'],r['entry'],r['arm'],r['case'],r['kind'],r['us'],r['toks'],r.get('acc','')) for r in runs])
w('simulator_what_if.csv',['launch','today_us','change','us'],[(n,b,k,v) for n,b,d in SENS for k,v in d.items()])
open('mri.html','w').write(open(os.path.join(HERE,'page.html')).read().replace('/*DATA*/null',json.dumps(D,separators=(',',':'))))
print('sum',round(sum(p['worst'] for p in parts)),'net',round(sum(p['net'] for p in parts)),'floor',round(sum(p['floor'] or 0 for p in parts)),'launches',sum(p['n'] for p in parts)); print([ (p['p'],p['net'],p['floor']) for p in parts]); print(len(runs),len(waits),sum(v is None for v in kern.values()), [k for k,v in kern.items() if v is None][:12])

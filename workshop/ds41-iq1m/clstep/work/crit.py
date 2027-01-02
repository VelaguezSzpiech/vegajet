#!/usr/bin/env python3
"""crit.py FILE.tsv ROWS [--layer L] [--top N]   critical path of the decode step from VJ_STEP_TIMELINE packet times.
Walks back from the end of the step: every microsecond belongs to one kernel, one gap between launches, one flag handover
or one host span, so the parts add up to the step. Averages over all recorded steps of that width."""
import sys,collections,statistics as st
f,rows=sys.argv[1],int(sys.argv[2]); opt=sys.argv[3:]; top=int(opt[opt.index('--top')+1]) if '--top' in opt else 45
arm=int(opt[opt.index('--arm')+1]) if '--arm' in opt else 0
lay=int(opt[opt.index('--layer')+1]) if '--layer' in opt else None
steps=collections.defaultdict(lambda:dict(M=[],C={},P=collections.defaultdict(list)))
on=False
for l in open(f):
    t=l.rstrip('\n').split('\t')
    if t[0]=='M':
        cur=(int(t[1]),int(t[2]))
        steps[cur]['M'].append((t[3],int(t[4])))
    elif t[0]=='C': steps[cur]['C'][int(t[2])]=tuple(map(int,t[3:7]))
    else: steps[cur]['P'][int(t[2])].append(t[3:])
MHZ=25.0 # measured from the clock ioctl (clmri trace a: 25.000)
short=lambda n:n.replace('vj_ds41_iq1m_','').replace('_f32','')
class K: __slots__='r i n s e enq hdr layer part pubs db host wait'.split()
def load(S):
    M=[(a,b/1e3) for a,b in S['M']]; t0=M[0][1]; M=[(a,b-t0) for a,b in M]
    marks={k:[b for a,b in M if a==k] for k in {a for a,_ in M}}
    Q={}
    for r,ps in S['P'].items():
        g0,h0,g1,h1=S['C'][r]; mhz=MHZ; off=((h0/1e3-g0/mhz)+(h1/1e3-g1/mhz))/2
        q=[]
        for p in ps:
            k=K(); k.r=r;k.i=int(p[0]);k.n=short(p[1]);k.hdr=int(p[5]);k.enq=int(p[6])/1e3-t0
            k.s=int(p[7])/mhz+off-t0; k.e=int(p[8])/mhz+off-t0; k.pubs=[];k.layer=-1;k.part='';k.db=0;k.host=None;k.wait=False
            if k.n=='BARRIER': k.s=k.e=None
            q.append(k)
        Q[r]=q
    return M,marks,Q
def link(M,marks,Q):
    ce,hr,rs=marks.get('chain_enqueued',[]),marks.get('host_ready',[]),marks.get('routed_submitted',[])
    nl=len(ce)
    allm=sorted(b for _,b in M)
    for r,q in Q.items():
        for k in q:
            if k.s is None: continue
            k.db=next((b for b in allm if b>=k.enq),k.enq)
            for l in range(nl):
                if k.enq<ce[l] and (l==0 or k.enq>hr[l-1]): 
                    # packets between host_ready[l-1] and routed submit are routed work of l-1
                    nxt=[x for x in rs if hr[l-1]<x<ce[l]] if l else []
                    if l and (k.enq<nxt[0] if nxt else False): k.layer,k.part=l-1,'routed'
                    else: k.layer,k.part=l,'chain'
                    break
            else:
                k.layer,k.part=nl-1,'routed'
    by=collections.defaultdict(list)
    for r,q in Q.items():
        for k in q:
            if k.s is not None: by[(r,k.layer,k.part)].append(k)
    for l in range(nl):
        c0=by[(0,l,'chain')]; py=[k for k in c0 if k.n in('post_y_m6','post_hc_m6','post_y','post_hc')][-2:]
        if len(py)<2: continue
        prep=next((k for k in c0 if k.n=='prepare_m6'),None); pubs=[k for k in c0 if k.n=='p2p_pub_m6']
        sel=[k for k in pubs if any(x.n=='idx_select_m6' and x.i<k.i for x in c0)]; att=[k for k in pubs if k not in sel]
        for r in (1,2):
            c=by[(r,l,'chain')]; w=[k for k in c if k.n=='p2p_wait_m6']
            if len(w)<2: continue
            w[0].pubs=[att[0] if att else prep]; w[-1].pubs=[py[1]]
            if len(w)==3 and sel: w[1].pubs=[sel[0]]
            for x in w: x.wait=True
            last=[k for k in c if k.i<w[-1].i][-1]; py[1].pubs.append(last); py[1].wait=True
            if l:
                rt=by[(r,l-1,'routed')]
                if rt and py[0].db>rt[-1].enq: py[0].pubs.append(rt[-1]); py[0].wait=True
    return by,nl
SH=[]
def calib(M,marks,Q,by,nl):
    # clock ioctl pairs are tens of us off: shift each card so that flag waits end when their publisher ends (15th percentile = 0),
    # then all cards so that host_ready follows the logits gtt_pub
    def q(v,p): v=sorted(v); return v[int(p*(len(v)-1))]
    sh={0:0.}
    for r in (1,2):
        v=[k.e-k.pubs[0].e for k in Q[r] if k.s is not None and k.wait and k.pubs and k.e-k.s>8 and k.pubs[0].r==0]
        sh[r]=-q(v,.15) if v else 0.
        for k in Q[r]:
            if k.s is not None: k.s+=sh[r]; k.e+=sh[r]
    hr=marks['host_ready']; v=[]
    for l in range(min(nl,len(hr))):
        g=[x for x in by[(0,l,'chain')] if x.n=='gtt_pub_m6']
        if g: v.append(hr[l]-g[-1].e)
    h=q(v,.05)-.5
    for z in Q.values():
        for k in z:
            if k.s is not None: k.s+=h; k.e+=h
    SH.append((round(sh[1],1),round(sh[2],1),round(h,1),round(q(v,.5)-h,1),round(q(v,.9)-h,1)))
def walk(M,marks,Q):
    by,nl=link(M,marks,Q); calib(M,marks,Q,by,nl); T=marks['end'][0]; hr,ce=marks['host_ready'],marks['chain_enqueued']
    acc=collections.Counter(); perl=collections.Counter()
    seg=[]
    def add(w,a,b,l,r): 
        if b>a: acc[w]+=b-a; perl[(l,w)]+=b-a; seg.append((a,b,r,l,w))
    pk=[k for q in Q.values() for k in q if k.s is not None]
    last=max(pk,key=lambda k:k.e); t=T
    add('host: end of step after last kernel',last.e,t,99,'H'); k=last; t=min(k.e,T); n=0
    qi={r:{k.i:j for j,k in enumerate(q)} for r,q in Q.items()}
    while n<20000:
        n+=1; tag='%s'%k.n+('' if k.part!='routed' else ' [routed]')
        pub=max(k.pubs,key=lambda p:p.e) if k.pubs else None
        if pub is not None and pub.e>k.s:
            a=min(pub.e,t); add('flag %s -> %s'%(pub.n,tag),a,t,k.layer,k.r); k=pub; t=a; continue
        add('kernel r%s %s'%('0' if k.r==0 else 'P',tag),k.s,t,k.layer,k.r); t=min(t,k.s)
        q=Q[k.r]; j=qi[k.r][k.i]; prev=[x for x in q[max(0,j-6):j] if x.s is not None]
        p=max(prev,key=lambda x:x.e) if prev else None
        if not (k.hdr>>8&1) and prev: p=min(prev[-1:],key=lambda x:x.e); add('parallel launch',p.s,t,k.layer,k.r); t=min(t,p.s); k=p; k_e=t; continue
        if p is None or k.enq>p.e: # queue was empty: host is the cause
            db=k.enq; add('host: enqueue to launch',db,t,k.layer,k.r); t=min(t,db)
            h=[x for x in hr if x<=db]; rs=marks['routed_submitted']
            if h:
                r1=next((x for x in rs if x>=h[-1]),None)
                if db<=(r1 if r1 is not None else 1e18) and db-h[-1]<60 or (r1 is not None and 0<=db-r1<40):
                    add('host: ready to enqueue [%s]'%k.part,h[-1],t,k.layer,'H'); t=min(t,h[-1])
                    g=[x for x in by[(0,len(h)-1,'chain')] if x.n=='gtt_pub_m6'][-1]
                    add('host: logits visible after gtt_pub',g.e,t,g.layer,'H'); t=min(t,g.e); k=g; continue
            c=[x for x in pk if x.e<=db and x.i!=k.i]
            if not c: add('host: before first launch',0,t,-1,'H'); break
            p2=max(c,key=lambda x:x.e); add('host: idle until next submit (> %s)'%tag,p2.e,t,k.layer,'H'); k=p2; t=min(t,p2.e); continue
        add('gap r%s %s > %s'%('0' if k.r==0 else 'P',p.n,tag),p.e,t,k.layer,k.r); t=min(t,p.e); k=p
    return T,acc,perl,seg
res=[]
for (s,m),S in steps.items():
    if m!=rows or s//1000!=arm: continue
    M,marks,Q=load(S); res.append((walk(M,marks,Q),M,marks,Q))
res.sort(key=lambda x:x[0][0]); res=res[:max(1,len(res)*3//4)]
N=len(res); T=sum(x[0][0] for x in res)/N; A=collections.Counter()
for x in res:
    for k,v in x[0][1].items(): A[k]+=v/N
print('clock shifts r1 r2 host, ready delay p50 p90:',SH[:3])
print(f'steps={N} step={T:.0f} us, parts add up to {sum(A.values()):.0f} us')
G=collections.Counter()
for k,v in A.items(): G[k.split()[0].rstrip(':')]+=v
print('  '.join(f'{k}={v:.0f}' for k,v in G.most_common()))
for k,v in A.most_common(top): print(f'{v:8.1f} us  {v/T*100:5.1f}%  {k}')
print('\nper kernel, all launches (mean per step): rank, name, launches, busy us, mean us')
B=collections.defaultdict(lambda:[0,0.])
for x in res:
    for r,q in x[3].items():
        for k in q:
            if k.s is not None: b=B[(r,k.n+(' R' if k.part=='routed' else ''))]; b[0]+=1/N; b[1]+=(k.e-k.s)/N
for (r,n),(c,b) in sorted(B.items(),key=lambda z:(z[0][0],-z[1][1])): print(f'r{r} {n:36s} {c:6.1f} {b:8.0f} {b/c:7.2f}')
if lay is not None:
    x=res[len(res)//2]
    print(f'\nlayer {lay} of one step, us from step start')
    al=[k for q in x[3].values() for k in q if k.s is not None and k.layer==lay]; b0=min(k.s for k in al)
    for k in sorted(al,key=lambda k:(k.r,k.i)): print(f'r{k.r} {k.s-b0:8.1f} {k.e-b0:8.1f} {k.e-k.s:7.1f}  b{k.hdr>>8&1} acq{k.hdr>>9&3} {k.n} {k.part}')
    print([ (a,round(b-b0,1)) for a,b in x[1] if b0-60<b<b0+600])
    for a,b,r,l,w in sorted(x[0][3]):
        if l==lay: print(f'  path {a-b0:8.1f} {b-b0:8.1f} {b-a:7.1f} r{r} {w}')

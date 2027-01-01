#!/usr/bin/env python3
"""vj_step_crit.py FILE.tsv ROWS [--layer L] [--top N] [--arm A] [--pairs] [--near MS]
Critical path of a step past 65,536 positions. Copy of clmri/src/tools/vj_step_crit.py, which refuses these steps (32 of 40 marks) and stays as it is.
Why they looked incomplete: from 32,768 visible rows on, the eight index layers do not run as one chain. They run attn_site, the index scan and
chain_after_site, with the host waiting in between. chain_after_site sets no marks, and the push of the experts of such a layer and of the layer
before it sets none either. The launches of attn_site are prebuilt and carry no time signal: the trace shows them as BARRIER.
complete() puts the missing marks where the enqueue times (measured, same host clock) show them and refuses every other pattern:
  chain_enqueued    last enqueue of the chain       routed_submitted  last enqueue of the experts
  host_ready        first enqueue of the experts minus the median of (that enqueue - host_ready) in the 32 marked layers: DERIVED
Time in which only prebuilt launches without a signal ran is called "untraced", never kernel or host.
Based on clstep/work/crit.py.
--pairs splits parallel launch by adjacent packet names and earlier packet busy vs tail.
These are start-to-start spans, not simultaneous busy time or guaranteed savings.
Walks back from the end of the step: every microsecond belongs to one kernel, one gap between launches, one flag handover
or one host span, so the parts add up to the step. Averages the fastest three quarters of the recorded steps of that width,
or with --near MS exactly those within 2 percent of MS, the median of an untraced paired run of the same build."""
import sys,collections,statistics as st
f,rows=sys.argv[1],int(sys.argv[2]); opt=sys.argv[3:]; top=int(opt[opt.index('--top')+1]) if '--top' in opt else 45
arm=int(opt[opt.index('--arm')+1]) if '--arm' in opt else 0
near=float(opt[opt.index('--near')+1]) if '--near' in opt else None
lay=int(opt[opt.index('--layer')+1]) if '--layer' in opt else None
steps=collections.defaultdict(lambda:dict(M=[],C={},P=collections.defaultdict(list)))
on=False
for l in open(f):
    t=l.rstrip('\n').split('\t')
    if t[0]=='M':
        cur=(int(t[1]),int(t[2]))
        if t[3]=='begin' and steps[cur]['M']:
            raise ValueError(f'duplicate step {cur}; check grouped arm numbering')
        steps[cur]['M'].append((t[3],int(t[4])))
    elif t[0] in ('C','P') and int(t[1])==cur[0]:
        r=int(t[2])
        if t[0]=='C': steps[cur]['C'][r]=tuple(map(int,t[3:7]))
        else: steps[cur]['P'][r].append(t[3:])
    else: raise ValueError('unexpected timeline record')
INDEX_LAYERS=(2,8,14,20,24,28,32,36)
MHZ=25.0 # measured from the clock ioctl (clmri trace a: 25.000)
# '@vram' only marks code residence, not another kernel
short=lambda n:n.removesuffix('@vram').replace('vj_ds41_iq1m_','').replace('_f32','')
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
POST = {'post_y_m6','post_hc_m6','post_y','post_hc','state_post_y'}

ROUTERS = ('bf16_', 'state_router')
FUSED_PUB = {'state_router', 'bf16_row1_pub_m1'}

def router_publisher(by, layer):
    # The router runs on card 0 behind the second post, or on card 1 (router1)
    # behind the last wait for that post. state_router also runs compressor
    # products and gtt_pub also moves attention output, so only the packets
    # behind that point count: a fused router publishes itself, otherwise the
    # next gtt_pub on the same card does.
    chain = by[0,layer,'chain']
    posts = [k.i for k in chain if k.n in POST]
    if len(posts) != (1 if layer in INDEX_LAYERS else 2): # the first post of an index layer is prebuilt, not in the trace
        raise ValueError(f'layer {layer}: expected two rank-zero posts, got {len(posts)}')
    found = []
    for rank in (0, 1, 2):
        chain = by[rank,layer,'chain']
        start = posts[-1]
        if rank:
            waits = [k.i for k in chain if k.n == 'p2p_wait_m6']
            if not waits: continue
            start = waits[-1]
        tail = [k for k in chain if k.i > start]
        routers = [k for k in tail if k.n.startswith(ROUTERS)]
        if not routers: continue
        if len(routers) != 1:
            raise ValueError(f'layer {layer}: {len(routers)} routers on card {rank}')
        if routers[0].n in FUSED_PUB:
            found.append(routers[0]); continue
        pubs = [k for k in tail if k.i > routers[0].i and k.n == 'gtt_pub_m6']
        if len(pubs) != 1:
            raise ValueError(f'layer {layer}: ambiguous or absent host_ready publisher')
        found.append(pubs[0])
    if len(found) != 1:
        raise ValueError(f'layer {layer}: ambiguous or absent host_ready publisher')
    return found[0]


def complete(M,marks,Q):
    """Adds the marks of the index layers. Raises on any pattern other than the one described above."""
    ce,hr,rs=marks['chain_enqueued'],marks['host_ready'],marks['routed_submitted']
    if (len(ce),len(hr),len(rs))!=(32,32,24): raise ValueError(f'marks {len(ce)}/{len(hr)}/{len(rs)}, a long step has 32/32/24')
    plain=[l for l in range(40) if l not in INDEX_LAYERS]
    CE=dict(zip(plain,ce)); HR=dict(zip(plain,hr))
    RS=dict(zip([l for l in plain if l+1 not in INDEX_LAYERS],rs))
    allk=sorted((k for q in Q.values() for k in q if k.s is not None),key=lambda k:k.enq)
    lag=[]
    for l in RS:
        if not HR[l]<RS[l]<CE.get(l+1,1e18): raise ValueError(f'layer {l}: marks out of order')
        first=[k.enq for k in allk if HR[l]<k.enq<RS[l]]
        if not first: raise ValueError(f'layer {l}: no expert launches')
        lag.append(first[0]-HR[l])
    lag=st.median(lag)
    for l in INDEX_LAYERS:
        end=CE[l+1]; part={}
        for r,q in Q.items():
            # one batch of the card, between the router of l-1 and the chain of l+1, holds the chain and the experts of layer l
            runs,v=[],[]
            for k in q+[None]:
                if k is not None and k.s is not None: v.append(k); continue
                if v and v[0].enq>HR[l-1] and v[-1].enq<end and any(x.n.startswith('csa_m') for x in v): runs.append(v)
                v=[]
            if len(runs)!=1: raise ValueError(f'layer {l} card {r}: {len(runs)} batches with an attention core, one expected')
            part[r]=runs[0]
        e=sorted(k.enq for v in part.values() for k in v); gap,x=max((y-x,x) for x,y in zip(e,e[1:]))
        others=sorted(y-x for x,y in zip(e,e[1:]))[-2]
        if gap<4*others or gap<100: raise ValueError(f'layer {l}: no clear wait for the router ({gap:.0f} us, next {others:.0f})')
        for r,v in part.items():
            c=[k for k in v if k.enq<=x]; e2=[k for k in v if k.enq>x]
            if not any(k.n.startswith('csa_m') for k in c) or not e2 or not e2[0].n.startswith('kfd_memcpy') or not any(k.n=='gtt_pub_m6' for k in e2[-2:]):
                raise ValueError(f'layer {l} card {r}: not chain, then experts: {[k.n for k in v]}')
        CE[l]=x+.1; first=min(k.enq for v in part.values() for k in v if k.enq>x); HR[l]=first-lag; RS[l]=e[-1]+.1
        if not CE[l]<HR[l]: raise ValueError(f'layer {l}: router wait shorter than the usual host time')
        # experts of layer l-1: everything after its host_ready up to the first empty batch end on each card
        last=[]
        for r,q in Q.items():
            v=[]
            for k in q:
                if k.s is None:
                    if v: break
                elif k.enq>HR[l-1]: v.append(k)
            if not v or not v[0].n.startswith('kfd_memcpy') or not any(k.n=='gtt_pub_m6' for k in v[-2:]) or any(k.n.startswith(('csa','wave','dense')) for k in v):
                raise ValueError(f'layer {l-1} card {r}: experts not found: {[k.n for k in v]}')
            last.append(v[-1].enq)
        RS[l-1]=max(last)+.1
    new=[(n,d[l]) for n,d in (('chain_enqueued',CE),('host_ready',HR),('routed_submitted',RS)) for l in sorted(d)]
    out=sorted([m for m in M if m[0] in ('begin','end')]+new,key=lambda m:m[1])
    want=['begin']+['chain_enqueued','host_ready','routed_submitted']*40+['end']
    if [a for a,_ in out]!=want: raise ValueError('completed marks are not in the order of 40 layers')
    return out,{k:[b for a,b in out if a==k] for k in {a for a,_ in out}}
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
        c0=by[(0,l,'chain')]; py=[k for k in c0 if k.n in POST][-2:]
        if l in INDEX_LAYERS: # cards 1 and 2 start after the index, their first wait has nothing left to wait for
            for r in (1,2):
                w=[k for k in by[(r,l,'chain')] if k.n=='p2p_wait_m6']
                if len(py)!=1 or len(w)!=2: raise ValueError(f'index layer {l}: {len(py)} posts, {len(w)} waits on card {r}')
                w[-1].pubs=[py[0]]; w[-1].wait=True
                py[0].pubs.append([k for k in by[(r,l,'chain')] if k.i<w[-1].i][-1]); py[0].wait=True
            continue
        if len(py)<2: continue
        prep=next((k for k in c0 if k.n in ('prepare_m6','state_prepare')),None); pubs=[k for k in c0 if k.n=='p2p_pub_m6']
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
        if l in INDEX_LAYERS: continue # derived marks calibrate nothing
        v.append(hr[l]-router_publisher(by,l).e)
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
        if not (k.hdr>>8&1) and prev:
            p=prev[-1]
            if '--pairs' in opt:
                pair=f'parallel launch {p.n} -> {k.n}'
                add(pair+' tail',p.e,t,k.layer,k.r)
                add(pair+' busy',p.s,min(t,p.e),k.layer,k.r)
            else:
                add('parallel launch',p.s,t,k.layer,k.r)
            t=min(t,p.s); k=p; continue
        if p is None or k.enq>p.e: # queue was empty: host is the cause
            db=k.enq; add('host: enqueue to launch',db,t,k.layer,k.r); t=min(t,db)
            h=[x for x in hr if x<=db]; rs=marks['routed_submitted']
            if h:
                r1=next((x for x in rs if x>=h[-1]),None)
                if db<=(r1 if r1 is not None else 1e18) and db-h[-1]<60 or (r1 is not None and 0<=db-r1<40):
                    add('host: ready to enqueue [%s]'%k.part,h[-1],t,k.layer,'H'); t=min(t,h[-1])
                    g=router_publisher(by,len(h)-1)
                    add('host: logits visible after '+g.n.removesuffix('_m6'),g.e,t,g.layer,'H'); t=min(t,g.e); k=g; continue
            c=[x for x in pk if x.e<=db and x.i!=k.i]
            if not c: add('host: before first launch',0,t,-1,'H'); break
            p2=max(c,key=lambda x:x.e)
            blind=any(sum(x.s is None and x.i>max((y.i for y in q2 if y.s is not None and y.e<=p2.e+.01),default=-1) and x.i<min((y.i for y in q2 if y.s is not None and y.s>=t-.01),default=10**12) for x in q2)>1 for q2 in Q.values())
            add(('untraced: prebuilt launches and host (> %s)' if blind else 'host: idle until next submit (> %s)')%tag,p2.e,t,k.layer,'H'); k=p2; t=min(t,p2.e); continue
        add('gap r%s %s > %s'%('0' if k.r==0 else 'P',p.n,tag),p.e,t,k.layer,k.r); t=min(t,p.e); k=p
    if n >= 20000 or abs(sum(acc.values())-T) > .01:
        raise ValueError('incomplete critical path')
    return T,acc,perl,seg
res=[]
for (s,m),S in steps.items():
    if m!=rows or s//1000!=arm: continue
    M,marks,Q=load(S)
    if set(Q)=={0,1,2} and all(marks.get(k) for k in ('chain_enqueued','host_ready','routed_submitted')): M,marks=complete(M,marks,Q)
    if (set(Q)!={0,1,2} or M[0]!=('begin',0) or M[-1][0]!='end' or
        len(marks.get('chain_enqueued',[]))!=40 or len(marks.get('host_ready',[]))!=40):
        raise ValueError(f'incomplete TP3 40-layer step {s} m={m}')
    for r,q in Q.items():
        if any(k.s is not None and k.e<=k.s for k in q):
            raise ValueError(f'invalid packet time in step {s} m={m} rank={r}')
    res.append((walk(M,marks,Q),M,marks,Q))
if '--pairs' in opt:
    # Audit all samples, including the slow quartile. This is separate from
    # the path: simultaneous execution is not the start-to-start interval.
    pairs=collections.defaultdict(list)
    for _,_,_,queues in res:
        for q in queues.values():
            for previous,current in zip(q,q[1:]):
                if previous.s is None or current.s is None or current.hdr & 256:
                    continue
                pairs[previous.n,current.n].append(min(previous.e,current.e)-max(previous.s,current.s))
    for (before,after),times in sorted(pairs.items()):
        print(f'{before} -> {after}: {len(times)} adjacent pairs, '
              f'{sum(t>0 for t in times)} overlapping, {sum(t==0 for t in times)} touching')
res.sort(key=lambda x:x[0][0])
if near is None: res=res[:max(1,len(res)*3//4)]
else:
    seen=len(res); res=[x for x in res if abs(x[0][0]/1e3-near)<=.02*near]
    if not res: sys.exit(f'none of {seen} traced steps within 2 percent of {near} ms')
    print(f'kept {len(res)} of {seen} traced steps, within 2 percent of the untraced median {near} ms')
if not res: sys.exit(f'no records for arm {arm}, rows {rows}')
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

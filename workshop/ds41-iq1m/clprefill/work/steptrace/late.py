"""late.py: are the late steps of steptrace1 explained by the scheduler? Rule of the coordinator, applied here to the finished run (written before run_delay was compared):
'host displaced' CONFIRMED if the late steps (card 1's signal seen > 100 us late) carry run-queue wait of at least half the lost time, or an involuntary switch in at least half of them; else REFUTED."""
import sys,re,importlib.util,statistics as st,bisect
D='/srv/dev/projects/ds41-iq1m/clprefill/work/'; sp=importlib.util.spec_from_file_location('read',D+'steptrace/read.py'); R=importlib.util.module_from_spec(sp); sp.loader.exec_module(R)
S=list(R.load(open('/srv/dev-bulk/builds/ds41-iq1m-clprefill/steptrace/steptrace1.tsv').read().splitlines(),R.fields())[0].values())
def lat(x):
    M=x['M']; g0,h0,g1,h1=x['C'][1]; f=(h1-h0)/(g1-g0); one=x['m']==1; E=sorted(h0+(k[6]-g0)*f for k in x['K'][1] if (k[1].startswith('bf16_row1_pub') if one else (k[1]=='gtt_pub_m6' and k[2]==256))); out=[]; ce=None
    for n,t in M:
        if n=='chain_enqueued': ce=t
        if n=='host_ready':
            i=bisect.bisect_right(E,t+8000)-1
            if i>=0 and E[i]>ce-8000: out.append(((t-E[i])/1e3,t,sum(1 for a,b in M if a=='chain_enqueued' and b<=t)-1))
    return out
L=[re.search(r'SPEC STEP (\S+) (\S+) s=(\d+) rows=(\d+) keep=(\d+) wall=([\d.]+)ms.*at=(\S+) run_delay=(-?\d+)us forced=(-?\d+)',l) for l in open(D+'cards/steptrace1.log',errors='replace') if l.startswith('SPEC STEP dspark-lazy-prune-trace ')]
assert len(L)==len(S); tot=0; dl=0; fo=0; n=0
for x,l in zip(S,L):
    assert x['m']==int(l[4]) and abs(x['wall']/1e3-float(l[6]))<.02; x['rd'],x['f']=int(l[8]),int(l[9]); x['late']=[v for v in lat(x) if v[0]>100]
for t in('pn1m','p1m'):
    Y=[x for x in S if x['text'].startswith(t)]
    for nm,Z in(('late',[x for x in Y if x['late']]),('others',[x for x in Y if not x['late']])):
        if Z: print(t,nm,len(Z),'steps: lost to late signals %.1f ms, run-queue wait %.1f ms, steps with an involuntary switch %d, switches %d; run_delay median %d max %d us'%(sum(v[0] for x in Z for v in x['late'])/1e3,sum(x['rd'] for x in Z)/1e3,sum(x['f']>0 for x in Z),sum(x['f'] for x in Z),st.median(x['rd'] for x in Z),max(x['rd'] for x in Z)))
Z=[x for x in S if x['late']]; print('late by step (sum us / run_delay us / forced):',' '.join('%d/%d/%d'%(sum(v[0] for v in x['late']),x['rd'],x['f']) for x in Z)[:900])
T=sorted(v[1] for x in Z for v in x['late']); d=[(b-a)/1e6 for a,b in zip(T,T[1:])]; print('time between late signals ms: median %.1f, tenths'%st.median(d),[round(q,1) for q in st.quantiles(d,n=10)])
print('ends of the late signals modulo 4 ms (us):',sorted(int(t/1e3)%4000 for t in T)[::6]); import collections; print('by layer',sorted(collections.Counter(v[2] for x in Z for v in x['late']).items()))
print('=== what else moves inside the late windows (exploration, after the verdict)')
import datetime
W=[(v[1]-v[0]*1e3,v[1],x) for x in Z for v in x['late']]
b0=min(w[0] for w in W); print('late windows (start ms after the first, length us):',' '.join('%.1f/%d'%((a-b0)/1e6,(b-a)/1e3) for a,b,_ in W))
cnt=collections.Counter(); 
for a,b,x in W:
    for r in(0,1,2):
        g0,h0,g1,h1=x['C'][r]; f=(h1-h0)/(g1-g0); K=[(h0+(k[5]-g0)*f,h0+(k[6]-g0)*f,k[4],k[1]) for k in x['K'][r]]; lo,hi=a+3e4,b-3e4
        cnt[f'card {r} launch starts inside']+=any(lo<k[0]<hi for k in K); cnt[f'card {r} launch ends inside']+=any(lo<k[1]<hi for k in K); cnt[f'card {r} busy at the middle']+=any(k[0]<(a+b)/2<k[1] for k in K)
        cnt[f'card {r} launch queued by the host inside']+=any(lo<k[2]<hi for k in K)
    cnt['RAM copy thread stamps inside']+=any(a+3e4<v<b-3e4 for c in x['R'] for v in c if isinstance(v,(int,float)) and v>1e9)
    cnt['RAM copy running over the window']+=any(c[6]<b and c[7]>a for c in x['R'] if c[7])
print(len(W),'windows:',dict(cnt))
s=[re.search(r'at=(\d+):(\d+):([\d.]+)',l.string) for l in L]; print('stamped pass clock',s[0][0],'to',s[149][0],'first late step',s[S.index(Z[0])][0],'last',s[S.index(Z[-1])][0],'; p1m',s[150][0],s[-1][0])
print('=== grid: do the late windows begin on one fixed period? (exploration)')
import math,random
A=[(a-b0)/1e6 for a,b,_ in W]; E_=[(b-b0)/1e6 for a,b,_ in W]
def fit(v,lo=4.,hi=20.,dp=2e-5):   # largest length of the mean phase vector
    best=(0,0); p=lo
    while p<hi:
        c=abs(sum(complex(math.cos(2*math.pi*t/p),math.sin(2*math.pi*t/p)) for t in v))/len(v)
        if c>best[0]: best=(c,p)
        p+=dp*p
    return best
import cmath
random.seed(1); span=max(A); ra=fit([random.uniform(0,span) for _ in A])
for n,v in(('begin',A),('end (host sees it)',E_)):
    c,p=fit(v); ph=cmath.phase(sum(cmath.exp(2j*math.pi*t/p) for t in v)); res=sorted(abs(((t/p-ph/2/math.pi+.5)%1-.5)*p) for t in v); print(n,': period %.4f ms = %.3f Hz, phase agreement %.3f; distance from the grid median %.2f ms, 90 %% %.2f ms'%(p,1e3/p,c,res[len(res)//2],res[len(res)*9//10]))
print('same search on random times: agreement %.3f'%ra[0])
print('=== folded on the screen grid: who is slower at a redraw? (exploration)')
c,p=fit(A,6.9,7.0,1e-6); ph=cmath.phase(sum(cmath.exp(2j*math.pi*t/p) for t in A))*p/2/math.pi
Yp=[x for x in S if x['text'].startswith('pn1m')]; lo,hi=S.index(Z[0]),S.index(Z[-1])
def fold(items,label,least=40):   # items: (start ns, duration ns, group); excess over the group's median by phase of the instant the item is running
    g=collections.defaultdict(list)
    for a,d,k in items: g[k].append(d)
    m={k:st.median(v) for k,v in g.items() if len(v)>=least}; hit=[];mis=[]
    for a,d,k in items:
        if k not in m: continue
        s=((a-b0)/1e6-ph)%p; on=s<.6 or s+m[k]/1e6>p     # runs within the first 0.6 ms behind a grid point
        (hit if on else mis).append(d-m[k])
    if len(hit)>9: print('  %-58s at a grid point %5d, mean excess %7.1f us, over 100 us %5.1f %% | elsewhere %6d, %6.1f us, %5.1f %%'%(label,len(hit),st.mean(hit)/1e3,100*sum(h>1e5 for h in hit)/len(hit),len(mis),st.mean(mis)/1e3,100*sum(h>1e5 for h in mis)/len(mis)))
Q=S[lo:hi+1]; ks=collections.defaultdict(list); host=collections.defaultdict(list)
for x in Q:
    for r in(0,1,2):
        g0,h0,g1,h1=x['C'][r]; f=(h1-h0)/(g1-g0)
        for k in x['K'][r]:
            if k[1] in R.WAIT: continue
            fam='copies and pushes' if k[1] in('kfd_memcpy_u32','gtt_pub_m6','bf16_row1_pub_m1','p2p_pub_m6') or k[1].startswith('bf16') else 'arithmetic'
            ks[r,fam].append((h0+(k[5]-g0)*f,(k[6]-k[5])*f,(k[1],k[2],k[3],x['m'])))
    M=x['M']; l=-1
    for (a,s),(b,e) in zip(M,M[1:]):
        if a=='chain_enqueued': l+=1
        if (a,b)==('host_ready','routed_submitted'): host['host: host_ready -> routed_submitted'].append((s,e-s,(l,x['m'])))
        if (a,b)==('routed_submitted','chain_enqueued'): host['host: routed_submitted -> chain_enqueued'].append((s,e-s,(l,x['m'])))
for k,v in sorted(ks.items()): fold(v,f'card {k[0]} {k[1]}')
for k,v in host.items(): fold(v,k,15)

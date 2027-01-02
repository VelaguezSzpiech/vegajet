"""Where does the time of the draft arms go? Step logs of adapt2 (20 held-out texts). ms per emitted token."""
import re,sys,collections,statistics as st
S=collections.defaultdict(list); C={}; P={}
for f in ('1','2'):
    for l in open(f'/srv/dev/projects/ds41-iq1m/main/work/cards/adapt2_{f}.log',errors='replace'):
        m=re.search(r'SPEC STEP (\S+) (\S+) s=(\d+) rows=(\d+) keep=(\d+) wall=([\d.]+)ms target=([\d.]+)ms eng=([\d.]+)',l)
        if m: S[m[1],m[2]].append((int(m[4]),int(m[5]),*map(float,m.group(6,7,8)))); last=(m[1],m[2])
        m=re.search(r'MEASURED SPEC (\S+) (\S+) prompt=.*?ms/token=([\d.]+)',l)
        if m: P[m[1],m[2]]=float(m[3])*63; cur=(m[1],m[2])
        m=re.search(r'draft cost (\S+): (\d+) drafts, enqueue (\d+) us, wait (\d+) us, read (\d+) us; commit (\d+) us \((\d+)',l)
        if m: C[cur]=tuple(int(x) for x in m.groups()[1:])
        m=re.search(r'SPEC DIAG (\S+) (\S+):.*cold_misses=(\d+)',l)
        if m: C[m[1],m[2],'cold']=int(m[3])
arms=list(dict.fromkeys(a for a,_ in S))
for a in arms:
    T=[k for k in S if k[0]==a]; tok=sum(x[1] for k in T for x in S[k]); tot=sum(P[k] for k in T); one=[x for k in T for x in S[k] if x[0]==1]
    t1=st.mean(x[3] for x in one); D=[(x,k) for k in T for x in S[k] if x[2]-x[3]-x[4]>1.2]
    print(f'\n{a}: {tok} tokens, {tot/tok:.2f} ms per token (sum of steps {sum(x[2] for k in T for x in S[k])/tok:.2f}); misses per step %.2f'%(sum(C[k+("cold",)] for k in T)/sum(len(S[k]) for k in T)))
    for r in range(1,7):
        X=[x for k in T for x in S[k] if x[0]==r]
        if X: print('  rows %d: %3d steps, %3d tokens, target mean %.2f med %.2f engram %.2f | %.2f ms per token of the arm; tokens per ms of target %.3f (one row %.3f)'%(r,len(X),sum(x[1] for x in X),st.mean(x[3] for x in X),st.median(x[3] for x in X),st.mean(x[4] for x in X),sum(x[3] for x in X)/tok,sum(x[1] for x in X)/sum(x[3] for x in X),1/t1))
    o=lambda x:x[2]-x[3]-x[4]
    dr=sum(o(x) for x,_ in D); print('  draft: %d drafts, mean %.2f med %.2f ms -> %.2f ms per token; of it for steps that then took one row %.2f'%(len(D),dr/max(1,len(D)),st.median([o(x) for x,_ in D] or [0]),dr/tok,sum(o(x) for x,_ in D if x[0]==1)/tok))
    print('  engram wait %.2f ms per token; host rest of draftless steps %.2f'%(sum(x[4] for k in T for x in S[k])/tok,sum(o(x) for k in T for x in S[k] if o(x)<=1.2)/tok))
    rej=sum((x[0]-x[1]) for k in T for x in S[k]); print('  rejected rows %d of %d'%(rej,sum(x[0] for k in T for x in S[k])))
    rj=sum(max(0,x[3]-{1:11.6,2:18.7,3:21.8,4:25.6,5:29.8,6:30.6}[x[1]]) for k in T for x in S[k] if x[0]>x[1])/tok; print('  rejected rows cost about %.2f ms per token (target time above the median for the rows kept)'%rj)
    f3=sum(sum(x[2] for x in S[k][:3]) for k in T)/sum(sum(x[1] for x in S[k][:3]) for k in T); print('  first three steps: %.2f ms per token'%f3)
print()
for k,v in C.items():
    if len(k)==2: print('%-14s %-20s drafts %2d enqueue %3d wait %4d read %3d commit %3d x%d'%(k[0][-14:],k[1],*v))

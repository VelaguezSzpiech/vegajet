"""noise.py : how much do words per step and ms per word scatter in the drafted passes on record, and how many words tell +5 % from luck. MEASURED passes, spread and need DERIVED."""
import re,collections,itertools,math,statistics as st
P='/srv/dev/projects/ds41-iq1m/'; F={'draft1m':'clprefill','draft256b':'clprefill','prose1':'clprefill','prose2':'clprefill','why2':'clprefill','slots1mb':'clrace3','slotstwo1':'clrace3'}
R=[]
for run,lane in F.items():
    cur=[]
    for l in open(P+f'{lane}/work/cards/{run}.log',errors='replace'):
        m=re.match(r'SPEC STEP (\S+) (\S+)@(\d+) s=(\d+) rows=(\d) keep=(\d) wall=([\d.]+)ms target=([\d.]+)ms eng=([\d.]+)ms.*? ram=(\d+) ram_wait=(\d+)us drafted=(\d+)',l)
        if m:
            s=(int(m[5]),int(m[6]),float(m[7]),float(m[8]),float(m[9]),int(m[10]),int(m[11])/1e3)
            if m[4]=='1': cur=[]; R.append((run,m[1],m[2]+'@'+m[3],cur))
            cur.append(s)
D=[r for r in R if not r[1].startswith('plain')]
if __name__=='__main__':
    print('pass: steps, words per step, ms per step, tok/s'); G=collections.defaultdict(dict)
    for run,a,t,s in D:
        w=sum(x[1] for x in s); ms=sum(x[2] for x in s); print(f'  {run:10s} {a:28s} {t:15s} {len(s):4d} {w/len(s):.3f} {ms/len(s):6.2f} {1e3*w/ms:6.1f}')
        G[t][tuple(x[1] for x in s)]=w/len(s)
    print('words per step, different paths only (equal step sequences counted once):')
    for t,d in G.items():
        v=list(d.values())
        if len(v)>1: print(f'  {t:15s} {len(v)} paths, {min(v):.2f} to {max(v):.2f}, mean {st.mean(v):.3f}, spread (sd) {st.stdev(v):.3f} = {100*st.stdev(v)/st.mean(v):.1f} %')
    v=[(len(d)-1)*st.variance([math.log(x) for x in d.values()]) for d in G.values() if len(d)>1]; n=sum(len(d)-1 for d in G.values() if len(d)>1); print(f'  pooled inside a place: sd {100*math.sqrt(sum(v)/n):.1f} % of the mean, {n} degrees of freedom')
    # equal step sequence, same arm, same run: pure clock noise
    c=[]
    for (r1,a1,t1,s1),(r2,a2,t2,s2) in itertools.combinations(D,2):
        if (r1,a1,t1)==(r2,a2,t2) and [x[:2] for x in s1]==[x[:2] for x in s2]: c.append((r1,a1,t1,100*(sum(x[2] for x in s1)/sum(x[2] for x in s2)-1)))
    print('same arm, same run, same steps: time of the first against the second, %:',[(x[0],x[1][-4:],x[2],round(x[3],1)) for x in c])
    # inside a pass: batches of B words
    print('inside the passes, variance of the mean over blocks of B words, scaled to N words (sd %, one pass)')
    U={}
    for r in D: U.setdefault((r[2],tuple(x[1] for x in r[3])),r)
    for B in(12,24,48):
        q={'words per step':[], 'ms per word':[]}
        for run,a,t,s in U.values():
            blk=[];cur=[0,0,0.]
            for x in s:
                cur=[cur[0]+1,cur[1]+x[1],cur[2]+x[2]]
                if cur[1]>=B: blk.append(cur);cur=[0,0,0.]
            S=sum(b[0] for b in blk);K=sum(b[1] for b in blk);T=sum(b[2] for b in blk);k=len(blk)
            q['words per step'].append(sum((b[0]-b[1]*S/K)**2 for b in blk)/(k-1)*k/S**2*K); q['ms per word'].append(sum((b[2]-b[1]*T/K)**2 for b in blk)/(k-1)*k/T**2*K)
        for n,z in q.items():
            c=st.mean(z); print(f'  B={B:2d} {n:15s} variance x words {c:.3f}: sd at 191 words {100*math.sqrt(c/191):.1f} %, '+', '.join(f'{int(2*c*(2.8/d)**2):d} words per arm for +{100*d:.0f} %' for d in(.05,.10)))

"""Summarize one tile timeline. No absolute host/GPU clock alignment needed.
Each rank: charge the union of active packets; simultaneous packets are their
own bucket. Residual = host phase wall minus busy, not evidence of a stall.
"""
from collections import Counter, defaultdict
import sys

def require(ok,msg):
    if not ok: raise ValueError(msg)

def slices(intervals):
    events=[]
    for i,(lo,hi,name) in enumerate(intervals):
        require(hi>=lo>0,'missing packet timestamp')
        if hi>lo: events.extend(((lo,1,i),(hi,0,i)))
    active=set();prev=0;out=Counter()
    for now,start,i in sorted(events):
        if active and now>prev:
            name=intervals[next(iter(active))][2] if len(active)==1 else 'overlap'
            out[name]+=(now-prev)/25000 # 25 MHz clock, ms
        if start: active.add(i)
        else: active.remove(i)
        prev=now
    return out

def analyze(path):
    phase=['begin','index','attention','router','experts','end']
    marks=defaultdict(list);packets=defaultdict(list);cold={};clocks={}
    for line in open(path):
        tag,step,r,*a=line.split();step=int(step);r=int(r)
        if tag=='M':marks[step].append((a[0],int(a[1])))
        elif tag=='C':clocks[step,r]=tuple(map(int,a))
        elif tag=='D':cold[step]=[r,*map(int,a)]
        elif tag=='P':
            if a[1]!='BARRIER':packets[step,r].append((*map(int,a[-3:]),a[1].removeprefix('vj_ds41_tile_')))
        else: raise ValueError(tag)
    require(set(cold)==set(marks) and marks,'missing layer records')
    require(set(marks)=={p*40+l for p in {s//40 for s in marks} for l in range(40)},'missing layers')
    by=defaultdict(Counter);launches=Counter();elapsed=Counter();miss=Counter();wait=Counter();jobs=Counter();padded=Counter()
    for s,ms in marks.items():
        n,*d=cold[s];jobs[n]+=d[-1];padded[n]+=d[-2]-6*n
        require([m for m,t in ms if not m.startswith('tier_')]==phase,'missing phase')
        ts=dict(ms);tier=[(m,t) for m,t in ms if m.startswith('tier_')]
        require(len(tier)%2==0 and all(m==('tier_begin','tier_end')[i%2] for i,(m,_) in enumerate(tier)),'missing wait')
        wait[n]+=sum(tier[i+1][1]-tier[i][1] for i in range(0,len(tier),2))/1e6
        for r in range(3):
            miss[n,r]+=d[r];g0,h0,g1,h1=clocks[s,r];mhz=(g1-g0)*1e3/(h1-h0)
            require(24<mhz<26,'unexpected clock')
            for k,q in zip(phase,phase[1:]):
                wall=(ts[q]-ts[k])/1e6
                if not r:elapsed[n,k]+=wall
                seen=[(a,b,name) for t,a,b,name in packets[s,r] if ts[k]<=t<ts[q]]
                if k in ('experts','attention'):require(seen and all(v[2]!='?' for v in seen),'missing dispatch')
                c=slices(seen); c['residual']=wall-sum(c.values());require(c['residual']>=-0.01,'busy exceeds wall')
                by[n,k,r]+=c;launches[n,k,r]+=len(seen)
    for n in sorted(jobs,reverse=True):
        print(n,'rows, tier wait ms',round(wait[n],2),'miss MB',[round(miss[n,r]/1e6,2) for r in range(3)],'jobs',jobs[n],'padded slots',padded[n])
        for k in ('experts','attention','router','begin','index'):
            print(k,'wall ms',round(elapsed[n,k],2))
            for r in range(3):
                c=by[n,k,r]; cost=Counter()
                for name,v in c.items():
                    if name.startswith(('gu_','dn_')):name='shared' if 'q5k' in name else name[:2]
                    if name=='kfd_memcpy_u32':name='copy'
                    cost[name]+=v
                print(' ',r,launches[n,k,r],' '.join(f'{name}={v:.2f}' for name,v in cost.most_common()))
                if k=='experts':print('  ',' '.join(f'{name}={v:.2f}' for name,v in c.most_common() if name.startswith('gu_')))
if __name__=='__main__':analyze(sys.argv[1])

#!/usr/bin/env python3
"""Cold experts per token and per step from recorded IQ1_S routes. DERIVED model, constants below.
usage: python3 -I sim.py   (prints tables)"""
import sys, collections
ROOT='/srv/dev/projects/ds41-iq1m'
sys.path.insert(0, ROOT+'/main/src/tools')
from ram_replay import sizes
SZ=sizes(ROOT+'/meta/iq1s_allocation.txt')
KEYS=[(l,e) for l in range(40) for e in range(384)]
GBPS=(14.0,7.0,14.0)          # (cards 0,1,2)          # host RAM to card, LIMITS.md; card 1 sits in the x8 slot
HOT_US={1:80.0, 6:315.0}      # hot gate/up+down per layer (GAPS.md), the work a fetch can hide behind
COLD_US={1:25.0, 6:40.0}      # ESTIMATE: separate cold launches per layer with a miss
def trace(path):
    rows=collections.defaultdict(dict)
    for line in open(path):
        a=list(map(int,line.split())); rows[a[0]][a[1]]=a[2:]
    return [[rows[p][l] for l in range(40)] for p in sorted(rows)]
def place(path):
    return {(int(a),int(b)) for a,b,_,h in (x.split() for x in open(path)) if h=='1'}
def hbytes(h): return sum(SZ[l] for l,_ in h)
def build(counts, cap):
    hot=set(); room=cap
    for k in sorted(KEYS,key=lambda k:(-counts[k],k)):
        if SZ[k[0]]<=room: hot.add(k); room-=SZ[k[0]]
    return hot
def run(tokens, hot, slots=36, m=1, hot_scale=1.0):
    lru=collections.OrderedDict(); steps=0; cold=hit=picks=byt=0; wait=[]; layers_cold=0; fetch_only=0.0
    perstep=[]
    for s in range(0,len(tokens)-m+1,m):
        w=0.0; k_step=0; 
        for l in range(40):
            need={e for t in range(s,s+m) for e in tokens[s+t-s][l]}
            off=[e for e in need if (l,e) not in hot]
            picks+=len(need)
            miss=[]
            for e in off:
                if (l,e) in lru: hit+=1; lru.move_to_end((l,e))
                else: miss.append(e)
            for e in miss:
                if slots:
                    lru[(l,e)]=1
                    while len(lru)>slots: lru.popitem(last=False)
            k=len(miss)
            if k:
                layers_cold+=1
                # core/ds41_iq1m_loader.cpp compute_expert_slice: cold experts split 4/2/3 (even) or 3/2/4 (odd) ninths
                by=[sum(SZ[l]*((4,2,3) if not e&1 else (3,2,4))[r]/9 for e in miss) for r in range(3)]
                f=max(by[r]/(GBPS[r]*1e3) for r in range(3))+5.0   # us on the slowest card
                fetch_only+=f
                w+=max(0.0,f-HOT_US[m]*hot_scale)+COLD_US[m]
            cold+=k; k_step+=k; byt+=k*SZ[l]
        wait.append(w); perstep.append(k_step); steps+=1
    wait.sort(); n=steps
    return dict(cold=cold/n, mb=byt/n/1e6, layers=layers_cold/n, fetch_us=fetch_only/n,
                wait_us=sum(wait)/n, p50=wait[n//2], p90=wait[int(n*.9)], cache_hit=hit/max(1,hit+cold),
                outside=cold/max(1,picks))
Q=ROOT+'/dsdense/work/qual6/place/'; S=ROOT+'/iq1s/work/splitS/'
TEST={d:trace(Q+d+'/trace') for d in ('code','maths','prose','thinking','german','tool-calls')}
TEST['test-code']=trace(S+'test-code/trace'); TEST['test-prose']=trace(S+'test-prose/trace')
S315=place(ROOT+'/iq1s/work/place/S315.place')
def fmt(r): return f"cold {r['cold']:6.2f}/step  {r['mb']:6.1f} MB  layers {r['layers']:5.2f}  transfer(card1) {r['fetch_us']:6.0f} us  wait {r['wait_us']:6.0f} us (p50 {r['p50']:.0f} p90 {r['p90']:.0f})  cache-hit {100*r['cache_hit']:4.1f}%"

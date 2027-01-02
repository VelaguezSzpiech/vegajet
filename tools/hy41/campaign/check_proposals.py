#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Cross-check k4 source attribution by enumerating the per-step outcomes."""
from itertools import combinations_with_replacement
from types import SimpleNamespace
import sys
import live
from live import require,proposals


def assignments(n):
    # Slots = 0 for no draft, -1 for copying. Enumerate concrete rounds,
    # including capped widths. Discard order only after all counters exist.
    choices=[(slot,width,good) for slot,widths in
             ((0,[0]),(-1,[1,2,3]),(1,[0]),(2,[1]),(3,[1,2,3]))
             for width in widths for good in range(width+1)]
    wanted=set()
    for rounds in combinations_with_replacement(choices,n):
        s,w,a=zip(*rounds)
        slots=tuple(s.count(i) for i in [1,2,3])
        widths=tuple(w.count(i) for i in range(4))
        accepts=tuple(a.count(i) for i in range(4))
        copies=s.count(-1)
        offered=sum(w for slot,w,_ in rounds if slot==-1)
        taken=sum(a for slot,_,a in rounds if slot==-1)
        wanted.add((widths,accepts,slots,copies,offered,taken))
    return wanted


def test(n):
    wanted=assignments(n)
    # Exhaust every acceptance histogram and source split for every feasible
    # width/slot tuple. Include infeasible tuples by swapping slot bins.
    hist=[tuple(x.count(i) for i in range(4))
          for x in combinations_with_replacement(range(4),n)]
    valid=invalid=0
    inputs={(w,s,c,o) for w,a,s,c,o,t in wanted}
    for w,s,c,o in tuple(inputs):
        inputs.add((w,s[::-1],c,o))
        inputs.add((w,(s[1],s[2],s[0]),c,o))
    for w,s,c,o in inputs:
        for a in hist:
            for t in range(o+1):
                key=w,a,s,c,o,t
                got=proposals.feasible(*key)
                require(got==(key in wanted),f'independent k4 allocation mismatch {key} {got}')
                valid+=int(got)
                invalid+=int(not got)
    require(valid==len(wanted),'unexpected enumeration coverage')
    print(f'PASS {n} rounds, {valid} feasible and {invalid} impossible joint allocations',flush=True)


def regression():
    # 31 accepted one-token offers and one final plain row.
    w=[1,31,0,0]
    require(proposals.feasible(w,w,[0,31,0],0,0,0),'second slot may fail')
    require(not proposals.feasible(w,w,[31,0,0],0,0,0),'all first slots failed')
    w=[2,29,1,0]
    require(not proposals.feasible(w,w,[0,31,0],0,0,0),'two slots never offer two')
    # A two-token copy round, a three-token neural offer. Acceptance bins
    # require one accepted pair and one zero. A 1/1 split is impossible.
    w=[0,0,1,1]
    require(not proposals.feasible(w,[1,0,1,0],[0,0,1],1,2,1),'joint copy and DFly mismatch')
    print('PASS 4 explicit confidence and mixed-source regressions')


def positional():
    prompt=list(live.series(SimpleNamespace(stage='dfly')))[1].prompt
    require(len(prompt)==80 and 1000 not in prompt,'unrecognized prompt')
    def case(ids,bins,slots,c,o,valid,positions=(80,82,84,86,88)):
        x=dict(spec=[63,sum(bins)]+bins*2,slots=slots,copy_rounds=c,copy_offered=o,copy_taken=o,
               positions=positions)
        try:proposals.dfly_path(prompt,ids,x)
        except ValueError:
            require(not valid,'rejected realisable positional path')
        else:require(valid,'accepted impossible positional path')
    unique=list(range(1000,1064))
    case(unique,[1,31,0,0],[0,31,0],0,0,True)
    case(unique,[1,31,0,0],[0,0,31],0,0,False)
    case(unique,[1,31,0,0],[0,1,0],30,30,False)
    case([1000]*64,[5,1,0,14],[5,0,0],15,43,True,(84,83,82,81,80))
    case([1000]*64,[5,1,0,14],[5,0,1],14,40,False,(84,83,82,81,80))
    case([1000]*64,[3,2,0,14],[3,1,0],15,43,True,(83,82,81,80))
    case([1000]*64,[3,2,0,14],[2,2,0],14,42,False,(83,82,81,80))
    case([1000]*64,[3,2,0,14],[2,2,0],14,42,True,(84,82,81,80))
    for stop in (120000,120025):
        case(unique[:1]+[stop]+unique[2:],[1,31,0,0],[0,31,0],0,0,False)
    # 61 plain offers declined. With two commits remaining the native cap
    # limits a three-slot computation to a single proposal.
    case(unique,[61,1,0,0],[61,0,1],0,0,True)
    require(proposals.copy_suffix([11,12]*4,3)==(11,12,11),'overlap failure')
    require(proposals.copy_suffix([1,2,3,4,5,6,1,2,3,4,5,7,1,2,3,4,5],2)==(7,1),'tie failure')
    print('PASS 11 positional and stop schedules, mandatory overlapping copy and latest tie')


if __name__=='__main__':
    regression()
    positional()
    for n in range(1,int(sys.argv[1]) + 1 if len(sys.argv)>1 else 5):
        test(n)

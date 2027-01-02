"""Conservative fixed point over the same instructions and rules as hy41_hazard_check.
Merge by union per (program point, queue age / delay). 63 vector and 15 local
wait slots plus a saturated slot: anything older is removed on a finite wait,
unless outstanding scalar accesses prevent pruning of lgkm. No path budget.
"""
import sys
from collections import deque
sys.path.insert(0,'tools')
from hy41_hazard_check import kernels,I

def check(code):
    at={a:i for i,(a,_,_) in enumerate(code)}
    ins=[I(*x) for x in code]
    states=[None]*len(ins); q=deque([0]); states[0]={}
    # map rule,reg -> maximum remaining steps, or negative minimum number
    # of younger memory operations. A younger pending access dominates an older one.
    bad=set()
    while q:
        i=q.popleft(); x=ins[i]; old=states[i]; new={}
        scalar=any(k=='scalar load' for k,r in old)
        for (k,r),v in old.items():
            if k in ('data','sgpr','dpp'):
                if k=='data': hit=r in x.dst or (x.vmem and r in x.load)
                else: hit=r in x.use and (x.vmem if k=='sgpr' else x.dpp)
                if hit: bad.add((i,k,r))
                v-=x.steps
                if v<=0: continue
            elif x.wait:
                vm,lg=x.wait
                if k=='vector load':
                    if vm is not None and -v>=vm: continue
                elif lg==0 or (lg is not None and not scalar and -v>=lg): continue
            else:
                if r in (x.addr if k=='vector load' and x.kind==k else x.use): bad.add((i,k,r))
                if x.kind and (k=='vector load')==(x.kind=='vector load'): v=max(-64,v-1)
            new[k,r]=v
        for r in x.data: new['data',r]=1
        if x.valu:
            for r in x.dst:
                if r[0]=='s': new['sgpr',r]=5
                else: new['dpp',r]=2
        for r in x.load: new[x.kind,r]=0
        if x.op=='s_endpgm': continue
        for j in ([at[x.to]] if x.to is not None else [])+([i+1] if x.op!='s_branch' else []):
            if states[j] is None: states[j]=new.copy(); q.append(j)
            elif any(v>states[j].get(k,-100) for k,v in new.items()):
                for k,v in new.items(): states[j][k]=max(v,states[j].get(k,-100))
                q.append(j)
    return bad

ks=kernels(sys.argv[1]); failed=0
for name in sys.argv[2:]:
    code=ks[name]; bad=check(code); failed+=bool(bad)
    print('FAIL' if bad else 'PASS',name,len(code),'instructions',len(bad),'possible hazards')
    for i,k,r in sorted(bad)[:4]: print(k,r,code[i])
sys.exit(int(bool(failed)))

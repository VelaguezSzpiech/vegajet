import sys; sys.path.insert(0,'/srv/dev/projects/ds41-iq1m/clmri/work/real')
from sim import *
base=[trace(S+'fit-code/trace'),trace(S+'fit-prose/trace')]
def counts(ts):
    c=collections.Counter()
    for t in ts:
        for tok in t:
            for l in range(40):
                for e in tok[l]: c[l,e]+=1
    return c
dom=['code','maths','prose','thinking','german','tool-calls']
res={1:[],6:[]}
for d in dom:
    hot=build(counts(base+[TEST[x] for x in dom if x!=d]),hbytes(S315))
    for m in (1,6):
        a=run(TEST[d],hot,36,m); b=run(TEST[d],S315,36,m)
        print(f'm={m} leave-out {d:11s} S315 cold {b["cold"]:5.2f} wait {b["wait_us"]:5.0f}  | refit cold {a["cold"]:5.2f} wait {a["wait_us"]:5.0f}')
        res[m].append((b['cold'],b['wait_us'],a['cold'],a['wait_us']))
for m,v in res.items(): print(m,'mean',[round(sum(x)/len(x),2) for x in zip(*v)])
allfit=counts(base+[TEST[x] for x in dom]+[trace(S+'test-code/trace'),trace(S+'test-prose/trace')])
hot=build(allfit,hbytes(S315))
open('/srv/dev/projects/ds41-iq1m/clmri/work/real/S315_all.place','w').write(''.join(f'{l} {e} {SZ[l]} {int((l,e) in hot)}\n' for l,e in KEYS))
print('S315_all experts',len(hot),hbytes(hot),'<=',hbytes(S315))

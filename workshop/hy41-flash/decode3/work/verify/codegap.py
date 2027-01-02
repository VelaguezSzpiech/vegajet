"""codegap.py   which launches of a pass start with code that no launch before them fetched: pairs of the launch lists against k-en3.txt (what the engine is given), code size from the module."""
import sys,collections; sys.argv=['x']; sys.path.insert(0,'../en2new')
from real import Mem
nxt={}
for f in ('one-base.txt','k-en3.txt','v-gu53.txt'):
    for l in open('/srv/dev-bulk/builds/hy41/draft2/eng29/'+f):
        t=l.split()
        if len(t)>=4 and t[0] in('PACK','SPREAD'): nxt.setdefault(t[1],set()).update(t[3].split(','))
        elif t: print('other line',f,l[:90].strip()) if t[0][0]!='#' else 0
for k in (2,3,4):
    n=collections.Counter(); fetched=0
    for c in (0,1,2):
        r=[x[2] for x in Mem(f'/srv/dev-bulk/builds/hy41/decode3/en3k/new-c{c}-k{k}.txt').runs]
        for i in range(1,len(r)):
            if r[i]==r[i-1]: continue
            if r[i] in nxt.get(r[i-1],()): fetched+=1
            else: n[(r[i-1],r[i],'two before' if i>1 and r[i] in nxt.get(r[i-2],()) else 'NOT FETCHED')]+=1
    print('rows',k,'pairs with fetch',fetched)
    for (a,b,s),m in n.most_common(): print(f'  {m:3d} {a} -> {b} {s}')

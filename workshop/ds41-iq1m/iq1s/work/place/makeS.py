# S placement from S's own routes. usage: makeS.py LIMIT_TENTHS_GIB HOT_BYTES_PER_CARD   -> place/S<limit>.place
import sys,collections
sys.path.insert(0,'/srv/dev/projects/ds41-iq1m/iq1s/src/tools')
from ram_replay import sizes
sz=sizes('/srv/dev/projects/ds41-iq1m/meta/iq1s_allocation.txt'); cap=3*int(float(sys.argv[2])); cnt=collections.Counter()
for d in('fit-code','fit-prose'):
    for l in open(f'splitS/{d}/counts'): a,b,c=map(int,l.split()); cnt[a,b]+=c
keys=[(l,e) for l in range(40) for e in range(384)]; hot=set(); room=cap
for k in sorted(keys,key=lambda k:(-cnt[k],k)):
    if sz[k[0]]<=room: hot.add(k); room-=sz[k[0]]
def test(name,h):
    for t in('test-code','test-prose'):
        tot=miss=b=0; n=0
        for r in open(f'splitS/{t}/trace'):
            p,l,*e=map(int,r.split()); n=max(n,p+1)
            for x in e: tot+=1; m=(l,x) not in h; miss+=m; b+=m*sz[l]
        print(name,t,f'outside cards {100*miss/tot:.2f}%  {b/n/1e6:.1f} MB per token')
L=sys.argv[1]; test(f'{L} M routes',{(int(a),int(b)) for a,b,_,h in (x.split() for x in open(f'place/s{L}.place')) if h=='1'}); test(f'{L} S routes',hot)
with open(f'place/S{L}.place','w') as f:
    for l,e in keys: print(l,e,sz[l],int((l,e) in hot),file=f)

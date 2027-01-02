#!/usr/bin/env python3
"""compare.py OLD.log NEW.log: where one plain step goes, per group, both traces at 118K. Slowest card per layer and part, stamps subtracted evenly over the launches so that the sum fits the step without stamps."""
import re,sys,os,collections
src=open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'export.py')).read()
a=src.index('def part(st,k):'); b=src.index('GROUP={',a); ns={'re':re,'sys':sys}; exec(src[a:b],ns); part=ns['part']
def read(p):
    T={};case=None;plain={}
    for l in open(p,errors='replace'):
        m=re.match(r'STEP chats=(\d+) ctx=(\d+)( \(profiled\))?: ([\d.]+)',l)
        if m and not m[3] and int(m[2])>1e5: plain[m[1]+'x1']=float(m[4])*1000
        m=re.match(r'TRACE case=(\S+) ctx=(\d+)',l)
        if m: case=m[1] if int(m[2])>1e5 else None; T[case]=[]
        m=re.match(r'MRI layer=(-?\d+) part=(\w+):(\S+) card=(\d) us=([\d.]+) launches=([\d.]+)',l)
        if m and case: T[case].append((int(m[1]),m[2],m[3],int(m[4]),float(m[5]),float(m[6])))
    out={}
    for c in ('30x1','16x1'):
        d=collections.defaultdict(lambda:[0,0])
        for lay,st,k,card,us,n in T.get(c,[]):
            try: p=part(st,k)
            except SystemExit: p='other: '+st+':'+k
            if p is None: continue
            d[lay,p,card][0]+=us; d[lay,p,card][1]+=n
        best={}
        for (lay,p,card),v in d.items():
            if (lay,p) not in best or v[0]>best[lay,p][0]: best[lay,p]=v
        tot=sum(v[0] for v in best.values()); n=sum(v[1] for v in best.values()); s=(tot-plain[c])/n
        g=collections.Counter()
        for (lay,p),v in best.items(): g[p]+=v[0]-s*v[1]
        out[c]=(g,plain[c],n,s)
    return out
o,w=read(sys.argv[1]),read(sys.argv[2])
for c in ('30x1','16x1'):
    print(f'== {c}: step {o[c][1]/1000:.2f} -> {w[c][1]/1000:.2f} ms, launches {o[c][2]:.0f} -> {w[c][2]:.0f}, stamp {o[c][3]:.2f} / {w[c][3]:.2f} us')
    for p in sorted(set(o[c][0])|set(w[c][0]),key=lambda p:-w[c][0][p]): print(f'{p:28s} {o[c][0][p]/1000:7.2f} -> {w[c][0][p]/1000:6.2f} ms')

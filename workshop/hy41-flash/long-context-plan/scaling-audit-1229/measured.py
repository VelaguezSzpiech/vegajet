from pathlib import Path
from statistics import median,mean
import re,collections
path=Path('/srv/dev-bulk/builds/hy41/cert-1229-1229/phase1target/server.log')
log=path.read_text()
h={}
g=collections.defaultdict(dict)
for line in log.splitlines():
    if line.startswith('PH1 '):
        d={k:float(v) for k,v in [s.split('=') for s in line.split()[1:]]}
        d['unassigned_us']=d['total_us']-sum(v for k,v in d.items() if k.endswith('_us') and k!='total_us')
        h[int(d['epoch'])]=d
    if line.startswith('PH1GPU '):
        e,r,t,k=re.fullmatch(r'PH1GPU epoch=(\d+) rank=(\d+) ticks=(\d+) label=(.*)',line).groups()
        g[int(e),int(r)][k]=int(t)/25000
for name,rows in [('stable',[v for v in h.values() if v['n']==4 and not v['rebound'] and not v['sampled']]),('marked',[v for v in h.values() if v['sampled']]),('first',[v for v in h.values() if v['n']==4 and v['rebound']])]:
    print(name,len(rows),'median',median(v['total_us'] for v in rows)/1000,'ms')
    print({k:round(mean(r[k] for r in rows)/1000,5) for k in rows[0] if k.endswith('_us')})
for (e,r),d in g.items():
    def group(k):
        if k in ('publication','far gather','index scan','site ffn'):return k
        if k.startswith('site'):return 'other exchange'
        if k.startswith('index'):return 'other index'
        if k.startswith('expert'):return 'expert'
        if k.startswith('attend'):return 'attend'
        if k.startswith(('ffn','dense','out','q_a','q_b','values','head')):return 'dense'
        return 'other'
    m=collections.Counter()
    for k,t in d.items():m[group(k)]+=t
    print(e,r,'span',round(sum(d.values()),4),{k:round(v,4) for k,v in m.items()})
    print('non-gather',round(sum(d.values())-d['far gather'],4),'wall less gather',round(h[e]['total_us']/1000-d['far gather'],4))

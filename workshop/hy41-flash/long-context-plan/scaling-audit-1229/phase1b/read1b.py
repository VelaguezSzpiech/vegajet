"""Read PH1 native diagnostics from a server log. Not a promotion verifier."""
from collections import defaultdict, Counter
import math,re,sys
from pathlib import Path
from statistics import median

def read(text):
    host={}
    devices=defaultdict(lambda:defaultdict(dict))
    for line in text.splitlines():
        if line.startswith('PH1 '):
            q={k:float(v) for k,v in (f.split('=') for f in line.split()[1:])}
            e=int(q['epoch'])
            if e in host or q['fences']!=0 or not all(math.isfinite(v) and v>=0 for v in q.values()):
                raise ValueError('bad host interval or fence count')
            q['other_us']=q['total_us']-sum(v for k,v in q.items() if k.endswith('_us') and k!='total_us')
            if q['other_us']<-.02:raise ValueError('overlapping host buckets')
            host[e]=q
        elif line.startswith('PH1GPU '):
            e,c,ticks,label=re.fullmatch(r'PH1GPU epoch=(\d+) rank=([012]) ticks=(\d+) label=(.+)',line).groups()
            row=devices[int(e)][int(c)]
            if label in row:raise ValueError('duplicate label')
            row[label]=int(ticks)/25000
    samples={e for e,q in host.items() if q['sampled']}
    steady=[q['total_us']/1000 for q in host.values() if q['n']==4 and not q['rebound'] and not q['sampled']]
    if not steady or not samples or samples!=set(devices):raise ValueError('missing marked steps or unmarked controls')
    print('stable unmarked median ms',median(steady),'n',len(steady))
    for e in sorted(samples):
        q=host[e]
        ranks=devices[e]
        if q['n']!=4 or q['rebound'] or set(ranks)!={0,1,2}:raise ValueError('invalid sample')
        totals=[sum(ranks[c].values()) for c in range(3)]
        slow=max(range(3),key=totals.__getitem__)
        print('epoch',e,'host ms',{k[:-3]:round(v/1000,4) for k,v in q.items() if k.endswith('_us')})
        print('device spans ms (overlap host)',totals,'slowest rank',slow)
        for c in range(3):
            labels=ranks[c]
            if 'publication' in labels or 'far gather' not in labels:raise ValueError('missing publication or gather stamps')
            groups=Counter()
            for k,v in labels.items():
                group=('sparse gather/fence' if k in ('publication','far gather') else
                    'index/pack' if k.startswith(('index','far pack')) else
                    'exchange incl. mixing' if k.startswith('site') else
                    'attention' if k.startswith('attend') else
                    'dense/MoE' if k.startswith(('ffn','expert','dense','out','q_a','q_b','values','head')) else 'other')
                groups[group]+=v
            print('rank',c,'ms',dict(groups),'raw',labels)
if __name__=='__main__':
    read(Path(sys.argv[1]).read_text())

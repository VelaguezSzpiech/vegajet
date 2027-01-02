"""ab.py LOG   per part: us a step (sum over layers) and median a layer, slowest card per layer, for each RANGE of each arm"""
import re,sys,collections,statistics as st
r={};cur=None
for l in open(sys.argv[1],errors='replace'):
    m=re.match(r'RANGE entry=(\d) .*from=(\d+)',l)
    if m: cur=(int(m[2]),int(m[1])); r[cur]=collections.defaultdict(dict); continue
    m=re.match(r'MRI layer=(-?\d+) part=(\S+) card=(\d) us=([\d.]+)',l)
    if m and cur: r[cur][m[2].replace('+index_k','')].setdefault(int(m[1]),{})[int(m[3])]=float(m[4])
    if l.startswith('address check'): cur=None
for f in sorted({k[0] for k in r}):
    print('from',f); E=[e for (a,e) in sorted(r) if a==f]; parts=sorted({p for e in E for p in r[f,e]})
    tot={e:0 for e in E}
    for p in parts:
        row=[]
        for e in E:
            d=r[f,e].get(p,{}); mean=[sum(c.values())/len(c) for c in d.values()]; s=sum(mean); tot[e]+=s
            row.append(f'{s:8.1f} ({st.median(mean) if mean else 0:5.2f})')
        if len(sys.argv)>2 or any(x in p for x in ('q_a','query','k_b','q_b','split','site_ffn')) : print(f'{p:28}',*row)
    print('all',{e:round(v) for e,v in tot.items()})

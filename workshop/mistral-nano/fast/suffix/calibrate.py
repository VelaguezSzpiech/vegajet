import os,json,statistics,bisect
from pathlib import Path
from collections import defaultdict
root=Path(os.environ['B'])
m=json.load(open(root/'baseline.json'))['metrics']
v=[x for x in m if x['op']=='verify' and not x['exact']]
for w in (1,2,4):
 rows={x['m']:x['ms'] for x in v if x['c']==w}
 print('M',w,' '.join(f'{k}={e["8192"]:.2f}/{e.get("1047552",e["249984"]):.2f}' for k,e in rows.items() if k<=w*6))
for name in ['', 'public-']:
 if not (root/(name+'mtp.jsonl')).exists():continue
 a=[json.loads(l) for l in open(root/(name+'mtp.jsonl'))]
 print(name,len(a),len(a[0]['margin']),len(a[0]['margin'][0]))
 for d in range(3):
    bins=[[] for i in range(9)]
    for x in a:
        for i,k in enumerate(x['accepted']):
            if k<d or i+1+d>=256:continue
            u=x['margin'][i][d] if len(x['margin'])==255 else x['margin'][d][i]
            bins[bisect.bisect_right((.5,1,1.5,2,3,4,6,10),u)].append(int(k>d))
    print(d,' '.join(f'{sum(v)}/{len(v)}={(sum(v)+1)/(len(v)+2):.2f}' for v in bins))
p=defaultdict(list)
for s in (root/'suffix/anchors').read_text().splitlines():
 n,i,k,a,r=s.split(); k,a,r=map(int,(k,a,r))
 if k>=5 and a>=5:p[bisect.bisect_right((6,7,9,13,21,33,65),k)].append(r)
for k,q in sorted(p.items()):print(k,len(q),*[round(sum(i>=j for i in q)/len(q),2) for j in (1,2,3,4,5,6,9,12)])

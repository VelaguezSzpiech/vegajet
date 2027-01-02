exec(open('score.py').read().split('for case,v in list(res.items()):')[0])
import glob
for (n,kind),v in res.items():
 ref={r['id']:r['ids'] for r in res[n,0]}
 steps=sum(sum(r['k_hist'])for r in v)
 draft=sum(x[2]for x in parts[n,kind] if x[0]=='D')*n/steps
 p=[x for x in parts[n,kind] if x[0]=='V'][1:]
 matches=sum(sum(a==b for a,b in zip(ref[r['id']],r['ids'])) for r in v)
 first=[next((j for j,(a,b) in enumerate(zip(ref[r['id']],r['ids'])) if a!=b),None)for r in v]
 full=sum((1 for t in p if t[1]>=n))
 print(n,kind,len(v),matches,*[round(x,3)for x in [median(63000/r['decode_ms']for r in v),63000/max(r['decode_ms']for r in v),63*len(v)/steps,draft,mean(x[1] for x in p),mean(x[2] for x in p),median(r['prefill_ms'] for r in v)]],first if matches!=64*len(v) else '')
a=list(map(json.loads,open(name+'.jsonl')))
print('VRAM',max(max(x[1]) for x in a),[max(max(y[i]for y in x[2].values())for x in a)for i in [0,1]],round(a[-1][0]-a[0][0],1))

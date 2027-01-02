import json,os
os.makedirs('/srv/ai/work/m5n-scratch/fin',exist_ok=True); R=[]
base={k:v for k,v in json.loads(open('../real.jsonl').readline()).items() if k not in('id','ids','max_new')}
src={}
for n in (0,1):
    for l in open(f'gen{n}.jsonl'): d=json.loads(l); src[d['id']]=d['ids']
    for l in open(f'gen{n}.log'):
        if l.startswith('VJ_M5N_RESULT'):
            d=json.loads(l.split(' ',1)[1]); p=src[d['id']]; f=f'/srv/ai/work/m5n-scratch/fin/{d["id"]}.f32'
            if os.path.exists(f): os.remove(f)
            R.append(dict(base,id=d['id'],ids=p+d['ids'],max_new=1,finals=f,plen=len(p)))
json.dump({r['id']:[r['ids'],r.pop('plen')] for r in R},open('data.json','w'))
open('fin.jsonl','w').write('\n'.join(map(json.dumps,R))+'\n'); print(len(R),'texts',sum(len(r['ids']) for r in R),'tokens')

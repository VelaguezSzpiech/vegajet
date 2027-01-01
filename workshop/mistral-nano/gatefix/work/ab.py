import json
b=json.loads(open('/srv/dev-bulk/builds/m5n/final/work/smoke.jsonl').readline()); r=b['ids']; long=[(x*7+i*13)%60000+100 for i,x in enumerate((r*200)[:480])]
R=[dict(b,id='warm',max_new=20,chunk='1')]
for n in (1,2):
    R.append(dict(b,id=f'raw{n}',ids=r[:2],max_new=500,chunk='1'))
    for c in (2,3,4): R.append(dict(b,id=f'm{c}_{n}',ids=long,max_new=4,chunk=str(c)))
R.append(dict(b,id='mtp',ids=long[:40],max_new=60,spec='mtp',k='3',chunk='4'))
for d in R: d.pop('dump',None)
open('/srv/dev-bulk/builds/m5n/gatefix/work/ab.jsonl','w').write('\n'.join(map(json.dumps,R))+'\n')

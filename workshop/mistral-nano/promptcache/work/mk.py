import json,random
random.seed(5)
src=[json.loads(l) for l in open('/srv/dev-bulk/builds/m5n/batch2/work/pre.jsonl')]
by={len(r['ids']):r['ids'] for r in src}
print(sorted(by))
long=max(by.values(),key=len); mid=by.get(2581) or sorted(by.values(),key=len)[-2]; sm=by[min(k for k in by if k>=512)]
def out(name,rows):
    with open(name,'w') as f:
        for r in rows: f.write(json.dumps(r)+'\n')
seq=[('cold2581',mid),('same2581',mid),('turn2',mid+sm[40:340]),('turn2again',mid+sm[40:340]),('branch',mid[:1000]+sm[40:540]),('branch2',mid[:1000]+long[3000:3400]),
     ('grid640',mid[:640]),('grid640again',mid[:640]),('short',sm[:20]),('short33',sm[:33]),('short33again',sm[:33]),('long',long),('longagain',long),('longturn',long+sm[40:240])]
rows=[]
for spec in ('off','mtp'):
    for n,ids in seq: rows.append(dict(id=f'{spec}/{n}',ids=ids,max_new=12,spec=spec,**({'k':'3','gate':'1'} if spec=='mtp' else {})))
out('chk.jsonl',rows)
# several chats: each prompt with and without the cache, mixed, every text twice
r=[]
for i,(n,ids) in enumerate(seq[:11]):
    for c in (1,0): r.append(dict(id=f'{n}/{c}',ids=ids,max_new=40,cache=c))
random.shuffle(r); out('lanes.jsonl',r)

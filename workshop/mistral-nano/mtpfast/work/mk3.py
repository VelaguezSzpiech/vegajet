import json,sys
sys.path.insert(0,'../src/tools/m5n'); from m5n_tok import Tekken
t=Tekken('/srv/dev-bulk/builds/m5n/engine/work/tekken.json')
Q={'h:storm':'Describe a storm passing over a small fishing village, in about 250 words.','h:chess':'Why do people still enjoy playing chess? Answer in a few paragraphs.','h:roman':'Tell me how Roman aqueducts worked and why they mattered.','h:friend':'Write an email to a friend explaining why you decided to move to the countryside.','h:coffee':'How does the way coffee is roasted change its taste?','h:debate':'Give a balanced view on whether children should have homework.','h:detective':'Write the opening of a detective story set in Lisbon.','h:immune':'Explain how the immune system remembers past infections.'}
old=[json.loads(l) for l in open('real.jsonl')]
tail=[34,1073,2587,5873,9371,1046,35]
base={k:v for k,v in old[2].items() if k not in('id','ids','max_new')}; g={k:v for k,v in next(d for d in old if d['id']=='lighthouse/fast-gated').items() if k not in('id','ids','max_new')}
_b=next(d["ids"] for d in old if d["id"]=="bread/raw"); P={k:_b[:_b.index(3)+1]+t.encode(q)+[4]+tail for k,q in Q.items()}
b=next(d['ids'] for d in old if d['id']=='bread/raw')
P['bread']=b
for p in ('lighthouse','letter','rivers','n:market','n:sleep'): P[p]=next(d['ids'] for d in old if d['id']==p+'/raw')
R=[dict(base,id='warm/raw',ids=b,max_new=8),dict(g,id='warm/fast-gated',ids=b,max_new=8)]
for p,i in P.items():
    R+= [dict(base,id=p+'/raw',ids=i,max_new=250 if p[:2]=='h:' else 200),dict(g,id=p+'/fast-gated',ids=i,max_new=250 if p[:2]=='h:' else 200)]
open('real3.jsonl','w').write('\n'.join(map(json.dumps,R))+'\n'); print(len(R),P['h:chess'], t.decode(b)[:200])

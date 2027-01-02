# Training text for the draft head: the model's own answers. Topics 0..39 train, 40..47 held out (never trained on).
import json,sys
sys.path.insert(0,'../../src/tools/m5n'); from m5n_tok import Tekken
t=Tekken('/srv/dev-bulk/builds/m5n/engine/work/tekken.json')
T='''volcanoes|the French Revolution|sourdough baking|how vaccines work|learning the piano|black holes|urban gardening|the Silk Road|time management|sleep and memory|electric cars|the history of tea|marathon training|photography basics|coral reefs|medieval castles|personal budgeting|bees and pollination|the invention of printing|jazz music|earthquakes|raising a puppy|the Roman army|climate and weather|public speaking|how bridges stand up|Japanese cuisine|the human heart|moving to a new city|glaciers|board games|the space race|poetry|bicycle repair|migration of birds|the industrial revolution|friendship in adulthood|how computers store data|olive oil|lighthouses|whales|job interviews|the Vikings|solar power|childhood reading|deserts|woodworking|the moon'''.split('|')
Q=['Explain {} to a curious teenager in a few paragraphs.','Write a short story in which {} play an important part.','What are the most common misunderstandings about {}? Answer in prose.','Write a friendly letter to a relative about {}.','Give a thoughtful essay on why {} matter to ordinary people.']
real=[json.loads(l) for l in open('../real.jsonl')]
b=next(d['ids'] for d in real if d['id']=='bread/raw'); tail=[34,1073,2587,5873,9371,1046,35]; g={k:v for k,v in next(d for d in real if d['id']=='lighthouse/fast-gated').items() if k not in('id','ids','max_new')}
R=[[],[]]
for i,x in enumerate(T):
    for j,q in enumerate(Q): R[(i*5+j)%2].append(dict(g,id=f'{"v" if i>=40 else "t"}{i:02d}_{j}',ids=b[:b.index(3)+1]+t.encode(q.format(x))+[4]+tail,max_new=350))
for n,r in enumerate(R): open(f'gen{n}.jsonl','w').write('\n'.join(map(json.dumps,r))+'\n'); print(n,len(r),sum(d['max_new'] for d in r))

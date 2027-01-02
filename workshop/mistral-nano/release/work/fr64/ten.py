import concurrent.futures as cf, json, time, urllib.request, subprocess as sp, tempfile
from pathlib import Path
assert json.load(urllib.request.urlopen('http://127.0.0.1:8137/v1/models'))['data'][0]['context_length']==250880
def batch(n,f):
    start=time.monotonic()
    with cf.ThreadPoolExecutor(n) as pool:
        out=list(pool.map(f,range(n)))
    print('batch',n,'wall',round(time.monotonic()-start,3))
    return out
def probe(i):
    text=f'Your conversation is number {i}. ' + ('The location of the lighthouse was recorded on the map in blue ink. '*40) + 'Describe the shore in three sentences.'
    q=urllib.request.Request('http://127.0.0.1:8137/v1/chat/completions',json.dumps(dict(messages=[dict(role='user',content=text)],max_tokens=42)).encode(),{'Content-Type':'application/json'})
    r=json.load(urllib.request.urlopen(q,timeout=60))
    return r['choices'][0]['message']['token_ids']
cold=batch(10,probe)
warm=batch(10,probe)
assert cold==warm and len(cold)==10
print('parity',sum(map(len,cold)))
topics='glaciers volcanoes beavers forests dolphins tides meteors pottery rivers mountains'.split()
with tempfile.TemporaryDirectory(dir='.') as tmp:
    def pi(i):
        topic=topics[i]
        text=f'Write a vivid factual paragraph of 120 words about {topic}. Begin immediately. No headings.' if turn==1 else 'Continue on that same subject in 70 words. Name it explicitly in the first sentence.'
        p=sp.run(['../../../pi-nano','--long','--session',str(Path(tmp).resolve()/f'{i}.jsonl')],input=text,capture_output=True,text=True,timeout=65)
        print(json.dumps(dict(turn=turn,i=i,topic=topic,rc=p.returncode,words=len(p.stdout.split()),sample=p.stdout[:90],error=p.stderr[-120:])))
        return not p.returncode and len(p.stdout.split())>25
    for turn in (1,2):
        print('turn',turn,'prose',sum(batch(10,pi)))

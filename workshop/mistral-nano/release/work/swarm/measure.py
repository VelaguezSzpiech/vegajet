import concurrent.futures as cf, subprocess as sp, json, time, urllib.request, sys, pathlib, tempfile
P=pathlib.Path
sys.path.insert(0,'../../src/tools/m5n')
from nano import Tekken,TOKENIZER
tok=Tekken(TOKENIZER)
topics='tidal currents glaciers forests weather navigation astronomy music pottery'.split()
def batch(fn):
    start=time.monotonic()
    with cf.ThreadPoolExecutor(8) as pool:
        result=list(pool.map(fn,range(8)))
    print('wall',round(time.monotonic()-start,3))
    return result
with tempfile.TemporaryDirectory(dir='.') as tmp:
    def pi(i):
        p=sp.run(['../../../pi-nano','--session',str(P(tmp).resolve()/f'{i}.jsonl'),'--',prompt(i)],capture_output=True,text=True,timeout=40)
        print('pi',i,p.returncode,p.stdout[-120:],p.stderr[-160:])
        return p.returncode==0 and bool(p.stdout.strip())
    prompt=lambda i:f'Remember the word {topics[i]}. Reply only with that word.'
    print('pi first',batch(pi))
    prompt=lambda i:'What word did I ask you to remember? Reply only with the word.'
    print('pi second',batch(pi))
docs='\n'.join(p.read_text() for p in sorted(P('../../src/docs/kb').glob('*.md'))[:12])
body=tok.encode((docs+'\n'+P('../../src/docs/RIG_POLICY.md').read_text()+'\n'+P('../../../LEARNINGS.md').read_text())[:100000])
assert len(body)>9000
chats=[[dict(role='user',content='Read this technical background for style only.\n'+tok.decode(body[:7460])+f'\nNow write a 500-word prose essay on {topic}. Begin immediately.')] for i,topic in enumerate(topics)]
def request(i):
    start=time.monotonic()
    q=urllib.request.Request('http://127.0.0.1:8137/v1/chat/completions',json.dumps(dict(messages=chats[i],max_tokens=224)).encode(),{'Content-Type':'application/json'})
    with urllib.request.urlopen(q,timeout=100) as f:r=json.load(f)
    t=r['timings']; u=r['usage']; m=r['choices'][0]['message']
    print(json.dumps(dict(lane=i,wall=time.monotonic()-start,**t,**u,visible=len(tok.encode(m['content'])),sample=m['content'][:55])))
    chats[i].extend([m,dict(role='user',content='Continue the essay with a different example, in 400 words.')])
batch(request)
batch(request)

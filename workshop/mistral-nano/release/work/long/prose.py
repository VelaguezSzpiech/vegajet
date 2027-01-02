import concurrent.futures as cf, subprocess as sp, json, time, urllib.request, tempfile
from pathlib import Path
info=json.load(urllib.request.urlopen('http://127.0.0.1:8137/v1/models'))
print(info)
assert info['data'][0]['context_length']==250880
topics='glaciers volcanoes beavers forests dolphins tides meteors pottery'.split()
with tempfile.TemporaryDirectory(dir='.') as tmp:
    def pi(i):
        topic=topics[i]
        if turn==1:
            background=Path('../../../LEARNINGS.md').read_text()[100*i:100*i+4800]
            text=f'Your subject is {topic}. Here is unrelated technical material to ignore:\n{background}\nEnd of unrelated material. Write a vivid, factual prose passage of 140 words on {topic}. No headings.'
        else:
            text='Write a second paragraph of 100 words about the same subject. Name it explicitly in the first sentence.'
        start=time.monotonic()
        p=sp.run(['../../../pi-nano','--long','--session',str(Path(tmp).resolve()/f'{i}.jsonl')],input=text,capture_output=True,text=True,timeout=85)
        print(json.dumps(dict(turn=turn,i=i,topic=topic,elapsed=time.monotonic()-start,rc=p.returncode,words=len(p.stdout.split()),sample=p.stdout[:110],error=p.stderr[-150:])))
        return not p.returncode and len(p.stdout.split())>30
    for turn in (1,2):
        start=time.monotonic()
        with cf.ThreadPoolExecutor(8) as pool:
            successes=list(pool.map(pi,range(8)))
        print('turn',turn,'wall',time.monotonic()-start,'prose',sum(successes))

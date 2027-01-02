"""One real shared document, exact prompt forks and different Pi questions."""
import hashlib, os
import sys, pathlib, tempfile, time, subprocess, concurrent.futures, urllib.request, json
from pathlib import Path
sys.path.insert(0,'../../src/tools/m5n')
from nano import Tekken,TOKENIZER,encode
# Pi tokenizes with the local server.
topics='glaciers volcanoes beavers forests dolphins tides meteors pottery rivers mountains'.split()
system=f'You are a prose assistant. Give the requested answer directly.\n\n<model>\nYou are powered by the model Nano long swarm (id: mistral-5-nano, provider: nano-local).\n</model>\n\n<cwd>\n{Path.cwd()}\n</cwd>'
def msgs(text):
    return [dict(role='system',content=system),dict(role='user',content=text)]
questions=json.loads(Path('../wave/fixture.json').read_text())
with tempfile.TemporaryDirectory(dir='.') as tmp:
    def pi(i):
        start=time.monotonic()
        text=questions[i] if turn==1 else 'Continue on the same subject in one short paragraph.'
        p=subprocess.run(['../../../pi-nano','--long','--session',str(Path(tmp).resolve()/f'{i}.jsonl')],input=text,capture_output=True,text=True,timeout=400)
        print(json.dumps(dict(turn=turn,i=i,topic=topics[i],rc=p.returncode,elapsed=time.monotonic()-start,words=len(p.stdout.split()),sha=hashlib.sha256(p.stdout.encode()).hexdigest(),sample=p.stdout[:95],error=p.stderr[-180:])),flush=True)
        return not p.returncode and len(p.stdout.split())>20
    for turn,lanes in [(1,range(10)),(2,range(10))]:
        n=len(lanes)
        start=time.monotonic()
        with concurrent.futures.ThreadPoolExecutor(n) as pool:
            ok=list(pool.map(pi,lanes))
        print('turn',turn,'wall',time.monotonic()-start,'prose',sum(ok),flush=True)

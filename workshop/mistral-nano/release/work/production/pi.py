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
    tok=Tekken(TOKENIZER)
    tool=tok.decode(tok.encode(questions[0])[12000:44768])+"\nSummarize this tool output in one sentence."
    def pi(i):
        start=time.monotonic()
        text=tool if i==10 else questions[i] if turn==1 else 'Continue on the same subject in one short paragraph.'
        env=os.environ.copy()
        if i!=10:
            env.update(NANO_START_DIR=str(barrier),NANO_START_COUNT=str(size))
            if turn==1 and size==8:text+=" Use a concrete example."
        p=subprocess.run(['../../../pi-nano','--long','-e',str(Path('../production/sync.js').resolve()),'--session',str(Path(tmp).resolve()/f'{size}-{i}.jsonl')],env=env,input=text,capture_output=True,text=True,timeout=400)
        print(json.dumps(dict(turn=turn,i=i,size=size,topic=topics[i] if i<10 else 'tool',rc=p.returncode,elapsed=time.monotonic()-start,words=len(p.stdout.split()),sha=hashlib.sha256(p.stdout.encode()).hexdigest(),sample=p.stdout[:95],error=p.stderr[-180:])),flush=True)
        return not p.returncode and len(p.stdout.split())>20
    for size,turn in [(8,1),(10,1),(10,2),(8,2)]:
        barrier=Path(tmp).resolve()/f"start-{size}-{turn}"
        barrier.mkdir()
        print("BEGIN" ,size,turn,flush=True)
        start=time.monotonic()
        stress=size==8 and turn==2
        with concurrent.futures.ThreadPoolExecutor(11) as pool:
            replies=[pool.submit(pi,i) for i in range(size)]
            if stress:
                while len(list(barrier.iterdir()))<size and time.monotonic()-start<20:time.sleep(.02)
                time.sleep(.5)
                long=pool.submit(pi,10)
            ok=[r.result() for r in replies]
            print("END",size,turn,"wall",time.monotonic()-start,"prose",sum(ok),flush=True)
            if stress:print("INTERLEAVE",long.result(),"all_wall",time.monotonic()-start,flush=True)

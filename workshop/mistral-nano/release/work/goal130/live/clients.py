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
import struct
where=Path(__file__).resolve().parent
def tokens(f):
 n=struct.unpack('I',f.read(4))[0]
 return list(struct.unpack(f'{n}i',f.read(n*4)))
tok=Tekken(TOKENIZER)
with open('../production/fixture/private.bin','rb') as f,open('../packed/one/recall.bin','rb') as g:
 q=tokens(f);target=q[:249984]+tokens(g)
recall=tok.decode(target[target.index(tok.special['[INST]'])+1:-1])
assert encode(tok,msgs(recall),'low')==target and encode(tok,msgs(questions[0]),'low')==q
tool=tok.decode(tok.encode(questions[0])[12000:44768])+"\nSummarize this tool output in one sentence."
if '--check' in sys.argv:
 print('Pi prompt IDs verified',len(q),len(target),len(encode(tok,msgs(tool),'low')))
 sys.exit()
success=True
truncation="Response was truncated: the model reached its output token limit."
with tempfile.TemporaryDirectory(dir=where) as tmp:
 def pi(i):
  env=os.environ.copy()
  env['NANO_OUT']='844' if turn==3 else '256'
  env.update(NANO_START_DIR=str(barrier),NANO_START_COUNT='10',NANO_DELAY_READ='1' if i==10 else '0')
  text=tool if i==10 else recall if turn==3 else questions[i] if turn!=2 else 'Continue on the same subject. Give three substantial paragraphs with detailed examples and at least 350 words.'
  sess=Path(tmp)/f'{1 if turn==2 else turn}-{i}.jsonl'
  p=subprocess.run(['../../../pi-nano','--long','-e',str(where/'sync.js'),'--session',str(sess)],env=env,input=text,capture_output=True,text=True,timeout=360)
  hits=[word in p.stdout.lower() for word in ('conductor','70dc','74dc')] if turn==3 else []
  row=dict(i=i,turn=turn,rc=p.returncode,recall=hits,chars=len(p.stdout),error=p.stderr[-180:] if p.returncode else '')
  sys.stdout.write('CLIENT '+json.dumps(row)+'\n')
  sys.stdout.flush()
  raw_pass=not p.returncode and all(hits)
  # Match only this exact cap condition. The run script also requires
  # server evidence of 256 IDs with finish=length for every clipped client.
  capped=turn!=3 and p.returncode==1 and p.stderr.rstrip('\n')==truncation
  return raw_pass, raw_pass or capped
 for size,turn in [(10,1),(10,2),(10,3),(9,4)]:
  if turn==4:time.sleep(10)  # separate the 32K trial from the recall load
  barrier=Path(tmp)/f'start-{turn}';barrier.mkdir()
  print('BEGIN',size,turn,flush=True)
  start=time.monotonic()
  with concurrent.futures.ThreadPoolExecutor(11) as pool:
   replies=[pool.submit(pi,i) for i in range(size)]
   if turn==4: long=pool.submit(pi,10)
   ok=[r.result() for r in replies]
   success=success and all(x[1] for x in ok)
   print('END',size,turn,'wall',time.monotonic()-start,'client_pass',sum(x[0] for x in ok),flush=True)
   if turn==4:
    read_ok=long.result()[1]
    success=success and read_ok
    print('INTERLEAVE',read_ok,'all_wall',time.monotonic()-start,flush=True)
if not success:sys.exit('one or more Pi requests or recall checks failed')

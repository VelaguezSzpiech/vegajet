import os,pathlib,time,concurrent.futures,subprocess,json,sys,tempfile
from pathlib import Path
w=Path(__file__).parent
trunc="Response was truncated: the model reached its output token limit."
assert (w/'final.log').read_text().count('NANO_METRICS ')==38
with tempfile.TemporaryDirectory(dir=w) as d:
 d=Path(d);barrier=d/'barrier';barrier.mkdir()
 prompt='Continue on the same subject. Give three substantial paragraphs with detailed examples and at least 350 words.'
 def pi(i):
  raw=(w/'preserve'/f'1-{i}.jsonl').read_text().splitlines(keepends=True)
  r=list(map(json.loads,raw));assert len(r)==8 and r[5]['message']['role']=='assistant' and r[5]['message']['stopReason']=='length'
  assert r[6]['message']['role']=='user' and r[6]['message']['content'][0]['text']==prompt
  sess=d/f'1-{i}.jsonl';sess.write_text(''.join(raw[:6]))
  env=os.environ.copy();env.update(NANO_OUT='256',NANO_START_DIR=str(barrier),NANO_START_COUNT='10',NANO_DELAY_READ='0')
  p=subprocess.run(['../../../pi-nano','--long','-e',str(w/'sync.js'),'--session',str(sess)],env=env,input=prompt,capture_output=True,text=True,timeout=60)
  row=dict(i=i,turn=2,rc=p.returncode,recall=[],chars=len(p.stdout),error=p.stderr[-180:] if p.returncode else '')
  sys.stdout.write('CLIENT '+json.dumps(row)+'\n');sys.stdout.flush()
  return p.returncode==0 or (p.returncode==1 and p.stderr.strip()==trunc)
 print('BEGIN 10 2',flush=True)
 start=time.monotonic()
 with concurrent.futures.ThreadPoolExecutor(10) as pool:
  ok=list(pool.map(pi,range(10)))
 print('END 10 2 wall',time.monotonic()-start,'client_pass',sum(ok),flush=True)
 assert all(ok)

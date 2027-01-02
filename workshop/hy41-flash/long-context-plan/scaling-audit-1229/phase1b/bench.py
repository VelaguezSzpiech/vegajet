from pathlib import Path
import concurrent.futures as cf, json, os, re, socket, subprocess as sp, time, urllib.request as http,sys
R=Path('/srv/dev/projects/hy41-flash')
L=Path('/srv/dev-bulk/builds/hy41/prod/live')
O=Path('capture')
O.mkdir()
sys.path.insert(0,str(L/'build/engines/hy41'))
from guarded import Watch
w=Watch()
for _ in range(3):
 if not w.publish(O/'ready.frame'):raise SystemExit('not cool')
 time.sleep(.25)
with socket.socket() as s:
 s.bind(('127.0.0.1',0))
 port=s.getsockname()[1]
url=f'http://127.0.0.1:{port}'
def ask(d,i,kind):
 codes,ids=json.loads(Path(f'inputs/{d}-{i}.json').read_text())
 data=dict(prompt=ids,drafts=False,max_tokens=512,prefix_cache='off',return_token_ids=True)
 req=http.Request(url+'/v1/completions',json.dumps(data).encode(),{'Content-Type':'application/json'})
 with http.urlopen(req,timeout=12500) as f:a=json.load(f)
 (O/f'{d}-{i}-{kind}.json').write_text(json.dumps(a))
 assert a['usage']['prompt_tokens']==len(ids) and a['usage']['prompt_tokens_details']['cached_tokens']==0
 text=a['choices'][0]['text']
 hits=[text.find(c) for c in codes]
 print(d,i,kind,len(ids),len(a['token_ids']),sum(k>=0 for k in hits),hits==sorted(hits) and min(hits)>=0,flush=True)
 return a['token_ids']
log=O/'server.log'
cmd=[str(R/'card.sh'),'live','21600','2400','--',str(L/'serve.sh'),str(port),'247552','--stock','--reset-far-padding','--trace-committed','2','--slot-width','4']
with log.open('xb') as f:
 p=sp.Popen(cmd,cwd=R/'prod/work',stdout=f,stderr=sp.STDOUT,start_new_session=True,stdin=sp.DEVNULL,env=dict(os.environ,VJ_LANE='prod',HY41_POWER_CAP='175'))
job=None
try:
 for _ in range(2760):
  if p.poll()!=None:raise RuntimeError(('server exited',p.returncode))
  if job is None:
   m=re.search(r'^HY41 live (.+)$',log.read_text(errors='replace'),re.M)
   if m:
    job=json.loads(m[1])['job']
    assert re.fullmatch('[a-f0-9]{32}',job)
    print(job,flush=True)
  if job:
   try:
    with http.urlopen(url+'/',timeout=2) as f:h=json.load(f)
   except (OSError,ValueError):pass
   else:
    if h.get('active_slots')==4 and h.get('drafts')==False and 'ready on http' in log.read_text(errors='replace'):break
  time.sleep(1)
 else:raise TimeoutError('ready')
 for d in range(3):
  with cf.ThreadPoolExecutor(4) as pool:
   group=list(pool.map(lambda i:ask(d,i,'joint'),range(4)))
  for i in range(4):
   if ask(d,i,'serial')!=group[i]:raise RuntimeError(('token parity failed',d,i))
  print('ID parity',d,flush=True)
finally:
 if job and p.poll()==None:
  with (L/('shutdown.'+job)).open('x') as out: print(O.resolve(),file=out)
 if p.wait(timeout=90)!=0:raise RuntimeError(('server status',p.returncode))

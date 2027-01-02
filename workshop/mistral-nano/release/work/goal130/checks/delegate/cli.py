"""Child CLI tests using a fixed in-memory, socket-denying transport."""
from pathlib import Path
import tempfile,os,subprocess,sys,json,shutil,hashlib,stat,fcntl
root=Path(__file__).resolve().parent
cli='$HOME/.local/bin/nano-delegate'
assert Path(cli).resolve()==(root.parents[3]/'src/tools/m5n/nano_delegate.py').resolve()
assert os.access(cli,os.X_OK)
with tempfile.TemporaryDirectory(dir=root) as temp:
 b=Path(temp);home=b/'home';home.mkdir(mode=0o700)
 ctx=b/'ref';ctx.write_text('Á reference 𝛂\n')
 cwd=b/'project';cwd.mkdir();other=b/'other';other.mkdir()
 log=b/'http.jsonl'
 case=0
 def run(argv=(),stdin='',rc=0,mode='normal',profile='q8',workers=1,work=cwd,who=home):
  global case
  env=dict(PATH='/usr/local/bin:/usr/bin:/bin',HOME=str(who),LC_ALL='C.UTF-8',TEMP=str(b),TMPDIR=str(b),PYTHONDONTWRITEBYTECODE='1',PYTHONPATH=str(root/'fixture'),
     FIXTURE_LOG=str(log),FIXTURE_MODE=mode,FIXTURE_PROFILE=profile,FIXTURE_THREADS=str(workers),HTTP_PROXY='http://invalid.localhost:1',HTTPS_PROXY='http://invalid.localhost:2')
  log.write_text('')
  if case==0:
   p=subprocess.run(['/usr/bin/env','python3','-c','import http.client,socket;assert http.client.HTTPConnection.__name__=="Local" and socket.socket.connect.__name__=="disabled"'],cwd=work,env=env,check=True)
   log.write_text('')
  p=subprocess.run([cli,*argv],input=stdin,cwd=work,env=env,capture_output=True,text=True,timeout=10)
  case+=1
  records=[json.loads(line) for line in log.read_text().splitlines()]
  assert records and records.pop(0)==['fixture-installed']
  if rc is not None:assert p.returncode==rc,(argv,p.returncode,p.stdout[-50:],p.stderr[-240:])
  assert 'Traceback' not in p.stderr and 'HIDDEN-REASONING' not in p.stdout+p.stderr
  return p,records
 def folder(name,profile='q8',work=cwd,who=home):
  digest=hashlib.sha256(json.dumps([str(work),profile,name]).encode()).hexdigest()
  return who/'.local/state/nano-delegate'/digest
 def perms(p):return stat.S_IMODE(p.stat().st_mode)
 p,r=run(['--status']);assert len(r)==1 and json.loads(p.stdout)['profile']=='q8'
 p,r=run(['--status'],profile='turbo');assert len(r)==1 and json.loads(p.stdout)['profile']=='turbo'
 p,r=run(['--status','--turbo'],rc=1);print('status --turbo against q8',p.returncode)
 p,r=run(['--status','--wait','1'],mode='delay');assert len(r)==2
 for mode in ('offline','redirect','old','bad-json'):
  p,r=run(['never-submit'],rc=2,mode=mode);assert len(r)==1 and r[0][0]=='GET'
 for profile,argv in [('turbo',['private']),('q8',['--turbo','private']),('other',['private'])]:
  p,r=run(argv,rc=2,profile=profile);assert len(r)==1 and r[0][0]=='GET'
 print('PASS status, delayed start, timeout, alternate profiles, wrong metadata, redirects and malformed discovery')
 for argv in [[],[' '],['--lane','11','task'],['--lane','0','task'],['--wait','1801'],['--wait','-1'],['--max-tokens','0'],['--max-tokens','4097'],['--status','task'],['--status','--lane','1'],['--batch','task'],['--lane','1','--batch'],['--batch','--context','-'],['--j','x']]:
  p,r=run(argv,rc=2);assert not r
 task=lambda n,p='test':dict(lane=n,prompt=p)
 batch=lambda t:json.dumps({'tasks':t},ensure_ascii=False)
 for bad in ['{','null','[]',batch([]),batch([task(1),task(1)]),batch([task(True)]),batch([task(1,'')]),batch([task(1,1)]),batch([dict(task(1),more=2)]),batch([task(n) for n in range(1,12)]),batch([task(1.0)]),batch([None])]:
  p,r=run(['--batch'],bad,rc=2);assert not r
 print('PASS invalid input and flag conflicts rejected before network submission')
 p,r=run([],stdin='hello');assert p.stdout=='output-hello\n' and r[1][2]['max_completion_tokens']==4096
 p,r=run(['--context','-','--lane','10','--json','--max-tokens','18','question'],stdin='body');assert r[1][2]['max_completion_tokens']==18 and r[1][2]['messages'][-1]['content']=='body\n\nquestion'
 assert json.loads(p.stdout)['replies'][0]['lane']==10
 assert not (home/'.local/state').exists()
 name='../path/escape'; ids=[10,1,7,5,4,8,2,6,9,3]
 tasks=[task(i,'worker-'+str(i)) for i in ids]
 p,r=run(['--session',name,'--batch','--context',str(ctx)],batch(tasks),workers=10)
 replies=json.loads(p.stdout)['replies']
 assert [z['lane'] for z in replies]==ids
 assert [z['text'] for z in replies]==['output-worker-'+str(i) for i in ids]
 assert len(r)==11 and all(q[2]['messages'][-1]['content'].startswith(ctx.read_text()+'\n\n') for q in r[1:])
 d=folder(name);assert perms(d)==0o700
 for i in ids:
  f=d/f'{i}.json'
  text=f.read_text();turns=json.loads(text)
  assert len(turns)==2 and turns[1]=={'role':'assistant','content':'output-worker-'+str(i)} and 'HIDDEN-REASONING' not in text and 'token_ids' not in text and perms(f)==0o600 and perms(f.with_suffix('.lock'))==0o600
 assert not (b/'escape').exists()
 p,r=run(['--session',name,'--lane','10','next']);assert len(r[1][2]['messages'])==4 and r[1][2]['messages'][2]['content']=='output-worker-10'
 p,r=run(['--session',name,'--turbo','new'],profile='turbo');assert len(r[1][2]['messages'])==2 and folder(name,'turbo').is_dir()
 p,r=run(['--session',name,'new'],work=other);assert len(r[1][2]['messages'])==2 and folder(name,work=other).is_dir()
 p,r=run(['--session',name,'new'],who=b/'otherhome');assert len(r[1][2]['messages'])==2 and folder(name,who=b/'otherhome').is_dir()
 print('PASS real CLI, stdin, UTF-8 shared context, 10 concurrent requests, ordered replies, private modes, visible-only history and HOME/cwd/profile/lane isolation')
 first=d/'1.json';saved=first.read_bytes()
 with first.with_suffix('.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  p,r=run(['--session',name,'blocked'],rc=1)
  assert len(r)==1 and 'already in use' in p.stderr and first.read_bytes()==saved
 first.write_text('[{"role":"assistant","content":"bad"}]')
 p,r=run(['--session',name,'blocked'],rc=1)
 assert len(r)==1 and 'Invalid history' in p.stderr
 first.write_bytes(saved)
 for prompt in ('wrong-model','disconnect','redirect','oversize','bad-json','server-fail','broken'):
  p,r=run(['--session',name,prompt],rc=1);assert first.read_bytes()==saved and len(r)==2
 p,r=run(['--session',name,'--batch'],batch([task(1,'server-fail'),task(2,'ok')]),rc=1,workers=2)
 a,c=json.loads(p.stdout)['replies']
 assert 'error' in a and c['text']=='output-ok' and first.read_bytes()==saved and len(json.loads((d/'2.json').read_text()))==4
 p,r=run(['--session',name,'clipped'],rc=1)
 assert p.stdout=='output-clipped\n' and 'incomplete' in p.stderr
 assert first.read_bytes()==saved
 previous=first.read_bytes()
 p,r=run(['--session',name,'blank'],rc=1)
 assert not p.stdout and 'No visible answer' in p.stderr
 assert first.read_bytes()==previous
 print('PASS empty and capped responses leave prior successful history unchanged')
 print('PASS lock contention, invalid and preserved histories, per-lane HTTP failures, malformed responses, output cap and blank replies')
 p,r=run(['--turbo','--status'],profile='turbo');assert json.loads(p.stdout)['profile']=='turbo'
 for extra in (['--session','   ','x'],['--context',str(b/'missing'),'x']):
  p,r=run(extra,rc=2);assert len(r)==1 and r[0][0]=='GET'
 ctx.write_text('a'*(16<<20))
 p,r=run(['--context',str(ctx),'x'],rc=1)
 assert len(r)==1 and r[0][0]=='GET' and '16 MiB' in p.stderr
 print('PASS 16 MiB request cap enforced before POST')
 print('PASS',case,'CLI invocations via installed link with in-memory fixture only')


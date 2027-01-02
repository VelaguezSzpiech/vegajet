"""One reviewed transaction. Preserve original ten-slot routes, contents and sessions."""
import ast,signal,os,subprocess,shutil,time,tempfile,sys,json,hashlib,runpy,fcntl
from pathlib import Path
if not __debug__:raise SystemExit("Install needs Python assertions")
os.umask(0o077)
w=Path(__file__).resolve().parent
os.chdir(w)
b=w.parent
m=b.parent
h=Path('$HOME')
links=h/'.local/bin'
skill=h/'.agents/skills/nano-swarm'
prod=b/'production'
wide=b/'swarm4/staged'
src=Path('/srv/dev/projects/m5n-fast')
stage=w/'t4'
def get(*args):return subprocess.check_output(list(map(str,args)))
def check(*args,**kw):subprocess.run(list(map(str,args)),check=True,**kw)
def protect(tag):check('bash',b/'protect',tag)
def sha(f):
 with f.open('rb') as fd:return hashlib.file_digest(fd,'sha256').hexdigest()
def state(f):
 if f.is_symlink():return ('link',os.readlink(f),sha(f))
 if f.exists():
  assert f.is_file()
  return ('file',f.stat().st_mode & 0o777,sha(f))
 return ('absent',None,None)
def swap(f,x,mode):
 if not f.parent.exists():f.parent.mkdir(mode=0o700,parents=False)
 with tempfile.TemporaryDirectory(prefix='.nano-',dir=f.parent)as tmp:
  z=Path(tmp)/f.name
  if mode=='link':z.symlink_to(x)
  else:shutil.copyfile(x,z);z.chmod(mode)
  os.replace(z,f)
def old(n):
 return hashlib.sha256(get('git','-C',src,'show','9e386d40:tools/m5n/'+n)).hexdigest()
def targets():
 for n in ('nano-delegate','pi-swarm','pi-nano','nano-swarm.ts','nano-budget.js','SWARM.md'):
  x=m/n
  assert state(x)[0]=='file' and sha(x)==old('nano_delegate.py' if n=='nano-delegate' else n),x
  if n in ('nano-delegate','pi-swarm','pi-nano'):assert (links/n).resolve()==x
  y=(w/'docs' if n=='SWARM.md'else stage/'client')/n
  if sha(y)!=sha(x):yield x,y,state(x)[1]
 for n,filename in [('SKILL.md','nano-skill.md'),('references/profiles.md','profiles.md')]:
  assert (skill/n).resolve()==skill/n
  if n=='SKILL.md':
   assert state(skill/n)[0]=='file'and len((w/'docs'/filename).read_text().splitlines())<=45
  else:assert state(skill/n)[0]=='absent'
  yield skill/n,w/'docs'/filename,0o644
 settings=stage/'client/nano-fast-settings.json'
 for u in (h,h/'.agui/agui1/home',h/'.agui/agui2/home'):
  assert (u/'.pi').is_dir()
  for mode in ('fast','fast-turbo','fast-turbo-max','swarm-stage','swarm-stage-turbo','swarm-turbo-max'):
   for model in ('','-heretic'):
    x=u/'.pi'/('nano-'+mode+model)/'settings.json'
    assert x.resolve()==x
    if state(x)[0]=='file':
     assert sha(x)==sha(settings),x
    else:
     assert state(x)[0]=='absent'
     yield x,settings,0o600
 for family in ('fast','swarm-stage'):
  for tier in ('','-turbo','-turbo-max'):
   for suffix in ('','-concise'):
    x=links/('nano-'+family+tier+suffix)
    y=(prod if family=='fast' else wide)/'nano-fast'
    if x.name in ('nano-fast','nano-fast-turbo'):
     assert x.is_symlink() and os.readlink(x)==str(y)
    else:
     assert state(x)[0]=='absent'
     yield x,y,'link'
 for n in ('concise','turbo-concise','turbo-max','turbo-max-concise'):
  f=links/('nano-swarm-'+n)
  assert state(f)[0]=='absent'
  yield f,wide/'nano-fast','link'
 assert state(links/'nano-swarm-golden')[0]=='absent'
 yield links/'nano-swarm-golden',m/'nano-swarm','link'
def validate():
 assert get('git','-C',src,'rev-parse','nano-swarm-golden^{commit}')==get('git','-C',src,'rev-parse','3254e2a4^{commit}')
 for k,d in json.loads((w/'docs/inputs.json').read_text()).items():assert sha(Path(k))==d,k
 runpy.run_path(str(w/'verify-stage.py'))['valid'](stage)
 assert prod.resolve()==prod and wide.resolve()==wide and not wide.exists()
 for sub in ('','q8','turbo'):check('sha256sum','-c','--quiet','SHA256SUMS',cwd=prod/sub)
 assert all(p.resolve()==p and p.is_dir()for p in (links,skill,b,prod,b/'swarm4'))
 protected={line[66:]for line in (b/'PROTECTED.sha256').read_text().splitlines()}
 assert len(protected)==1737
 result=list(targets())
 assert len({str(x) for x,_,_ in result})==len(result)
 for f,x,mode in result:
  assert str(f)not in protected and str(f.resolve())not in protected
  if mode!='link':assert x.is_file()
 for base in (prod,wide):
  assert not any(Path(p).is_relative_to(base)for p in protected)
 assert shutil.disk_usage(b).free>6*2**30 and shutil.disk_usage('/').free>11*2**30
 print('PASS preflight, target count',len(result),flush=True)
 return result
def guard():
 reg=json.loads((w/'legacy/runs/guardedt4/report.json').read_text())
 assert reg['verdict']=='PASS' and reg['run_id']=='guardedt4' and reg['sizes']==[8,9,10] and reg['profile']=='q8'
 for name,f in [('unchanged',m/'release/src/tools/m5n/nano_delegate.py'),('staged',stage/'client/nano-delegate')]:
  assert reg['clients'][name]==dict(path=str(f),sha256=sha(f)),name
 assert set(reg['results'])=={'batches','slot_isolation','failures','lease','status'}and all(v['ok']for v in reg['results'].values())
 assert json.loads((b/'spec5/decision.json').read_text())['decision']=='DROP'
 for name in ['deploy-review','deploy-delta','s4clientfinal','afinal']:
  body=(b/'agents'/name/'RESULT.md').read_text().replace('*','').replace(chr(96),'')
  assert 'VERDICT: PASS' in body and 'VERDICT: FAIL'not in body
 check('sha256sum','-c','--quiet','approved.sha256')
 check('python3','-IB',b/'ras-check')
 status=json.loads(get('gpuq','status'))
 lease=ast.literal_eval(next(l.split(' ',1)[1]for l in (w/'logs/golden-q8.log').open()if l.startswith('GRANT ')))
 assert status['mode']=='managed' and len(status['jobs'])==1 and status['jobs'][0]['id']==lease['id']
 assert lease['cards']==[0,1,2] and lease['power_cap']==175 and lease['mclk_mhz']==1140
 assert 'HOLD:' not in json.dumps(status)
def do_install(items):
 guard()
 protect('before reviewed final installation')
 backup=b/'backups'/time.strftime('final-%Y%m%d-%H%M%S',time.gmtime())
 backup.mkdir(mode=0o700,exist_ok=False)
 print('Backups',backup,flush=True)
 existing={}
 for f,x,mode in items:
  existing[str(f)]=state(f)
  if existing[str(f)][0]=='file':
   copy=backup/str(f)[1:]
   copy.parent.mkdir(parents=True,exist_ok=True)
   shutil.copy2(f,copy)
   assert sha(copy)==sha(f)
  else:assert existing[str(f)][0]=='absent'
 (backup/'backup.json').write_text(json.dumps(existing,indent=2))
 manifest=json.loads((stage/'receipt.json').read_text())
 def match(d,name):
  for rel,h in manifest.items():
   if rel.startswith(name+'/'):
    assert sha(d/rel.split('/',1)[1])==h
  check('sha256sum','--quiet','-c','SHA256SUMS',cwd=d)
 for name in ('fast','swarm'):
  d=backup/('pending-'+name)
  shutil.copytree(stage/name,d,symlinks=True)
  match(d,name)
 prior=backup/'previous-production'
 changed=[];activated=[]
 assert not wide.exists()and not prior.exists()
 os.rename(prod,prior)
 try:
  for dest,name in [(prod,'fast'),(wide,'swarm')]:
   os.rename(backup/('pending-'+name),dest);activated.append(dest)
   match(dest,name)
  for f,x,mode in items:
   assert state(f)==existing[str(f)],f
   swap(f,x,mode);changed.append(f)
   assert sha(f)==sha(x)
   print('Installed',f,sha(f),flush=True)
  for tier in ('nano-fast','nano-fast-turbo','nano-fast-turbo-max'):
   assert (links/tier).resolve()==prod/'nano-fast'
  for n in ['nano-swarm','nano-swarm-turbo']:
   assert os.readlink(links/n)==str(m/n)
  receipt=dict(backup=str(backup),files={str(f):state(f)for f in changed},source=sha(stage/'receipt.json'))
  protect('after reviewed final installation')
  with (w/'proof/installed.json').open('x')as fd:json.dump(receipt,fd,indent=2)
 except BaseException:
  for f in reversed(changed):
   kind,mode,digest=existing[str(f)]
   if kind=='absent':f.unlink()
   else:swap(f,backup/str(f)[1:],mode)
   assert state(f)==existing[str(f)]
  for dest in reversed(activated):os.rename(dest,backup/('failed-'+dest.name))
  os.rename(prior,prod)
  protect('after final rollback')
  raise
 print('PASS installed reviewed artifacts',len(changed))
if __name__=='__main__':
 assert sys.argv[1:] in (['--plan'],['--install'])
 with open('proof/lock','a')as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  items=validate()
  if sys.argv[1]=='--install':
   # Finish the short atomic rename/rollback sequence before delivering an interrupt.
   blocked=signal.pthread_sigmask(signal.SIG_BLOCK,{signal.SIGINT,signal.SIGTERM,signal.SIGHUP})
   try:do_install(items)
   finally:signal.pthread_sigmask(signal.SIG_SETMASK,blocked)

"""Consolidate only this run's byte-equal intermediate output, using the final controls as canonical copies."""
import hashlib,os,pathlib,subprocess,stat
from pathlib import Path
assert Path.cwd() == Path(os.environ["W"]).resolve() and Path.cwd().name=='goal130'
digest={path:sha for sha,path in (l.split() for l in Path('deliver/trace-sha256.txt').read_text().splitlines())}
paths=[('sparse7/teacher1.f32',['idxwave/teacher1.f32','q8/teacher10.f32']),('sparse7/teacher3.f32',['idxwave/teacher3.f32','whole/teacher3.f32'])]
def key(path):
 s=os.stat(path,follow_symlinks=False)
 assert stat.S_ISREG(s.st_mode) and s.st_uid==os.getuid() and s.st_size==671093760
 return s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns
initial={}
for keeper,copies in paths:
 for name in [keeper,*copies]:
  assert Path(name).resolve()==Path.cwd()/name
  assert digest[name]==digest[keeper] and os.lstat(name).st_nlink==1
  assert stat.S_IMODE(os.stat(name).st_mode)==0o600
  initial[name]=key(name)
  assert not Path(name+'.linked').exists()
  with open(name,'rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==digest[name]
  if name!=keeper:subprocess.run(['cmp','--',keeper,name],check=True)
  print('verified',name,digest[name],flush=True)
for keeper,copies in paths:
 assert key(keeper)==initial[keeper]
 os.chmod(keeper,0o400)
 for name in copies:
  assert key(name)==initial[name] and key(keeper)==initial[keeper]
  os.link(keeper,name+'.linked')
  os.replace(name+'.linked',name)
  assert os.path.samefile(name,keeper)
 print('read-only captures sharing identical storage',keeper,copies,flush=True)

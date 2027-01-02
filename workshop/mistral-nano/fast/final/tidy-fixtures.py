"""Dispose only verified, disposable Pi-fixture spills created in this installed test."""
import os,sys,stat,struct,hashlib,fcntl,json,subprocess
from pathlib import Path
w=Path(__file__).absolute().parent
profile=sys.argv[1]
assert profile in ('fast','fast-turbo','fast-turbo-max')
job=json.loads((w/'proof'/(profile+'-health.json')).read_text())
assert job['profile']==profile and job['release'][3]==0
a,b=job['t0'],job['t1']
d=Path('/srv/ai/work/nano-fast/sessions-'+profile+'-original')
if d.is_symlink() or not d.is_dir():sys.exit('unknown directory')
fd=os.open(d,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW)
fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
birth=lambda p:int(subprocess.check_output(['stat','-c','%W',p]))
if profile=='fast-turbo':
 previous=json.loads((w/'proof/turbo-header/fast-turbo-health.json').read_text())
 assert previous['profile']==profile and previous['t1']<a and previous['release'][3]==0
 assert int(previous['t0'])<=birth(d)<=previous['t1']
else:assert int(a)<=birth(d)<=b
meta=[]
fixture=(w.parent/'pi-fixture/249984.ids').read_bytes()
assert len(fixture)==4*249984
for x in sorted(d.iterdir()):
 assert x.name in [f'nano-{i}.prefix'for i in range(10)] and not x.is_symlink()
 st=x.stat()
 assert st.st_nlink==1 and st.st_uid==os.getuid() and stat.S_ISREG(st.st_mode)
 assert a<=st.st_mtime<=b and int(a)<=birth(x)<=b and st.st_ctime<=b
 with x.open('rb') as f:
  magic,count,n=struct.unpack('QQQ',f.read(24))
  assert magic==0x4e414e4f50584601 and 249984<=count-8<1048576 and n==54
  f.read(32)
  ids=f.read((count-8)*4)
  assert len(ids)==(count-8)*4 and ids.startswith(fixture)
  if count-8>=1047552:assert ids.startswith((w.parent/'pi-fixture/1047552.ids').read_bytes())
  meta.append(dict(filename=x.name,mtime=st.st_mtime,inode=st.st_ino,bytes=st.st_size,rows=count-8,token_sha256=hashlib.sha256(ids).hexdigest()))
print(profile,'fixture-only spills',len(meta),'bytes',sum(x['bytes']for x in meta))
if sys.argv[2:]==['--discard-owned-test-data']:
 with (w/'proof'/(profile+'-fixture-spills.json')).open('x') as out:
  json.dump(dict(lease=job['grant']['id'],directory=str(d),files=meta),out,indent=2)
 for rec in meta:
  x=d/rec['filename']
  assert x.lstat().st_ino==rec['inode'] and not x.is_symlink()
  x.unlink()
os.close(fd)

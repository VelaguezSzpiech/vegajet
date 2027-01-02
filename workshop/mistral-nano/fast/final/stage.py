"""Offline-only assembly. Never changes the selected programs or any release paths."""
from pathlib import Path
import hashlib,subprocess,shutil,os,sys,json
w=Path(__file__).absolute().parent
b=w.parent
m=b.parent
s=b/'swarm4'
p=Path('/srv/dev/projects/m5n-fast/tools/m5n')
def sha(f):
 with f.open('rb') as src:return hashlib.file_digest(src,'sha256').hexdigest()
def check(cmd,**kw):subprocess.run(cmd,check=True,**kw)
def protect(tag):check(['bash',b/'protect',tag])
def copy(x,y):
 assert x.is_file()and not y.exists()
 shutil.copyfile(x,y)
 y.chmod(0o700 if x.name in ('nano-fast','nano_delegate.py','pi-swarm','pi-nano') else 0o600)
 assert sha(x)==sha(y)
def assemble(root):
 assert root.parent==w and not root.exists()
 protect('before offline assembly')
 root.mkdir(mode=0o700)
 for family in ('fast','swarm'):
  d=root/family
  d.mkdir(mode=0o700);(d/'telemetry').mkdir(mode=0o700)
  files=[]
  for x in (p/'nano.py',p/'m5n_tok.py',p/'nano-fast',p/'fast_ops/monitor.py',p/'fast_ops/early-vrmem',b/'freq64.ids'):
   copy(x,d/x.name);files.append(x.name)
  for tier in ('q8','turbo','turbo-max'):
   bank=(s/('fast-'+tier) if family=='fast' else s/('prod-'+tier))
   dest=d/(tier if family=='fast' else 'swarm-'+tier)
   check(['sha256sum','-c','--quiet','SHA256SUMS'],cwd=bank)
   dest.mkdir(mode=0o700)
   for line in (bank/'SHA256SUMS').read_text().splitlines():
    digest,file=line.split()
    assert file==Path(file).name and (file=='vj_m5n_engine' or file.endswith('.co'))
    copy(bank/file,dest/file)
   (dest/'vj_m5n_engine').chmod(0o700)
   copy(bank/'SHA256SUMS',dest/'SHA256SUMS')
   check(['sha256sum','-c','--quiet','SHA256SUMS'],cwd=dest)
   files.append(dest.name+'/SHA256SUMS')
  (d/'SHA256SUMS').write_text(''.join(f'{sha(d/n)}  {n}\n' for n in files))
  check(['sha256sum','-c','--quiet','SHA256SUMS'],cwd=d)
  if family=='swarm':
   (d/'bin').mkdir(mode=0o700)
   for name in ['nano-swarm-stage','nano-swarm-stage-turbo','nano-swarm-turbo-max','nano-swarm-concise','nano-swarm-turbo-concise','nano-swarm-turbo-max-concise']:
    (d/'bin'/name).symlink_to('../nano-fast')
 client=root/'client';client.mkdir(mode=0o700)
 for file in ('nano_delegate.py','pi-nano','pi-swarm','nano-swarm.ts','nano-budget.js','nano-fast-settings.json'):
  copy(p/file,client/('nano-delegate' if file=='nano_delegate.py'else file))
 manifest={str(f.relative_to(root)):sha(f)for f in root.rglob('*')if f.is_file() and not f.is_symlink()}
 (root/'receipt.json').write_text(json.dumps(manifest,indent=2,sort_keys=True))
 protect('after offline assembly')
 print('Assembled',len(manifest),'regular files under',root)
if __name__=='__main__':
 assert os.getenv('VJ_ALLOW_GPU')=='0' and Path(sys.argv[1]).name==sys.argv[1]
 assemble(w/sys.argv[1])

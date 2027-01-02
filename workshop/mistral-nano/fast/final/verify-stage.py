"""Read-only receipt, source identity and per-tier bank validation."""
from pathlib import Path
import hashlib,sys,os,json,subprocess
root=Path(__file__).absolute().parent
p=Path('/srv/dev/projects/m5n-fast/tools/m5n')
b=root.parent
def sha(f):
 with f.open('rb') as fd:return hashlib.file_digest(fd,'sha256').hexdigest()
def valid(d):
 r=json.loads((d/'receipt.json').read_text())
 assert len(r)>900
 assert set(r)=={str(f.relative_to(d))for f in d.rglob('*') if f.is_file()and not f.is_symlink()and f!=d/'receipt.json'}
 for rel,h in r.items():
  f=d/rel
  assert f.resolve().is_relative_to(d) and f.is_file()and not f.is_symlink()and sha(f)==h
 for f in (d/'client').iterdir():
  assert sha(f)==sha(p/('nano_delegate.py'if f.name=='nano-delegate'else f.name))
 for family in ['fast','swarm']:
  dest=d/family
  for x in (p/'nano.py',p/'m5n_tok.py',p/'nano-fast',p/'fast_ops/monitor.py',p/'fast_ops/early-vrmem',b/'freq64.ids'):
   assert sha(x)==sha(dest/x.name)
  for tier in ['q8','turbo','turbo-max']:
   impl=dest/('swarm-'+tier if family=='swarm' else tier)
   src=b/'swarm4'/(('prod-' if family=='swarm' else 'fast-')+tier)
   assert sha(src/'SHA256SUMS')==sha(impl/'SHA256SUMS')
   assert os.access(impl/'vj_m5n_engine',os.X_OK)
   subprocess.run(['sha256sum','-c','--quiet','SHA256SUMS'],cwd=impl,check=True)
  subprocess.run(['sha256sum','-c','--quiet','SHA256SUMS'],cwd=dest,check=True)
 links=[str(f.relative_to(d))for f in d.rglob('*') if f.is_symlink()]
 assert sorted(links)==sorted('swarm/bin/nano-swarm-'+a for a in ('stage','stage-turbo','turbo-max','concise','turbo-concise','turbo-max-concise'))
 for n in links:assert os.readlink(d/n)=='../nano-fast'
 print('PASS',d,len(r),'regular files and',len(links),'launcher links')
if __name__=='__main__':
 assert len(sys.argv)==2 and Path(sys.argv[1]).name==sys.argv[1]
 valid(root/sys.argv[1])

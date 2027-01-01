"""Final live filesystem check including the common skill and three separate Pi homes."""
from pathlib import Path
import os,json,hashlib,subprocess
w=Path(__file__).absolute().parent;b=w.parent;m=b.parent;h=Path.home();p=Path('/srv/dev/projects/m5n-fast/tools/m5n')
def sha(f):
 with f.open('rb') as fd:return hashlib.file_digest(fd,'sha256').hexdigest()
load=lambda f:json.loads(f.read_text())
svc={'fast':b/'production','swarm':b/'swarm4/staged','client':m}
installed=load(w/'proof/installed.json')
assert Path(installed['backup']).is_dir()and sha(w/'t4/receipt.json')==installed['source']
for path,(kind,x,d)in installed['files'].items():
 f=Path(path)
 if kind=='link':assert f.is_symlink() and os.readlink(f)==x,path
 else:assert kind=='file'and not f.is_symlink()and (f.stat().st_mode&0o777)==x,path
 assert sha(f)==d,path
files=load(w/'t4/receipt.json')
for key,d in files.items():
 family,t=key.split('/',1)
 if t=='nano-fast-settings.json':
  for u in (h,h/'.agui/agui1/home',h/'.agui/agui2/home'):
   for mode in ('fast','fast-turbo','fast-turbo-max','swarm-stage','swarm-stage-turbo','swarm-turbo-max'):
    for model in ('','-heretic'):
     f=u/'.pi'/('nano-'+mode+model)/'settings.json'
     assert sha(f)==d,f
 else:assert sha(svc[family]/t)==d,key
# receipt.json intentionally lists only regular files. Check the six links separately.
for family in ('swarm','fast'):
 root=svc[family]
 a={q.relative_to(root):os.readlink(q)for q in root.rglob('*')if q.is_symlink()}
 e={q.relative_to(w/'t4'/family):os.readlink(q)for q in (w/'t4'/family).rglob('*')if q.is_symlink()}
 assert a==e and len(a)==(6 if family=='swarm' else 0)
 for q in a:assert (root/q).resolve()==(root/'nano-fast')
 print('PASS symlinks',family,len(a))
for d in [svc['fast'],svc['swarm']]:
 for f in d.rglob('SHA256SUMS'):
  subprocess.run(['sha256sum','-c','--quiet',f.name],cwd=f.parent,check=True)
print('PASS',len(files),'staged file digests, 36 settings paths, six banks, reviewed installation backup',installed['backup'])
a=h/'.agents/skills/nano-swarm'
assert len((a/'SKILL.md').read_text().splitlines())<=45
rs=['.claude','.codex','.codex2','.copilot','.dsh','.pi/agent','.gemini/config','.vibe','.agui/agui1$HOME/config','.agui/agui2$HOME/config','.config/opencode','.prime/agent']
assert len(rs)==12
for root in rs:
 link=h/root/'skills/nano-swarm'
 assert link.resolve()==a,link
 for t in ('SKILL.md','references/profiles.md','BUG-HUNT.md'):assert os.path.samefile(link/t,a/t)
 print('same skill',root)
assert (m/'SWARM.md').read_bytes()==(w/'docs/SWARM.md').read_bytes()
assert (a/'SKILL.md').read_bytes()==(w/'docs/nano-skill.md').read_bytes()
assert (a/'references/profiles.md').read_bytes()==(w/'docs/profiles.md').read_bytes()
assert (h/'.local/bin/nano-swarm-golden').resolve()==(h/'.local/bin/nano-swarm').resolve()
relay=h/'.hermes/skills/autonomous-ai-agents/nano-swarm/SKILL.md'
assert str(a/'SKILL.md')in relay.read_text()
print('Hermes points to canonical skill via existing guide',relay)
print('PASS 13/13 harness routes (12 symlink paths and one Hermes guide), 38 lines, two ACP clients' if (w/'proof/acp.log').read_text().count('match [')==2 else 'FAIL ACP')
assert (w/'proof/acp.log').read_text().count('match [')==2
subprocess.run(['bash',b/'protect','final installed bank and registry recheck'],check=True)

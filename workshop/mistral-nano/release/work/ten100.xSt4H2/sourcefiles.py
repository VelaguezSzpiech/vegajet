from pathlib import Path
import sys,subprocess
root=Path('../../src').resolve()
keep='flag' in sys.argv
files={}
for name in ['bank','finish'][:1+keep]:
 for d in ['ops','tools']:
  for p in (Path(name)/d).rglob('*'):
   if p.is_file():files[str(p.relative_to(name))]=p
assert len(files)==17+keep
for name,p in sorted(files.items()):
 dest=root/name
 if 'install' in sys.argv:
  if name=='tools/m5n/nano-swarm':continue
  if dest.exists()and name.startswith('tools/m5n/') and (Path('pq')/name).exists():
     assert dest.read_bytes()==(Path('pq')/name).read_bytes() or dest.read_bytes()==p.read_bytes(), name
  dest.write_bytes(p.read_bytes())
 if 'activate' in sys.argv and name=='tools/m5n/nano-swarm':dest.write_bytes(p.read_bytes())
 if 'verify' in sys.argv:assert p.read_bytes()==dest.read_bytes(),name
 print(name)

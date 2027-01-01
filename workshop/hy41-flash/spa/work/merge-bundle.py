#!/usr/bin/env python3
import hashlib,json,shutil,subprocess,sys
from pathlib import Path
O=Path('/srv/dev-bulk/builds/hy41/s1227b/spa/merge-run'); I=Path('/srv/dev/opt/vegajet-hy41/current')
name,case,*switches=sys.argv[1:]; L=O/name; L.mkdir()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
for p in I.iterdir():
 if p.name in ('source.tgz','live.sha256','COMMIT','hy41_flash','mod','hy41_serve.py','__pycache__'):continue
 if p.is_file():shutil.copy2(p,L/p.name)
 else:shutil.copytree(p,L/p.name)
shutil.copytree(O/'mod',L/'mod');shutil.copy2(O/'hy41_all',L/'hy41_flash')
s=(I/'hy41_serve.py').read_text(); assert s.count('env = {**os.environ,')==1
(L/'hy41_serve.py').write_text(s.replace('env = {**os.environ,','env = {**os.environ,'+''.join(repr(k)+':'+repr(v)+',' for k,v in (x.split('=',1) for x in switches))))
commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(); (L/'COMMIT').write_text(commit+'\n')
(L/'live.sha256').write_text(''.join(f'{sha(p)}  {p.relative_to(L)}\n' for p in sorted(L.rglob('*')) if p.is_file()))
subprocess.run([L/'serve.sh','check'],check=True)
(L.with_suffix('.json')).write_text(json.dumps(dict(name=name,case=case,live=str(L),sha256=sha(L/'live.sha256'),engine=sha(L/'hy41_flash'),commit=commit),indent=2)+'\n')

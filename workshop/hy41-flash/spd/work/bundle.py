"""Generate private staged runtime from immutable A; never modify a linked file."""
from pathlib import Path
import hashlib,shutil,subprocess as sp,os,json,sys
b=Path(os.environ['DEV_BULK'])/'builds/hy41/s1227b/spd'; src=Path(os.environ['DEV_PROJECTS'])/'hy41-flash/spd/src'; w=src.parent/'work'
a=Path('/srv/dev/opt/vegajet-hy41/current').resolve(); name=sys.argv[1]; out=b/name; out.mkdir()
build=b/sys.argv[3] if len(sys.argv)>3 else b
commit=(build/'COMMIT').read_text().strip() if build!=b else sp.check_output(['git','-C',src,'rev-parse','HEAD'],text=True).strip()
assert commit==sp.check_output(['git','-C',src,'rev-parse','HEAD'],text=True).strip()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
for p in a.iterdir():
 if p.name in ('COMMIT','live.sha256','source.tgz'): continue
 if p.name=='hy41_flash': shutil.copy2(build/'hy41_all',out/p.name)
 elif p.is_dir():shutil.copytree(build/p.name if build!=b else p,out/p.name)
 elif p.name=='hy41_serve.py':
  text=(src/'tools/hy41_live'/p.name).read_text()
  if build!=b:
   assert text.count('env = {**os.environ,')==1
   text=text.replace('env = {**os.environ,',"env = {**os.environ, 'VJ_HY41_FAR_QUERY': '1', 'VJ_HY41_DIRECT': '4',")
   if (build/'pmod/vj_hy41_prefill_rows128.hsaco').exists():
    assert text.count("'--prompt-way', '26'")==1
    text=text.replace("'--prompt-way', '26'","'--prompt-way', '31', '--prompt-rows', '128'")
   if (build/'mod/vj_hy41_rmp.hsaco').exists():
    text=text.replace('env = {**os.environ,',"env = {**os.environ, 'VJ_HY41_RMP': '1', 'VJ_HY41_FAR_ONE': '1',")
  (out/p.name).write_text(text)
 else:shutil.copy2(p,out/p.name)
(out/'COMMIT').write_text(commit+'\n')
(out/'live.sha256').write_text(''.join(f'{sha(p)}  {p.relative_to(out)}\n' for p in sorted(out.rglob('*')) if p.is_file()))
sp.run([out/'serve.sh','check'],check=True)
manifest=dict(name=name,case=sys.argv[2],live=str(out),engine=sha(out/'hy41_flash'),sha256=sha(out/'live.sha256'),commit=commit)
(w/(name+'.json')).open('x').write(json.dumps(manifest,indent=2)+'\n')

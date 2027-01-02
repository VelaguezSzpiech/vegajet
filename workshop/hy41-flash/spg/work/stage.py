# Build an inert private runtime, never move to prod or run it.
import hashlib,os,shutil,subprocess as sp
from pathlib import Path
b=Path(os.environ['DEV_BULK'])/'builds/hy41/s1227b'; o=b/'spg'; d=b/'spd/live-candidate'
assert (d/'COMMIT').read_text().strip().startswith('bab54646')
sp.run(['sha256sum','-c','--quiet','live.sha256'],cwd=d,check=True)
assert not sp.check_output(['git','status','--porcelain'])
commit=sp.check_output(['git','rev-parse','HEAD'],text=True).strip()
out=o/('candidate-'+commit[:8]); out.mkdir()
for sub in ('mod','pmod'): shutil.copytree(d/sub,out/sub)
for src in [*d.glob('*.txt'),d/'overlay.so']:
    shutil.copyfile(src,out/src.name)
for src in Path('tools/hy41_live').iterdir():
    if src.is_file():shutil.copy2(src,out/src.name)
shutil.copy2(o/'hy41_all',out/'hy41_flash')
# Apply only the two runtime lines used for the parent M3 and simulated here.
p=out/'hy41_serve.py'; src=p.read_text(); base=sp.check_output(['git','show','bab54646:tools/hy41_live/hy41_serve.py'],text=True).splitlines(); new=(d/p.name).read_text().splitlines(); assert len(base)==len(new)
changes=[(a,b) for a,b in zip(base,new) if a!=b]; assert len(changes)==2
for x,y in changes:
    assert src.count(x)==1
    src=src.replace(x,y)
p.write_text(src)
(out/'COMMIT').write_text(commit+'\n')
lines=[]
for src in sorted(out.rglob('*')):
    if src.is_file(): lines.append(hashlib.sha256(src.read_bytes()).hexdigest()+'  '+str(src.relative_to(out))+'\n')
(out/'live.sha256').write_text(''.join(lines))
sp.run(['sha256sum','-c','--quiet','live.sha256'],cwd=out,check=True)
print(out, len(lines),hashlib.sha256((out/'live.sha256').read_bytes()).hexdigest())

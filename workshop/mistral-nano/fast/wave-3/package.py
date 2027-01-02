"""Reproducible, Fast-only install image. Does not touch live release files."""
import os,hashlib,shutil,subprocess
from pathlib import Path
w=Path(__file__).resolve().parent
b=w.parent
r=b.parent/'release'
i=b/'integration/tools/m5n'
build=w/'install'
def materialize(stage,dest,mode):
    assert not dest.is_symlink()
    shutil.copyfile(stage,dest)
    dest.chmod(mode)
def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def manifest(directory):
    entries=[p for p in sorted(directory.iterdir()) if p.is_file() and p.name!='SHA256SUMS']
    (directory/'SHA256SUMS').write_text(''.join(f'{checksum(p)}  {p.name}\n' for p in entries))
    subprocess.run(['sha256sum','-c','--quiet','SHA256SUMS'],cwd=directory,check=True)
    return entries
for name in ['nano-fast','nano.py','m5n_tok.py']:
    materialize(i/name,build/name,0o700 if name=='nano-fast' else 0o600)
materialize(r/'work/wave/freq64.ids',build/'freq64.ids',0o600)
for name in ['monitor.py','early-vrmem']:
    text=(b/name).read_text()
    if name=='monitor.py':
        text=text.replace('"/srv/dev-bulk/builds/m5n/fast/early-vrmem"','str(Path(__file__).resolve().with_name("early-vrmem"))')
    else:
        text=text.replace('if v<=120:', 'if v<=118:')
    compile(text,str(build/name),'exec')
    (build/name).write_text(text)
subprocess.run(['bash','-n',str(build/'nano-fast')],check=True)
for k in ('q8','turbo'):
    src=w/k
    subprocess.run(['sha256sum','-c','--quiet','SHA256SUMS'],cwd=src,check=True)
    modules=[p.name for p in src.glob('*.co')]
    assert sorted(modules)==sorted(p.name for p in (b/f'candidate-{k}').glob('*.co'))
    assert all(checksum(src/m)==checksum(b/f'candidate-{k}'/m) for m in modules)
    dst=build/k
    dst.mkdir(exist_ok=True,mode=0o700)
    for name in ['vj_m5n_engine','SHA256SUMS']+modules:
        materialize(src/name,dst/name,0o700 if name=='vj_m5n_engine' else 0o600)
    assert set(os.listdir(dst))==set(['vj_m5n_engine','SHA256SUMS']+modules)
    subprocess.run(['sha256sum','-c','--quiet','SHA256SUMS'],cwd=dst,check=True)
    print(k,len(modules),'code objects byte-exact and verified',checksum(dst/'vj_m5n_engine'))
manifest(build)
for f in build.glob('*.py'):
    compile(f.read_bytes(),str(f),'exec')
print('Launch image verified',checksum(build/'SHA256SUMS'))

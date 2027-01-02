#!/usr/bin/env python3
"""Prepare private certification copy. Never addresses prod or current for writing."""
import hashlib,json,os,shutil,subprocess as sp,sys
from pathlib import Path
w=Path(__file__).resolve().parent;src=w.parent/'src';sys.path.insert(0,str(src/'tests/hy41_sprint'));import sprint as s
b=Path(os.environ['DEV_BULK'])/'builds/hy41/s1227b/spd'; manifest=w/(sys.argv[1]+'.json'); data, original=s.bundle(manifest)
assert original.is_relative_to(b.resolve())
sp.run([original/'serve.sh','check'],check=True)
out=b/('cert-stage-'+data['commit'][:8]);shutil.copytree(original,out)
launch=out/'serve.sh';text=launch.read_text();assert text.count('GUARD_JUNCTION=81')==1
text=text.replace('GUARD_JUNCTION=81','GUARD_JUNCTION=80')
cmd='python3 -B "$L/guarded.py" python3 -B "$L/hy41_serve.py"'
assert text.count(cmd)==1
text=text.replace('VJ_ALLOW_GPU=1 VJ_VA_SLIDE=1 GUARD_JUNCTION=', 'extra=(); if [[ -n ${SPRINT_CERT_TAG:-} ]]; then extra=(python3 -B "$L/cert_watch.py"); fi\nVJ_ALLOW_GPU=1 VJ_VA_SLIDE=1 GUARD_JUNCTION=')
text=text.replace(cmd,'python3 -B "$L/guarded.py" "${extra[@]}" python3 -B "$L/hy41_serve.py"')
launch.write_text(text);shutil.copy2(w/'cert_watch.py',out/'cert_watch.py')
sp.run(['bash','-n',launch],check=True)
assert s.sha(original/'guarded.py')==s.sha(out/'guarded.py')
# Include a clean source snapshot and the runtime-only differences.
sp.run(['git','-C',src,'archive','--format=tar.gz','-o',out/'source.tgz',data['commit']],check=True)
with (out/'runtime.patch').open('xb') as f:
 for rel in ('hy41_serve.py','serve.sh'):
  p=sp.run(['diff','-u','--label','a/tools/hy41_live/'+rel,'--label','b/tools/hy41_live/'+rel,src/'tools/hy41_live'/rel,out/rel],stdout=f);assert p.returncode in (0,1)
(out/'live.sha256').write_text(''.join(f'{s.sha(p)}  {p.relative_to(out)}\n' for p in sorted(out.rglob('*')) if p.is_file() and p!=out/'live.sha256'))
sp.run([out/'serve.sh','check'],check=True)
meta=dict(data,live=str(out),sha256=s.sha(out/'live.sha256'),source=s.sha(out/'source.tgz'),original_manifest=s.sha(manifest),monitor=s.sha(src/'tests/hy41_sprint/sprint.py'))
(w/('cert-stage-'+data['commit'][:8]+'.json')).open('x').write(json.dumps(meta,indent=2)+'\n')
print(out,meta)

#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Build a standalone, digest-checked HTTP pack for HY41 card.sh live certification."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[2]
ROOT=Path('/srv/dev-bulk/builds/hy41')
WEIGHTS='2ebe20b51e3e5ec996cd66705e81f98f06468bbf39ea9286798b3eae45a934b2'
def sha(p):
    with p.open('rb') as f:
        h=hashlib.sha256()
        while block:=f.read(4<<20):
            h.update(block)
    return h.hexdigest()
def stats(p):
    s=p.stat()
    return [s.st_size,s.st_mtime_ns,s.st_ctime_ns,s.st_dev,s.st_ino]
def assets(a):
    if sha(a.weights)!=WEIGHTS:raise ValueError('unrecognized model digest list')
    table=[]
    for line in a.weights.read_text().splitlines():
        digest,name=line.split(maxsplit=1)
        p=Path(name)
        stat=stats(p)
        if sha(p)!=digest or stats(p)!=stat:raise ValueError(f'asset changed {p}')
        table.append(dict(sha256=digest,file=name,stat=stat))
        print('validated',p.name,flush=True)
    with a.output.open('x') as out:
        json.dump(dict(model=str(a.model),files=table),out,indent=2)

def seal(a):
    out=a.output
    src=a.runtime
    subprocess.run(['sha256sum','-c','--quiet','runtime.sha256'],cwd=src,check=True)
    data=json.loads(a.assets.read_text())
    weights=''.join(row['sha256']+'  '+row['file']+'\n' for row in data['files'])
    if hashlib.sha256(weights.encode()).hexdigest()!=WEIGHTS:
        raise ValueError('unrecognized asset pin')
    if not (src/'BUILT').is_file():raise ValueError('unfinished build')
    pulse=(src/'guarded.py').read_bytes()!=(HERE.parent/'guarded.py').read_bytes()
    if pulse:
        sys.path.insert(0,str(HERE.parent/'thermal'))
        from pulse import guard
        if (src/'guarded.py').read_bytes()!=guard():
            raise ValueError('old or mismatched guard')
    if pulse != (b'HY41_PULSE_SOCKET\0' in (src/'hy41_flash').read_bytes()):
        raise ValueError('native heartbeat and supervisor are incompatible')
    if not (src/'watch.uid').read_text().strip()=='a000000000000003':
        raise ValueError('wrong device')
    out.mkdir(mode=0o700,parents=True,exist_ok=False)
    b=out/'build/engines/hy41'
    for name in ['BUILT','runtime.sha256']+[row.split(maxsplit=1)[1] for row in
                                            (src/'runtime.sha256').read_text().splitlines()]:
        if not (src/name).resolve().is_relative_to(src.resolve()) or '..' in Path(name).parts or Path(name).is_absolute():
            raise ValueError('unsafe package path')
        (b/name).parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(src/name,b/name)
    if getattr(a,'paired',False) and not getattr(a,'launch_clock',False):
        raise ValueError('paired watcher requires the startup clock')
    if getattr(a,'launch_clock',False):
        if not pulse:raise ValueError('startup recording needs the reviewed native watchdog')
        from launch import paired,split
        code=paired() if getattr(a,'paired',False) else split()
        pin=('ab376b29fca20cce8a942d1e4f31c9333776b542d29122d92f1f68efbe30c9d6'
             if getattr(a,'paired',False) else 'bc3ca9b5bd623522b35c07eb82b2b74c0895cf77c0470fc9643ee2183537c3b9')
        if hashlib.sha256(code).hexdigest()!=pin:
            raise ValueError('unexpected startup supervisor')
        record=b/'runtime.sha256'
        old=sha(b/'guarded.py')+'  guarded.py\n'
        text=record.read_text()
        if text.count(old)!=1:raise ValueError('unknown runtime manifest')
        (b/'guarded.py').chmod(0o600)
        (b/'guarded.py').write_bytes(code)
        record.chmod(0o600)
        record.write_text(text.replace(old,sha(b/'guarded.py')+'  guarded.py\n'))
        subprocess.run(['sha256sum','-c','--quiet','runtime.sha256'],cwd=b,check=True)
    shutil.copyfile(a.assets,out/'assets.json')
    (out/'engines').mkdir()
    for name in ('vegajet-run','engines/engines.json','engines/vegajet_profiles.json'):
        shutil.copy2(REPO/name,out/name)
    for name in ('serve.sh','server.py','telemetry.py'):
        shutil.copy2(HERE/name,out/name)
    (out/'COMMIT').write_text(sha(b/'hy41_flash')+'\n')
    files=sorted(p for p in out.rglob('*') if p.is_file())
    (out/'live.sha256').write_text(''.join(f'{sha(p)}  {p.relative_to(out)}\n' for p in files))
    subprocess.run([out/'serve.sh','check'],check=True)
    print('sealed',out,sha(out/'live.sha256'))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    subs=p.add_subparsers(required=True)
    q=subs.add_parser('assets')
    q.add_argument('weights',type=Path)
    q.add_argument('model',type=Path)
    q.set_defaults(action=assets)
    r=subs.add_parser('pack')
    r.add_argument('assets',type=Path)
    r.add_argument('runtime',type=Path)
    r.add_argument('--launch-clock',action='store_true')
    r.add_argument('--paired',action='store_true')
    r.set_defaults(action=seal)
    for z in [q,r]:z.add_argument('output',type=Path)
    args=p.parse_args()
    if not args.output.is_absolute() or not args.output.resolve().is_relative_to(ROOT.resolve()):
        p.error('new absolute HY41 build output required')
    args.action(args)

#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Create private read-only protocol variants of the two reviewed split-channel packs."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import stat
import subprocess
import numeric

B=Path('/srv/dev-bulk/builds/hy41/cert-1229-1229')
REL=Path('build/engines/hy41')
TEXT=REL/'hy41_text.py'
RUN=REL/'runtime.sha256'
MAN=Path('live.sha256')
PARENTS={'baseline':'75a1b4fbe87a56dbaa7023ac9aecbb6c75ec55194ebe943b6bb817a9f3634f74',
         'cancel':'2f7a9017b5b26dfb117b6d9707e6b701917a676feb23c6610f8140c189f62346'}


def sha(raw):
    return sha256(raw).hexdigest()


def require(ok):
    if not ok:
        raise ValueError('private split-channel archive integrity mismatch')


def files(folder,seal):
    require(not folder.is_symlink() and folder.is_dir() and not folder.stat().st_mode & 0o222)
    require(sha((folder/MAN).read_bytes())==seal)
    for p in folder.rglob('*'):
        require(not p.is_symlink() and (p.is_file() or p.is_dir()) and not p.stat().st_mode & 0o222)
    data={p.relative_to(folder):p.read_bytes() for p in folder.rglob('*') if p.is_file()}
    rows=''.join(f'{sha(data[p])}  {p}\n' for p in sorted(data) if p!=MAN)
    require(rows.encode()==data[MAN])
    subprocess.run(['sha256sum','-c','--quiet','runtime.sha256'],cwd=folder/REL,check=True)
    return data


def apply(manifest,relative,before,after):
    old=f'{sha(before)}  {relative}\n'.encode()
    require(manifest.count(old)==1)
    return manifest.replace(old,f'{sha(after)}  {relative}\n'.encode())


def create(src,out,seal):
    before=files(src,seal)
    raw=numeric.hardened(src/TEXT)
    runtime=apply(before[RUN],TEXT.name,before[TEXT],raw)
    live=apply(before[MAN],TEXT,before[TEXT],raw)
    live=apply(live,RUN,before[RUN],runtime)
    data={**before,TEXT:raw,RUN:runtime,MAN:live}
    out.mkdir(mode=0o700)
    for path,body in data.items():
        dest=out/path
        dest.parent.mkdir(parents=True,mode=0o700,exist_ok=True)
        with dest.open('xb') as f:
            f.write(body)
        dest.chmod(stat.S_IMODE((src/path).stat().st_mode))
    for folder in [out,*(p for p in out.rglob('*') if p.is_dir())]:
        folder.chmod(0o500)
    after=files(out,sha(live))
    changed=[str(path) for path in sorted(after) if after[path]!=before[path]]
    require(after==data and set(changed)==set(map(str,(TEXT,RUN,MAN))))
    subprocess.run([out/'serve.sh','check'],check=True)
    return dict(parent_sha256=seal,pin=sha(live),runtime=sha(runtime),text=sha(raw),
                adapter=sha(after[REL/'hy41_serve.py']),host=sha(after[REL/'hy41_flash']),
                guard=sha(after[REL/'guarded.py']),files=len(after),changed=changed)


def main():
    parser=argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument('--parent',choices=('a','b'),required=True)
    parser.add_argument('--out',required=True,type=Path)
    a=parser.parse_args()
    require(a.out.resolve().parent==B/'tools/boot1511' and a.out.absolute()==a.out.resolve())
    a.out.mkdir(mode=0o700)
    src=B/'raw/boot1511'/('channels3-'+a.parent)
    proof={name:create(src/name,a.out/name,seal) for name,seal in PARENTS.items()}
    text=json.dumps(proof,indent=2,sort_keys=True)+'\n'
    path=a.out/'proof.json'
    with path.open('x') as f:
        f.write(text)
    path.chmod(0o400)
    a.out.chmod(0o500)
    print(text,end='')


if __name__=='__main__':
    main()

#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Change only the passive sysfs parser in an identified private campaign archive."""
import argparse
from pathlib import Path
import hashlib
import json
import os
import re
import subprocess

ROOT=Path('/srv/dev-bulk/builds/hy41/cert-1229-1229')
OLD='2b42410787401f398f88de6256018d16b487fcaef8cbfc579dfca61ec79fd1d1'
NEW='6f13fdd91c986aa8096576080fc4bb3093b622a8daa35480f57327c28a294973'
def need(condition,reason):
    if not condition: raise ValueError(reason)
def sha(b):return hashlib.sha256(b).hexdigest()

def build(src,expected,out):
    need(src.resolve().is_relative_to(ROOT.resolve()) and not src.is_symlink(),'source')
    need(out.parent.resolve()==(ROOT/'ras-builds').resolve() and not out.parent.is_symlink()
         and re.fullmatch('[a-z0-9-]+',out.name),'destination')
    index=(src/'live.sha256').read_bytes()
    need(sha(index)==expected and index.count((OLD+'  telemetry.py\n').encode())==1,'unknown parent')
    new=Path(__file__).with_name('telemetry.py').read_bytes()
    need(sha(new)==NEW,'different observer')
    files={}
    for line in index.decode().splitlines():
        h,k=line.split('  ')
        p=src/k
        need(str(Path(k))==k and '..' not in Path(k).parts and not Path(k).is_absolute()
             and k not in files and p.is_file() and not p.is_symlink() and
             p.resolve().is_relative_to(src.resolve()),'unsafe source')
        b=p.read_bytes()
        need(sha(b)==h,'incorrect file '+k)
        files[k]=new if k=='telemetry.py' else b
    need('live.sha256' not in files and 'serve.sh' in files and 'server.py' in files,'pack structure')
    files['live.sha256']=index.replace((OLD+'  telemetry.py\n').encode(),(NEW+'  telemetry.py\n').encode())
    out.mkdir(mode=0o700)
    for k,data in files.items():
        target=out/k
        target.parent.mkdir(mode=0o700,parents=True,exist_ok=True)
        with target.open('xb') as f:f.write(data)
        target.chmod(0o500 if os.access(src/k,os.X_OK) else 0o400)
    for p in out.rglob('*'):
        if p.is_dir():p.chmod(0o500)
    out.chmod(0o500)
    subprocess.run([out/'serve.sh','check'],check=True,cwd=out,timeout=60)
    need(all((out/k).read_bytes()==v for k,v in files.items()),'file substitution')
    need({k for k in files if (src/k).read_bytes()!=files[k]}=={'live.sha256','telemetry.py'},'unexpected delta')
    return dict(parent=str(src.relative_to(ROOT)),pin=expected,output=str(out.relative_to(ROOT)),
                seal=sha(files['live.sha256']),count=len(files),observer=NEW)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('parent')
    parser.add_argument('pin')
    parser.add_argument('label')
    a=parser.parse_args()
    print(json.dumps(build(ROOT/a.parent,a.pin,ROOT/'ras-builds'/a.label),sort_keys=True))

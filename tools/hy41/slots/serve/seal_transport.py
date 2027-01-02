#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Produce offline private slot pack(s) from checked 6n files, without installing."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import transport_build as make

ROOT=Path('/srv/dev-bulk/builds/hy41/cert-1229-1229')
SERVE=ROOT/'slots/serve'
RUNTIME=Path('build/engines/hy41')
HOST='ceaa1d3d0fc7d1a6da40b13afc23839905f6e32361e157d10435ed1d05445fc3'
RAS='6f13fdd91c986aa8096576080fc4bb3093b622a8daa35480f57327c28a294973'
CONTROL='352dbdda348d90dfb571760fdfdf089e669ec8ffa74a0e894b9b1c3ff5930c66'
BUILD={
    'candidate.sha256':'e0f409fd0ac401e7d449cb2af2a2b33ad772ce3d5209b4cd8974c73fda88c543',
    'source.sha256':'0d294ab2ca61d86f2cca815e9548cb89b82d683ce1307774cd8df9c53b6904a8',
    'inputs.sha256':'3b46aa09cfe77249ad2c46434a887177bbce88897a926075379c7c41362206c9',
    'verified.sha256':'86c381568a9e0b7b19f3a921df5ad0e32530fe96f241aac95c8b3abc82b53a1d',
    'runtime.sha256':'fb138d1d6a058ba7a199523bbb1257953d0d50ba94274b316d694804387e7470',
}
def need(cond, message):
    if not cond: raise ValueError(message)

def sha(data):
    return hashlib.sha256(data).hexdigest()

def verified(file, pin):
    need(not file.is_symlink() and file.is_file(),str(file))
    data=file.read_bytes()
    need(sha(data)==pin,'wrong identity '+str(file))
    return data

def listing(data, count):
    result={}
    for line in data.decode().splitlines():
        h, name=line.split('  ')
        need(re.fullmatch('[a-f0-9]{64}',h) and re.fullmatch('[a-zA-Z0-9_.-]+(?:/[a-zA-Z0-9_.-]+)*',name)
             and not {'.','..'}.intersection(Path(name).parts) and str(Path(name))==name
             and name not in result, 'unsafe or duplicate entry')
        result[name]=h
    need(len(result)==count,'file count')
    return result

def stamp(files):
    return ''.join(f'{sha(data)}  {name}\n' for name,data in sorted(files.items())).encode()

def assemble(base, build):
    idx=listing(verified(base/'live.sha256',make.BASE),234)
    inputs={k:verified(base/k,h) for k,h in idx.items()}
    for k,h in BUILD.items():
        verified(build/k,h)
    native=verified(build/'build/hy41_flash',HOST)
    need(b'HY41_PULSE_SOCKET\0' in native and b'HY41SLOT ' in native,'missing supervision/slot evidence')
    old=listing(verified(base/RUNTIME/'runtime.sha256',CONTROL),224)
    need(all(idx[str(RUNTIME/k)]==h for k,h in old.items()),'inner and outer manifests differ')
    changes=make.changes(base,HOST)
    files=inputs.copy()
    files['telemetry.py']=verified(Path(__file__).resolve().parents[2]/'campaign/telemetry.py',RAS)
    files.update({k:v.encode('utf8') for k,v in changes.items()})
    files['COMMIT']=(HOST+'\n').encode()
    files[str(RUNTIME/'hy41_flash')]=native
    files[str(RUNTIME/'runtime.sha256')]=stamp({k:files[str(RUNTIME/k)] for k in (*old,'independent.py')})
    delta={k for k in files if inputs.get(k)!=files[k]}
    need(delta=={'COMMIT','server.py','vegajet-run','telemetry.py',*(str(RUNTIME/k) for k in
         ('independent.py','hy41_serve.py','hy41_flash','runtime.sha256'))},'unexpected change set')
    files['live.sha256']=stamp(files)
    return files

def seal(build,label):
    need(re.fullmatch('sealed-[a-z0-9-]+',label),'unsafe destination')
    base=ROOT/'live6n-readonly'
    files=assemble(base,SERVE/build)
    out=SERVE/label
    out.mkdir(mode=0o700)
    for k,v in files.items():
        f=out/k
        f.parent.mkdir(mode=0o700,parents=True,exist_ok=True)
        with f.open('xb') as fh: fh.write(v)
        f.chmod(0o500 if os.access(base/k,os.X_OK) else 0o400)
    for p in out.rglob('*'):
        if p.is_dir(): p.chmod(0o500)
    out.chmod(0o500)
    subprocess.run([out/'serve.sh','check'],check=True,cwd=out,timeout=30)
    subprocess.run(['sha256sum','-c','--quiet','runtime.sha256'],check=True,cwd=out/RUNTIME,timeout=15)
    for k,v in files.items(): verified(out/k,sha(v))
    print(json.dumps(dict(output=str(out),build=build,host=HOST,files=len(files),live=sha(files['live.sha256']),
                          runtime=sha(files[str(RUNTIME/'runtime.sha256')]),base=make.BASE),sort_keys=True))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('build',choices=('tag-host-a1','tag-host-b1'))
    p.add_argument('label')
    a=p.parse_args()
    seal(a.build,a.label)

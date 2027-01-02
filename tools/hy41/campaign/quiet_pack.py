#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Reproduce the schedule-only supervisor update on audited TP3/R archives."""
import argparse
from pathlib import Path
import json
import os
import re
import subprocess
import sys
from ras_pack import ROOT,NEW,sha,need

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'thermal'))
import quiet
import acquire

GUARD='3bc35af4f2bdca226e9f76590a5ce1826623e3bb03a962b97c94fecff34aeb7d'
NATIVE='2736f094a991ea165805bfec4e3f14a5c96aa701de82af63323f1a97e1645de0'
SUB='build/engines/hy41/'
INDEX=SUB+'runtime.sha256'
PATH=SUB+'guarded.py'

def read_all(src,pin):
    index=(src/'live.sha256').read_bytes()
    need(sha(index)==pin and index.endswith(b'\n'),'wrong parent')
    files={'live.sha256':index}
    for line in index.decode('ascii')[:-1].split('\n'):
        digest,name=line.split('  ')
        path=src/name
        need(str(Path(name))==name and '..' not in Path(name).parts and not Path(name).is_absolute()
             and path.resolve()==path and path.is_file() and name not in files,'invalid member')
        data=path.read_bytes()
        need(sha(data)==digest,'changed input '+name)
        files[name]=data
    need(sha(files['telemetry.py'])==NEW,'requires current RAS')
    return files

def build(src,pin,out,pair=None):
    need(src.resolve()==src and src.parent==ROOT/'ras-builds','unreviewed source location')
    need(out.resolve()==out and out.parent==ROOT/'quiet-builds' and
         re.fullmatch('[a-z0-9-]+',out.name),'unreviewed output location')
    base=read_all(src,pin)
    data=dict(base)
    def replace(name,key,before,after):
        old=(sha(before)+'  '+key+'\n').encode()
        need(data[name].count(old)==1,'unrecognised manifest')
        data[name]=data[name].replace(old,(sha(after)+'  '+key+'\n').encode())
    expected={PATH,INDEX,'live.sha256'}
    guard=GUARD
    data[PATH]=quiet.guard()
    if pair is not None:
        key=SUB+'pair.so'
        need(key not in base and pair.resolve()==pair and pair.is_file() and
             pair.is_relative_to(ROOT),'invalid native transport path')
        data[key]=pair.read_bytes()
        need(sha(data[key])==acquire.PAIR,'unknown native transport')
        expected.add(key)
        data[INDEX]+=(acquire.PAIR+'  pair.so\n').encode()
        data['live.sha256']+=(acquire.PAIR+'  '+key+'\n').encode()
        data[PATH]=acquire.guard()
        guard=NATIVE
    need(sha(base[PATH])==quiet.BASE and sha(data[PATH])==guard,'unreviewed change')
    replace(INDEX,'guarded.py',base[PATH],data[PATH])
    for key in (INDEX,PATH):
        replace('live.sha256',key,base[key],data[key])
    out.mkdir(mode=0o700,parents=True)
    for name,payload in data.items():
        path=out/name
        path.parent.mkdir(mode=0o700,parents=True,exist_ok=True)
        with path.open('xb') as f:f.write(payload)
        path.chmod(0o500 if os.access(src/name,os.X_OK) else 0o400)
    for path in out.rglob('*'):
        if path.is_dir():path.chmod(0o500)
    out.chmod(0o500)
    subprocess.run(['sha256sum','-c','--strict','--quiet','runtime.sha256'],
                   cwd=out/SUB,check=True,timeout=60)
    subprocess.run([out/'serve.sh','check'],cwd=out,check=True,timeout=60)
    seal=sha(data['live.sha256'])
    need(data==read_all(out,seal) and base==read_all(src,pin),'data moved during build')
    delta=sorted(k for k in data if data[k]!=base.get(k))
    need(set(delta)==expected,'unexpected delta')
    return dict(parent=str(src.relative_to(ROOT)),pin=pin,seal=seal,guard=guard,
                output=str(out.relative_to(ROOT)),checked=len(data),changed=delta)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('parent')
    p.add_argument('pin')
    p.add_argument('label')
    p.add_argument('--pair',type=Path)
    a=p.parse_args()
    print(json.dumps(build(ROOT/'ras-builds'/a.parent,a.pin,ROOT/'quiet-builds'/a.label,a.pair),
                     sort_keys=True))

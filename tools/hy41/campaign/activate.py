#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Exchange two owned staging directories, keeping an intact rollback image."""
import argparse
import ctypes
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
import time

ROOT=Path('/srv/dev-bulk/builds/hy41')
STAGE=ROOT/'prod/live'

def digest(folder):
    return hashlib.sha256((folder/'live.sha256').read_bytes()).hexdigest()

def exchangeable(path):
    """A read-only evidence archive is never itself a rollback target."""
    location=path.resolve(strict=True)
    candidate=(location.parent==ROOT/'cert-1229-1229' and
               re.fullmatch('[a-z0-9][a-z0-9-]{0,62}-candidate',location.name))
    if location!=path or not (location==STAGE or candidate):
        raise ValueError('use a separate writable staging copy')
    s=path.lstat()
    if (s.st_uid!=os.getuid() or not stat.S_ISDIR(s.st_mode) or stat.S_IMODE(s.st_mode)!=0o700
            or s.st_dev!=STAGE.parent.stat().st_dev or
            not all(os.access(p,os.W_OK|os.X_OK) for p in (path,path.parent))):
        raise ValueError('not an exchangeable owner-only staging directory')

def validate(path,pin):
    if (path.is_symlink() or path.stat().st_uid!=os.getuid() or
        path.stat().st_mode&0o077 or not stat.S_ISDIR(path.stat().st_mode) or
        not re.fullmatch('[a-f0-9]{64}',pin) or digest(path)!=pin):
        raise ValueError(f'not an owned matching build {path}')
    listed=set()
    for line in (path/'live.sha256').read_text().splitlines():
        _, file=line.split(maxsplit=1)
        if file in listed or Path(file).is_absolute() or '..' in Path(file).parts:
            raise ValueError('unsafe package member')
        listed.add(file)
    for child in path.rglob('*'):
        if child.is_symlink() or child.stat().st_uid!=os.getuid():
            raise ValueError('unowned file or link')
        name=str(child.relative_to(path))
        if (not child.is_dir() and name not in listed and name!='live.sha256' and
            not re.fullmatch('shutdown[.][0-9a-f]{32}',name)):
            raise ValueError(f'unexpected component {name}')
    subprocess.run([path/'serve.sh','check'],check=True,timeout=45)

def exchange(old,new):
    libc=ctypes.CDLL(None,use_errno=True)
    # RENAME_EXCHANGE keeps both directories live, including all rollback files.
    if libc.renameat2(-100,os.fsencode(old),-100,os.fsencode(new),2)!=0:
        n=ctypes.get_errno()
        raise OSError(n,os.strerror(n))

def select(location,old,new,log):
    if os.getenv('GPUQ_JOB_ID') or not os.getuid():raise ValueError('run offline as workstation user')
    if not location.resolve().is_relative_to(ROOT.resolve()) or location.resolve().is_relative_to(STAGE.resolve()):
        raise ValueError('use a separate candidate under DEV_BULK')
    if location.resolve()==STAGE.resolve() or old==new:raise ValueError('same build')
    if (log.parent!=ROOT/'cert-1229-1229' or log.resolve()!=log or
            not re.fullmatch('[a-z0-9][a-z0-9-]{0,95}[.]jsonl',log.name)):
        raise ValueError('use a fresh campaign log outside both packages')
    with (STAGE.parent/'certification.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        exchangeable(STAGE)
        exchangeable(location)
        validate(STAGE,old)
        validate(location,new)
        q=subprocess.run(['gpuq','explain','--cards','0,1,2'],capture_output=True,timeout=10)
        state=json.loads(q.stdout)
        if any(j['purpose']=='hy41-live' for j in state['jobs']):
            raise RuntimeError('active or waiting project server')
        if q.returncode and state.get('result')!='queue_conflict':
            raise RuntimeError('unresolved queue admission failure')
        with log.open('x') as out:
            print(json.dumps(dict(old=old,new=new,rollback=str(location),epoch=time.time())),file=out,flush=True)
            exchangeable(STAGE)
            exchangeable(location)
            exchange(STAGE,location)
            try:
                exchangeable(STAGE)
                exchangeable(location)
                validate(STAGE,new)
                validate(location,old)
            except BaseException:
                exchange(STAGE,location)
                exchangeable(STAGE)
                exchangeable(location)
                validate(STAGE,old)
                validate(location,new)
                print(json.dumps(dict(restored=True,stage=digest(STAGE),rollback=digest(location))),file=out)
                raise
            print(json.dumps(dict(verified=True,stage=digest(STAGE),rollback=digest(location))),file=out)
    print('staged',new,'rollback',location)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('location',type=Path)
    p.add_argument('old')
    p.add_argument('new')
    p.add_argument('log',type=Path)
    a=p.parse_args()
    select(a.location,a.old,a.new,a.log)

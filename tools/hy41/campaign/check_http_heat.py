#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Exercise only the HTTP heat reader and GET handler. No server, guard or devices."""
import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import stat
import tempfile
import time
from types import SimpleNamespace


def check(ok,reason):
    if not ok:
        raise ValueError(reason)


class Reader:
    def __init__(self,path):
        self.path=path
        self.environ={'HY41_HEAT':str(path),'HY41_PULSE_SOCKET':'fixture'}
        self.control=None

    def __getattr__(self,key):
        return getattr(os,key)

    def open(self,path,flags):
        check(path==str(self.path) and self.opens==0,'wrong path or reopened during publication')
        self.opens+=1
        check(all(flags & flag for flag in (os.O_CLOEXEC,os.O_NOFOLLOW,os.O_NONBLOCK)),'unsafe open mode')
        fd=os.open(path,flags)
        self.fd=fd
        return fd

    def fstat(self,fd):
        check(fd==self.fd,'metadata check used a different file')
        self.stats+=1
        if self.control=='failure':
            raise OSError('synthetic fstat error')
        meta=os.fstat(fd)
        if self.stats==1 and self.control=='commit':
            os.fchmod(fd,0o400)
        if self.stats==1 and self.control=='swap':
            self.path.rename(self.path.parent/'pending')
            self.path.write_bytes((self.path.parent/'pending').read_bytes())
            self.path.chmod(0o400)
        if self.control=='foreign':
            return SimpleNamespace(st_mode=meta.st_mode,st_uid=os.geteuid()+1,st_size=meta.st_size)
        return meta

    def read(self,fd,size):
        check(fd==self.fd and self.stats>0 and stat.S_IMODE(os.fstat(fd).st_mode)==0o400,
              'read unconfirmed pulse')
        self.reads+=1
        if self.control=='read-failure':
            raise OSError('synthetic read error')
        data=os.read(fd,size)
        if self.control=='changed':
            os.fchmod(fd,0o600)
        return data[:-1] if self.control=='short' else data

    def close(self,fd):
        check(fd==self.fd,'closed wrong file')
        os.close(fd)
        self.fd=None


def run(adapter,root,actions=False):
    source=adapter.read_bytes()
    code=ast.parse(source)
    handler,=[n for n in code.body if isinstance(n,ast.ClassDef) and n.name=='Handler']
    getter,=[n for n in handler.body if isinstance(n,ast.FunctionDef) and n.name=='do_GET']
    heat,=[n for n in code.body if isinstance(n,ast.FunctionDef) and n.name=='heat']
    code.body=[heat,getter]
    path=root/'frame'
    reader=Reader(path)
    E=SimpleNamespace(context=262144,gone=SimpleNamespace(is_set=lambda:False),waiting=0,last={})
    scope=dict(os=reader,time=time,E=E,a=SimpleNamespace(stock=True),UP=time.time(),NAME='hy4.1-flash')
    exec(compile(code,str(adapter),'exec'),scope)
    results={}
    def request(label,expect=None,control=None,reads=0):
        reader.opens=reader.stats=reader.reads=0
        reader.fd=None
        reader.control=control
        replies=[]
        scope['do_GET'](SimpleNamespace(path='/health',reply=lambda *r:replies.append(r)))
        (status,reply),=replies
        check(status==(200 if expect else 503) and reply['temperature']==expect and
              reply['status']==('ok' if expect else 'unavailable'),'incorrect health '+label)
        check(reader.reads==reads and reader.fd is None,'read before commit or fd leak '+label)
        results[label]=dict(response=status,reads=reader.reads)
    def frame(raw=None,mode=0o400):
        now=time.monotonic_ns()
        accepted=[43,57,90,0,now]
        if path.exists():
            path.chmod(0o600)
        path.write_bytes(raw if raw is not None else f'43 57 90 0 {now}\n'.encode())
        path.chmod(mode)
        return accepted

    request('missing')
    request('confirmed',frame(),reads=1)
    request('transition',frame(mode=0o600),'commit',reads=1)
    frame(mode=0o600)
    request('pending')
    request('path-replaced',control='swap')
    for mode in (0o440,0o640,0o644,0o500,0o1400):
        frame(mode=mode)
        request('mode-'+oct(mode))
    for control in ('foreign','failure','changed','short','read-failure'):
        frame()
        request(control,control=control,reads=int(control not in ('foreign','failure')))
    now=time.monotonic_ns()
    for label,raw in dict(empty=b'',large=b'x'*96,future=f'43 57 90 0 {now+10**10}\n'.encode(),
           stale=f'43 57 90 0 {now-10**9}\n'.encode(),extra=f'43 57 90 0 {now}\n\n'.encode(),
           space=f'43  57 90 0 {now}\n'.encode(),leading=f'043 57 90 0 {now}\n'.encode(),
           signs=f'+43 57 90 0 {now}\n'.encode(),action=f'43 57 90 2 {now}\n'.encode(),
           hot=f'72 57 90 1 {now}\n'.encode(),junction=f'43 81 90 1 {now}\n'.encode(),
           vr=f'43 57 126 1 {now}\n'.encode(),truncated=b'43 57\n').items():
        frame(raw)
        request(label,reads=int(0<len(raw)<96))
    now=time.monotonic_ns()
    frame(f'67 77 122 1 {now}\n'.encode())
    request('pause-visible',[67,77,122,1,now],reads=1)
    if actions:
        for i,parts in enumerate(((68,71,110,0),(60,78,110,0),(60,71,122,0),(64,72,116,1),
                                  (65,73,117,0),(65,73,117,1))):
            values=[*parts,time.monotonic_ns()]
            frame((' '.join(map(str,values))+'\n').encode())
            request('hysteresis-'+str(i),values if i>=4 else None,reads=1)
    path.rename(path.parent/'confirmed')
    path.symlink_to(path.parent/'confirmed')
    request('symlink')
    path.unlink()
    os.mkfifo(path,0o400)
    request('fifo')
    path.unlink()
    reader.environ.pop('HY41_PULSE_SOCKET')
    request('legacy',frame(mode=0o600))
    return dict(scope='CPU HTTP READER ONLY',status='PASS',adapter=hashlib.sha256(source).hexdigest(),
                cases=len(results),unavailable=sum(x['response']==503 for x in results.values()),
                device_access=False,details=results)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument('--adapter',type=Path,default=Path(__file__).resolve().parents[1]/'hy41_serve.py')
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--check-actions',action='store_true',help='check candidate stateless action consistency')
    args=p.parse_args()
    base=Path('/srv/dev-bulk/builds/hy41/cert-1229-1229/tools')
    check(args.out.resolve().is_relative_to(base.resolve()),'private test path required')
    with tempfile.TemporaryDirectory(dir=args.out.parent) as tmp:
        result=run(args.adapter,Path(tmp),args.check_actions)
    with args.out.open('x') as out:
        json.dump(result,out,indent=2)
    print(json.dumps({k:v for k,v in result.items() if k!='details'}))

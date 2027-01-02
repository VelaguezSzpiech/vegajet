#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Read only the watcher's two files. No device I/O, guard promotion or GPU admission."""
import argparse
import json
import os
from pathlib import Path
import stat
import time

UID='a000000000000003'
ROOT=Path.home()/'local-ai/run'

def read(p):
    with open(p,'rb',opener=lambda x,f:os.open(x,f|os.O_NOFOLLOW|os.O_NONBLOCK)) as src:
        s=os.fstat(src.fileno())
        if s.st_uid or s.st_mode&0o022 or not stat.S_ISREG(s.st_mode):
            raise ValueError('bad source')
        b=src.read(1025)
        if not b or len(b)>1024 or b'\0' in b:raise ValueError('bad frame')
        return (s.st_ino,s.st_mtime_ns,b.decode('ascii').strip())

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('out',type=Path)
    parser.add_argument('--seconds',type=int,required=True,choices=range(5,601),metavar='N')
    args=parser.parse_args()
    prior=None
    bad=stale=unique=total=changes=0
    t=time.monotonic()
    with args.out.open('x') as out:
        while time.monotonic()-t<args.seconds:
            a=time.monotonic_ns()
            one=read(ROOT/'vrmem1')
            both=read(ROOT/'vrmem1.devices')
            b=time.monotonic_ns()
            now=time.time_ns()
            raw,s=map(int,one[2].split())
            epoch,*rows=both[2].split()
            dev=dict(item.split('=') for item in rows)
            total+=1
            invalid=not all(-1<=now//10**9-stamp<=2 for stamp in (s,int(epoch))) or abs(s-int(epoch))>1
            mismatch=raw!=int(dev[UID])
            bad+=int(mismatch)
            stale+=int(invalid)
            if (one,both,invalid)!=prior:
                unique+=1
                if prior:changes+=int(prior[0][2].split()[0]!=str(raw))
                print(json.dumps(dict(sample=total,start_ns=a,end_ns=b,epoch_ns=now,
                                      scalar=one,devices=both,stamp_refusal=invalid,
                                      disagreement=mismatch)),file=out,flush=True)
                prior=one,both,invalid
            time.sleep(.002)
    print(json.dumps(dict(samples=total,distinct=unique,value_changes=changes,
                          stale=stale,disagreements=bad,elapsed=time.monotonic()-t)))

if __name__=='__main__':main()

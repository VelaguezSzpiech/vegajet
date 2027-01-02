#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Time the sealed reader of two watcher files. No device I/O or launch."""
import argparse
import hashlib
import json
from pathlib import Path
import runpy
import time
import acquire

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('archive',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('--seconds',type=int,required=True)
    opt=parser.parse_args()
    if not 3<=opt.seconds<=1800:parser.error('expected 3 to 1800 seconds')
    path=opt.archive/'build/engines/hy41/guarded.py'
    raw=path.read_bytes()
    if raw!=acquire.guard():raise ValueError('different guard')
    app=runpy.run_path(str(path))
    read=app['pair_reader']()
    target=Path.home()/'local-ai/run'
    counts={}
    def timed(*args):
        begin=time.monotonic_ns()
        rc=read(*args)
        end=time.monotonic_ns()
        reads.append([begin,end,rc])
        counts[rc]=counts.get(rc,0)+1
        return rc
    with opt.out.open('x') as out:
        print(json.dumps(dict(policy=hashlib.sha256(raw).hexdigest(),
                              transport=acquire.PAIR)),file=out)
        counter=0
        start=time.monotonic_ns()
        while time.monotonic_ns()-start<opt.seconds*10**9:
            t=time.monotonic_ns()
            reads=[]
            # Each turn is an independent offline timing observation. Preserve
            # every error, including any interrupted probe. No reader of this
            # file can admit, unblock or extend a live session.
            try:
                a,b=app['stable_watcher_inputs'](target,t,lambda:None,timed)
                done=time.monotonic_ns()
                now=time.time_ns()
                result=[a.decode('ascii'),b.decode('ascii'),now]
                if not reads or any(i[2]!=10 for i in reads[:-1]) or reads[-1][2]!=0:
                    raise RuntimeError('retry after acquisition or wrong success')
            except Exception as exc:
                done=time.monotonic_ns()
                result=repr(exc)
            print(json.dumps([t,done,reads,result]),file=out,flush=True)
            counter+=1
            time.sleep(.001)
    print(json.dumps(dict(total=counter,by_code=counts,scope='passive watcher files only')))

if __name__=='__main__':main()

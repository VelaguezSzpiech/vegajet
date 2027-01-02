#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Passively time settled metadata windows. Never opens sensors or starts a job."""
import argparse
import hashlib
import json
from pathlib import Path
import stat
import time
import types
from launch import paired
from quiet import guard

ROOT=Path.home()/'local-ai/run'
def module(source):
    m=types.ModuleType('timed_metadata')
    m.__file__=__file__
    exec(compile(source,'<archived_guard>','exec'),m.__dict__)
    return m

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--seconds',type=int,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    if not 3<=a.seconds<=1800:p.error('3 to 1800 seconds')
    m=module(guard())
    sizes={}
    begun=time.monotonic_ns()
    failures=[]
    with a.out.open('x') as out:
        print(json.dumps(dict(policy=hashlib.sha256(guard()).hexdigest(),
                              base=hashlib.sha256(paired()).hexdigest())),file=out)
        while time.monotonic_ns()-begun<a.seconds*10**9:
            start=time.monotonic_ns()
            events=[]
            def probe(path,expected):
                # Simulate the read duration without touching file contents.
                events.append((time.monotonic_ns(),expected))
                if m.version(path.lstat())!=expected:raise RuntimeError('replacement')
                last=time.monotonic_ns()+27_000
                while time.monotonic_ns()<last:pass
                if m.version(path.lstat())!=expected:raise RuntimeError('replacement')
                return b'dummy'
            m.read_root=probe
            error=None
            try:m.stable_watcher_inputs(ROOT,start,lambda:None)
            except Exception as exc:
                error=repr(exc)
                failures.append(error)
            done=time.monotonic_ns()
            print(json.dumps([start,done,events,error]),file=out,flush=True)
            sizes[(done-start)//1_000_000]=sizes.get((done-start)//1_000_000,0)+1
            time.sleep(.001)
    print(json.dumps(dict(total=sum(sizes.values()),errors=failures,ms=sizes),sort_keys=True))

if __name__=='__main__':main()

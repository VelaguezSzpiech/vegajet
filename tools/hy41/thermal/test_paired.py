#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Exercise publication ordering and interlocks with CPU-only watcher timelines."""
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
import importlib.util
import stat
import sys
import tempfile
from unittest.mock import patch
HERE=Path(__file__).absolute().parent
sys.path.insert(0,str(HERE))
import test_launch
from launch import paired
from test_launch import attest,sha

def test(m,name):
    ns=0
    values=[]
    events=[]
    class Entry:
        def __init__(self,key):
            self.key=key
        def lstat(self):
            if name=='missing' and self.key=='vrmem1':raise FileNotFoundError
            if name=='permission' and self.key=='vrmem1.devices.tmp':raise PermissionError
            stamp=10
            if name=='rename' and ns>=2_000_000:stamp=11
            if name=='churn':stamp=ns
            if self.key.endswith('.tmp'):
                root=self.key[:-4]
                if not (name=='stall' or name=='visible' and ns<6_000_000 and root=='vrmem1'
                        or name=='next' and ns<6_000_000 and root=='vrmem1.devices'):
                    raise FileNotFoundError
            return SimpleNamespace(st_uid=int(name=='owner'),st_ino=stamp,st_mtime_ns=stamp,
                st_dev=1,st_ctime_ns=stamp,st_mode=(stat.S_IFLNK if name=='link' else
                stat.S_IFREG|(0o666 if name=='writable' else 0o644)))
    class Root:
        def __truediv__(self,key):
            return Entry(key)
    def clock():return ns
    def sleep(d):
        nonlocal ns
        assert d==.002
        ns+={'bound':80000000,'late':80000001,'back':-1}.get(name,2000000)
    def check():
        events.append(ns)
        if name=='stop':raise RuntimeError('stop')
    def reader(path,expected):
        assert m.version(path.lstat())==expected
        values.append((path.key,ns))
        if name=='bad_scalar' and path.key=='vrmem1':raise ValueError('bad')
        if name=='bad_device' and path.key.endswith('devices'):raise OSError('failed')
        return path.key.encode()
    with patch.object(m,'time',SimpleNamespace(sleep=sleep,monotonic_ns=clock)),patch.object(m,'read_root',reader):
        try:a,b=m.stable_watcher_inputs(Root(),0,check)
        except (ValueError,RuntimeError,OSError):
            assert name not in ('bound','ok','visible','rename','next')
            assert len(values)=={'bad_device':2,'bad_scalar':1}.get(name,0)
            return
        assert a==b'vrmem1' and b==b'vrmem1.devices'
        assert ns==dict(ok=2,bound=80,visible=8,rename=4,next=8)[name]*1000000
        assert values==[('vrmem1',ns),('vrmem1.devices',ns)] and events[-1]==ns

def main(root):
    if not __debug__:raise SystemExit('assertions required')
    source=root/'live6n-readonly/build/engines/hy41/guarded.py'
    assert sha(source)==attest.PAIRED_GUARD and paired()==source.read_bytes()
    spec=importlib.util.spec_from_file_location('offline_paired',source)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    cases='ok bound late back visible next rename churn missing permission owner link writable stop stall bad_scalar bad_device'.split()
    for name in cases:test(module,name)
    print('PASS CPU',len(cases),'metadata and pair handling tests')
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        # Run disposable child in an isolated copy with CPU-only inputs.
        directory=Path(tmp)
        local=directory/'build/engines/hy41/guarded.py'
        local.parent.mkdir(parents=True)
        local.write_bytes(paired())
        module.__file__=str(local)
        module.HERE=local.parent
        with patch.object(module,'stable_watcher_inputs',return_value=(b'fixture',b'fixture')):
            for mode in ('ok','stop','slow','short','poststop','partial','shortlog'):
                test_launch.fixture(module,directory,mode,True)
    print('CPU only. No queue or device access.')

if __name__=='__main__':main(Path(sys.argv[1]))

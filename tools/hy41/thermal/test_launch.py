#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Exercise the sealed child clock with a disposable CPU child and simulated sensors."""
from contextlib import ExitStack
import importlib.util
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
from unittest.mock import patch

here=Path(__file__).absolute().parent
sys.path[:0]=[str(here),str(here.parent/'campaign')]
from launch import clocked,split
import live
from live import attest,sha


def fixture(module,root,mode,isolated=False):
    requests=[]
    children=[]
    pulses=[]
    def mock_verify(command,**kw):
        assert command==['gpuq','verify'] and kw==dict(check=True,timeout=5)
        requests.append(command)
    def mock_init(self):
        self.uid=b'test'
        self.root=self.project=root
        self.limits=(72,81,126)
        self.paused=False
        self.last_sample_ns=None
        self.sequence=0
        self.report_samples=False
        self.peaks=[0]*3
        self.poll=type('NoEvents',(),{'poll':lambda *_: []})()
        def sample(uid,scalar,devices,values):
            assert uid==b'test' and scalar==devices==b'fixture'
            i=len(pulses)
            pulses.append(i)
            vals=[57 if i==0 else 56,60,115]
            if mode=='stop' and i==1:vals[2]=126
            if mode=='poststop' and i==2:vals[2]=126
            for j,v in enumerate(vals):values[j]=v
            return 0
        self.sample=sample
    actual=subprocess.Popen
    def spawn(*args,**kwargs):
        assert kwargs['start_new_session'] and len(pulses)==2
        assert ('stderr' in kwargs)==isolated
        proc=actual(*args,**kwargs)
        children.append(proc)
        if mode=='slow':time.sleep(.52)
        return proc
    real=os.write
    def write(fd,data):
        if mode=='short' and fd==2 and data.startswith(b'HY41CHILD '):return len(data)-1
        if mode=='shortlog' and fd==2 and data.startswith(b'HY41NATIVE '):return len(data)-1
        return real(fd,data)
    code=('import os,pathlib,time; '
          'p=pathlib.Path(os.environ["HY41_HEAT"]); '
          'assert p.read_text().startswith("56 60 115 0 "); '
          'assert os.environ["HY41_PULSE_SOCKET"]; '
          f'time.sleep({.37 if mode=="ok" else 4})')
    if isolated and mode=='ok':
        # Force three pulse publications inside one line, including a split
        # in the middle of the digest as observed in the real 6k transcript.
        code+=('; os.write(2,b"[vegajet::kfd] hsaco manifest ok: (sample, 63"); '
               'time.sleep(.52); os.write(2,b"f38904de)\\n")')
    if mode=='partial':
        code='import os; os.write(2,b"half a line")'
    if mode=='shortlog':
        code='import os; os.write(2,b"whole line\\n")'
    before=time.monotonic_ns()
    signums=(signal.SIGINT,signal.SIGTERM,signal.SIGHUP)
    rc=None
    with ExitStack() as stack:
        for sig in signums:stack.callback(signal.signal,sig,signal.getsignal(sig))
        stream=stack.enter_context((root/f'{mode}.stderr').open('xb'))
        original=os.dup(2)
        stack.callback(os.close,original)
        stack.callback(os.dup2,original,2)
        os.dup2(stream.fileno(),2)
        stack.enter_context(patch.dict(os.environ,GPUQ_JOB_ID='TEST',GPUQ_CARDS='0,1,2'))
        stack.enter_context(patch.object(module.Watch,'__init__',mock_init))
        stack.enter_context(patch.object(module,'read_root',return_value=b'fixture'))
        stack.enter_context(patch.object(subprocess,'run',mock_verify))
        stack.enter_context(patch.object(subprocess,'Popen',spawn))
        stack.enter_context(patch.object(os,'write',write))
        try:rc=module.supervise([sys.executable,'-IB','-c',code])
        except (RuntimeError,OSError) as exc:
            if mode=='ok':raise
            assert {'stop':'invalid','slow':'late supervised','short':'incomplete child',
                    'poststop':'unsafe or invalid','partial':'incomplete child diagnostics',
                    'shortlog':'short child diagnostics write'}[mode] in str(exc),exc
        else:assert mode=='ok' and rc==0
    end=time.monotonic_ns()
    assert len(requests)==1 and len(children)==int(mode!='stop')
    for proc in children:
        assert proc.returncode is not None
        try:os.waitpid(proc.pid,os.WNOHANG)
        except ChildProcessError:pass
        else:raise AssertionError('unreaped CPU child')
    if mode=='ok':
        log=(root/f'{mode}.stderr').read_text()
        rows=[[int(x) for x in l.split()[1:]] for l in log.splitlines() if l.startswith('HY41PULSE ')]
        assert len(rows)==len(pulses)>=4 and rows[0][3]==57 and rows[1][3]==56
        t=rows[2][1]
        r=dict(guard_sha256=attest.SPLIT_GUARD if isolated else attest.TIMED_GUARD,hardware_interval_ns=[before,end],
               ready_temperature=[56,60,115,0,t],ready_monotonic_ns=t,health_observed_ns=rows[2][2]+1000,
               peaks=[57,60,115],launch={},attempts=[])
        attest.pulses(r,log)
        assert r['child_launch']['pid']==children[0].pid and r['child_launch']['sequence']==1
        if isolated:
            assert len(rows)>=7 and log.endswith('[vegajet::kfd] hsaco manifest ok: (sample, 63f38904de)\n')
            proof=attest.child_diagnostics(log.encode())
            assert proof['bytes']==len(log.splitlines()[-1])+1
            for bad in (log[:-1],log+'X\n',log.replace('sample','tamper'),log.replace('HY41NATIVE','other'),
                        log+log,log.replace('HY41PULSE 0','[vegajet::kfd] HY41PULSE 0')):
                try:attest.child_diagnostics(bad.encode())
                except (ValueError,RuntimeError,AssertionError):pass
                else:raise AssertionError('bad child framing accepted')
    print('PASS CPU',mode,'launches',len(children),'samples',len(pulses),flush=True)


def main(root):
    if not __debug__:raise SystemExit('assertions required')
    source=root/'live6k-readonly/build/engines/hy41/guarded.py'
    assert sha(source)==attest.TIMED_GUARD and source.read_bytes()==clocked()
    spec=importlib.util.spec_from_file_location('offline_guard',source)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        tempfile.tempdir=tmp
        for mode in ('ok','stop','slow','short','poststop'):
            fixture(module,Path(tmp),mode)
        directory=Path(tmp)/'split'
        directory.mkdir()
        source=directory/'build/engines/hy41/guarded.py'
        source.parent.mkdir(parents=True)
        source.write_bytes(split())
        assert sha(source)==attest.SPLIT_GUARD
        spec=importlib.util.spec_from_file_location('offline_split',source)
        module=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        for mode in ('ok','stop','slow','short','poststop','partial','shortlog'):
            fixture(module,directory,mode,True)
    print('CPU only. No queue or device access.')

if __name__=='__main__':main(Path(sys.argv[1]))

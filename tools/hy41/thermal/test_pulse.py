#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Isolated publisher, fault classification and stale-reader tests, without hardware."""
import importlib.util
import os
from pathlib import Path
import shutil
import socket
import subprocess as sp
import sys
import tempfile
import time
from types import SimpleNamespace
from unittest.mock import patch
import pulse

HERE=Path(__file__).resolve().parent
BASE=HERE.parent
REPO=BASE.parents[1]
ROOT=Path('/srv/dev-bulk/builds/hy41').resolve()


def fail(fn,reason):
    try:fn()
    except RuntimeError as err:
        assert reason in str(err),(err,reason)
        return
    raise AssertionError('unsafe publication')


def publisher(g,root):
    w=object.__new__(g.Watch)
    for k,v in vars(SimpleNamespace(project=root,root=root,uid=b'fixture',poll=SimpleNamespace(poll=lambda n:[]),
              peaks=[0]*3,limits=(72,81,126),last_sample_ns=None,sequence=0,report_samples=True,paused=False)).items():
        setattr(w,k,v)
    w.sample=lambda a,b,c,z:(z.__setitem__(slice(None),[55,69,105]),0)[1]
    g.read_root=lambda path:b'data'
    def test(name,times,prior=None,reason=None):
        target=root/name
        w.last_sample_ns=prior
        with patch.object(g.time,'monotonic_ns',side_effect=times),patch.object(g.os,'write',side_effect=lambda fd,b:len(b)) as send:
            if reason:
                fail(lambda:w.publish(target),reason)
                assert send.call_count==0
                if target.exists() and reason!='after commit':
                    assert target.stat().st_mode & 0o777==0o600
            else:
                assert w.publish(target) and w.last_sample_ns==times[0]
                assert send.call_count==1 and send.call_args.args[1].decode().split()[2:4]==list(map(str,[times[0],times[-1]]))
                assert target.stat().st_mode & 0o777==0o400 and int(target.read_text().split()[-1])==times[0]
    t=10**9
    test('ok',[t,t+10,t+20,t+500000000,t+500000000])
    test('boundary',[t,t+100,t+200,t+250000000,t+250000000],t-500000000)
    test('acquire',[t,t+500000001],reason='unsafe or invalid')
    test('before',[t,t+10,t+500000001],reason='before rename')
    test('after',[t,t+10,t+20,t+500000001],reason='after rename')
    test('commit',[t,t+10,t+20,t+30,t+500000001],reason='after commit')
    test('gap',[t,t+10,t+20],t-750000000,'publication gap')
    test('gap_after',[t,t+10,t+20,t+250000001],t-500000000,'publication gap')
    test('wrong_order',[t,t+10,t+20],t+1,'publication gap')
    test('reversed',[t,t+10,t-1],reason='late thermal frame')
    w.last_sample_ns=None
    with patch.object(g.os,'write',return_value=0):
        fail(lambda:w.publish(root/'no-record'),'incomplete thermal evidence')
    print('PASS 11 publication clock, permission, duration and evidence controls')


def stop_checks(g,root):
    class Tested(g.Watch):
        def __init__(self):
            self.project=self.root=root
            self.uid=b'test'
            self.poll=SimpleNamespace(poll=lambda n:[1] if is_dead[0] else [])
            self.peaks=[0]*3
            self.limits=(72,81,126)
            self.last_sample_ns=None
            self.paused=self.report_samples=False
            self.sequence=0
        def sample(self,a,b,c,z):
            trigger('sample')
            z[:]=[55,69,106]
            return 0
    (root/'prod/work').mkdir(parents=True)
    for stage in ['sample','replace','record','launch']:
        for name in ['CARDS_DOWN','prod/work/NO-CARDS','TRIPPED','watcher','lookup']:
            flag=root/name
            is_dead=[False]
            denied=[False]
            def trigger(here):
                if here!=stage:return
                if name=='watcher':is_dead[0]=True
                elif name=='lookup':denied[0]=True
                else:flag.touch()
            original=Path.replace
            def swap(self,to):
                result=original(self,to)
                trigger('replace')
                return result
            def record(fd,data):
                trigger('record')
                return len(data)
            def capture(*args):
                trigger('launch')
            fake=SimpleNamespace(SIGINT=2,SIGTERM=15,SIGHUP=1,signal=capture)
            stat=Path.lstat
            def inspect(path):
                if denied[0] and path==root/'CARDS_DOWN':raise PermissionError('synthetic')
                return stat(path)
            stub=SimpleNamespace(run=lambda *a,**kw:None,Popen=lambda *a,**kw:exit('unexpected launch'))
            with patch.dict(g.os.environ,{'GPUQ_CARDS':'0,1,2','GPUQ_JOB_ID':'fixture'}), \
                 patch.object(g,'subprocess',stub),patch.object(g,'Watch',Tested), \
                 patch.object(g,'signal',fake),patch.object(g.os,'write',side_effect=record), \
                 patch.object(Path,'read_text',return_value='MemAvailable: 99999999'), \
                 patch.object(Path,'lstat',inspect),patch.object(Path,'replace',swap):
                try:g.supervise(['no-child'])
                except (RuntimeError,PermissionError) as e:
                    assert ('synthetic' if name=='lookup'
                            else 'unsafe or invalid' if name=='watcher' and stage=='sample'
                            else 'watcher down' if name=='watcher'
                            else 'stop flag') in str(e),e
                else:raise AssertionError((stage,name))
            if flag.exists():flag.unlink()
    print('PASS 20 pre-spawn interlock controls including death, inaccessible stop flag, delayed evidence')


def terminal(g,root,events):
    heat=root/'heat'
    def expect(cause,role='owner'):
        msg=events.recv(256)
        assert b'HY41PULSE_FAILURE cause='+cause.encode()+b' ' in msg and msg.endswith((role+'\n').encode()),msg
        return msg
    def invoke(ident,rc,cause=None):
        p=sp.run([root/'probe',ident],capture_output=True,timeout=2)
        assert p.returncode==rc and not p.stderr,(p.returncode,rc,p.stderr)
        if cause:expect(cause,'watchdog' if ident=='watch' else 'owner')
    def write(line,mode=0o400):
        temp=root/'heat.next'
        temp.write_text(line)
        temp.chmod(mode)
        temp.replace(heat)
    def emit(age=0,m=55,j=68,v=110,p=0,mode=0o400):
        write(f'{m} {j} {v} {p} {time.monotonic_ns()-age}\n',mode)
    invoke('watch',75,'open')
    invoke('gate',75,'open')
    write('broken\n')
    invoke('gate',75,'parse')
    write(' ',0o622)
    invoke('gate',75,'file')
    emit(-1000000000)
    invoke('gate',75,'timestamp')
    emit(750000001)
    invoke('gate',75,'stale')
    emit(500000001)
    invoke('gate',75,'gap')
    emit(mode=0o600)
    invoke('gate',75,'unconfirmed')
    emit()
    invoke('gate',0)
    invoke('interrupt',75,'read')
    for m,j,v,p,cause in [(72,68,110,0,'limits'),(55,81,110,0,'limits'),(55,68,126,0,'limits'),
                          (55,68,110,2,'pause')]:
        emit(0,m,j,v,p)
        invoke('gate',75,cause)
    for mode,cause,opened in [('delayed','stale',b'opened\n'),('gap','gap',b'observed\n')]:
        emit()
        with sp.Popen([root/'probe',mode],stdout=sp.PIPE,stderr=sp.PIPE) as p:
            assert p.stdout.readline()==opened
            for i in range(5):time.sleep(.145);emit()
            out,err=p.communicate(timeout=2)
            assert p.returncode==75 and not err
            assert b'sample=0 ' not in expect(cause)
    invoke('gate',0)
    print('PASS native refusals including EINTR and 850 ms reader/process stalls across five renewals')
    for mode in ('overtaken','overtaken-solo','replaced'):
        emit()
        with sp.Popen([root/'probe',mode],stdout=sp.PIPE,stderr=sp.PIPE) as p:
            assert p.stdout.readline()==b'opened\n'
            for it in range(5):
                time.sleep(.13)
                if mode=='replaced':emit()
                else:emit(0,61,71,122,1)
            if mode!='replaced':
                assert p.poll() is None,'retired cool sample admitted work during a pause'
                emit(0,64,72,116)
            assert p.wait(timeout=1)==0
    emit()
    with sp.Popen([root/'probe','reverse'],stdout=sp.PIPE) as p:
        assert p.stdout.readline()==b'observed\n'
        emit(200000000)
        assert p.wait(timeout=1)==75
        expect('gap')
    print('PASS 560 ms overtaken reader with and without watchdog, cool handoff and timestamp rollback')
    w=object.__new__(g.Watch)
    w.__dict__.update(project=root,root=root,uid=b'fixture',poll=SimpleNamespace(poll=lambda n:[]),
        peaks=[0]*3,limits=(72,81,126),last_sample_ns=None,sequence=0,report_samples=False,paused=False)
    w.sample=lambda a,b,c,z:(z.__setitem__(slice(None),[55,69,105]),0)[1]
    assert w.publish(heat)
    prior=w.last_sample_ns
    original=Path.replace
    def during(path,target):
        time.sleep(.42)
        original(path,target)
        assert time.monotonic_ns()-prior>750_000_000
        invoke('gate',75,'unconfirmed')
    time.sleep(.36)
    with patch.object(Path,'replace',during):
        fail(lambda:w.publish(heat),'after rename')
    invoke('gate',75,'unconfirmed')
    print('PASS actual reader cannot dispatch in or after a late rename')
    for op in ('blocked','interrupt'):
        emit()
        read_fd,write_fd=os.pipe()
        try:
            os.set_blocking(write_fd,False)
            try:
                while True:os.write(write_fd,b'x'*4096)
            except BlockingIOError:pass
            os.set_blocking(write_fd,True)
            with sp.Popen([root/'probe',op],stderr=write_fd) as p:
                for i in range(5):
                    time.sleep(.05)
                    emit()
                    if p.poll() is not None:break
                if p.poll() is None:p.kill()
                assert p.wait(timeout=1)==75
            expect('read')
        finally:
            os.close(read_fd)
            os.close(write_fd)
    print('PASS blocked undrained stderr cannot stall dispatch termination with or without a watchdog')
    for start in [(68,71,110,0),(60,78,110,0),(60,71,122,0),(55,68,105,1)]:
        emit(0,*start)
        with sp.Popen([root/'probe','gate']) as p:
            time.sleep(.05)
            for row in [(65,72,116),(64,73,116),(64,72,117)]:
                emit(0,*row)
                time.sleep(.09)
                assert p.poll() is None
            emit(0,64,72,116)
            assert p.wait(timeout=1)==0
    emit()
    invoke('watch',75,'stale')
    print('PASS four pause conditions, independent HBM/junction/raw resume barriers, stalled publisher')
    for i in range(2):
        w.last_sample_ns=None
        assert w.publish(heat)
        with sp.Popen([root/'probe','stress'],stderr=sp.PIPE) as p:
            changed=0
            while p.poll() is None:
                assert w.publish(heat)
                changed+=1
                time.sleep(.0002)
            assert p.returncode==0 and changed>0
    print('PASS 100000 concurrent native reader checks on actual two-phase publication')


def main():
    runtime,out=map(lambda p:Path(p).resolve(),sys.argv[1:])
    assert out.is_relative_to(ROOT) and runtime.is_relative_to(ROOT) and __debug__
    out.mkdir(mode=0o700)
    gfile=runtime/'guarded.py'
    assert gfile.read_bytes()==pulse.guard()
    source,=runtime.glob('source.*/core/heat_frame.hpp')
    shutil.copyfile(BASE/'heat_frame.hpp',out/'heat_frame.hpp')
    pulse.native(out/'heat_frame.hpp')
    assert source.read_bytes()==(out/'heat_frame.hpp').read_bytes()
    text=pulse.single((BASE/'test_watch.cpp').read_text(),'        std::ofstream(argv[1])',
                      '        std::filesystem::remove(argv[1]);\n        std::ofstream(argv[1])')
    (out/'test_watch.cpp').write_text(pulse.single(text,'argv[1],0600','argv[1],0400'))
    spec=importlib.util.spec_from_file_location('review',gfile)
    g=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(g)
    env=dict(os.environ,TMPDIR=str(out))
    os.chdir(out)
    sp.run(['g++','-std=c++20','-O1','-pthread','-I.',str(HERE/'frames.cpp'),'-Wl,--wrap=read','-o','probe'],env=env,check=True)
    sp.run(['g++','-std=c++20','-O1','-pthread','-I'+str(REPO/'include'),'test_watch.cpp',
            str(REPO/'core/spine/thermal_guard.cpp'),'-o','monitor'],env=env,check=True)
    sp.run([out/'monitor',out/'monitor-file'],check=True)
    tempfile.tempdir=str(out)
    publisher(g,out)
    stop_checks(g,out)
    with socket.socket(socket.AF_UNIX,socket.SOCK_DGRAM) as events:
        name='hy41-fixture-'+os.urandom(16).hex()
        events.bind(bytes(1)+name.encode())
        events.settimeout(1)
        with patch.dict(os.environ,HY41_PULSE_SOCKET=name):
            terminal(g,out,events)


if __name__=='__main__':
    os.umask(0o077)
    main()

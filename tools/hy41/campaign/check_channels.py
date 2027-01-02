#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Offline channel regression with immutable successful, pre-channel traces."""
from contextlib import ExitStack
from copy import deepcopy
from io import BytesIO
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parent))
import live
import server
import postboot

def challenge(parent,archive,prior,out,timed):
    r=json.loads((prior/'live.json').read_bytes())
    raw=(prior/'server.log').read_bytes()
    assert r['status']=='OBSERVATION_ONLY' and live.sha(prior/'server.log')==r['server_sha256']
    assert r['pack']==postboot.PULSE_SEAL and len(r['attempts'])==r['trace']==1
    assert r['guard_sha256']==live.attest.PULSE_GUARD
    job=r['job']
    launch=r['launch']
    initial=launch['initial']
    offset=round(initial['epoch']*10**9)-initial['monotonic_ns']
    start=int((prior/'ready.frame').read_bytes().split()[-1])+250000000
    ready=r['collection_interval_ns'][0]-1000
    clock=dict(client_started_ns=start,client_started_epoch_ns=start+offset,
               client_started_s=start/1e9,ready_ns=ready,ready_epoch_ns=ready+offset,
               ready_seconds=(ready-start)/1e9)
    launch['channels']=1
    if timed:
        clock['health_observed_ns']=ready-1000
        clock['submitted_ns']=start+1000
        r['final_ns']=r['hardware_interval_ns'][1]+200000000
        r['wall']=(r['final_ns']-start)/1e9
    a=SimpleNamespace(out=out,pin=postboot.TIMED_SEAL if timed else postboot.CHANNEL_SEAL,
                      stage=r['stage'],ctx=r['context'],
                      seconds=int(r['command'][2]),overlay=not r['stock'],trace=1,reset=True,prefix_ram=False)
    assert a.pin==live.sha(archive/'live.sha256')
    assert live.sha(archive/'server.py')==live.sha(Path(server.__file__))
    with patch.object(live,'choose_port',return_value=int(r['command'][6])):
        c=live.Client(a)
    c.started_ns=start
    c.started_epoch_ns=start+offset
    c.trace_count=1
    out.mkdir()
    for name in ('ready.frame','prequeue.json','job.json','turn-000.json'):
        shutil.copyfile(prior/name,out/name)
    receipt=json.loads((prior/'ready.json').read_bytes())
    receipt.update(launch=launch,clock=clock)
    live.write(out/'ready.json',receipt)
    r.update(**clock,status='INCOMPLETE',fixture=True,pack=a.pin,source_sha256=c._source_sha,
             input_hashes=live.attest.manifest(c,live.PROJECT,archive,live.HERE))
    live.write(out/'plan.json',dict(r,attempts=[]))
    c.bind('ready.frame','prequeue.json','job.json','turn-000.json','ready.json','plan.json')
    native=bytearray()
    last=[]
    streams={'hardware':bytearray(),'stderr':bytearray()}
    for line in raw.splitlines(True):
        if line.startswith(b'HY41 hardware '):
            streams['hardware'].extend(line)
        elif line.startswith((b'HY41PULSE ',b'peak HBM, junction')):
            streams['stderr'].extend(line)
        elif line.startswith(b'HY41 final '):
            last.append(line)
        elif line.startswith(b'HY41 live '):
            native.extend(b'HY41 live '+json.dumps(launch).encode()+b'\n')
        else:
            native.extend(line)
    tail,=last
    if timed:
        # Structural regression only. No child was timed in these source logs.
        first,rest=streams['stderr'].split(b'\n',1)
        parts=first.split()
        t,w=map(int,parts[2:4])
        assert int(parts[4])<=56 and int(parts[6])<=116 and int(parts[7])==0
        marker=f'HY41CHILD 0 {t} {w+1} {w+1234} 123\n'.encode()
        streams['stderr']=first+b'\n'+marker+rest
    sink=BytesIO()
    at=native.index(b' r1=')+7
    sink.write(native[:at])
    with patch.object(server,'HOME',parent/'stage'),ExitStack() as stack:
        channel={k:stack.enter_context(server.channel(job,k)) for k in streams}
        for k,f in channel.items():
            assert os.fstat(f.fileno()).st_mode&0o777==0o600
            try:server.channel(job,k)
            except FileExistsError:pass
            else:raise AssertionError('duplicate log accepted')
            data=streams[k]
            assert os.write(f.fileno(),data[:100])==100
            assert os.write(f.fileno(),data[100:])==len(data)-100
        sink.write(native[at:])
        for k,f in channel.items():
            server.attach(job,k,f,sink)
    assert sink.getvalue().startswith(native)
    sink.write(tail)
    log=sink.getvalue().decode()
    c.log.write_bytes(sink.getvalue())
    for k,event in live.read_trace(log.splitlines(True)).items():c.remember(k,event)
    c.report=r
    prior_digest=r['event_sha256']
    prior_peaks=r['peaks']
    live.attest.validate(c,log,live.PROJECT,archive,live.HERE)
    orig=(out/'ready.frame').read_bytes()
    for line in ('57 55 113 0 1\n','40 78 113 0 1\n','50 55 117 0 1\n','50 55 113 1 1\n',
                 '50 55 113 0 0\n',f'50 55 113 0 {start}\n',f'50 55 113 0 {start+1}\n'):
        (out/'ready.frame').write_bytes(line.encode())
        c.frozen_files['ready.frame']=live.sha(out/'ready.frame')
        try:live.attest.snapshot(c,log,archive,live.HERE)
        except ValueError as exc:assert 'invalid prequeue' in str(exc)
        else:raise AssertionError('out-of-order or hot prequeue evidence accepted')
    (out/'ready.frame').write_bytes(orig)
    c.frozen_files['ready.frame']=live.sha(out/'ready.frame')
    live.attest.validate(c,log,live.PROJECT,archive,live.HERE)
    assert r['status']=='OBSERVATION_ONLY' and r['event_sha256']==prior_digest
    assert r['peaks']==prior_peaks
    if timed:
        def denied(f,*args):
            try:f(*args)
            except ValueError:return
            raise AssertionError('missing refusal')
        for line in (b'',marker+marker,marker.replace(b' 0 ',b' 1 '),marker.replace(b' 123\n',b' 1\n'),
                     marker.replace(str(w+1).encode(),str(w-1).encode()),
                     marker.replace(str(w+1234).encode(),str(t+500000001).encode())):
            denied(live.attest.pulses,deepcopy(r),log.replace(marker.decode(),line.decode()))
        for key,bad in (('wall',0.),('final_ns',r['hardware_interval_ns'][1]-1),
                        ('health_observed_ns',ready+1),
                        ('health_observed_ns',r['ready_monotonic_ns']-1)):
            denied(live.attest.telemetry,dict(r,**{key:bad}),log)
        target=out/'ready.json'
        original=target.read_bytes()
        for k,bad in (('status','warm'),('model','other'),('waiting',1),('waiting',False),
                      ('active_slots',True),('context',8192),('max_model_len',8192)):
            f=json.loads(original)
            if k=='max_model_len':f['models']['data'][0][k]=bad
            else:f['health'][k]=bad
            target.write_bytes(json.dumps(f).encode())
            c.frozen_files['ready.json']=live.sha(target)
            denied(live.attest.snapshot,c,log,archive,live.HERE)
        target.write_bytes(original)
        c.frozen_files['ready.json']=live.sha(target)
        live.attest.validate(c,log,live.PROJECT,archive,live.HERE)
    for k,frame in r['observer_channels'].items():
        assert frame['sha256']==live.sha(parent/f'{k}.{job}.log')
    for s in live.attest.NATIVE_ONLY:
        sink=BytesIO()
        server.attach(job,'hardware',BytesIO(streams['hardware']),sink)
        server.attach(job,'stderr',BytesIO(streams['stderr']+s+b'1\n'),sink)
        try:live.attest.channels(r,(native+sink.getvalue()+tail).decode())
        except ValueError as exc:assert 'mixed supervisor' in str(exc)
        else:raise AssertionError('rehashed misplaced record accepted')
    print('PASS retained input',prior.name,'pulses',r['pulses']['count'],'timed fixture',timed,
          'rejected',len(live.attest.NATIVE_ONLY)+7+17*timed)

def main():
    if not __debug__:raise SystemExit('assertions required')
    root=Path(sys.argv[1]).absolute()
    for timed in (False,True):
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            parent=Path(tmp)
            archive=root/('live6k-readonly' if timed else 'live6j-readonly')
            for name in ('afterpulse1','n6stock','n6over'):
                challenge(parent,archive,root/name,parent/name,timed)
    print('PASS split-write fixtures only. No new GPU observations.')

if __name__=='__main__':main()

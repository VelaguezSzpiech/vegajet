#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Pure CPU tests of private HTTP dispatch, physical framing and journal replay."""
from copy import deepcopy
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import io
import json
from pathlib import Path
import tempfile
import threading
import time
from unittest.mock import patch
from concurrent.futures import Future
from types import SimpleNamespace
import collect
import cohort as c

failures=0

def reject(f,*args):
    global failures
    try:f(*args)
    except (ValueError,TypeError,KeyError,UnicodeError,RuntimeError,AssertionError,
            threading.BrokenBarrierError,OSError):
        failures+=1
        return
    raise AssertionError('bad cohort accepted')

def framing():
    class Reader:
        def __init__(self,data):
            self.data=data
        def makefile(self,*args,**kwargs):return io.BytesIO(self.data)
    def parse(headers,data=b'{}',status=b'HTTP/1.1 200 OK'):
        r=c.http.client.HTTPResponse(Reader(status+b'\r\n'+headers+b'\r\n\r\n'+data))
        r.begin()
        try:return c.response(r)
        finally:r.close()
    h=b'Content-Type: application/json\r\nContent-Length: 2'
    assert parse(h)==c.delivery(b'{}')
    for bad in (b'3',b'0',b'02',b'2.0',b'zero',b'-1',b'8388609',b'',b'2 '):
        reject(parse,h[:-1]+bad)
    for wrong in (b'Content-Type: application/json',b'Content-Length: 2',
                  h.replace(b'json',b'xml'),b'Junk header\r\n'+h,
                  h+b'\r\nContent-Length: 2',h+b'\r\nTransfer-Encoding: chunked',
                  h+b'\r\nContent-Type: application/json',h+b'\r\nContent-Encoding: gzip'):
        reject(parse,wrong)
    reject(parse,h,b'{}',b'HTTP/1.0 200 OK')
    reject(parse,h,b'{}',b'HTTP/1.1 202 Accepted')
    reject(parse,h,b'{')
    reject(parse,h,b'\xff\xff')
    frame=[65,74,118,0,5000000000]
    cost=9000000000
    now=frame[-1]+750000000
    c.permit(frame,now,now+cost+1,cost)
    reject(c.permit,frame,now+1,now+cost+2,cost)
    reject(c.permit,frame,now,now+cost,cost)
    for bad in (-1,0,True,1.0,None):
        reject(c.limit,bad,540)

class Handler(BaseHTTPRequestHandler):
    protocol_version='HTTP/1.1'
    def log_message(self,*args):pass
    def handle(self):
        try:super().handle()
        except (BrokenPipeError,ConnectionResetError):
            if self.server.mode not in ('stall','interrupt','journal','invalid','timing'):raise
    def do_GET(self):
        body=self.server.health if self.path=='/health' else self.server.models
        data=json.dumps(body).encode()
        self.send_response(200)
        self.send_header('Content-Type','application/json')
        self.send_header('Content-Length',str(len(data)+self.server.extra))
        self.end_headers()
        self.wfile.write(data)
    def do_POST(self):
        req=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        n=len(req['prompt'])
        self.server.arrivals.append(n)
        self.server.gate.wait(3)
        if self.server.mode in ('stall','interrupt','journal','invalid','timing'):
            if self.server.mode=='interrupt' or self.server.fail!=n:
                # Active socket may be blocked in either response headers or
                # body. The client must wake it even with a long lease left.
                if n%2==1:
                    self.send_response(200)
                    self.send_header('Content-Type','application/json')
                    self.send_header('Content-Length','100')
                    self.end_headers()
                    self.wfile.write(b'{')
                self.connection.settimeout(3)
                self.connection.recv(1)
                return
        if self.server.mode=='bad' and n==self.server.fail:
            assert self.server.others.wait(2)
        body={} if self.server.mode=='invalid' else reply(n,self.server.ordinals[n])
        if self.server.mode=='timing':del body['timings']['first_token_ms']
        data=json.dumps(body,ensure_ascii=False).encode()
        self.send_response(200)
        self.send_header('Content-Type','application/json')
        self.send_header('Content-Length',str(len(data)+(self.server.fail==n and self.server.mode in ('bad','stall'))))
        self.end_headers()
        self.wfile.write(data)
        if self.server.mode=='bad' and n!=self.server.fail:
            self.connection.settimeout(2)
            self.connection.recv(1)
            with self.server.donelock:
                self.server.done+=1
                if self.server.done==self.server.gate.parties-1:self.server.others.set()

def reply(n,i):
    return dict(id=f'cmpl-{i:032x}',created=1,object='text_completion',model='hy4.1-flash',
                choices=[dict(index=0,text='ø',finish_reason='length')],token_ids=list(range(12)),
                timings=dict(native_request=str(c.checks.ledger.FIRST+i),rounds=11,
                             queue_ms=0.01,prompt_ms=1,first_token_ms=1.1,decode_ms=1.0,
                             tokens_per_second=11000.0,prompt_tokens_per_second=float(1000*n),
                             drafts_offered=0,drafts_taken=0,reused_tokens=0,prefix_source='miss'),
                usage=dict(prompt_tokens=n,completion_tokens=12,total_tokens=n+12,
                           prompt_tokens_details=dict(cached_tokens=0)))

def trial(server,w,mode):
    with tempfile.TemporaryDirectory() as td:
        batch=collect.cases(w)[0]
        server.mode=mode
        server.others=threading.Event()
        server.started=threading.Event()
        server.donelock=threading.Lock()
        server.done=0
        server.ordinals={len(q.prompt):i for i,q in enumerate(batch)}
        server.fail=len(batch[-1].prompt) if mode in ('bad','stall','journal','invalid','timing') else 0
        server.gate=threading.Barrier(w,action=server.started.set)
        server.arrivals=[]
        now=time.monotonic_ns()
        start=now-(296*c.NS if mode=='late' else 0)
        dest=Path(td)
        client=SimpleNamespace(a=SimpleNamespace(out=dest,seconds=340),port=server.server_port,
                server=SimpleNamespace(poll=lambda:None),started_ns=start,frozen_files={})
        def bind(*files):
            for file in files:client.frozen_files[file]=collect.sha(dest/file)
        client.bind=bind
        client.cool=lambda:[50,60,110,0,time.monotonic_ns()-(800000000 if mode=='stale' else 0)]
        if mode!='good':
            def signal(future,*args,**kwargs):
                assert server.started.wait(2)
                raise InterruptedError('owner interrupted')
            began=time.monotonic()
            if mode=='interrupt':
                with patch.object(Future,'result',signal):
                    try:c.run(client,0,batch)
                    except InterruptedError as e:assert str(e)=='owner interrupted'
                    else:raise AssertionError('interruption lost')
            elif mode=='journal':
                original=c.write
                def broken(path,value):
                    if path.name==c.name(0,w-1):raise OSError('forced journal error')
                    original(path,value)
                with patch.object(c,'write',broken):
                    try:c.run(client,0,batch)
                    except OSError as e:assert str(e)=='forced journal error'
                    else:raise AssertionError('journal failure lost')
                assert time.monotonic()-began<1.5
                assert all('error' in json.loads((dest/c.name(0,i)).read_text()) for i in range(w-1))
                return
            elif mode in ('invalid','timing'):
                expected=('no response timing record' if mode=='invalid' else
                          'invalid reply timing first_token_ms')
                try:c.run(client,0,batch)
                except ValueError as e:assert str(e)==expected,repr(e)
                else:raise AssertionError('bad envelope accepted')
                assert time.monotonic()-began<1.5
                return
            elif mode in ('bad','stall'):
                try:c.run(client,0,batch)
                except ValueError as e:assert str(e)=='short private reply',repr(e)
                else:raise AssertionError('first cause lost')
            else:reject(c.run,client,0,batch)
            if mode in ('stall','interrupt'):assert time.monotonic()-began<1.5
            saved=[json.loads((dest/c.name(0,i)).read_text()) for i in range(w)]
            if mode in ('bad','stall'):
                assert len(server.arrivals)==w and sum('body' in item for item in saved)==(w-1 if mode=='bad' else 0)
                ov=saved[-1]['observation']
                assert 'error' in saved[-1] and ov['bytes']==int(ov['declared'][0])-1
                assert ov['complete'] is False and ov['phase']=='body' and ov['received_b64']
            elif mode=='interrupt':assert all('error' in x for x in saved)
            else:assert not server.arrivals and all('error' in item for item in saved)
            return
        a,b,frame,rows=c.run(client,0,batch)
        group=dict(temperature=frame,start_ns=a,end_ns=b)
        client.report=dict(client_started_ns=start,ledger_row=dict(max_sec=340),
                           collection_interval_ns=[now,time.monotonic_ns()])
        c.check_wave(client,0,batch,group,rows)
        cost=c.budget(batch)
        until=c.limit(start,340)
        for i,row in enumerate(rows):
            assert row['body']==reply(len(batch[i].prompt),i)
            for k,v in row['body'].items():
                other=deepcopy(row)
                other['body'][k]=None
                reject(c.envelope,other,0,w)
            reject(c.envelope,row,1,w)
            for k,v in row['wire'].items():
                other=deepcopy(row)
                other['wire'][k]=float(v) if type(v) is int else 'invalid'
                reject(c.verify,other,frame,until,cost)
            reject(c.verify,dict(row,end_ns=until),frame,until,cost)
            reject(c.verify,dict(row,body={}),frame,until,cost)
            reject(c.verify,row,frame,row['start_ns']+cost,cost)
            reject(c.check_wave,client,0,batch,group,list(reversed(rows)))
        client.report['collection_interval_ns'][1]=until
        reject(c.check_wave,client,0,batch,group,rows)
        client.report['collection_interval_ns'][1]=b
        (dest/c.name(0,0)).write_bytes(b'{}\n')
        reject(c.check_wave,client,0,batch,group,rows)

def status(server,w):
    start=time.monotonic_ns()
    r=dict(client_started_ns=start,ledger_row=dict(max_sec=340),slot_width=w,
           child_launch=dict(after_ns=start),attempts=[])
    client=SimpleNamespace(a=SimpleNamespace(seconds=340),port=server.server_port,
            server=SimpleNamespace(poll=lambda:None),started_ns=start,report=r)
    server.models=dict(object='list',data=[dict(id='hy4.1-flash')])
    server.extra=0
    server.health=dict(model='hy4.1-flash',status='ok',weights='stock',target_only=True,
                active_slots=w,parked_slots=0,inflight=0,waiting=0,context=262144)
    published={}
    def sample():
        time.sleep(.005)
        stamp=time.monotonic_ns()-3_000_000
        frame=[50,60,110,0,stamp]
        server.health.update(temperature=frame)
        published[stamp]=(frame,stamp+2_000_000)
        return c.status(client,'/health')
    ready=dict(health=sample())
    r['health_observed_ns']=time.monotonic_ns()
    ready.update(models=c.status(client,'/v1/models'))
    r['ready_ns']=time.monotonic_ns()
    r['collection_interval_ns']=[time.monotonic_ns()]
    for i in range(2):
        h=sample()
        r['attempts'].append(dict(temperature=h['temperature'],start_ns=time.monotonic_ns(),
                                   end_ns=time.monotonic_ns()))
    r['collection_interval_ns'].append(time.monotonic_ns())
    c.check_status(r,ready,published)
    for i,row in enumerate(r['status_reads']):
        for field in ('start_ns','end_ns','path','wire'):
            bad=deepcopy(r)
            bad['status_reads'][i][field]=0
            reject(c.check_status,bad,ready,published)
    reject(c.check_status,r,ready,{})
    reject(c.check_status,r,dict(ready,health={}),published)
    frame=r['attempts'][0]['temperature']
    stamp=frame[-1]
    changed=dict(published)
    changed[stamp+1]=([66,66,119,0,stamp+1],stamp+2_000_001)
    reject(c.check_status,r,ready,changed)
    reject(c.current,changed,frame,stamp+4_000_000)
    c.current(changed,frame,stamp+2_000_000)
    server.extra=1
    reject(c.status,client,'/health')
    assert not r['status_reads'][-1]['observation']['complete']

if __name__=='__main__':
    framing()
    with ThreadingHTTPServer(('127.0.0.1',0),Handler) as server:
        server.mode='status'
        thread=threading.Thread(target=server.serve_forever,args=(.01,))
        thread.start()
        try:
            for w in (2,4):
                status(server,w)
                for mode in ('good','bad','stale','late','stall','interrupt','journal','invalid','timing'):
                    trial(server,w,mode)
        finally:
            server.shutdown()
            thread.join()
    print('PASS 2+4 real CPU GET and POST cohorts, bad lengths, partial journals, stalled and interrupted workers <1.5s, '
          'stale frames, insufficient lease,',failures,'rejections. No hardware.')

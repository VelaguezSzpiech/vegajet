#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Pure CPU request capture, wire, clock and archived journal mutations."""
from copy import deepcopy
import hashlib
from http.client import HTTPResponse
import io
import json
from pathlib import Path
import socket
import tempfile
import threading
import time
from types import SimpleNamespace
from unittest.mock import patch

import collect
import cohort


def reject(fn,*args):
    try:
        fn(*args)
    except (ValueError,TypeError,KeyError):
        return 1
    raise AssertionError('malformed send receipt accepted')


def forbidden(*args,**kwargs):
    raise AssertionError('no network or child process in send validation')


def reply(n,key):
    return dict(id=f'cmpl-00000000000040008000{key}',created=1,object='text_completion',
                model='hy4.1-flash',choices=[dict(index=0,text='é',finish_reason='length')],
                token_ids=list(range(12)),timings=dict(native_request=str(key),rounds=11,
                queue_ms=0.01,prompt_ms=1,first_token_ms=1.1,decode_ms=1.0,
                tokens_per_second=11000.0,prompt_tokens_per_second=float(1000*n),
                drafts_offered=0,drafts_taken=0,reused_tokens=0,prefix_source='miss'),
                usage=dict(prompt_tokens=n,completion_tokens=12,total_tokens=n+12,
                           prompt_tokens_details=dict(cached_tokens=0)))


def exercise(width,out):
    batch=collect.cases(width)[0]
    observed={}
    barrier=threading.Barrier(width)
    frozen={}
    def bind(*files):
        for name in files:
            assert name not in frozen
            frozen[name]=hashlib.sha256((out/name).read_bytes()).hexdigest()
    def now():return time.monotonic_ns()

    class Memory:
        def __init__(self,*args,**kwargs): self.sock=self
        def connect(self):pass
        def settimeout(self,*args):pass
        def close(self):pass
        def request(self,method,path,raw,headers):
            self.index=next(i for i,q in enumerate(batch) if json.loads(raw)==q.request())
            assert raw==json.dumps(batch[self.index].request(),allow_nan=False).encode()
            assert method=='POST' and path=='/v1/completions'
            assert headers=={'Content-Type':'application/json','Connection':'close'}
            self.start=now()
            self.raw=raw
            barrier.wait(timeout=2)
            observed[self.index]=dict(raw=raw,first=self.start,after=now())
        def makefile(self,*args,**kwargs):
            key=cohort.checks.ledger.FIRST+self.index
            data=json.dumps(reply(len(batch[self.index].prompt),key),ensure_ascii=False).encode()
            return io.BytesIO(b'HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: '+
                              str(len(data)).encode()+b'\r\n\r\n'+data)
        def getresponse(self):
            response=HTTPResponse(self)
            response.begin()
            observed[self.index]['headers']=now()
            return response

    c=SimpleNamespace(a=SimpleNamespace(seconds=540,out=out),port=9999,server=SimpleNamespace(poll=lambda:None),
        started_ns=now(),cool=lambda:[41,52,109,0,now()-3_000_000],bind=bind,frozen_files=frozen)
    with patch.object(socket,'socket',forbidden),patch.object(cohort.http.client,'HTTPConnection',Memory):
        a,b,frame,turns=cohort.run(c,0,batch)
    group=dict(start_ns=a,end_ns=b,temperature=frame)
    c.report=dict(client_started_ns=c.started_ns,ledger_row=dict(max_sec=540),collection_interval_ns=[a,b])
    # Sorted disk keys must not change the bytes re-created from the request.
    turns=[json.loads((out/cohort.name(0,i)).read_text()) for i in range(width)]
    cohort.check_wave(c,0,batch,group,turns)
    rejected=0
    proof=dict(requests={})
    rows={}
    for i,t in enumerate(turns):
        v=t['outbound']
        raw=observed[i]['raw']
        assert v['sha256']==hashlib.sha256(raw).hexdigest() and v['length']==len(raw)
        assert v['call_ns']<=observed[i]['first']<=observed[i]['after']<=v['return_ns']
        assert v['return_ns']<=observed[i]['headers']<=v['headers_ns']
        key=cohort.checks.identity(t['body'])
        rows[key]=t
        proof['requests'][str(key)]=dict(accepted_ns=observed[i]['first'],end_ns=observed[i]['headers'])
        for field,val in (('method','GET'),('path','/v1/chat/completions'),('length',True),
                          ('sha256','0'*64),('headers',{}),('call_ns',t['start_ns']-1),
                          ('return_ns',v['call_ns']-1),('headers_ns',t['end_ns']+1),
                          ('headers_ns',float(v['headers_ns'])),('extra',1)):
            changed=deepcopy(t)
            changed['outbound'][field]=val
            rejected+=reject(cohort.outbound,changed)
        for field in ('method','path','sha256','length','headers','call_ns','return_ns','headers_ns'):
            changed=deepcopy(t)
            del changed['outbound'][field]
            rejected+=reject(cohort.outbound,changed)
        changed=deepcopy(t)
        changed['request']['prompt'][0]+=1
        rejected+=reject(cohort.outbound,changed)
        changed=deepcopy(t)
        changed.pop('outbound')
        rejected+=reject(cohort.verify,changed,frame,cohort.limit(c.started_ns,540),cohort.budget(batch))
        for name,value in [('accepted_ns',v['call_ns']-1),('end_ns',v['headers_ns']+1)]:
            changed=deepcopy(proof)
            changed['requests'][str(key)][name]=value
            rejected+=reject(cohort.handler_windows,rows,changed)
    scoped=cohort.handler_windows(rows,proof)
    for k,item in scoped.items():
        assert item['start_ns']==rows[k]['outbound']['call_ns'] and item['end_ns']==rows[k]['outbound']['headers_ns']
        assert proof['requests'][str(k)]['accepted_ns']<=item['outbound']['return_ns']
    return dict(width=width,requests=len(rows),rejected=rejected)


if __name__=='__main__':
    assert __debug__
    with tempfile.TemporaryDirectory() as working:
        results=[]
        for w in (2,4):
            path=Path(working)/str(w)
            path.mkdir()
            results.append(exercise(w,path))
    print(json.dumps(dict(status='PASS',scope='In-memory POST and header clocks only',rows=results)))

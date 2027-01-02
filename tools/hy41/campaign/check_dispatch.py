#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Challenge failed T03 receipt paths with in-memory HTTP responses. Opens no socket."""
import argparse
from email.message import Message
from io import BytesIO
import hashlib
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parent/'protocol'))
from run import Campaign, digest, live, require
from workload import MODEL, make, tools
from canary import write
import http_probe
import run


def fault(directory,kind):
    directory.mkdir(mode=0o700)
    a=SimpleNamespace(seed=1229,fixture_arm='cpu',ctx=262144,budget=24,tool_budget=32,out=directory)
    client=SimpleNamespace(a=a,log=directory/'fixture.log',end=time.monotonic()+300,frozen_files={},
            cool=lambda:[43,46,90,0,time.monotonic_ns()],server=SimpleNamespace(poll=lambda:None),
            report=dict(attempts=[],pairs=[]))
    client.bind=lambda *names:live.Client.bind(client,*names)
    client.log.touch()
    renderer=SimpleNamespace(plan=lambda p:dict(input=digest(p.payload),prompt=16),
                             text=SimpleNamespace(strict_json=json.loads))
    actor=Campaign(client,renderer,None,offline=True)
    actor.ports=dict(direct=1,router=2)
    route='router' if kind in ('decline-router','queue','truncated') else 'direct'
    def frame(delta):
        return b'data: '+json.dumps(dict(model=MODEL,id='test',object='chat.completion.chunk',
            choices=[dict(index=0,delta=delta,finish_reason=None)])).encode()+b'\n\n'
    prefix=frame(dict(role='assistant',content=''))+frame(dict(content='UNSAFE-DO-NOT-RETAIN'))
    content={'initial':b'data: {', 'truncated':prefix+b'data: {'}.get(kind,prefix+b'data: [DONE]\n\n')
    requests=[]
    class Connection:
        def __init__(self,*args,**kwargs):
            pass
        def request(self,*args,**kwargs):
            requests.append(1)
            if len(requests)>1:
                raise ConnectionRefusedError('private request')
        def close(self):
            pass
        def getresponse(self):
            if kind.startswith('decline'):
                error=dict(type='invalid_request_error',code=400,param=None,
                           message='tool_retries must be 0, or 1 for a tool request')
                obj=dict(error=error)
                if kind=='decline-reason':error['message']='unknown model'
                if kind=='decline-enacted':obj['tool_calls']=[]
                if kind=='decline-code':error['code']=400.0
                if kind=='decline-extra':error['request']='UNSAFE-DO-NOT-RETAIN'
                if kind=='decline-other':
                    obj=dict(type='error',error=dict(message=error['message'],type=error['type']))
                body=json.dumps(obj).encode()
                if kind=='decline-json':
                    body=body[:-1]
                if kind=='decline-type':
                    body=body.replace(b'invalid_request_error',b'wrong')
                client.log.write_text('HY41V2 unexpected traffic\n')
                result=BytesIO(body)
                result.status=200 if kind=='decline-status' else 400
                result.headers=Message()
                if kind!='decline-missing-type':
                    result.headers['Content-Type']='text/html' if kind=='decline-html' else 'application/json'
                if kind=='decline-many-types':
                    result.headers['Content-Type']='text/plain'
                result.headers['Content-Length']=str(len(body)+(kind=='decline-router'))
                result.getheader=lambda name:'0' if route=='router' else None
                return result
            result=BytesIO(content)
            result.status=200
            result.getheader=lambda name:(('60000' if kind=='queue' else '0')
                                          if name=='X-VJ-Router-Queue-Ms' and route=='router'
                                          else 'text/event-stream' if name=='Content-Type' else None)
            return result
    probe=make('cancel',0,512,'private request')
    declined=next(p for p in tools(32) if p.label=='none')
    with patch.object(http_probe.http.client,'HTTPConnection',Connection):
        try:
            if kind.startswith('decline'):
                with patch.object(run,'tools',lambda budget:[declined]):
                    actor.test_tools(route)
            else:
                actor.execute(kind,route,[probe],stream=True,cancel=kind=='drain')
        except (ValueError,ConnectionRefusedError):
            pass
        else:
            raise AssertionError('issued credit on failure')
    receipt=json.loads((directory/'dispatch-0000.json').read_bytes())
    raw=(directory/'failed-dispatch-0000.json').read_bytes()
    record=json.loads(raw)
    phase=('decline' if kind.startswith('decline-') and kind!='decline-native' else
           'wire' if kind in ('queue','initial','truncated') else kind)
    require(b'UNSAFE-DO-NOT-RETAIN' not in raw and b'private request' not in raw and
            record['credit'] is False and record['phase']==phase and record['wall']>0 and
            record['end']-record['start']==record['wall'] and not actor.rows and
            all(receipt[k]==record[k] for k in receipt),'unbound failure receipt')
    rows=record['observations']
    require(rows and all(o['done']>=o['sent'] and o['wall_ms']==1000*(o['done']-o['sent'])
                         for o in rows),'missing HTTP completion accounting')
    if kind=='drain':
        require(len(rows)==len(requests)==2 and rows[0]['first_delta_sha256']
                and rows[1]['sent']>=rows[0]['done'] and 'status' not in rows[1],
                'failed drain lost the disconnect or second request')
    elif kind.startswith('decline'):
        require(('decline_code' in rows[0])==(kind=='decline-native'),'unproven rejection reason')
        require(rows[0]['status']==(200 if kind=='decline-status' else 400)
                and rows[0]['declared_bytes']>0 and rows[0]['route']==route and
                rows[0]['done']>rows[0]['sent'],'lost decline evidence')
    elif kind=='queue':
        require(rows[0]['router_queue_ms']==60000,'lost impossible router queue')
    else:
        row=rows[0]
        require(row['sse_events']=={'initial':0,'truncated':2,'wire':3}[kind] and
                row['sse_bytes']==len(content) and row['sse_sha256']==hashlib.sha256(content).hexdigest(),
                'lost partial stream')
        delivered=[] if kind=='initial' else [['content','UNSAFE-DO-NOT-RETAIN']]
        require(row['delivered_text_deltas']==len(delivered) and row['delivered_text_sha256']==digest(delivered)
                and bool(delivered)==('wire_ttft_ms' in row),'missing delivered prefix')
    return dict(phase=kind,retained=len(rows),credit=False)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    require(a.out.resolve().is_relative_to((live.ROOT/'cert-1229-1229/tools').resolve()),'test output only')
    a.out.mkdir(mode=0o700)
    tests=[fault(a.out/name,name) for name in ('drain','wire','decline-native','decline-json',
           'decline-type','decline-status','decline-router','queue','decline-reason','decline-enacted',
           'decline-other','decline-extra','decline-code','initial','truncated',
           'decline-html','decline-missing-type','decline-many-types')]
    summary=dict(status='PASS',scope='IN-MEMORY HTTP TESTS ONLY',device_access=False,promotion=False,
                 tests=tests,model_measurements=0)
    write(a.out/'summary.json',summary)
    print(json.dumps(summary))

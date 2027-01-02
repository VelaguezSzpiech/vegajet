#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""T03 numeric boundary tests. No socket, launcher, real tokenizer, model or GPU."""
import argparse
import ast
import contextlib
from copy import deepcopy
from dataclasses import replace
from decimal import Decimal
from email.message import Message
from http.server import BaseHTTPRequestHandler
import io
import json
from pathlib import Path
import re
import select
import sys
import threading
import time
from types import SimpleNamespace as NS
from unittest.mock import patch
import uuid

HERE=Path(__file__).resolve().parent
HY=HERE.parent
B=Path('/srv/dev-bulk/builds/hy41/cert-1229-1229')
sys.path[:0]=[str(HERE/'protocol'),str(HY/'determinism'),str(HY.parent)]
import evidence
import workload as w
import stream_events
import pack_identity
from fixture_native import raw_counters
import proposals
from compare import require
from canary import sha
import vegajet_router as router


def headers(body):
    msg=Message()
    msg['Content-Type']='application/json'
    msg['Content-Length']=str(len(body))
    return msg


class RouterProbe(router.Handler):
    def __init__(self,path,body):
        self.server=NS(router=NS(attachment=object()))
        self.path=path
        self.rfile=io.BytesIO(body)
        self.headers=headers(body)
        self.status=None

    def error(self,status,message):
        self.status=status


class Engine:
    context=262144
    gone=threading.Event()
    def ask(self,ids,budget,drafts,policy,check,info):
        self.budgets.append(budget)
        info.update(queue_ms=0)
        yield ['START',0,0,1,'miss']
        yield ['TOK',0,*self.seq]
        yield ['END',0,'stop',len(self.seq)-1,0,0,1]


def fixture(build):
    sys.path.insert(0,str(build))
    import hy41_text as text
    import hy41_messages as messages
    require(Path(text.__file__).parent==build and Path(messages.__file__).parent==build,
            'imported a different adapter')
    messages._load()
    tags=[p+s for s in ('think','tool_calls','tool_call','arg_key','arg_value') for p in ('','/')]
    raw={10:b'lookup',11:b'query',13:b'{"lines":[3,7],"exact":true}'}
    tok=NS(encode=lambda x:[1],special={f'<{s}:opensource>':i for i,s in enumerate(tags)},
           raw=lambda t:raw[t])
    engine=Engine()
    engine.arm=(build/'arm.txt').read_text().strip()
    src=build/'hy41_serve.py'
    module=ast.parse(src.read_bytes())
    module.body=[n for n in module.body if isinstance(n,(ast.ClassDef,ast.FunctionDef))
                 and n.name in ('Handler','Bad','history_options')]
    env=dict(globals(),STOPS={99},NAME=w.MODEL,C=NS(render=lambda *a,**k:'prompt'),E=engine,T=tok,
             a=NS(no_drafts=True,port=0,prefix_ram=False))
    for name in ('Parser','ToolPolicy','ToolError','strict_json'):
        env[name]=getattr(text,name)
    exec(compile(module,str(src),'exec'),env)
    class Exchange(env['Handler']):
        def __init__(self,path,body):
            self.wfile=io.BytesIO()
            self.rfile=io.BytesIO(body)
            self.headers=headers(body)
            self.connection=0
            self.path=path
            self.status=self.data=None
        def send_response(self,status,*a):self.status=status
        def send_header(self,*a):pass
        def end_headers(self):pass
        def reply(self,status,data,**kw):
            self.status=status
            self.data=data
    renderer=NS(text=text,stops=env['STOPS'],tok=tok,messages=messages,
                plan=lambda probe,retry=False:dict(input='r' if retry else 'f',prompt=1))
    renderer.parser=lambda p:w.Renderer.parser(renderer,p)
    return Exchange,renderer,engine,raw


def trial(f,p,numeral,parallel,stream,retry,legacy):
    exchange,R,E,raw=f
    strict=R.text.strict_json
    raw[12]=('{"lines":['+numeral+',5],"exact":true}').encode()
    member=[4,10,6,11,7,8,12,9,5]
    first=[*member[:6],13,*member[7:]]
    E.seq=[2,*(first if parallel else []),*member,3,99]
    E.budgets=[]
    p=p.change(stream=stream,tool_retries=retry)
    h=exchange(p.path,json.dumps(p.payload).encode())
    with patch.object(select,'poll',return_value=NS(register=lambda *a:None,poll=lambda *a:[])),\
             contextlib.redirect_stdout(io.StringIO()):
        h.do_POST()
    rec=dict(stream=stream,status=h.status,path=p.path,cancelled=False,sent=1,done=2,
             wall_ms=1000,router_queue_ms=0)
    require(h.status in (200,502),f'unexpected handler response: {h.status} {h.data}')
    response=stream_events.read_stream(io.BytesIO(h.wfile.getvalue()),time.monotonic(),
               time.monotonic()+2,strict,rec) if stream else h.data
    evidence.extract(response,rec,p,strict)
    traces={}
    for i,b in enumerate(E.budgets):
        tr=dict(begin=dict(input='r' if i else 'f',prompt=1,budget=b,context=262144,
                       cache='off',reused=0,source='miss',drafts=0,reset=1,detail=0,kv=8),
                rows=[dict(id=t) for t in E.seq],end=dict(reason='stop',count=len(E.seq),offered=0,taken=0))
        key='synthetic-'+str(i)
        counters=io.StringIO()
        print(f'HY41V2 END case={key} count={len(E.seq)} reason=stop offered=0 taken=0',file=counters)
        raw_counters(counters,E.arm,key,len(E.seq))
        tr['counter']=proposals.parse(counters.getvalue())[key]
        traces[key]=tr
    list(evidence.associate([rec],[p],traces,R,NS(ctx=262144,reset=True,trace=1)))
    # An independent decimal oracle checks mathematical integrality, not lexical shape.
    exact=Decimal(numeral)
    invalid=exact!=exact.to_integral_value() or numeral=='1e309'
    defect=legacy and invalid and float(numeral).is_integer()
    rejected=invalid and not defect
    expected=[192,192-len(E.seq)+1] if retry and rejected else [192]
    require(E.budgets==expected and bool(rec.get('rejected'))==rejected,
            'missed schema rejection, unbounded retry or incorrect accounting')
    reorder=0
    if rejected:
        require(rec['task_ok'] is False and h.status==(200 if stream else 502),
                'invalid output was credited')
        wire=h.wfile.getvalue() if stream else json.dumps(response).encode()
        require(b'"lookup"' not in wire and b'"tool_calls"' not in wire and b'"tool_use"' not in wire,
                'published earlier cluster member')
    else:
        if p.path==w.CHAT:
            inputs=[json.loads(c['function']['arguments'],parse_float=Decimal)
                    for c in response['choices'][0]['message']['tool_calls']]
        else:
            inputs=[c['input'] for c in response['content'] if c['type']=='tool_use']
        actual=Decimal(str(inputs[-1]['query']['lines'][0]))
        require(len(inputs)==1+parallel and (actual!=exact)==defect,'published a different value')
        require(not parallel or inputs[0]=={'query':{'lines':[3,7],'exact':True}},
                'first parallel member moved or changed')
        require(not defect or not rec['task_ok'],'altered publication received credit')
        if parallel and not legacy and numeral=='2':
            swapped=deepcopy(response)
            calls=swapped['choices'][0]['message']['tool_calls'] if p.path==w.CHAT else swapped['content']
            calls.reverse()
            rev=deepcopy(rec)
            evidence.extract(swapped,rev,p,strict)
            try:
                list(evidence.associate([rev],[p],traces,R,NS(ctx=262144,reset=True,trace=1)))
            except ValueError as exc:
                require('native parser and HTTP output differ' in str(exc),'wrong reorder gate')
                reorder=1
            else:
                raise AssertionError('successful cluster could be silently reversed')
    attacks=0
    if not legacy and numeral=='2' and retry==0:
        original=h.wfile.getvalue() if stream else json.dumps(response).encode()
        positions=list(re.finditer(rb'\[2, *5\]',original))
        require(len(positions)==1,'no packet with the intended exact numeric argument')
        at=positions[-1].start()+1
        values=[b'2.0000000000000001',b'1e-400',b'-1e-400',b'9007199254740993.0',b'20000000000000001e-16',
                b'19999999999999999e-16',b'-2.0000000000000001',b'4e-324',b'1e309']
        if p.path==w.CHAT or stream:
            values.append(br'\u0032.0000000000000001')
        for bad in values:
            wire=original[:at]+bad+original[at+1:]
            response=io.BytesIO(wire)
            response.headers=headers(wire)
            record=dict(stream=stream,status=200,path=p.path,cancelled=False,sent=1,done=2,
                        wall_ms=1000,router_queue_ms=0)
            try:
                body=stream_events.read_stream(response,time.monotonic(),time.monotonic()+2,
                         strict,record) if stream else stream_events.body(response,strict)
                evidence.extract(body,record,p,strict)
            except ValueError as exc:
                expected='nonfinite JSON value' if bad==b'1e309' else 'lossy JSON number'
                require(expected in str(exc),'wrong numeric transport gate')
                attacks+=1
            else:
                raise AssertionError('rounded number accepted by HTTP reader')
    return dict(api=p.path,stream=stream,parallel=parallel,numeral=numeral,retry=retry,
                rejected=rejected,budgets=E.budgets,legacy_rounding=defect,malformed_packets=attacks,
                reversed_controls=reorder)


def must_reject(fn):
    try:
        fn()
    except ValueError:
        return
    raise AssertionError('lossy number accepted')


def ingress(f,p):
    exchange,R,E,_=f
    original=json.dumps(p.payload).encode()
    cases=[]
    for number in ('2.0000000000000001','1e-400','-1e-400','9007199254740993.0'):
        body=original[:-1]+b',"temperature":'+number.encode()+b'}'
        # Avoid duplicating an existing temperature, which would mask this test.
        body=body.replace(b'"temperature": 0, ',b'',1)
        require(body.count(b'"temperature"')==1,'input control malformed')
        E.budgets=[]
        for handler in (exchange,RouterProbe):
            h=handler(p.path,body)
            h.do_POST()
            require(h.status==400 and not E.budgets,'lossy request reached generation')
        must_reject(lambda:R.text.strict_json(body))
        must_reject(lambda:router.strict_request(body,exact_numbers=True))
        cases.append(number)
    for n in ('2','2.0','2e+00','-0.00','0.1','1e-20','1.25e+1','9007199254740993'):
        for fn in (R.text.strict_json,lambda raw:router.strict_request(raw,exact_numbers=True)):
            require(Decimal(str(fn(n)))==Decimal(n),'exact numeric control failed')
    return cases


def main():
    parser=argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument('--pin',required=True)
    parser.add_argument('--out',type=Path,required=True)
    a=parser.parse_args()
    require(a.out.parent.resolve().is_relative_to(B/'tools') and not a.out.exists(),'private new evidence required')
    legacy=a.pin in pack_identity.OLD_SPLIT
    spec=pack_identity.TIMED_PACKS[a.pin]
    path=B/spec['archive']
    pack_identity.checked(a.pin,path,archived=legacy)
    build=path/'build/engines/hy41'
    f=fixture(build)
    probe=next(x for x in w.tools(192) if x.label=='nested')
    rows=[]
    requests=[]
    for multi in (False,True):
        p=probe.change(parallel_tool_calls=multi)
        if multi:
            p=replace(p,expected=[('lookup',{'query':{'lines':[3,7],'exact':True}}),*p.expected])
        for t in (p,p.anthropic()):
            if not legacy and not multi:
                requests.append(ingress(f,t))
            for n in ('2','2.1','2.0000000000000001','1e-400','-1e-400','20000000000000001e-16',
                      '19999999999999999e-16','-2.0000000000000001','4e-324','1e309',
                      '9007199254740993','200e-2'):
                for s in (False,True):
                    for retry in (0,1):
                        rows.append(trial(f,t,n,multi,s,retry,legacy))
    summary=dict(status='REPRODUCED' if legacy else 'PASS',scope='CPU scripted IDs and real adapter / Spine bridge',
                 pin=a.pin,serializer=sha(build/'hy41_text.py'),bridge=sha(build/'chat_normalize.so'),
                 router=sha(Path(router.__file__)),rows=rows,requests=requests,
                 attempts=sum(len(r['budgets']) for r in rows),rejected=sum(r['rejected'] for r in rows),
                 rounded=sum(r['legacy_rounding'] for r in rows),responses=len(rows),
                 malformed_packets=sum(r['malformed_packets'] for r in rows),
                 reversed_controls=sum(r['reversed_controls'] for r in rows))
    with a.out.open('x') as out:
        json.dump(summary,out,sort_keys=True,indent=2)
    print({k:v for k,v in summary.items() if k not in ('rows','requests')})


if __name__=='__main__':
    main()

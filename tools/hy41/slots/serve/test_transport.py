#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Exercise the actual generated HTTP/pipe path with synthetic CPU ranks.

Never invokes a production launcher, opens KFD, or substitutes a job identity.
The synthetic driver uses the native slot owner and service loop. Only the
command constructor is inspected for the real engine.
"""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import argparse
import ast
import base64
import hashlib
from http.client import HTTPConnection
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
import time
from unittest.mock import patch
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import native_proof as proof
import transport_build as make
import independent
from seal_transport import ROOT,RUNTIME,SERVE,need,verified

DRIVER='10387948571bddabfe7f00d2ea9a0330a245789f7452fc8275e5812d884f3a40'
BASE=ROOT/'live6n-readonly'
MODEL=Path(json.loads((BASE/'assets.json').read_text())['model'])
PROBE=SERVE/'driver-tag-a'
CONTEXT=262144
FIXTURE_KEY='c0de'*8

def drain_sender(source):
    module=ast.parse(source)
    node,=[n for n in module.body if isinstance(n,ast.FunctionDef) and n.name=='request_drain']
    module.body=[node]
    d=dict(os=os,re=re)
    exec(compile(module,'owner-drain','exec'),d)
    return d['request_drain']

def api(width, source, home):
    filename=home/RUNTIME/'hy41_serve.py'
    module=ast.parse(source,filename=str(filename))
    # Execute up to, but never including, the production server bind/start.
    index,=[i for i,n in enumerate(module.body) if isinstance(n,ast.Assign) and
           any(isinstance(t,ast.Name) and t.id=='S' for t in n.targets)]
    need(isinstance(module.body[index].value,ast.Call) and
         module.body[index].value.func.id=='Server','changed startup sequence')
    module.body=module.body[:index]
    code=compile(module,str(filename),'exec')
    d=dict(__name__='hy41_slot_cpu_test',__file__=str(filename))
    args=[str(filename),'--work-dir',str(MODEL),'--ctx',str(CONTEXT),
          '--stock','--no-drafts','--slot-width',str(width),'--port','0']
    with patch.object(sys,'argv',args),patch.object(subprocess,'Popen',side_effect=AssertionError('unexpected process')):
        exec(code,d)
        engine=d['E']
        try:engine.start()
        except RuntimeError as err:need('slot guard' in str(err),'wrong startup refusal')
        else:raise AssertionError('unguarded launch')
        with patch.dict(os.environ,dict(VJ_HY41_FAR_ONE='1')):
            cmd,env=engine.config(43,65)
    location=Path(d['H'])
    arm=(location/'arm.txt').read_text().strip()
    need(proof.native_command(location,MODEL,width,43,65,arm)==cmd,'different native command')
    need(all(k not in env for k in proof.ABSENT) and all(env.get(k)==v for k,v in proof.REQUIRED.items()
             if k not in ('VJ_VA_SLIDE','HY41_RESET_FAR_PADDING','HY41_TRACE_COMMITTED')),'wrong tuning environment')
    need(engine.width==width and not hasattr(engine,'p'),'not an offline private engine')
    owner=make.owner(make.checked(BASE/'server.py',make.PINS['server.py']))
    if home!=BASE:need((home/'server.py').read_text()==owner,'owner differs')
    d['sender']=drain_sender(owner)
    return d

@contextmanager
def endpoint(d, target):
    e=d['E']
    verified(PROBE,DRIVER)
    ci,co=os.pipe()
    ei,eo=os.pipe()
    with target.open('xb') as log,target.with_suffix('.err').open('xb') as err:
        with subprocess.Popen([PROBE,str(e.width),f'{ci}:{eo}'],pass_fds=(ci,eo),stdout=log,stderr=err,
                stdin=subprocess.DEVNULL,env=dict(HY41_TRACE_COMMITTED='2',HY41_RESET_FAR_PADDING='1')) as child:
            os.close(ci)
            os.close(eo)
            with os.fdopen(co,'wb',0) as writer, os.fdopen(ei,'rb',0) as receiver:
                try:
                    e.attach(child,writer,receiver)
                    until=time.monotonic()+3
                    while not e.context and child.poll() is None and time.monotonic()<until:
                        time.sleep(.002)
                    need(e.context==CONTEXT,'driver not ready')
                    with d['Server'](('127.0.0.1',0),d['Handler']) as server:
                        port=server.server_port
                        d['a'].port=port
                        serving=threading.Thread(target=server.serve_forever,args=(.01,),daemon=True)
                        serving.start()
                        try:yield port
                        finally:
                            server.shutdown()
                            serving.join(2)
                finally:
                    ctl,send=os.pipe()
                    try:
                        with os.fdopen(send,'wb',0) as tx:d['sender'](tx,FIXTURE_KEY)
                        need(e.wait_for_drain(ctl,FIXTURE_KEY)==0,'driver exit')
                        need(not e._listener.is_alive() and e._closing and e._eof_sent and writer.closed,
                             'unclean driver exit')
                    finally:
                        os.close(ctl)
                        if child.poll() is None:
                            child.kill()
                            child.wait(timeout=2)
    need('HY41SLOT DRAIN ns=' in target.read_text(),'no driver drain')

def exchange(port,path,body,save):
    c=HTTPConnection('127.0.0.1',port,timeout=20)
    try:
        encoded=b'' if body is None else json.dumps(body,separators=(',',':')).encode('ascii')
        if body is None:c.request('GET',path)
        else:c.request('POST',path,encoded,{'Content-Type':'application/json'})
        r=c.getresponse()
        raw=r.read()
        save(dict(path=path,status=r.status,request_sha=hashlib.sha256(encoded).hexdigest(),
                  headers=r.getheaders(),wire_b64=base64.b64encode(raw).decode('ascii')))
        if r.status==200 and body and body.get('stream'):
            parts=[s[6:] for s in raw.splitlines() if s.startswith(b'data: ')]
            need(r.getheader('Content-Type','').startswith('text/event-stream') and
                 parts.count(b'[DONE]')==1 and parts[-1]==b'[DONE]','incomplete chat stream')
            return r.status,[json.loads(item) for item in parts[:-1]]
        return r.status,json.loads(raw)
    finally:c.close()

def payload(n,token,budget=12):
    return dict(prompt=[token]*n,drafts=False,prefix_cache='off',max_tokens=budget,return_token_ids=True)

def expected(q):
    token=q['prompt'][-1]
    if token in independent.STOPS:return []
    length=len(q['prompt'])
    result=[]
    for i in range(q['max_tokens']):
        token=(token+2+length+i)%110000
        result.append(token)
    return result

def run(d, out):
    e=d['E']
    width=e.width
    raw='/v1/completions'
    log=out/f'width-{width}.log'
    messages=[]
    def request(port,path,body=None):
        return exchange(port,path,body,messages.append)
    with endpoint(d,log) as port:
        status,root=request(port,'/')
        need(status==200 and root['private'] is True and root['active_slots']==width
             and root['prompt_tokens']==[2049,258048],'incompatible private discovery')
        status,health=request(port,'/health')
        need(status==200 and health['active_slots']==width and health['context']==CONTEXT
             and health['inflight']==0 and health['target_only'] is True,'wrong private health')
        base=payload(2049,13)
        invalid=[dict(base,**m) for m in (
            {'drafts':True},{'drafts':0},{'prefix_cache':'live'},{'cache_session':'x'},
            {'prompt':'unreviewed text'},{'prompt':[False]*2049},{'prompt':[1]*2048},
            {'prompt':[120832]*2049},{'prompt':[4]*258049},{'return_token_ids':False},
            {'max_tokens':13},{'max_tokens':True},{'temperature':True},{'top_p':0.99},
            {'min_p':1},{'model':'other'},{'n':True},{'stream':True},{'tool_retries':1},
            {'grammar':'x'},{'response_format':{'type':'json_object'}},{'max_completion_tokens':12},
            {'tools':[]},{'extra_body':{'structured_outputs':{}}},{'reasoning_effort':'high'})]
        invalid += [{k:v for k,v in base.items() if k!=field} for field in base]
        for q in invalid:
            status,_=request(port,raw,q)
            need(status==400,'accepted unsupported raw request')
        chat='/v1/chat/completions'
        qchat=dict(messages=[dict(role='system',content='Read every line of this code.'),
                             dict(role='user',content='print(43)\n'*700+'Find the last number.')],
                   max_tokens=24,prefix_cache='off',drafts=False,temperature=0,reasoning_effort='no_think')
        bad_chat=[dict(qchat,**m) for m in (
            {'messages':[dict(role='user',content='text',tool_calls=[])]},
            {'messages':[dict(role='user',content=['text'])]},
            {'messages':[dict(role='assistant',content='text')]},
            {'messages':[dict(role='user',content='short')]},
            {'reasoning_effort':'max'},{'tools':[]},{'response_format':{'type':'json_object'}},
            {'stream':True,'return_token_ids':True},{'stream':1},{'prompt':[1]*2049},
            {'messages':[]},{'cache_session':'x'},{'tool_choice':'auto'},{'top_k':3})]
        for q in bad_chat:
            need(request(port,chat,q)[0]==400,'accepted unsupported chat request')
        for path in (chat,'/v1/messages'):
            need(request(port,path,dict(messages=[dict(role='user',content='a')]))[0]==400,'accepted chat')
        need(e._next==independent.FIRST,'invalid request reached the native host')
        results=[]
        for n,budget in ((2049,24),(258048,12),(3497,512)):
            calls=[payload(n if n>10000 else n+j,77+j,budget) for j in range(width)]
            calls[0].update(model='hy41',temperature=0,top_p=1,min_p=0,n=1,stream=False,tool_retries=0)
            barrier=threading.Barrier(width)
            def synchronize(q):
                barrier.wait(timeout=5)
                return request(port,raw,q)
            with ThreadPoolExecutor(width) as pool:
                observed=list(pool.map(synchronize,calls))
            for q,(status,body) in zip(calls,observed,strict=True):
                ids=expected(q)
                need(status==200 and body['token_ids']==ids and
                     body['usage']['completion_tokens']==len(ids) and
                     body['usage']['prompt_tokens']==len(q['prompt']) and
                     body['choices'][0]['finish_reason']=='length','raw delivery mismatch')
                tm=body['timings']
                need(tm['rounds']==len(ids)-1 and tm['prefix_source']=='miss' and
                     tm['drafts_taken']==tm['drafts_offered']==tm['reused_tokens']==0,'wrong telemetry')
                results.append(dict(id=tm['native_request'],tokens=len(ids),prompt=len(q['prompt'])))
        for stop in independent.STOPS:
            status,body=request(port,raw,payload(2633,stop))
            need(status==200 and body['token_ids']==[] and body['choices'][0]['finish_reason']=='stop'
                 and not body['usage']['completion_tokens'] and not body['timings']['rounds'],'EOS accounting')
            results.append(dict(id=body['timings']['native_request'],tokens=0,prompt=2633))
        for effort in ('high','no_think'):
            q=dict(qchat,reasoning_effort=effort)
            prompt=d['T'].encode(d['C'].render(q['messages'],None,effort))
            ids=expected(dict(prompt=prompt,max_tokens=q['max_tokens']))
            status,chat_body=request(port,chat,dict(q,return_token_ids=True))
            need(status==200 and chat_body['token_ids']==ids and
                 chat_body['usage']['prompt_tokens']==len(prompt) and
                 chat_body['usage']['completion_tokens']==len(ids),'chat delivery mismatch')
            results.append(dict(id=chat_body['timings']['native_request'],tokens=len(ids),prompt=len(prompt)))
            status,parts=request(port,chat,dict(q,stream=True,stream_options={'include_usage':True}))
            need(status==200 and parts[-1]['usage']==chat_body['usage']
                 and len(set(p['id'] for p in parts))==1 and
                 parts[-2]['choices'][0]['finish_reason']==chat_body['choices'][0]['finish_reason'],
                 'SSE accounting')
            for key in ('content','reasoning_content'):
                actual=''.join(c['delta'].get(key,'') for p in parts for c in p['choices'])
                need(actual==chat_body['choices'][0]['message'].get(key,''),'chat SSE text mismatch')
            results.append(dict(id=parts[-2]['timings']['native_request'],tokens=len(ids),prompt=len(prompt)))
        need(sorted(int(r['id']) for r in results)==list(range(independent.FIRST,independent.FIRST+len(results)))
             and not e.waiting and not e._jobs and not e.gone.is_set(),'request lifecycle')
    stamps=log.read_text()
    steps=len(re.findall(rf'^HY41SLOT STEP epoch=\d+ count={width} ',stamps,re.M))
    need(steps>0,'never reached configured width in CPU loop')
    wire=log.with_suffix('.wire.jsonl')
    with wire.open('x') as out:
        for item in messages:print(json.dumps(item,allow_nan=False),file=out)
    return dict(width=width,requests=results,refused=len(invalid)+len(bad_chat)+2,common_steps=steps,
                wire_sha256=hashlib.sha256(wire.read_bytes()).hexdigest(),
                log_sha256=hashlib.sha256(log.read_bytes()).hexdigest())

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('label')
    parser.add_argument('--pack',type=Path)
    args=parser.parse_args()
    need(re.fullmatch('http-test-[a-z0-9-]+',args.label) and not os.getenv('GPUQ_JOB_ID')
         and not os.getenv('GPUQ_CARDS') and not os.getenv('HY41_HEAT'),'CPU folder and ordinary environment')
    out=SERVE/args.label
    out.mkdir(mode=0o700)
    home=args.pack or BASE
    # In source mode the adapter is built in memory and no real host is used.
    host=(home/'COMMIT').read_text().strip()
    source=make.changes(BASE,host)[str(RUNTIME/'hy41_serve.py')]
    if args.pack:
        need(home.parent==SERVE and home.name.startswith('sealed-'),'private archives only')
        need(source==(home/RUNTIME/'hy41_serve.py').read_text()
             and (home/RUNTIME/'independent.py').read_bytes()==(HERE/'independent.py').read_bytes(),
             'different sealed transport')
    payloads=[]
    for width in (2,4):payloads.append(run(api(width,source,home),out))
    report=dict(cpu_fixture=True,device_measurements=0,driver=DRIVER,results=payloads,
                transport=hashlib.sha256((HERE/'independent.py').read_bytes()).hexdigest(),
                adapter=hashlib.sha256(source.encode()).hexdigest())
    (out/'result.json').write_text(json.dumps(report,indent=2,sort_keys=True)+'\n')
    print('PASS CPU loopback',sum(len(r['requests']) for r in payloads),'responses',
          sum(r['refused'] for r in payloads),'refusals', [r['common_steps'] for r in payloads],'joint passes')

if __name__=='__main__':main()

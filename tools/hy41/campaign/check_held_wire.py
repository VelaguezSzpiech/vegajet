#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Test actual held-out transport through a memory-only HTTP adapter, no model or socket."""
import argparse
from copy import deepcopy
from email.message import Message
from io import BytesIO
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parent/'tasks'))
from common import BUCKET, canonical, localhost, require, write
from capture import ObservedSession
from transport_guard import CHAT, RAW, exchange
from workload import READ
from regrade import rejection


def run(route,path):
    port=4111 if route=='direct' else 4222
    probes=[]
    def invoke(reply,status=200,diagnostic=False,framing=None,*,metadata_only=False,empty=False):
        wire=canonical(reply)
        class Connection:
            def __init__(self,address,p,timeout):
                require(address=='127.0.0.1' and p==port and timeout>0,'wrong endpoint')
            def connect(self):self.sock=None
            def close(self):pass
            def request(self,verb,target,payload,headers):
                require(verb=='POST' and target==path,'wrong transport')
                probes.append((verb,target,status))
            def getresponse(self):
                body=BytesIO(wire)
                body.status=status
                body.length=len(wire)
                body.headers=Message()
                if framing!='missing-media':
                    body.headers['Content-Type']='text/plain' if framing=='wrong-media' else 'application/json'
                if framing=='duplicate-media':
                    body.headers['Content-Type']='application/json'
                body.headers['Content-Length']=str(len(wire)+(framing=='contradictory-length'))
                if framing=='duplicate-length':
                    body.headers['Content-Length']=str(len(wire))
                if framing=='chunked':
                    body.headers['Transfer-Encoding']='chunked'
                if framing in ('gzip','identity'):
                    body.headers['Content-Encoding']=framing
                if framing=='ticket':
                    body.headers['X-VJ-Template-Key']='synthetic-forbidden'
                return body
        prompt=[7]
        req=dict(messages=[dict(role='user',content='safe')],tools=[READ] if path==CHAT else [],
                 temperature=0,prefix_cache='off',drafts=True,max_tokens=3,reasoning_effort='no_think')
        deadline=time.monotonic()+2
        tags=[p+s for s in ('think','tool_calls','tool_call','arg_key','arg_value') for p in ('','/')]
        tok=SimpleNamespace(encode=lambda text:prompt,bytes={7:b'safe'},names={},raw=lambda t:b'safe',
                            special={f'<{s}:opensource>':100+i for i,s in enumerate(tags)})
        owner=SimpleNamespace(port=port,tok=tok,
                             chat=SimpleNamespace(render=lambda *args,**kwargs:'safe'),
                             client=SimpleNamespace(a=SimpleNamespace(route=route)),events=[],queries=[],samples=[])
        with patch.object(localhost.http.client,'HTTPConnection',Connection):
            if diagnostic:
                return exchange(port,path,deadline,req)
            endpoint=ObservedSession(owner,deadline)
            # Only positive metadata syntax controls opt out of token replay.
            if metadata_only:
                endpoint.normalize=lambda *args:dict(finish='stop',content='safe',calls=[],reason_tokens=0)
            try:
                result=endpoint.complete(req,prompt,deadline)
            except ValueError as exc:
                if not empty:
                    raise
                obs=owner.events[0]
                require(str(exc)=='inconsistent response or usage' and obs['received'] and
                        obs['error']=='ValueError','wrong empty-answer rejection')
                rejection(tok,req,[],'stop',obs['error'],obs['received'])
                return
            require(not empty,'empty answer received solve credit')
            return result
    denied=[]
    def reject(key,reply,status=200,framing=None,*,task_only=False):
        for diagnostic in ([False,True] if path==CHAT and not task_only else [False]):
            try:
                invoke(reply,status,diagnostic,framing)
            except RuntimeError as exc:
                require(str(exc)=='invalid held-out transport envelope','wrong transport boundary')
                denied.append(key+('-diagnostic' if diagnostic else '-task'))
            else:
                raise AssertionError('unsafe normalization '+key)
    choice=dict(index=0,finish_reason='stop')
    if path==CHAT:
        choice['message']=dict(role='assistant',content='safe')
    else:
        choice['text']='safe'
    valid=dict(id=('chatcmpl-' if path==CHAT else 'cmpl-')+'a'*32,created=1,model=localhost.MODEL,
               object='chat.completion' if path==CHAT else 'text_completion',choices=[choice],
               timings=dict(queue_ms=.1,prefix_source='miss',reused_tokens=0,prompt_ms=0,decode_ms=0.,
                            rounds=0,drafts_offered=0,drafts_taken=0),token_ids=[7],
               usage=dict(prompt_tokens=1,completion_tokens=1,total_tokens=2,
                          prompt_tokens_details=dict(cached_tokens=0)))
    if path==CHAT:
        valid['timings'].update(rendered_prompt_bytes=4,reasoning_history='strip',
                                prefill_ms=0,prompt_tok_per_s=0,decode_tok_per_s=0)
    require(invoke(valid)['finish']=='stop','clean held-out success rejected')
    empty=deepcopy(valid)
    empty['token_ids']=[]
    empty['usage'].update(completion_tokens=0,total_tokens=1)
    reject('empty-fabricated-text',empty)
    if path==CHAT:
        empty['choices'][0]['message']['content']=''
    else:
        empty['choices'][0]['text']=''
    invoke(empty,empty=True)
    reject('empty-prompt-length',dict(empty,usage=dict(empty['usage'],prompt_tokens=2,total_tokens=2)),
           task_only=True)
    if path==CHAT:
        reject('empty-reasoning-mode',dict(empty,timings=dict(empty['timings'],reasoning_history='preserve')),
               task_only=True)
        reject('empty-render-size',dict(empty,timings=dict(empty['timings'],rendered_prompt_bytes=5)),
               task_only=True)
    mutated=deepcopy(empty)
    mutated['choices'][0]['finish_reason']='length'
    reject('empty-length',mutated)
    reject('empty-work',dict(empty,timings=dict(empty['timings'],rounds=1)))
    measured=deepcopy(valid)
    measured['token_ids']=[7,7]
    measured['usage'].update(completion_tokens=2,total_tokens=3)
    measured['timings'].update(prompt_ms=4,decode_ms=2.,tokens_per_second=500.,
                               prompt_tokens_per_second=250.,rounds=2)
    if path==CHAT:
        measured['timings'].update(prefill_ms=4,prompt_tok_per_s=250.,decode_tok_per_s=500.)
        measured['choices'][0]['message']['content']='safesafe'
    else:
        measured['choices'][0]['text']='safesafe'
    require(invoke(measured)['finish']=='stop','clean measured control rejected')
    for key,bad in (('prefill_ms',5),('decode_tok_per_s',-1),('prompt_tok_per_s',False),
                    ('tokens_per_second','invalid'),('prompt_tokens_per_second',1.)):
        reject('altered-rate-'+key,dict(measured,timings=dict(measured['timings'],**{key:bad})))
        if key in measured['timings']:
            missing=deepcopy(measured)
            del missing['timings'][key]
            reject('missing-rate-'+key,missing)
    for i,ident in enumerate((' ', 'id\x00broken', ('cmpl-' if path==CHAT else 'chatcmpl-')+'a'*32)):
        reject('bad-response-id-'+str(i),dict(valid,id=ident))
    for fee in ('missing-media','wrong-media','duplicate-media','contradictory-length','duplicate-length',
                'chunked','ticket','gzip','identity'):
        reject(fee,valid,framing=fee)
    for key,options in (('template_tokens_reused',(True,'128',-1,128,0)),
                        ('reused_tokens',(False,0.,1)),('prefix_source',('live','ram')),
                        ('tool_retries',(False,0,1)),('retry_discarded_tokens',(-1,True)),
                        ('retry_prompt_tokens',(0,)),('retry_queue_ms',(0.,)),
                        ('wall_ms',(125.5,0)),('discarded',(7,0,False)),
                        ('queue_ms',(False,-1,'0')),('drafts_offered',(-1,)),('rounds',(0.,))):
        for i,value in enumerate(options):
            reject(key+'-'+str(i),dict(valid,timings=dict(valid['timings'],**{key:value})))
    for key in ('tool_calls','function_call','error','content'):
        reject('foreign-'+key,dict(valid,**{key:[]}))
    if path==CHAT:
        item=deepcopy(valid)
        item['choices'][0]['message']['function_call']={}
        reject('legacy',item)
        item=deepcopy(valid)
        item['choices'][0].update(finish_reason='tool_calls',message=dict(role='assistant',content=None,
            tool_calls=[dict(id='call_'+'a'*24,type='function',function=dict(name='x',arguments='{}'))]))
        invoke(item,metadata_only=True)
        for i,bad in enumerate(('{"v":[{"n":1e-400}]}',r'{"\u0076":{"n":2.0000000000000001}}',
                                '{"v":[9007199254740993.0]}',r'{"v":1,"\u0076":2}')):
            mutated=deepcopy(item)
            mutated['choices'][0]['message']['tool_calls'][0]['function']['arguments']=bad
            reject('invalid-nested-'+str(i),mutated)
        exact=deepcopy(item)
        exact['choices'][0]['message']['tool_calls'][0]['function']['arguments']='{"v":[{"n":0.1}]}'
        invoke(exact,metadata_only=True)
        for bad in ('1e-400','2.0000000000000001','-1e-400'):
            mutated=deepcopy(item)
            mutated['choices'][0]['message']['tool_calls'][0]['function']['arguments']='{"items":['+bad+']}'
            reject('rounded-inner-'+bad,mutated)
        item['choices'][0]['message']['tool_calls'][0]['id']='sensitive\x00suffix'
        reject('invalid-id',item)
    malformed=dict(error=dict(code=502,type='invalid_tool_output',message='invalid'))
    for fee in ('ticket','gzip','identity'):
        reject('invalid-rejection-'+fee,malformed,502,fee)
    reject('rejection-as-200',malformed)
    reject('rejection-as-503',malformed,503)
    reject('success-as-502',valid,502)
    try:
        invoke(malformed,502)
    except ValueError as exc:
        require(str(exc)=='invalid tool output','invalid rejection classification')
    else:raise AssertionError('expected rejection')
    for key in ('content','choices','tool_calls'):
        reject('conflicting-'+key,dict(malformed,**{key:[]}),502)
    reject('float-code',dict(error=dict(malformed['error'],code=502.0)),502)
    for k in ('cached','total'):
        bad=deepcopy(valid)
        if k=='cached':bad['usage']['prompt_tokens_details']['cached_tokens']=False
        else:bad['usage']['total_tokens']=2.0
        reject('wrong-'+k,bad)
    return dict(route=route,path=path,attempts=len(probes),rejected=denied)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument('--out',required=True,type=Path)
    target=p.parse_args().out
    require(target.resolve().is_relative_to((BUCKET/'tools').resolve()),'new CPU evidence file required')
    results=[run(route,path) for route in ('direct','router') for path in (RAW,CHAT)]
    proof=dict(status='PASS',scope='in-memory controlled HTTP only',device_access=False,promotion=False,
               attempted=sum(row['attempts'] for row in results),negative=sum(len(row['rejected']) for row in results))
    write(target,dict(proof,tests=results))
    print(json.dumps(proof))

#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""In-memory adverse T03 success, intentional decline and post-native receipt tests."""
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
sys.path.insert(0,str(Path(__file__).resolve().parent/'protocol'))
from workload import MODEL, CHAT, digest, tools
from run import Campaign, live, require
from canary import write
import http_probe
import run


def challenge(route,probe):
    chat=probe.path==CHAT
    replied=[]
    def exchange(data,media=('application/json',),status=200):
        class Connection:
            def __init__(self,*args,**kwargs):pass
            def close(self):pass
            def request(self,*args,**kwargs):pass
            def getresponse(self):
                raw=json.dumps(data).encode()
                result=BytesIO(raw)
                result.status=status
                result.headers=Message()
                result.headers['Content-Length']=str(len(raw))
                for kind in media:result.headers['Content-Type']=kind
                result.getheader=lambda name:'0' if route=='router' and name=='X-VJ-Router-Queue-Ms' else None
                return result
        observed=[]
        with patch.object(http_probe.http.client,'HTTPConnection',Connection):
            try:
                if status==400:
                    return http_probe.refuse(1,route,262144,probe.change(tool_retries=1),json.loads,observed)
                client=SimpleNamespace(end=time.monotonic()+300,a=SimpleNamespace(ctx=262144),
                                       server=SimpleNamespace(poll=lambda:None))
                return http_probe.request(client,route,1,probe,json.loads,time.monotonic(),observations=observed)[0]
            finally:
                require(len(observed)==1 and observed[0]['done']>=observed[0]['sent'],'unclosed response')
                replied.append(observed[0])
    errors=[]
    def reject(name,body,**kw):
        try:
            exchange(body,**kw)
        except ValueError:
            errors.append(name)
        else:
            raise AssertionError('accepted '+name)
    obj=dict(id='control',model=MODEL,token_ids=[7],timings=dict(queue_ms=0,first_token_ms=1))
    if chat:
        obj.update(object='chat.completion',created=1,
                   choices=[dict(index=0,finish_reason='stop',message=dict(role='assistant',content='safe'))],
                   usage=dict(total_tokens=2,prompt_tokens=1,completion_tokens=1,
                              prompt_tokens_details={'cached_tokens':0}))
    else:
        obj.update(type='message',role='assistant',content=[dict(type='text',text='safe')],
                   stop_reason='end_turn',stop_sequence=None,usage=dict(input_tokens=1,output_tokens=1))
    clean=exchange(obj)
    require(clean['finish']=='stop' and not clean['call_ids'],'unexpected clean no-call answer')
    for key in ('error','function_call','tool_calls','choices' if not chat else 'content'):
        reject('top-'+key,dict(obj,**{key:[]}))
    if chat:
        call=dict(type='function',id='call_'+'0'*24,function=dict(name='read',arguments='{}'))
        wrong=deepcopy(obj)
        wrong['choices'][0]['message']['function_call']=call['function']
        reject('legacy-none',wrong)
        item=deepcopy(obj)
        item['choices'][0].update(finish_reason='tool_calls',message=dict(role='assistant',content=None,
                                                                       tool_calls=[call]))
        require(exchange(item)['tool_count']==1,'missing valid tool')
        wrong=deepcopy(item)
        wrong['choices'][0]['message']['function_call']=call['function']
        reject('legacy-with-modern',wrong)
        wrong=deepcopy(item)
        wrong['choices'][0]['message']['tool_calls'][0]['function']['other']='action'
        reject('foreign-function',wrong)
    else:
        tool=dict(type='tool_use',id='call_'+'1'*24,name='read',input={})
        clean=dict(obj,content=[tool],stop_reason='tool_use')
        require(exchange(clean)['tool_count']==1,'missing valid Messages tool')
        reject('foreign-block',dict(clean,content=[dict(tool,function_call={})]))
        reject('wrong-finish',dict(clean,stop_reason='end_turn'))
        reject('wrong-sequence',dict(clean,content=[tool,*obj['content']]))
    err=dict(message='tool_retries must be 0, or 1 for a tool request',type='invalid_request_error')
    decline=dict(error=dict(err,code=400,param=None)) if chat else dict(type='error',error=err)
    require(exchange(decline,status=400)['decline_code']=='tool_retries_without_active_tools',
            'wrong decline treatment')
    for key,media in (('missing',()),('conflict',('application/json','text/html')),('html',('text/html',))):
        reject('decline-'+key,decline,status=400,media=media)
        require(replied[-1]['media_type']=='invalid','failed media classification')
    reject('wrong-reason',dict(decline,error=dict(decline['error'],message='unknown model')),status=400)
    return dict(route=route,path=probe.path,attempted=len(replied),rejected=errors)


def journal(root,kind,probe):
    root.mkdir(mode=0o700)
    a=SimpleNamespace(out=root,ctx=262144,seed=1229,fixture_arm='cpu')
    c=SimpleNamespace(a=a,log=root/'fixture',trace_count=0,report=dict(attempts=[],pairs=[]),
         cool=lambda:[43,46,90,0,time.monotonic_ns()],end=time.monotonic()+300,frozen_files={})
    c.bind=lambda *names:live.Client.bind(c,*names)
    c.log.touch()
    renderer=SimpleNamespace(stops=set(),text=SimpleNamespace(strict_json=json.loads),
                             plan=lambda p:dict(input='seed',prompt=16))
    actor=Campaign(c,renderer,None,offline=True)
    actor.ports={'direct':1}
    def batch(*args,observations,**kwargs):
        now=time.monotonic()
        row=dict(sent=now,done=time.monotonic(),route='direct',stream=kind=='stream',stream_id='private',
                 call_ids=['private'] if kind=='call' else [],status=200,
                 retry_tokens=0,lane=0,native=[dict(input={'sha256':'seed'})])
        observations.append(row)
        return [row],[None],.01
    def parity(*args):
        raise ValueError('injected parity error')
    with patch.multiple(run,batch=batch,associate=lambda *args:iter([{}]),trace_slice=lambda *args:'',
                        parse_traces=lambda *args,**kw:{'case':{}},commitments=lambda *args:[],parity=parity):
        actor.execute('first','direct',[probe])
        try:
            actor.execute('second','direct',[probe])
        except ValueError as e:
            require(str(e)==dict(stream='reused stream ID',call='duplicate tool ID across requests',
                                 parity='injected parity error')[kind],'unexpected post-native gate')
        else:
            raise AssertionError('post-native fault accepted')
    raw=(root/'failed-dispatch-0001.json').read_bytes()
    failure=json.loads(raw)
    require(b'private' not in raw and failure['phase']=='post-native' and failure['credit'] is False
            and len(failure['observations'])==1 and len(c.report['attempts'])==1,
            'lost or unsanitized post-native failure')
    return kind


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument('--out',required=True,type=Path)
    folder=p.parse_args().out
    require(folder.resolve().is_relative_to((live.ROOT/'cert-1229-1229/tools').resolve()),
            'use private CPU evidence folder')
    folder.mkdir(mode=0o700)
    probe=next(p for p in tools(32) if p.label=='none')
    proofs=[challenge(r,t) for r in ('direct','router') for t in (probe,probe.anthropic())]
    post=[journal(folder/k,k,probe) for k in ('call','stream','parity')]
    result=dict(scope='scripted in-memory HTTP responses',status='PASS',device_access=False,promotion=False,
                transport=sum(r['attempted'] for r in proofs),negative=sum(len(r['rejected']) for r in proofs),
                post_native=post,model_measurements=0)
    write(folder/'summary.json',dict(result,cases=proofs))
    print(json.dumps(result))

#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Replay CPU handler bytes and ledger independently of request arrival order."""
import base64
import copy
import hashlib
import json
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE),str(HERE.parents[1]/'campaign')]
import bind_http as h
import ledger
import slot_policy
from seal_transport import RUNTIME, SERVE, HOST, need, verified

errors=0
def reject(fn,*args):
    global errors
    try:fn(*args)
    except (ValueError,TypeError,KeyError,IndexError):
        errors+=1
    else:raise AssertionError('malformed response accepted')

def run(names, tok, chat, parser):
    width=names['width']
    root=SERVE/'http-test-6'
    evidence=root/f'width-{width}.log'
    verified(evidence,names['log_sha256'])
    wire=verified(evidence.with_suffix('.wire.jsonl'),names['wire_sha256'])
    expected={}
    requests=names['requests']
    for i,rec in enumerate(requests):
        if i<width*3:
            ids=[77+i%width]*rec['prompt']
            budget=rec['tokens']
        elif i<width*3+2:
            ids=[(120025,120000)[i-width*3]]*2633
            budget=12
        else:
            messages=[dict(role='system',content='Read every line of this code.'),
                      dict(role='user',content='print(43)\n'*700+'Find the last number.')]
            effort='high' if i<width*3+4 else 'no_think'
            ids=tok.encode(chat.render(messages,None,effort))
            budget=24
        expected[int(rec['id'])]=ledger.Request(ids,budget)
    records={}
    with evidence.open() as f:
        proof=ledger.read_ledger(f,expected,width,allow_fixture=True,
                                 on_trace=lambda k,v:records.update({k:v}))
    need(proof['cpu_fixture'] and proof['full_steps']==names['common_steps'] and
         len(records)==len(requests),'CPU stream progression')
    n=0
    for line in wire.splitlines():
        obj=json.loads(line)
        if obj['status']!=200 or obj['path']!='/v1/completions':continue
        body=json.loads(base64.b64decode(obj['wire_b64'],validate=True))
        key=h.identity(body)
        native=proof['requests'][str(key)]
        trace=records[key]
        text=lambda ids,reason:h.emitted(parser,tok,ids,reason)
        args=(native,trace,text,proof['ready_ns'],proof['drain_ns'])
        actual=h.bind_reply(body,*args)
        need(actual==len(body['token_ids']),'wrong visibility')
        n+=1
        for path,val in (
            (('id',),'cmpl-deadbeef'), (('object',),'chat.completion'), (('created',),True),
            (('choices',0,'index'),False), (('choices',0,'finish_reason'),'cancelled'),
            (('choices',0,'text'),'wire+'+body['choices'][0]['text']),
            (('token_ids',),body['token_ids']+[3]), (('usage','prompt_tokens'),float(native['prompt'])),
            (('usage','prompt_tokens_details','cached_tokens'),False), (('timings','queue_ms'),float('nan')),
            (('timings','first_token_ms'),-1.0), (('timings','drafts_taken'),1),
            (('timings','first_token_ms'),0.0),
            (('timings','prefix_source'),'ram'), (('timings','reused_tokens'),False),
            (('timings','native_request'),str(key+1)), (('timings','rounds'),native['rounds']+1),
            (('timings','decode_ms'),body['timings']['decode_ms']+.000001),
            (('timings','prompt_ms'),body['timings']['prompt_ms']+1)):
            data=copy.deepcopy(body)
            target=data
            for index in path[:-1]:target=target[index]
            target[path[-1]]=val
            reject(h.bind_reply,data,*args)
        reject(h.bind_reply,body,native,trace,text,native['accepted_ns']+1,proof['drain_ns'])
        reject(h.bind_reply,body,native,trace,text,proof['ready_ns'],native['end_ns']-1)
    need(n==width*3+2,'missing raw wire record')
    # CPU-only virtual client intervals. Keep the authentic native timeline.
    rows={}
    groups=[]
    for i in range(3):
        batch=[int(x['id']) for x in requests[i*width:(i+1)*width]]
        start=min(proof['requests'][str(k)]['accepted_ns'] for k in batch)
        end=max(proof['requests'][str(k)]['end_ns'] for k in batch)
        groups.append(dict(keys=batch,start_ns=start,end_ns=end,temperature=[50,62,111,0,start-420000000]))
        for key in batch:rows[key]=dict(start_ns=start,end_ns=end)
    partial={**proof,'requests':{str(k):proof['requests'][str(k)] for k in rows}}
    stats=h.overlaps(groups,rows,partial,width)
    for k,value in ((0,66),(1,75),(2,119),(3,1),(4,groups[0]['start_ns']-750000001),
                    (4,groups[0]['start_ns']+1)):
        changed=copy.deepcopy(groups)
        changed[0]['temperature'][k]=value
        reject(h.overlaps,changed,rows,partial,width)
    need(sum(q['common_passes'] for q in stats)==names['common_steps'],'incorrect cohort sum')
    for term in ('start_ns','end_ns','keys'):
        changed=copy.deepcopy(groups)
        changed[0][term]=[ledger.FIRST]*width if term=='keys' else 0
        reject(h.overlaps,changed,rows,partial,width)
    wrong=copy.deepcopy(partial)
    wrong['requests'][str(ledger.FIRST)]['full_width_steps']+=1
    reject(h.overlaps,groups,rows,wrong,width)
    reject(h.overlaps,groups,rows,proof,width)
    print('PASS CPU width',width,n,'raw response bodies,',names['common_steps'],'joint steps')

if __name__=='__main__':
    home=SERVE/'sealed-tag-a4'
    verified(home/'live.sha256',slot_policy.PIN)
    result=json.loads((SERVE/'http-test-6/result.json').read_text())
    need(result['cpu_fixture'] is True and result['device_measurements']==0 and
         result['transport']==slot_policy.SEALS[str(RUNTIME/'independent.py')] and
         result['adapter']==slot_policy.SEALS[str(RUNTIME/'hy41_serve.py')],'unexpected test fixture')
    sys.path.insert(0,str(home/RUNTIME))
    import hy41_text
    t=hy41_text.Tokenizer()
    for names in result['results']:run(names,t,hy41_text.Chat(tokenizer=t),hy41_text.Parser)
    print('PASS',errors,'corruptions rejected. No hardware.')

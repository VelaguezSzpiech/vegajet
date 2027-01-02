#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Pure CPU tests for the pinned private A4 handler. No live replay or socket."""
from copy import deepcopy
import hashlib
import json
import random

import bind_http as checks

NS = 10**9
BASE = checks.ledger.FIRST
ORIGIN = 1_798_000_000*NS
EPS = 100_000_000


def wire(value):
    raw = json.dumps(value,ensure_ascii=False).encode()
    return dict(status=200,version=11,content_type='application/json',length=len(raw),
                sha256=hashlib.sha256(raw).hexdigest(),raw=raw.decode())


def fixture(width):
    origin = ORIGIN
    up = 100*NS + NS//4
    first = BASE
    proof = dict(width=width,requests={},ready_ns=102*NS)
    rows = {}
    groups = []
    for group in range(2):
        t = (103+3*group)*NS
        keys = []
        for i in range(width):
            key = first+group*width+i
            keys.append(key)
            s = t+i*10**7
            end = s+900_000_000
            proof['requests'][str(key)] = dict(accepted_ns=s+2_000_000,first_sent_ns=s+400_000_000,
                                               end_ns=s+700_000_000)
            tm = dict(queue_ms=.555,native_request=str(key),reused_tokens=0,prompt_ms=190,
                      prefix_source='miss',rounds=11,drafts_offered=0,drafts_taken=0,
                      decode_ms=220.,first_token_ms=400.,tokens_per_second=50.,
                      prompt_tokens_per_second=10789.5)
            b = dict(id='cmpl-00000000000040008000'+str(key),object='text_completion',
                     created=(s+origin)//NS,model='hy4.1-flash',
                     choices=[dict(index=0,text='é',finish_reason='length')],
                     usage=dict(prompt_tokens=2050,completion_tokens=12,total_tokens=2062,
                                prompt_tokens_details=dict(cached_tokens=0)),
                     timings=tm,token_ids=[44]*12)
            rows[key] = dict(start_ns=s,end_ns=end,body=b,wire=wire(b))
        groups.append(dict(start_ns=t,end_ns=t+NS,keys=keys))
    def status(ns,model=False,prior=False):
        if model:
            obj = dict(object='list',data=[dict(id='hy4.1-flash',object='model',created=(origin+up)//NS,
                        owned_by='vegajet',context_length=262144,max_model_len=262144)])
        else:
            last = (dict(prompt_tokens=2050,completion_tokens=12,
                         **rows[first+width-1]['body']['timings']) if prior else {})
            obj = dict(status='ok',model='hy4.1-flash',context=262144,active_slots=width,
                       parked_slots=0,inflight=0,target_only=True,weights='stock',waiting=0,
                       temperature=[44,58,108,0,ns-5_000_000],last=last,up_seconds=(ns-up)//NS)
        return dict(path='/v1/models' if model else '/health',start_ns=ns,end_ns=ns+2_000_000,wire=wire(obj))
    report = dict(client_started_epoch_ns=origin+99*NS,client_started_ns=99*NS,
                  child_launch=dict(before_ns=100*NS),attempts=groups,
                  status_reads=[status(102_500_000_000),status(102_600_000_000,True),
                                status(102_700_000_000),status(105_500_000_000,prior=True)])
    return report,rows,proof


def feasible(rows,proof):
    """Independent elimination. Project each call onto its earliest possible writer finish."""
    previous = 0
    for key in sorted(rows):
        t = rows[key]
        x = proof['requests'][str(key)]
        s,e = t['start_ns'],t['end_ns']
        accept,sent = x['accepted_ns'],x['first_sent_ns']
        second = t['body']['created']*NS-ORIGIN
        tm = t['body']['timings']
        lo,hi = checks._queue_window(tm['queue_ms'])
        first = round(tm['first_token_ms']*10**6)
        a,b = first-5002,first+5002
        if previous>accept or lo>b+2*EPS:
            return False
        t0 = max(second,s-EPS,sent-EPS-b,previous-EPS-b,s+lo-EPS-b)
        if t0>min(second+NS,accept+EPS,e+EPS-a):
            return False
        done = max(previous,max(s,t0-EPS)+lo)
        if done>min(accept+hi,t0+b+EPS,e):
            return False
        previous = done
    return True


def compare_windows(width):
    initial = fixture(width)
    rng = random.Random(1229+width)
    stats = [0,0]
    for _ in range(2500):
        _,rows,proof = deepcopy(initial)
        key = rng.choice(list(rows))
        item = rows[key]
        request = proof['requests'][str(key)]
        s = item['start_ns']+rng.randint(-NS,0)
        item['start_ns'] = s
        lo,hi = s,request['accepted_ns']
        item['body']['created'] = (rng.randint(lo-EPS,hi+EPS)+ORIGIN)//NS
        timing = item['body']['timings']
        timing['queue_ms'] = round(rng.randint(0,hi-lo+200_000_000)/1e6,3)
        timing['first_token_ms'] = round(rng.randint(0,item['end_ns']-s)/1e6,2)
        try:
            checks.handler_clocks(rows,proof,ORIGIN)
            result = True
        except ValueError as ex:
            assert 'inconsistent private handler clocks' in str(ex)
            result = False
        assert result==feasible(rows,proof)
        stats[int(result)]+=1
    assert min(stats)>0
    return stats


def negatives(width):
    original=fixture(width)
    checks.handler_delivery(*original)
    failed=[]
    def reject(name,mutate):
        record=deepcopy(original)
        mutate(*record)
        try:
            checks.handler_delivery(*record)
        except ValueError:
            failed.append(name)
            return
        raise AssertionError('accepted '+name)
    def sub(field,value):
        def mutate(r,rows,p):
            item=rows[BASE]
            item['body']['timings'][field]=value
            item['wire']=wire(item['body'])
        return mutate
    for number in (float('nan'),float('inf'),-.001,-0.,.0009,100.,1000.):
        reject('queue-'+str(number),sub('queue_ms',number))
    for number in (5.,-0.,.0001,3000.,float('inf')):
        reject('first-'+str(number),sub('first_token_ms',number))
    def stale(r,rows,p):
        item=rows[BASE]
        item['body']['created']+=1
        item['wire']=wire(item['body'])
    reject('wrong creation',stale)
    def late(r,rows,p):
        # A writer may finish after its own ACCEPT but before the next
        # producer had any chance to submit. Do not equate send and ACCEPT.
        sub('queue_ms',10.)(r,rows,p)
    race=deepcopy(original)
    late(*race)
    checks.handler_delivery(*race)
    def boundary(r,rows,p):
        # Approximate isolated spans are feasible. The created second
        # leaves at most 900 ms (+100 ms epoch uncertainty) after start.
        item=rows[BASE]
        item['start_ns']-=NS
        sub('first_token_ms',1250.)(r,rows,p)
    reject('created first joint interval',boundary)
    def uuid(r,rows,p):
        item=rows[BASE]
        item['body']['id']='cmpl-'+'0'*32
        item['wire']=wire(item['body'])
    reject('UUID version',uuid)
    reject('declared length',lambda r,t,p:t[BASE]['wire'].update(length=True))
    reject('wire serialization',lambda r,t,p:t[BASE].update(wire=wire(dict(reversed(t[BASE]['body'].items())))))
    def get(index,change):
        def mutate(r,rows,p):
            item=r['status_reads'][index]
            data=json.loads(item['wire']['raw'])
            change(data)
            item['wire']=wire(data)
        return mutate
    reject('negative uptime',get(0,lambda x:x.update(up_seconds=-1)))
    reject('noninteger uptime',get(0,lambda x:x.update(up_seconds=2.)))
    reject('inconsistent uptime',get(-1,lambda x:x.update(up_seconds=8)))
    reject('foreign owner',get(1,lambda x:x['data'][0].update(owned_by='other')))
    reject('start before service',get(1,lambda x:x['data'][0].update(created=1)))
    reject('different context',get(1,lambda x:x['data'][0].update(context_length=131072)))
    reject('prelaunch completion',get(0,lambda x:x.update(last={'unexpected':True})))
    reject('foreign previous completion',get(-1,lambda x:x['last'].update(native_request=str(BASE+width))))
    reject('changed previous completion',get(-1,lambda x:x['last'].update(rounds=10)))
    reject('missing previous completion',get(-1,lambda x:x.update(last={})))
    def late_end(r,rows,p):
        p['requests'][str(BASE)]['end_ns']=rows[BASE+width-1]['end_ns']+1
    reject('impossible previous completion order',late_end)
    return failed


if __name__=='__main__':
    assert __debug__
    centers=[*range(5000),9_999_999,99_999_999,199_999_999,899_999_999,900_000_000]
    for micros in centers:
        value=micros/1000
        left,right=checks._queue_window(value)
        assert left>=0 and round(left/1e6,3)==round(right/1e6,3)==value
        assert (not left or round((left-1)/1e6,3)!=value) and round((right+1)/1e6,3)!=value
    print(json.dumps(dict(status='PASS',scope='CPU synthetic only',rounding_cases=len(centers),
          rejected={w:negatives(w) for w in (2,4)},elimination={w:compare_windows(w) for w in (2,4)})))

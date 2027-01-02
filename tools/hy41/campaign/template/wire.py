#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Challenge candidate cache admission inside the existing CPU loopback harness."""
import argparse
from contextlib import redirect_stdout
from copy import deepcopy
from dataclasses import replace
import http.client
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch
from replay import ARCHIVE, HERE, HY, ROOT, ContinuationCache, Principal, check, sha, strict_json
sys.path.insert(0,str(HERE.parent/'protocol'))
import offline
from http_probe import attached
from workload import PROFILES, Renderer, template
from canary import write

BASE='fb25f511e821be307d4d2616fb5333f8810968aec1eb9184001d7c594a729f19'
PATCH='e15e91cf66f8f6ba6212fd5444489d0fed91b3ed38f6a35e2dcf12a373d293cc'
TARGET='67596a89d39d7586bd0fd80d09faf930c60c583ef28c6df429d32ff3a59b987d'
INPUTS={
    HERE/'rolling.py':'4ae94b6d09c6add3f178fa99e53ee525be81f1f826af6b4843477311cbe786eb',
    HY/'hy41_text.py':'94a90d3c2d2e116fc8c1b55b82fea9e2225b0a23a16fc4d8a72a119ca819d644',
    HY/'chat_template.jinja':'11b12531403da5726b7e1f6003f479043b05999e6746d39af949cbcdfd715c35',
    ARCHIVE/'tokenizer.json':'2e3f3d22065c2be5765ce99ab2410411ae338b32ce809ea20dcdb61d00198e83',
}


def binding_receipt():
    check(all(sha(path)==digest for path,digest in INPUTS.items()),'cache or renderer changed')
    check(sha(ARCHIVE/'chat_template.jinja')==INPUTS[HY/'chat_template.jinja'],
          'different archived template')
    return {path.name:value for path,value in INPUTS.items()}


def prepare(folder):
    source=HY/'hy41_serve.py'
    delta=HERE/'handler.patch'
    check(sha(source)==BASE and sha(delta)==PATCH,'changed adapter or patch')
    dest=folder/'candidate.py'
    subprocess.run(['patch','--batch','--fuzz=0','--output',dest,source,delta],check=True,
                   stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL)
    check(sha(dest)==TARGET and sha(source)==BASE,'unexpected handler patch output')
    return dest


def challenge(output):
    principal_inputs=binding_receipt()
    candidate=prepare(output)
    renderer=Renderer(ARCHIVE)
    a=SimpleNamespace(out=output,ctx=262144, trace=1, overlay=False, reset=True, seconds=600,
         stage='fixture',pin='OFFLINE', route='both', widths=[1,2,4],blocks=1,budget=24,
         tool_budget=192, seed=1229, phase='template',offset=0,
         fixture_arm='synthetic@k4@spec8hsjkw@copy@fixture')
    # The fixture selects each private identity entirely server-side. No
    # address, bearer, HTTP body field or caller-selected name grants access.
    wrap=offline.handler
    absent=object()
    binding=absent
    unscoped=0
    def isolate(*args,**kwargs):
        class Bound(wrap(*args,**kwargs)):
            def __init__(self,*args,**kwargs):
                if binding is not absent:
                    self.trusted_template_partition=binding
                super().__init__(*args,**kwargs)
        return Bound
    results=[]
    private=[]
    with patch.object(offline,'handler',isolate),offline.fixture(a,renderer,candidate) as (client,ready):
        tracker=offline.Offline(client,renderer,offline.PROFILES,True)
        with attached(client,offline.PROFILES,renderer.text.strict_json) as port:
            tracker.ports=dict(direct=client.port,router=port)
            for route in tracker.ports:
                owners=[Principal() for _ in range(4)]
                caches=[ContinuationCache(renderer.tok,principal=o,max_entries=2,max_bytes=2**19)
                        for o in owners]
                proposals=[replace(template(1,case,24)[0],expected=[]) for case in range(4)]
                def ask(p,*,ticket=None,hit=None,stream=False):
                    q=replace(p.change(template_cache=True),hit=hit) if hit is not None else p
                    record,tokens=tracker.execute('retained' if hit else 'uncached',route,[q],
                                                  keys=[ticket],stream=stream)
                    row,=record['rows']
                    expected=renderer.plan(q)
                    check(row['native'][0]['input']==expected and
                          row.get('task_ok') is True,'wrong committed request or answer')
                    if q.payload.get('template_cache'):
                        check(type(row.get('timings',{}).get('template_tokens_reused')) is int,
                              'cache request lacks a reuse observation')
                    if tokens[0] is not None:
                        private.append(tokens[0])
                    return tokens[0],row.get('timings',{}).get('template_tokens_reused',0)
                tickets=[]
                for owner,cache,p in zip(owners,caches,proposals,strict=True):
                    binding=(cache,owner)
                    ask(p)
                    key,count=ask(p,hit=False)
                    check(key and count==0,'unexpected first hit')
                    tickets.append(key)
                check(len(set(tickets))==len(tickets),'private ticket collision')
                for i,(owner,cache,p,key) in enumerate(zip(owners,caches,proposals,tickets,strict=True)):
                    old=cache.entries[key]
                    history=deepcopy(p.payload['messages'])
                    history.extend([dict(role='assistant',content='safe'),
                                    dict(role='user',content='Continue independently.')])
                    more=p.change(messages=history)
                    j=(i+1)%4
                    binding=(caches[j],owners[j])
                    unused,reused=ask(more,ticket=key,hit=False)
                    check(unused!=key and not reused and cache.entries[key] is old,
                          'borrowed bearer read or mutated another history')
                    binding=(cache,owner)
                    def reject():
                        body=dict(more.payload,template_cache=True,max_tokens=a.ctx)
                        if route=='router':
                            body['vegajet_profile']=PROFILES[a.ctx]
                        conn=http.client.HTTPConnection('127.0.0.1',tracker.ports[route],timeout=5)
                        before=client.engine.count
                        entries=tuple(cache.entries.items())
                        try:
                            conn.request('POST',p.path,json.dumps(body),
                                   {'X-VJ-Template-Key':key,'Content-Type':'application/json','Connection':'close'})
                            with conn.getresponse() as response:
                                check(response.status==400 and not response.getheader('X-VJ-Template-Key'),
                                      'over-context continuation not rejected')
                                detail=strict_json(response.read())
                                check(detail['error']['type']=='invalid_request_error','unexpected refusal')
                        finally:
                            conn.close()
                        check(client.engine.count==before and tuple(cache.entries.items())==entries,
                              'rejection changed tenant history or reached the engine')
                    def state():
                        return [(tuple(c.entries.items()),c.usage()) for c in caches]
                    for unavailable in (absent,None,(cache,owners[j])):
                        before_scope=state()
                        binding=unavailable
                        returned,used=ask(more.change(template_cache=True),ticket=key)
                        check(returned is None and used==0 and state()==before_scope,
                              'unscoped request obtained a ticket or reused a prefix')
                        reject()
                        check(state()==before_scope,'unscoped decline altered private cache')
                        unscoped+=1
                    binding=(cache,owner)
                    reject()
                    ask(more)
                    returned,reused=ask(more,ticket=key,hit=True,stream=True)
                    check(returned==key and reused==len(old.packed)//4 and reused>old.system_count,
                          'completed history did not hit exactly')
                    branch=deepcopy(more.payload['messages'])
                    branch[1]['content']='A new test branch.'
                    changed=more.change(messages=branch)
                    ask(changed)
                    _,used=ask(changed,ticket=key,hit=True)
                    check(used==old.system_count,'branch reused conversation history')
                    results.append(dict(route=route,actor=i,prior_history_ids=reused,branch_ids=used))
        check(tracker.final_check(client.log.read_text())==client.trace_count==client.engine.count,
              'missing scripted native evidence')
        check(all(p['exact'] for p in client.report['pairs']) and len(client.report['pairs'])>=24,
              'missing prompt or raw-ID counterfactual')
        check(all(key.encode() not in path.read_bytes() for path in output.glob('*.json')
                  for key in private),'bearer appeared in receipt')
        check(binding_receipt()==principal_inputs and sha(candidate)==TARGET,'changed execution source')
        return dict(status='PASS',scope='CPU scripted handler and attached router only',
                    promotion=False,device_access=False,model_measurements=0,
                    patch=PATCH,candidate=TARGET,committed_replies=client.trace_count,
                    source_sha256=principal_inputs,unscoped_misses=unscoped,unscoped_declines=unscoped,
                    parity_checks=len(client.report['pairs']),over_context_rejections=len(results),
                    transfer_misses=len(results),history_hits=results)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument('--out',type=Path,required=True)
    target=parser.parse_args().out
    check(target.resolve().is_relative_to((ROOT/'tools').resolve()),'private fixture directory required')
    target.mkdir(mode=0o700)
    with (target/'fixture.log').open('x') as out,redirect_stdout(out):
        result=challenge(target)
    write(target/'summary.json',result)
    print(json.dumps({k:v for k,v in result.items() if k!='history_hits'}))

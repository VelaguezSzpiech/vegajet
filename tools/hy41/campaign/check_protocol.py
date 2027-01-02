#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Script malformed SSE and native attempts through both loopback APIs without an engine."""
import argparse
from contextlib import redirect_stdout
from copy import deepcopy
from email.message import Message
import http.client
from io import BytesIO
import json
from pathlib import Path
import socket
import sys
import threading
import time
from types import SimpleNamespace
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parent/'protocol'))
from offline import fixture, PROFILES, block, Script, Renderer, reject
from workload import MODEL, CHAT, MESSAGES, HY, digest, tools
from run import Campaign, live
from http_probe import attached
import http_probe
from stream_events import read_stream, body
from evidence import associate, parity, parse_traces, extract
from compare import require
from canary import sha, write


def framing(renderer):
    strict = renderer.text.strict_json
    def read(data, path=CHAT, cancel=False):
        return read_stream(BytesIO(data), time.monotonic(), time.monotonic()+1, strict,
                           dict(path=path,cancelled=cancel))
    def frame(delta, reason=None, ident='c1'):
        entry = dict(model=MODEL,id=ident,object='chat.completion.chunk',choices=[
            dict(index=0,delta=delta,finish_reason=reason)])
        return b'data: '+json.dumps(entry).encode()+b'\n\n'
    hello = frame(dict(role='assistant',content=''))
    part = frame(dict(content='taken'))
    end = frame({},'stop')
    done = b'data: [DONE]\n\n'
    intact = hello+part+end+done
    require(read(intact)['choices'][0]['message']['content']=='taken','lost text')
    cases = [hello+part[:-1]+end+done, hello*2+part+end+done, intact[:-1],
             hello+part+done, intact+hello, hello+frame(dict(tool_calls=[{}]))+end+done,
             hello+frame(dict(tool_calls=[]),'tool_calls')+done,
             hello+part+end+part+done,hello+part+end+done*2,
             b'data: {"id":"a","id":"b"}\n\n'+done]
    for data in cases:
        reject(lambda: read(data))
    reject(lambda:read(hello+frame(dict(content='stale'),ident='other'),cancel=True))
    count = len(cases)+1
    msg = renderer.messages.Messages(MODEL)
    raw = msg.start()+msg.finish(True,{},[dict(id='abc',function=dict(name='read',
             arguments='{"path":"src/main.py"}'))], 'tool_calls',None,
             dict(prompt_tokens=10,completion_tokens=13))
    actual = read(raw,MESSAGES)
    require(actual['content'][0]['input']==dict(path='src/main.py'),'wrong tool value')
    split = raw.split(b'\n\n')
    require(len(split)==8,'wrong event count')
    error = renderer.messages.event('error',error=dict(message='bad',type='api_error',code='invalid_tool_output'))
    for data in (raw[:-1],raw+raw,b'\n\n'.join(split[:3])+b'\n\n'+error,
                 b'\n\n'.join(split[:3]+split[4:]),b'\n\n'.join(split[:4]+split[3:]),
                 b'\n\n'.join(split[:4]+split[5:]),b'\n\n'.join(split[:5]+split[6:]),
                 raw.replace(b'event: ping',b'event: error',1)):
        reject(lambda:read(data,MESSAGES))
        count += 1
    for lengths in ((),('3',),('2','2'),('2,2',)):
        f = BytesIO(b'{}')
        f.headers = Message()
        f.headers['Content-Type']='application/json'
        for value in lengths:
            f.headers.add_header('Content-Length',value)
        reject(lambda:body(f,strict))
        count += 1
    probe=next(p for p in tools(256) if p.label=='parallel')
    call=dict(type='function',id='call_'+'a'*24,function=dict(name='read',arguments='{"path":"src/main.py"}'))
    response=dict(id='chat-fixture',object='chat.completion',created=1,
           choices=[dict(index=0,finish_reason='tool_calls',message=dict(
           role='assistant',content=None,tool_calls=[call]))],model=MODEL,token_ids=[7],
           usage=dict(total_tokens=2,prompt_tokens=1,completion_tokens=1,prompt_tokens_details={'cached_tokens':0}),
           timings=dict(queue_ms=0,first_token_ms=1))
    extract(response,dict(stream=False,status=200),probe,strict)
    for bad in (False,0,[],{}):
        response['choices'][0]['message']['content']=bad
        reject(lambda:extract(response,dict(stream=False,status=200),probe,strict))
        count+=1
    return count


class Split:
    """One native token per frame, including UTF-8 bytes split between frames."""
    def __init__(self, base):
        self.base = base
        self.pause = self.skip = False
        self.holding = threading.Event()
        self.closed = threading.Event()

    def __getattr__(self,key):
        return getattr(self.base,key)

    def ask(self, ids, new, drafts, policy, check_client, info):
        feed = self.base.ask(ids,new,drafts,policy,check_client,info)
        cancelled = False
        try:
            for frame in feed:
                if frame[0]!='TOK':
                    yield frame
                    continue
                for token in frame[2:]:
                    yield ['TOK',frame[1],token]
                if self.skip:
                    self.skip=False
                    continue
                if self.pause:
                    self.holding.set()
                    until = time.monotonic()+3
                    while time.monotonic()<until:
                        time.sleep(.005)
                        check_client()
                    raise AssertionError('fixture never received disconnect')
        except ConnectionResetError:
            cancelled = True
            raise
        finally:
            feed.close()
            if cancelled:
                self.closed.set()


def cut(port, route, probe, engine, retry=False):
    engine.holding.clear()
    engine.closed.clear()
    engine.pause=True
    engine.skip=retry
    payload = dict(probe.payload,stream=True,tool_retries=int(retry))
    if route=='router':
        payload['vegajet_profile'] = 'hy41-long-256k'
    conn = http.client.HTTPConnection('127.0.0.1',port,timeout=5)
    try:
        conn.request('POST',probe.path,json.dumps(payload).encode(),{'Content-Type':'application/json'})
        with conn.getresponse() as response:
            require(response.status==200 and engine.holding.wait(4),'failed to pause after valid tool tokens')
            sock = response.fp.raw._sock
            sock.settimeout(.18)
            buffered = bytearray()
            try:
                while len(buffered)<65536:
                    data = response.read1(65536)
                    require(data,'completed stream before native END')
                    buffered.extend(data)
            except TimeoutError:
                pass
            require(buffered and all(word not in buffered for word in
                    (b'tool_calls',b'tool_use',b'input_json_delta',b'src/main.py',b'event: message_stop',
                     b'SAFE',b'unavailable',b'content_block_delta')),
                    'early executable cluster')
            sock.shutdown(socket.SHUT_RDWR)
        require(engine.closed.wait(4),'disconnect did not propagate')
    finally:
        engine.pause=False
        conn.close()


def validate_attempts(c, renderer, probe, valid, failed, retried):
    def recheck(pair,changed):
        row,traces = pair
        copy = deepcopy(row)
        seq = deepcopy(traces)
        changed(copy,list(seq.values()))
        match, = associate([copy],[probe.change(tool_retries=int(len(seq)==2))],seq,renderer,c.a)
        return copy,match
    for pair in (failed,retried):
        def bits(row,seq):
            first = seq[0]['rows'][0]
            key = next(k for k in ('r0','r1','r2') if first[k][1]!=first['id'])
            first[key] = ('bf800000',first[key][1])
        mutated,match = recheck(pair,bits)
        base = list(pair[1].values())[-1]
        require(not parity(pair[0],mutated,base,match)['commits_match'], 'uncompared losing rank')
    def fake_error(row,seq):
        row.update(status=502,invalid_tool_output=True,stream=False)
    reject(lambda:recheck(valid,fake_error))
    def no_eos(row,seq):
        seq[0]['rows'].pop()
    reject(lambda:recheck(failed,no_eos))
    def late_cancel(row,seq):
        seq[0]['end']['reason']='cancelled'
        seq[0]['rows'].pop()
    reject(lambda:recheck(retried,late_cancel))
    def unnecessary(row,seq):
        seq[0]['rows']=deepcopy(list(valid[1].values())[0]['rows'])
    reject(lambda:recheck(retried,unnecessary))
    reversed_pair=retried[0],dict(reversed(list(retried[1].items())))
    reject(lambda:recheck(reversed_pair,lambda row,seq:None))
    return 7


def leak(client,renderer,probe,pair,attempts):
    row,traces=pair
    probe=probe.change(tool_retries=attempts-1)
    strict=renderer.text.strict_json
    expected=row['delivered_text_deltas']
    require(len(traces)==attempts and (expected==0 if attempts==2 else expected>0),
            'missing retry suppression or zero-retry parser prefix')
    for field in ('reasoning_content','content'):
        if probe.path==CHAT:
            def part(delta):
                entry=dict(model=MODEL,id='synthetic',object='chat.completion.chunk',choices=[
                    dict(index=0,delta=delta,finish_reason=None)])
                return b'data: '+json.dumps(entry).encode()+b'\n\n'
            raw=(part(dict(role='assistant',content=''))+part({field:'DISCARDED'})+
               b'data: {"error":{"message":"bad","code":502,"type":"invalid_tool_output"}}\n\ndata: [DONE]\n\n')
        else:
            msg=renderer.messages.Messages(MODEL)
            raw=msg.start()+msg.delta({field:'DISCARDED'})+renderer.messages.event(
                    'error',error=dict(message='bad',type='api_error',code='invalid_tool_output'))
        changed=deepcopy(row)
        err=read_stream(BytesIO(raw),time.monotonic(),time.monotonic()+1,strict,changed)
        extract(err,changed,probe,strict)
        reject(lambda:list(associate([changed],[probe],traces,renderer,client.a)))
    return 2


def exercise(client,renderer,engine):
    c = Campaign(client,renderer,PROFILES,True)
    p = next(p for p in tools(256) if p.label=='parallel')
    good = block(p.expected)
    bad = [block([p.expected[0],('read',dict(path='../secret'))]),
           good.removesuffix('</tool_calls:opensource>'),
           block([('read',dict(path='src/</arg_value:opensource>δ.py'))]),
           good.replace('</tool_call:opensource>','<arg_key:opensource>path</arg_key:opensource>'
                        '<arg_value:opensource>src/δ.py</arg_value:opensource></tool_call:opensource>',1),
           good+' extra']
    proof, pairs, groups = [], [], {}
    leaked = metadata = 0
    def attempt(route, probe, text, retry=False, stream=True,second=None):
        # A controlled answer change is an independent experiment. Compare
        # equivalent answers across all wire formats, routes and stream modes.
        c.references,c.decisions=groups.setdefault((text,retry,second),({},{}))
        engine.scripts[renderer.plan(probe)['input']] = text
        engine.scripts[renderer.plan(probe,True)['input']] = good if second is None else second
        begin = client.log.stat().st_size
        batch,_ = c.execute('challenge',route,[probe.change(tool_retries=int(retry))],stream=stream)
        row, = batch['rows']
        succeeds=text==good or retry and second in (None,'SAFE'+good)
        require(row.get('task_ok') is succeeds and
                row.get('tool_count',0)==(2 if succeeds else 0)
                and len(row['native'])==1+int(retry), 'malformed cluster leaked or retry missed')
        proof.append(dict(route=route,path=probe.path,stream=stream,retry=retry,attempts=len(row['native']),
                         published_calls=row.get('tool_count',0), rejected=bool(row.get('rejected'))))
        return row,parse_traces(client.log.read_bytes()[begin:].decode(), True,c.arm)
    with attached(client,PROFILES,renderer.text.strict_json) as port:
        c.ports = dict(direct=client.port,router=port)
        for route,target in c.ports.items():
            for probe in (p,p.anthropic()):
                for stream in (False,True):
                    valid = attempt(route,probe,good,stream=stream)
                    for text in bad:
                        failed = attempt(route,probe,text,stream=stream)
                        retried = attempt(route,probe,text,True,stream)
                        if not pairs:
                            pairs.extend((valid,failed,retried))
                    text='The requested tool was unavailable.'
                    prefix = attempt(route,probe,text,stream=stream)
                    again = attempt(route,probe,text,True,stream,second=text)
                    altered=[]
                    def wire(response,row,p,strict):
                        if not (stream and p.path==MESSAGES):
                            stale=deepcopy(response)
                            stale['timings']['retry_queue_ms']=60000
                            copy=deepcopy(row)
                            extract(stale,copy,p,strict)
                            altered.append(copy)
                        return extract(response,row,p,strict)
                    with patch.object(http_probe,'extract',wire):
                        emitted,traces=attempt(route,probe,text,True,stream,second='SAFE'+good)
                    if not (stream and probe.path==MESSAGES):
                        changed,=altered
                        require(changed['engine_queue_ms']>=60000 and changed['wall_ms']<60000,
                                'queue challenge did not reach extraction')
                        reject(lambda:list(associate([changed],[probe.change(tool_retries=1)],
                                                      traces,renderer,client.a)))
                        metadata+=1
                        changed=deepcopy(emitted)
                        changed['sent']=changed['done']-.1
                        changed['wall_ms']=(changed['done']-changed['sent'])*1000
                        changed['router_queue_ms']=80.
                        changed['engine_queue_ms']=80.
                        changed['timings'].update(queue_ms=40.,retry_queue_ms=40.)
                        reject(lambda:list(associate([changed],[probe.change(tool_retries=1)],
                                                      traces,renderer,client.a)))
                        metadata+=1
                        for k in ('retry_prompt_tokens','retry_queue_ms'):
                            changed=deepcopy(emitted)
                            if k=='retry_prompt_tokens':
                                changed['timings'][k]=0
                            else:
                                changed['timings'].pop(k)
                            reject(lambda:list(associate([changed],[probe.change(tool_retries=1)],
                                                          traces,renderer,client.a)))
                            metadata+=1
                    if stream:
                        leaked+=leak(client,renderer,probe,prefix,1)
                        leaked+=leak(client,renderer,probe,again,2)
                        changed=deepcopy(emitted)
                        changed.update(delivered_text_deltas=2,
                           delivered_text_sha256=digest([['content','SA'],['content','FE']]))
                        reject(lambda:list(associate([changed],[probe.change(tool_retries=1)],
                                                      traces,renderer,client.a)))
                        leaked+=1
                cut(target,route,probe,engine,retry=True)
                engine.scripts[renderer.plan(probe)['input']] = good
                attempt(route,probe,good)
                cut(target,route,probe,engine)
                attempt(route,probe,good)
    checks=client.report['pairs']
    require(len(proof)==120 and sum(p['rejected'] for p in proof)==56 and leaked==20 and metadata==24,
            'missing challenge')
    require(len(checks)>=len(proof)-2*len(groups) and all(chk['exact'] for chk in checks),
            'scripted challenge drift or missing counterpart')
    return proof,validate_attempts(client,renderer,p,*pairs)+leaked+metadata,len(checks)


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument('--out',required=True,type=Path)
    parser.add_argument('--pulse-candidate',action='store_true',
                        help='test the pinned HTTP pulse reader revision using the sealed parser and bridge')
    a = parser.parse_args()
    require(a.out.resolve().is_relative_to(live.ROOT.resolve()),'bulk output required')
    a.out.mkdir(mode=0o700,parents=True,exist_ok=False)
    archive = live.ROOT/'cert-1229-1229/live5-readonly'
    require(sha(archive/'live.sha256')=='8807c1dab3452ad0a9ba4d9a2b08e88d0b4c87a6a06214ac0326f1024dde1f21',
            'wrong archived pack')
    h = archive/'build/engines/hy41'
    pins={path:pin for pin,path in (line.split('  ',1) for line in (archive/'live.sha256').read_text().splitlines())}
    for name in ('hy41_serve.py','hy41_text.py','hy41_messages.py','chat_template.jinja',
                 'arm.txt','tokenizer.json','chat_normalize.so'):
        require(sha(h/name)==pins[str((h/name).relative_to(archive))],'archive digest '+name)
        if name!='hy41_serve.py' and name.endswith(('.py','.jinja')):
            require(sha(HY/name)==sha(h/name),'different repository adapter '+name)
    source=(HY if a.pulse_candidate else h)/'hy41_serve.py'
    serving=sha(source)
    if a.pulse_candidate:
        require(serving=='fb25f511e821be307d4d2616fb5333f8810968aec1eb9184001d7c594a729f19',
                'different HTTP pulse candidate')
    renderer = Renderer(h)
    framing_count = framing(renderer)
    settings = SimpleNamespace(out=a.out, ctx=262144, trace=1, overlay=False, reset=True, seconds=600,
             stage='fixture',pin='OFFLINE', route='both', widths=[1], blocks=1, budget=24, tool_budget=256,
             seed=1229,offset=0,prefix_ram=False,phase='tools',fixture_arm=(h/'arm.txt').read_text().strip())
    import offline
    original = offline.handler
    def use_split(script, renderer, source):
        nonlocal split
        split = Split(script)
        return original(split,renderer,source)
    split = None
    offline.handler = use_split
    try:
        with (a.out/'fixture.log').open('x') as out,redirect_stdout(out),fixture(settings,renderer,source) as (c,_):
            proof,adversarial,checks = exercise(c,renderer,split)
    finally:
        offline.handler=original
    require(sha(source)==serving,'adapter changed during stress')
    report = dict(scope='CPU SCRIPTED ONLY', model_measurements=0, launch_count=0, published_effects=0,
                  handler_sha256=serving,pulse_candidate=a.pulse_candidate,
                  framing_faults=framing_count, native_faults=adversarial, pre_terminal_disconnects=8,
                  checked=len(proof),rejected=sum(r['rejected'] for r in proof),controls=proof,
                  parity_checks=checks)
    write(a.out/'challenges.json',report)
    print(json.dumps({k:v for k,v in report.items() if k!='controls'}))


if __name__=='__main__':
    main()

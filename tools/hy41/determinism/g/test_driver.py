#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""In-memory campaign Client fixture. Never contact an endpoint."""
from copy import deepcopy
from pathlib import Path
import tempfile
import time
import sys
from types import SimpleNamespace
from unittest.mock import patch
from contextlib import redirect_stdout
from io import StringIO

import driver
from audit import legacy_hash
from turns import prepare
from compare import require


def simulated_bytes(n):
    # Mirror the C++ replay.cpp fixture. Only raw rings and screens differ
    # between ranks, costing three frames instead of a deduplicated frame.
    frames=30+12*(8+int(n>2048))
    return 4*n+driver.image_bytes(n,8)//3+24*(64*512+36*n)+frames


def fixture(turn,index,detail,arm,images,change=False):
    key=f'ask-{index:012x}'
    ident=turn.identity()
    n=len(turn.ids)
    label=ident['cache']
    k=turn.expect
    source='session-ram' if k else 'miss'
    lines=[]
    if label=='multi':
        lines.append(f'GSESSION LOAD case={key} cut={k} source={source} bytes={driver.image_bytes(k,8)} us=30')
        if k:
            scope=turn.q['cache_group' if k==1024 else 'cache_session']
            target=(scope,turn.ids[:k])
            images.append(images.pop(images.index(target)))
    lines.append(f"HY41V2 BEGIN case={key} input={ident['input']} prompt={n} context=262144 budget=8 "
                 f"kv=8 drafts={int(turn.q['drafts'])} reused={k} source={source} cache={label} reset=1 detail={detail}")
    if label=='multi':
        for cut in (1024 if turn.shared else 0,(n-1)//128*128):
            if cut<=k:
                continue
            kind='group' if cut==1024 else 'private'
            scope=turn.q['cache_group' if kind=='group' else 'cache_session']
            images.append((scope,turn.ids[:cut]))
            if len(images)>8:
                images.pop(0)
            used=sum(simulated_bytes(len(ids)) for _,ids in images)
            lines.append(f'GSESSION SAVE case={key} cut={cut} kind={kind} kept=1 bytes={driver.image_bytes(cut,8)} '
                         f'us=9 entries={len(images)} resident={used}')
    for j in range(-1,8):
        event='READER' if j<0 else 'ROW'
        bits='3f800001' if change else '3f800000'
        lines.append(f'HY41V2 {event} case={key} at={n+max(0,j)} id=42 r0=40000000:42 r1={bits}:40322 r2=3f800000:80577')
    if detail:
        for phase in (['reader','verify'] if n>2048 else ['reader']):
            for c in range(3):
                meta=f'case={key} phase={phase} rank={c} at={n-1}'
                content=' '.join(k+'='+'0'*16 for k in ('data','raw','key','screen'))
                for layer in range(42):
                    lines.append(f'HY41V2 TILE {meta} layer={layer} {content}')
                if n>2048:
                    sel=[*range(511),(n-1)//4]
                    for offset in range(0,512,32):
                        ids=','.join(map(str,sel[offset:offset+32]))
                        lines.append(f'HY41V2 SELECT {meta} layer=41 offset={offset} ids={ids}')
    lines.append(f'HY41V2 END case={key} count=8 reason=length offered=0 taken=0')
    lines.extend([f'ROWS entry 0 {arm} case {key}: 7 new tokens in 7 passes, 0 drafts offered (0 spoiled on purpose), 0 taken, 2011.0 us per token',
        f'MEASURED SPEC entry 0 {arm} case {key}: 7 tokens in 7 rounds, 2011.0 us per token = 497.3 tok/s; accepted 0.000 of 0.000 drafts a round; rounds with 1/2/3/4 rows: 7 0 0 0; with 0/1/2/3 accepted: 7 0 0 0',
        f'MEASURED SKIP entry 0 {arm} case {key}: draft steps with 1/2/3 slots computed: 0 0 0',
        f'MEASURED COPY entry 0 {arm} case {key}: 0 of 7 rounds without a draft step, 0 of 0 copied tokens right'])
    rows=driver.read_g_trace('\n'.join(lines)+'\n')[key]['rows'][int(n<=2048):]
    lines.append(f'BITS entry 0 case {key}: {len(rows)*3} best logits, hash {legacy_hash(rows)}')
    reply=dict(choices=[driver.replay_choice(turn,[42]*8,'length')],token_ids=[42]*8,
               timings=dict(prefix_source=source,reused_tokens=k,drafts_offered=0,drafts_taken=0,rounds=7),
               usage=dict(prompt_tokens=n,completion_tokens=8,total_tokens=n+8,
                          prompt_tokens_details=dict(cached_tokens=k)))
    return '\n'.join(lines)+'\n',reply


class Client:
    def __init__(self,out,seq,detail,inject,build):
        self.a=SimpleNamespace(ctx=262144,reset=True,trace=1+int(detail),overlay=False,out=out)
        self.report=dict(attempts=[],pairs=[])
        self.trace_count=0
        self.end=time.monotonic()+3600
        self.log=out/'server.log'
        self.log.write_text('GSESSION READY slots=8 mib=768 context=262144\n')
        self.seq=seq
        self.index=0
        self.inject=inject
        self.frozen={}
        self.arm=(build/'arm.txt').read_text().strip()
        self.frozen_copy={}
        self.frozen_files={}
        self.images=[]

    def bind(self,*names):
        for name in names:
            require(name not in self.frozen_files and name==f'turn-{len(self.frozen)-1:03}.json',
                    'duplicate or misordered turn file')
            self.frozen_files[name]=driver.sha(self.a.out/name)

    def remember(self,name,case):
        require(name not in self.frozen and name==self.report['attempts'][-1]['native_case'],
                'wrong trace recorded or duplicate callback')
        self.frozen[name]=deepcopy(case)

    def request(self,path,payload=None):
        if path=='/health':
            return dict(g_session_mib=768,g_session_slots=8,context=262144,weights='stock',active_slots=1)
        turn=self.seq[self.index]
        require(path=='/v1/chat/completions' and payload==turn.q,'unexpected request')
        body,response=fixture(turn,self.index,self.a.trace-1,self.arm,self.images,
                              self.inject=='drift' and self.index==3)
        if self.inject=='occupancy':
            body=body.replace('entries=2','entries=1')
        if self.inject=='size':
            body=body.replace('resident=136295676','resident=136295677')
        if self.inject=='tool':
            choice=response['choices'][0]
            choice['finish_reason']='tool_calls'
            choice['message']['tool_calls']=[dict(id='call_'+'e'*24,type='function',
                function=dict(name='read',arguments='{}'))]
        if self.inject=='text':
            response['choices'][0]['message']['content']='detached'
        if self.inject=='counter':
            body=body.replace('0 of 0 copied','1 of 1 copied')
        if self.inject=='save-order' and 'GSESSION SAVE' in body:
            lines=body.splitlines(True)
            body=''.join(x for x in lines if not x.startswith('GSESSION SAVE'))+''.join(
                    x for x in lines if x.startswith('GSESSION SAVE'))
        if self.inject=='load-order' and 'GSESSION LOAD' in body:
            lines=body.splitlines(True)
            lines[0],lines[1]=lines[1],lines[0]
            body=''.join(lines)
        if self.inject=='cut':
            body=body.replace('cut=1024','cut=1023')
        if self.inject=='provenance':
            body=body.replace('source=session-ram','source=ram')
        if self.inject=='id' and self.index==1:
            response['token_ids'][0]=43
        with self.log.open('a') as f:
            f.write(body)
        self.index+=1
        return response

    def cool(self):
        return [50,65,112,0,time.monotonic_ns()]


def main(project,build):
    for section,reverse,detail,inject in [('all',False,False,''),('paired',True,False,''),
            ('probe',False,True,''),('multi',True,True,''),('probe',False,False,'drift'),
            ('probe',False,False,'cut'),('probe',False,False,'provenance'),('probe',False,False,'id'),
            *[('probe',False,False,x) for x in ('tool','text','counter','load-order','save-order',
                                                 'occupancy','size')]]:
        seq=prepare(project,build,section,False,reverse)
        with tempfile.TemporaryDirectory() as d:
            client=Client(Path(d),seq,detail,inject,build)
            try:
                with patch.object(driver,'prepare',return_value=seq),redirect_stdout(StringIO()):
                    driver.run_turns(client,project,build,section,False,reverse)
            except ValueError:
                if not inject:
                    raise
                if inject=='drift':
                    require(client.report['g_verdict']=='HOLD_DRIFT','undetected rank drift')
                continue
            require(client.frozen==driver.read_g_trace(client.log.read_text()),'missing or changed capture')
            require(len(client.frozen_files)==len(seq) and client.frozen_files==
                    {p.name:driver.sha(p) for p in Path(d).glob('turn-*.json')},'incorrect evidence files')
            require(not inject and len(client.report['attempts'])==len(seq),'failed to reject mutation')
    print('PASS G runner all, reverse, probe, both trace levels, 11 corruptions including tools, counters, MRU and order')


if __name__=='__main__':
    main(*[Path(p).resolve() for p in sys.argv[1:]])

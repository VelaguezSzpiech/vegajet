#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Controlled interrupt phases and proposal-source attribution with an in-memory launcher."""
import json
from pathlib import Path
import signal
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch, Mock
import live
from live import Client, PACK, BUILD, require, sha, proposals

def cancellation(root,phase):
    with tempfile.TemporaryDirectory(dir=root) as work:
        out=Path(work)
        a=SimpleNamespace(out=out,ctx=1048576,stage='raw8',trace=1,overlay=False,seconds=350,
                          pin=sha(PACK/'live.sha256'),reset=True,prefix_ram=False)
        c=Client(a)
        # Only the launcher is mocked. Preserve current submission chronology
        # and both immutable checks even in the interrupt-at-spawn fixtures.
        (out/'ready.frame').write_text(f'49 66 114 0 {c.started_ns-5_000_000}\n')
        live.write(out/'prequeue.json',dict(mode='managed',result='preflight_passed',
                    blocked_by=[],jobs=[],queue_clear_cards=[0,1,2],requested=[0,1,2],
                    grants_ownership=False))
        a.admission_hashes={k:sha(out/k) for k in ('ready.frame','prequeue.json')}
        handlers={}
        child=Mock()
        clean=[]
        def registered(n,fun):
            prev=handlers.get(n,signal.SIG_DFL)
            handlers[n]=fun
            return prev
        def alarm(seconds):
            if seconds and phase=='before':handlers[signal.SIGTERM](signal.SIGTERM,None)
        def spawn(*args,**kwargs):
            if phase=='spawn':handlers[signal.SIGINT](signal.SIGINT,None)
            return child
        def after_spawn():
            require(c.server is child,'unowned launcher at ready')
            if phase=='ready':handlers[signal.SIGHUP](signal.SIGHUP,None)
        def finish():
            require(c.server is child,'cleanup has no launcher handle')
            clean.append(1)
            if phase=='cleanup':handlers[signal.SIGTERM](signal.SIGTERM,None)
        def validate(*args):
            c.report['status']='OBSERVATION_ONLY'
        def publish(path,data):
            if path.name=='.pending.json':
                if phase=='disk-error':raise OSError('injected disk error')
                if phase=='serialize':handlers[signal.SIGTERM](signal.SIGTERM,None)
            live_write(path,data)
        live_write=live.write
        c.finish=finish
        c.ready=after_spawn
        with patch.object(live,'write',publish),\
                patch.object(live.signal,'signal',registered),patch.object(live.signal,'alarm',alarm),\
                patch.object(live.subprocess,'Popen',side_effect=spawn) as started,\
                patch.object(live.attest,'validate',validate):
            try:
                with c.opened():
                    require(phase in ('cleanup','request','control','serialize','disk-error'),'unexpected request')
                    if phase=='request':handlers[signal.SIGALRM](signal.SIGALRM,None)
            except InterruptedError:
                require(phase in ('before','spawn','ready','request'),'unhandled cleanup interruption')
            except OSError:
                require(phase=='disk-error','unexpected publication failure')
            require(len(clean)==started.call_count==int(phase!='before'),'launcher escaped on '+phase)
            require(all(h==signal.SIG_DFL for h in handlers.values()),'handlers not restored')
        if phase=='disk-error':
            require(not (out/'live.json').exists(),'published a partial file')
            return
        r=json.loads((out/'live.json').read_text())
        require(r['status']==('OBSERVATION_ONLY' if phase=='control' else 'INCOMPLETE'),
                'incorrect interrupted verdict')

def test_counts():
    arm=(BUILD/'arm.txt').read_text().strip()
    t=dict(begin=dict(drafts=1,prompt=80,budget=64),end=dict(count=64,offered=47,taken=47))
    tm=dict(rounds=16,drafts_offered=47,drafts_taken=47)
    line='HY41V2 END case=abc count=64 reason=length offered=47 taken=47\n'
    line+=f'ROWS entry 0 {arm} case abc: 63 new tokens in 16 passes, 47 drafts offered (0 spoiled on purpose), 47 taken, 2011.0 us per token\n'
    line+=f'MEASURED SPEC entry 0 {arm} case abc: 63 tokens in 16 rounds, 2011.0 us per token = 497.3 tok/s; accepted 2.938 of 2.938 drafts a round; rounds with 1/2/3/4 rows: 0 0 1 15; with 0/1/2/3 accepted: 0 0 1 15\n'
    line+='MEASURED DRAFT entry 0 case abc: 1 steps, us min 1200, 10% 1200, median 1200, 90% 1200, max 1200\n'
    line+='MEASURED DRAFT long step entry 0 case abc position 80: 1200 us, host work beside it until 300, cards seen done at 1100 1100 1200\n'
    line+=f'MEASURED SKIP entry 0 {arm} case abc: draft steps with 1/2/3 slots computed: 0 0 1\n'
    line+=f'MEASURED COPY entry 0 {arm} case abc: 15 of 16 rounds without a draft step, 44 of 44 copied tokens right\n'
    valid=proposals.parse(line)['abc']
    def check(counter,stats=tm):
        return proposals.validate(t,stats,counter,arm,neural_required=True)
    require(check(valid)['model_taken']==3,'wrong neural total')
    faults=[(dict(valid,copy_rounds=16),tm),(dict(valid,copy_rounds=16,copy_taken=47,copy_offered=47),tm),
            (dict(valid,copy_rounds=14),tm),(dict(valid,copy_taken=45),tm),
            (dict(valid,copy_taken=43),tm),(dict(valid,copy_offered=48),tm),
            (dict(valid,arm='foreign'),tm),(valid,dict(tm,rounds=False)),(valid,dict(tm,rounds=15)),
            (dict(valid,steps=0,slots=[0,0,0]),tm),(dict(valid,steps=1,slots=[0,0,0]),tm),
            (dict(valid,steps=1,slots=[0,1,0]),tm),(dict(valid,steps=2,slots=[0,0,2]),tm)]
    for counter,stats in faults:
        try:check(counter,stats)
        except ValueError:continue
        raise AssertionError('credited invalid speculative counters')
    skip=next(s for s in line.splitlines(True) if s.startswith('MEASURED SKIP '))
    for fault in (line+line,line.replace('abc:','other:'),line.split('\n',1)[1],
            line.replace(skip,''),line.replace(skip,skip*2),line.replace(skip,skip.replace('abc:','other:')),
            line.replace(skip,skip+'HY41 shutdown abc requested\n'),
            line.replace('accepted 2.938','accepted 0.000'),line.replace('of 2.938','of 2.937')):
        try:proposals.parse(fault)
        except ValueError:continue
        raise AssertionError('unbound or repeated proposal record')
    client=SimpleNamespace(end=live.time.monotonic()+2,log=Mock(),frozen_copy={})
    client.log.read_bytes.side_effect=[line.encode()[:-5],line.encode()]
    proposals.capture(client,'abc',t)
    require(client.frozen_copy=={'abc':valid},'split-line read was not retried')
    for changed in (line.replace('44 of 44','47 of 47'),line.replace(skip,skip.replace('0 0 1','0 0 0')),
                    line.replace('44 of 44','47 of 47').replace('15 of 16','16 of 16')):
        require(proposals.parse(changed)!=client.frozen_copy,'mutated receipt matched old digest')
    print('PASS 7 signal windows, disk error, 22 counter/identity faults, delayed line, 3 late changes')

if __name__=='__main__':
    for phase in ('before','spawn','ready','request','cleanup','control','serialize','disk-error'):
        cancellation(Path(sys.argv[1]),phase)
    test_counts()

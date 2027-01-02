#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Challenge the common admission path with no socket, device or queue access."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import sys
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).absolute().parent))
import live,transcript as tr,crosscheck

def main(root):
    path=root/'raw/boot1511/channels5-a/replay'
    assert live.sha(path/'live.sha256')==tr.REPLAY_PIN
    a=SimpleNamespace(stage='prefix',ctx=262144,reset=True,trace=2,prefix_ram=True,process=None,
                       pin=tr.REPLAY_PIN,overlay=False,out=root,seconds=500)
    rejected=0
    def deny(fn,*args):
        nonlocal rejected
        try:fn(*args)
        except ValueError:
            rejected+=1
            return
        raise AssertionError('scope accepted')
    def enter(c):
        with c.opened():raise AssertionError('launch attempted')
    before=root/'prefix6l1'
    _,old=crosscheck.load(before)
    original=live.drain.strict_json((before/'live.json').read_bytes())
    with patch.object(live,'PACK',path),patch.object(live,'BUILD',path/'build/engines/hy41'),\
         patch.object(live,'choose_port',return_value=54321),\
         patch.object(live.subprocess,'Popen',side_effect=AssertionError('unexpected command')),\
         patch.object(live.http.client,'HTTPConnection',side_effect=AssertionError('unexpected network')):
        c=live.Client(a)
        c.report.update(launch=dict(host=tr.REPLAY_HOST),expected_turns=5,require_pairs=True)
        for k,v in (('stage','protocol'),('stage','coding'),('trace',1),('trace',2.0),
                    ('overlay',True),('prefix_ram',False),('reset',0),('ctx',1048576),
                    ('process','cold-2633-0'),('hy41_decode','control'),('g_replay',True)):
            bad=deepcopy(a)
            setattr(bad,k,v)
            for fn in (live.initialize,live.preflight,live.Client):deny(fn,bad)
            c.a=bad
            deny(enter,c)
            deny(c.request,'/health')
            c.a=a
        c.report['expected_turns']=4
        deny(enter,c)
        c.report['expected_turns']=5
        c.prefix_admit('/health',None,200,None)
        c.prefix_admit('/v1/models',None,200,None)
        deny(c.request,'/v1/completions')
        deny(c.request,'/health',None,400)
        for i,case in enumerate(live.series(a)):
            other=tr.prefix_series()[(i+1)%5]
            deny(c.turn,other)
            deny(c.request,'/v1/completions',case.request())
            deny(c.prefix_admit,'/v1/completions',other.request(),200,i)
            deny(c.prefix_admit,'/v1/chat/completions',case.request(),200,i)
            deny(c.prefix_admit,'/v1/completions',dict(case.request(),drafts=0),200,i)
            deny(c.prefix_admit,'/v1/completions',dict(case.request(),stream=True),200,i)
            c.prefix_admit('/v1/completions',case.request(),200,i)
            deny(c.prefix_admit,'/v1/completions',case.request(),200,i)
            s=deepcopy(original['attempts'][i])
            if i>=3:
                deny(tr.prefix_record,i,s,old[i])
                s['timings'].update(prefix_source='ram' if i==3 else 'snapshot',reused_tokens=2560)
            # Structural fixtures only. No simulated arithmetic is graded.
            t=old[i if i<3 else 0]
            tr.prefix_record(i,s,t)
            deny(tr.prefix_record,i,dict(s,label='other'),t)
            deny(tr.prefix_record,i,s,dict(t,tiles={}))
            c.report['attempts'].append(s)
        deny(c.turn,tr.prefix_series()[0])
        deny(c.prefix_admit,'/v1/completions',case.request(),200,5)
        deny(enter,c)
    print('PASS 5 scoped controls and',rejected,'negative controls, CPU only')
if __name__=='__main__':
    if not __debug__:raise SystemExit('assertions required')
    main(Path(sys.argv[1]))

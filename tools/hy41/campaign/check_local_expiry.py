#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Cold-deadline exposure before the first POST and after an authored tool turn."""
import argparse
import json
from pathlib import Path
import sys
import time
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parent/'tasks'))
import offline
from common import BUCKET, require, strict_json, write, selections
from collect import Collector
from measurements import ObservedRenderer
from capture import records


def challenge(folder,completed):
    plain_s,plain_ns=time.monotonic,time.monotonic_ns
    tick=0
    calls=0
    original=ObservedRenderer.render
    run=Collector.trials
    target=next((i,case) for i,case,slot in selections('T02',3,'stock',cold=True) if case.kind=='tool')
    args=offline.options(folder,'T02',count=1,cold=True,start=target[0])
    def trials(self,prepare):
        self.client.started=plain_s()-590
        return run(self,prepare)
    def render(self,*args,**kwargs):
        nonlocal tick,calls
        result=original(self,*args,**kwargs)
        calls+=1
        if calls==completed+1:
            tick=11
        return result
    with patch.object(time,'monotonic',lambda:plain_s()+tick),\
         patch.object(time,'monotonic_ns',lambda:plain_ns()+tick*10**9),\
         patch.object(Collector,'trials',trials),patch.object(ObservedRenderer,'render',render):
        try:
            offline.execute(args)
        except RuntimeError as error:
            require(str(error)=='pre-dispatch terminal failure retained, no grade credit',
                    'failed outside explicit terminal path: '+str(error))
        else:
            raise AssertionError('local timeout produced a normal collection')
    terminal=strict_json((folder/f'terminal-{target[0]}.json').read_bytes())
    summary=terminal['summary']
    local=terminal['undispatched']
    row=terminal['trial']
    require(calls==completed+1 and not summary['quality_eligible'] and not summary['grade_credit'] and
            summary['native_requests']==completed and summary['reason']=='local-before-dispatch' and
            local['dispatched'] is False and local['error']=='TimeoutError' and
            local['deadline']<=local['begin_ns']/1e9 and not local['received'] and
            row['status']=='timeout' and row['calls']==completed and not row['solved'] and
            row['wall_s']>=601 and len(terminal['proof']['sessions'])==completed and
            len(row.get('observations',[]))==completed,'lost terminal evidence or phantom dispatch')
    log=(folder/'server.log').read_text()
    genuine=list(records(log,(offline.BUILD/'arm.txt').read_text().strip()))
    require(len(genuine)==completed and
            all(r['event_sha256']==s['event_sha256']
                for r,s in zip(genuine,row.get('observations',[]),strict=True)) and
            not (folder/'tasks.jsonl').read_bytes(),'previous tool or submitted count drift')
    return dict(scripted_native_requests=completed,unsubmitted=1,grade_credit=False)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--previous',required=True,type=int,choices=(0,1))
    a=p.parse_args()
    require(a.out.resolve().is_relative_to((BUCKET/'tools').resolve()) and not a.out.exists(),
            'private new CPU control path required')
    details=challenge(a.out,a.previous)
    report=dict(status='PASS',scope='scripted CPU turns with synthetic 590s startup and 11s render',
                device_access=False,model_measurements=0,**details)
    write(a.out/'summary.json',report)
    print(json.dumps(report))

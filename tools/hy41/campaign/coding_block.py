#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Frozen raw versus k=4 draft control. One serial ABA or BAB block per lease."""
from array import array
import json
import math
from pathlib import Path
import random
import sys
from types import SimpleNamespace
import live
from live import Case,require,sha
import deep_inputs
import proposals

# The roles of the active controls are unchanged. Only the RAS reader and
# the outer manifest differ from the historical 6n package.
RAW_R='0bce1171b63ce2ac4fe5dde56b0a45199650e2bd5be3ceab15af8814e263abcf'

BUDGET=512
LENGTHS=(8192,65536,200000,258048,520192)
CORPUS=('coding','edit','json','repeat')
SEEDS=(1229,3509,34019,9487,56081)
VERSION='hy41-raw-k4-brackets-v1'

def series(stage,n):
    # The seed and orientation are assigned before looking at any output.
    rng=random.Random(VERSION+'|'+stage+'|'+str(n))
    ids=list(SEEDS)
    order=['ABA','BAB','ABA','BAB','ABA']
    rng.shuffle(ids)
    rng.shuffle(order)
    return list(zip(ids,order,strict=True))

def turns(stage,n,block):
    require(stage in CORPUS and n in LENGTHS and 0<=block<len(SEEDS),'bad bracket index')
    seed,order=series(stage,n)[block]
    tok,chat=deep_inputs.tokenizer()
    prompt=tuple(deep_inputs.continuation(tok,chat,n,seed,stage))
    require(len(prompt)==n,'wrong rendered input length')
    warm=list(live.series(SimpleNamespace(stage='dfly')))
    require(len(warm)==3 and all(len(t.prompt)==80 and t.budget==64 and t.cache=='off' for t in warm)
            and [t.drafts for t in warm]==[False,True,False],'incorrect warm-up configuration')
    measured=[Case('control512',f'{stage}-{n}-{block}-{i}-{arm}',prompt,arm=='B','off',BUDGET)
              for i,arm in enumerate(order)]
    return dict(version=VERSION,stage=stage,n=n,seed=seed,block=block,order=order,
                warmups=len(warm),budget=BUDGET,primary='decode_seconds_per_visible_commit',
                secondary='request_seconds',targets='stock',credit=False,
                schedule=series(stage,n)),warm+measured

def main():
    parser=live.options(CORPUS)
    parser.add_argument('--live',action='store_true')
    parser.add_argument('--length',type=int,choices=LENGTHS,required=True)
    parser.add_argument('--block',type=int,choices=range(len(SEEDS)),required=True)
    a=parser.parse_args()
    require(a.pin==RAW_R==sha(live.PACK/'live.sha256') and a.reset and
            not a.overlay and not a.prefix_ram and a.trace==1 and not a.process,
            'only split stock exact controls allowed')
    require(a.ctx in (262144,1048576) and a.length+BUDGET<=a.ctx,'unsupported context')
    a.sources=[Path(__file__).resolve(),live.HERE/'postboot.py',live.HERE/'deep_inputs.py',
               live.BUILD/'hy41_text.py',live.BUILD/'tokenizer.json',live.BUILD/'chat_template.jinja',
               live.BUILD/'arm.txt']
    pins=[sha(x) for x in a.sources]
    design,cases=turns(a.stage,a.length,a.block)
    design['cases']=[c.identity() for c in cases]
    minimum=math.ceil(360+3*(a.length/110+BUDGET/30+4))
    print(json.dumps(dict(**design,minimum=minimum,offline=not a.live),sort_keys=True),flush=True)
    if not a.live:return 0
    require(minimum<=a.seconds<=21600,'allow complete reads, pauses and cleanup')
    client=live.initialize(a)
    report=client.report
    report.update(expected_turns=len(cases),require_pairs=True,bracket=design)
    with (a.out/'prompt.u32').open('xb') as f:array('I',cases[-1].prompt).tofile(f)
    require(sys.byteorder=='little' and sha(a.out/'prompt.u32')==design['cases'][-1]['sha256'],
            'unable to reproduce frozen prompt bytes')
    client.bind('prompt.u32')
    require([sha(x) for x in a.sources]==pins,'changed corpus or runtime')
    with client.opened():
        for i,c in enumerate(cases):
            s=client.turn(c)
            if i==1:
                require(s['timings']['drafts_taken']>0,'unwarmed proposal path')
                proposals.dfly_path(c.prompt,s['ids'],client.frozen_copy[s['native_case']])
            if i==2:
                require(len(report['pairs'])==2 and all(p['diagnostic_match'] for p in report['pairs']),
                        'non-repeatable warm-up')
    if report['status']!='COLLECTED':return 1
    require(len(report['pairs'])==4 and all(p['diagnostic_match'] for p in report['pairs']),
            'failed order comparison')
    return 0

if __name__=='__main__':sys.exit(main())

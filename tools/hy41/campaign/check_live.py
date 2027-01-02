#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Replay prior diagnostic observations into the live HTTP integrity checks, offline."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import time
import sys
from live import Client, Case, boundary, clean_health, require

def check(root,n,mode,corruption=False):
    prior=root/f'r{n}{mode}'
    r=json.loads((prior/'result.json').read_text())
    lines=(prior/'server.log').read_text().splitlines(True)
    cut=1+next(i for i,s in enumerate(lines) if s.startswith('MEASURED COPY '))
    with tempfile.TemporaryDirectory(dir=root) as work:
        a=SimpleNamespace(out=Path(work),ctx=262144,stage='replay',overlay=False,trace=2,reset=(mode=='b'),pin='',seconds=360)
        c=Client(a)
        def cool():
            h=dict(status='ok',model='hy4.1-flash',context=a.ctx,active_slots=1,
                   weights='stock',temperature=[52,60,114,0,time.monotonic_ns()])
            return clean_health(h,a)
        c.cool=cool
        for i,s in enumerate(r['samples']):
            turn=Case(str(n),s['label'],boundary(n))
            require(s['input']==turn.identity()['input'],'incompatible record')
            c.log.write_text(''.join(lines if i else lines[:cut]))
            ids=list(s['ids'])
            if corruption:ids[1]+=1
            resp=dict(token_ids=ids,usage=s['usage'],timings=s['timings'],choices=[dict(finish_reason='length')])
            c.request=lambda *args:resp
            c.turn(turn)
        pair,=c.report['pairs']
        require(pair['commits_match']==(mode=='b') and pair['diagnostic_match']==(mode=='b'),'incorrect parity')
        require(json.loads(json.dumps(pair['first_difference']))==r['pairs'][0]['first_difference'],'drift mismatch')

def main(root):
    for n in (2633,3497):
        for mode in 'ab':
            check(root,n,mode)
            try:check(root,n,mode,True)
            except ValueError as e:require(str(e)=='wire/native mismatch',str(e))
            else:raise AssertionError('accepted wrong ID')
    print('PASS 4 measured replay pairs, 4 deliberate wrong response rejections')

if __name__=='__main__':main(Path(sys.argv[1]))

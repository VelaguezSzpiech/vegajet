#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Validate and split a completed T1 survey. Same per-layer bytes for control and popularity placement.

Held-out documents never enter placement(). Replay starts each document with
an empty cache. Context is a cache-capacity scenario, not long-prompt routing.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import shutil
import subprocess
from ram_replay import calibration, placement, sizes

PHASES = ('time','text','fit-code','fit-prose','test-code','test-prose')
CONTEXTS = (0,100000,1048576)
MODEL = 'ds41_iq1m_tp3'


def check(value,message):
    if not value:
        raise ValueError(message)


def split(root,out,weights):
    segments = (root/'segments').read_text().splitlines()
    check(len(segments)==6,'missing segment')
    domains, counts = {}, Counter()
    with (root/'all.trace').open() as f:
        step = 0
        for name,line in zip(PHASES,segments):
            tag,first,n = line.split()
            n = int(n)
            check(tag==name and int(first)==step and 8<=n<=4096,'bad segment')
            base = step
            step += n
            if name=='time':
                timed = n
                continue  # no route trace for timing; counts still collected
            dest = out/name
            dest.mkdir()
            if name=='text':
                check(n==timed and n==len((root/'ids').read_text().split()),'wrong capture length')
                for file in ('ids','ffn.f32','logits.f32','hc.f32','delta.f32'):
                    if file not in ('hc.f32','delta.f32') or (root/file).exists():
                        shutil.copyfile(root/file,dest/file)
            routes, used = [], Counter()
            with (dest/'trace').open('x') as trace:
                for pos in range(n):
                    token = []
                    for l in range(40):
                        row = list(map(int,f.readline().split()))
                        ids = row[2:]
                        check(row[:2]==[base+pos,l] and len(ids)==len(set(ids))==6 and
                              all((l,e) in weights for e in ids), f'{name} malformed step {pos} layer {l}')
                        print(pos,l,*ids,file=trace)
                        used.update((l,e) for e in ids)
                        token.append(ids)
                    routes.append(token)
            domains[name] = routes
            counts.update(used)
            with (dest/'counts').open('x') as saved:
                for k in weights:
                    print(*k,used[k],file=saved)
        check(not f.read(),'trailing routes')
    # The untraced phase must account for exactly the missing rows in counters.
    full = calibration([root/'counts'],weights)
    for l in range(40):
        remaining = [full[l,e]-counts[l,e] for e in range(384)]
        check(min(remaining)>=0 and max(remaining)<=timed and sum(remaining)==timed*6,'bad counts')
    return domains


def prepare(root,out,allocation,control):
    weights = {(l,e):b for l,b in enumerate(sizes(allocation)) for e in range(384)}
    before = [[] for _ in range(40)]
    with control.open() as f:
        for (l,e),b in weights.items():
            row = list(map(int,f.readline().split()))
            check(row in ([l,e,b,0],[l,e,b,1]),'bad placement')
            if row[-1]:
                before[l].append(e)
        check(not f.read() and all(len(row)==275 for row in before),'need h275 control')
    out.mkdir()
    domains = split(root,out,weights)
    fit = calibration([out/d/'counts' for d in ('fit-code','fit-prose')],weights)
    after = []
    with (out/'use.place').open('x') as f:
        for l in range(40):
            layer = {(l,e):weights[l,e] for e in range(384)}
            hot = placement(layer,fit,len(before[l])*layer[l,0])
            after.append(sorted(e for _,e in hot))
            for k,b in layer.items():
                print(*k,b,int(k in hot),file=f)
    for name in ('test-code','test-prose'):
        for phase,hot in [('before',before),('after',after)]:
            doc = dict(placement=hot,routes=domains[name],source='FP32 M1 survey '+name)
            (out/name/(phase+'.json')).write_text(json.dumps(doc,separators=(',',':'))+'\n')


def replay(out,rule):
    for name in ('test-code','test-prose'):
        for ctx in CONTEXTS:
            for phase in ('before','after'):
                cmd = [str(rule),'ram-replay','--model',MODEL,'--context-tokens',str(ctx),
                       '--trace',str(out/name/(phase+'.json'))]
                raw = subprocess.check_output(cmd,text=True,timeout=300)
                report = json.loads(raw)
                check(report['ok'] and report['lock_verified'] and report['context_tokens']==ctx,'rule rejected')
                (out/name/f'{phase}-{ctx}.json').write_text(raw)
                print('DERIVED',name,ctx,phase,'tokens',report['tokens'],'outside',report['outside_cards_rate'],
                      'miss',report['miss_rate'],'copy_us',report['copy_us_mean'],
                      'bytes',sum(report['copied_bytes_by_token'])/report['tokens'])


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ('capture','output','allocation','control','iron_rule'):
        p.add_argument(arg,type=Path)
    a = p.parse_args()
    prepare(a.capture,a.output,a.allocation,a.control)
    replay(a.output,a.iron_rule)

#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""CPU proxy only. Price saved per-position reference drafts using MRI plain
width medians and a residual fit to wall time (includes drafter, host, timing
variation and pacing). Not an on-device or 1M-acceptance measurement.
Usage: ... WIDTH_TEST MRI_DIR VERIFY_DIR
"""
import csv
import itertools
import math
from pathlib import Path
import re
import subprocess
import sys
import numpy as np

exe, mri, verify = sys.argv[1:]
mri = Path(mri)
steps = {(r['text'], int(r['words_in_a_pass'])): float(r['us_plain'])
         for r in csv.DictReader((mri/'steps.csv').open())}
logs = (mri/'runs.log').read_text()
profiles = {}
for context in ('8K', '1M'):
    rows = [line for line in logs.splitlines() if f'drafts case {context}:' in line]
    for i, line in enumerate(rows):
        n, rounds, us = map(float, re.search(r'(\d+) tokens in (\d+) rounds, ([.\d]+) us',line).groups())
        widths = list(map(int, line.split(' rows: ')[1].split(';')[0].split()))
        accepted = list(map(int, line.split(' accepted: ')[1].split()))
        assert sum(widths)==sum(accepted)==rounds and sum((j+1)*v for j,v in enumerate(accepted))==n
        name = context+' drafts'+(' 2' if i else '')
        costs = [steps[name,k] for k in range(1,5)]
        residual = (us*n - sum(a*b for a,b in zip(widths,costs)))/rounds
        assert residual>0
        profiles[name] = (costs,residual)
        rates = []
        for cap in (2,3,4):  # frozen-round counterfactual, cannot recover new anchors
            total = sum(v*costs[min(j,cap-1)] for j,v in enumerate(widths)) + residual*rounds
            tokens = sum(min(j+1,cap)*v for j,v in enumerate(accepted))
            rates.append(round(1e6*tokens/total,2))
        print(name, 'actual committed/round',round(n/rounds,3),'residual us',round(residual),
              'frozen-round caps 2/3/4 tok/s', rates)

def sequences(dataset, hold):
    z = np.load(Path(verify)/f'accept-draft_{dataset}.npz')
    runs = np.split(np.arange(len(z['anchors'])), np.flatnonzero(np.diff(z['anchors'])!=1)+1)
    for run in runs:
        mid = len(run)//2
        use = run[mid:] if hold else run[:mid]
        if len(use)<4: continue
        # Never charge missing anchors as accepted or advance through a gap.
        lines=[]
        for j in use:
            count = np.cumprod(z['tokens'][j,:3]==z['truth'][j,:3]).sum()
            lines.append(' '.join(map(str, [*z['conf'][j,:3],count])))
        yield lines

texts = ('code','en','de','tool')
seq = {(t,h): list(sequences(t,h)) for t,h in itertools.product(texts,[False,True])}
def score(name, hold, threshold, adaptive):
    costs,extra = profiles[name]
    data=[]; keys=[]
    for t in texts:
        for lines in seq[t,hold]:
            data.append(' '.join(map(str,[len(lines),*costs,extra,threshold,int(adaptive)])))
            data.extend(lines); keys.append(t)
    rows = subprocess.check_output([exe,'--replay'],text=True,input='\n'.join(data)+'\n').splitlines()
    assert len(rows)==len(keys)
    totals = {t: np.zeros(5) for t in texts}
    for t,line in zip(keys,rows): totals[t] += np.array(list(map(float,line.split())))
    rates = [1e6*v[0]/v[2] for v in totals.values()]
    return math.prod(rates)**.25, rates, sum(totals.values())[3:]

for name in profiles:
    print(name, 'proxy geomean tok/s (code/en/de/tool); first halves select, last halves held out')
    candidates=[]
    for threshold in (.4,.6,.8,.5,.7):
        for adaptive in (False,True):
            value,_,_ = score(name,False,threshold,adaptive)
            candidates.append((value,threshold,adaptive))
            print('select',threshold,'adaptive' if adaptive else 'fixed',round(value,2))
    _,t,a = max(candidates)
    for threshold,adaptive in dict.fromkeys([(.8,False),(.8,True),(t,a)]):
        value,rates,counters = score(name,True,threshold,adaptive)
        print('held',threshold,'adaptive' if adaptive else 'fixed',round(value,2),
              [round(v,2) for v in rates],'bypassed/shortened',list(map(int,counters)))

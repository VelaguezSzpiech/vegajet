#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Rank M01 host byte layouts on the four independent 262144 control only."""
import csv
import json
from pathlib import Path
import re
import sys
import subprocess

def score(folder, spec):
    fields = dict(v.split('=') for v in spec.split())
    if set(fields) != {'PAGE','MIRROR'}:
        raise ValueError(spec)
    page, hot = int(fields['PAGE']), int(fields['MIRROR'])
    pattern = rf'^PASS layer context=262144 page={page} mirrored_far={hot} gathered_B=(\d+) remote_logical_B=(\d+)$'
    # Test the real packed rows. Wait for in-flight gathers on cancellation
    # and repeat under sanitizers before handing a layout to the CPU flow.
    for stem in ('pages-final','pages-san-final'):
        if (folder/(stem+'.rc')).read_text().strip() != '0': raise ValueError(stem)
        text = (folder/(stem+'.log')).read_text()
        (pair,) = re.findall(pattern,text,flags=re.M)
        if 'PASS 1000 asynchronous' not in text: raise ValueError('missing churn evidence')
        if stem=='pages-final': raw=pair
        elif pair != raw: raise ValueError('instrumented byte count changed')
    with (folder/'admission/sweep.csv').open() as f:
        rows = [r for r in csv.DictReader(f) if
            list(map(int,(r[k] for k in ('active_slots','context_per_slot','prefix_shared_pct','page_tokens',
                                          'replicated_far_tokens','row_budget')))) == [4,262144,0,page,hot,4]]
    request=''.join(f'4 262144 258048 4096 0 {page} {hot} 4 {seed}\n' for seed in (1229,3509,34019))
    with (folder/'admission/replay.in').open() as source:
        request = source.readline() + request
    run = subprocess.run([folder/'replay'], input=request, capture_output=True,text=True,check=True)
    records = [list(map(int,line.split())) for line in run.stdout.splitlines()]
    if len(records)!=3 or any(len(rec)!=16 or rec[0]!=4096 for rec in records):
        raise ValueError('incomplete seed replay')
    if not rows or any(rec[-3:]!=[int(row[f'screen_r{r}_margin_B']) for r in range(3)]
                       for row in rows for rec in records):
        raise ValueError('inconsistent rank margins')
    row = rows[0]
    if row['device']!='unverified' or float(row['screen_margin_MiB']) < 0:
        raise ValueError('over budget')
    # Primary capacity score expressed as bytes available on the tightest rank.
    margin = min(int(row[f'screen_r{r}_margin_B']) for r in range(3))
    return {'exact':True,'cases':{'host_projected_margin_bytes':margin},
            'remote_logical_bytes':int(raw[1]),'scope':'CPU packed-byte tests only'}

if __name__ == '__main__':
    for spec in sys.argv[2:]:
        print(json.dumps(score(Path(sys.argv[1]),spec)))

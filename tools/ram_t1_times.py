#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Reduce layers.tsv without double counting. Intervals are host wall, not GPU busy time."""
import argparse
from collections import Counter
from pathlib import Path


FIELDS = 'step layer wall_ns prefix_ns dense_ns tp_ns router_ns submit_ns drain_ns bytes tier_wait_ns'.split()


def require(ok):
    if not ok:
        raise ValueError('incomplete or inconsistent timing partition')


def load(path):
    steps, layers = [], []
    with path.open() as f:
        require(f.readline().split()==FIELDS)
        for line in f:
            step,l,*values = line.split()
            require(len(values)==9 and int(step)==len(steps))
            wall,prefix,dense,tp,router,submit,drain,b,wait = map(int,values)
            if l=='head':
                require(len(layers)==40 and wall>=0 and not any(map(int,values[1:])))
                steps.append((layers,wall))
                layers = []
            else:
                require(int(l)==len(layers) and len(layers)<40)
                parts = dict(prefix_other=prefix-dense-tp,dense=dense,tp=tp,router=router,
                             submit_other=submit-wait,tier_wait=wait,drain=drain)
                require(min(parts.values())>=0 and b>=0 and sum(parts.values())==wall)
                layers.append((parts,b))
    require(steps and not layers)
    return steps


def report(steps,per_layer):
    def summarize(label,rows,scale=1):
        parts = Counter()
        copied = 0
        for row,b in rows:
            parts.update(row)
            copied += b
        total = sum(parts.values())
        print('MEASURED',label,'wall_us',round(total/1000/scale,2),'bytes',round(copied/scale),
              ' '.join(f'{k}_us={ns/1000/scale:.2f}' for k,ns in parts.most_common()))
    all_rows = []
    for i,(layers,head) in enumerate(steps):
        rows = [*layers,({'head':head},0)]
        summarize(f'step={i}',rows)
        all_rows.extend(rows)
    summarize('mean_per_token',all_rows,len(steps))
    if len(steps)>1:
        summarize('excluding_first_per_token',all_rows[41:],len(steps)-1)
    for has_copy in (False,True):
        group = [r for layers,_ in steps for r in layers if bool(r[1])==has_copy]
        if group:
            summarize(f'per_layer copied={has_copy} n={len(group)}',group,len(group))
    if per_layer:
        for l in range(40):
            summarize(f'L{l}',[layers[l] for layers,_ in steps],len(steps))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('table',type=Path)
    p.add_argument('--per-layer',action='store_true')
    a = p.parse_args()
    report(load(a.table),a.per_layer)

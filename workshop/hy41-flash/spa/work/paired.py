#!/usr/bin/env python3
"""Summarize D's complete S pair, not a way to promote/infer exactness."""
from pathlib import Path
import re
root = Path(__file__).resolve().parents[2] / 'spd' / 'work'
trials = ('S-A1', 'S-B2', 'S-A2')
data=[]
for name in trials:
    runner = (root / f'{name}.runner').read_text()
    assert 'rc=0 log=' in runner and 'PASS tokens and best logits' in runner and '1 passed' in runner, name
    text = (root / 'cards' / f'{name}.log').read_text()
    assert 'SPRINT PASS' in text, name
    rows = re.findall(r'MEASURED VERIFY entry 0 case [^ ]+ rows (\d+): (\d+) passes, us min .*?median (\d+),', text)
    assert len(rows)==9, rows
    hashes = re.findall(r'BITS entry 0 case [^ ]+: (\d+) best logits, hash (\w+)',text)
    assert len(hashes)==3
    if data: assert hashes==data[0][1] and [r[:2] for r in rows]==[r[:2] for r in data[0][0]]
    data.append((rows,hashes))
print('8K case width passes |',*trials,'| mean baseline minus candidate us (positive is faster)')
for i in range(9):
    a,b,c = [int(x[0][i][2]) for x in data]
    print(('first','reuse','raw')[i//4],*data[0][0][i][:2], '|',a,b,c,'|',(a+c)/2-b)

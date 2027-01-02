#!/usr/bin/env python3
"""hy41_split_same.py A.hyg B.hyg   First quantity, in the order of the step, whose bits differ between two engine dumps."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hy41_golden
a, b = hy41_golden.read(sys.argv[1]), hy41_golden.read(sys.argv[2])
if list(a) != list(b): sys.exit('FAIL the dumps hold different records')
bad = n = 0
for k in a:
    x, y = a[k], b[k]; n += x.size
    if x.shape != y.shape or x.tobytes() != y.tobytes():
        i = np.flatnonzero(x.ravel().view(np.uint32) != y.ravel().view(np.uint32))
        if not bad: print('FIRST DIFFERENCE', k, 'values', i.size, 'of', x.size, 'at', i[:5], x.ravel()[i[:3]], y.ravel()[i[:3]])
        bad += 1
print(f'{"FAIL" if bad else "PASS"} {len(a)} records, {n} values, {bad} records differ'); sys.exit(bool(bad))

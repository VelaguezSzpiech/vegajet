#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""hy41_choice_log.py RUN.log DIR/split_r.log   Time of the choice alone, one line per arm: all cells there -> ids and slots written, the kernel's own clock, layers 1..41, unstamped steps."""
import re, sys, os
import numpy as np
L, W, PICK = 42, 832, 640
arms = {}
for m in re.finditer(r'MEASURED entry (\d+) (\S+) case (\S+?):.*?median ([0-9.]+) us', open(sys.argv[1]).read()): arms[int(m[1])] = (m[2], float(m[4]))
rec = 16 + L * W * 8; assert os.path.getsize(sys.argv[2]) % rec == 0
raw = np.memmap(sys.argv[2], np.uint8, 'r').reshape(-1, rec); h = raw[:, :16].copy().view('<u4')
for e in sorted(set(h[:, 0])):
    i = np.flatnonzero((h[:, 0] == e) & (h[:, 1] > 0) & (h[:, 3] == 0))
    t = np.stack([raw[j, 16:].copy().view('<u8').reshape(L, W)[1:, PICK:PICK + 3] for j in i]).astype(np.int64) / 25.0
    begin = t[..., 1] if t[..., 1].any() else t[..., 0]       # today's launch has no cells
    d = t[..., 2] - begin; q = np.percentile(d, [10, 50, 90]); c = np.median((t[..., 1] - t[..., 0])) if t[..., 1].any() else 0
    name, step = arms.get(int(e), ('?', 0)); name = name[name.find('+beside') + 8:]
    print(f'entry {e} {name:42} choice p10/50/90 {q[0]:5.2f} {q[1]:5.2f} {q[2]:5.2f} us | begin -> cells there {c:5.2f} | step {step:7.1f} us | {d.size} launches')

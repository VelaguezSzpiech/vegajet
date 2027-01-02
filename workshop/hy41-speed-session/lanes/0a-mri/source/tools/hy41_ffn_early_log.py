#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""hy41_ffn_early_log.py DIR/split_r.log [ROUTER SHARED DOWN]   Today's vj_hy41_ffn_early from its own clocks (@log), unstamped steps.
Groups lie in queue order: router first, then shared gate/up, then routed_down (default 66 70 105, all three rows/groups from q8_plan with 240).
Per kind: begin, end and duration of the groups, bytes a group, bytes per us of one group. Memory channels are the cause of the lost time if the router
(all its groups start on the same few 4 KB channels) is much slower per byte than routed_down."""
import sys, os
import numpy as np
L, W, SENT, PICK = 42, 832, 320, 640
SP = {0, 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41}
n = [int(x) for x in sys.argv[2:5]] or [66, 70, 105]; G = sum(n)
rows, stride = [512, 1024, 1536], [6144, 3264, 3264]
kind = np.repeat([0, 1, 2], n)
per = np.concatenate([[rows[k] // n[k] + (g < rows[k] % n[k]) for g in range(n[k])] if k != 1 else [2 * (512 // n[1] + (g < 512 % n[1])) for g in range(n[1])] for k in range(3)]) * np.repeat(stride, n)
rec = 16 + L * W * 8; assert os.path.getsize(sys.argv[1]) % rec == 0
raw = np.memmap(sys.argv[1], np.uint8, 'r').reshape(-1, rec)
h = raw[:, :16].copy().view('<u4'); pick = {}
rows_ = []
for i in range(len(raw)):
    if not h[i, 1] or h[i, 3]: continue                       # first position and stamped steps
    t = raw[i, 16:].copy().view('<u8').reshape(L, W).astype(np.int64)
    if t[1, 648]: continue                                    # shared choice, not today's launch
    b, e = t[1:, :G] / 25.0, t[1:, SENT:SENT + G] / 25.0
    if not (b > 0).all() or not (e > 0).all(): sys.exit(f'group count is not {G}: {np.count_nonzero(t[1, :SENT])}')
    z = b.min(1, keepdims=True); rows_.append(np.stack([b - z, e - z], 1)); pick.setdefault('t', []).append(np.stack([t[1:, PICK] / 25.0 - z[:, 0], t[1:, PICK + 2] / 25.0 - z[:, 0]], 1))
d = np.concatenate(rows_); p = np.concatenate(pick['t']); med = lambda x: float(np.median(x))
print(f'{len(rows_)} card-steps, {len(d)} launches; medians, us from the first group of the launch')
for k, name in enumerate(('router BF16', 'shared gate/up', 'routed_down')):
    m = kind == k; b, e = d[:, 0][:, m], d[:, 1][:, m]; dur = e - b
    print(f'{name:15} begin first {med(b.min(1)):5.1f} median {med(b):5.1f} last {med(b.max(1)):5.1f} | end first {med(e.min(1)):5.1f} median {med(e):5.1f} last {med(e.max(1)):5.1f} | duration {med(dur):5.1f} | '
          f'{per[m].mean() / 1024:5.1f} KB a group, {med(per[m] / dur) / 1024:5.2f} KB/us a group')
print(f'choice begins {med(p[:, 0]):5.1f} ends {med(p[:, 1]):5.1f}; launch ends {med(np.maximum(d[:, 1].max(1), p[:, 1])):5.1f}')
q = np.linspace(0, 1, 11); alive = [med(((d[:, 0] <= x) & (d[:, 1] > x)).sum(1)) for x in range(0, 30, 2)]
print('groups at work at 0, 2, 4 .. us:', ' '.join(f'{a:.0f}' for a in alive))

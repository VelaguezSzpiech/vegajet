#!/usr/bin/env python3
"""live.py FILE.s FROM TO   live vector registers per line of a straight piece of object code (backward, approximate): where the pressure is and how long each value lives"""
import re, sys
L = open(sys.argv[1]).read().split('\n')[int(sys.argv[2]) - 1:int(sys.argv[3])]
def regs(s):
    r = set()
    for a, b in re.findall(r'\bv\[(\d+):(\d+)\]', s): r |= set(range(int(a), int(b) + 1))
    return r | {int(x) for x in re.findall(r'\bv(\d+)\b', s)}
live, out, use = set(), [], {}
for i in range(len(L) - 1, -1, -1):
    s = L[i].strip(); op, _, rest = s.partition(' '); ops = rest.split(',')
    if op.startswith(('v_', 'ds_read', 'global_load', 'buffer_load')) and not op.startswith(('v_readlane', 'v_readfirstlane', 'v_cmp')):
        d = regs(ops[0]); u = regs(','.join(ops[1:])) | (d if 'dot2' in op or 'fmac' in op else set()); live = (live - d) | u
    else: live |= regs(rest)
    out.append((i, len(live), sorted(live), s))
m = max(out, key=lambda x: x[1]); print('most', m[1], 'at line', m[0] + int(sys.argv[2]), m[3]); print(m[2])
for i, n, l, s in sorted(out)[::max(1, len(out) // 40)]: print(i + int(sys.argv[2]), n, s[:60])

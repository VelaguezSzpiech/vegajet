#!/usr/bin/env python3
"""Static per-loop instruction mix for the raw_k7 hot loops (backward branches) of one kernel in an objdump file."""
import re, sys
f, k = sys.argv[1], sys.argv[2]
lines, on = [], False
for l in open(f):
    if l.startswith('0000') and f'<{k}>:' in l: on = True; continue
    if on and l.startswith('0000'): break
    if on:
        m = re.match(r'\s+(\S+)\s*(.*?)\s*//\s*([0-9A-F]+):', l)
        if m: lines.append((int(m.group(3), 16), m.group(1), m.group(2)))
addr = {a: i for i, (a, _, _) in enumerate(lines)}
for i, (a, op, args) in enumerate(lines):
    if op.startswith('s_cbranch') or op == 's_branch':
        t = int(args.split()[0]) if args.split() and args.split()[0].lstrip('-').isdigit() else None
        if t is None: continue
        tgt = a + 4 + 4 * (t - 65536 if t >= 32768 else t)
        if tgt < a and tgt in addr:
            body = lines[addr[tgt]:i + 1]
            c = lambda p: sum(1 for _, o, _ in body if re.match(p, o))
            valu = c(r'v_'); dot = c(r'v_dot4'); x4 = c(r'buffer_load_dwordx4'); vm = c(r'buffer_load|global_load')
            lds = c(r'ds_read|ds_write'); sw = c(r'ds_swizzle|.*_dpp'); w = c(r's_waitcnt')
            print(f'{k}: loop {tgt:#x}-{a:#x}: {len(body)} ins, VALU {valu} (sdot4 {dot}), VMEM {vm} (x4 {x4}), LDS {lds}, swz {sw}, waitcnt {w}')

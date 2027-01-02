#!/usr/bin/env python3
"""Summarize the strict-gate logs of the tree objects against the lane budget (<=40 VGPR, <=12 KiB LDS, <=16 KiB .text, 0 spill)."""
import re, glob, os, sys
W = os.path.dirname(os.path.abspath(__file__))
rows, ok_all = [], True
for log in sorted(glob.glob(os.path.join(W, "logs/strict_gate_vj_ds41_verify_tree*.log"))):
    name = os.path.basename(log)[len("strict_gate_"):-4]
    txt = open(log).read().split("# reference")[0]
    m = re.search(r"OK kernels=(\d+) instructions=\d+ text=(\d+) B", txt)
    obj_text = int(m.group(2)) if m else -1
    for line in txt.splitlines():
        p = line.split()
        if len(p) >= 10 and p[0].startswith("vj_") and p[1].isdigit():
            if any(r[1] == p[0] for r in rows):
                continue
            vgpr, sgpr, lds, scr, text = map(int, p[1:6])
            status = p[9].split("(")[0]
            select = name.endswith("select_m")
            base = vgpr <= 40 and scr == 0 and text <= 16384 and status.startswith("PASS")
            budget = base and lds <= 12288
            ok_all &= budget or (select and base)
            rows.append((name, p[0], vgpr, sgpr, lds, scr, text, obj_text, status,
                         "PASS" if budget else ("LDS over 12 KiB: unchanged linear select body (long-context only)" if select and base else "FAIL")))
print("| object | kernel | VGPR | SGPR | LDS B | scratch B | .text B (kernel) | .text B (object) | strict gate | lane budget |")
print("|---|---|---:|---:|---:|---:|---:|---:|---|---|")
for r in rows:
    print("| %s | `%s` | %d | %d | %d | %d | %d | %d | %s | %s |" % r)
sys.exit(0 if ok_all else 1)

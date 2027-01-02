#!/usr/bin/env python3
"""Summarize a clock_trace.sh CSV (new schema: MHz/°C/W)."""
import sys, csv, statistics

path = sys.argv[1]
rows = list(csv.DictReader(open(path)))
def col(*names):
    for n in names:
        if rows and n in rows[0]:
            return n
    return names[0]
cm, cs, cb = col("mclk_mhz", "mclk"), col("sclk_mhz", "sclk"), col("busy")
def vals(key):
    out = []
    for r in rows:
        v = r.get(key, "")
        try:
            out.append(float(v))
        except (TypeError, ValueError):
            pass
    return out
m, s, b = vals(cm), vals(cs), vals(cb)
if not m:
    print("no clock samples")
    sys.exit(0)
print(f"samples {len(m)}  mclk min/med/max {min(m):.0f}/{statistics.median(m):.0f}/{max(m):.0f} MHz")
print(f"mclk<=350: {sum(1 for x in m if x <= 350)}/{len(m)} ({100*sum(1 for x in m if x <= 350)/len(m):.1f}%)")
if s:
    print(f"sclk min/med/max {min(s):.0f}/{statistics.median(s):.0f}/{max(s):.0f} MHz")
if b:
    print(f"busy med {statistics.median(b):.0f}%")
tail = m[-120:]
if tail:
    print(f"last 120 s: mclk {min(tail):.0f}-{max(tail):.0f}, <=350 {sum(1 for x in tail if x<=350)}/{len(tail)}")

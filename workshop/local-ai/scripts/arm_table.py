#!/usr/bin/env python3
"""Print a compact table of measured arms from the flash harness artifacts."""
import json
import os
import sys


def arm(base: str):
    d = json.loads(open(f"results/{base}.summary.json", encoding="utf-8").read())
    turns = []
    n = 1
    while os.path.exists(f"results/{base}.turn{n}.json"):
        try:
            t = json.loads(
                open(f"results/{base}.turn{n}.json", encoding="utf-8").read()
            )["response"].get("timings") or {}
            turns.append((t.get("prompt_per_second"), t.get("predicted_per_second")))
        except Exception:
            pass
        n += 1
    pf = [round(x[0], 1) for x in turns if x[0]]
    dc = [round(x[1], 2) for x in turns if x[1]]
    c = d.get("command", [])

    def after(flag, k=1):
        try:
            i = c.index(flag)
            return c[i + 1 : i + k]
        except ValueError:
            return None

    print(f"{d.get('label','?')[:30]:31s} ctx={after('-c')} ncmoe={after('-ncmoe')} "
          f"cache={after('--moe-cache-mib')} ub={after('-ub')}")
    print(f"{'':31s} prefill={pf} dec={dc} pw={d.get('peaks',{}).get('power_w')} "
          f"sclk={(d.get('loaded_clock_ranges') or {}).get('sclk_mhz')}")


if __name__ == "__main__":
    for base in sys.argv[1:]:
        arm(base)

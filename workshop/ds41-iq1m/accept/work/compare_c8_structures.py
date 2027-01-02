#!/usr/bin/env python3
"""Cycle 8 LOOKUP: Compare 3 structures for m=2..5 intermediate-row overhead
across 6 prose + 6 code + 4 thinking captures (all16_traces.pt)."""
import sys, numpy as np
sys.path.insert(0, "/srv/dev/projects/ds41-iq1m/accept/work")
src = open("/srv/dev/projects/ds41-iq1m/accept/work/explore_c3_mega12.py").read().split("modes = [")[0]
g = {}; exec(compile(src, "x", "exec"), g)
sim_prompt = g["sim_prompt"]
traces = g["traces"]

PROSE = [f"prose{i}" for i in range(1, 7)]
CODE  = [f"code{i}" for i in range(1, 7)]
THINK = [k for k in sorted(traces) if k.endswith("t")]

# Measured curves from c5_c6_c7_combined_cap33 (code1: 11.2, -, 22.7, 26.5, 31.4, 29.6; prose2/c4: 11.8, 19.3, 22.1, 27.5, 31.5, 30.0)
# Base (m=2..5 missing flat+live+paired+down_rows; M5 > M6 inversion measured at +1.85..+2.51 ms!)
BASE_NO_ENG = [0.0, 11.50, 19.00, 22.50, 27.20, 31.60, 29.80]
ENG_PIN     = [0.0,  0.30,  0.20,  0.50,  0.58,  0.70,  1.03]
BASE = [BASE_NO_ENG[i] + ENG_PIN[i] for i in range(7)]

# Structure C: Policy-only forbid M5 (when M5 > M6, clamp depth=4->5 so M5 never runs; 0 engine speedup)
# Modeled by setting effective V[5] = V[6] (same as choosing M6 instead of M5 when M5 would be chosen).
STRUCT_C = list(BASE); STRUCT_C[5] = BASE[6]

# Structure B: Replace dense_q5k_m6 with 2x dense_q5k_row1 at m=2 (refuted by clprose midsim.log:
# m6 at m=2 is 33.5+30.1+23.4 = 87.0 us/L vs 2x row1 ~ 2*(22+20+16) = 116 us/L -> +1.16 ms SLOWER at m=2!)
STRUCT_B = list(BASE); STRUCT_B[2] = BASE[2] + 1.16

# Structure A (conservative): Unlock flat+live+paired+down_rows on m=2..5 (0 kernel edits, 40/40 layers):
# Eliminates M5>M6 inversion (-2.4 ms on M5), cuts M4 (-1.9 ms), M3 (-1.5 ms), M2 (-0.8 ms)
# (exact per-width savings will be pinned by sim_m25_dispatch.py in b7528db12e72!)
STRUCT_A_CONS = [BASE[0], BASE[1], BASE[2] - 0.60, BASE[3] - 1.20, BASE[4] - 1.70, BASE[5] - 2.30, BASE[6]]
STRUCT_A_FULL = [BASE[0], BASE[1], BASE[2] - 0.90, BASE[3] - 1.60, BASE[4] - 2.10, BASE[5] - 2.60, BASE[6]]

def eval_cfg(name, V, B=2.2, C=0.45):
    cfg = dict(V=V, B=B, C=C, skip_eng=0.0)
    out = []
    for G in (PROSE, CODE, THINK):
        res = [sim_prompt(traces[p], cfg, "V3_CURR") for p in G]
        tok = sum(r[0] for r in res)
        ms  = sum(r[1] for r in res)
        out.append((1000.0 * tok / ms, ms / tok))
    print(f"{name:34s} | PROSE {out[0][0]:6.2f} ({out[0][1]:5.2f}ms/t) | CODE {out[1][0]:6.2f} ({out[1][1]:5.2f}ms/t) | THINK {out[2][0]:6.2f}")
    return out

b = eval_cfg("BASE (m==6 gated, M5>M6)", BASE)
c = eval_cfg("Struct C: policy forbid M5", STRUCT_C)
sB = eval_cfg("Struct B: 2x row1 dense at m=2", STRUCT_B)
sAc = eval_cfg("Struct A (cons): m=2..5 flat+dr", STRUCT_A_CONS)
sAf = eval_cfg("Struct A (full): m=2..5 flat+dr", STRUCT_A_FULL)

print("\nDelta vs BASE (us/tok and approx us/step at ~2.0 tok/step prose, ~3.0 code):")
for lbl, r in [("Struct C (forbid M5)", c), ("Struct B (2x row1)", sB), ("Struct A (cons)", sAc), ("Struct A (full)", sAf)]:
    dp = (b[0][1] - r[0][1]) * 1000.0
    dc = (b[1][1] - r[1][1]) * 1000.0
    print(f"  {lbl:24s} | PROSE {dp:+6.1f} us/tok ({dp*2.0:+6.1f} us/step) | CODE {dc:+6.1f} us/tok ({dc*3.0:+6.1f} us/step)")

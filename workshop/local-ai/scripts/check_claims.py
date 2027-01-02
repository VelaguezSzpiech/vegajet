#!/usr/bin/env python3
"""Re-derive every load-bearing number in the bottleneck answer from the artifacts.

Checks, in order:
  1. the power cap each run actually started under (from the manifests / telemetry), so a claim
     like "225 W gave X, 100 W gave Y" cannot be assembled from the wrong rows;
  2. the isolated-decode rate and the achieved bandwidth against the measured peak;
  3. per-token weight traffic for the Q2_0 pack, from the pack index plus the GGUF expert bytes;
  4. the measured peak itself, from the microbench output.

Prints one marker per verified claim. Run from ~/local-ai.
"""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path

ROOT = Path("$HOME/local-ai")
PEAK = 911.3
ok = True


def mark(name: str, cond: bool, detail: str = "") -> None:
    global ok
    print(f"{'OK ' if cond else 'FAIL'} {name}{('  ' + detail) if detail else ''}")
    ok = ok and cond


# ---- 1. caps actually in force per run -------------------------------------------------------
def cap_of(run: Path) -> float | None:
    mf = run / "manifest.json"
    if mf.exists():
        c = json.loads(mf.read_text()).get("power_cap_w_at_start") or []
        return float(c[0]) if c else None
    tel = run / "telemetry.csv"
    if tel.exists():
        for row in csv.DictReader(tel.open()):
            try:
                return float(row["amd0_cap_w"])
            except (KeyError, TypeError, ValueError):
                return None
    return None


runs = {
    "iso-d0 (22.30)": ROOT / "results/runs/20261109T1304Z-a74857-dec-iso-d0",
    "iso-d0-v3 (22.08)": ROOT / "results/runs/20261109T1309Z-a74857-iso-d0-v3",
    "iso-d0-long (21.90)": ROOT / "results/runs/20261109T1309Z-a74857-iso-d0-long",
}
caps = {}
for label, r in runs.items():
    c = cap_of(r)
    caps[label] = c
    print(f"   {label}: cap {c} W")
mark("all recorded isolated-decode runs were at the historical 100 W cap",
     all(c == 100.0 for c in caps.values() if c is not None))

# the 225 W reference row, from the older harness run
old = ROOT / "results/flash-20261109-123957-decode-only-4k.csv"
old_cap = None
if old.exists():
    with old.open() as f:
        vals = [r.get("cap_w") for r in csv.DictReader(f) if r.get("cap_w")]
    old_cap = float(vals[0]) if vals else None
mark("the 22.044 t/s reference row is the 225 W run", old_cap == 225.0, f"cap={old_cap}")

# ---- 2. the isolated decode rate and achieved bandwidth --------------------------------------
long_run = ROOT / "results/runs/20261109T1309Z-a74857-iso-d0-long"
log = (long_run / "output.log").read_text()
m = re.search(r'"avg_ts":\s*([0-9.]+)', log)
tps = float(m.group(1)) if m else None
mark("isolated decode rate recorded", tps is not None and abs(tps - 21.9) < 0.5, f"avg_ts={tps}")

# per-token traffic
base = Path("$HOME/src/strata-native/packs/q2_0")
pool = int(re.search(r"pool (\d+)", (base / "index.txt").read_text()).group(1))
blobs = [int(l.split()[4]) for l in (base / "native_experts.txt").read_text().splitlines()
         if l.strip() and not l.startswith("#")]
# q2_0's blob column is HALF an expert (GGUF total / sum(blob)*256 == 2.000), so x2
bpt = (pool + 480 * 2 * sum(blobs) / len(blobs)) / 1e9
mark("per-token traffic = 2.813 GB", abs(bpt - 2.813) < 0.01, f"{bpt:.3f} GB")

gbs = bpt * tps if tps else None
frac = gbs / PEAK * 100 if gbs else None
mark("achieved bandwidth is 6.8 % of peak", frac is not None and abs(frac - 6.8) < 0.3,
     f"{gbs:.1f} GB/s = {frac:.1f} %" if gbs else "")

# ---- 3. the counters in that run -------------------------------------------------------------
with (long_run / "telemetry.csv").open() as f:
    rows = [r for r in csv.DictReader(f)]


def col(key):
    out = []
    for r in rows:
        try:
            out.append(float(r[f"amd0_{key}"]))
        except (KeyError, TypeError, ValueError):
            pass
    return out


gfx, umc = col("gfx_act_pct"), col("umc_pct")
busy, pwr = col("busy_pct"), col("power_w")


def med(v):
    return sorted(v)[len(v) // 2] if v else None


# The run contains the model load and DPM transitions. Quoting only the loaded subset's median, or
# only the whole run's, is a selection choice — so state both and mark the claim on the loaded one.
loaded = [i for i, r in enumerate(rows)
          if (float(r.get("amd0_busy_pct") or 0) >= 90) or (float(r.get("amd0_power_w") or 0) >= 40)]
gfx_l = [gfx[i] for i in loaded if i < len(gfx)]
umc_l = [umc[i] for i in loaded if i < len(umc)]
print(f"   all {len(rows)} samples : gfx median {med(gfx)}, umc median {med(umc)}   (load + transitions included)")
print(f"   loaded {len(loaded)} samples: gfx median {med(gfx_l)}, umc median {med(umc_l)} "
      f"(umc {min(umc_l):.0f}-{max(umc_l):.0f})")
mark("in the LOADED window gfx_act median is 99-100", med(gfx_l) in (99, 100),
     f"median={med(gfx_l)}")
mark("over the WHOLE run gfx_act median is much lower (transitions dominate)", med(gfx) < 70,
     f"median={med(gfx)}")
mark("umc_pct stays far below 50 in the loaded window", med(umc_l) is not None and med(umc_l) < 50,
     f"median={med(umc_l)}")

# ---- 4. the measured peak --------------------------------------------------------------------
bm = ROOT / "run/bench/bwm2-20261109T1228Z.md"
mark("microbench records a 911.3 GB/s peak", bm.exists() and "911.3" in bm.read_text())

print("\nALL CHECKS PASSED" if ok else "\nSOME CHECKS FAILED")
raise SystemExit(0 if ok else 1)

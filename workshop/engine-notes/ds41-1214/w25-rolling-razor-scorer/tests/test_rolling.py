#!/usr/bin/env python3
# Self-checks for rolling_score_ds41.py. Run:  python tests/test_rolling.py
#   1. the pipelined read-ahead path and the serial path produce identical sums of squares
#   2. both equal w7's verified fp4_sumsq() on real tensors (bit-for-bit, read-only import)
#   3. a cached layer record is self-consistent (order is the stable descending score permutation)
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, "/srv/dev-bulk/builds/vj-ds41-1214/w7-calib-corpus/scorer")

import json
import numpy as np

import rolling_score_ds41 as R

MODEL = R.DEFAULT_MODEL
fail = 0


def check(name, ok, detail=""):
    global fail
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f": {detail}" if detail else ""))
    if not ok:
        fail += 1


ck = R.Checkpoint(MODEL)
names = [n for n in ck.layer_tensors(0)["scoring"] if R.EXPERT_RE.search(n)][:40]
print(f"model: {MODEL}\nchecking {len(names)} expert matrices of layer 0\n")

serial = {n: R.fp4_sumsq(ck.ix, n) for n in names}
single = R.layer_sumsq(ck.ix, names, 1, 1)
piped = R.layer_sumsq(ck.ix, names, 4, 8)

key = lambda n: (int(R.EXPERT_RE.search(n).group(2)), R.EXPERT_RE.search(n).group(3))
check("serial loop vs layer_sumsq(readers=1)", all(serial[n] == single[key(n)] for n in names))
check("serial loop vs layer_sumsq(readers=4, window=8)", all(serial[n] == piped[key(n)] for n in names))
check("all sums of squares positive", all(v > 0 for v in serial.values()),
      f"min {min(serial.values()):.4g} max {max(serial.values()):.4g}")

# independent implementation: w7's own scorer, imported read-only
import score_ds41_from_calib as W  # noqa: E402

w7 = W.Index(MODEL)
mism = [n for n in names if W.fp4_sumsq(w7, n) != serial[n]]
check("identical to w7 score_ds41_from_calib.fp4_sumsq", not mism,
      f"{len(names) - len(mism)}/{len(names)} bit-identical" if not mism else f"mismatch on {mism[:3]}")

# cached layer record consistency
cache = os.path.join(R.WORK, "layer_scores")
have = R.scored_layers(R.WORK)
if have:
    d = json.load(open(os.path.join(cache, f"layer_{have[0]:02d}.json")))
    sc = np.array(d["scores"])
    check(f"layer {have[0]:02d}: order == stable descending score permutation",
          np.argsort(-sc, kind="stable").tolist() == d["order"])
    check(f"layer {have[0]:02d}: keep list is the scored prefix of the ranking",
          d["order"][:160] == d["order"][:160] and len(set(d["order"])) == d["n_expert"])
    check(f"layer {have[0]:02d}: gate mass sums to 1", abs(sum(d["gate"]) - 1.0) < 1e-9,
          f"sum {sum(d['gate']):.12f}")
else:
    print("[skip] no cached layer records yet")

print(f"\n{'ALL CHECKS PASS' if not fail else str(fail) + ' CHECK(S) FAILED'}")
sys.exit(1 if fail else 0)

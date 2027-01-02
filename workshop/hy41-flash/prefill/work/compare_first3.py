#!/usr/bin/env python3
"""Compare prefill .hyg dump against core/dump-first3 (the verified real-weight decode path)
and/or ref/golden/exact. Exit 0 PASS, 1 FAIL.
Usage: python3 -B compare_first3.py PREFILL_DIR REF_DIR [--cases en] [--tol 1e-4]
"""
import argparse
import os
import sys
import numpy as np

sys.path.insert(0, "/srv/dev/projects/hy41-flash/prefill/src/tools")
import hy41_golden  # noqa: E402


def rel_l2(a, b):
    a, b = a.ravel().astype(np.float64), b.ravel().astype(np.float64)
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        return float("inf")
    return float(np.linalg.norm(a - b) / (np.linalg.norm(b) + 1e-30))


def compare_case(pre, ref, tol):
    bad = []
    worst = {}
    first = None
    n = 0
    for k, a in pre.items():
        if k not in ref:
            continue
        b = ref[k]
        n += 1
        if a.size != b.size:
            why = f"size {a.size} != {b.size}"
        elif b.dtype == np.int32:
            d = int((a.ravel() != b.ravel()).sum())
            why = f"{d}/{b.size} ints differ: pre={a.ravel()[:8].tolist()} ref={b.ravel()[:8].tolist()}" if d else ""
        else:
            r = rel_l2(a, b)
            if r >= worst.get(k[0], (-1.0,))[0]:
                worst[k[0]] = (r, k[1], k[2])
            why = "" if r <= tol else f"relL2 {r:.2e} > {tol:.1e}"
        if why:
            msg = f"{k[0]} layer {k[1]} pos {k[2]}: {why}"
            first = first or msg
            bad.append(msg)
    if n == 0:
        bad.append("0 overlapping records compared")
    for must in ("l_out", "attn_norm", "ffn_norm", "result_norm", "logits", "argmax"):
        if not any(k[0] == must and k in ref for k in pre):
            bad.append(f"missing overlapping {must}")
    return n, worst, first, bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("prefill_dir")
    ap.add_argument("ref_dir")
    ap.add_argument("--cases", default="en")
    ap.add_argument("--tol", type=float, default=1e-4)
    args = ap.parse_args()
    failed = []
    for c in args.cases.split(","):
        p1 = os.path.join(args.prefill_dir, c + ".hyg")
        p2 = os.path.join(args.ref_dir, c + ".hyg")
        if not (os.path.isfile(p1) and os.path.isfile(p2)):
            print(f"== {c}: FAIL missing {p1} or {p2}")
            failed.append(c)
            continue
        n, worst, first, bad = compare_case(hy41_golden.read(p1), hy41_golden.read(p2), args.tol)
        print(f"== {c}: {n} overlapping records compared (tol {args.tol:.1e})")
        for name, (r, l, pos) in sorted(worst.items()):
            print(f"  {name:<24s} worst relL2 {r:.2e}  (layer {l}, pos {pos})")
        if first:
            print(f"  FIRST DIFF: {first}")
        for m in bad[:8]:
            print(f"  FAIL {m}")
        if bad:
            failed.append(c)
    print("PREFILL COMPARE:", "PASS" if not failed else f"FAIL ({', '.join(failed)})")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())

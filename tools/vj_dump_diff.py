#!/usr/bin/env python3
"""Diff two VJ_DUMP_LAYER directories and pinpoint the exact first diverging op & index."""
import os
import sys
import struct
import math


def load_manifest(d):
    rows = []
    with open(os.path.join(d, "manifest.tsv")) as f:
        hdr = f.readline()
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 7:
                continue
            rows.append({
                "launch": int(parts[0]),
                "pi": int(parts[1]),
                "layer": int(parts[2]),
                "symbol": parts[3],
                "buf": parts[4],
                "bytes": int(parts[5]),
                "file": os.path.join(d, parts[6]),
            })
    return rows


def diff_buf(fa, fb, tol=1e-4):
    with open(fa, "rb") as f:
        ba = f.read()
    with open(fb, "rb") as f:
        bb = f.read()
    n = min(len(ba), len(bb))
    if ba == bb:
        return 0.0, -1, 0.0, 0.0, len(ba), len(bb)
    if n % 4 == 0:
        nf = n // 4
        va = struct.unpack(f"<{nf}f", ba[:n])
        vb = struct.unpack(f"<{nf}f", bb[:n])
        max_d = 0.0
        first_i = -1
        for i in range(nf):
            a, b = va[i], vb[i]
            if not math.isfinite(a) or not math.isfinite(b):
                return float("inf"), i, a, b, len(ba), len(bb)
            d = abs(a - b)
            if d > max_d:
                max_d = d
            if d > tol and first_i < 0:
                first_i = i
        if first_i >= 0:
            return max_d, first_i, va[first_i], vb[first_i], len(ba), len(bb)
        return max_d, -1, 0.0, 0.0, len(ba), len(bb)
    for i in range(n):
        if ba[i] != bb[i]:
            return float(abs(ba[i] - bb[i])), i, float(ba[i]), float(bb[i]), len(ba), len(bb)
    return 0.0, -1, 0.0, 0.0, len(ba), len(bb)


def main():
    if len(sys.argv) < 3:
        print(f"Usage: {sys.argv[0]} <dir_ref> <dir_cand> [tol=1e-4]")
        sys.exit(2)
    da, db = sys.argv[1], sys.argv[2]
    tol = float(sys.argv[3]) if len(sys.argv) > 3 else 1e-4
    ma, mb = load_manifest(da), load_manifest(db)
    print(f"Ref:  {da} ({len(ma)} dumps)")
    print(f"Cand: {db} ({len(mb)} dumps)")

    # Index by buffer name (last write per buffer name) AND print _res trajectory
    by_a, by_b = {}, {}
    for r in ma:
        by_a[r["buf"]] = r
    for r in mb:
        by_b[r["buf"]] = r

    common = sorted(set(by_a.keys()) & set(by_b.keys()), key=lambda k: by_a[k]["launch"])
    first_div = None
    for buf in common:
        ra, rb = by_a[buf], by_b[buf]
        max_d, idx, va, vb, la, lb = diff_buf(ra["file"], rb["file"], tol)
        tag = "OK" if idx < 0 else "DIVERGE"
        print(f"  [{tag:7s}] buf={buf:<16s} ref=L{ra['launch']}({ra['symbol']}) cand=L{rb['launch']}({rb['symbol']}) max_diff={max_d:.6g} first_idx={idx} ({va:.5g} vs {vb:.5g})")
        if idx >= 0 and first_div is None:
            first_div = (buf, ra, rb, max_d, idx, va, vb)

    # Also compare _res step by step
    res_a = [r for r in ma if r["buf"] == "_res"]
    res_b = [r for r in mb if r["buf"] == "_res"]
    print(f"\n_res checkpoints: ref={len(res_a)} cand={len(res_b)}")
    if res_a and res_b:
        max_d, idx, va, vb, _, _ = diff_buf(res_a[-1]["file"], res_b[-1]["file"], tol)
        print(f"  FINAL _res: ref=L{res_a[-1]['launch']}({res_a[-1]['symbol']}) vs cand=L{res_b[-1]['launch']}({res_b[-1]['symbol']}) max_diff={max_d:.6g} first_idx={idx} ({va:.5g} vs {vb:.5g})")

    if first_div:
        buf, ra, rb, max_d, idx, va, vb = first_div
        print(f"\n>>> FIRST DIVERGENCE: buf='{buf}' at idx={idx} (ref={va:.6g}, cand={vb:.6g}, max_diff={max_d:.6g})")
        print(f"    ref  launch {ra['launch']}: {ra['symbol']}")
        print(f"    cand launch {rb['launch']}: {rb['symbol']}")


if __name__ == "__main__":
    main()

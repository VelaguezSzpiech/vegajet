#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Strict stored-rows check of a draft step dump (tools/hy41_draft_block.cpp --dump).

Feeds the card's stored FP16 own cache rows (all layers, all 7 slots, halves order) into the
reference computed in float64; checks hidden relL2 <= 2e-5, confidence max <= 5e-5 and the picked
tokens against the dump/ref. Tolerances are the original whole-step limits, not relaxed."""
import argparse, os, struct, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hy41_draft_diag as DG
import hy41_dfly_ref as R

D, M, KV, POOL = 3072, 7, 576, 4

def read_dump(path):
    f = open(path, 'rb'); assert f.read(8) == b'DFDMP1\0\0'
    hdr = struct.unpack('<7I', f.read(28))
    ci, arm, pos, m, nl, first, npools = hdr
    picked = np.frombuffer(f.read(M * 4), np.uint32).copy()
    conf = np.frombuffer(f.read(M * 4), np.float32).copy()
    hd = np.frombuffer(f.read(M * D * 4), np.float32).reshape(M, D).copy()
    tiles = np.frombuffer(f.read(nl * npools * KV * POOL * 2), np.uint16).reshape(nl, npools, KV, POOL).copy()
    own = np.zeros((nl, M, KV), np.float16)
    for il in range(nl):
        for s in range(M):
            p = pos + s; pool = p // POOL; slot = p % POOL
            row = tiles[il, pool - first, :, slot]
            own[il, s, :512] = row[:512].view(np.float16)
            inter = row[512:].view(np.float16)
            own[il, s, 512:544] = inter[0::2]
            own[il, s, 544:576] = inter[1::2]
    return dict(ci=ci, arm=arm, pos=pos, picked=picked, conf=conf, hd=hd, own=own)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--case', required=True); ap.add_argument('--ref', required=True)
    ap.add_argument('--dump', required=True)
    ap.add_argument('--slots', type=int, default=7)
    ap.add_argument('--rows', type=int, default=7)   # 3 for the r3 arms: the block is causal, later rows are not computed
    a = ap.parse_args()
    pos, bonus, head, rope, pools, cache = DG.load_dfin(a.case)
    hist = DG.hist_halves(cache, pos)
    d = read_dump(a.dump)
    if d['pos'] != pos: raise SystemExit('pos mismatch')
    fixed = [d['own'][i].astype(np.float64) for i in range(5)]
    W = DG.W64(); T = DG.T64()
    tr, hd = DG.run(np.float64, W, T, pos, bonus, head, hist, fixed=fixed)
    R.F = np.float64
    toks, conf, lows, logits = R.correct(W, T, hd, bonus, chunk=512)   # small output slices keep the verifier inside the 480 MiB light cap
    hl2 = DG.rel(d['hd'][:a.rows], hd[:a.rows])
    checkM = min(a.slots, M)
    cmax = float(np.max(np.abs(d['conf'][:checkM] - np.asarray(conf, np.float64)[:checkM])))
    tok_ok = bool(np.array_equal(np.asarray(toks, np.uint32)[:checkM], d['picked'][:checkM]))
    # also require the pick reference file
    _, rtoks, _ = None, None, None
    with open(a.ref, 'rb') as f:
        assert f.read(8) == b'DFRF1\0\0\0'
        rt = np.frombuffer(f.read(M * 4), np.uint32)
    ref_ok = bool(np.array_equal(rt[:checkM], d['picked'][:checkM]))
    ok = tok_ok and ref_ok and hl2 <= 2e-5 and cmax <= 5e-5
    print(f"VERIFY stored-rows case={d['ci']} arm={d['arm']} pos={pos} tokens={int(np.sum(rt[:checkM]==d['picked'][:checkM]))}/{checkM} "
          f"hidden_relL2={hl2:.3e} conf_max={cmax:.3e} hidden_limit=2e-5 conf_limit=5e-5 {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1

if __name__ == '__main__':
    raise SystemExit(main())

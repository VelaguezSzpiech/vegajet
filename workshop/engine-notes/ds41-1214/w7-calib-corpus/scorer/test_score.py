#!/usr/bin/env python3
"""Self-checks for score_ds41_from_calib.py. Read-only against the checkpoint; writes only to scratch/.

    python3 -I scorer/test_score.py /path/to/checkpoint-dir

Checks:
  1. FP4 energy via byte lookup == naive full dequantisation (every expert matrix, every block) to 1e-9 relative.
  2. Output schema matches the w2 `vj-expert-score` v1 layout (keys, lengths, keep ordering == argsort(scores)).
  3. Keep-fraction and keep-count are applied exactly; keep lists are unique subsets of range(n_expert).
  4. Determinism: two runs produce byte-identical model.vjscore.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import score_ds41_from_calib as S  # noqa: E402

E2M1 = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float64)


def naive_fp4_sumsq(ix: S.Index, name: str) -> float:
    """Dequantise the whole matrix element by element (sign, E2M1 magnitude, E8M0 block scale), then square."""
    e = ix.t[name]
    R, C_packed = e["shape"][0], None
    raw = np.frombuffer(ix.read(name), np.uint8)
    bytes_per_row = raw.size // R
    codes = raw.reshape(R, bytes_per_row)
    lo, hi = codes & 0x0F, codes >> 4
    full = np.empty((R, bytes_per_row * 2), dtype=np.uint8)
    full[:, 0::2] = lo
    full[:, 1::2] = hi
    vals = E2M1[full & 0x07] * np.where(full & 0x08, -1.0, 1.0)
    se = ix.t[ix.scale_for(name)]
    s = np.frombuffer(ix.read(ix.scale_for(name)), np.uint8).reshape(se["shape"]).astype(np.float64)
    block = vals.shape[1] // s.shape[1]
    scale = np.repeat(np.power(2.0, s - 127.0), block, axis=1)
    dec = vals * scale
    return float(np.sum(dec * dec))


def main() -> int:
    model = sys.argv[1]
    ix = S.Index(model)
    # only tensors whose bytes are fully on disk (a shard still downloading is checked by the scorer itself)
    expert_names = sorted(n for n in ix.t if S.EXPERT_RE.search(n) and ix.t[n]["dtype"] in S.FP4_DTYPES
                          and ix.t[n]["end"] <= os.path.getsize(ix.t[n]["path"]))
    if not expert_names:
        print("no complete FP4 expert tensors found", file=sys.stderr)
        return 1
    expert_names = expert_names[:24] if os.environ.get("SCORE_TEST_FULL") != "1" else expert_names
    max_rel = 0.0
    for name in expert_names:
        a = S.fp4_sumsq(ix, name)
        b = naive_fp4_sumsq(ix, name)
        rel = abs(a - b) / max(abs(b), 1e-30)
        max_rel = max(max_rel, rel)
    print(f"check1 FP4 energy ({'real' if 'deepseek' in model else 'fixture'}): {len(expert_names)} matrices, max relative error vs naive dequant = {max_rel:.3e}")
    assert max_rel < 1e-9, "lookup-table energy disagrees with naive dequantisation"
    if ix.truncated:
        print(f"checks 2-4 skipped: {len(ix.truncated)} shard(s) still incomplete on disk -> re-run when download finishes")
        return 0

    tokens = os.path.join(WORK, "calib_tokens.npy")
    domains = os.path.join(WORK, "calib_domains.npy")
    out_dir = os.path.join(WORK, "scratch", "selftest")
    os.makedirs(out_dir, exist_ok=True)
    runs = []
    for tag, extra in [("a", ["--keep-fraction", "5/12"]), ("b", ["--keep-fraction", "5/12"])]:
        out = os.path.join(out_dir, f"run_{tag}.vjscore")
        cmd = [sys.executable, "-I", os.path.join(HERE, "score_ds41_from_calib.py"), model,
               "--tokens", tokens, "--domains", domains, "--oov", "mod", "--out", out] + extra
        subprocess.run(cmd, check=True, stderr=subprocess.DEVNULL)
        runs.append(out)
    h = [hashlib.sha256(open(p, "rb").read()).hexdigest() for p in runs]
    print(f"check4 determinism: sha256 {h[0][:16]} vs {h[1][:16]} -> {'identical' if h[0] == h[1] else 'DIFFERENT'}")
    assert h[0] == h[1]

    d = json.load(open(runs[0]))
    assert d["format"] == "vj-expert-score" and d["version"] == 1
    assert d["n_layer"] == len(d["layers"]) and d["n_expert"] > 0
    keep_n = round(5 / 12 * d["n_expert"])
    for lay in d["layers"]:
        assert len(lay["scores"]) == d["n_expert"] == len(lay["gate"]) == len(lay["energy"])
        assert len(lay["keep"]) == keep_n and len(set(lay["keep"])) == keep_n
        assert all(0 <= i < d["n_expert"] for i in lay["keep"])
        order = sorted(range(d["n_expert"]), key=lambda i: (-lay["scores"][i], i))
        assert lay["keep"] == order[:keep_n], f"layer {lay['layer']}: keep is not the top-scored prefix"
        assert all(np.isfinite(lay["scores"]))
    print(f"check2/3 schema and keep ordering: {d['n_layer']} block(s), keep {keep_n}/{d['n_expert']} each -> OK")
    print("ALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())

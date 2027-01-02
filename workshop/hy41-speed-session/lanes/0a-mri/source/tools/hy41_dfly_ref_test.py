# SPDX-License-Identifier: AGPL-3.0-only
"""Checks of the DFly2.1 CPU reference. Synthetic target state (random cache rows), real draft weights.
Run: heavy.sh python3 -B tools/hy41_dfly_ref_test.py [--full]   (--full also runs a whole step against the real output matrix)"""
import sys

import numpy as np

sys.path.insert(0, __file__.rsplit("/", 1)[0])
import hy41_dfly_ref as R  # noqa: E402

F = np.float32
rng = np.random.default_rng(1)


def rel(a, b):
    return float(np.linalg.norm(a - b) / (np.linalg.norm(b) + 1e-30))


def randn(*shape, scale=1.0):
    return (rng.standard_normal(shape) * scale).astype(F)


def naive_attend(q, rows, mask, kvb, sinks):
    """Textbook form: expanded keys, one softmax with an extra logit of value zero. FP64."""
    q, rows, kvb, sinks = (np.asarray(v, np.float64) for v in (q, rows, kvb, sinks))
    o = np.zeros((len(q), R.H, R.VD))
    for h in range(R.H):
        k = np.concatenate([rows[:, :R.LAT] @ kvb[h, :R.NOPE].T, rows[:, R.LAT:]], axis=1)
        v = rows[:, :R.LAT] @ kvb[h, R.NOPE:].T
        for m in range(len(q)):
            vis = np.nonzero(mask[m])[0]
            s = np.append(k[vis] @ q[m, h] / 16, sinks[h])
            p = np.exp(s - s.max())
            o[m, h] = (p / p.sum())[:-1] @ v[vis]
    return o


def test_matrix_dims():
    t = R.Target.__new__(R.Target)
    t.base = 32
    for shape in ([R.D, t.vocab], [R.D, t.vocab, 1, 1]):
        t.t = {'output.weight': (shape, 30, 0)}
        assert t._tensor('output.weight', 30) == ([R.D, t.vocab], 32)
    for shape in ([R.D, t.vocab, 1, 2], [R.D, t.vocab + 1], [R.D, t.vocab, 1, 1, 1]):
        t.t = {'output.weight': (shape, 30, 0)}
        try:
            t.output(0, 1)
        except ValueError:
            continue
        raise AssertionError(shape)


def main():
    test_matrix_dims()
    w = R.Draft()
    assert len(w.info) == 91

    # rope against complex arithmetic
    x = randn(3, 64)
    pos = [0, 5, 100000]
    y = R.rope(x, pos)
    inv = R.THETA ** (-np.arange(32) / 32)
    z = (x[:, 0::2] + 1j * x[:, 1::2]) * np.exp(1j * np.outer(pos, inv))
    assert rel(y, np.concatenate([z.real, z.imag], axis=1).astype(F)) < 1e-6
    print("ok rope")

    # attention of the reference against the textbook form
    q = randn(3, R.H, 256)
    rows = randn(40, 576)
    mask = np.ones((3, 40), bool)
    mask[:, 37:] = np.tril(np.ones((3, 3), bool))
    p = "4.self_attn."
    kvb = w[p + "kv_b_proj.weight"].reshape(R.H, R.NOPE + R.VD, R.LAT)
    sinks = w[p + "learnable_sink_param"]
    o = R.attend(q, rows, mask, kvb, sinks)
    r = rel(o, naive_attend(q, rows, mask, kvb, sinks))
    assert r < 1e-5, r
    print("ok attention vs textbook, rel", r, " sinks", float(sinks.min()), float(sinks.max()))

    # backbone: causal block, key order of the history does not matter
    hist = [randn(64, 576) for _ in range(5)]
    e = randn(R.ROWS, R.D, scale=0.02)
    h = randn(R.D)
    xf = R.fuse(w, e, h)
    assert np.array_equal(xf[3:], e[3:]) and not np.array_equal(xf[0], e[0])
    hd, trace = R.backbone(w, xf, 64, hist)
    e2 = xf.copy()
    e2[4:] = randn(3, R.D, scale=0.02)
    hd2, _ = R.backbone(w, e2, 64, hist)
    assert rel(hd2[:4], hd[:4]) < 1e-6 and rel(hd2[4:], hd[4:]) > 1e-3
    perm = rng.permutation(64)
    hd3, _ = R.backbone(w, xf, 64, [c[perm] for c in hist])
    assert rel(hd3, hd) < 1e-4, rel(hd3, hd)
    hd4, _ = R.backbone(w, xf[:4], 64, hist)  # a shorter block gives the same first rows
    assert rel(hd4, hd[:4]) < 1e-5, rel(hd4, hd[:4])
    print("ok causal block, history order, shorter block; history order rel", rel(hd3, hd))

    class Fake:  # random embedding and output rows: the whole step without the GGUF
        vocab = 8192

        def embed(self, tok):
            return np.random.default_rng(tok).standard_normal(R.D).astype(F) * F(0.02)

        def output(self, lo, hi):
            return np.random.default_rng(10**6 + lo).standard_normal((hi - lo, R.D)).astype(F) * F(0.02)

    t = R.Target() if "--full" in sys.argv else Fake()
    out = R.draft_step(w, t, 1000, h, 64, hist)
    assert len(out["tokens"]) == 7 and all(0 <= c <= 1 for c in out["conf"])
    short = R.draft_step(w, t, 1000, h, 64, hist, rows=3)
    assert short["tokens"] == out["tokens"][:3]
    print("ok full step", "GGUF" if "--full" in sys.argv else "fake target", out["tokens"], [round(c, 3) for c in out["conf"]])
    unused = sorted(set(w.info) - w.used)
    assert not unused, unused
    print("ok all 91 tensors used")
    print("PASS")


if __name__ == "__main__":
    main()

# SPDX-License-Identifier: AGPL-3.0-only
"""Acceptance of DFly2.1 on our quant, teacher-forced on the CPU from a target dump of lane ref
(tokens.npy, head.npy [n,3072], kv_rows.npy [5,n,576], argmax.npy), n <= 2048 (every earlier cell is selected).
At anchor a the bonus token is argmax[a-1]; draft s is right if the target's greedy token at row s agrees.
Run: heavy.sh python3 -B tools/hy41_dfly_accept.py DUMPDIR [FIRST_ANCHOR [MAX_ANCHORS [OUT.npz]]]     (--self-test: no dump)"""
import os
import sys

os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
import numpy as np  # noqa: E402

sys.path.insert(0, __file__.rsplit("/", 1)[0])
import hy41_dfly_ref as R  # noqa: E402

F = np.float32
S = R.ROWS


class Cached(R.Draft):
    """Converted tensors are kept while the same group (layer or head part) is in use."""

    def __init__(self):
        super().__init__()
        self.group, self.kept = None, {}

    def __getitem__(self, name):
        g = name.split(".")[0]
        if g != self.group:
            self.group, self.kept = g, {}
        if name not in self.kept:
            self.kept[name] = super().__getitem__(name)
        return self.kept[name]


def drafts(w, tgt, anchors, bonus, heads, kv, block=4):
    """anchors [K], bonus [K], heads(a) -> target head of row a-1, kv(i, a) -> cache rows of positions < a."""
    if block < 1 or block * S > 32:
        raise ValueError('at most 32 real rows per product')
    K = len(anchors)
    x = []
    mask = tgt.embed(R.MASK)
    for a, b in zip(anchors, bonus):
        e = np.stack([tgt.embed(int(b))] + [mask] * (S - 1))
        x.append(R.fuse(w, e, heads(a)))
    res = [0] * K
    for i in range(R.LAYERS):
        for k, a in enumerate(anchors):
            x[k] = x[k] + res[k]
            res[k] = x[k]
            y, _ = R.layer_attention(w, i, x[k], a, kv(i, a))
            x[k] = y + res[k]
            res[k] = x[k]
            x[k] = R.layer_mlp(w, i, x[k])
    norm = w["final_norm.weight"]
    toks, conf = np.zeros((K, S), np.int64), np.zeros((K, S))
    for lo in range(0, K, block):
        hi = min(K, lo + block)
        hd = np.stack([R.rms(x[k] + res[k]) * norm for k in range(lo, hi)])     # [B,7,D]
        flat = hd.reshape(-1, R.D)
        base = np.empty((len(flat), tgt.vocab), F)
        for v in range(0, tgt.vocab, 4096):
            u = min(v + 4096, tgt.vocab)
            base[:, v:u] = flat @ tgt.output(v, u).T
        base = base.reshape(hi - lo, S, -1)
        p = "logit_correction."
        prev = [int(b) for b in bonus[lo:hi]]
        for s in range(S):
            u = np.stack([np.concatenate([R.rms(hd[k, s]) * w[p + "hidden_norm.weight"],
                                          R.rms(tgt.embed(prev[k])) * w[p + "embed_norm.weight"]]) for k in range(hi - lo)])
            low = (R.silu(u @ w[p + "gate_proj.weight"].T) * (u @ w[p + "up_proj.weight"].T)) @ w[p + "down_proj.weight"].T
            low = low * w[p + "slot_scale"][s]
            logits = base[:, s] + low @ w[p + "out_proj.weight"][:tgt.vocab].T
            prev = [int(t) for t in np.argmax(logits, axis=1)]
            c = np.concatenate([hd[:, s], low], axis=1) @ w["confidence_head.proj.weight"][0] + w["confidence_head.proj.bias"][0]
            toks[lo:hi, s], conf[lo:hi, s] = prev, 1 / (1 + np.exp(-c.astype(np.float64)))
    return toks, conf


def report(anchors, toks, conf, truth):
    """truth [K,S]: the target's greedy token of each draft row."""
    ok = toks == truth
    run = np.cumprod(ok, axis=1)
    reach = np.concatenate([np.ones((len(ok), 1)), run[:, :-1]], axis=1)
    cond = run.sum(0) / np.maximum(reach.sum(0), 1)
    tau = 1 + run.sum(1).mean()
    print("MEASURED CPU reference (pre-cache F32 rows) over %d anchors: mean tokens per step with 7 drafts %.2f" % (len(ok), tau))
    print("  match of slot s given all before:", [round(float(c), 3) for c in cond])
    print("  tokens per step by draft length L:", [round(float(1 + run[:, :L].sum(1).mean()), 2) for L in range(8)])
    print("  mean confidence of those slots:  ", [round(float((conf[:, s] * reach[:, s]).sum() / max(reach[:, s].sum(), 1)), 3) for s in range(S)])
    bins = np.linspace(0, 1, 6)
    m = reach.astype(bool)
    for a, b in zip(bins[:-1], bins[1:]):
        sel = m & (conf >= a) & (conf < b + (b == 1))
        if sel.sum():
            print("  confidence %.1f..%.1f: matched %.3f of %d" % (a, b, ok[sel].mean(), sel.sum()))


def main():
    w = Cached()
    if sys.argv[1] == "--self-test":
        class Fake:
            vocab = 8192

            def embed(self, t):
                return np.random.default_rng(t).standard_normal(R.D).astype(F) * F(0.02)

            def output(self, lo, hi):
                return np.random.default_rng(10**6 + lo).standard_normal((hi - lo, R.D)).astype(F) * F(0.02)

        rng = np.random.default_rng(3)
        rows = rng.standard_normal((5, 40, 576)).astype(F)
        head = rng.standard_normal((40, R.D)).astype(F)
        anchors, bonus = [9, 30], [100, 200]
        t, c = drafts(w, Fake(), anchors, bonus, lambda a: head[a - 1], lambda i, a: rows[i, :a], block=1)
        for k, a in enumerate(anchors):
            one = R.draft_step(R.Draft(), Fake(), bonus[k], head[a - 1], a, [rows[i, :a] for i in range(5)])
            assert list(t[k]) == one["tokens"] and np.allclose(c[k], one["conf"], atol=1e-4), (t[k], one["tokens"])
        report(anchors, t, c, t)
        print("PASS")
        return
    d = sys.argv[1]
    tokens, head, kv, am = (np.load(os.path.join(d, n + ".npy"), mmap_mode="r") for n in ("tokens", "head", "kv_rows", "argmax"))
    n = len(head)
    if not (S < n <= 2048 and kv.shape == (5, n, 576) and head.shape == (n, R.D) and len(am) >= n and len(tokens) >= n):
        raise ValueError('invalid teacher-forced dump shape')
    first = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    last = n - S                                        # rows a..a+6 need their greedy tokens
    limit = int(sys.argv[3]) if len(sys.argv) > 3 else n
    if not 1 <= first <= last or limit < 1:
        raise ValueError('invalid first anchor or limit')
    anchors = list(range(first, last + 1))
    # teacher forced: the history is only the target's own path where tokens[p+1] == argmax[p]
    anchors = [a for a in anchors if np.all(am[a - 1:a + S] >= 0)
               and all(tokens[a + m] == am[a + m - 1] for m in range(S))]
    if not anchors:
        raise ValueError('no anchor lies on a greedy stretch')
    if len(anchors) > limit:
        anchors = [anchors[i * len(anchors) // limit] for i in range(limit)]
    bonus = [int(am[a - 1]) for a in anchors]
    truth = np.array([[am[a + m] for m in range(S)] for a in anchors])
    toks, conf = drafts(w, R.Target(), anchors, bonus, lambda a: np.array(head[a - 1]), lambda i, a: np.array(kv[i, :a]))
    if len(sys.argv) > 4:
        np.savez(sys.argv[4], anchors=anchors, tokens=toks, conf=conf, truth=truth)
    report(anchors, toks, conf, truth)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Build one DFly2.1 draft-step input (.dfin) and its CPU reference (.dfref) for tools/hy41_draft_block.

Case: bonus token b at position a, target head output h of position a-1, sparse cache rows of layers
25,29,33,37,41 for positions < a, pool list from core block_pools, rope for a..a+6.  The reference is
tools/hy41_dfly_ref.py with the kernel's FP16 cache storage: every cache row (history and the block's
own rows) is rounded to FP16 before attention, as the card kernel does.

  hy41_draft_inputs.py --outdir DIR [--short-pos 1] [--long-pos 2048] [--seed 5]
Short case uses the reference golden (draft_en npy if complete, else en.hyg at pos 1/16 available rows).
Long case uses a deterministic synthetic cache of `pos` rows (all 512+2 pools)."""
import argparse, json, os, struct, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hy41_dfly_ref as R

EX = "/srv/dev-bulk/builds/hy41/ref/golden/exact"
M, POOL, D, KV = 7, 4, 3072, 576


def layer_attention_f16(w, i, x, a, hist):
    """hy41_dfly_ref.layer_attention with the draft block's own cache rows rounded to FP16 like the kernels."""
    p = f"{i}.self_attn."
    n = R.rms(x) * w[f"{i}.input_layernorm.weight"]
    pos = a + np.arange(len(x))
    q, own = R.q_kv(w, i, n, pos)
    own = own.astype(np.float16).astype(np.float32)            # kernel append stores FP16 cache rows
    rows = np.concatenate([hist, own])
    mask = np.ones((len(x), len(hist) + len(x)), bool)
    mask[:, len(hist):] = np.tril(np.ones((len(x), len(x)), bool))
    o = R.attend(q, rows, mask, w[p + "kv_b_proj.weight"].reshape(R.H, R.NOPE + R.VD, R.LAT), w[p + "learnable_sink_param"])
    gate = n @ w[p + "linear_gate.weight"].T
    o = o.reshape(len(x), R.H * R.VD) * (R.F(1) / (R.F(1) + np.exp(-gate)))
    y = R.rms(o @ w[p + "o_proj.weight"].T) * w[p + "post_proj_norm.weight"]
    return y, own


def pools_for(pos):
    n = min(512, (pos + 3) // 4)
    if (pos + 3) // 4 > 0 and n == 0: n = 1
    sel = list(range(n))
    if sel[-1] != (pos - 1) // 4: raise ValueError("anchor pool")
    last = (pos + M - 1) // 4
    sel += list(range(sel[-1] + 1, last + 1))
    return sel


def rope_table(pos, m):
    inv = R.THETA ** (-np.arange(32, dtype=np.float64) / 32)
    out = np.zeros((m, 64), np.float32)
    for j in range(m):
        phi = float(pos + j) * inv
        out[j, 0::2] = np.cos(phi).astype(np.float32)
        out[j, 1::2] = np.sin(phi).astype(np.float32)
    return out


def write_case(path, pos, bonus, head, rope, pools, cache_half):
    with open(path, "wb") as f:
        f.write(b"DFIN1\0\0\0")
        cap = len(pools) * POOL
        f.write(struct.pack("<9I", pos, bonus, M, cap, 5, 0, 0, 0, len(pools)))
        f.write(np.asarray(head, np.float32).tobytes())
        f.write(np.asarray(rope, np.float32).tobytes())
        f.write(np.asarray(pools, np.uint32).tobytes())
        f.write(np.asarray(cache_half, np.uint16).tobytes())


def write_ref(path, toks, conf, hd):
    with open(path, "wb") as f:
        f.write(b"DFRF1\0\0\0")
        f.write(np.asarray(toks, np.uint32).tobytes())
        f.write(np.asarray(conf, np.float32).tobytes())
        f.write(np.asarray(hd, np.float32).tobytes())


def build_one(w, tgt, pos, bonus, head, hist_halves, outdir, name, golden_compare=None):
    """hist_halves: [5][pos,576] F32 with k_pe in halves order; rounded to FP16 first."""
    hist = [np.asarray(h, np.float32).astype(np.float16).astype(np.float32) for h in hist_halves]
    poles = pools_for(pos)
    cap = len(poles) * POOL
    if cap < pos + M: raise ValueError("capacity")
    # tiled FP16 cache [5][tiles][576][4]
    cache = np.zeros((5, cap // POOL, KV, POOL), np.float16)
    for il in range(5):
        for p in range(pos):
            lat = hist[il][p, :512]
            kp = hist[il][p, 512:]                       # halves order
            inter = np.empty(64, np.float32)
            inter[0::2] = kp[:32]
            inter[1::2] = kp[32:]
            row = np.concatenate([lat, inter]).astype(np.float16)
            cache[il, p // POOL, :, p % POOL] = row
    rope = rope_table(pos, M)
    # reference
    local_w = {}
    class W(dict):
        def __getitem__(self, k):
            if k not in local_w: local_w[k] = R.Draft.__getitem__(w, k)
            return local_w[k]
    # do not cache (would hold every matrix); the reference loads one matrix at a time
    R.layer_attention = layer_attention_f16
    # The reference's own attention applies the FP16 rounding inside layer_attention (patched above).
    res = R.draft_step(w, tgt, bonus, head, pos, hist)
    toks = [int(x) for x in res["tokens"]]
    conf = [float(x) for x in res["conf"]]
    hd = np.asarray(res["hd"], np.float32)
    # the cache histories must be FP16-representable (already rounded above)
    for il in range(5):
        if not np.array_equal(hist[il], hist[il].astype(np.float16).astype(np.float32)): raise ValueError("hist")
    os.makedirs(outdir, exist_ok=True)
    write_case(os.path.join(outdir, name + ".dfin"), pos, bonus, head, rope, poles, cache.view(np.uint16).reshape(-1))
    write_ref(os.path.join(outdir, name + ".dfref"), toks, conf, hd.reshape(-1))
    print(f"{name}: pos={pos} bonus={bonus} pools={len(poles)} cap={cap} tokens={toks}")
    if golden_compare is not None:
        gl = [g for g in golden_compare if g is not None]
        got = [toks[i] == int(golden_compare[i]) for i in range(len(gl))]
        print(f"  against golden argmax {len(gl)} available slots: {sum(got)}/{len(gl)} {toks} vs {golden_compare}")
    return toks, conf, hd


def golden_short(pos):
    npy = os.path.join(EX, "draft_en")
    if os.path.exists(os.path.join(npy, "head.npy")):
        tok = np.load(os.path.join(npy, "tokens.npy"))
        head = np.load(os.path.join(npy, "head.npy"))
        rows = np.load(os.path.join(npy, "kv_rows.npy"))      # [5,n,576]
        if pos < len(head):
            return (int(tok[pos]), np.asarray(head[pos - 1], np.float32), [rows[i, :pos].copy() for i in range(5)],
                    [int(tok[pos + 1 + j]) for j in range(M)])
    # en.hyg records exist at positions 0, 1, 16 (draft golden still growing)
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import hy41_golden as G
    d = G.read(os.path.join(EX, "en.hyg"))
    toks = np.concatenate([d[("tokens", -1, -1)].ravel(), d[("greedy", -1, -1)].ravel()]) if ("greedy", -1, -1) in d else d[("tokens", -1, -1)].ravel()
    if pos not in (1,):
        raise RuntimeError(f"short pos {pos} needs draft_en npy or an en.hyg position; en.hyg has 0,1,16")
    if ("result_norm", -1, 0) not in d or ("kv_cmpr", 25, 0) not in d: raise RuntimeError("en.hyg lacks position 0")
    head = np.asarray(d[("result_norm", -1, 0)], np.float32).ravel()
    rows = []
    for l in (25, 29, 33, 37, 41):
        lat = np.asarray(d[("kv_cmpr", l, 0)], np.float32).ravel()
        kp = np.asarray(d[("k_pe", l, 0)], np.float32).ravel()
        rows.append(np.concatenate([lat, kp])[None, :])
    # teacher-forced state at position pos-1: the greedy bonus token is argmax[pos-1]
    bonus = int(np.asarray(d[("argmax", -1, pos - 1)]).ravel()[0])
    nxt = []
    for j in range(M):
        key = ("argmax", -1, pos + j)
        nxt.append(int(np.asarray(d[key]).ravel()[0]) if key in d else None)
    return bonus, head, rows, nxt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--short-pos", type=int, default=1)
    ap.add_argument("--long-pos", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--skip-long", action="store_true")
    args = ap.parse_args()
    w, tgt = R.Draft(), R.Target()
    bonus, head, rows, nxt = golden_short(args.short_pos)
    build_one(w, tgt, args.short_pos, bonus, head, rows, args.outdir, "short", nxt)
    if not args.skip_long:
        pos = args.long_pos
        rng = np.random.default_rng(args.seed)
        rows = []
        for il in range(5):
            lat = rng.standard_normal((pos, 512), dtype=np.float32) * 0.35
            kp = rng.standard_normal((pos, 64), dtype=np.float32) * 0.35
            rows.append(np.concatenate([lat, kp], axis=1))
        head = (rng.standard_normal(D, dtype=np.float32) * 1.0).astype(np.float32)
        bonus = 1000 + args.seed
        build_one(w, tgt, pos, bonus, head, rows, args.outdir, "long")


if __name__ == "__main__":
    main()

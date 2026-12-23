# SPDX-License-Identifier: AGPL-3.0-only
"""Sparse-attention parity: kernels (emu or gpu) against an independent numpy reference.

usage: test_attn.py --backend emu|gpu [--hsaco PATH] [--repeat N]
Cases are (M, positions already cached, local heads, topk).
"""
import argparse
import sys

import numpy as np

import backend as B

D, ID, IH, KV, IK, QR, CHUNK = 256, 128, 4, 528, 132, 264, 128


def quant(x, block):
    """Symmetric int8 per `block` elements, fp32 arithmetic as in the kernels."""
    x = x.astype(np.float32).reshape(-1, block)
    amax = np.abs(x).max(1)
    sc = amax * np.float32(1.0 / 127.0)
    inv = np.where(amax > 0, np.float32(127.0) / np.where(amax > 0, amax, 1), 0).astype(np.float32)
    return np.rint(x * inv[:, None]).astype(np.int8), sc


def deq(x, block):
    q, s = quant(x, block)
    return q.astype(np.float64) * s.astype(np.float64)[:, None]


def run(be, M, pos, nh, topk, seed=3, repeat=1, check=True):
    rng = np.random.default_rng(seed)
    n = pos + M
    nmax = (n + 63) // 64 * 64
    times = {}

    def go(name, args, grid, block):
        kw = {"repeat": repeat} if be.name == "gpu" else {}
        times[name] = be.launch(name, args, grid, block, **kw)

    def rnd(*shape, s=1.0):
        return (rng.standard_normal(shape) * s).astype(np.float32)

    # history rows already in the caches, then M new tokens appended by the kernels
    k_all, v_all, ik_all = rnd(n, D), rnd(n, D), rnd(n, ID)
    kv = np.zeros((n, KV), np.uint8)
    ikey = np.zeros((n, IK), np.uint8)
    for i in range(pos):
        (qk, sk), (qv, sv) = quant(k_all[i], 128), quant(v_all[i], 128)
        kv[i] = np.concatenate([qk.ravel().view(np.uint8), qv.ravel().view(np.uint8), sk.view(np.uint8), sv.view(np.uint8)])
        qi, si = quant(ik_all[i], 128)
        ikey[i] = np.concatenate([qi.ravel().view(np.uint8), si.view(np.uint8)])
    dkv, dikey = be.alloc(kv), be.alloc(ikey)

    q = rnd(M, nh, D, s=1.5)
    iq, wp = rnd(M, IH, ID), rnd(M, IH, s=20.0)
    dk, dv = be.alloc(k_all[pos:]), be.alloc(v_all[pos:])
    go("vj_m5n_kv_append", B.pack_args(("P", dk), ("P", dv), ("P", dkv), ("I", pos)), (4, M), 64)
    dq = be.alloc(q)
    dqr = be.alloc(np.zeros((M, nh, QR), np.uint8))
    go("vj_m5n_attn_q", B.pack_args(("P", dq), ("P", dqr)), (2, M * nh), 64)

    dik, diq, dwp = be.alloc(ik_all[pos:]), be.alloc(iq), be.alloc(wp)
    diqr = be.alloc(np.zeros((M, IH, IK), np.uint8))
    diw = be.alloc(np.zeros((M, IH), np.float32))
    go("vj_m5n_idx_prep", B.pack_args(("P", dik), ("P", diq), ("P", dwp), ("P", dikey), ("P", diqr), ("P", diw),
                                      ("I", pos)), (M,), 256)
    dscore = be.alloc(np.zeros((M, nmax), np.float32))
    go("vj_m5n_idx_score", B.pack_args(("P", dikey), ("P", diqr), ("P", diw), ("P", dscore), ("I", pos), ("I", nmax)),
       (M, (n + 63) // 64), 64)
    dsel = be.alloc(np.zeros((M, 2048), np.uint32))
    go("vj_m5n_idx_select", B.pack_args(("P", dscore), ("P", dsel), ("I", pos), ("I", nmax), ("I", topk)), (M,), 256)

    nchunk = (min(n, topk) + CHUNK - 1) // CHUNK
    part = be.alloc(np.zeros((M, nchunk, nh, D), np.float32))
    stat = be.alloc(np.zeros((M, nchunk, nh, 2), np.float32))
    go("vj_m5n_attn_chunk", B.pack_args(("P", dqr), ("P", dkv), ("P", dsel), ("P", part), ("P", stat), ("I", pos),
                                        ("I", nh), ("I", nchunk), ("I", topk)), (M, nchunk), 256)
    dout = be.alloc(np.zeros((M, nh, D), np.float32))
    go("vj_m5n_attn_merge", B.pack_args(("P", part), ("P", stat), ("P", dout), ("I", pos), ("I", nh), ("I", nchunk),
                                        ("I", topk)), (nh, M), 256)
    out, sel, score = be.read(dout), be.read(dsel), be.read(dscore)

    err = errf = 0.0
    if check:
        ikq = deq(ik_all, 128)
        kq, vq = deq(k_all, 128).reshape(n, D), deq(v_all, 128).reshape(n, D)
        for t in range(M):
            vis = pos + t + 1
            qi = deq(iq[t], 128)
            w = wp[t].astype(np.float64) / np.sqrt(512.0)
            ref_score = np.maximum(ikq[:vis] @ qi.T, 0) @ w
            np.testing.assert_allclose(score[t, :vis], ref_score, rtol=2e-6, atol=2e-5)
            if vis > topk:
                got = sel[t, :topk].astype(np.int64)
                assert np.all(np.diff(got) > 0) and got[-1] < vis
                # selection checked on the device's own scores (ties by lowest position)
                want = np.sort(np.lexsort((np.arange(vis), -score[t, :vis]))[:topk])
                np.testing.assert_array_equal(got, want)
                keys = got
            else:
                keys = np.arange(vis)
            qq = deq(q[t], 128).reshape(nh, D)
            for h in range(nh):
                s = kq[keys] @ qq[h] / 16.0
                p = np.exp(s - s.max())
                ref = p @ vq[keys] / p.sum()
                err = max(err, np.linalg.norm(out[t, h] - ref) / np.linalg.norm(ref))
                sf = k_all[keys].astype(np.float64) @ q[t, h] / 16.0
                pf = np.exp(sf - sf.max())
                rf = pf @ v_all[keys] / pf.sum()
                errf = max(errf, np.linalg.norm(out[t, h] - rf) / np.linalg.norm(rf))
    print(f"[{be.name}] M={M} pos={pos} nh={nh} topk={topk} nchunk={nchunk} rel_err vs q8-ref {err:.2e} "
          f"vs float-ref {errf:.2e}")
    if be.name == "gpu":
        print("  us:", {k.replace("vj_m5n_", ""): round(v * 1e6, 1) for k, v in times.items()})
    assert err < 2e-5


def run_layernorm(be):
    rng = np.random.default_rng(5)
    for dim, n in ((128, 3), (3072, 2)):
        x = (rng.standard_normal((n, dim)) * 2 + 0.3).astype(np.float32)
        w, b = rng.standard_normal(dim).astype(np.float32), rng.standard_normal(dim).astype(np.float32)
        out = be.alloc(np.zeros((n, dim), np.float32))
        dx, dw, db = be.alloc(x), be.alloc(w), be.alloc(b)
        be.launch("vj_m5n_layernorm", B.pack_args(("P", dx), ("P", dw), ("P", db), ("P", out), ("I", dim), ("f", 1e-6)),
                  (n,), 256)
        x64 = x.astype(np.float64)
        ref = (x64 - x64.mean(1, keepdims=True)) / np.sqrt(x64.var(1, keepdims=True) + 1e-6) * w + b
        np.testing.assert_allclose(be.read(out), ref, rtol=2e-5, atol=2e-5)
    print(f"[{be.name}] layernorm ok")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="emu", choices=["emu", "gpu"])
    ap.add_argument("--hsaco", nargs="*", default=[])
    ap.add_argument("--work", default="/tmp/m5n-emu")
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--cases", default="1,0,6,2048;1,200,5,2048;1,999,6,256;4,500,6,256;3,70,5,64")
    a = ap.parse_args()
    be = B.Emu(a.work) if a.backend == "emu" else B.Gpu(a.hsaco)
    run_layernorm(be)
    for case in a.cases.split(";"):
        M, pos, nh, topk = map(int, case.split(","))
        run(be, M, pos, nh, topk, repeat=a.repeat)
    print("PASS")


if __name__ == "__main__":
    sys.exit(main())

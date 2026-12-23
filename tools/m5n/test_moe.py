# SPDX-License-Identifier: AGPL-3.0-only
"""Latent-MoE parity: kernels (emu or gpu) against an independent numpy reference on synthetic experts.

usage: test_moe.py --backend emu|gpu [--M 1,4,7] [--hs 1536] [--hsaco PATH] [--work DIR]
"""
import argparse
import os
import subprocess
import sys

import numpy as np

import backend as B

LUT = np.array([0, 1, 2, 3, 4, 6, 8, 12], np.float64)
E, K, LAT = 512, 10, 768
ITEM = 4
GGUF = None  # (file, checker binary, layer, rank): experts come from the packer's loader instead of the RNG
NCHUNK = 4


def decode_bank(codes, d, R, Cc):
    nib = np.stack([(codes >> (4 * k)) & 15 for k in range(8)], -1).reshape(R, Cc).astype(np.int64)
    w = LUT[nib & 7] * np.where(nib & 8, -1.0, 1.0)
    scale = np.where(d > 0, np.ldexp(1.0, d.astype(np.int64) - 128), 0.0)
    return w * np.repeat(scale.reshape(R, Cc // 32), 32, axis=1)


def make_expert(rng, R, Cc):
    codes = rng.integers(0, 2**32, R * Cc // 8, dtype=np.uint64).astype(np.uint32)
    d = rng.integers(119, 124, R * Cc // 32).astype(np.uint8)  # 2^-9 .. 2^-5
    d[::97] = 0  # zero blocks
    d[1::101] = 63  # the real checkpoint reaches 2^-65
    return codes, d


def loaded_expert(which, e, R, Cc):
    path, tool, layer, rank = GGUF
    out = os.path.join(os.path.dirname(tool), "expert.bin")
    name = f"blk.{layer}.ffn_{which}_exps.weight"
    subprocess.check_call([tool, path, "dump", name, str(rank), str(e), out], stdout=subprocess.DEVNULL)
    img = np.fromfile(out, np.uint8)
    codes = img[:R * Cc // 2].view(np.uint32).copy()
    return codes, img[R * Cc // 2:R * Cc // 2 + R * Cc // 32].copy()


def q8_blocks(x):
    """Per-32 symmetric int8 exactly as the kernels do it (fp32 arithmetic)."""
    x = x.astype(np.float32).reshape(-1, 32)
    amax = np.abs(x).max(1)
    sc = amax * np.float32(1.0 / 127.0)
    inv = np.where(amax > 0, np.float32(127.0) / np.where(amax > 0, amax, 1), 0).astype(np.float32)
    q = np.rint(x * inv[:, None]).astype(np.int8)
    return q, sc


def split(q):
    return q.reshape(-1, 8)[:, [0, 2, 4, 6, 1, 3, 5, 7]].reshape(q.size)


def crelu2(x):
    c = 16.0 * np.tanh(np.maximum(x, 0) / 16.0)
    return c * c


def ref_router(logits, bias):
    sig = (1.0 / (1.0 + np.exp(-logits.astype(np.float32)))).astype(np.float32)
    key = sig + bias
    ids = np.stack([np.lexsort((np.arange(E), -k))[:K] for k in key])
    s = np.take_along_axis(sig, ids, 1)
    return ids, s / s.sum(1, keepdims=True) * np.float32(3.16)


def run(be, M, hs, seed=1, nchunk=None, repeat=1, check=True):
    nchunk = nchunk or NCHUNK
    rng = np.random.default_rng(seed)
    logits = rng.standard_normal((M, E)).astype(np.float32) * 2
    bias = (rng.standard_normal(E) * 0.05).astype(np.float32)
    if GGUF:
        bias[:64] += 10.0  # the twin only fills experts 0..63
    ids_ref, w_ref = ref_router(logits, bias)
    used = sorted(set(ids_ref.ravel().tolist()))

    w1_stride = (768 * hs // 2 + hs * 24 + 255) // 256 * 256
    w2_stride = w1_stride
    w1 = np.zeros(E * w1_stride, np.uint8)
    w2 = np.zeros(E * w2_stride, np.uint8)
    W1, W2 = {}, {}
    for e in used:
        for bank, store, stride, R, Cc, out in ((w1, W1, w1_stride, hs, LAT, None), (w2, W2, w2_stride, LAT, hs, None)):
            codes, d = loaded_expert("up" if bank is w1 else "down", e, R, Cc) if GGUF else make_expert(rng, R, Cc)
            off = e * stride
            bank[off:off + R * Cc // 2] = codes.view(np.uint8)
            bank[off + R * Cc // 2:off + R * Cc // 2 + d.nbytes] = d.view(np.uint8)
            store[e] = decode_bank(codes, d, R, Cc)

    z = (rng.standard_normal((M, LAT)) * 0.7).astype(np.float32)

    dlogits, dbias = be.alloc(logits), be.alloc(bias)
    dids, dw = be.alloc(np.zeros((M, K), np.int32)), be.alloc(np.zeros((M, K), np.float32))
    times = {}

    def go(name, args, grid, block):
        kw = {"repeat": repeat} if be.name == "gpu" else {}
        times[name] = be.launch(name, args, grid, block, **kw)

    cap = min(K * M, E + (K * M + ITEM - 1) // ITEM)
    ditems = be.alloc(np.zeros((cap, 8), np.uint32))
    dtokref = be.alloc(np.zeros((M, K), np.uint32))
    dn = be.alloc(np.zeros(1, np.uint32))
    fused = M == 1
    go("vj_m5n_router_topk", B.pack_args(("P", dlogits), ("P", dbias), ("P", dids), ("P", dw), ("f", 3.16),
                                         ("P", ditems if fused else None), ("P", dtokref if fused else None),
                                         ("P", dn if fused else None)), (M,), 64)
    ids, w = be.read(dids), be.read(dw)
    for t in range(M):
        assert sorted(ids[t]) == sorted(ids_ref[t]), f"router ids token {t}"
        order = [list(ids_ref[t]).index(i) for i in ids[t]]
        np.testing.assert_allclose(w[t], w_ref[t][order], rtol=2e-6)

    if not fused:
        go("vj_m5n_router_plan", B.pack_args(("P", dids), ("P", ditems), ("P", dtokref), ("P", dn), ("I", M)), (1,), 256)
    n = int(be.read(dn)[0])
    items, tokref = be.read(ditems), be.read(dtokref)
    for t in range(M):
        for k in range(K):
            it, slot = divmod(int(tokref[t, k]), ITEM)
            assert it < n and items[it, 0] == ids[t, k] and items[it, 2 + slot] == t and slot < items[it, 1]
    assert items[:n, 1].sum() == M * K

    dz = be.alloc(z)
    dzq, dzs = be.alloc(np.zeros((M, LAT), np.int8)), be.alloc(np.zeros((M, LAT // 32), np.float32))
    go("vj_m5n_quant", B.pack_args(("P", dz), ("P", dzq), ("P", dzs), ("I", LAT), ("I", 0), ("I", 1)), (LAT // 64, M), 64)
    zq_ref = [q8_blocks(z[t]) for t in range(M)]
    zq, zs = be.read(dzq), be.read(dzs)
    for t in range(M):
        np.testing.assert_array_equal(zq[t], split(zq_ref[t][0].reshape(-1)))
        np.testing.assert_allclose(zs[t], zq_ref[t][1], rtol=1e-6)

    dw1, dw2 = be.alloc(w1), be.alloc(w2)
    dh = be.alloc(np.zeros((cap, ITEM, hs), np.int8))
    dhs = be.alloc(np.zeros((cap, ITEM, hs // 32), np.float32))
    go("vj_m5n_moe_up", B.pack_args(("P", dw1), ("Q", w1_stride), ("P", ditems), ("P", dn), ("P", dzq), ("P", dzs),
                                    ("P", dh), ("P", dhs), ("I", hs)), (cap, (hs + 63) // 64), 256)
    part = be.alloc(np.zeros((cap, ITEM, nchunk, LAT), np.float32))
    go("vj_m5n_moe_down", B.pack_args(("P", dw2), ("Q", w2_stride), ("P", ditems), ("P", dn), ("P", dh), ("P", dhs),
                                      ("P", part), ("I", hs), ("I", nchunk)), (cap, LAT // 64, nchunk), 256)
    dlat = be.alloc(np.zeros((M, LAT), np.float32))
    go("vj_m5n_moe_reduce", B.pack_args(("P", part), ("P", dtokref), ("P", dw), ("P", dlat), ("I", nchunk)), (LAT // 64, M), 64)
    lat = be.read(dlat)

    gamma = (1 + 0.1 * rng.standard_normal(LAT)).astype(np.float32)
    dg, dout = be.alloc(gamma), be.alloc(np.zeros((M, LAT), np.float32))
    go("vj_m5n_moe_norm", B.pack_args(("P", dlat), ("P", dg), ("P", dout), ("I", 1), ("I", M), ("f", 1e-5)), (M,), 256)
    out = be.read(dout)

    # Stored int8 hidden states against the reference: only single-step rounding differences (tanh ulps) allowed.
    h_dev, hs_dev = be.read(dh), be.read(dhs)
    worst, diffs, total = 0, 0, 0
    for i in range(0, n, max(1, n // 64)) if check else []:
        e = int(items[i, 0])
        for slot in range(int(items[i, 1])):
            t = int(items[i, 2 + slot])
            zz = zq_ref[t][0].astype(np.float64) * zq_ref[t][1][:, None]
            hq, hsc = q8_blocks(crelu2(W1[e] @ zz.reshape(-1)))
            delta = np.abs(h_dev[i, slot].astype(int) - split(hq.reshape(-1)).astype(int))
            worst, diffs, total = max(worst, int(delta.max())), diffs + int((delta > 0).sum()), total + delta.size
            np.testing.assert_allclose(hs_dev[i, slot], hsc, rtol=1e-6)
    assert not check or worst <= 1 and diffs <= total * 1e-4, (worst, diffs, total)

    errs = []
    err_q8 = err_float = 0.0
    for t in range(M if check else 0):
        r_q = np.zeros(LAT)
        r_f = np.zeros(LAT)
        for k in range(K):
            e = int(ids[t, k])
            zz = zq_ref[t][0].astype(np.float64) * zq_ref[t][1][:, None]
            h = crelu2(W1[e] @ zz.reshape(-1))
            hq, hsc = q8_blocks(h)
            r_q += float(w[t, k]) * (W2[e] @ (hq.astype(np.float64) * hsc[:, None]).reshape(-1))
            r_f += float(w[t, k]) * (W2[e] @ crelu2(W1[e] @ z[t].astype(np.float64)))
        norm = np.linalg.norm(r_q)
        errs.append(np.linalg.norm(lat[t] - r_q) / norm)
        err_q8 = max(errs)
        err_float = max(err_float, np.linalg.norm(lat[t] - r_f) / np.linalg.norm(r_f))
        want = gamma * lat[t] / np.sqrt(np.mean(lat[t].astype(np.float64) ** 2) + 1e-5)
        np.testing.assert_allclose(out[t], want, rtol=3e-6, atol=1e-6)
    print(f"[{be.name}] M={M} hs={hs} items={n} latent rel_err vs q8-ref max {err_q8:.3e} median {np.median(errs or [0]):.1e}  "
          f"vs float-ref {err_float:.3e}  h int8 off-by-one {diffs}/{total}")
    if be.name == "gpu":
        print("  us:", {k.replace("vj_m5n_", ""): round(v * 1e6, 1) for k, v in times.items()})
    assert not check or (np.median(errs) < 1e-6 and err_q8 < 2e-3)
    return lat


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="emu", choices=["emu", "gpu"])
    ap.add_argument("--M", default="1,4,7")
    ap.add_argument("--hs", default="1408,1280")
    ap.add_argument("--hsaco", nargs="*", default=[])
    ap.add_argument("--work", default="/tmp/m5n-emu")
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--nchunk", default="4")
    ap.add_argument("--no-check", dest="check", action="store_false")
    ap.add_argument("--gguf", dest="ggufs", nargs=4, metavar=("FILE", "CHECKER", "LAYER", "RANK"))
    a = ap.parse_args()
    global GGUF
    GGUF = a.ggufs
    be = B.Emu(a.work) if a.backend == "emu" else B.Gpu(a.hsaco)
    for hs in map(int, a.hs.split(",")):
        for M in map(int, a.M.split(",")):
            for nc in map(int, a.nchunk.split(",")):
                run(be, M, hs, repeat=a.repeat, nchunk=nc, check=a.check)
    print("PASS")


if __name__ == "__main__":
    sys.exit(main())

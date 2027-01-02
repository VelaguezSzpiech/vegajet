#!/usr/bin/env python3
"""Reconciliation probe: expert-codec error on IDENTICAL inputs (w20/w23 protocol, real weights).

w20 measured the routed-expert FFN error at ~66 % relL2 (Recipe B) vs ~32 % (Recipe D);
w23 then measured a single `layers.2` block output at 0.9969 / 0.9973 cosine for the *whole*
trunk-w4 + recipe combo. Those two cannot both be right unless the FFN is a small part of the
block output, so this probe measures the expert FFN directly on real weights with the real
model code path, holding the input fixed:

  x = golden `prefill.L1.ffn_in` (real layer 2's FFN input, 16 real tokens)
  y_native / y_B / y_D = layer 2 MoE forward with native FP4, Recipe B, Recipe D experts

Run: nice -n 10 /srv/dev/opt/venvs/ds41-ref/bin/python -I reconcile_expert_ffn.py
"""
import json
import os
import sys
import time

for _v in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"):
    os.environ[_v] = ""

sys.dont_write_bytecode = True
WORK = os.path.dirname(os.path.abspath(__file__))
W17 = "/srv/dev-bulk/builds/vj-ds41-1214/w17-modelpy-cpu-ref"
sys.path.insert(0, W17)
sys.path.insert(0, WORK)

import numpy as np
import torch

import eval_realslice_9layer as E  # reuse the audit's loader + codecs

GOLDEN = os.path.join(W17, "realslice_golden.npz")
SLICE = 1  # real layer 2


def rel(a, b):
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    return float(np.linalg.norm(a - b) / np.linalg.norm(a))


def cos(a, b):
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def main():
    t0 = time.time()

    def log(*s):
        print(f"[{time.time() - t0:7.1f}s]", *s, flush=True)

    torch.set_num_threads(8)
    M = E.ref_env.load_model()
    args = E.slice_args(M)
    shards = E.Shards()
    E.selftest_codec(shards, log)
    model, _, _, _ = E.build_model(M, args, shards, None, False, False, log)  # native everything
    model.eval()

    g = np.load(GOLDEN)
    ffn_in = torch.from_numpy(g[f"prefill.L{SLICE}.ffn_in"]).to(torch.bfloat16)  # [1,16,dim]
    gold_out = g[f"prefill.L{SLICE}.ffn_out"]
    layers = list(model.layers)
    ffn = layers[SLICE].ffn

    out = {"slice": SLICE, "real_layer": E.REAL_LAYERS[SLICE], "n_tokens": int(ffn_in.shape[1])}
    with torch.inference_mode():
        y_native = ffn(ffn_in).float().numpy()
    out["native_vs_golden_relL2"] = rel(gold_out, y_native)  # must be ~0: same weights, same input
    log(f"native FFN vs golden FFN out: relL2={out['native_vs_golden_relL2']:.2e}")

    for scheme in ("recipeB", "allQ3"):
        ffn.experts = E.LazyExperts(M, shards, E.REAL_LAYERS[SLICE], SLICE, args.n_routed_experts,
                                    args.dim, args.moe_inter_dim, args.swiglu_limit, scheme, log)
        with torch.inference_mode():
            y = ffn(ffn_in).float().numpy()
        out[scheme] = {"relL2_vs_native_ffn": rel(y_native, y), "cosine_vs_native_ffn": cos(y_native, y),
                       "norm_ratio": float(np.linalg.norm(y) / np.linalg.norm(y_native))}
        log(f"{scheme:8s} FFN out vs native FFN out: relL2={out[scheme]['relL2_vs_native_ffn']:.4f} "
            f"cos={out[scheme]['cosine_vs_native_ffn']:.6f} |y|/|y_n|={out[scheme]['norm_ratio']:.4f}")
        n = len(ffn.experts.used)
        log(f"  experts touched: {n}")
        out[scheme]["experts_touched"] = n
        ffn.experts.cache.clear()

    # how much of the block output that FFN is, on the golden run
    block_g = g[f"prefill.L{SLICE}.out"]
    out["ffn_share_of_block_golden"] = float(np.linalg.norm(gold_out) / np.linalg.norm(block_g))
    out["implied_block_relL2_recipeB"] = out["ffn_share_of_block_golden"] * out["recipeB"]["relL2_vs_native_ffn"]
    out["implied_block_relL2_allQ3"] = out["ffn_share_of_block_golden"] * out["allQ3"]["relL2_vs_native_ffn"]
    log(f"FFN share of the block output (golden) = {out['ffn_share_of_block_golden']:.3f}")
    log(f"implied single-layer block drift: B {out['implied_block_relL2_recipeB']*100:.2f}%  "
        f"D {out['implied_block_relL2_allQ3']*100:.2f}%")
    json.dump(out, open(os.path.join(WORK, "reconcile_expert_ffn.json"), "w"), indent=1)
    log("wrote reconcile_expert_ffn.json")


if __name__ == "__main__":
    main()

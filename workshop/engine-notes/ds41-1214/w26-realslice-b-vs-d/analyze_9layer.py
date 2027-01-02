#!/usr/bin/env python3
"""w26 post-hoc analysis: decompose the 9-layer error into scale / direction / role parts.

Reads the per-config `acts_*.npz` written by eval_realslice_9layer.py plus w17's golden and reports
  1. per-token cosine + relL2 of prefill `final_hc_pre` (median / worst),
  2. a scale-vs-direction split: alpha = <y,g>/<g,g>, orthogonal relL2 = ||y - alpha*g|| / ||g||,
  3. FFN-output drift and the FFN share of each block output (where the expert error enters),
  4. per-layer marginal drift (how much each extra stacked layer adds).
Nothing is recomputed from the model; this only reads the audit's own outputs.
"""
import json
import os

import numpy as np

WORK = os.path.dirname(os.path.abspath(__file__))
GOLDEN = "/srv/dev-bulk/builds/vj-ds41-1214/w17-modelpy-cpu-ref/realslice_golden.npz"
CONFIGS = [("trunk-w4 + native FP4", "acts_trunkw4_native.npz"),
           ("trunk-w4 + Recipe B", "acts_trunkw4_recipeB.npz"),
           ("trunk-w4 + Recipe D", "acts_trunkw4_recipeD.npz")]
STEPS = ["prefill", "decode0", "decode1"]


def flat(x):
    return np.asarray(x, dtype=np.float64).ravel()


def cos(a, b):
    a, b = flat(a), flat(b)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def rel(a, b):
    a, b = flat(a), flat(b)
    return float(np.linalg.norm(a - b) / np.linalg.norm(a))


def scale_split(g, y):
    """alpha: least-squares scale of y against g; orth: remaining relative error after removing it."""
    g, y = flat(g), flat(y)
    alpha = float(y @ g / (g @ g))
    return alpha, float(np.linalg.norm(y - alpha * g) / np.linalg.norm(g))


def main():
    G = np.load(GOLDEN)
    A = {name: np.load(f) for name, f in CONFIGS}
    out = {}

    print("## 1. prefill `final_hc_pre`, per-token (16 tokens)\n")
    for name in A:
        fh, gh = A[name]["prefill.final_hc_pre"], G["prefill.final_hc_pre"]
        n = fh.shape[1]
        pt_cos = [cos(gh[:, t], fh[:, t]) for t in range(n)]
        pt_rel = [rel(gh[:, t], fh[:, t]) for t in range(n)]
        print(f"  {name:24s} cos median={np.median(pt_cos):.6f} min={min(pt_cos):.6f} | "
              f"relL2 median={np.median(pt_rel)*100:6.2f}% max={max(pt_rel)*100:6.2f}%")
        out.setdefault("per_token_prefill", {})[name] = {
            "cos": pt_cos, "relL2": pt_rel}

    print("\n## 2. scale vs direction at every step (`final_hc_pre`)\n")
    print("  config                    step      cos       relL2     alpha    orth-relL2")
    for name in A:
        for s in STEPS:
            g, y = G[f"{s}.final_hc_pre"], A[name][f"{s}.final_hc_pre"]
            a, o = scale_split(g, y)
            print(f"  {name:24s} {s:8s} {cos(g, y):.6f} {rel(g, y)*100:7.2f}%  {a:7.4f}  {o*100:8.2f}%")
            out.setdefault("scale_split", {}).setdefault(name, {})[s] = {
                "cosine": cos(g, y), "relL2": rel(g, y), "alpha": a, "orth_relL2": o}

    print("\n## 3. prefill FFN-output drift and the FFN share of each block output\n")
    print("  slice real  |ffn_out|/|L.out|   ffn_out relL2 B   ffn_out relL2 D   expert-only(L.out, B)  (D)")
    rows = []
    for i in range(9):
        fo, lo = G[f"prefill.L{i}.ffn_out"], G[f"prefill.L{i}.out"]
        share = float(np.linalg.norm(fo) / np.linalg.norm(lo))
        rb = rel(fo, A["trunk-w4 + Recipe B"][f"prefill.L{i}.ffn_out"])
        rd = rel(fo, A["trunk-w4 + Recipe D"][f"prefill.L{i}.ffn_out"])
        # expert-only contribution to the block output: quadrature against the shared trunk-w4 run
        base = rel(lo, A["trunk-w4 + native FP4"][f"prefill.L{i}.out"])
        eb = max(rel(lo, A["trunk-w4 + Recipe B"][f"prefill.L{i}.out"]) ** 2 - base ** 2, 0) ** 0.5
        ed = max(rel(lo, A["trunk-w4 + Recipe D"][f"prefill.L{i}.out"]) ** 2 - base ** 2, 0) ** 0.5
        print(f"  L{i}   {G['real_layers'][i]:3d}  {share:14.3f}   {rb*100:14.2f}%  {rd*100:14.2f}%  "
              f"{eb*100:17.2f}%  {ed*100:6.2f}%")
        rows.append({"slice": i, "real_layer": int(G["real_layers"][i]), "ffn_share": share,
                     "ffn_relL2_B": rb, "ffn_relL2_D": rd, "expert_only_block_B": eb,
                     "expert_only_block_D": ed})
    out["prefill_ffn"] = rows

    print("\n## 4. per-layer marginal drift of `L{i}.out` (prefill), Recipe B / D\n")
    print("  slice  cumulative relL2 B   marginal B   cumulative relL2 D   marginal D")
    for name, key in (("trunk-w4 + Recipe B", "B"), ("trunk-w4 + Recipe D", "D")):
        cum = [rel(G[f"prefill.L{i}.out"], A[name][f"prefill.L{i}.out"]) for i in range(9)]
        marg = [cum[0]] + [max(cum[i] ** 2 - cum[i - 1] ** 2, 0) ** 0.5 for i in range(1, 9)]
        out.setdefault("marginal", {})[key] = {"cumulative": cum, "marginal": marg}
        if key == "B":
            cB, mB = cum, marg
    for i in range(9):
        cD = out["marginal"]["D"]["cumulative"][i]
        mD = out["marginal"]["D"]["marginal"][i]
        print(f"  L{i}     {cB[i]*100:14.2f}%  {mB[i]*100:9.2f}%   {cD*100:16.2f}%  {mD*100:9.2f}%")

    json.dump(out, open(os.path.join(WORK, "analysis.json"), "w"), indent=1)
    print("\nwrote", os.path.join(WORK, "analysis.json"))


if __name__ == "__main__":
    main()

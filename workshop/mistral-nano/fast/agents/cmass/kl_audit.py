#!/usr/bin/env python3
"""Independent CPU KL / top-1 audit for Track 2 (read-only over B and P).

Recomputes KL/top-1 for B/cpukl/results/{0,80,100}.f32 (and 50.f32 sanity)
vs B/bench/249984-diff-scalar-w1.f32 (frozen Q8, 4 lanes x 160 steps),
keyed strictly by lane*160 + step via teacher_gate.trace.

Also cross-checks against B/bench/249984-exact-scalar-d4.f32 and
B/cpukl/results/0.f32 to reproduce B/cpukl/quality.log.

NO inferred mixed-policy logits. NO GPU claims.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

P = Path("/srv/dev/projects/m5n-fast")
B = Path("/srv/dev-bulk/builds/m5n/fast")
OUT = Path("/srv/dev-bulk/builds/m5n/fast/agents/cmass")

sys.path.insert(0, str(P / "tools/m5n"))
from teacher_gate import compare as tg_compare, passes_teacher, trace  # noqa: E402


def independent_compare(ref_trace, cand_trace, truth):
    """Independent float64 log-softmax KL(ref || cand) keyed by lane*160+step.

    Does not abort if ref argmax differs from truth; reports mismatches explicitly.
    """
    a, left = ref_trace
    b, right = cand_trace
    kls = np.empty(640, dtype=np.float64)
    max_abs = 0.0
    ref_vs_cand_hits = 0
    ref_vs_truth_hits = 0
    cand_vs_truth_hits = 0
    ref_truth_mismatches = []

    for pos in range(0, 640, 8):
        sl = slice(pos, pos + 8)
        x = a[left[sl]]
        y = b[right[sl]]
        if not (np.isfinite(x).all() and np.isfinite(y).all()):
            raise ValueError(f"nonfinite logit in rows {pos}..{pos+7}")
        r_top = x.argmax(axis=1)
        c_top = y.argmax(axis=1)
        t_tok = truth[sl]
        ref_vs_cand_hits += int(np.count_nonzero(r_top == c_top))
        ref_vs_truth_hits += int(np.count_nonzero(r_top == t_tok))
        cand_vs_truth_hits += int(np.count_nonzero(c_top == t_tok))
        for k in range(len(t_tok)):
            if r_top[k] != t_tok[k]:
                idx = pos + k
                ref_truth_mismatches.append((idx // 160, idx % 160, int(r_top[k]), int(t_tok[k])))
        if np.array_equal(x, y):
            kls[sl] = 0.0
            continue
        xd = x.astype(np.float64)
        yd = y.astype(np.float64)
        diff = float(np.abs(xd - yd).max())
        if diff > max_abs:
            max_abs = diff
        xd = xd - xd.max(axis=1, keepdims=True)
        yd = yd - yd.max(axis=1, keepdims=True)
        log_px = xd - np.log(np.exp(xd).sum(axis=1, keepdims=True))
        log_py = yd - np.log(np.exp(yd).sum(axis=1, keepdims=True))
        px = np.exp(log_px)
        kls[sl] = np.sum(px * (log_px - log_py), axis=1)

    step0_mask = (np.arange(640) % 160) == 0
    per_lane = []
    for lane in range(4):
        l_sl = slice(lane * 160, (lane + 1) * 160)
        l_r = a[left[l_sl]].argmax(axis=1)
        l_c = b[right[l_sl]].argmax(axis=1)
        per_lane.append({
            "lane": lane,
            "top1": int(np.count_nonzero(l_r == l_c)),
            "mean_kl": float(kls[l_sl].mean()),
            "peak_kl": float(kls[l_sl].max()),
        })

    worst_idx = np.argsort(-kls)[:5]
    worst = [
        {"lane": int(i // 160), "step": int(i % 160), "kl": float(kls[i])}
        for i in worst_idx
    ]

    return {
        "top1_vs_ref": ref_vs_cand_hits,
        "ref_top1_vs_truth": ref_vs_truth_hits,
        "cand_top1_vs_truth": cand_vs_truth_hits,
        "ref_truth_mismatches": ref_truth_mismatches,
        "mean_kl": float(kls.mean()),
        "mean_kl_step0": float(kls[step0_mask].mean()),
        "mean_kl_decode": float(kls[~step0_mask].mean()),
        "p95_kl": float(np.percentile(kls, 95)),
        "p99_kl": float(np.percentile(kls, 99)),
        "peak_kl": float(kls.max()),
        "min_kl": float(kls.min()),
        "max_abs": float(max_abs),
        "per_lane": per_lane,
        "worst5": worst,
    }


def main():
    truth = np.fromfile(B / "bench/truth.i32", dtype="<i4")
    assert truth.shape == (640,), truth.shape

    refs = {
        "249984-diff-scalar-w1.f32": trace(B / "bench/249984-diff-scalar-w1.f32", 4),
        "249984-exact-scalar-d4.f32": trace(B / "bench/249984-exact-scalar-d4.f32", 4),
        "cpukl-0.f32": trace(B / "cpukl/results/0.f32", 4),
    }
    cands = {
        "0": trace(B / "cpukl/results/0.f32", 4),
        "50": trace(B / "cpukl/results/50.f32", 4),
        "80": trace(B / "cpukl/results/80.f32", 4),
        "100": trace(B / "cpukl/results/100.f32", 4),
    }

    report = {"comparisons": {}, "ref_self_checks": {}}

    # Check exact equality between diff-scalar-w1 and exact-scalar-d4
    print("=== Reference checks (vs truth.i32 and each other) ===")
    for rname, rtr in refs.items():
        r_top = rtr[0][rtr[1]].argmax(axis=1)
        hits = int(np.count_nonzero(r_top == truth))
        mm = [(int(i // 160), int(i % 160), int(r_top[i]), int(truth[i])) for i in range(640) if r_top[i] != truth[i]]
        report["ref_self_checks"][rname] = {"vs_truth": hits, "mismatches": mm[:20]}
        print(f"  {rname}: vs truth.i32 = {hits}/640 (mismatches={len(mm)})")

    dw1_vs_ed4 = independent_compare(refs["249984-exact-scalar-d4.f32"], refs["249984-diff-scalar-w1.f32"], truth)
    report["ref_self_checks"]["diff-scalar-w1_vs_exact-scalar-d4"] = dw1_vs_ed4
    print(f"  diff-scalar-w1 vs exact-scalar-d4: top1={dw1_vs_ed4['top1_vs_ref']}/640 "
          f"mean_KL={dw1_vs_ed4['mean_kl']:.9g} peak_KL={dw1_vs_ed4['peak_kl']:.9g} max_abs={dw1_vs_ed4['max_abs']:.9g}")

    print("\n=== Primary: B/cpukl/results/{0,80,100}.f32 (plus 50) vs B/bench/249984-diff-scalar-w1.f32 (frozen Q8) ===")
    for ref_name in ("249984-diff-scalar-w1.f32", "249984-exact-scalar-d4.f32", "cpukl-0.f32"):
        if ref_name != "249984-diff-scalar-w1.f32":
            print(f"\n=== Cross-check vs {ref_name} ===")
        rtr = refs[ref_name]
        report["comparisons"][ref_name] = {}
        for cname in ("0", "50", "80", "100"):
            if ref_name == "cpukl-0.f32" and cname == "0":
                continue
            ctr = cands[cname]
            res = independent_compare(rtr, ctr, truth)
            # Cross-check with teacher_gate.compare when ref matches truth
            tg_match = None
            if res["ref_top1_vs_truth"] == 640:
                th, tm, tp, td = tg_compare(rtr, ctr, truth)
                assert th == res["top1_vs_ref"], (th, res["top1_vs_ref"])
                assert abs(tm - res["mean_kl"]) < 1e-12, (tm, res["mean_kl"])
                assert abs(tp - res["peak_kl"]) < 1e-12, (tp, res["peak_kl"])
                assert abs(td - res["max_abs"]) < 1e-12, (td, res["max_abs"])
                tg_match = True
            res["tg_exact_match"] = tg_match
            res["pass_default_634_lt005"] = passes_teacher(res["top1_vs_ref"], res["mean_kl"], turbo=False, fast=False)
            res["pass_turbo_fast_630_le005"] = passes_teacher(res["top1_vs_ref"], res["mean_kl"], turbo=True, fast=True)
            res["pass_track2_kl_le012"] = bool(res["mean_kl"] <= 0.012 and np.isfinite(res["mean_kl"]))
            report["comparisons"][ref_name][cname] = res
            tag = "PRIMARY" if cname in ("0", "80", "100") else "EXTRA"
            print(f"  [{tag}] cap={cname:>3}: top1={res['top1_vs_ref']}/640 "
                  f"mean_KL={res['mean_kl']:.9g} (step0={res['mean_kl_step0']:.6g}, dec={res['mean_kl_decode']:.6g}) "
                  f"p95={res['p95_kl']:.6g} p99={res['p99_kl']:.6g} peak_KL={res['peak_kl']:.9g} "
                  f"max_abs={res['max_abs']:.6g} tg_match={tg_match} "
                  f"turbo_fast={res['pass_turbo_fast_630_le005']} kl<=0.012={res['pass_track2_kl_le012']}")
            if ref_name == "249984-diff-scalar-w1.f32" and cname in ("0", "80", "100"):
                lanes_s = " | ".join(f"L{x['lane']}:{x['top1']}/160 kl={x['mean_kl']:.6g} pk={x['peak_kl']:.4g}" for x in res["per_lane"])
                print(f"    lanes: {lanes_s}")
                w_s = ", ".join(f"(L{w['lane']},t={w['step']}):{w['kl']:.4g}" for w in res["worst5"])
                print(f"    worst5: {w_s}")

    # Sanity check cpukl/quality.log agreement
    print("\n=== Note: KL above compares pure teacher-forced CPU traces (exact attn, cap=0 on step0, cap=c on steps 1..159). ===")
    print("=== NO inferred mixed-policy logits. NO GPU claims. ===")

    (OUT / "kl_audit.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()

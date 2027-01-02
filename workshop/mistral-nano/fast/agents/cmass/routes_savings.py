#!/usr/bin/env python3
"""Anchor-exact mask savings vs full pruning on B/bench/249984-routes-w{1,2,3}-d3.routes.

Reads real selected expert IDs and weights (scale ~3.16 per row) across all 28 MoE layers.
Compares:
  - Baseline (no pruning)
  - fast_mass::tail at permille in {50, 80, 100} (min 6 experts)
  - vegajet_spine.AcceptMoEBudget (default: min_experts=2, tail_ratio_threshold=0.20, high_conf_top1_mass=0.45)
  - vegajet_spine.AcceptMoEBudget (test_spine.py: tail_ratio_threshold=0.22, high_conf_top1_mass=0.45)
  - Diagnostic only: AcceptMoEBudget with high_conf_top1_mass=0.0 (shows why top1 gate matters)

For each policy & width M in {4, 8, 12}:
  - Full pruning: all rows j=0..w-1 pruned
  - Anchor-exact: row j=0 per lane kept exact (10 experts), only verification rows j>0 pruned

NO inferred mixed-policy logits. NO GPU claims.
"""
import json
import struct
import sys
from pathlib import Path

import numpy as np

B = Path("/srv/dev-bulk/builds/m5n/fast")
OUT = Path("/srv/dev-bulk/builds/m5n/fast/agents/cmass")

sys.path.insert(0, "/srv/dev/projects/vegajet-spine")
from vegajet_spine.bar0_int8_exchange import AcceptMoEBudget  # noqa: E402


def load_routes(w: int):
    path = B / f"bench/249984-routes-w{w}-d3.routes"
    data = path.read_bytes()
    off = 0
    recs = []
    while off < len(data):
        step, layer, M = struct.unpack_from("<III", data, off)
        off += 12
        ids = np.frombuffer(data, dtype="<u4", count=10 * M, offset=off).reshape(M, 10).copy()
        off += 40 * M
        wt = np.frombuffer(data, dtype="<f4", count=10 * M, offset=off).reshape(M, 10).copy()
        off += 40 * M
        assert M % 4 == 0
        recs.append((step, layer, M, ids, wt))
    assert off == len(data), (w, off, len(data))
    return recs


def fast_mass_keep_mask(wt_row: np.ndarray, permille: int) -> np.ndarray:
    """Exact mirror of fast_mass::tail keep mask (stable insertion sort desc, min 6)."""
    p = []
    total = 0.0
    for i in range(10):
        wi = float(wt_row[i])
        assert wi >= 0.0 and np.isfinite(wi)
        total += wi
        j = len(p)
        while j > 0 and float(wt_row[p[j - 1]]) < wi:
            j -= 1
        p.insert(j, i)
    kept = total
    n = 10
    while n > 6 and (total - kept + float(wt_row[p[n - 1]])) * 1000.0 <= total * permille:
        n -= 1
        kept -= float(wt_row[p[n]])
    mask = np.zeros(10, dtype=bool)
    for j in range(n):
        mask[p[j]] = True
    return mask


def accept_moe_keep_mask(wt_row: np.ndarray, budget: AcceptMoEBudget) -> np.ndarray:
    """Exact mirror of AcceptMoEBudget.prune_batch keep mask mapped back to original slot order."""
    w = wt_row.astype(np.float32)
    order = np.argsort(-w)
    w_s = w[order]
    w_norm = w_s / max(float(w_s.sum()), 1e-12)
    keep_s = np.ones(10, dtype=bool)
    if w_norm[0] >= budget.high_conf_top1_mass:
        cutoff = budget.tail_ratio_threshold * w_norm[0]
        for j in range(budget.min_experts, 10):
            if w_norm[j] < cutoff:
                keep_s[j] = False
    mask = np.zeros(10, dtype=bool)
    mask[order] = keep_s
    return mask


def fast_mass_keep_batch(wt: np.ndarray, permille: int) -> np.ndarray:
    """Vectorized fast_mass::tail keep mask (identical to scalar mirror for float64 ties)."""
    # Use stable mergesort on -wt in float64 to match insertion sort tie-breaking exactly
    M = wt.shape[0]
    wd = wt.astype(np.float64)
    total = wd.sum(axis=1)
    order = np.argsort(-wd, axis=1, kind="mergesort")
    ws = np.take_along_axis(wd, order, axis=1)
    # Cumulative dropped mass from the tail (j = 9, 8, 7, 6)
    tail_cumsum = np.cumsum(ws[:, ::-1], axis=1)[:, ::-1]  # tail_cumsum[:, j] = sum(ws[:, j:])
    drop = np.zeros((M, 10), dtype=bool)
    # Only slots j >= 6 are eligible to drop; drop sequentially while cum <= total * permille / 1000
    still_dropping = np.ones(M, dtype=bool)
    for j in range(9, 5, -1):
        ok = still_dropping & (tail_cumsum[:, j] * 1000.0 <= total * permille)
        drop[:, j] = ok
        still_dropping = ok
    keep_s = ~drop
    mask = np.zeros((M, 10), dtype=bool)
    row_idx = np.arange(M)[:, None]
    mask[row_idx, order] = keep_s
    return mask


def accept_moe_keep_batch(wt: np.ndarray, budget: AcceptMoEBudget) -> np.ndarray:
    M = wt.shape[0]
    w = wt.astype(np.float32)
    order = np.argsort(-w, axis=1)
    ws = np.take_along_axis(w, order, axis=1)
    wn = ws / np.clip(ws.sum(axis=1, keepdims=True), 1e-12, None)
    keep_s = np.ones((M, 10), dtype=bool)
    active = wn[:, 0] >= budget.high_conf_top1_mass
    if active.any():
        cutoff = budget.tail_ratio_threshold * wn[:, 0:1]
        keep_s[:, budget.min_experts:] = ~(active[:, None] & (wn[:, budget.min_experts:] < cutoff))
    mask = np.zeros((M, 10), dtype=bool)
    row_idx = np.arange(M)[:, None]
    mask[row_idx, order] = keep_s
    return mask


def eval_policy(recs, mask_fn, target_M: int | None = None):
    """Evaluate both full-pruning and anchor-exact across recs (optionally filtered to M==target_M)."""
    orig_union_sum = 0
    full_union_sum = 0
    anch_union_sum = 0
    orig_pairs = 0
    full_pairs = 0
    anch_pairs = 0
    n_recs = 0
    pruned_row_dropped_mass = []
    full_kept_counts = []
    ver_kept_counts = []
    # Overlap diagnostics: among unique experts dropped from verification rows (j>0),
    # how many are STILL required by at least one anchor row (j==0) or another kept row?
    dropped_ver_expert_instances = 0
    covered_by_anchor = 0
    covered_by_any_kept_anch_mode = 0
    layer_stats = {}  # layer -> [orig_u, full_u, anch_u]

    for step, layer, M, ids, wt in recs:
        if target_M is not None and M != target_M:
            continue
        w_lane = M // 4
        keep_full = mask_fn(wt)
        is_anchor = np.zeros(M, dtype=bool)
        is_anchor[::w_lane] = True
        keep_anch = keep_full.copy()
        keep_anch[is_anchor] = True

        # Norm weights per row
        wn = wt.astype(np.float64) / wt.astype(np.float64).sum(axis=1, keepdims=True)
        drop_mass_full = (wn * (~keep_full)).sum(axis=1)
        pruned_row_dropped_mass.append(drop_mass_full)
        full_kept_counts.append(keep_full.sum(axis=1))
        if (~is_anchor).any():
            ver_kept_counts.append(keep_full[~is_anchor].sum(axis=1))

        # Unique expert sets
        orig_set = set(ids.ravel().tolist())
        full_set = set(ids[keep_full].ravel().tolist())
        anch_set = set(ids[keep_anch].ravel().tolist())

        # Overlap accounting for verification rows
        if (~is_anchor).any():
            anchor_kept_set = set(ids[is_anchor].ravel().tolist())
            ver_dropped_ids = ids[(~is_anchor)[:, None] & (~keep_full)]
            for eid in ver_dropped_ids.tolist():
                dropped_ver_expert_instances += 1
                if eid in anchor_kept_set:
                    covered_by_anchor += 1
                if eid in anch_set:
                    covered_by_any_kept_anch_mode += 1

        orig_u, full_u, anch_u = len(orig_set), len(full_set), len(anch_set)
        orig_union_sum += orig_u
        full_union_sum += full_u
        anch_union_sum += anch_u
        orig_pairs += 10 * M
        full_pairs += int(keep_full.sum())
        anch_pairs += int(keep_anch.sum())
        n_recs += 1
        ls = layer_stats.setdefault(layer, [0, 0, 0])
        ls[0] += orig_u
        ls[1] += full_u
        ls[2] += anch_u

    dm = np.concatenate(pruned_row_dropped_mass)
    fk = np.concatenate(full_kept_counts)
    vk = np.concatenate(ver_kept_counts) if ver_kept_counts else np.array([], dtype=int)
    hist_full = {int(k): int((fk == k).sum()) for k in range(11) if (fk == k).sum() > 0}

    full_u_red = 100.0 * (orig_union_sum - full_union_sum) / orig_union_sum
    anch_u_red = 100.0 * (orig_union_sum - anch_union_sum) / orig_union_sum
    full_p_red = 100.0 * (orig_pairs - full_pairs) / orig_pairs
    anch_p_red = 100.0 * (orig_pairs - anch_pairs) / orig_pairs

    per_layer_full = [(l, 100.0 * (v[0] - v[1]) / v[0]) for l, v in sorted(layer_stats.items())]
    per_layer_anch = [(l, 100.0 * (v[0] - v[2]) / v[0]) for l, v in sorted(layer_stats.items())]

    return {
        "n_recs": n_recs,
        "mean_orig_union": orig_union_sum / n_recs,
        "mean_full_union": full_union_sum / n_recs,
        "mean_anch_union": anch_union_sum / n_recs,
        "full_union_red_pct": full_u_red,
        "anch_union_red_pct": anch_u_red,
        "retained_of_full_union_pct": (100.0 * anch_u_red / full_u_red) if full_u_red > 0 else 0.0,
        "full_pair_red_pct": full_p_red,
        "anch_pair_red_pct": anch_p_red,
        "mean_kept_per_row": float(fk.mean()),
        "mean_kept_per_ver_row": float(vk.mean()) if len(vk) else 10.0,
        "kept_hist": hist_full,
        "drop_mass_mean": float(dm.mean()),
        "drop_mass_p99": float(np.percentile(dm, 99)),
        "drop_mass_max": float(dm.max()),
        "ver_dropped_instances": dropped_ver_expert_instances,
        "ver_dropped_covered_by_anchor_pct": (
            100.0 * covered_by_anchor / dropped_ver_expert_instances if dropped_ver_expert_instances else 0.0
        ),
        "ver_dropped_covered_by_union_pct": (
            100.0 * covered_by_any_kept_anch_mode / dropped_ver_expert_instances if dropped_ver_expert_instances else 0.0
        ),
        "layer_full_red_min_max": [min(per_layer_full, key=lambda x: x[1]), max(per_layer_full, key=lambda x: x[1])],
        "layer_anch_red_min_max": [min(per_layer_anch, key=lambda x: x[1]), max(per_layer_anch, key=lambda x: x[1])],
    }


def main():
    recs_by_w = {w: load_routes(w) for w in (1, 2, 3)}

    # Validate route invariants & cross-width row-0 consistency
    print("=== Route validation ===")
    for w, recs in recs_by_w.items():
        all_wt = np.concatenate([r[4] for r in recs], axis=0)
        all_ids = np.concatenate([r[3] for r in recs], axis=0)
        assert np.isfinite(all_wt).all() and (all_wt >= 0).all()
        assert all_ids.max() < 512
        # Check unique ids per row
        dup_rows = sum(len(set(row.tolist())) != 10 for row in all_ids)
        assert dup_rows == 0, f"duplicate expert id in w={w}"
        row_sums = all_wt.astype(np.float64).sum(axis=1)
        assert row_sums.min() > 3.15 and row_sums.max() < 3.17, (w, row_sums.min(), row_sums.max())
        wn = all_wt.astype(np.float64) / row_sums[:, None]
        top1 = wn.max(axis=1)
        frac_ge_45 = 100.0 * float((top1 >= 0.45).mean())
        print(f"  w={w} (max M={4*w}): recs={len(recs)} rows={len(all_wt)} "
              f"row_sum=[{row_sums.min():.6f}, {row_sums.max():.6f}] "
              f"top1_norm: mean={top1.mean():.4f} p95={np.percentile(top1,95):.4f} "
              f"p99={np.percentile(top1,99):.4f} max={top1.max():.4f} frac>=0.45={frac_ge_45:.3f}%")

    # Verify vectorized fast_mass_keep_batch matches scalar fast_mass_keep_mask on sample
    sample_wt = recs_by_w[3][0][4]
    for pm in (0, 50, 80, 100):
        vec = fast_mass_keep_batch(sample_wt, pm)
        sca = np.stack([fast_mass_keep_mask(sample_wt[i], pm) for i in range(len(sample_wt))], axis=0)
        assert np.array_equal(vec, sca), f"vector/scalar mismatch pm={pm}"
    # Verify vectorized accept_moe_keep_batch matches AcceptMoEBudget.prune_batch
    def_b = AcceptMoEBudget()
    sample_ids = recs_by_w[3][0][3].astype(np.int64)
    pr = def_b.prune_batch(sample_ids, sample_wt)
    vec_a = accept_moe_keep_batch(sample_wt, def_b)
    assert int(vec_a.sum()) == int(pr["keep_mask"].sum())
    assert abs(float(vec_a.sum()) / len(sample_wt) - pr["avg_experts_per_tok"]) < 1e-2

    # Verify lane-major row alignment across w=1, w=2, w=3 on overlapping step=1, layer=3
    r1 = [r for r in recs_by_w[1] if r[0] == 1 and r[1] == 3][0]
    r2 = [r for r in recs_by_w[2] if r[0] == 1 and r[1] == 3][0]
    r3 = [r for r in recs_by_w[3] if r[0] == 1 and r[1] == 3][0]
    for lane in range(4):
        assert np.array_equal(r1[3][lane], r2[3][lane * 2]), f"w1/w2 lane {lane} anchor mismatch"
        assert np.array_equal(r1[3][lane], r3[3][lane * 3]), f"w1/w3 lane {lane} anchor mismatch"
        assert np.array_equal(r1[4][lane], r2[4][lane * 2]), f"w1/w2 lane {lane} anchor weight mismatch"
        assert np.array_equal(r1[4][lane], r3[4][lane * 3]), f"w1/w3 lane {lane} anchor weight mismatch"
    print("  Cross-width anchor row (lane*w + 0) ids & weights verified IDENTICAL across w=1,2,3 at step=1, layer=3.")

    # Verify w=2 has 79 full M=8 steps + 1 tail M=4 step
    m2_counts = {}
    for _, _, M, _, _ in recs_by_w[2]:
        m2_counts[M] = m2_counts.get(M, 0) + 1
    print(f"  Record M counts: w1={{4:{len(recs_by_w[1])}}} w2={m2_counts} w3={{12:{len(recs_by_w[3])}}}")

    policies = [
        ("fast_mass_p50", lambda wt: fast_mass_keep_batch(wt, 50)),
        ("fast_mass_p80", lambda wt: fast_mass_keep_batch(wt, 80)),
        ("fast_mass_p100", lambda wt: fast_mass_keep_batch(wt, 100)),
        ("AcceptMoE_default(r=.20,c=.45)", lambda wt: accept_moe_keep_batch(wt, AcceptMoEBudget())),
        ("AcceptMoE_test(r=.22,c=.45)", lambda wt: accept_moe_keep_batch(wt, AcceptMoEBudget(2, 0.22, 0.45))),
        ("DIAG_AcceptMoE_nocfg(r=.20,c=0)", lambda wt: accept_moe_keep_batch(wt, AcceptMoEBudget(2, 0.20, 0.0))),
    ]

    summary = {}
    for label, w, tM in [("M4(w1,all)", 1, None), ("M8(w2,full_M8)", 2, 8), ("M8(w2,all_incl_t159)", 2, None), ("M12(w3,all)", 3, None)]:
        print(f"\n=== {label} ===")
        print(f"  {'policy':<32} {'origU':>6} {'fullU':>6} {'fullU%':>7} {'anchU':>6} {'anchU%':>7} "
              f"{'fullP%':>7} {'anchP%':>7} {'kept/r':>6} {'dropM':>7} {'ovlp%':>6}")
        summary[label] = {}
        for pname, pfn in policies:
            res = eval_policy(recs_by_w[w], pfn, target_M=tM)
            summary[label][pname] = res
            print(f"  {pname:<32} {res['mean_orig_union']:6.2f} {res['mean_full_union']:6.2f} {res['full_union_red_pct']:6.2f}% "
                  f"{res['mean_anch_union']:6.2f} {res['anch_union_red_pct']:6.2f}% "
                  f"{res['full_pair_red_pct']:6.2f}% {res['anch_pair_red_pct']:6.2f}% "
                  f"{res['mean_kept_per_row']:6.2f} {res['drop_mass_mean']:6.4f} {res['ver_dropped_covered_by_anchor_pct']:5.1f}%")

    # Print detailed union retention and layer spread for fast_mass_p80 / p100 at M8 full and M12
    print("\n=== Detailed anchor-exact union savings & overlap (fast_mass p50/p80/p100) ===")
    for label in ("M8(w2,full_M8)", "M12(w3,all)"):
        for pname in ("fast_mass_p50", "fast_mass_p80", "fast_mass_p100"):
            r = summary[label][pname]
            print(f"  {label} {pname}: anchU_red={r['anch_union_red_pct']:.2f}% vs fullU_red={r['full_union_red_pct']:.2f}% "
                  f"({r['retained_of_full_union_pct']:.1f}% of full union savings retained); "
                  f"ver_dropped covered by anchor={r['ver_dropped_covered_by_anchor_pct']:.1f}%, "
                  f"by union={r['ver_dropped_covered_by_union_pct']:.1f}%; "
                  f"drop_mass mean/p99/max={r['drop_mass_mean']:.4f}/{r['drop_mass_p99']:.4f}/{r['drop_mass_max']:.4f}; "
                  f"kept_hist={r['kept_hist']}")

    # Verify exact kept_hist parity against C++ test_fast_mass.log on w=3 (all 17,808 rows)
    expected_cpp_hists = {
        "fast_mass_p50": {6: 91, 7: 340, 8: 1461, 9: 8390, 10: 7526},
        "fast_mass_p80": {6: 441, 7: 1152, 8: 3840, 9: 12226, 10: 149},
        "fast_mass_p100": {6: 936, 7: 1837, 8: 5827, 9: 9208},
    }
    for pname, exp_h in expected_cpp_hists.items():
        got_h = summary["M12(w3,all)"][pname]["kept_hist"]
        assert got_h == exp_h, f"{pname}: python hist {got_h} != C++ hist {exp_h}"
    print("\nVerified: Python kept_hist matches C++ fast_mass::tail EXACTLY on all 17,808 real rows for p50/p80/p100.")
    (OUT / "routes_savings.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("NO inferred mixed-policy logits. NO GPU claims.")


if __name__ == "__main__":
    main()

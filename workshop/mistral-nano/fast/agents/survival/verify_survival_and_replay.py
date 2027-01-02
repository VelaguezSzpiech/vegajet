#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Independent CPU verification of public-mtp.jsonl calibration, shortlist coverage,
and measured verify/head price tables. Offline only; no GPU or performance claims.
"""
import bisect
import json
import pathlib
import sys

B = pathlib.Path("/srv/dev-bulk/builds/m5n/fast")
P = pathlib.Path("/srv/dev/projects/m5n-fast")

# Constants copied from P/tools/m5n/m5n_fast_policy.hpp and m5n_fast_planner.inc
EDGES = [0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 10.0]
PRIOR_D0 = [0.31, 0.37, 0.47, 0.52, 0.60, 0.76, 0.86, 0.96, 0.99]
CODE_FAST = [
    [0.243, 0.294, 0.413, 0.413, 0.581, 0.724, 0.834, 0.966, 0.995],
    [0.203, 0.268, 0.380, 0.380, 0.502, 0.692, 0.783, 0.946, 0.994],
    [0.200, 0.236, 0.273, 0.431, 0.431, 0.596, 0.722, 0.901, 0.938],
    [0.185, 0.330, 0.371, 0.371, 0.449, 0.581, 0.741, 0.824, 0.969],
    [0.186, 0.236, 0.288, 0.332, 0.409, 0.607, 0.829, 0.829, 0.972],
    [0.179, 0.194, 0.289, 0.289, 0.448, 0.548, 0.705, 0.850, 0.975],
    [0.187, 0.216, 0.262, 0.262, 0.409, 0.581, 0.649, 0.874, 0.975],
]
CODE_OBSERVED = [0.654, 0.589, 0.543, 0.519, 0.460, 0.377, 0.372]
CODE_LOW = [0.0, 0.446, 0.406, 0.312, 0.406]
CODE_HIGH = [0.0, 0.706, 0.636, 0.626, 0.560]

CODE_SOLO = [0, 5.92, 8.38, 9.29, 10.00, 10.78, 11.47]
CODE_SOLO_CAL = [0, 5.94, 8.38, 9.37, 10.04, 10.84, 11.49]
CODE_PAIR = [0, 5.92, 8.00, 9.25, 9.16, 10.47, 10.38, 11.56, 11.53, 12.47, 12.03, 13.64, 13.13]
CODE_GROUP = [
    0, 5.92, 8.00, 8.4, 8.69, 9.47, 10.24, 10.60, 10.96, 11.30, 11.63, 11.78,
    11.92, 12.76, 13.60, 13.78, 13.96, 15.06, 16.15, 16.23, 16.30, 17.63, 18.95, 18.64, 18.33,
]
CODE_LAUNCH = [0, 0.283, 0.41, 0.50, 0.56]


def load_traces():
    traces = [json.loads(line) for line in (B / "public-mtp.jsonl").read_text().splitlines()]
    assert len(traces) == 9, f"Expected 9 traces, got {len(traces)}"
    obs = []
    token_records = []
    for t in traces:
        mtp_path = (B / "bench" / t["trace"]).with_suffix(".mtp")
        rows = [list(map(float, s.split())) for s in mtp_path.read_text().splitlines()]
        assert len(rows) == 255 == len(t["accepted"]) == len(t["margin"])
        # Verify draft/target alignment and recompute accepted count independently
        for i, row in enumerate(rows):
            pos = int(row[0])
            inp = int(row[1])
            draft_ids = [int(row[2 + 3 * k]) for k in range(7)]
            margins = [row[3 + 3 * k] for k in range(7)]
            times = [row[4 + 3 * k] for k in range(7)]
            target = int(row[-1])
            assert len(margins) == 7 and margins == t["margin"][i], (t["trace"], i)
            if i + 1 < len(rows):
                assert target == int(rows[i + 1][1]), f"Chain mismatch {t['trace']} row {i}"
            # Verify draft IDs against subsequent targets
            acc = 0
            for k in range(7):
                if i + k >= len(rows):
                    break
                if draft_ids[k] != int(rows[i + k][-1]):
                    break
                acc += 1
            assert acc == t["accepted"][i], f"Accepted mismatch {t['trace']} row {i}: {acc} vs {t['accepted'][i]}"
            obs.append((t["trace"], i, acc, margins, times))
            token_records.append((t["trace"], i, acc, target, draft_ids, margins))
        # Verify per-trace by_depth and ms summary
        for d in range(7):
            bd = sum(1 for a in t["accepted"] if a > d)
            assert bd == t["by_depth"][d], f"by_depth mismatch {t['trace']} d={d}"
            mean_ms = sum(r[4 + 3 * d] for r in rows) / len(rows)
            assert abs(mean_ms - t["ms"][d]) < 1e-3, f"ms mismatch {t['trace']} d={d}"
    return traces, obs, token_records


def check_survival_calibration(obs):
    print("=== 1. PUBLIC-MTP SURVIVAL & MARGIN PRIOR CALIBRATION ===")
    prev = list(PRIOR_D0)
    max_fast_err = 0.0
    max_mean_err = 0.0
    max_lh_err = 0.0
    for d in range(7):
        # Strictly non-truncated samples: anchor i with i+d < 255 and reached (acc >= d)
        samples = [
            (acc > d, bisect.bisect_right(EDGES, m[d]), m[d - 1] if d else None, m[d])
            for _, i, acc, m, _ in obs
            if acc >= d and i + d < 255
        ]
        # Also compute truncated-inclusive count to quantify boundary effect
        samples_all = [
            (acc > d, bisect.bisect_right(EDGES, m[d]))
            for _, i, acc, m, _ in obs
            if acc >= d
        ]
        n_trunc = len(samples_all) - len(samples)
        mean = sum(x for x, _, _, _ in samples) / len(samples)
        mean_err = abs(mean - CODE_OBSERVED[d])
        max_mean_err = max(max_mean_err, mean_err)

        # Monotone pooling (Pool Adjacent Violators) with 16 pseudo-observations
        blocks = []
        raw_bins = []
        for j, p in enumerate(prev):
            hits = [x for x, b, _, _ in samples if b == j]
            raw_bins.append((sum(hits), len(hits)))
            blocks.append((sum(hits) + 16 * p, len(hits) + 16, 1))
            while len(blocks) > 1:
                x, y = blocks[-2:]
                if x[0] / x[1] <= y[0] / y[1]:
                    break
                blocks[-2:] = [(x[0] + y[0], x[1] + y[1], x[2] + y[2])]
        prev = [min(0.995, x / n) for x, n, c in blocks for _ in range(c)]
        diffs = [abs(prev[j] - CODE_FAST[d][j]) for j in range(9)]
        max_fast_err = max(max_fast_err, max(diffs))
        status = "OK" if max(diffs) <= 0.0011 and mean_err <= 0.0011 else "DIFF"
        print(
            f"d={d}: reached={len(samples)} (excl {n_trunc} trunc), "
            f"mean={mean:.4f} (code={CODE_OBSERVED[d]:.3f}, err={mean_err:.4f}), "
            f"max_bin_err={max(diffs):.4f} [{status}]"
        )
        print(f"   raw_bins (hit/n): " + " ".join(f"{h}/{n}" for h, n in raw_bins))
        print(f"   fitted:           " + ",".join(f"{p:.3f}" for p in prev))
        print(f"   code:             " + ",".join(f"{p:.3f}" for p in CODE_FAST[d]))
        if d > 0:
            low_grp = [x for x, _, pm, _ in samples if pm < 2.0]
            mid_grp = [x for x, _, pm, _ in samples if 2.0 <= pm < 6.0]
            high_grp = [x for x, _, pm, _ in samples if pm >= 6.0]
            lm = sum(low_grp) / len(low_grp)
            mm = sum(mid_grp) / len(mid_grp)
            hm = sum(high_grp) / len(high_grp)
            if d < 5:
                le = abs(lm - CODE_LOW[d])
                he = abs(hm - CODE_HIGH[d])
                max_lh_err = max(max_lh_err, le, he)
                print(
                    f"   prev_margin: <2: {lm:.4f} (n={len(low_grp)}, code={CODE_LOW[d]:.3f}, err={le:.4f}) | "
                    f"[2,6): {mm:.4f} (n={len(mid_grp)}) | "
                    f">=6: {hm:.4f} (n={len(high_grp)}, code={CODE_HIGH[d]:.3f}, err={he:.4f})"
                )
            else:
                print(
                    f"   prev_margin (unused bridge d={d}): <2: {lm:.4f} (n={len(low_grp)}) | "
                    f"[2,6): {mm:.4f} (n={len(mid_grp)}) | "
                    f">=6: {hm:.4f} (n={len(high_grp)})"
                )
    print(f"SUMMARY survival: max_mean_err={max_mean_err:.4f}, max_bin_err={max_fast_err:.4f}, max_lh_err={max_lh_err:.4f}")
    assert max_mean_err <= 0.001, f"mean mismatch {max_mean_err}"
    assert max_fast_err <= 0.001, f"fast bin mismatch {max_fast_err}"
    assert max_lh_err <= 0.001, f"low/high mismatch {max_lh_err}"
    print("PASS survival calibration matches m5n_fast_policy.hpp and m5n_fast_planner.inc within rounding (<=0.001)\n")

    # Also check d=5 bridge condition hit rate on public-mtp.jsonl
    bridge_total = 0
    bridge_hit_m = 0
    bridge_acc6 = 0
    bridge_acc7 = 0
    for _, i, acc, m, _ in obs:
        if acc >= 5 and i + 5 < 255:
            bridge_total += 1
            if m[4] >= 6.0:
                bridge_hit_m += 1
                if acc >= 6:
                    bridge_acc6 += 1
                if acc >= 7:
                    bridge_acc7 += 1
    print(
        f"Public-MTP d=5 margin[4]>=6 check: {bridge_hit_m}/{bridge_total} reached d=5 had margin[4]>=6; "
        f"of those, acc>=6: {bridge_acc6}, acc>=7: {bridge_acc7}"
    )
    # Check joint condition reach[5] >= 0.70 using static fast priors
    def p_static(d, mv):
        return CODE_FAST[d][bisect.bisect_right(EDGES, mv)]
    joint_hit = 0
    joint_acc6 = 0
    joint_acc7 = 0
    for _, i, acc, m, _ in obs:
        if acc >= 5 and i + 5 < 255:
            r = 1.0
            for d in range(5):
                r *= p_static(d, m[d])
            if r >= 0.70 and m[4] >= 6.0:
                joint_hit += 1
                if acc >= 6:
                    joint_acc6 += 1
                if acc >= 7:
                    joint_acc7 += 1
    print(f"Public-MTP d=5 static (reach[5]>=0.70 & margin[4]>=6): {joint_hit}/{bridge_total}, acc>=6: {joint_acc6}, acc>=7: {joint_acc7}\n")


def check_shortlist_coverage(token_records):
    print("=== 2. 65536 SHORTLIST (B/freq64.ids) COVERAGE ON PUBLIC-MTP ===")
    freq64 = [int(x) for x in (B / "freq64.ids").read_text().split()]
    assert len(freq64) == 65536
    assert freq64 == sorted(set(freq64)), "freq64 not strictly sorted distinct"
    assert freq64[0] >= 0 and freq64[-1] < 262144
    s64 = set(freq64)
    print(f"freq64.ids: count={len(s64)}, min={freq64[0]}, max={freq64[-1]}, first_1000_complete={all(i in s64 for i in range(1000))}")
    print(f"Rank splits (65536): {[21856, 21856, 21824]} sum={21856+21856+21824}")
    print(f"  Rank 0 vocab range: [{freq64[0]}, {freq64[21855]}]")
    print(f"  Rank 1 vocab range: [{freq64[21856]}, {freq64[43711]}]")
    print(f"  Rank 2 vocab range: [{freq64[43712]}, {freq64[65535]}]")

    by_trace = {}
    for tr, i, acc, target, drafts, margins in token_records:
        dom = tr.split("-")[-1].split(".")[0]
        by_trace.setdefault(dom, []).append((i, acc, target, drafts, margins))

    tot_tgt = tot_tgt_in = 0
    tot_dr = tot_dr_in = 0
    tot_hit = tot_hit_in = 0
    tot_hit_by_rank = [0, 0, 0]
    rank_oob = []
    # For accepted tokens, check if any would be lost by 65536 shortlist
    lost_acc_by_depth = [0] * 7
    tot_acc_by_depth = [0] * 7
    for dom in sorted(by_trace):
        recs = by_trace[dom]
        tgt_in = sum(1 for _, _, tgt, _, _ in recs if tgt in s64)
        dr_tot = sum(7 for _ in recs)
        dr_in = sum(1 for _, _, _, ds, _ in recs for d in ds if d in s64)
        hit_tot = 0
        hit_in = 0
        for i, acc, tgt, ds, _ in recs:
            for d in range(min(acc, 7)):
                if i + d >= 255:
                    continue
                tot_acc_by_depth[d] += 1
                hit_tot += 1
                if ds[d] in s64:
                    hit_in += 1
                    idx = bisect.bisect_left(freq64, ds[d])
                    if idx < 21856:
                        tot_hit_by_rank[0] += 1
                    elif idx < 43712:
                        tot_hit_by_rank[1] += 1
                    else:
                        tot_hit_by_rank[2] += 1
                else:
                    lost_acc_by_depth[d] += 1
                    rank_oob.append((dom, d, ds[d]))
        tot_tgt += len(recs)
        tot_tgt_in += tgt_in
        tot_dr += dr_tot
        tot_dr_in += dr_in
        tot_hit += hit_tot
        tot_hit_in += hit_in
        print(
            f"  {dom:5s}: target_in={tgt_in}/{len(recs)} ({100*tgt_in/len(recs):.2f}%), "
            f"draft_in={dr_in}/{dr_tot} ({100*dr_in/dr_tot:.2f}%), "
            f"accepted_hit_in={hit_in}/{hit_tot} ({100*hit_in/hit_tot:.2f}%)"
        )
    print(
        f"  TOTAL: target_in={tot_tgt_in}/{tot_tgt} ({100*tot_tgt_in/tot_tgt:.2f}%), "
        f"draft_in={tot_dr_in}/{tot_dr} ({100*tot_dr_in/tot_dr:.2f}%), "
        f"accepted_hit_in={tot_hit_in}/{tot_hit} ({100*tot_hit_in/tot_hit:.2f}%)"
    )
    print(f"  Accepted hits by rank shard: r0={tot_hit_by_rank[0]}, r1={tot_hit_by_rank[1]}, r2={tot_hit_by_rank[2]}")
    print(f"  Accepted hits OUTSIDE freq64 by depth: {list(zip(lost_acc_by_depth, tot_acc_by_depth))}")
    if rank_oob:
        sample = sorted(set(v for _, _, v in rank_oob))[:15]
        print(f"  Distinct OOB accepted token IDs (first 15 of {len(set(v for _, _, v in rank_oob))}): {sample}")
    print()


def check_verify_and_launch_prices():
    print("=== 3. HARDCODED PLANNER PRICES VS MEASURED BASELINE.JSON / IDX2B.JSON / HEADS1.LOG ===")
    base = json.loads((B / "baseline.json").read_text())["metrics"]
    idx2b = json.loads((B / "idx2b.json").read_text())["metrics"]

    def get_verify(metrics, variant, c):
        out = {}
        for m in metrics:
            if m.get("op") == "verify" and m.get("variant") == variant and m.get("c") == c and m.get("exact") == 0:
                out[m["m"]] = m["ms"]
        return out

    b1 = get_verify(base, "base", 1)
    b2 = get_verify(base, "base", 2)
    b4 = get_verify(base, "base", 4)
    print("Solo 8K (baseline vs Planner::solo[] vs Planner::base[] vs idx2b fixed/{stock,long,slab}):")
    i_stk = get_verify(idx2b, "fixed/stock", 1)
    i_lng = get_verify(idx2b, "fixed/long", 1)
    i_slb = get_verify(idx2b, "fixed/slab", 1)
    i_w15 = get_verify(idx2b, "mask/wide15", 1)
    for m in range(1, 7):
        bv = b1[m]["8192"]
        im = (i_stk[m]["8192"] + i_lng[m]["8192"] + i_slb[m]["8192"]) / 3.0
        print(
            f"  M={m}: baseline={bv:.3f} planner_solo={CODE_SOLO[m]:.2f} "
            f"planner_cal={CODE_SOLO_CAL[m]:.2f} idx2b_mean={im:.3f} "
            f"(cal-idx2b={CODE_SOLO_CAL[m]-im:+.3f})"
        )
    print("Solo 250K (baseline vs idx2b fixed mean vs FROZEN mask/wide15):")
    for m in (1, 2, 3, 4, 5, 6):
        bv = b1[m]["249984"]
        im = (i_stk[m]["249984"] + i_lng[m]["249984"] + i_slb[m]["249984"]) / 3.0
        w15 = i_w15[m]["249984"] if m in i_w15 else None
        w15_s = f"{w15:.3f} (diff vs 8K cal={w15-CODE_SOLO_CAL[m]:+.3f})" if w15 is not None else "unmeasured"
        print(f"  M={m}: baseline={bv:.3f} idx2b_mean={im:.3f} mask_wide15={w15_s}")

    print("Pair 8K (baseline vs Planner::pair[]):")
    max_pair_err = 0.0
    for m in range(2, 13):
        err = abs(b2[m]["8192"] - CODE_PAIR[m])
        max_pair_err = max(max_pair_err, err)
        if err > 0.005:
            print(f"  DIFF M={m}: base={b2[m]['8192']:.4f} code={CODE_PAIR[m]:.2f}")
    print(f"  max_pair_err_8K={max_pair_err:.4f} (note: pair[4]={CODE_PAIR[4]} < pair[3]={CODE_PAIR[3]} non-monotone)")

    print("Group 8K (baseline even vs Planner::group[]):")
    max_grp_err = 0.0
    for m in range(4, 25, 2):
        err = abs(b4[m]["8192"] - CODE_GROUP[m])
        max_grp_err = max(max_grp_err, err)
        if err > 0.005:
            print(f"  DIFF M={m}: base={b4[m]['8192']:.4f} code={CODE_GROUP[m]:.2f}")
    print(f"  max_group_even_err_8K={max_grp_err:.4f} (note: group[24]={CODE_GROUP[24]} < group[22]={CODE_GROUP[22]} non-monotone)")

    # Print heads1.log deltas vs Planner::launch
    print("\nHead-only 1-rank timings from B/joint/heads1.log (excluding norm/MTP/transfers):")
    h = {
        1: (42.080, 319.041, 90.560),
        2: (77.920, 332.879, 97.600),
        3: (113.600, 357.360, 131.920),
        4: (149.280, 395.200, 175.360),
    }
    for m, (s64, wf, ws) in h.items():
        print(
            f"  M={m}: screen64={s64:.1f}us W4short={ws:.1f}us (+{(ws-s64)/1000:.4f}ms) "
            f"W4full={wf:.1f}us (+{(wf-s64)/1000:.4f}ms) | planner_launch={CODE_LAUNCH[m]:.3f}ms"
        )
        if m == 1:
            print(f"         NOTE: W4full delta (+{(wf-s64)/1000:.3f}ms) + 0.283ms = {0.283+(wf-s64)/1000:.3f}ms (> 0.500ms bridge cap!)")
    print()


def main():
    traces, obs, token_records = load_traces()
    print(f"Loaded and verified {len(traces)} traces / {len(obs)} rows from public-mtp.jsonl & .mtp files.\n")
    check_survival_calibration(obs)
    check_shortlist_coverage(token_records)
    check_verify_and_launch_prices()
    print("ALL PYTHON CHECKS COMPLETED")


if __name__ == "__main__":
    main()

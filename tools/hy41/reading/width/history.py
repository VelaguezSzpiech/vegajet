#!/usr/bin/env python3
"""D04 historical replay. This intentionally cannot publish a speed result."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re

import numpy as np


DIGEST = {
    "code": "4ea7565bd7b8c29329977ce744beeb785c92e3b01176b7b64ff1460738cc355b",
    "tool": "09b3bbc4eefcba1357e4ed5d637724ae96f1b127ce24e70c8b7eb0854ecfc141",
    "en": "7e67be5ba8ead10dd8a03cf3f892d098e676c027c32ee9943dccaea6b907d322",
    "deep": "fd7899e1e56efe9b9c3a5a61ddbb0fa22044020a54869f9da2624f16b75c58c6",
}
MODES = {"adaptive4": (4, .8), "cap2": (2, .8), "fixed1": (1, 0), "fixed2": (2, 0), "fixed4": (4, 0),
         "fixed2gate": (2, 1)}


def check(ok, why):
    if not ok:
        raise ValueError(why)


def pinned(path, key):
    check(hashlib.sha256(path.read_bytes()).hexdigest() == DIGEST[key], "unexpected input " + str(path))
    return path


def one(pattern, text):
    hits = re.findall(pattern, text)
    check(len(hits) == 1, (pattern, len(hits)))
    return hits[0]


def measured(root):
    path = pinned(root / "spd/work/cards/cert-bab54646-deep.log", "deep")
    blocks = path.read_text().split("MEASURED SPEC entry ")[1:]
    check(len(blocks) == 9, "need first, follow and raw at all three lengths")
    records = []
    for i, block in enumerate(blocks):
        tag, n, rounds, us, rows, accepted = one(
            r"^0 \S+ case (\S+): (\d+) tokens in (\d+) rounds, ([.\d]+) us per token = .*?"
            r"rows: ([\d ]+); with 0/1/2/3 accepted: ([\d ]+)\n", block)
        n, rounds, us = int(n), int(rounds), float(us)
        rows = list(map(int, rows.split()))
        accepted = list(map(int, accepted.split()))
        check(len(rows) == len(accepted) == 4 and sum(rows) == sum(accepted) == rounds
              and sum(j*a for j, a in enumerate(accepted, 1)) == n, tag + " histograms")
        costs = [None] * 4
        for k, count, median in re.findall(
                rf"MEASURED VERIFY entry 0 case {re.escape(tag)} rows ([1-4]): (\d+) passes, .*?median (\d+),",
                block):
            j = int(k)-1
            check(costs[j] is None and int(count) == rows[j] and int(median) > 0, tag + " verify")
            costs[j] = int(median)
        check(all((costs[j] is None) == (rows[j] == 0) for j in range(4)), tag + " missing widths")
        wall, draft, before, verify, between = map(int, one(
            r"MEASURED SPEC split, mean us a round: (\d+) = draft step on the cards (\d+) "
            r"\+ host before the draft (\d+) \+ verify pass (\d+) \(.*?\) \+ host in between (\d+)", block))
        check(abs(wall - draft - before - verify - between) <= 2 and
              abs(us * n / rounds - wall) < 1, tag + " split")
        copied, all_rounds, right, proposals = map(int, one(
            rf"MEASURED COPY entry 0 \S+ case {re.escape(tag)}: (\d+) of (\d+) rounds "
            r"without a draft step, (\d+) of (\d+) copied tokens right", block))
        check(all_rounds == rounds and copied <= proposals <= 3*copied and right <= proposals, tag + " copy")
        records.append(dict(historical_context=(62565, 196012, 980144)[i//3],
                            part=("first", "follow", "raw")[i % 3], case=tag, tokens=n, rounds=rounds,
                            rows=rows, accepted=accepted, median_verify_us=costs, mean_wall_us=wall,
                            mean_draft_us=draft, mean_before_us=before, mean_verify_us=verify,
                            mean_between_us=between, observed_us_per_token=us, commits_per_round=n/rounds,
                            copy_rounds=copied, copied=proposals, copied_right=right))
    for j in range(0, 9, 3):
        raw = records[j+2]
        check(raw["tokens"] == raw["rounds"] == records[j+1]["tokens"], "raw dimensions")
        for r in records[j:j+3]:
            r["break_even_commits_per_round_vs_raw"] = r["mean_wall_us"]/raw["observed_us_per_token"]
    return records


def anchors(root, text):
    path = pinned(root / f"ffn/work/verify/accept-draft_{text}.npz", text)
    with np.load(path, allow_pickle=False) as z:
        a, t, p, y = (z[k] for k in ("anchors", "tokens", "conf", "truth"))
    check(t.shape == p.shape == y.shape == (len(a), 7) and np.all(np.diff(a)>0), text + " shape")
    check(np.all(np.isfinite(p) & (p >= 0) & (p <= 1)) and np.all(t >= 0) and np.all(y >= 0), "anchor values")
    seq = np.diff(a) == 1
    check(np.array_equal(y[:-1, 1:][seq], y[1:, :-1][seq]), text + " discontinuous truth")
    spans = np.split(np.arange(len(a)), np.flatnonzero(~seq)+1)
    return a, t, p.astype(np.float32), y, spans


def replay(data, mode, profiles):
    width, limit = MODES[mode]
    a, t, p, y, spans = data
    rows = [0]*4
    accepted = [0]*4
    slots = [0]*4
    trace = []
    for run in spans:
        i = 0
        while i < len(run):
            j = run[i]
            k = min(width, len(run)-i)
            # The pinned screened Q8 drafter still has three slots even if capped at two rows.
            computed = 0
            if k > 1:
                product = np.cumprod(p[j, :3], dtype=np.float32)
                passing = int(np.cumprod(product >= np.float32(limit)).sum())
                computed = min(passing + 1, 3)
                # The legal 1.0 threshold controls skipped slots only in the
                # one-proposal diagnostic. Exact 1.0 continues computing slots.
                if mode != "fixed2gate":
                    k = min(k, 1 + passing)
            kept = int(np.cumprod(t[j, :k-1] == y[j, :k-1]).sum())
            rows[k-1] += 1
            accepted[kept] += 1
            slots[computed] += 1
            trace.append((int(j), k, kept, computed))
            i += 1+kept
    total, rounds = len(a), len(trace)
    check(total == sum(j*x for j, x in enumerate(accepted, 1)), "commit invariant")
    analysis = []
    for f, raw in zip(profiles[1::3], profiles[2::3]):
        # Price only verification. Draft, copy and driver times may all move with the policy.
        med = f["median_verify_us"]
        verify = sum(count*cost for count, cost in zip(rows, med) if count)
        analysis.append(dict(context=f["historical_context"], verify_proxy_us_per_token=verify/total,
                             remaining_us_per_round_to_beat_raw=(raw["observed_us_per_token"]*total-verify)/rounds,
                             remaining_us_per_round_at_130_tps=(1e6*total/130-verify)/rounds))
    target_rows=sum(k*x for k,x in enumerate(rows,1))
    return dict(mode=mode, spans=len(spans), tokens=total, rounds=rounds, commits_per_round=total/rounds,
                target_rows=target_rows, wasted_rows=target_rows-total, total_slots=sum(k*x for k,x in enumerate(slots)),
                rows_1_to_4=rows, accepted_0_to_3=accepted, computed_slots_0_to_3=slots,
                estimated_from_historical_verify_medians=analysis), trace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("/srv/dev/projects/hy41-flash"))
    parser.add_argument("--fixture", type=Path, help="new file with decimal FP32 bit patterns for C++ differential tests")
    args = parser.parse_args()
    profiles = measured(args.root)
    out = dict(schema="hy41.width.history.2", hardware_run=False, certification=False,
               source_sha256=DIGEST, historical_only=profiles, short_dfly_replay={},
               limitations=["Contiguous short teacher-forced anchors only. Gaps delimit independent spans.",
                            "No copy, cache-region cuts or forced row refresh in these short spans.",
                            "Cost sensitivity uses warmed historical follow-up verification medians only.",
                            "Remaining budget includes draft, copy, driver and all other overheads.",
                            "Historical seven-slot traces do not qualify a seven-proposal native layout."])
    fixture = []
    for text in ("code", "tool", "en"):
        data = anchors(args.root, text)
        a, t, p, y, spans = data
        group = out["short_dfly_replay"][text] = []
        control = None
        for mode in MODES:
            summary, trace = replay(data, mode, profiles)
            if mode=="fixed2":
                control=trace
            if mode=="fixed2gate":
                check(control is not None and [r[:3] for r in control]==[r[:3] for r in trace],
                      "paired positions, width or commit divergence")
                check(summary["total_slots"]=={"code":162,"tool":109,"en":173}[text] and
                      summary["wasted_rows"]=={"code":30,"tool":16,"en":52}[text],
                      "one-slot pre-registration disagreement")
            if mode == "adaptive4" and text in ("code", "tool"):
                check(summary["rounds"] == {"code": 129, "tool": 76}[text], "prior replay changed")
            group.append(summary)
            for j, k, kept, computed in trace:
                remaining = next(int(s[-1])-j+1 for s in spans if s[0] <= j <= s[-1])
                fixture.append(" ".join(map(str, (text, mode, int(a[j]), remaining, *p[j,:3].view(np.uint32),
                                                    *t[j,:3], *y[j,:3], k, kept, computed))))
    if args.fixture:
        with args.fixture.open("x") as f:
            f.write("\n".join(fixture)+"\n")
    print(json.dumps(out, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

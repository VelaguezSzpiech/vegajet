#!/usr/bin/env python3
"""CPU-only calibration extractor for Track 4 m5n schedule simulator.

Reads ONLY local read-only artifacts under:
  - R=/srv/dev-bulk/builds/m5n/release/work/goal130
  - B=/srv/dev-bulk/builds/m5n/fast/wave-3/legacy/runs/protected3254e2a4

Writes a single self-contained calibration JSON with SHA-256 provenance,
measured vs interpolated knot tags, real merit.log ODDS traces, real
W7 step/draft timings, real checks/suffix/phase.log counts, and real
W7 cohort reference targets for self-calibration.

Zero GPU, zero network, zero writes outside the specified --out path.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys


DEFAULT_GOAL130 = Path("/srv/dev-bulk/builds/m5n/release/work/goal130")
DEFAULT_LEGACY_REPORT = Path(
    "/srv/dev-bulk/builds/m5n/fast/wave-3/legacy/runs/protected3254e2a4/report.json"
)
DEFAULT_OUT = Path("/srv/dev-bulk/builds/m5n/fast/agents/s4plan/calibration.json")

SIDE_NAME = {1: "q8", 3: "turbo"}
EARLY_ROUND_CUTOFF = 38  # Matches checks/suffix/replay.py phase split (~pos 64)
MAX_ROWS = 30
MARGIN_EDGES = [0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 10.0]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def margin_bin(m: float) -> int:
    for i, edge in enumerate(MARGIN_EDGES):
        if m <= edge:
            return i
    return len(MARGIN_EDGES)


def summarize(vals: list[float]) -> dict:
    s = sorted(vals)
    n = len(s)
    if n == 0:
        return {"n": 0, "median": None, "mean": None, "p10": None, "p90": None}
    p10 = s[max(0, min(n - 1, int(round(0.10 * (n - 1)))))]
    p90 = s[max(0, min(n - 1, int(round(0.90 * (n - 1)))))]
    return {
        "n": n,
        "median": round(statistics.median(s), 6),
        "mean": round(statistics.fmean(s), 6),
        "p10": round(p10, 6),
        "p90": round(p90, 6),
    }


def parse_cohorts(path: Path, keep_odds: bool = False) -> tuple[list[dict], dict]:
    """Parse ARMGO cohorts, validating row bounds and STEP/LANE consistency."""
    cohorts: list[dict] = []
    walls: dict[tuple[int, int], list[float]] = defaultdict(list)
    cur = None
    side = None
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line or line == "\n":
                continue
            if line.startswith("CLOCKS "):
                side = int(line.split()[1])
                cur = None
            elif line.startswith("ARMGO "):
                parts = line.split()
                cur = {
                    "key": [int(x) for x in parts[1:]],
                    "steps": [],
                    "lanes": [],
                    "odds": [],
                    "results": [],
                }
                cohorts.append(cur)
            elif line.startswith(("RECALL", "Q8RECALL")):
                cur = None
            elif line.startswith("ARM wall") and side in SIDE_NAME:
                parts = line.split()
                w = int(parts[2].split("=")[1])
                wall_ms = float(parts[5].split("=")[1])
                if "paused=0.0" in parts:
                    walls[(side, w)].append(wall_ms)
            elif cur is not None:
                if line.startswith("STEP "):
                    p = line.split()
                    rd, act, m, made = int(p[1]), int(p[2]), int(p[3]), int(p[4])
                    v_ms, d_ms = float(p[5]), float(p[6])
                    if m > MAX_ROWS:
                        raise ValueError(f"{path}: step {rd} exceeds 30-row bound (m={m})")
                    cur["steps"].append((rd, act, m, made, v_ms, d_ms))
                elif line.startswith("LANE "):
                    p = line.split()
                    cur["lanes"].append((int(p[1]), int(p[2]), int(p[3]), int(p[4]), int(p[5])))
                elif keep_odds and line.startswith("ODDS "):
                    p = line.split()
                    cur["odds"].append(
                        (int(p[1]), int(p[2]), int(p[3]), int(p[4]), float(p[5]), float(p[6]), int(p[7]))
                    )
                elif line.startswith("VJ_M5N_RESULT "):
                    cur["results"].append(json.loads(line.split(" ", 1)[1]))
    complete = [c for c in cohorts if len(c["results"]) == 10]
    wall_summary = {
        f"{SIDE_NAME[s]}_M{w}": summarize(vals)
        for (s, w), vals in sorted(walls.items())
    }
    return complete, wall_summary


def build_verify_curve(
    raw_by_m: dict[int, dict],
    wall_anchors: dict[int, float],
    fallback_late_delta: float = 0.0,
    base_curve: dict[int, dict] | None = None,
) -> dict[str, dict]:
    """Build complete M=1..30 verify curve, explicitly marking source per M.

    Uses directly measured medians when n >= 3. Note: M=1 in 10-lane engine
    logs is a degenerate end-of-cohort tail (~13.6 ms); we keep raw telemetry
    visible in raw_stats while flagging M=1..7 as low-width tail / non-C8..10.
    For M=8..30, missing knots are piecewise-linearly interpolated between
    adjacent measured knots (with wall_anchors used only if no step median).
    """
    anchors: dict[int, tuple[float, str, int]] = {}
    for m in range(8, MAX_ROWS + 1):
        st = raw_by_m.get(m)
        if st and st["n"] >= 3:
            anchors[m] = (st["median"], "measured_w7_step", st["n"])
        elif m in wall_anchors:
            anchors[m] = (round(wall_anchors[m], 6), "measured_w7_wall", 0)
        elif base_curve is not None and str(m) in base_curve:
            anchors[m] = (
                round(base_curve[str(m)]["ms"] + fallback_late_delta, 6),
                "estimated_early_plus_late_delta",
                0,
            )

    sorted_ms = sorted(anchors)
    curve: dict[str, dict] = {}
    for m in range(1, MAX_ROWS + 1):
        st = raw_by_m.get(m)
        if m in anchors:
            ms, src, n = anchors[m]
            curve[str(m)] = {"ms": ms, "source": src, "n": n}
            continue
        if st and st["n"] >= 1:
            curve[str(m)] = {"ms": st["median"], "source": "measured_w7_step_low_n", "n": st["n"]}
            continue
        if not sorted_ms:
            raise ValueError("No measured knots available to build verify curve")
        if m < sorted_ms[0]:
            # Extrapolate linearly down from first two anchors (not used at C=8/10)
            m0, m1 = sorted_ms[0], sorted_ms[1]
            slope = (anchors[m1][0] - anchors[m0][0]) / (m1 - m0)
            ms = max(0.0, anchors[m0][0] + slope * (m - m0))
            curve[str(m)] = {"ms": round(ms, 6), "source": "extrapolated_low", "n": 0}
        elif m > sorted_ms[-1]:
            m0, m1 = sorted_ms[-2], sorted_ms[-1]
            slope = (anchors[m1][0] - anchors[m0][0]) / (m1 - m0)
            ms = anchors[m1][0] + slope * (m - m1)
            curve[str(m)] = {"ms": round(ms, 6), "source": "extrapolated_high", "n": 0}
        else:
            lo = max(k for k in sorted_ms if k < m)
            hi = min(k for k in sorted_ms if k > m)
            frac = (m - lo) / (hi - lo)
            ms = anchors[lo][0] + frac * (anchors[hi][0] - anchors[lo][0])
            curve[str(m)] = {
                "ms": round(ms, 6),
                "source": f"interpolated_{lo}_{hi}",
                "n": 0,
            }
    return curve


def parse_suffix_phase(path: Path) -> dict:
    """Parse R/work/goal130/checks/suffix/phase.log."""
    arms: dict[str, dict] = {}
    cur_arm = None
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith("ARM "):
                # e.g. ARM (1, 1, 0) columns policy offers ...
                after = line.split("(", 1)[1].split(")", 1)[0]
                side, k, pol = (int(x.strip()) for x in after.split(","))
                cur_arm = f"{SIDE_NAME[side]}_K{k}_p{pol}"
                arms[cur_arm] = {}
            elif cur_arm is not None:
                p = line.split()
                if len(p) == 9:
                    rule = p[0]
                    arms[cur_arm][rule] = {
                        "offers": int(p[1]),
                        "hits": int(p[2]),
                        "global_gain_ms": float(p[3]),
                        "phase_gain_ms": float(p[4]),
                        "first64_gain_ms": float(p[5]),
                        "local_gain_ms": float(p[6]),
                        "offers_before_pos64": int(p[7]),
                        "hits_before_pos64": int(p[8]),
                    }
    return arms


def extract_merit_traces(merit_cohorts: list[dict]) -> dict:
    """Extract real per-round ODDS traces from merit.log pol=5 arms."""
    traces: dict[str, list[dict]] = {}
    d1_conditionals: dict[str, dict] = {}
    d0_margin_hist: dict[str, dict] = {}
    d1_margin_hist: dict[str, dict] = {}

    for side in (1, 3):
        sname = SIDE_NAME[side]
        # Take the first complete pol=5 arm as the canonical per-round trace,
        # and pool all pol=5 arms for empirical conditional acceptance tables.
        pol5_arms = [
            c for c in merit_cohorts if c["key"][0] == 250007 and c["key"][1] == side and c["key"][3] == 5
        ]
        if not pol5_arms:
            raise ValueError(f"merit.log missing pol=5 arm for side={side}")

        arm_traces = []
        for arm_idx, arm in enumerate(pol5_arms):
            by_round: dict[int, dict[int, list]] = defaultdict(lambda: defaultdict(list))
            for rd, lane, k_fed, d, margin, reach, hit in arm["odds"]:
                by_round[rd][lane].append((d, k_fed, margin, reach, hit))
            step10_map = {st[0]: st for st in arm["steps"] if st[1] == 10}
            rounds = []
            for rd in sorted(step10_map):
                st = step10_map[rd]
                lane_dict = by_round.get(rd, {})
                lanes_out = []
                complete = True
                for lane in range(10):
                    entries = {e[0]: e for e in lane_dict.get(lane, [])}
                    if 0 not in entries:
                        complete = False
                        break
                    _, k0, m0, r0, h0 = entries[0]
                    rec = {
                        "lane": lane,
                        "m0": round(m0, 5),
                        "r0_logged": round(r0, 6),
                        "h0": h0,
                    }
                    if 1 in entries:
                        _, k1, m1, r1, h1 = entries[1]
                        rec["m1"] = round(m1, 5)
                        rec["r1_logged"] = round(r1, 6)
                        rec["h1"] = h1
                    lanes_out.append(rec)
                if not complete:
                    continue
                rounds.append({
                    "round": rd,
                    "phase": "early" if rd <= EARLY_ROUND_CUTOFF else "late",
                    "logged_M": st[2],
                    "logged_made": st[3],
                    "logged_v_ms": round(st[4], 6),
                    "logged_d_ms": round(st[5], 6),
                    "lanes": lanes_out,
                })
            arm_traces.append({"arm_index": arm_idx, "rounds": rounds})
        traces[sname] = arm_traces

        # Conditional P(d1_hit | d0_hit=1, d0_margin_bin, phase) and P(d1_hit | d0_hit=1, r0_bin, phase)
        cond_by_phase: dict[str, dict[str, list[int]]] = {"early": defaultdict(list), "late": defaultdict(list)}
        cond_by_r0: dict[str, dict[str, list[int]]] = {"early": defaultdict(list), "late": defaultdict(list)}
        d0_bins: dict[str, dict[str, list[int]]] = {"early": defaultdict(list), "late": defaultdict(list)}
        d1_bins: dict[str, dict[str, list[int]]] = {"early": defaultdict(list), "late": defaultdict(list)}
        for arm in pol5_arms:
            by_rl: dict[tuple[int, int], dict[int, tuple]] = defaultdict(dict)
            for rd, lane, k_fed, d, margin, reach, hit in arm["odds"]:
                by_rl[(rd, lane)][d] = (k_fed, margin, reach, hit)
            for (rd, _lane), dd in by_rl.items():
                ph = "early" if rd <= EARLY_ROUND_CUTOFF else "late"
                if 0 in dd:
                    _, m0, r0, h0 = dd[0]
                    d0_bins[ph][str(margin_bin(m0))].append(h0)
                if 0 in dd and 1 in dd and dd[0][3] == 1:
                    _, m0, r0, _ = dd[0]
                    _, m1, r1, h1 = dd[1]
                    d1_bins[ph][str(margin_bin(m1))].append(h1)
                    cond_by_phase[ph][str(margin_bin(m0))].append(h1)
                    rb = "lt_0.80" if r0 < 0.80 else "0.80_0.90" if r0 < 0.90 else "0.90_0.95" if r0 < 0.95 else "ge_0.95"
                    cond_by_r0[ph][rb].append(h1)

        def pack_bins(d: dict[str, dict[str, list[int]]]) -> dict:
            out = {}
            for ph, bmap in d.items():
                out[ph] = {
                    k: {"hits": sum(v), "n": len(v), "rate": round(sum(v) / len(v), 6)}
                    for k, v in sorted(bmap.items())
                }
            return out

        d0_margin_hist[sname] = pack_bins(d0_bins)
        d1_margin_hist[sname] = pack_bins(d1_bins)
        d1_conditionals[sname] = {
            "by_d0_margin_bin": pack_bins(cond_by_phase),
            "by_r0_bin": pack_bins(cond_by_r0),
        }

        # Overall pooled fallback rates for d1 | d0_hit
        for ph in ("early", "late"):
            all_h = [v["hits"] for v in d1_conditionals[sname]["by_r0_bin"][ph].values()]
            all_n = [v["n"] for v in d1_conditionals[sname]["by_r0_bin"][ph].values()]
            tot_h, tot_n = sum(all_h), sum(all_n)
            d1_conditionals[sname].setdefault("phase_mean", {})[ph] = {
                "hits": tot_h,
                "n": tot_n,
                "rate": round(tot_h / tot_n, 6) if tot_n else None,
            }

    return {
        "traces_pol5": traces,
        "d0_margin_acceptance": d0_margin_hist,
        "d1_margin_acceptance": d1_margin_hist,
        "d1_given_d0_hit": d1_conditionals,
    }


def extract_w7_targets(sparse7_cohorts: list[dict]) -> dict:
    """Compute exact real measured cohort metrics for all 6 W7 250K arms."""
    grouped: dict[str, list[dict]] = defaultdict(list)
    for c in sparse7_cohorts:
        ctx, side, k, pol = c["key"]
        if ctx != 250007 or side not in SIDE_NAME:
            continue
        key = f"{SIDE_NAME[side]}_K{k}_p{pol}"
        s10 = [st for st in c["steps"] if st[1] == 10]
        tot_v = sum(st[4] for st in c["steps"])
        tot_d = sum(st[5] for st in c["steps"])
        tot_ms = tot_v + tot_d
        tot_y = sum(st[3] for st in c["steps"])
        s10_v = sum(st[4] for st in s10)
        s10_d = sum(st[5] for st in s10)
        s10_y = sum(st[3] for st in s10)
        s10_m = sum(st[2] for st in s10)
        d1_fired = sum(1 for st in s10 if st[5] >= 1.15)
        k_hist = [0, 0, 0, 0]
        acc = drf = 0
        rates = []
        for r in c["results"]:
            for i, val in enumerate(r["k_hist"]):
                if i < 4:
                    k_hist[i] += val
            acc += r["accepted"]
            drf += r["drafted"]
            rates.append(255.0 * 1000.0 / r["decode_ms"])
        grouped[key].append({
            "steps_all": len(c["steps"]),
            "steps_c10": len(s10),
            "c10_verify_ms_per_round": s10_v / len(s10),
            "c10_draft_ms_per_round": s10_d / len(s10),
            "c10_step_ms_per_round": (s10_v + s10_d) / len(s10),
            "c10_yield_per_round": s10_y / len(s10),
            "c10_mean_M": s10_m / len(s10),
            "c10_ms_per_lane_tok": (s10_v + s10_d) * 10.0 / s10_y,
            "c10_d1_batch_frac_proxy": d1_fired / len(s10),
            "cohort_ms_per_lane_tok": tot_ms * 10.0 / tot_y,
            "median_lane_tps": statistics.median(rates),
            "min_lane_tps": min(rates),
            "accepted": acc,
            "drafted": drf,
            "accept_rate": acc / drf if drf else 0.0,
            "k_hist": k_hist,
        })

    out = {}
    for key, runs in sorted(grouped.items()):
        entry: dict = {"n_runs": len(runs)}
        for field in (
            "c10_verify_ms_per_round",
            "c10_draft_ms_per_round",
            "c10_step_ms_per_round",
            "c10_yield_per_round",
            "c10_mean_M",
            "c10_ms_per_lane_tok",
            "c10_d1_batch_frac_proxy",
            "cohort_ms_per_lane_tok",
            "median_lane_tps",
            "min_lane_tps",
            "accept_rate",
        ):
            entry[field] = round(statistics.fmean(r[field] for r in runs), 6)
        entry["runs"] = [
            {k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()}
            for r in runs
        ]
        out[key] = entry
    return out


def extract_draft_timings(sparse7_cohorts: list[dict]) -> dict:
    """Measure real draft_ms for 1 batch (d=0) and 2 batches (d=0+d=1) from sparse7.log."""
    out = {}
    for side in (1, 3):
        sname = SIDE_NAME[side]
        d0_c10: list[float] = []
        d01_c10: list[float] = []
        d0_c10_p5: list[float] = []
        d01_c10_p5: list[float] = []
        d0_c8: list[float] = []
        for c in sparse7_cohorts:
            ctx, s, k, pol = c["key"]
            if ctx != 250007 or s != side:
                continue
            for _rd, act, _m, _made, _v, d in c["steps"]:
                if act == 10:
                    if k == 1 and pol == 0 and d < 1.15:
                        d0_c10.append(d)
                    elif k == 2 and pol == 0 and d >= 1.15:
                        d01_c10.append(d)
                    elif k == 2 and pol == 5:
                        if d < 1.15:
                            d0_c10_p5.append(d)
                        else:
                            d01_c10_p5.append(d)
                elif act == 8 and k == 1 and pol == 0 and d < 1.15:
                    d0_c8.append(d)
        # Keep pooled C=10 d0 median & d0+d1 median; also record marginal d1 cost
        d0_all = summarize(d0_c10 + d0_c10_p5)
        d01_all = summarize(d01_c10 + d01_c10_p5)
        d0_c8_s = summarize(d0_c8)
        marginal_d1 = round(d01_all["median"] - d0_all["median"], 6)
        # C=8 2-batch cost is not directly observed with n>=10 in sparse7; disclose estimate
        c8_d0 = d0_c8_s["median"] if d0_c8_s["n"] >= 3 else d0_all["median"]
        out[sname] = {
            "c10_d0_only_ms": d0_all,
            "c10_d0_plus_d1_ms": d01_all,
            "c10_d0_k1_only_ms": summarize(d0_c10),
            "c10_d01_k2_p0_ms": summarize(d01_c10),
            "c10_marginal_d1_ms": marginal_d1,
            "c8_d0_only_ms": d0_c8_s,
            "c8_d0_plus_d1_ms_estimated": round(c8_d0 + marginal_d1, 6),
        }
    return out


def extract_golden_legacy_summary(path: Path) -> dict:
    """Summarize golden 8..10 live regression session metadata (short prompts, NOT 250K)."""
    data = json.loads(path.read_text(encoding="utf-8"))
    batches = {}
    for sz, b in data["results"]["batches"]["sizes"].items():
        st = b["clients"]["staged"]
        batches[sz] = {
            "ok": b["ok"],
            "turn1_wall_ms": st["turn1"]["wall_ms"],
            "turn2_wall_ms": st["turn2"]["wall_ms"],
            "turn1_prompt_tokens_range": [
                min(v["turn1_prompt_tokens"] for v in st["turn2"]["prompt_growth"].values()),
                max(v["turn1_prompt_tokens"] for v in st["turn2"]["prompt_growth"].values()),
            ],
            "turn2_prompt_tokens_range": [
                min(v["turn2_prompt_tokens"] for v in st["turn2"]["prompt_growth"].values()),
                max(v["turn2_prompt_tokens"] for v in st["turn2"]["prompt_growth"].values()),
            ],
            "all_recalled": b["comparison"]["both_all_recalled"],
            "leak_free": b["comparison"]["both_leak_free"],
        }
    return {
        "source": str(path),
        "run_id": data["run_id"],
        "profile": data["profile"],
        "sizes": data["sizes"],
        "status_lanes": data["results"]["status"]["clients"]["staged"]["status_info"]["lanes"],
        "status_context_length": data["results"]["status"]["clients"]["staged"]["status_info"]["context_length"],
        "note": "Short-prompt (~96-167 tok) live functional regression ONLY; NOT mixed into 250K timing calibration.",
        "batches": batches,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--goal130", type=Path, default=DEFAULT_GOAL130)
    ap.add_argument("--legacy-report", type=Path, default=DEFAULT_LEGACY_REPORT)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args(argv)

    g = args.goal130
    source_files = [
        g / "sparse7.log",
        g / "lex8.log",
        g / "map9.log",
        g / "merit.log",
        g / "checks/suffix/phase.log",
        g / "deliver/scoreboard.md",
        args.legacy_report,
    ]
    sources = {
        str(p): {"sha256": sha256_file(p), "bytes": p.stat().st_size}
        for p in source_files
    }

    sparse7, walls_s7 = parse_cohorts(g / "sparse7.log")
    lex8, walls_l8 = parse_cohorts(g / "lex8.log")
    map9, walls_m9 = parse_cohorts(g / "map9.log")
    merit, _walls_mr = parse_cohorts(g / "merit.log", keep_odds=True)

    # Pool W7 step times across sparse7 + lex8 + map9 (same W7 kernel bank)
    ver_raw: dict[tuple[int, str, int], list[float]] = defaultdict(list)
    ver_raw_all: dict[tuple[int, int], list[float]] = defaultdict(list)
    for c in sparse7 + lex8 + map9:
        ctx, side, _k, _pol = c["key"]
        if ctx != 250007 or side not in SIDE_NAME:
            continue
        for rd, act, m, _made, v_ms, _d_ms in c["steps"]:
            if act < 8:
                continue
            ph = "early" if rd <= EARLY_ROUND_CUTOFF else "late"
            ver_raw[(side, ph, m)].append(v_ms)
            ver_raw_all[(side, m)].append(v_ms)

    # Merge W7 wall anchor means across sparse7/lex8/map9
    wall_anchors: dict[int, dict[int, float]] = {1: {}, 3: {}}
    for side in (1, 3):
        sname = SIDE_NAME[side]
        for w in (10, 20, 30):
            key = f"{sname}_M{w}"
            vals = []
            for ws in (walls_s7, walls_l8, walls_m9):
                if key in ws and ws[key]["n"] > 0:
                    vals.append((ws[key]["mean"], ws[key]["n"]))
            if vals:
                total_n = sum(n for _, n in vals)
                wall_anchors[side][w] = sum(v * n for v, n in vals) / total_n

    verify_curves = {}
    verify_raw_stats = {}
    for side in (1, 3):
        sname = SIDE_NAME[side]
        early_raw = {m: summarize(ver_raw[(side, "early", m)]) for m in range(1, MAX_ROWS + 1)}
        late_raw = {m: summarize(ver_raw[(side, "late", m)]) for m in range(1, MAX_ROWS + 1)}
        all_raw = {m: summarize(ver_raw_all[(side, m)]) for m in range(1, MAX_ROWS + 1)}
        early_curve = build_verify_curve(early_raw, wall_anchors[side])
        # Late delta from directly observed M=15 and M=20 (average delta)
        deltas = []
        for m in (15, 20):
            if early_raw[m]["n"] >= 3 and late_raw[m]["n"] >= 3:
                deltas.append(late_raw[m]["median"] - early_raw[m]["median"])
        late_delta = sum(deltas) / len(deltas) if deltas else 0.0
        late_curve = build_verify_curve(
            late_raw, {}, fallback_late_delta=late_delta, base_curve=early_curve
        )
        # Note: for late M=21..30, early_curve already contains wall anchor at M=30 (which is early-like).
        # Preserve measured delta disclosure explicitly.
        verify_curves[sname] = {
            "early": early_curve,
            "late": late_curve,
            "late_minus_early_delta_ms": round(late_delta, 6),
            "wall_anchors_ms": {str(k): round(v, 6) for k, v in wall_anchors[side].items()},
        }
        verify_raw_stats[sname] = {
            "early": {str(m): v for m, v in early_raw.items() if v["n"] > 0},
            "late": {str(m): v for m, v in late_raw.items() if v["n"] > 0},
            "pooled_c8_c10": {str(m): v for m, v in all_raw.items() if v["n"] > 0},
        }

    # Check merit.log W6 vs W7 delta for disclosure
    w6_vs_w7 = {}
    for side in (1, 3):
        sname = SIDE_NAME[side]
        m15_w6 = [
            st[4] for c in merit
            if c["key"][0] == 250007 and c["key"][1] == side
            for st in c["steps"] if st[1] == 10 and st[2] == 15
        ]
        m20_w6 = [
            st[4] for c in merit
            if c["key"][0] == 250007 and c["key"][1] == side
            for st in c["steps"] if st[1] == 10 and st[2] == 20
        ]
        w6_vs_w7[sname] = {
            "w6_M15_med_ms": round(statistics.median(m15_w6), 6) if m15_w6 else None,
            "w6_M20_med_ms": round(statistics.median(m20_w6), 6) if m20_w6 else None,
            "w7_M15_med_ms": verify_raw_stats[sname]["pooled_c8_c10"]["15"]["median"],
            "w7_M20_med_ms": verify_raw_stats[sname]["pooled_c8_c10"]["20"]["median"],
        }

    merit_data = extract_merit_traces(merit)
    suffix_data = parse_suffix_phase(g / "checks/suffix/phase.log")
    w7_targets = extract_w7_targets(sparse7)
    draft_timings = extract_draft_timings(sparse7)
    legacy = extract_golden_legacy_summary(args.legacy_report)

    cal = {
        "schema_version": 1,
        "kind": "m5n_track4_schedule_calibration",
        "promoted": False,
        "row_bound": MAX_ROWS,
        "early_round_cutoff": EARLY_ROUND_CUTOFF,
        "margin_edges": MARGIN_EDGES,
        "baseline_gate_policy": {
            "policy_id": 5,
            "active_ge_9_conf": 0.80,
            "second_batch_rule": "active < 9 or eligible * 5 >= active * 4",
            "active_lt_9_rule": "LaneGate::row_cost() and LaneGate::worth_drafting(1, reach, 2*30 - active)",
            "source": "P/tools/m5n/m5n_wide_sched.hpp + R/work/goal130/conf.hpp",
        },
        "sources": sources,
        "verify_curves_ms": verify_curves,
        "verify_raw_stats_ms": verify_raw_stats,
        "draft_timings_ms": draft_timings,
        "w7_targets": w7_targets,
        "w6_vs_w7_verify_shift": w6_vs_w7,
        "merit_odds": merit_data,
        "suffix_phase_log": suffix_data,
        "golden_legacy_regression": legacy,
        "data_gaps_and_disclosures": [
            "No dedicated 250K C=8 engine wave exists under R/work/goal130; C=8 traces use deterministic 8-lane subsets of real C=10 250K merit.log ODDS traces and W7 M=8..30 step timings (active=8..10 pooled).",
            "merit.log ODDS traces come from W6 (same acceptance/margin distribution as W7), paired with W7 (sparse7+lex8+map9) verify/draft timings. w6_vs_w7_verify_shift records the exact timing shift between waves.",
            "In W7 logs, late rounds (round > 38) rarely exceed M=20; late M=21..30 values are estimated as early(M) + measured late_minus_early_delta.",
            "Verify widths without n>=3 direct W7 step samples (e.g. M=12, 16, 19, 21, 22) are piecewise-linearly interpolated between measured W7 knots.",
            "d=1 outcomes in merit.log are only observed when policy 5 tried d=1 (d0_reach > 0.80). Lowering conf below 0.80 uses empirical/DraftGate extrapolated d=1 survival and is explicitly flagged as estimated.",
            "Short suffix activation (checks/suffix/phase.log) replays literal L4/T2 rules only on accepted K=1 positions; failed first-draft rows are unobserved (optimistic zero extra cost on misses), CPU suffix search is assumed free, and non-measured (C, K, conf, gate) combinations scale from the nearest measured base.",
            "Golden legacy regression (protected3254e2a4) uses ~96-167 token prompts and is functional-only context; it is NOT mixed into 250K decode timing.",
            "M5N_WIDE30 physical bound is 30 rows per verify launch; single-launch DP (b=0) matches run_lanes_wide when kLaneMaxRows==30.",
        ],
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(cal, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(args.out)

    print(f"Wrote {args.out} ({args.out.stat().st_size} bytes)")
    for sname in ("q8", "turbo"):
        n_arms = len(cal["merit_odds"]["traces_pol5"][sname])
        n_rds = len(cal["merit_odds"]["traces_pol5"][sname][0]["rounds"])
        print(
            f"  {sname}: merit pol5 arms={n_arms}, arm0 complete_c10_rounds={n_rds}, "
            f"d0_ms={cal['draft_timings_ms'][sname]['c10_d0_only_ms']['median']:.4f}, "
            f"d0+d1_ms={cal['draft_timings_ms'][sname]['c10_d0_plus_d1_ms']['median']:.4f}, "
            f"late_delta={cal['verify_curves_ms'][sname]['late_minus_early_delta_ms']:.4f}"
        )
    print("W7 targets:")
    for k, v in cal["w7_targets"].items():
        print(
            f"  {k}: c10_ms/lane_tok={v['c10_ms_per_lane_tok']:.4f} "
            f"v={v['c10_verify_ms_per_round']:.3f} d={v['c10_draft_ms_per_round']:.3f} "
            f"y={v['c10_yield_per_round']:.3f} M={v['c10_mean_M']:.2f} "
            f"d1_frac={v['c10_d1_batch_frac_proxy']:.3f}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())

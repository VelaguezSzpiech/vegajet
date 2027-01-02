#!/usr/bin/env python3
"""CPU-only Track 4 schedule simulator screen script for vegajet-ops/sweep.py.

Simulates m5n wide lane scheduling (K in {1, 2}, confidence threshold, short
suffix activation {0, 1}, baseline gate policy 5, hard 30-row bound) over REAL
measured W7 timings (sparse7/lex8/map9), REAL W6 per-round ODDS traces
(merit.log), and REAL literal suffix replay counts (checks/suffix/phase.log).

Designed to be called by /srv/dev/projects/vegajet-ops/sweep.py:
  sweep.py --space space.json --strategy grid --direction lower \
      --screen 'python3 -B screen.py --calibration calibration.json' --out report.json

Safety & honesty guarantees:
  - Pure CPU stdlib Python; zero GPU, gpuq, network, subprocess, or live edits.
  - Requires verified calibration by default (SHA-256 + 6-arm W7 error bound).
  - Never promotes anything ("promoted": false always).
  - Discloses every estimate, interpolation, and replay limitation per row.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys


DEFAULT_CALIBRATION = Path("/srv/dev-bulk/builds/m5n/fast/agents/s4plan/calibration.json")
MAX_PHYSICAL_ROWS = 30
DEFAULT_CAL_TOL = 0.05  # 5% max relative error on 6 real W7 cohorts
VALID_CASES = ("q8_C8_250k", "q8_C10_250k", "turbo_C8_250k", "turbo_C10_250k")

# Exact C++ DraftGate(true) constants from P/core/m5n_spec.hpp
DG_EDGES = (0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 10.0)
DG_PRIOR = (0.21, 0.34, 0.45, 0.45, 0.57, 0.66, 0.88, 0.97, 0.99)

# Exact C++ wide::Curve M5N_PACKED initial curve from P/tools/m5n/m5n_wide_sched.hpp
INITIAL_PACKED_CURVE = (
    0.0, 6.6, 8.2, 9.1, 10.0, 10.7, 11.3, 11.7, 12.4, 13.0,
    13.9, 14.7, 15.7, 16.0, 16.3, 16.8, 17.8, 18.6, 19.2, 20.6,
    20.3, 22.0, 23.4, 24.0, 23.8, 25.3, 26.1, 26.6, 27.1, 27.4, 27.7,
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class DraftGate:
    """Exact port of vegajet::m5n::DraftGate(fast=true) for kMtpDepth=3."""

    def __init__(self) -> None:
        self.hit = [[4.0 * p for p in DG_PRIOR] for _ in range(3)]
        self.seen = [[4.0] * 9 for _ in range(3)]

    @staticmethod
    def bucket(margin: float) -> int:
        for i, e in enumerate(DG_EDGES):
            if margin <= e:
                return i
        return 8

    def p(self, depth: int, margin: float) -> float:
        b = self.bucket(margin)
        return self.hit[depth][b] / self.seen[depth][b]

    def gain(self, depth: int, reach: float, cost: float) -> float:
        g = 0.0
        n = 0.0
        for b in range(9):
            seen = self.seen[depth][b]
            val = reach * self.hit[depth][b] - cost * seen
            if val > 0.0:
                g += val
            n += seen
        return g / n if n > 0.0 else 0.0

    def learn(self, depth: int, margin: float, ok: float) -> None:
        b = self.bucket(margin)
        self.hit[depth][b] = self.hit[depth][b] * 0.995 + ok
        self.seen[depth][b] = self.seen[depth][b] * 0.995 + 1.0


class LaneGate:
    """Exact port of vegajet::m5n::LaneGate from P/tools/m5n/m5n_lane_sched.hpp."""

    def __init__(self, max_rows: int = MAX_PHYSICAL_ROWS) -> None:
        prior = [0.0, 4.84, 6.07, 6.88, 7.58, 8.3, 9.05, 9.8, 10.55]
        draft = [0.0, 0.36, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1]
        for m in range(9, max_rows + 1):
            prior.append(prior[-1] + 0.75)
            draft.append(draft[-1] + 0.1)
        self.draft_ms = draft
        self.prior_sum = [0.0, 0.0, 0.0, 0.0, 0.0]
        self.data = [0.0, 0.0, 0.0, 0.0, 0.0]
        for m in range(2, len(prior)):
            self._add(self.prior_sum, m, prior[m], 4.0)
        self.tok = 25.0
        self.ms = 50.0
        self.odds = DraftGate()

    @staticmethod
    def _add(s: list[float], rows: int, ms: float, w: float) -> None:
        m = float(rows)
        s[0] += w
        s[1] += w * m
        s[2] += w * ms
        s[3] += w * m * m
        s[4] += w * m * ms

    def row_ms(self) -> float:
        n = self.prior_sum[0] + self.data[0]
        x = self.prior_sum[1] + self.data[1]
        y = self.prior_sum[2] + self.data[2]
        xx = self.prior_sum[3] + self.data[3]
        xy = self.prior_sum[4] + self.data[4]
        denom = n * xx - x * x
        if denom <= 0.0:
            return 0.0
        return max(0.0, (n * xy - x * y) / denom)

    def rate(self) -> float:
        return self.tok / self.ms if self.ms > 0.0 else 0.0

    def row_cost(self) -> float:
        return self.rate() * self.row_ms()

    def worth_drafting(self, depth: int, reaches: list[float], room: int) -> bool:
        cost = self.row_cost()
        gains = sorted((self.odds.gain(depth, r, cost) for r in reaches), reverse=True)
        total = sum(gains[:room])
        idx = min(len(reaches), len(self.draft_ms) - 1)
        return total > self.rate() * self.draft_ms[idx]

    def drafted(self, rows: int, ms: float) -> None:
        if ms > 0.0 and rows < len(self.draft_ms):
            self.draft_ms[rows] += 0.05 * (ms - self.draft_ms[rows])

    def stepped(self, rows: int, ms: float, draft_ms: float, tokens: float) -> None:
        if ms <= 0.0:
            return
        for i in range(5):
            self.data[i] *= 0.99
        if rows > 1:
            self._add(self.data, rows, ms, 1.0)
        self.tok = self.tok * 0.98 + tokens
        self.ms = self.ms * 0.98 + ms + draft_ms


def select_wide(
    reaches_by_lane: list[list[float]],
    curve_ms: list[float],
    draft_ms: float,
    max_rows: int,
) -> tuple[list[int], int, float]:
    """Exact prefix-constrained single-launch DP matching wide::select (M=30).

    Each lane is indivisible and chooses run length n in 1..len(reaches_by_lane[i]).
    Maximizes sum(reach) / (curve_ms[total_rows] + draft_ms).
    """
    n_lanes = len(reaches_by_lane)
    if n_lanes > max_rows:
        raise ValueError(f"active lanes {n_lanes} exceed max_rows {max_rows}")
    # dp[a] = (best_gain, runs_list)
    neg_inf = -1.0
    dp_gain = [neg_inf] * (max_rows + 1)
    dp_runs: list[list[int] | None] = [None] * (max_rows + 1)
    dp_gain[0] = 0.0
    dp_runs[0] = []

    for rlist in reaches_by_lane:
        nxt_gain = [neg_inf] * (max_rows + 1)
        nxt_runs: list[list[int] | None] = [None] * (max_rows + 1)
        max_len = len(rlist)
        # Precompute prefix sums for this lane
        prefix = [0.0] * max_len
        acc = 0.0
        for d, val in enumerate(rlist):
            acc += val
            prefix[d] = acc
        for a in range(max_rows + 1):
            base_g = dp_gain[a]
            if base_g < 0.0:
                continue
            base_r = dp_runs[a]
            assert base_r is not None
            for d in range(max_len):
                na = a + d + 1
                if na > max_rows:
                    break
                cand_g = base_g + prefix[d]
                if cand_g > nxt_gain[na]:
                    nxt_gain[na] = cand_g
                    nxt_runs[na] = base_r + [d + 1]
        dp_gain = nxt_gain
        dp_runs = nxt_runs

    best_rate = -1.0
    best_a = n_lanes
    best_runs = [1] * n_lanes
    for a in range(n_lanes, max_rows + 1):
        if dp_gain[a] < 0.0:
            continue
        denom = curve_ms[a] + draft_ms
        if denom <= 0.0:
            continue
        rate = dp_gain[a] / denom
        if rate > best_rate:
            best_rate = rate
            best_a = a
            assert dp_runs[a] is not None
            best_runs = dp_runs[a]
    return best_runs, best_a, best_rate


def lookup_verify_ms(cal: dict, side: str, phase: str, m: int) -> tuple[float, str]:
    entry = cal["verify_curves_ms"][side][phase][str(m)]
    return float(entry["ms"]), str(entry["source"])


def lookup_draft_ms(cal: dict, side: str, c: int, fired_d1: bool) -> tuple[float, str]:
    dt = cal["draft_timings_ms"][side]
    if c >= 9:
        if fired_d1:
            return float(dt["c10_d0_plus_d1_ms"]["median"]), "measured_w7_c10_d0_plus_d1"
        return float(dt["c10_d0_only_ms"]["median"]), "measured_w7_c10_d0_only"
    # C=8: d0 only has small direct n; d0+d1 is estimated with C=10 marginal d1
    c8_d0 = dt["c8_d0_only_ms"]
    if not fired_d1:
        if c8_d0["n"] >= 3:
            return float(c8_d0["median"]), f"measured_w7_c8_d0_only_n{c8_d0['n']}"
        return float(dt["c10_d0_only_ms"]["median"]), "estimated_c8_from_c10_d0_only"
    return float(dt["c8_d0_plus_d1_ms_estimated"]), "estimated_c8_d0_plus_c10_marginal_d1"


def conditional_d1_prob(cal: dict, side: str, phase: str, r0: float) -> float:
    """Empirical Bayes P(d1_hit | d0_hit=1, r0_bin) with shrinkage against tiny cells.

    merit.log only logs d=1 when policy 5 fires (mostly early, r0 >= 0.80).
    Unpooled late cells can be tiny (e.g. n=28, 24/28=0.857), so we pool across
    phases within each r0 bin and shrink toward a conservative DraftGate-aligned
    prior (0.35 for r0 < 0.90, 0.50 for >= 0.90). Explicitly disclosed as an
    estimate whenever used.
    """
    tbl = cal["merit_odds"]["d1_given_d0_hit"][side]["by_r0_bin"]
    rb = "lt_0.80" if r0 < 0.80 else "0.80_0.90" if r0 < 0.90 else "0.90_0.95" if r0 < 0.95 else "ge_0.95"
    # Unobserved r0 < 0.80 falls back monotonically using the 0.80_0.90 cell shrunk toward 0.30.
    if rb == "lt_0.80":
        prior, lookup_rb, weight = 0.30, "0.80_0.90", 32.0
    elif rb == "0.80_0.90":
        prior, lookup_rb, weight = 0.35, "0.80_0.90", 32.0
    elif rb == "0.90_0.95":
        prior, lookup_rb, weight = 0.50, "0.90_0.95", 32.0
    else:
        prior, lookup_rb, weight = 0.60, "ge_0.95", 32.0
    hits = 0.0
    n = 0.0
    for ph in ("early", "late"):
        cell = tbl.get(ph, {}).get(lookup_rb)
        if cell:
            hits += float(cell["hits"])
            n += float(cell["n"])
    if rb == "lt_0.80":
        # Conservative cap: weak d0 (<0.80) should not exceed observed 0.80-0.90 rate
        rate_80_90 = (hits + weight * prior) / (n + weight)
        return min(rate_80_90, 0.35)
    return (hits + weight * prior) / (n + weight)


def suffix_adjustment(
    cal: dict,
    side: str,
    c: int,
    max_k: int,
    gate_policy: int,
    conf: float,
    suffix_rule: str,
    phase_round_data: list[dict],
    max_rows: int,
) -> tuple[float, float, float, float, list[str]]:
    """Compute REAL checks/suffix/phase.log marginal verify cost & extra hits.

    Returns (extra_verify_ms, extra_hits, offers_added, rows_capped, disclosures).
    """
    sfx_all = cal["suffix_phase_log"]
    # When max_k == 1 there is no second draft batch, so gate_policy 5 is
    # behaviorally identical to gate_policy 0 (direct match to *_K1_p0).
    effective_pol = 0 if max_k == 1 else gate_policy
    direct_key = f"{side}_K{max_k}_p{effective_pol}"
    disclosures: list[str] = [
        f"suffix_{suffix_rule}_optimistic_failed_first_unobserved",
        f"suffix_{suffix_rule}_assumes_free_cpu_search_and_append",
    ]
    scaled = False
    if direct_key in sfx_all and suffix_rule in sfx_all[direct_key]:
        entry = sfx_all[direct_key][suffix_rule]
        base_rounds = 318.0 if (side == "q8" and max_k == 2) else 324.0 if (side == "q8" and max_k == 1) else 319.0 if (side == "turbo" and max_k == 2) else 340.0
        if c != 10 or abs(conf - 0.80) > 1e-9:
            scaled = True
            disclosures.append(f"suffix_scaled_from_{direct_key}_c10_conf0.80")
    else:
        # Nearest measured base in checks/suffix/phase.log
        fallback_key = f"{side}_K1_p0" if max_k == 1 else f"{side}_K2_p5"
        entry = sfx_all[fallback_key][suffix_rule]
        base_rounds = 324.0 if (side == "q8" and max_k == 1) else 318.0 if (side == "q8" and max_k == 2) else 340.0 if (side == "turbo" and max_k == 1) else 319.0
        scaled = True
        disclosures.append(f"suffix_estimated_from_{fallback_key}")

    # Phase split: checks/suffix/phase.log uses ~pos 64 (~38 rounds per cohort)
    early_base_rounds = 76.0  # 2 pooled runs x 38 rounds
    late_base_rounds = max(1.0, base_rounds - early_base_rounds)

    e_off = entry["offers_before_pos64"]
    e_hit = entry["hits_before_pos64"]
    l_off = max(0, entry["offers"] - e_off)
    l_hit = max(0, entry["hits"] - e_hit)

    # Measured base K=1-accepted slots per round (for scaling if policy/conf/C differs)
    base_e_k1_acc = {"q8_K1_p0": 7.6, "q8_K2_p5": 3.0, "turbo_K1_p0": 7.6, "turbo_K2_p5": 3.1}.get(
        direct_key if direct_key in sfx_all else (f"{side}_K1_p0" if max_k == 1 else f"{side}_K2_p5"),
        5.0,
    )
    base_l_k1_acc = {"q8_K1_p0": 5.3, "q8_K2_p5": 4.7, "turbo_K1_p0": 5.2, "turbo_K2_p5": 4.6}.get(
        direct_key if direct_key in sfx_all else (f"{side}_K1_p0" if max_k == 1 else f"{side}_K2_p5"),
        4.8,
    )

    extra_v_ms = 0.0
    extra_hits = 0.0
    offers_added = 0.0
    rows_capped = 0.0
    for rd in phase_round_data:
        ph = rd["phase"]
        m_base = rd["M"]
        k1_acc = rd["k1_accepted_slots"]
        if ph == "early":
            rate_off = e_off / early_base_rounds
            hit_rate = e_hit / e_off if e_off > 0 else 0.0
            scale = (k1_acc / base_e_k1_acc) if (scaled and base_e_k1_acc > 0) else 1.0
        else:
            rate_off = l_off / late_base_rounds
            hit_rate = l_hit / l_off if l_off > 0 else 0.0
            scale = (k1_acc / base_l_k1_acc) if (scaled and base_l_k1_acc > 0) else 1.0
        if scaled:
            scale = max(0.0, min(scale, 1.5))
        cand_add = min(rate_off * scale, float(k1_acc))
        headroom = max(0.0, float(max_rows - m_base))
        if cand_add > headroom:
            rows_capped += cand_add - headroom
            cand_add = headroom
        if cand_add <= 0.0:
            continue
        # Linear fractional verify cost between floor(m_base+cand_add) and ceil(...)
        m_new = m_base + cand_add
        m_lo = int(math.floor(m_new))
        m_hi = min(max_rows, m_lo + 1)
        frac = m_new - m_lo
        v_base, _ = lookup_verify_ms(cal, side, ph, m_base)
        v_lo, _ = lookup_verify_ms(cal, side, ph, m_lo)
        v_hi, _ = lookup_verify_ms(cal, side, ph, m_hi)
        v_new = v_lo + frac * (v_hi - v_lo)
        extra_v_ms += max(0.0, v_new - v_base)
        offers_added += cand_add
        extra_hits += cand_add * hit_rate

    return extra_v_ms, extra_hits, offers_added, rows_capped, disclosures


def simulate_case(
    cal: dict,
    side: str,
    c: int,
    max_k: int,
    conf: float,
    suffix: int,
    gate_policy: int,
    max_rows: int = MAX_PHYSICAL_ROWS,
    suffix_rule: str = "L4",
    c8_conf_mode: str = "baseline",
    arm_index: int = 0,
) -> dict:
    """Run deterministic CPU schedule simulation on real merit.log ODDS traces."""
    if max_k not in (1, 2):
        raise ValueError(f"K must be 1 or 2, got {max_k}")
    if max_rows > MAX_PHYSICAL_ROWS or max_rows < c:
        raise ValueError(f"max_rows={max_rows} violates [{c}, {MAX_PHYSICAL_ROWS}] bound")
    if not (0.0 <= conf <= 1.0):
        raise ValueError(f"conf={conf} outside [0, 1]")
    if suffix not in (0, 1):
        raise ValueError(f"suffix must be 0 or 1, got {suffix}")
    if gate_policy not in (0, 3, 4, 5):
        raise ValueError(f"unsupported gate policy {gate_policy}")

    rounds = cal["merit_odds"]["traces_pol5"][side][arm_index]["rounds"]
    lane_gate = LaneGate(max_rows=max_rows)
    curve_ms = list(INITIAL_PACKED_CURVE[: max_rows + 1])

    # Track per-lane running averages for M5N_PACKED fairness credit (active >= 9)
    emitted_lane = [0.0] * c
    rounds_lane = [0.0] * c

    total_verify_ms = 0.0
    total_draft_ms = 0.0
    total_yield = 0.0
    total_M = 0
    d1_batch_rounds = 0
    d1_rows_selected = 0
    d1_rows_observed_real = 0
    d1_rows_estimated = 0
    max_m_seen = 0
    k_hist = [0, 0, 0]
    interp_verify_hits: set[str] = set()
    draft_sources: set[str] = set()
    estimates: set[str] = set()
    phase_round_data: list[dict] = []

    if c == 8:
        estimates.add("c8_uses_deterministic_8_lane_subset_of_real_c10_merit_trace")
        if c8_conf_mode == "baseline":
            estimates.add("c8_baseline_gate_uses_lanegate_row_cost_not_conf_threshold")
        else:
            estimates.add("c8_conf_mode_sweep_applies_conf_below_active9_hypothetical")
    if gate_policy == 5 and abs(conf - 0.80) > 1e-9 and c >= 9:
        estimates.add("conf_swept_away_from_baseline_0.80")
    if conf < 0.80 and max_k >= 2:
        estimates.add("d1_below_0.80_uses_empirical_conditional_survival_estimate")

    for rd_rec in rounds:
        ph = rd_rec["phase"]
        lanes = rd_rec["lanes"][:c]

        # Depth 0 draft (all active lanes)
        d0_reaches: list[float] = []
        for lrec in lanes:
            m0 = lrec["m0"]
            p0 = lane_gate.odds.p(0, m0)
            d0_reaches.append(p0)

        # Depth 1 eligibility and second-batch gate
        go_d1: list[int] = []
        go_d1_reach: list[float] = []
        use_conf = (c >= 9) or (c8_conf_mode == "sweep")
        thr = conf if use_conf else lane_gate.row_cost()
        if max_k >= 2:
            for i, r0 in enumerate(d0_reaches):
                if r0 > thr:
                    go_d1.append(i)
                    go_d1_reach.append(r0)

        fire_d1 = False
        if max_k >= 2 and go_d1:
            if gate_policy == 0:
                fire_d1 = True
            elif gate_policy == 3:
                fire_d1 = (c < 9) or (len(go_d1) >= 6)
            elif gate_policy == 4:
                fire_d1 = (c < 9) or lane_gate.worth_drafting(1, go_d1_reach, len(go_d1))
            elif gate_policy == 5:
                if c < 9:
                    fire_d1 = lane_gate.worth_drafting(1, go_d1_reach, 2 * max_rows - c)
                else:
                    fire_d1 = len(go_d1) * 5 >= c * 4
        if fire_d1:
            d1_batch_rounds += 1

        # Build candidate reach chains per lane
        reaches_by_lane: list[list[float]] = []
        d1_meta: dict[int, tuple[float, bool, float | None]] = {}
        for i, lrec in enumerate(lanes):
            chain = [1.0, d0_reaches[i]]
            if fire_d1 and i in go_d1:
                if "m1" in lrec and "h1" in lrec:
                    p1 = lane_gate.odds.p(1, lrec["m1"])
                    d1_meta[i] = (p1, True, float(lrec["h1"]))
                else:
                    p1 = conditional_d1_prob(cal, side, ph, d0_reaches[i])
                    d1_meta[i] = (p1, False, None)
                chain.append(d0_reaches[i] * d1_meta[i][0])
            reaches_by_lane.append(chain)

        # Fairness reweighting matching M5N_PACKED in m5n_wide_sched.hpp (active >= 9)
        if c >= 9:
            rates = [
                (emitted_lane[i] + 6.4) / (4.0 + rounds_lane[i])
                for i in range(c)
            ]
            avg_rate = sum(rates) / c
            for i in range(c):
                mult = max(0.60, min(1.40, 1.0 + 0.65 * (avg_rate - rates[i])))
                for j in range(1, len(reaches_by_lane[i])):
                    reaches_by_lane[i][j] *= mult

        draft_ms, d_src = lookup_draft_ms(cal, side, c, fire_d1)
        draft_sources.add(d_src)
        if d_src.startswith("estimated_"):
            estimates.add(d_src)

        runs, m_sel, _rate = select_wide(reaches_by_lane, curve_ms, draft_ms, max_rows)
        assert c <= m_sel <= max_rows
        if m_sel > max_m_seen:
            max_m_seen = m_sel

        v_ms, v_src = lookup_verify_ms(cal, side, ph, m_sel)
        if not v_src.startswith("measured_"):
            interp_verify_hits.add(f"{ph}:M{m_sel}:{v_src}")

        # Realized emitted tokens & online learning
        made = 0.0
        k1_acc_slots = 0
        for i, lrec in enumerate(lanes):
            k_sel = runs[i] - 1
            k_hist[k_sel] += 1
            h0 = float(lrec["h0"])
            # Always learn d=0 from target truth (DraftGate learns on committed path)
            lane_gate.odds.learn(0, lrec["m0"], h0)
            em = 1.0
            if k_sel >= 1 and h0 > 0.0:
                em += 1.0
                if k_sel == 1:
                    k1_acc_slots += 1
                if k_sel >= 2:
                    d1_rows_selected += 1
                    p1, is_real, h1_opt = d1_meta[i]
                    if is_real and h1_opt is not None:
                        d1_rows_observed_real += 1
                        em += h1_opt
                        lane_gate.odds.learn(1, lrec["m1"], h1_opt)
                    else:
                        d1_rows_estimated += 1
                        em += p1
            made += em
            emitted_lane[i] += em
            rounds_lane[i] += 1.0

        # Online updates matching wide::Curve and LaneGate
        curve_ms[m_sel] += 0.12 * (v_ms - curve_ms[m_sel])
        lane_gate.drafted(c, draft_ms)
        lane_gate.stepped(m_sel, v_ms, draft_ms, made)

        total_verify_ms += v_ms
        total_draft_ms += draft_ms
        total_yield += made
        total_M += m_sel
        phase_round_data.append({
            "phase": ph,
            "M": m_sel,
            "k1_accepted_slots": k1_acc_slots,
        })

    n_rounds = len(rounds)
    if interp_verify_hits:
        estimates.add(f"interpolated_or_estimated_verify_M({len(interp_verify_hits)}_cells)")
    if d1_rows_estimated > 0:
        estimates.add(
            f"d1_unlogged_outcomes_estimated({d1_rows_estimated}/{max(1, d1_rows_selected)}_selected_d1_rows)"
        )

    sfx_v_ms = 0.0
    sfx_hits = 0.0
    sfx_offers = 0.0
    sfx_capped = 0.0
    if suffix == 1:
        sfx_v_ms, sfx_hits, sfx_offers, sfx_capped, sfx_disc = suffix_adjustment(
            cal, side, c, max_k, gate_policy, conf, suffix_rule, phase_round_data, max_rows
        )
        estimates.update(sfx_disc)
        total_verify_ms += sfx_v_ms
        total_yield += sfx_hits

    total_ms = total_verify_ms + total_draft_ms
    ms_per_lane_tok = total_ms * c / total_yield
    ms_per_agg_tok = total_ms / total_yield
    lane_tps = 1000.0 / ms_per_lane_tok

    return {
        "side": side,
        "C": c,
        "K": max_k,
        "conf": conf,
        "suffix": suffix,
        "gate_policy": gate_policy,
        "max_rows": max_rows,
        "max_M_seen": max_m_seen,
        "rounds": n_rounds,
        "verify_ms_per_round": round(total_verify_ms / n_rounds, 5),
        "draft_ms_per_round": round(total_draft_ms / n_rounds, 5),
        "step_ms_per_round": round(total_ms / n_rounds, 5),
        "yield_per_round": round(total_yield / n_rounds, 5),
        "mean_M": round(total_M / n_rounds, 4),
        "d1_batch_frac": round(d1_batch_rounds / n_rounds, 5),
        "d1_rows_selected": d1_rows_selected,
        "d1_rows_observed_real": d1_rows_observed_real,
        "d1_rows_estimated": d1_rows_estimated,
        "suffix_extra_verify_ms_per_round": round(sfx_v_ms / n_rounds, 5),
        "suffix_extra_hits_per_round": round(sfx_hits / n_rounds, 5),
        "suffix_offers_per_round": round(sfx_offers / n_rounds, 5),
        "suffix_rows_capped_per_round": round(sfx_capped / n_rounds, 5),
        "ms_per_lane_tok": round(ms_per_lane_tok, 6),
        "ms_per_agg_tok": round(ms_per_agg_tok, 6),
        "mean_lane_tps": round(lane_tps, 4),
        "k_hist": k_hist,
        "draft_sources": sorted(draft_sources),
        "interpolated_verify_cells": sorted(interp_verify_hits),
        "estimates": sorted(estimates),
    }


def verify_calibration(cal: dict, tol: float, skip_source_hash: bool = False) -> dict:
    """Verify source SHA-256 provenance and 6-arm W7 calibration accuracy."""
    if cal.get("kind") != "m5n_track4_schedule_calibration":
        raise ValueError("unexpected calibration kind")
    if cal.get("promoted") is not False:
        raise ValueError("calibration must have promoted=false")
    if cal.get("row_bound") != MAX_PHYSICAL_ROWS:
        raise ValueError(f"calibration row_bound must be {MAX_PHYSICAL_ROWS}")

    hash_checks = {}
    if not skip_source_hash:
        for path_str, meta in cal["sources"].items():
            p = Path(path_str)
            if not p.is_file():
                raise ValueError(f"calibration source missing: {path_str}")
            actual = sha256_file(p)
            if actual != meta["sha256"]:
                raise ValueError(
                    f"calibration source SHA-256 mismatch for {path_str}: "
                    f"expected {meta['sha256'][:12]}, got {actual[:12]}"
                )
            hash_checks[Path(path_str).name] = "OK"

    checks = []
    max_abs_rel_err = 0.0
    sq_errs = []
    for side in ("q8", "turbo"):
        for k, pol in ((1, 0), (2, 0), (2, 5)):
            tkey = f"{side}_K{k}_p{pol}"
            target = cal["w7_targets"][tkey]
            sim = simulate_case(
                cal, side=side, c=10, max_k=k, conf=0.80, suffix=0, gate_policy=pol
            )
            real_val = float(target["c10_ms_per_lane_tok"])
            sim_val = float(sim["ms_per_lane_tok"])
            rel_err = (sim_val - real_val) / real_val
            abs_rel = abs(rel_err)
            max_abs_rel_err = max(max_abs_rel_err, abs_rel)
            sq_errs.append(rel_err * rel_err)
            checks.append({
                "arm": tkey,
                "real_ms_per_lane_tok": round(real_val, 6),
                "sim_ms_per_lane_tok": round(sim_val, 6),
                "rel_err": round(rel_err, 6),
                "real_M": round(float(target["c10_mean_M"]), 3),
                "sim_M": sim["mean_M"],
                "real_d1_frac": round(float(target["c10_d1_batch_frac_proxy"]), 3),
                "sim_d1_frac": sim["d1_batch_frac"],
                "real_yield": round(float(target["c10_yield_per_round"]), 3),
                "sim_yield": sim["yield_per_round"],
                "within_tol": abs_rel <= tol,
            })

    rmse = math.sqrt(sum(sq_errs) / len(sq_errs))
    passed = max_abs_rel_err <= tol
    return {
        "passed": passed,
        "tol": tol,
        "max_abs_rel_err": round(max_abs_rel_err, 6),
        "rmse_rel_err": round(rmse, 6),
        "source_hashes_verified": not skip_source_hash,
        "source_hash_count": len(hash_checks),
        "arms": checks,
    }


def parse_spec(spec_text: str) -> dict:
    """Parse 'K=2 conf=0.80 suffix=0' into typed parameter dict."""
    params: dict = {}
    for tok in spec_text.split():
        if "=" not in tok:
            raise ValueError(f"invalid spec token: {tok!r}")
        k, v = tok.split("=", 1)
        if k in params:
            raise ValueError(f"duplicate parameter in spec: {k}")
        if k in ("K", "suffix", "gate", "max_rows"):
            params[k] = int(v)
        elif k == "conf":
            params[k] = float(v)
        elif k in ("suffix_rule", "c8_conf_mode"):
            params[k] = v
        else:
            raise ValueError(f"unknown spec parameter: {k}")
    if "K" not in params or "conf" not in params or "suffix" not in params:
        raise ValueError("spec must specify K, conf, and suffix")
    params.setdefault("gate", 5)
    params.setdefault("max_rows", MAX_PHYSICAL_ROWS)
    params.setdefault("suffix_rule", "L4")
    params.setdefault("c8_conf_mode", "baseline")
    return params


def parse_case(name: str) -> tuple[str, int]:
    if name not in VALID_CASES:
        raise ValueError(f"unsupported case {name!r}; expected one of {VALID_CASES}")
    side, c_tok, _ctx = name.split("_")
    return side, int(c_tok[1:])


def evaluate_spec(
    cal: dict,
    cal_report: dict,
    spec_text: str,
    case_names: list[str],
    metric: str,
) -> dict:
    try:
        params = parse_spec(spec_text)
    except ValueError as e:
        return {
            "exact": False,
            "promoted": False,
            "calibrated": cal_report["passed"],
            "reason": str(e),
            "spec": spec_text,
        }

    # Hard feasibility / policy checks
    if params["K"] not in (1, 2):
        return {"exact": False, "promoted": False, "reason": "K must be 1 or 2", "spec": spec_text}
    if not (0.0 <= params["conf"] <= 1.0) or not math.isfinite(params["conf"]):
        return {"exact": False, "promoted": False, "reason": "conf must be finite in [0, 1]", "spec": spec_text}
    if params["suffix"] not in (0, 1):
        return {"exact": False, "promoted": False, "reason": "suffix must be 0 or 1", "spec": spec_text}
    if params["gate"] not in (0, 3, 4, 5):
        return {"exact": False, "promoted": False, "reason": "gate must be in {0, 3, 4, 5}", "spec": spec_text}
    if params["max_rows"] > MAX_PHYSICAL_ROWS or params["max_rows"] < 10:
        return {
            "exact": False,
            "promoted": False,
            "reason": f"max_rows must be in [10, {MAX_PHYSICAL_ROWS}]",
            "spec": spec_text,
        }
    if params["suffix_rule"] not in ("L4", "T2"):
        return {"exact": False, "promoted": False, "reason": "suffix_rule must be L4 or T2", "spec": spec_text}
    if params["c8_conf_mode"] not in ("baseline", "sweep"):
        return {"exact": False, "promoted": False, "reason": "c8_conf_mode must be baseline or sweep", "spec": spec_text}

    cases: dict[str, float] = {}
    details: dict[str, dict] = {}
    all_estimates: set[str] = set()
    for cname in case_names:
        side, c = parse_case(cname)
        res = simulate_case(
            cal,
            side=side,
            c=c,
            max_k=params["K"],
            conf=params["conf"],
            suffix=params["suffix"],
            gate_policy=params["gate"],
            max_rows=params["max_rows"],
            suffix_rule=params["suffix_rule"],
            c8_conf_mode=params["c8_conf_mode"],
        )
        score = res["ms_per_lane_tok"] if metric == "ms_per_lane_tok" else res["mean_lane_tps"]
        cases[cname] = score
        details[cname] = res
        all_estimates.update(res["estimates"])

    return {
        "exact": True,
        "cases": cases,
        "metric": metric,
        "spec": spec_text,
        "params": params,
        "row_bound": MAX_PHYSICAL_ROWS,
        "baseline_gate_policy": 5,
        "calibrated": cal_report["passed"],
        "cal_max_abs_rel_err": cal_report["max_abs_rel_err"],
        "cal_rmse_rel_err": cal_report["rmse_rel_err"],
        "promoted": False,
        "estimates": sorted(all_estimates),
        "details": details,
        "note": "CPU-only schedule simulator screen; NOT hardware measurements or promotion evidence.",
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("specs", nargs="*", help="Sweep specs, e.g. 'K=2 conf=0.80 suffix=0'")
    ap.add_argument("--calibration", type=Path, default=DEFAULT_CALIBRATION)
    ap.add_argument("--cal-tol", type=float, default=DEFAULT_CAL_TOL)
    ap.add_argument("--skip-source-hash", action="store_true",
                    help="Skip live SHA-256 verification of R/B source files")
    ap.add_argument("--calibrate-only", action="store_true",
                    help="Print calibration report JSON and exit")
    ap.add_argument("--cases", default=",".join(VALID_CASES),
                    help=f"Comma-separated cases from {VALID_CASES}")
    ap.add_argument("--metric", choices=("ms_per_lane_tok", "mean_lane_tps"), default="ms_per_lane_tok",
                    help="Score metric; use ms_per_lane_tok with sweep.py --direction lower")
    args = ap.parse_args(argv)

    if not args.calibration.is_file():
        print(f"ERROR: calibration file not found: {args.calibration}", file=sys.stderr)
        return 2

    try:
        cal = json.loads(args.calibration.read_text(encoding="utf-8"))
        cal_report = verify_calibration(cal, tol=args.cal_tol, skip_source_hash=args.skip_source_hash)
    except Exception as exc:
        print(f"ERROR: calibration verification failed: {exc}", file=sys.stderr)
        return 2

    if args.calibrate_only:
        print(json.dumps({"promoted": False, "calibration": cal_report}, indent=2, sort_keys=True))
        return 0 if cal_report["passed"] else 2

    if not cal_report["passed"]:
        print(
            f"ERROR: calibration failed tolerance ({cal_report['max_abs_rel_err']} > {args.cal_tol})",
            file=sys.stderr,
        )
        return 2

    if not args.specs:
        print("ERROR: provide at least one spec or --calibrate-only", file=sys.stderr)
        return 2

    case_names = [x.strip() for x in args.cases.split(",") if x.strip()]
    for c in case_names:
        parse_case(c)

    for s in args.specs:
        row = evaluate_spec(cal, cal_report, s, case_names, args.metric)
        print(json.dumps(row, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())

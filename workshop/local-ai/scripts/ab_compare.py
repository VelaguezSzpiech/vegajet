#!/usr/bin/env python3
"""Compare two MI50 test-harness runs and print a verdict against the 5% bar.

Usage:
  scripts/ab_compare.py results/flash-<stamp>-<labelA> results/flash-<stamp>-<labelB> [--bar 5]

Reads the files /tmp/mi50-flash-test.py writes:
  <prefix>.summary.json   run metadata, outcome, peaks, clocks
  <prefix>.turnN.json     per-turn API response incl. timings
  <prefix>.bench.json     llama-bench JSON (bench mode)
  <prefix>.csv            per-second telemetry (from the harness, not used here)

Reports per-arm prefill/decode medians, the delta, and whether it clears the
5% noise bar that GOAL.md S1 requires. Exit code 0 = B better by >= bar,
1 = no clear difference, 2 = B worse by >= bar, 3 = input problem.
"""
import json
import statistics
import sys
from pathlib import Path

BAR_DEFAULT = 5.0


def load_turns(prefix: Path):
    """Return list of (prompt_tps, predicted_tps) from turnN.json files."""
    out = []
    n = 1
    while True:
        p = Path(f"{prefix}.turn{n}.json")
        if not p.exists():
            break
        try:
            d = json.loads(p.read_text())
            t = d["response"].get("timings") or {}
            out.append((t.get("prompt_per_second"), t.get("predicted_per_second")))
        except (json.JSONDecodeError, KeyError):
            pass
        n += 1
    return out


def load_bench(prefix: Path):
    """Return list of (prompt_tps, gen_tps, depth) from llama-bench JSON."""
    p = Path(f"{prefix}.bench.json")
    if not p.exists():
        return []
    try:
        rows = json.loads(p.read_text())
    except json.JSONDecodeError:
        return []
    out = []
    for r in rows:
        out.append((r.get("avg_ts") if r.get("n_prompt", 0) == 0 else None,
                    r.get("avg_ts") if r.get("n_prompt", 0) != 0 else None,
                    r.get("n_depth")))
    return out


def summarise(prefix: Path):
    s = {}
    sp = Path(f"{prefix}.summary.json")
    if sp.exists():
        try:
            s = json.loads(sp.read_text())
        except json.JSONDecodeError:
            s = {}
    turns = load_turns(prefix)
    pre = [p for p, _ in turns if p]
    dec = [d for _, d in turns if d]
    if not dec:
        # bench mode: pick the largest-depth row's generation rate
        rows = [r for r in load_bench(prefix) if r[1]]
        dec = [r[1] for r in rows]
        pre = [r[0] for r in rows if r[0]]
    return {
        "label": s.get("label", prefix.name),
        "outcome": s.get("outcome", "?"),
        "elapsed_s": s.get("elapsed_s"),
        "turns": len(turns),
        "prefill_first": pre[0] if pre else None,
        "prefill_med": statistics.median(pre) if pre else None,
        "decode_med": statistics.median(dec) if dec else None,
        "decode_all": dec,
        "peaks": s.get("peaks", {}),
        "clocks": s.get("loaded_clock_ranges", {}),
    }


def fmt(v, nd=2):
    return "n/a" if v is None else f"{v:.{nd}f}"


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    bar = BAR_DEFAULT
    for a in sys.argv[1:]:
        if a.startswith("--bar"):
            bar = float(a.split("=", 1)[1]) if "=" in a else bar
    if len(args) != 2:
        print(__doc__)
        return 3
    a = summarise(Path(args[0]))
    b = summarise(Path(args[1]))

    print(f"{'':<16}{'A':>14}{'B':>14}{'delta':>12}")
    print(f"{'label':<16}{a['label'][:13]:>14}{b['label'][:13]:>14}")
    print(f"{'outcome':<16}{str(a['outcome'])[:13]:>14}{str(b['outcome'])[:13]:>14}")
    print(f"{'turns':<16}{a['turns']:>14}{b['turns']:>14}")
    print(f"{'prefill cold t/s':<16}{fmt(a['prefill_first']):>14}{fmt(b['prefill_first']):>14}", end="")
    if a["prefill_first"] and b["prefill_first"]:
        d = (b["prefill_first"] / a["prefill_first"] - 1) * 100
        print(f"{d:+11.1f}%")
    else:
        print(f"{'n/a':>12}")
    print(f"{'prefill med t/s':<16}{fmt(a['prefill_med']):>14}{fmt(b['prefill_med']):>14}", end="")
    if a["prefill_med"] and b["prefill_med"]:
        dp = (b["prefill_med"] / a["prefill_med"] - 1) * 100
        print(f"{dp:+11.1f}%  (mixes cached turns - prefer 'cold')")
    else:
        print(f"{'n/a':>12}")
    print(f"{'decode t/s':<16}{fmt(a['decode_med']):>14}{fmt(b['decode_med']):>14}", end="")
    d = None
    if a["decode_med"] and b["decode_med"]:
        d = (b["decode_med"] / a["decode_med"] - 1) * 100
        print(f"{d:+11.1f}%")
    else:
        print(f"{'n/a':>12}")

    for sym in ("peak edge", "peak jct", "peak hbm", "peak power"):
        k = {"peak edge": "edge_c", "peak jct": "junction_c",
             "peak hbm": "hbm_c", "peak power": "power_w"}[sym]
        va = a["peaks"].get(k)
        vb = b["peaks"].get(k)
        if va is not None or vb is not None:
            print(f"{sym:<16}{fmt(va,1):>14}{fmt(vb,1):>14}")

    # Loaded clock ranges are part of the documented validity gate: an arm pair
    # whose clocks differ cannot support a delta, whatever the throughput says.
    for key, name in (("sclk_mhz", "sclk lo/med/hi"), ("mclk_mhz", "mclk lo/med/hi")):
        ca = a["clocks"].get(key) or []
        cb = b["clocks"].get(key) or []
        if ca or cb:
            fa = "/".join(f"{x:g}" for x in ca) if ca else "-"
            fb = "/".join(f"{x:g}" for x in cb) if cb else "-"
            print(f"{name:<18}{fa:>16}{fb:>16}")

    pw_a, pw_b = a["peaks"].get("power_w"), b["peaks"].get("power_w")
    pw_gap = abs(pw_a - pw_b) if pw_a is not None and pw_b is not None else None
    if pw_gap is not None:
        flag = "GATE OK" if pw_gap <= 2 else "GATE FAIL (>2 W apart)"
        print(f"{'power match':<18}{pw_gap:>15.1f}W  {flag}")

    print()
    if a["decode_all"] and b["decode_all"]:
        print(f"A decode reps: {', '.join(f'{x:.2f}' for x in a['decode_all'])}")
        print(f"B decode reps: {', '.join(f'{x:.2f}' for x in b['decode_all'])}")
    if a["outcome"] not in ("completed", a["outcome"] is None and "completed") or \
       b["outcome"] not in ("completed", b["outcome"] is None and "completed"):
        pass
    for arm in (a, b):
        if arm["outcome"] != "completed":
            print(f"WARNING: {arm['label']} outcome = {arm['outcome']} (not a valid comparison point)")

    print()
    if d is None:
        print("VERDICT: cannot compare — missing decode numbers")
        return 3

    if d >= bar:
        verdict, code = f"B better by {d:+.1f}% — clears the {bar:.0f}% bar", 0
    elif d <= -bar:
        verdict, code = f"B worse by {d:+.1f}% — clears the {bar:.0f}% bar in the wrong direction", 2
    else:
        verdict, code = f"{d:+.1f}% is inside the {bar:.0f}% noise bar — no adopted difference", 1
    print(f"VERDICT: {verdict}")

    # Arm-matching gate. A gain is only suspect if the WINNER had better
    # conditions: more power headroom, or a higher sustained clock. A winner that
    # ran slower-and-hotter-than-the-loser is evidence the gain is structural.
    win, lose = (b, a) if d > 0 else (a, b)

    def med(arm):
        c = arm["clocks"].get("sclk_mhz") or []
        return c[1] if len(c) >= 3 else None

    def pw(arm):
        return arm["peaks"].get("power_w")

    bad = []
    wp, lp = pw(win), pw(lose)
    if wp is not None and lp is not None and wp > lp + 2:
        bad.append(f"winner drew {wp - lp:.0f} W more peak power ({wp:g} vs {lp:g} W)")
    wm, lm = med(win), med(lose)
    if wm and lm and wm > lm * 1.05:
        bad.append(f"winner ran {100 * (wm / lm - 1):.0f} % higher median sclk ({wm:g} vs {lm:g} MHz)")

    if abs(d) < bar:
        # A null result is only decisive if the arms were comparable at all.
        unbalanced = []
        if wp is not None and lp is not None and abs(wp - lp) > 2:
            unbalanced.append(f"peak power {abs(wp - lp):.0f} W apart")
        if wm and lm and (max(wm, lm) / min(wm, lm)) > 1.05:
            unbalanced.append(f"median sclk {abs(wm - lm):g} MHz apart")
        if unbalanced:
            print("GATE: INCONCLUSIVE — " + "; ".join(unbalanced))
            print("      the arms were not matched, so this is not a null result.")
            return 4
        return code

    if bad:
        print("GATE: NOT ADMISSIBLE — " + "; ".join(bad))
        print("      the delta may not be adopted; re-run with matched arms.")
        return 4
    return code


if __name__ == "__main__":
    sys.exit(main())

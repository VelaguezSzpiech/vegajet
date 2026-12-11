#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Scorecard for a universal-engine run: a card telemetry CSV plus the stderr of 'vegajet run --universal --sweep'.

Standard library only. Reads files (or stdin with "-"), never the GPU, never /dev/kfd.

Telemetry CSV (the rig's 100 ms logger), header:
    t_ms,sclk,mclk,socclk,vddgfx_mv,power_w,edge_c,junction_c,hbm_c,busy,throttle
Header names pick the columns; with no header line the documented order above is assumed. Unknown columns are
kept, empty / nan cells are "no sample" and never counted, and a repeated header (one file per card) restarts
the series. t_ms is milliseconds since the logger started; the sample interval is the median of its deltas and
is what turns a run of throttled samples into a duration.

Sweep stderr (cli/universal_cmd.cpp), one process, N runs of the same prompt:
    [vegajet] sweep: load + upload 123.4 ms (once)
    [vegajet] sweep run 0: 4 prompt + 6 generated, wall 120.3 ms (prefill 10.0, decode 110.3, 18.38 ms/token), tokens == run 0
    [vegajet] sweep run 1: <error text>
    [vegajet] sweep: 4/4 runs token-identical to run 0

Reported: max hbm_c (with the first crossing of the 75 C soft / 80 C hard ceilings in docs/RIG_POLICY.md), max and mean
power_w, the share of samples holding sclk / mclk within --hold-frac of that file's peak, and the throttle
count (samples whose 'throttle' cell is non-zero, plus the runs and the milliseconds they lasted). The sweep side
gives decode tok/s per run and whether every run was token-identical to run 0.

    tools/universal_bench_report.py run0.csv [run1.csv ...] [--sweep-log sweep.err]
                                       [--json-out -] [--markdown-out card.md]
"""
import argparse
import json
import re
import statistics
import sys

SCHEMA = "vegajet.universal_bench.v1"

# The rig logger's column order, used when a file carries no header line.
DEFAULT_COLUMNS = ["t_ms", "sclk", "mclk", "socclk", "vddgfx_mv", "power_w", "edge_c", "junction_c", "hbm_c",
                   "busy", "throttle"]

# docs/RIG_POLICY.md thermal stop rules: HBM (TMem) 75 C soft ceiling, 80 C hard kill.
HBM_SOFT_C = 75.0
HBM_HARD_C = 80.0


def _num(text):
    """A cell as a float, or None when it carries no sample."""
    text = text.strip()
    if not text or text.lower() in ("nan", "na", "none", "-"):
        return None
    try:
        return float(text)
    except ValueError:
        return None


class Telemetry:
    """One telemetry CSV: its columns and its samples (dicts of the numeric cells that were present)."""

    def __init__(self, path, columns, samples):
        self.path = path
        self.columns = columns
        self.samples = samples

    def values(self, column):
        return [s[column] for s in self.samples if s.get(column) is not None]

    def interval_ms(self):
        """Median gap between consecutive t_ms samples (the logger's period), or None."""
        t = self.values("t_ms")
        if len(t) < 2:
            return None
        deltas = [b - a for a, b in zip(t, t[1:]) if b > a]
        return statistics.median(deltas) if deltas else None

    def duration_ms(self):
        t = self.values("t_ms")
        return (max(t) - min(t)) if len(t) > 1 else None


def parse_telemetry_csv(text, path="<inline>"):
    """Parse one or more concatenated logger files. Returns a Telemetry (a repeated header keeps one series)."""
    columns = None
    samples = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        cells = [c.strip() for c in line.split(",")]
        lowered = [c.lower() for c in cells]
        if "sclk" in lowered or "t_ms" in lowered or "power_w" in lowered:
            if samples and columns and lowered != [c.lower() for c in columns]:
                raise ValueError("{}: header changes mid-file".format(path))
            columns = cells
            continue
        if columns is None:
            columns = list(DEFAULT_COLUMNS)
        if len(cells) < len(columns):
            cells += [""] * (len(columns) - len(cells))
        sample = {}
        for name, cell in zip(columns, cells):
            value = _num(cell)
            if value is not None:
                sample[name.lower()] = value
        if sample:
            samples.append(sample)
    if not samples:
        raise ValueError("{}: no telemetry samples".format(path))
    return Telemetry(path, [c.lower() for c in (columns or DEFAULT_COLUMNS)], samples)


def _pct(ordered, q):
    if not ordered:
        return None
    if len(ordered) == 1:
        return ordered[0]
    idx = min(len(ordered) - 1, max(0, int(round(q * (len(ordered) - 1)))))
    return ordered[idx]


def _stats(values):
    if not values:
        return {"n": 0}
    ordered = sorted(values)
    return {
        "n": len(values),
        "min": ordered[0],
        "p50": _pct(ordered, 0.50),
        "p95": _pct(ordered, 0.95),
        "max": ordered[-1],
        "mean": sum(ordered) / len(ordered),
    }


def _hold(values, frac):
    """Share of samples at or above frac * peak: how long the clock actually held its top state."""
    if not values:
        return {"n": 0}
    peak = max(values)
    threshold = peak * frac
    held = sum(1 for v in values if v >= threshold)
    return {
        "n": len(values),
        "peak": peak,
        "threshold": threshold,
        "hold_frac": frac,
        "held_samples": held,
        "hold_pct": 100.0 * held / len(values),
        "p50": _pct(sorted(values), 0.50),
        "max": peak,
        "min": min(values),
    }


def _throttle(samples, interval_ms):
    """Non-zero throttle cells: how many, in how many runs, and for how long.

    The logger prints the cell as read from sysfs; this tool does not decode its bit layout, it only counts
    samples that are not zero and reports the largest value seen.
    """
    values = [s["throttle"] for s in samples if s.get("throttle") is not None]
    flagged = [v for v in values if v != 0]
    longest, run = 0, 0
    for v in values:
        if v != 0:
            run += 1
            longest = max(longest, run)
        else:
            run = 0
    return {
        "samples": len(values),
        "count": len(flagged),
        "pct": (100.0 * len(flagged) / len(values)) if values else None,
        "max_value": max(flagged) if flagged else None,
        "longest_run": longest,
        "longest_ms": (longest * interval_ms) if interval_ms else None,
        "total_ms": (len(flagged) * interval_ms) if interval_ms else None,
    }


def telemetry_summary(tel, hold_frac=0.97, hbm_soft=HBM_SOFT_C, hbm_hard=HBM_HARD_C):
    """Headline numbers for one CSV: thermals, power, clock hold and throttle."""
    interval = tel.interval_ms()
    summary = {
        "path": tel.path,
        "columns": tel.columns,
        "samples": len(tel.samples),
        "interval_ms": interval,
        "duration_ms": tel.duration_ms(),
        "hbm_c": _stats(tel.values("hbm_c")),
        "power_w": _stats(tel.values("power_w")),
        "sclk": _hold(tel.values("sclk"), hold_frac),
        "mclk": _hold(tel.values("mclk"), hold_frac),
        "throttle": _throttle(tel.samples, interval),
        "junction_c": _stats(tel.values("junction_c")),
        "edge_c": _stats(tel.values("edge_c")),
        "vddgfx_mv": _stats(tel.values("vddgfx_mv")),
        "busy": _stats(tel.values("busy")),
        "limits": {"hbm_soft_c": hbm_soft, "hbm_hard_c": hbm_hard, "hold_frac": hold_frac},
    }
    # When the ceilings were first crossed, in the file's own clock.
    for name, limit in (("hbm_soft_c", hbm_soft), ("hbm_hard_c", hbm_hard)):
        crossed = None
        for sample in tel.samples:
            if sample.get("hbm_c") is not None and sample["hbm_c"] >= limit:
                crossed = sample.get("t_ms")
                break
        summary["first_" + name + "_ms"] = crossed
    return summary


_SWEEP_LOAD = "[vegajet] sweep: load + upload"
_SWEEP_RUN = "[vegajet] sweep run "
_SWEEP_IDENT = "[vegajet] sweep: "

# The engine prints "4 prompt + 6 generated, wall 120.3 ms (prefill 10.0, decode 110.3, 18.38 ms/token)".
_RUN_COUNTS = re.compile(r"(\d+) prompt \+ (\d+) generated")
_RUN_WALL = re.compile(r"wall (?P<wall>[\d.]+) ms \(prefill (?P<prefill>[\d.]+), decode (?P<decode>[\d.]+), "
                       r"(?P<ms_tok>[\d.]+) ms/token\)")


def _sweep_run(line):
    """[vegajet] sweep run 3: 4 prompt + 6 generated, wall .. ms (prefill .., decode .., .. ms/token), tokens == run 0."""
    body = line.split(": ", 1)[1] if ": " in line else ""
    if "generated" not in body:
        return {"error": body.strip()}
    counts = _RUN_COUNTS.search(body)
    if not counts:
        return {"error": body.strip()}
    # The wall/decode numbers only exist on a run that finished; the identity marker is the tail.
    wall = _RUN_WALL.search(body)
    return {
        "prompt_tokens": int(counts.group(1)),
        "generated": int(counts.group(2)),
        "wall_ms": float(wall.group("wall")) if wall else None,
        "prefill_ms": float(wall.group("prefill")) if wall else None,
        "decode_ms": float(wall.group("decode")) if wall else None,
        "ms_per_token": float(wall.group("ms_tok")) if wall else None,
        "identical_to_run0": body.rstrip().endswith("tokens == run 0"),
    }


def parse_sweep_stderr(text):
    """The sweep lines of one 'vegajet run --universal' process."""
    load_ms = None
    runs = []
    identical = total = None
    noise = []
    for line in text.splitlines():
        line = line.strip()
        if line.startswith(_SWEEP_LOAD):
            load_ms = _num(line.split("upload ")[1].split(" ms")[0])
        elif line.startswith(_SWEEP_RUN):
            try:
                index = int(line[len(_SWEEP_RUN):].split(":")[0])
            except ValueError:
                noise.append(line)
                continue
            record = _sweep_run(line)
            record["run"] = index
            runs.append(record)
        elif line.startswith(_SWEEP_IDENT) and "token-identical" in line:
            body = line[len(_SWEEP_IDENT):]
            num, _, den = body.partition("/")
            identical = int(_num(num) or 0)
            total = int(_num(den.split(" ")[0]) or 0)
    decoded = [r["generated"] * 1000.0 / r["decode_ms"] for r in runs
               if "error" not in r and r.get("decode_ms")]
    return {
        "load_ms": load_ms,
        "runs": runs,
        "errors": [r["error"] for r in runs if "error" in r],
        "unparsed": noise,
        "identical": identical,
        "total": total if total is not None else len(runs),
        "all_identical": (identical is not None and total is not None and identical == total and total > 0),
        "decode_tok_per_s": _stats(decoded),
    }


def _verdict(summaries, sweep, hbm_soft, hbm_hard):
    """Pass/warn per check, with the reason, so a card can be read without the raw CSVs."""
    checks = []
    worst_hbm = max((s["hbm_c"]["max"] for s in summaries if s["hbm_c"]["n"]), default=None)
    if worst_hbm is not None:
        if worst_hbm >= hbm_hard:
            checks.append({"check": "hbm_c", "status": "fail",
                           "detail": "max {:.1f} C >= hard {:.0f} C".format(worst_hbm, hbm_hard)})
        elif worst_hbm >= hbm_soft:
            checks.append({"check": "hbm_c", "status": "warn",
                           "detail": "max {:.1f} C >= soft {:.0f} C".format(worst_hbm, hbm_soft)})
        else:
            checks.append({"check": "hbm_c", "status": "ok", "detail": "max {:.1f} C".format(worst_hbm)})
    throttled = sum(s["throttle"]["count"] for s in summaries)
    checks.append({"check": "throttle", "status": "ok" if throttled == 0 else "warn",
                   "detail": "{} flagged sample(s)".format(throttled)})
    if sweep is not None:
        if sweep["errors"]:
            checks.append({"check": "sweep", "status": "fail",
                           "detail": "{} run(s) reported an error".format(len(sweep["errors"]))})
        elif sweep["all_identical"]:
            checks.append({"check": "sweep", "status": "ok",
                           "detail": "{}/{} runs token-identical".format(sweep["identical"], sweep["total"])})
        else:
            checks.append({"check": "sweep", "status": "warn",
                           "detail": "token identity {}/{}".format(sweep["identical"], sweep["total"])})
    order = {"ok": 0, "warn": 1, "fail": 2}
    worst = max((order[c["status"]] for c in checks), default=0)
    return {"status": ["ok", "warn", "fail"][worst], "checks": checks}


def build_scorecard(telemetries, sweep=None, hold_frac=0.97, hbm_soft=HBM_SOFT_C, hbm_hard=HBM_HARD_C):
    """The JSON scorecard: one block per CSV, the sweep block, and the verdict across both."""
    summaries = [telemetry_summary(t, hold_frac, hbm_soft, hbm_hard) for t in telemetries]
    card = {
        "schema": SCHEMA,
        "series": summaries,
        "sweep": sweep,
        "verdict": _verdict(summaries, sweep, hbm_soft, hbm_hard),
        "headline": {},
    }
    if summaries:
        card["headline"] = {
            "max_hbm_c": max((s["hbm_c"]["max"] for s in summaries if s["hbm_c"]["n"]), default=None),
            "max_power_w": max((s["power_w"]["max"] for s in summaries if s["power_w"]["n"]), default=None),
            "max_junction_c": max((s["junction_c"]["max"] for s in summaries if s["junction_c"]["n"]), default=None),
            "min_sclk_hold_pct": min((s["sclk"]["hold_pct"] for s in summaries if s["sclk"]["n"]), default=None),
            "min_mclk_hold_pct": min((s["mclk"]["hold_pct"] for s in summaries if s["mclk"]["n"]), default=None),
            "throttle_count": sum(s["throttle"]["count"] for s in summaries),
            "samples": sum(s["samples"] for s in summaries),
        }
        if sweep is not None and sweep["decode_tok_per_s"].get("n"):
            card["headline"]["best_decode_tok_per_s"] = sweep["decode_tok_per_s"]["max"]
            card["headline"]["mean_decode_tok_per_s"] = sweep["decode_tok_per_s"]["mean"]
    return card


def _fmt(value, suffix="", digits=1):
    if value is None:
        return "-"
    if isinstance(value, float):
        return "{:.{d}f}{s}".format(value, s=suffix, d=digits)
    return "{}{}".format(value, suffix)


def render_markdown(card):
    """A markdown scorecard: the headline table, one row per CSV, the sweep runs, then the verdict."""
    lines = ["# Universal engine scorecard", ""]
    head = card.get("headline") or {}
    lines.append("| metric | value |")
    lines.append("| --- | --- |")
    lines.append("| max HBM | {} |".format(_fmt(head.get("max_hbm_c"), " C")))
    lines.append("| max power | {} |".format(_fmt(head.get("max_power_w"), " W")))
    lines.append("| max junction | {} |".format(_fmt(head.get("max_junction_c"), " C")))
    lines.append("| sclk hold | {} |".format(_fmt(head.get("min_sclk_hold_pct"), " %")))
    lines.append("| mclk hold | {} |".format(_fmt(head.get("min_mclk_hold_pct"), " %")))
    lines.append("| throttle samples | {} |".format(_fmt(head.get("throttle_count"))))
    if "mean_decode_tok_per_s" in head:
        lines.append("| decode tok/s (mean) | {} |".format(_fmt(head.get("mean_decode_tok_per_s"))))
        lines.append("| decode tok/s (best) | {} |".format(_fmt(head.get("best_decode_tok_per_s"))))
    lines.append("| telemetry samples | {} |".format(_fmt(head.get("samples"))))
    lines.append("")

    lines.append("| series | samples | interval | max hbm | max power | sclk hold | mclk hold | throttle |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
    for series in card.get("series", []):
        lines.append("| {} | {} | {} | {} | {} | {} | {} | {} |".format(
            series["path"], series["samples"], _fmt(series["interval_ms"], " ms", 0),
            _fmt(series["hbm_c"].get("max"), " C"), _fmt(series["power_w"].get("max"), " W"),
            _fmt(series["sclk"].get("hold_pct"), " %"), _fmt(series["mclk"].get("hold_pct"), " %"),
            series["throttle"]["count"]))
    lines.append("")

    sweep = card.get("sweep")
    if sweep and sweep.get("runs"):
        lines.append("| run | prompt | generated | wall | decode | ms/token | tok/s | tokens |")
        lines.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
        for run in sweep["runs"]:
            if "error" in run:
                lines.append("| {} | - | - | - | - | - | - | error: {} |".format(run["run"], run["error"]))
                continue
            tok_s = (run["generated"] * 1000.0 / run["decode_ms"]) if run.get("decode_ms") else None
            lines.append("| {} | {} | {} | {} | {} | {} | {} | {} |".format(
                run["run"], run["prompt_tokens"], run["generated"], _fmt(run.get("wall_ms"), " ms"),
                _fmt(run.get("decode_ms"), " ms"), _fmt(run.get("ms_per_token"), "", 2), _fmt(tok_s),
                "== run 0" if run.get("identical_to_run0") else "!= run 0"))
        lines.append("")
        lines.append("load + upload: {}{}".format(_fmt(sweep.get("load_ms"), " ms"),
                                                  " (once)" if sweep.get("load_ms") is not None else ""))
        lines.append("")

    verdict = card.get("verdict") or {}
    lines.append("Verdict: **{}**".format(verdict.get("status", "unknown")))
    for check in verdict.get("checks", []):
        lines.append("- {}: {} ({})".format(check["check"], check["status"], check["detail"]))
    lines.append("")
    limits = (card.get("series") or [{}])[0].get("limits") or {}
    if limits:
        lines.append("Thresholds: HBM soft {} C, hard {} C (docs/RIG_POLICY.md); clock hold = share of samples within "
                     "{} of the peak.".format(limits.get("hbm_soft_c"), limits.get("hbm_hard_c"),
                                              limits.get("hold_frac")))
        lines.append("")
    return "\n".join(lines)


def _read(path):
    if path == "-":
        return sys.stdin.read()
    with open(path, "r", encoding="utf-8", errors="replace") as handle:
        return handle.read()


def main(argv=None):
    parser = argparse.ArgumentParser(description="Scorecard for a universal-engine run: telemetry CSV + sweep stderr.")
    parser.add_argument("csv", nargs="+", help="telemetry CSV path ('-' for stdin)")
    parser.add_argument("--sweep-log", default=None,
                        help="file holding the stderr of 'vegajet run --universal --sweep' ('-' for stdin)")
    parser.add_argument("--json-out", default="-", help="where to write the JSON scorecard ('-' = stdout, default)")
    parser.add_argument("--markdown-out", default=None, help="also write a markdown scorecard here")
    parser.add_argument("--hold-frac", type=float, default=0.97,
                        help="a clock holds at or above this share of the file's peak (default 0.97)")
    parser.add_argument("--hbm-soft", type=float, default=HBM_SOFT_C, help="HBM soft ceiling in C (default 75)")
    parser.add_argument("--hbm-hard", type=float, default=HBM_HARD_C, help="HBM hard ceiling in C (default 80)")
    args = parser.parse_args(argv)

    telemetries = [parse_telemetry_csv(_read(path), path) for path in args.csv]
    sweep = parse_sweep_stderr(_read(args.sweep_log)) if args.sweep_log else None
    card = build_scorecard(telemetries, sweep, args.hold_frac, args.hbm_soft, args.hbm_hard)

    text = json.dumps(card, indent=2, sort_keys=True) + "\n"
    if args.json_out == "-":
        sys.stdout.write(text)
    else:
        with open(args.json_out, "w", encoding="utf-8") as handle:
            handle.write(text)
    if args.markdown_out:
        with open(args.markdown_out, "w", encoding="utf-8") as handle:
            handle.write(render_markdown(card))

    status = card["verdict"]["status"]
    if args.json_out != "-":
        sys.stderr.write("universal_bench_report: {} -> {} ({})\n".format(",".join(args.csv), args.json_out, status))
    return 1 if status == "fail" else 0


if __name__ == "__main__":
    sys.exit(main())

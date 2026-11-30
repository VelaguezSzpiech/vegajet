# SPDX-License-Identifier: AGPL-3.0-only
"""Deterministic suite runner, confidence intervals, and result comparison."""

from __future__ import annotations

import concurrent.futures
import datetime
import math

from .tasks import TASKS, grade

SCHEMA = "vegajet.eval.v1"


def wilson_interval(passed, total, z=1.96):
    """Wilson score 95% interval for a binomial proportion."""
    if total <= 0:
        return [0.0, 0.0]
    p = passed / total
    denom = 1.0 + z * z / total
    centre = (p + z * z / (2.0 * total)) / denom
    margin = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * total)) / total) / denom
    low = max(0.0, centre - margin)
    high = min(1.0, centre + margin)
    if passed >= total:
        high = 1.0
    if passed <= 0:
        low = 0.0
    return [low, high]


def _aggregate(rows):
    total = len(rows)
    passed = sum(1 for row in rows if row["passed"])
    errors = sum(1 for row in rows if row.get("error"))
    score = (passed / total) if total else 0.0
    return {
        "score": score,
        "passed": passed,
        "total": total,
        "errors": errors,
        "ci95": wilson_interval(passed, total),
    }


def _run_one(client, item, max_tokens):
    try:
        text = client.chat_text(
            [{"role": "user", "content": item.prompt}],
            temperature=0.0,
            seed=0,
            max_tokens=max_tokens,
        )
        passed = bool(grade(item, text))
        return {
            "id": item.id,
            "task": item.task,
            "passed": passed,
            "output": (text or "")[:400],
        }
    except Exception as exc:  # one bad item must not abort a whole suite
        return {
            "id": item.id,
            "task": item.task,
            "passed": False,
            "error": "%s: %s" % (type(exc).__name__, exc),
        }


def run_suite(client, items, max_tokens=128, concurrency=1):
    """Run every item and return a ``vegajet.eval.v1`` report."""
    if concurrency < 1:
        raise ValueError("concurrency must be >= 1")
    if concurrency == 1:
        rows = [_run_one(client, item, max_tokens) for item in items]
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
            rows = list(pool.map(lambda item: _run_one(client, item, max_tokens), items))

    tasks = {}
    for task in TASKS:
        subset = [row for row in rows if row["task"] == task]
        if subset:
            tasks[task] = _aggregate(subset)
    report = {
        "schema": SCHEMA,
        "generated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "endpoint": getattr(client, "server_root", None),
        "model": getattr(client, "model", None),
        "items": len(rows),
        "decoding": {"temperature": 0.0, "seed": 0, "max_tokens": max_tokens},
        "overall": _aggregate(rows),
        "tasks": tasks,
        "results": rows,
    }
    report["mode"] = "full"
    return report


def markdown_report(report):
    """Render a compact human report from a suite result."""
    overall = report["overall"]
    lines = [
        "# vj-eval report",
        "",
        "- model: `%s`" % report.get("model"),
        "- endpoint: `%s`" % report.get("endpoint"),
        "- mode: %s (%d items)" % (report.get("mode", "full"), report.get("items", 0)),
        "- generated: %s" % report.get("generated_at"),
        "",
        "| task | score | passed / total | 95% CI |",
        "|---|---:|---:|---|",
    ]
    for task, stats in report.get("tasks", {}).items():
        lines.append(
            "| %s | %.2f%% | %d / %d | %.2f%% – %.2f%% |"
            % (
                task,
                100.0 * stats["score"],
                stats["passed"],
                stats["total"],
                100.0 * stats["ci95"][0],
                100.0 * stats["ci95"][1],
            )
        )
    lines.append(
        "| **overall** | **%.2f%%** | **%d / %d** | **%.2f%% – %.2f%%** |"
        % (
            100.0 * overall["score"],
            overall["passed"],
            overall["total"],
            100.0 * overall["ci95"][0],
            100.0 * overall["ci95"][1],
        )
    )
    if overall["errors"]:
        lines += ["", "Errors: %d item(s)." % overall["errors"]]
    lines.append("")
    return "\n".join(lines)


def compare_reports(baseline, candidate, max_drop=0.003, min_relative=0.98, max_task_drop=0.04):
    """Compare two suite reports.  Returns a pass/fail decision with deltas."""
    base_score = float(baseline["overall"]["score"])
    cand_score = float(candidate["overall"]["score"])
    delta = cand_score - base_score
    relative = (cand_score / base_score) if base_score > 0.0 else None
    overall_pass = delta >= -max_drop and (relative is None or relative >= min_relative)

    tasks = {}
    tasks_pass = True
    for task, base_stats in baseline.get("tasks", {}).items():
        cand_stats = candidate.get("tasks", {}).get(task)
        if not cand_stats:
            continue
        task_delta = float(cand_stats["score"]) - float(base_stats["score"])
        task_ok = task_delta >= -max_task_drop
        tasks_pass = tasks_pass and task_ok
        tasks[task] = {"baseline": base_stats["score"], "candidate": cand_stats["score"], "delta": task_delta, "pass": task_ok}

    return {
        "schema": "vegajet.eval.compare.v1",
        "baseline_score": base_score,
        "candidate_score": cand_score,
        "delta": delta,
        "relative": relative,
        "overall_pass": overall_pass,
        "tasks_pass": tasks_pass,
        "tasks": tasks,
        "thresholds": {
            "max_drop": max_drop,
            "min_relative": min_relative,
            "max_task_drop": max_task_drop,
        },
        "pass": overall_pass and tasks_pass,
    }

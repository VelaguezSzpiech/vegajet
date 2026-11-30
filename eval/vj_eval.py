# SPDX-License-Identifier: AGPL-3.0-only
"""Command line entry point for vj-eval.

Examples::

    python3 -m eval.vj_eval suite --base-url http://127.0.0.1:8080 --screen 100
    python3 -m eval.vj_eval suite --json-out results.json --markdown-out results.md
    python3 -m eval.vj_eval kld --ref golden/dump.jsonl --cand candidate.jsonl --threshold 0.02
    python3 -m eval.vj_eval compare --baseline golden/ref.json --candidate results.json
"""

from __future__ import annotations

import argparse
import json
import sys

from . import Client
from .kld import run_kld
from .suite import compare_reports, markdown_report, run_suite
from .tasks import TASKS, select_items


def _write_json(path, value):
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
        handle.write("\n")


def _load_json(path):
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def cmd_kld(args):
    report = run_kld(
        args.ref,
        args.cand,
        iterations=args.bootstrap,
        seed=args.seed,
        threshold=args.threshold,
    )
    print(
        "KLD: n=%d mean=%.6f nats (%.6f bits) p99=%.6f max=%.6f ci95=[%.6f, %.6f] top1=%.3f"
        % (
            report["n_positions"],
            report["mean_kld"],
            report["mean_kld_bits"],
            report["p99_kld"],
            report["max_kld"],
            report["ci95_mean"][0],
            report["ci95_mean"][1],
            report["top1_agreement"] if report["top1_agreement"] is not None else float("nan"),
        )
    )
    if args.json_out:
        _write_json(args.json_out, report)
    if report["pass"] is None:
        return 0
    print("KLD threshold %.6f: %s" % (args.threshold, "PASS" if report["pass"] else "FAIL"))
    return 0 if report["pass"] else 1


def cmd_suite(args):
    tasks = None
    if args.tasks:
        tasks = [task.strip() for task in args.tasks.split(",") if task.strip()]
    items = select_items(screen=args.screen, tasks=tasks, seed=args.build_seed)
    client = Client(args.base_url, model=args.model, api_key=args.api_key, timeout=args.timeout)
    report = run_suite(client, items, max_tokens=args.max_tokens, concurrency=args.concurrency)
    report["mode"] = "screen" if args.screen is not None else "full"
    report["screen"] = args.screen
    print(markdown_report(report), end="")
    if args.json_out:
        _write_json(args.json_out, report)
    if args.markdown_out:
        with open(args.markdown_out, "w", encoding="utf-8") as handle:
            handle.write(markdown_report(report))
    if args.min_score is not None and report["overall"]["score"] < args.min_score:
        print(
            "minimum score %.4f not met (got %.4f)" % (args.min_score, report["overall"]["score"]),
            file=sys.stderr,
        )
        return 1
    return 0


def cmd_compare(args):
    report = compare_reports(
        _load_json(args.baseline),
        _load_json(args.candidate),
        max_drop=args.max_drop,
        min_relative=args.min_relative,
        max_task_drop=args.max_task_drop,
    )
    print(
        "compare: baseline=%.4f candidate=%.4f delta=%+.4f relative=%s pass=%s"
        % (
            report["baseline_score"],
            report["candidate_score"],
            report["delta"],
            "n/a" if report["relative"] is None else "%.4f" % report["relative"],
            "PASS" if report["pass"] else "FAIL",
        )
    )
    for task, stats in sorted(report["tasks"].items()):
        print("  %-24s %+.4f  %s" % (task, stats["delta"], "ok" if stats["pass"] else "DROP"))
    if args.json_out:
        _write_json(args.json_out, report)
    return 0 if report["pass"] else 1


def build_parser():
    parser = argparse.ArgumentParser(prog="vj_eval", description="VegaJet evaluation harness")
    sub = parser.add_subparsers(dest="command", required=True)

    kld = sub.add_parser("kld", help="KLD between candidate and reference logprob dumps")
    kld.add_argument("--ref", required=True, help="reference JSON/JSONL logprob dump")
    kld.add_argument("--cand", required=True, help="candidate JSON/JSONL logprob dump")
    kld.add_argument("--threshold", type=float, default=None, help="fail when mean KLD exceeds this")
    kld.add_argument("--bootstrap", type=int, default=2000, help="bootstrap resamples for the 95%% CI")
    kld.add_argument("--seed", type=int, default=1234, help="bootstrap seed")
    kld.add_argument("--json-out", help="write the full report as JSON")
    kld.set_defaults(func=cmd_kld)

    suite = sub.add_parser("suite", help="run the six-task suite against an OpenAI-compatible endpoint")
    suite.add_argument("--base-url", default="http://127.0.0.1:8080", help="server root or .../v1")
    suite.add_argument("--model", default="vegajet", help="model id sent in the request")
    suite.add_argument("--api-key", default=None, help="optional bearer token")
    suite.add_argument("--screen", type=int, default=None, help="screening mode: total items (AutoCut uses 100)")
    suite.add_argument("--tasks", default=None, help="comma-separated subset of: " + ", ".join(TASKS))
    suite.add_argument("--max-tokens", type=int, default=128)
    suite.add_argument("--concurrency", type=int, default=1)
    suite.add_argument("--timeout", type=float, default=120.0)
    suite.add_argument("--build-seed", type=int, default=20261201, help="item generation seed")
    suite.add_argument("--min-score", type=float, default=None, help="exit 1 below this overall score")
    suite.add_argument("--json-out", help="write the full report as JSON")
    suite.add_argument("--markdown-out", help="write the summary as Markdown")
    suite.set_defaults(func=cmd_suite)

    compare = sub.add_parser("compare", help="delta between two suite result files")
    compare.add_argument("--baseline", required=True, help="reference suite JSON")
    compare.add_argument("--candidate", required=True, help="candidate suite JSON")
    compare.add_argument("--max-drop", type=float, default=0.003, help="allowed absolute drop (0.3 pt)")
    compare.add_argument("--min-relative", type=float, default=0.98, help="minimum candidate/baseline ratio")
    compare.add_argument("--max-task-drop", type=float, default=0.04, help="allowed drop on any single task")
    compare.add_argument("--json-out", help="write the comparison as JSON")
    compare.set_defaults(func=cmd_compare)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (OSError, ValueError) as exc:
        print("vj_eval: error: %s" % exc, file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

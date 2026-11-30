#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Measure an AutoCut quality curve ``q(p)`` and write a ``.vjscore`` file.

Examples::

    # CPU smoke against the in-process mock (see tests/test_vj_score.py)
    python3 tools/vegajet_score.py curve \\
        --launcher "python3 tests/mock_serve.py --port {port}" \\
        --model vegajet-mock --out /tmp/mock.vjscore --p-max 20

    # Rig: one server per prune fraction, 3 screens + 1 full run, resumable
    python3 tools/vegajet_score.py curve \\
        --launcher "./build/vegajet serve --model model.GGUF --ctx 8192 --port {port}" \\
        --model ornith-122b --rig mi50x3 --cards 3 \\
        --p-max 50 --min-q 0.98 --max-kld 0.02 --out rig-results/ornith-122b.vjscore

``curve`` exits 0 when the curve gate passes, 1 when it fails, 2 on an error and
3 when the run budget (``--max-runs``) stopped it before completion; rerunning
the same command resumes from the points already in the file. A complete curve
is not re-measured — rerunning it re-checks the gate; use ``--force`` to start
over.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from eval.score import (  # noqa: E402
    DEFAULT_MAX_KLD,
    DEFAULT_SCREEN_ITEMS,
    DEFAULT_THRESHOLD,
    CurveConfig,
    CurveDriver,
    CurveError,
    format_p,
    load_score,
    score_problems,
)
from eval import VegaJetError  # noqa: E402

EXIT_OK = 0
EXIT_GATE_FAIL = 1
EXIT_ERROR = 2
EXIT_PARTIAL = 3


def _log(quiet):
    if quiet:
        return lambda message: None
    return lambda message: print("vj-score: " + message, file=sys.stderr)


def _print_curve(doc, stream=sys.stdout):
    curve = doc["quality_curve"]
    print("curve %s  model=%s  schema=%s" % (curve["status"], doc["model"]["id"], doc["schema"]), file=stream)
    print("  %-8s %-7s %-8s %-8s %-8s %s" % ("p", "mode", "score", "q", "q_fit", "n"), file=stream)
    for point in curve["points"]:
        print(
            "  %-8s %-7s %-8.4f %-8.4f %-8s %d"
            % (
                format_p(point["p"]),
                point["mode"],
                float(point["score"]),
                float(point["q"]),
                "-" if point.get("q_fit") is None else "%.4f" % float(point["q_fit"]),
                int(point["n"]),
            ),
            file=stream,
        )
    if curve.get("chosen_p") is not None:
        print(
            "  chosen_p=%s (%s) predicted_q=%.4f"
            % (format_p(curve["chosen_p"]), curve.get("chosen_source"), float(curve.get("predicted_q") or 0.0)),
            file=stream,
        )
    gate = doc.get("gate") or {}
    verdict = {True: "PASS", False: "FAIL", None: "INCOMPLETE"}.get(gate.get("pass"), "INCOMPLETE")
    print("  gate=%s checks=%s" % (verdict, json.dumps(gate.get("checks") or {}, sort_keys=True)), file=stream)


def cmd_curve(args):
    seed = None
    if args.seed_from:
        seed = load_score(args.seed_from)
        seed.pop("quality_curve", None)  # stats only; the curve is re-measured
    try:
        config = CurveConfig(
            launcher=args.launcher,
            output=args.out,
            model_id=args.model,
            p_max=args.p_max,
            threshold=args.min_q,
            max_kld=args.max_kld,
            screen_items=args.screen_items,
            max_tokens=args.max_tokens,
            concurrency=args.concurrency,
            request_timeout=args.timeout,
            start_timeout=args.start_timeout,
            api_key=args.api_key,
            kld_ref=args.kld_ref,
            kld_cmd=args.kld_cmd,
            kld_bootstrap=args.kld_bootstrap,
            model_sha256=args.model_sha256,
            layers=args.layers,
            experts=args.experts,
            rig=args.rig,
            cards=args.cards,
            calib_name=args.calib_name,
            calib_tokens=args.calib_tokens,
            calib_domains=[item for item in args.calib_domains.split(",") if item],
            seed_doc=seed,
            max_runs=args.max_runs,
            force=args.force,
        )
        doc = CurveDriver(config, log=_log(args.quiet)).run()
    except (CurveError, VegaJetError) as exc:
        print("vj-score: error: %s" % exc, file=sys.stderr)
        return EXIT_ERROR
    except OSError as exc:
        print("vj-score: error: %s" % exc, file=sys.stderr)
        return EXIT_ERROR

    _print_curve(doc)
    problems = score_problems(doc)
    if problems:
        print("vj-score: written file does not validate:", file=sys.stderr)
        for problem in problems:
            print("  - " + problem, file=sys.stderr)
        return EXIT_ERROR
    if doc["quality_curve"]["status"] != "complete":
        print("vj-score: partial curve written to %s; rerun to resume" % args.out, file=sys.stderr)
        return EXIT_PARTIAL
    return EXIT_OK if doc["gate"]["pass"] else EXIT_GATE_FAIL


def cmd_validate(args):
    try:
        doc = load_score(args.path)
    except (OSError, json.JSONDecodeError) as exc:
        print("vj-score: error: %s" % exc, file=sys.stderr)
        return EXIT_ERROR
    problems = score_problems(doc)
    if problems:
        print("vj-score: %s does not validate" % args.path, file=sys.stderr)
        for problem in problems:
            print("  - " + problem, file=sys.stderr)
        return EXIT_GATE_FAIL
    curve = doc["quality_curve"]
    screens = [point for point in curve["points"] if point["mode"] == "screen"]
    print(
        "vj-score: %s ok (schema=%s model=%s status=%s screens=%d full=%d chosen_p=%s)"
        % (
            args.path,
            doc["schema"],
            doc["model"]["id"],
            curve["status"],
            len(screens),
            len([point for point in curve["points"] if point["mode"] == "full"]),
            "-" if curve.get("chosen_p") is None else format_p(curve["chosen_p"]),
        )
    )
    return EXIT_OK


def cmd_show(args):
    try:
        doc = load_score(args.path)
    except (OSError, json.JSONDecodeError) as exc:
        print("vj-score: error: %s" % exc, file=sys.stderr)
        return EXIT_ERROR
    _print_curve(doc)
    return EXIT_OK


def build_parser():
    parser = argparse.ArgumentParser(
        prog="vegajet_score",
        description="Measure the AutoCut quality curve q(p) and write a .vjscore file.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    curve = subparsers.add_parser("curve", help="screen, bisect and confirm one quality curve")
    curve.add_argument("--launcher", required=True, metavar="TEMPLATE",
                       help="command starting a server for one p; {p} and {port} are substituted")
    curve.add_argument("--out", required=True, metavar="PATH", help=".vjscore output (reused to resume)")
    curve.add_argument("--model", required=True, help="model id sent in every request and stored in the file")
    curve.add_argument("--p-max", type=float, default=50.0, help="top of the candidate prune range in percent (default 50)")
    curve.add_argument("--min-q", type=float, default=DEFAULT_THRESHOLD,
                       help="quality budget: minimum relative suite score (default 0.98)")
    curve.add_argument("--max-kld", type=float, default=DEFAULT_MAX_KLD,
                       help="quality budget: maximum mean KLD (default 0.02)")
    curve.add_argument("--screen-items", type=int, default=DEFAULT_SCREEN_ITEMS,
                       help="items per screening run (default 100)")
    curve.add_argument("--max-tokens", type=int, default=128)
    curve.add_argument("--concurrency", type=int, default=1)
    curve.add_argument("--timeout", type=float, default=120.0, help="per-request timeout in seconds")
    curve.add_argument("--start-timeout", type=float, default=180.0, help="seconds a launcher may take to answer /health")
    curve.add_argument("--api-key", default=None, help="bearer token for a proxies/protected endpoint")
    curve.add_argument("--kld-ref", default=None, metavar="PATH", help="reference logprob dump for the KLD budget")
    curve.add_argument("--kld-cmd", default=None, metavar="TEMPLATE",
                       help="command writing the candidate dump; {p}, {port} and {out} are substituted")
    curve.add_argument("--kld-bootstrap", type=int, default=1000, help="bootstrap iterations for the KLD CI")
    curve.add_argument("--model-sha256", default="", help="weights hash recorded in the file")
    curve.add_argument("--layers", type=int, default=0)
    curve.add_argument("--experts", type=int, default=0)
    curve.add_argument("--rig", default="", help="rig label (e.g. mi50x3)")
    curve.add_argument("--cards", type=int, default=0)
    curve.add_argument("--calib-name", default="default-mix")
    curve.add_argument("--calib-tokens", type=int, default=0)
    curve.add_argument("--calib-domains", default="", help="comma-separated calibration domains")
    curve.add_argument("--seed-from", default=None, metavar="PATH",
                       help="existing .vjscore whose expert/traffic stats are carried over")
    curve.add_argument("--max-runs", type=int, default=0,
                       help="stop after N new runs (0 = finish); the file stays resumable")
    curve.add_argument("--force", action="store_true", help="discard an existing output file")
    curve.add_argument("--quiet", action="store_true")
    curve.set_defaults(func=cmd_curve)

    validate = subparsers.add_parser("validate", help="check a .vjscore against vegajet.vjscore.v1")
    validate.add_argument("path")
    validate.set_defaults(func=cmd_validate)

    show = subparsers.add_parser("show", help="print the measured points and the gate")
    show.add_argument("path")
    show.set_defaults(func=cmd_show)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())

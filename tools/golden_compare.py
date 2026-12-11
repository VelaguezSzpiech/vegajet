#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""VJ-105: compare a fresh capture against the golden set (tools/golden_capture.py wrote both).

  tools/golden_compare.py rig-results/golden/2026-11-30 rig-results/golden/2026-12-04
  tools/golden_compare.py GOLDEN CANDIDATE --kld-max 0.02 --max-drop-pct 2 --json

Exit codes: 0 pass, 1 a check failed, 2 unusable input (a golden artifact is missing or unreadable).

Tolerances, and why they are these numbers:

  parity_code.tokens   exact, 0 tolerance. Greedy 129-token decode of a fixed prompt: any change there is a real
                       behavioural change, and the nightly gate is 129/129.
  logits.vjlg          mean KL(reference || candidate) <= --kld-max (default 0.045 nats, the Stage 3D gate) over the
                       full vocabulary of every dumped position, plus top-1 agreement >= --min-top1 (default 0.99).
                       A same-commit rerun measures ~1e-6 nats of float noise, so the gate is only meaningful for
                       a candidate build, not as an equality test.
  perf.json            no throughput metric may drop more than --max-drop-pct (default 2.0%, the same default as
                       tools/regression_gate.py and tools/bench_compare.py); spill must be 0 B, UE/DE 0,
                       TMem < --tmem-max (default 75 C, docs/RIG_POLICY.md). Null metrics stay "not measured", never "0".
  hw_profile           topology, CUs, memory kind, clocks and power cap must match (a different card or clock is a
                       different reference); the calibrated bw_gbs is allowed to move by --hw-bw-pct (default 3%),
                       because it is re-measured on every capture. --allow-hw-change drops the check entirely.

Every check prints its evidence, and the report is one JSON document with "schema", "ok" and "checks".
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
TOOLS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(TOOLS_DIR))

import bench_compare  # noqa: E402  (tools/bench_compare.py: scorecard flatten + per-kind gates)
import token_compare  # noqa: E402  (tools/token_compare.py: token-id dump reader)

from eval import kld  # noqa: E402

SCHEMA = "vegajet.golden_compare.v1"
MANIFEST_SCHEMA = "vegajet.golden_manifest.v1"


def load_manifest(directory):
    path = Path(directory) / "manifest.json"
    if not path.is_file():
        raise ValueError("%s: no manifest.json (not a golden capture)" % directory)
    doc = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(doc, dict) or doc.get("schema") != MANIFEST_SCHEMA:
        raise ValueError("%s: manifest schema is not %s" % (path, MANIFEST_SCHEMA))
    return doc


def verify_artifacts(directory, manifest):
    """Re-hashes the artifacts the manifest lists: a golden set whose files moved is not a reference."""
    import hashlib

    missing, mismatched = [], []
    for row in manifest.get("artifacts") or []:
        path = Path(directory) / row["path"]
        if not path.is_file():
            missing.append(row["path"])
            continue
        digest = hashlib.sha256()
        with open(path, "rb") as handle:
            for block in iter(lambda: handle.read(1 << 20), b""):
                digest.update(block)
        if digest.hexdigest() != row.get("sha256"):
            mismatched.append(row["path"])
    if missing:
        raise ValueError("%s: manifest lists missing artifact(s): %s" % (directory, ", ".join(missing)))
    if mismatched:
        raise ValueError("%s: sha256 mismatch for %s" % (directory, ", ".join(mismatched)))
    return True


def artifact(directory, name):
    path = Path(directory) / name
    if not path.is_file():
        raise ValueError("%s: missing %s" % (directory, name))
    return path


def check_parity(golden_dir, cand_dir):
    ref = token_compare.read_dump(str(artifact(golden_dir, "parity_code.tokens")))
    cand = token_compare.read_dump(str(artifact(cand_dir, "parity_code.tokens")))
    result = token_compare.compare(ref, cand)
    ok = result["matched"] == result["total"] and len(ref) == len(cand) and result["first_diff"] == -1
    detail = "%d/%d exact greedy ids" % (result["matched"], result["total"])
    if not ok:
        detail += " (first_diff=%s, candidate len %d)" % (result["first_diff"], len(cand))
    return {"name": "parity_code", "ok": ok, "detail": detail,
            "data": {"matched": result["matched"], "total": result["total"],
                     "first_diff": result["first_diff"], "candidate_length": len(cand)}}


def check_logits(golden_dir, cand_dir, kld_max, min_top1, seed):
    ref = kld.load_dump(str(artifact(golden_dir, "logits.vjlg")))
    cand = kld.load_dump(str(artifact(cand_dir, "logits.vjlg")))
    try:
        report = kld.compare_dumps(ref, cand, seed=seed)
    except ValueError as exc:
        return {"name": "logits_vjlg", "ok": False, "detail": "not comparable: %s" % exc, "data": {}}
    top1 = report["top1_agreement"]
    ok = report["mean_kld"] <= kld_max and (top1 is None or top1 >= min_top1)
    detail = "mean KLD %.3e nats (%.3e bits), p99 %.3e, max %.3e, top1 %.3f over %d positions" % (
        report["mean_kld"], report["mean_kld_bits"], report["p99_kld"], report["max_kld"],
        top1 if top1 is not None else float("nan"), report["n_positions"])
    if not ok:
        detail += " -> gate mean <= %.4f and top1 >= %.3f" % (kld_max, min_top1)
    data = {key: report[key] for key in ("n_positions", "mean_kld", "mean_kld_bits", "p99_kld", "max_kld",
                                         "top1_agreement", "ci95_mean")}
    return {"name": "logits_vjlg", "ok": ok, "detail": detail, "data": data}


def check_perf(golden_dir, cand_dir, max_drop, kld_max, tmem_max):
    base = bench_compare.load_doc(str(artifact(golden_dir, "perf.json")))
    cand = bench_compare.load_doc(str(artifact(cand_dir, "perf.json")))
    report = bench_compare.compare_docs(base, cand, max_drop=max_drop, kld_max=kld_max, tmem_max=tmem_max)
    failed = [row for row in report["checks"] if row["status"] == "fail"]
    detail = "%d measured metric(s), %d regression(s)" % (
        sum(1 for row in report["checks"] if row["kind"] != "info"), len(failed))
    if failed:
        detail += ": " + "; ".join("%s %s" % (row["metric"], row["detail"]) for row in failed[:6])
    return {"name": "perf", "ok": report["ok"], "detail": detail, "data": report}


HW_IDENTITY = ("cu", "mem", "bus_bits", "mem_clock_mhz", "sclk_ghz", "power_cap_w")


def _hw_gpus(path):
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    gpus = doc.get("gpus") if isinstance(doc, dict) else None
    if not isinstance(gpus, list) or not gpus:
        raise ValueError("%s: no 'gpus' array (not a hardware profile)" % path)
    return gpus


def check_hw(golden_dir, cand_dir, bw_pct):
    base = _hw_gpus(artifact(golden_dir, "hw_profile.sanitized.json"))
    cand = _hw_gpus(artifact(cand_dir, "hw_profile.sanitized.json"))
    problems = []
    if len(base) != len(cand):
        problems.append("gpu count %d vs %d" % (len(base), len(cand)))
    for index, (b, c) in enumerate(zip(base, cand)):
        for field in HW_IDENTITY:
            if b.get(field) != c.get(field):
                problems.append("gpu%d.%s %r vs %r" % (index, field, b.get(field), c.get(field)))
        bb, cc = b.get("bw_gbs"), c.get("bw_gbs")
        if isinstance(bb, (int, float)) and isinstance(cc, (int, float)) and bb:
            delta = 100.0 * (cc - bb) / bb
            if abs(delta) > bw_pct:
                problems.append("gpu%d.bw_gbs %+.2f%% (limit %.2f%%)" % (index, delta, bw_pct))
    return {"name": "hw_profile", "ok": not problems,
            "detail": "identical topology and clocks" if not problems else "; ".join(problems[:8]),
            "data": {"gpus": len(cand)}}


def compare(golden_dir, cand_dir, args):
    golden_manifest = load_manifest(golden_dir)
    cand_manifest = load_manifest(cand_dir)
    verify_artifacts(golden_dir, golden_manifest)
    verify_artifacts(cand_dir, cand_manifest)

    checks = [
        check_parity(golden_dir, cand_dir),
        check_logits(golden_dir, cand_dir, args.kld_max, args.min_top1, args.seed),
        check_perf(golden_dir, cand_dir, args.max_drop_pct, args.kld_max, args.tmem_max),
    ]
    if args.allow_hw_change:
        checks.append({"name": "hw_profile", "ok": True, "detail": "skipped (--allow-hw-change)", "data": {}})
    else:
        checks.append(check_hw(golden_dir, cand_dir, args.hw_bw_pct))

    report = {
        "schema": SCHEMA,
        "ok": all(check["ok"] for check in checks),
        "golden": {"dir": str(golden_dir), "commit": (golden_manifest.get("git") or {}).get("commit"),
                   "date": golden_manifest.get("date"), "complete": golden_manifest.get("ok")},
        "candidate": {"dir": str(cand_dir), "commit": (cand_manifest.get("git") or {}).get("commit"),
                      "date": cand_manifest.get("date"), "complete": cand_manifest.get("ok")},
        "thresholds": {"max_drop_pct": args.max_drop_pct, "kld_max": args.kld_max, "min_top1": args.min_top1,
                       "tmem_max_c": args.tmem_max, "hw_bw_pct": args.hw_bw_pct},
        "checks": checks,
    }
    if not cand_manifest.get("ok") and not args.allow_incomplete:
        report["ok"] = False
        report["checks"].append({"name": "candidate_manifest", "ok": False,
                                 "detail": "candidate capture is marked incomplete (a step failed); "
                                           "--allow-incomplete compares a partial set",
                                 "data": {}})
    return report


def text_report(report):
    lines = []
    for check in report["checks"]:
        lines.append("%s %-18s %s" % ("PASS" if check["ok"] else "FAIL", check["name"], check["detail"]))
    lines.append("golden %s @ %s -> candidate %s @ %s" % (
        report["golden"]["date"], (report["golden"]["commit"] or "unknown")[:12],
        report["candidate"]["date"], (report["candidate"]["commit"] or "unknown")[:12]))
    lines.append("GOLDEN COMPARE: %s" % ("PASS" if report["ok"] else "FAIL"))
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Compare a capture against a golden reference set (VJ-105).")
    ap.add_argument("golden", help="golden directory written by tools/golden_capture.py")
    ap.add_argument("candidate", help="candidate directory written by tools/golden_capture.py")
    ap.add_argument("--kld-max", type=float, default=0.045, help="mean KLD gate in nats (default 0.045)")
    ap.add_argument("--min-top1", type=float, default=0.99, help="minimum top-1 agreement (default 0.99)")
    ap.add_argument("--max-drop-pct", type=float, default=2.0, help="throughput floor in percent (default 2.0)")
    ap.add_argument("--tmem-max", type=float, default=75.0, help="TMem ceiling in Celsius (default 75, docs/RIG_POLICY.md)")
    ap.add_argument("--hw-bw-pct", type=float, default=3.0, help="allowed calibrated bandwidth drift (default 3)")
    ap.add_argument("--allow-hw-change", action="store_true", help="skip the hardware-identity check")
    ap.add_argument("--allow-incomplete", action="store_true", help="compare a partial candidate capture")
    ap.add_argument("--seed", type=int, default=1234, help="bootstrap seed for the KLD confidence interval")
    ap.add_argument("--json", action="store_true", help="print the report as JSON")
    args = ap.parse_args(argv)
    try:
        report = compare(Path(args.golden), Path(args.candidate), args)
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
        print("golden_compare: %s" % exc, file=sys.stderr)
        return 2
    print(json.dumps(report, indent=2, sort_keys=True) if args.json else text_report(report))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())

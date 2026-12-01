#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Count independent `vegajet qualify` passes per SKU from anonymised community reports.

    qualify_aggregate.py [--min-passes N] [--json] PATH...

PATH is a report file or a directory (searched recursively for *.json).

Counting rules
  * only a report whose verdict is "qualified" and which carries a valid salted hashed_id is a pass;
  * passes are deduplicated by (sku, hashed_id), so uploading one report twice still counts once;
  * a SKU is marked community-verified once it has at least --min-passes (default 3) distinct passes.

Privacy gate
  Every report must pass the same anonymity checks as `vegajet qualify --validate`: no host/serial/
  PCI-address/path/raw-identifier fields, no path separators in values, no PCI addresses and no
  8+ digit number strings. A report that fails is never counted and makes the run exit 1.

Exit codes: 0 read and counted every input, 1 at least one report is invalid or violates the privacy
gate, 2 usage error. "Not verified yet" is a normal result, not a failure.
"""
import json
import re
import sys
from pathlib import Path

SCHEMA = "vegajet.qualify.v1"
SCHEMA_VERSION = 2
MIN_PASSES_DEFAULT = 3
TOP_KEYS = {"schema", "schema_version", "generated_utc", "verdict", "qualified", "card_index", "sku", "cards",
            "hashed_id", "gpu_steps", "throughput", "warnings"}
FORBIDDEN_KEYS = {"host", "hostname", "host_name", "serial", "serial_number", "bdf", "pci_address", "pci_bdf",
                  "location_id", "unique_id", "uuid", "node_id", "gpu_id", "path", "root", "model", "exe",
                  "hsaco_dir", "user", "home"}
STATUSES = {"pass", "fail", "skip", "needs-rig", "not-run"}
STEP_NAMES = ["parity", "soak-600s", "ecc-delta"]
HASH_RE = re.compile(r"^sha256:[0-9a-f]{64}$")
UTC_RE = re.compile(r"^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z$")
# Assembled from fragments: the literal address shape is never written in this file.
BDF_RE = re.compile(r"(?:^|[^0-9A-Fa-f])([0-9A-Fa-f]{4}" + ":" + r"[0-9A-Fa-f]{2}" + ":" +
                    r"[0-9A-Fa-f]{2}\.[0-7])(?:[^0-9A-Fa-f]|$)")
DIGITS_RE = re.compile(r"[0-9]{8,}")


def _string_problem(text):
    if "\x00" in text:
        return "contains a NUL byte"
    if "/" in text:
        return "contains a path separator"
    if BDF_RE.search(text):
        return "contains a PCI address"
    if DIGITS_RE.search(text):
        return "contains a raw numeric identifier"
    return None


def _walk(value, where):
    """Yield (where, problem) for the first identity-shaped value, or None."""
    if isinstance(value, str):
        problem = _string_problem(value)
        return (where, problem) if problem else None
    if isinstance(value, list):
        for item in value:
            found = _walk(item, where + "[]")
            if found:
                return found
        return None
    if isinstance(value, dict):
        for key, item in value.items():
            if key in FORBIDDEN_KEYS:
                return (where, "identifying field '%s'" % key)
            if key == "hashed_id" and isinstance(item, str):
                continue  # a random digest may contain digit runs; the shape is checked separately
            found = _walk(item, where + "." + key)
            if found:
                return found
        return None
    return None


def validate(report):
    """(ok, why) for the anonymity gate plus the parts of the schema counting depends on."""
    if not isinstance(report, dict):
        return False, "not a JSON object"
    extra = set(report) - TOP_KEYS
    if extra:
        return False, "unexpected field '%s'" % sorted(extra)[0]
    if report.get("schema") != SCHEMA:
        return False, "unknown schema"
    if report.get("schema_version") != SCHEMA_VERSION:
        return False, "unsupported schema_version"
    if not isinstance(report.get("generated_utc"), str) or not UTC_RE.match(report["generated_utc"]):
        return False, "generated_utc is not a UTC timestamp"
    if report.get("verdict") not in ("qualified", "unqualified", "needs-rig"):
        return False, "verdict is missing or unknown"
    if report.get("qualified") is not (report.get("verdict") == "qualified"):
        return False, "qualified must agree with verdict"
    if not isinstance(report.get("sku"), str) or not report["sku"]:
        return False, "sku is missing"
    index = report.get("card_index")
    if not isinstance(index, int) or isinstance(index, bool) or not 0 <= index <= 63:
        return False, "card_index out of range"
    cards = report.get("cards")
    if not isinstance(cards, list) or not cards:
        return False, "cards must be a non-empty array"
    if index >= len(cards) or cards[index].get("family") != report["sku"]:
        return False, "sku does not match the measured card in the inventory"
    if "hashed_id" in report and not (isinstance(report["hashed_id"], str) and HASH_RE.match(report["hashed_id"])):
        return False, "hashed_id is not a salted SHA-256 digest"
    steps = report.get("gpu_steps")
    if not isinstance(steps, list) or len(steps) != 3:
        return False, "gpu_steps must list three steps"
    for step, name in zip(steps, STEP_NAMES):
        if not isinstance(step, dict) or step.get("name") != name:
            return False, "gpu_steps: expected %s in order" % name
        if step.get("status") not in STATUSES:
            return False, "gpu_steps: unknown status"
        if not isinstance(step.get("duration_s"), (int, float)) or isinstance(step.get("duration_s"), bool) \
                or step["duration_s"] < 0:
            return False, "gpu_steps: bad duration_s"
        if not isinstance(step.get("metrics"), dict):
            return False, "gpu_steps: metrics must be an object"
    if report["verdict"] == "qualified" and any(step.get("status") != "pass" for step in steps):
        return False, "qualified verdict with a non-passing step"
    if not isinstance(report.get("throughput"), dict):
        return False, "throughput must be an object"
    if not isinstance(report.get("warnings"), list) or not all(isinstance(w, str) for w in report["warnings"]):
        return False, "warnings must be strings"
    found = _walk(report, "report")
    if found:
        return False, "%s: %s" % found
    return True, ""


def load(paths):
    files = []
    for path in paths:
        p = Path(path)
        if p.is_dir():
            files += sorted(p.rglob("*.json"))
        elif p.is_file():
            files.append(p)
        else:
            raise FileNotFoundError(str(p))
    return files


def aggregate(reports, min_passes=MIN_PASSES_DEFAULT):
    """reports: list of (path, parsed-or-None). Returns (rows, invalid) where rows is a list of dicts."""
    passes = {}
    seen = {}
    invalid = []
    for path, report in reports:
        ok, why = validate(report)
        if not ok:
            invalid.append((path, why))
            continue
        sku = report["sku"]
        row = passes.setdefault(sku, {"sku": sku, "passes": 0, "reports": 0, "ids": set(), "duplicates": 0})
        row["reports"] += 1
        if report["verdict"] != "qualified":
            continue
        hashed = report.get("hashed_id")
        if not hashed:
            continue  # an uncountable run: no stable id to deduplicate on
        if hashed in seen.setdefault(sku, set()):
            row["duplicates"] += 1
            continue
        seen[sku].add(hashed)
        row["ids"].add(hashed)
        row["passes"] += 1
    rows = sorted(passes.values(), key=lambda r: r["sku"])
    for row in rows:
        row["verified"] = row["passes"] >= min_passes
    return rows, invalid


def main(argv):
    min_passes = MIN_PASSES_DEFAULT
    as_json = False
    paths = []
    i = 0
    while i < len(argv):
        arg = argv[i]
        if arg == "--min-passes":
            if i + 1 == len(argv):
                sys.stderr.write("--min-passes needs a value\n")
                return 2
            try:
                min_passes = int(argv[i + 1])
            except ValueError:
                sys.stderr.write("--min-passes needs an integer\n")
                return 2
            if min_passes < 1:
                sys.stderr.write("--min-passes must be positive\n")
                return 2
            i += 2
            continue
        if arg == "--json":
            as_json = True
        elif arg == "--help" or arg == "-h":
            print((__doc__ or "").strip())
            return 0
        elif arg.startswith("--"):
            sys.stderr.write("unknown option %s\n" % arg)
            return 2
        else:
            paths.append(arg)
        i += 1
    if not paths:
        sys.stderr.write("usage: qualify_aggregate.py [--min-passes N] [--json] PATH...\n")
        return 2
    try:
        files = load(paths)
    except FileNotFoundError as exc:
        sys.stderr.write("no such report or directory: %s\n" % exc)
        return 2
    reports = []
    for path in files:
        try:
            reports.append((str(path), json.loads(path.read_text())))
        except (OSError, ValueError) as exc:
            reports.append((str(path), None))
            sys.stderr.write("ignored: %s: %s\n" % (path, exc))
    rows, invalid = aggregate(reports, min_passes)
    for path, why in invalid:
        sys.stderr.write("ignored: %s: %s\n" % (path, why))
    if as_json:
        print(json.dumps({"schema": "vegajet.qualify.aggregate.v1", "min_passes": min_passes,
                          "skus": [{k: row[k] for k in ("sku", "passes", "reports", "duplicates", "verified")}
                                   for row in rows]}, indent=2))
    else:
        print("%-14s %6s %9s %8s  %s" % ("SKU", "passes", "reports", "verified", "status"))
        for row in rows:
            print("%-14s %6d %9d %8s  %s" % (row["sku"], row["passes"], row["reports"],
                                             "yes" if row["verified"] else "no",
                                             "community-verified" if row["verified"] else "needs %d" % min_passes))
        if not rows:
            print("(no valid reports)")
    return 1 if invalid else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

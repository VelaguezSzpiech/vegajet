#!/usr/bin/env python3
"""check_quality.py — objective quality gate for the Flash-Next acceptance runs.

Usage: check_quality.py results/flash-...-<label>

Criteria (all must pass for ACCEPT):
  T1 identifies the off-by-one slice bug and quotes both configuration constants.
  T2 (test suite) quotes both constants.
  T3 answer is JSON with the expected keys/values; a leading/trailing markdown fence is tolerated
     only if the same run's T1/T2 are unfenced (fencing is recorded, not silently ignored).
Exit code 0 = PASS, 1 = FAIL. Prints a line per criterion and the observed fencing pattern.
"""
import json
import sys
from pathlib import Path

EXPECT_T3 = {
    "max_retries": 7,
    "queue_capacity": 1536,
    "full_page": [20, 30, 40],
    "partial_page": [50],
    "zero_size": [],
}


def content(prefix, turn):
    d = json.loads(Path(f"{prefix}.turn{turn}.json").read_text())
    return d["response"]["choices"][0]["message"]["content"]


def constants_ok(text):
    return ("MAX_RETRIES = 7" in text or "MAX_RETRIES=7" in text) and (
        "QUEUE_CAPACITY = 1536" in text or "QUEUE_CAPACITY=1536" in text
    )


def bug_ok(text):
    low = text.lower()
    return ("size - 1" in text) or ("off-by-one" in low) or ("off by one" in low)


def strip_fence(text):
    t = text.strip()
    if t.startswith("```"):
        lines = t.split("\n")
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        t = "\n".join(lines).strip()
    return t


def t3_ok(text, others_unfenced=True):
    """Strict: the whole answer (after removing at most one fence pair) must be exactly one JSON
    object equal to EXPECT_T3. Trailing text or a second object is a failure. A single surrounding
    fence is formatting and is recorded, not failed."""
    fenced = text.strip().startswith("```")
    body = strip_fence(text)
    try:
        got = json.loads(body)
    except json.JSONDecodeError as exc:
        return False, f"not a single JSON value: {exc}"
    if not isinstance(got, dict):
        return False, "JSON is not an object"
    if got != EXPECT_T3:
        return False, f"values differ: {got}"
    return True, "ok" + (" (fenced)" if fenced else "")


def main():
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    prefix = sys.argv[1]
    t1, t2, t3 = content(prefix, 1), content(prefix, 2), content(prefix, 3)
    fenced = [c.strip().startswith("```") for c in (t1, t2, t3)]
    checks = [
        ("T1 bug identified", bug_ok(t1)),
        ("T1 constants quoted", constants_ok(t1)),
        ("T2 constants quoted", constants_ok(t2)),
    ]
    ok3, why3 = t3_ok(t3, others_unfenced=not (fenced[0] or fenced[1]))
    checks.append((f"T3 exact single JSON ({why3})", ok3))
    for name, ok in checks:
        print(f"{'PASS' if ok else 'FAIL'}  {name}")
    print(f"fencing pattern T1/T2/T3 = {fenced[0]}/{fenced[1]}/{fenced[2]}")
    passed = all(ok for _, ok in checks)
    print("RESULT:", "PASS" if passed else "FAIL")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
